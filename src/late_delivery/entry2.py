"""Entry 2 experiments. No learner tuning or holdout-based model selection."""
import argparse
import hashlib
import json
import time

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from late_delivery.config import PROJECT_ROOT, SETTINGS, SEED, EXPEDITE_PER_DAY
from late_delivery.evaluation import metrics, bootstrap, gate_result
from late_delivery.features import HONEST, build_features, split_orders
from late_delivery.holdout import load_verified, fingerprint
from late_delivery.model import LGB_PARAMS, save_model
from late_delivery.tracking import configure, log_common
from late_delivery.train import rule_score

REPORTS = PROJECT_ROOT / "reports/entry2"


def _run_experiment(split="forward", name=None, register=False, export=False):
    orders, outcomes, manifest = load_verified()
    labels = outcomes.late
    masks = split_orders(orders)
    tr, te = masks["train"].to_numpy(), masks["test"].to_numpy()
    if split == "random":
        # Same order population AND counts as forward; reserve a random validation
        # set too. Sibling lines never cross the split. Stream remains untouched.
        pool = np.flatnonzero((orders.placed < SETTINGS["test_end"]).to_numpy())
        rest, test_idx = train_test_split(pool, test_size=int(te.sum()), random_state=SEED, stratify=labels.iloc[pool])
        train_idx, _ = train_test_split(rest, train_size=int(tr.sum()), random_state=SEED, stratify=labels.iloc[rest])
        tr, te = np.isin(orders.index, train_idx), np.isin(orders.index, test_idx)
    elif split != "forward":
        raise ValueError("Unknown split")
    countries = orders.loc[tr, "country"].value_counts().index[:40]
    X = build_features(orders, labels, countries)
    source = log_common(manifest, split, None)
    model = lgb.LGBMClassifier(**LGB_PARAMS)
    start = time.perf_counter()
    model.fit(X.loc[tr, HONEST], labels[tr])
    fit_seconds = time.perf_counter() - start
    scores = model.predict_proba(X.loc[te, HONEST])[:, 1]
    keys = pd.DataFrame({"mode": orders["mode"], "pm": orders.placed.dt.hour >= 12})
    baseline = rule_score(keys, labels, tr)[te]
    days = orders.loc[te, "placed"].dt.floor("D").to_numpy()
    result = metrics(labels[te], scores, days, EXPEDITE_PER_DAY)
    rule = metrics(labels[te], baseline, days, EXPEDITE_PER_DAY)
    uncertainty = bootstrap(labels[te], scores, baseline, days, EXPEDITE_PER_DAY,
                            SETTINGS["entry2"]["bootstrap_resamples"], SEED)
    gate = gate_result(result, rule, SETTINGS["entry2"]["gate"])
    run = mlflow.active_run()
    mlflow.log_metric("fit_seconds", fit_seconds)
    mlflow.log_params({"training_orders": int(tr.sum()), "evaluation_orders": int(te.sum()),
                       "prediction_sha256": hashlib.sha256(np.asarray(scores, dtype="<f8").tobytes()).hexdigest(),
                       "evaluation_days": len(np.unique(days)),
                       "evaluation_orders_per_day": float(te.sum() / len(np.unique(days))),
                       "evaluation_sha256": fingerprint(pd.DataFrame({
                           "order_id": orders.loc[te, "order_id"], "late": labels[te]}))})
    mlflow.log_metrics(result)
    mlflow.log_metrics({"baseline_" + k: v for k, v in rule.items()})
    mlflow.log_dict(uncertainty, "bootstrap.json")
    mlflow.log_dict(gate, "gate.json")
    evidence = {"run_id": run.info.run_id, "split": split, "source": source,
                "manifest": manifest, "fit_seconds": fit_seconds,
                "train_orders": int(tr.sum()), "test_orders": int(te.sum()),
                "evaluation_days": len(np.unique(days)),
                "evaluation_orders_per_day": float(te.sum() / len(np.unique(days))),
                "prediction_sha256": hashlib.sha256(np.asarray(scores, dtype="<f8").tobytes()).hexdigest(),
                "metrics": result, "baseline": rule, "bootstrap": uncertainty, "gate": gate}
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"{name or split}.json"
    out.write_text(json.dumps(evidence, indent=2))
    mlflow.log_artifact(str(out), "evidence")
    if register:
        if split != "forward" or not gate["passed"]:
            raise ValueError("Only a passing forward model can be registered")
        info = mlflow.lightgbm.log_model(
            model, name="model", registered_model_name=SETTINGS["entry2"]["registered_model"],
            pip_requirements=[f"lightgbm=={lgb.__version__}", f"numpy=={np.__version__}", f"pandas=={pd.__version__}"],
        )
        restored = mlflow.lightgbm.load_model(info.model_uri)
        restored_scores = restored.predict_proba(X.loc[te, HONEST])[:, 1]
        np.testing.assert_array_equal(restored_scores, scores)
        mlflow.log_metric("registered_reload_max_difference", 0.0)
        # Keep the complete serving bundle, including feature categories.
        bundle_path = REPORTS / "bundle.joblib"
        save_model(model, countries, X.loc[te, HONEST], scores, pd.Series(result), path=bundle_path)
        mlflow.log_artifact(str(bundle_path), "serving")
        evidence["registered_version"] = str(info.registered_model_version)
        evidence["model_uri"] = f"models:/{SETTINGS['entry2']['registered_model']}/{info.registered_model_version}"
        out.write_text(json.dumps(evidence, indent=2))
        mlflow.log_artifact(str(out), "evidence")
        from late_delivery.registry import attach_card
        attach_card(evidence)
    if export:
        if split != "forward" or not gate["passed"]:
            raise ValueError("Cannot export an unapproved split or failing model")
        save_model(model, countries, X.loc[te, HONEST], scores, pd.Series(result))
    print(json.dumps({"run_id": run.info.run_id, "split": split, "metrics": result,
                      "gate_passed": gate["passed"], "registered_version": evidence.get("registered_version")}, indent=2))
    return model, evidence, countries


def run_experiment(split="forward", name=None, register=False, export=False):
    # Start tracking before fitting so failed training attempts are recorded too.
    configure()
    with mlflow.start_run(run_name=name or split):
        return _run_experiment(split, name, register, export)


def run_single():
    model, evidence, countries = run_experiment("forward", name="forward", export=True)
    result = pd.DataFrame([evidence["metrics"], evidence["baseline"]], index=["LightGBM", "mode and time rule"])
    return model, result, countries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Random comparison and two identical forward fits")
    args = parser.parse_args()
    if args.all:
        results = []
        for split, name in [("random", "random"), ("forward", "forward"), ("forward", "forward-repeat")]:
            _, result, _ = run_experiment(split, name, register=split == "forward", export=split == "forward")
            results.append(result)
        from late_delivery.registry import demonstrate_rollback
        rollback = demonstrate_rollback([r["registered_version"] for r in results if r["split"] == "forward"])
        summary = {"runs": results, "rollback": rollback,
                   "github_ci": "Pending public repository and actual GitHub Actions runs",
                   "peer_review": "Pending another student's review; no feedback invented"}
        (REPORTS / "summary.json").write_text(json.dumps(summary, indent=2))
    else:
        run_single()


if __name__ == "__main__":
    main()
