"""Frozen-model input drift, delayed quality and capacity checks on one timeline."""
import json
from datetime import datetime

import joblib
import mlflow
import numpy as np
import pandas as pd

from late_delivery.config import SETTINGS, PROJECT_ROOT
from late_delivery.evaluation import metrics
from late_delivery.features import HONEST, build_features, split_orders
from late_delivery.holdout import load_verified
from late_delivery.tracking import configure, source_info
from late_delivery.train import rule_score


def psi_categories(reference, current, epsilon=0.0001):
    """Use the union of levels so genuinely unseen values are counted."""
    a = pd.Series(reference).astype("string").fillna("<missing>")
    b = pd.Series(current).astype("string").fillna("<missing>")
    if a.empty or b.empty:
        raise ValueError("PSI needs a nonempty reference and current sample")
    levels = a.unique().tolist() + [x for x in b.unique() if x not in set(a.unique())]
    pa = a.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    pb = b.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    pa, pb = np.maximum(pa, epsilon), np.maximum(pb, epsilon)
    pa, pb = pa / pa.sum(), pb / pb.sum()
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def psi_numeric(reference, current):
    """Fit quantile edges on reference data only; preserve missing values."""
    a, b = pd.Series(reference, dtype=float), pd.Series(current, dtype=float)
    clean = a.dropna()
    if clean.empty:
        return psi_categories(a.isna(), b.isna())
    edges = np.unique(np.quantile(clean, np.linspace(0, 1, 11)))
    edges = np.unique(np.r_[-np.inf, edges if len(edges) == 1 else edges[1:-1], np.inf])
    return psi_categories(pd.cut(a, edges).astype("string"), pd.cut(b, edges).astype("string"))


def decisions(frame, policy):
    """High input drift prompts investigation; quality loss prompts retrain review."""
    output = frame.copy()
    n = policy["consecutive_periods"]
    drift = (output.score_psi > policy["psi_alert"]) | (output.mode_psi > policy["psi_alert"])
    bad = output.auprc_difference < -policy["retrain_auprc_margin"]
    output["investigate_drift"] = drift.rolling(n, min_periods=n).sum().eq(n)
    output["retraining_review"] = bad.rolling(n, min_periods=n).sum().eq(n)
    output["quality_watch"] = bad
    output["low_recall_alert"] = output.recall_at_capacity < policy["recall_alert"]
    output["capacity_review"] = output.low_recall_alert & ~output.retraining_review
    return output


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    client = configure()
    name = SETTINGS["entry2"]["registered_model"]
    champion = client.get_model_version_by_alias(name, "champion")
    path = mlflow.artifacts.download_artifacts(artifact_uri=f"runs:/{champion.run_id}/serving/bundle.joblib")
    bundle = joblib.load(path)
    orders, outcomes, manifest = load_verified()
    splits = split_orders(orders)
    tr = splits["train"]
    X = build_features(orders, outcomes.late, pd.Index(bundle["top_countries"]))
    for col, categories in bundle["categories"].items():
        X[col] = pd.Categorical(X[col], categories=categories)
    scores = bundle["model"].predict_proba(X[HONEST])[:, 1]
    keys = pd.DataFrame({"mode": orders["mode"], "pm": orders.placed.dt.hour >= 12})
    baseline = rule_score(keys, outcomes.late, tr)
    policy = SETTINGS["entry2"]["monitoring"]
    rows = []
    periods = orders.placed.dt.to_period("M")
    for period in sorted(periods[~tr].unique()):
        mask = periods == period
        day = orders.loc[mask, "placed"].dt.floor("D")
        model_metrics = metrics(outcomes.late[mask], scores[mask], day)
        rule_metrics = metrics(outcomes.late[mask], baseline[mask], day)
        rows.append({"period": str(period), "orders": int(mask.sum()),
                     "orders_per_day": float(mask.sum() / period.days_in_month),
                     "metric_available_at": (period.end_time.normalize() + pd.Timedelta(days=8)).isoformat(),
                     "mode_psi": psi_categories(X.loc[tr, "mode"], X.loc[mask, "mode"]),
                     "market_psi": psi_categories(X.loc[tr, "market"], X.loc[mask, "market"]),
                     "region_psi": psi_categories(X.loc[tr, "region"], X.loc[mask, "region"]),
                     "category_psi": psi_categories(orders.loc[tr, "main_category"], orders.loc[mask, "main_category"]),
                     "score_psi": psi_numeric(scores[tr], scores[mask]),
                     **model_metrics, "baseline_auprc": rule_metrics["auprc"],
                     "auprc_difference": model_metrics["auprc"] - rule_metrics["auprc"]})
    frame = decisions(pd.DataFrame(rows), policy)
    root = PROJECT_ROOT / "reports/entry2"
    root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(root / "monitoring.csv", index=False)
    # Daily demand and weekly delayed quality support different owners/actions.
    daily = orders.loc[~tr].groupby(orders.loc[~tr, "placed"].dt.floor("D")).size().rename("orders").to_frame()
    daily["capacity"] = policy["capacity_orders_per_day"]
    daily["over_capacity"] = daily.orders > daily.capacity
    daily.to_csv(root / "daily_capacity.csv")
    weekly = []
    weeks = orders.placed.dt.to_period("W")
    for period in sorted(weeks[~tr].unique()):
        mask = (weeks == period) & ~tr
        if outcomes.late[mask].nunique() != 2:
            continue
        weekly.append({"period": str(period), "orders": int(mask.sum()),
                       "metric_available_at": (period.end_time.normalize() + pd.Timedelta(days=8)).isoformat(),
                       **metrics(outcomes.late[mask], scores[mask], orders.loc[mask, "placed"].dt.floor("D"))})
    pd.DataFrame(weekly).to_csv(root / "weekly_quality.csv", index=False)
    time = pd.to_datetime(frame.period)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
    for col in ("mode_psi", "score_psi", "market_psi", "category_psi"):
        axes[0].plot(time, frame[col], marker="o", markersize=3, label=col.removesuffix("_psi"))
    axes[0].axhline(policy["psi_alert"], color="black", linestyle="--", linewidth=1, label="0.25 investigation level")
    axes[0].set_ylabel("PSI against training")
    axes[0].legend(ncol=3, fontsize=8)
    for col, label in (("auprc", "Model AUPRC"), ("baseline_auprc", "Rule AUPRC"),
                       ("recall_at_capacity", "Recall at 15/day")):
        axes[1].plot(time, frame[col], marker="o", markersize=3, label=label)
    axes[1].axhline(policy["recall_alert"], color="black", linestyle="--", linewidth=1, label="Recall 0.40")
    axes[1].set_ylabel("Quality after label delay")
    axes[1].set_ylim(0, 1)
    axes[1].legend(ncol=2, fontsize=8)
    axes[1].set_xlabel("Order placement month; quality backfilled after a seven-day label delay")
    fig.suptitle("Frozen model drift and quality over time")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.axvline(datetime(2017, 10, 1), color="gray", linestyle=":")
    fig.savefig(root / "drift_and_quality.png", dpi=180)
    plt.close(fig)
    with mlflow.start_run(run_name="frozen-model-monitoring") as run:
        mlflow.set_tags({**source_info(), "event": "monitoring", "training": "false",
                         "champion_version": champion.version})
        mlflow.log_params({"holdout_sha256": manifest["sha256"], "data_sha256": manifest["data_sha256"],
                           "psi_alert": policy["psi_alert"], "consecutive_periods": policy["consecutive_periods"]})
        for step, row in frame.iterrows():
            mlflow.log_metrics({k: float(row[k]) for k in ("mode_psi", "score_psi", "market_psi",
                                "auprc", "baseline_auprc", "recall_at_capacity")}, step=step)
        for filename in ("monitoring.csv", "weekly_quality.csv", "daily_capacity.csv", "drift_and_quality.png"):
            mlflow.log_artifact(str(root / filename), "monitoring")
        summary = {"run_id": run.info.run_id, "champion_version": champion.version,
                   "periods": len(frame), "drift_investigations": int(frame.investigate_drift.sum()),
                   "retraining_reviews": int(frame.retraining_review.sum()),
                   "capacity_reviews": int(frame.capacity_review.sum()),
                   "policy": policy, "limitations": "Retrospective simulation; no live alerts or automatic retraining"}
        (root / "monitoring_summary.json").write_text(json.dumps(summary, indent=2))
        mlflow.log_dict(summary, "monitoring_summary.json")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
