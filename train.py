"""Train and evaluate the supplied Task 18 models: python -B train.py.

Prints results and saves model.joblib beside this file; creates no folders.
"""
import time
import hashlib
import importlib.metadata
from pathlib import Path

import joblib

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from config import (SEED, N_JOBS, EXPEDITE_PER_DAY, GATE_MIN_RECALL,
                    GATE_AUPRC_MARGIN, LABEL_MATURITY_DAYS, TRAIN_END, VALID_END, TEST_END)
from data import load_lines
from features import HONEST, build_orders, build_features, split_orders, training_countries

# Keep the supplied model settings unchanged; no tuning here.
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, verbose=-1, n_jobs=N_JOBS)


def untie(score):
    """Equal scores are broken at random, never by row order (scikit-learn scores a tied block pessimistically)."""
    return np.asarray(score, float) + np.random.default_rng(SEED).random(len(score)) * 1e-9


def daily_queue(score, days, k=EXPEDITE_PER_DAY):
    """Each day, expedite the k highest-scoring orders."""
    rank = pd.Series(untie(score)).groupby(np.asarray(days)).rank(ascending=False, method="first").values
    return rank <= k


def evaluate(score, labels, days, name, k=EXPEDITE_PER_DAY):
    """Use the notebook's ranking, tie-breaking and order-level metrics."""
    yv, sv = np.asarray(labels), untie(score)
    q = daily_queue(sv, days, k)
    return {"model": name, "AUPRC": average_precision_score(yv, sv),
            "ROC-AUC": roc_auc_score(yv, sv),
            "precision@capacity": yv[q].mean(),
            "recall@capacity": yv[q].sum() / yv.sum()}


def rule_score(keys, labels, train):
    """Fit the notebook's lookup rule on training orders only."""
    k = keys.astype(str).agg(" | ".join, axis=1)
    rates = labels[train].groupby(k[train]).mean()
    return k.map(rates).fillna(labels[train].mean()).values



def save_model(model, countries, X_test, expected_predictions, metrics):
    """Save the fitted model and check that reloading keeps predictions identical."""
    root = Path(__file__).resolve().parent
    path = root / "model.joblib"
    # Keep the input order, text categories and training country list with the model.
    categories = {
        column: X_test[column].cat.categories.tolist()
        for column in HONEST
        if isinstance(X_test[column].dtype, pd.CategoricalDtype)
    }
    # Fingerprint the source files so this model can be traced to its exact code.
    digest = hashlib.sha256()
    for name in ["config.py", "data.py", "features.py", "train.py"]:
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    bundle = {
        "model": model,
        "features": list(HONEST),
        "top_countries": countries.tolist(),
        "categories": categories,
        "label_maturity_days": LABEL_MATURITY_DAYS,
        "split_dates": {"train_end": str(TRAIN_END), "valid_end": str(VALID_END), "test_end": str(TEST_END)},
        "seed": SEED,
        "source_sha256": digest.hexdigest(),
        "metrics": metrics.to_dict(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ["numpy", "pandas", "lightgbm", "scikit-learn", "joblib"]},
    }
    joblib.dump(bundle, path, compress=3)

    # Read our own saved file back and reconstruct the categorical input types.
    loaded = joblib.load(path)
    restored_X = X_test.loc[:, loaded["features"]].copy()
    for column, values in loaded["categories"].items():
        restored_X[column] = pd.Categorical(restored_X[column], categories=values)
    restored_predictions = loaded["model"].predict_proba(restored_X)[:, 1]
    np.testing.assert_array_equal(restored_predictions, expected_predictions)
    print(f"\nSaved model: {path.name} ({path.stat().st_size / 1024:.1f} KB)")
    print(f"Reload check: identical predictions for all {len(X_test):,} test orders")
    return path


def train():
    # Load data and prepare whole orders, their labels and the time splits.
    lines = load_lines()
    orders, outcome = build_orders(lines)
    labels = outcome.late
    splits = split_orders(orders)
    tr, te = splits["train"], splits["test"]
    # Learn the country list from training data, then build the common features.
    countries = training_countries(orders)
    X = build_features(orders, labels, countries)
    day = orders.placed.dt.floor("D")
    for name, mask in splits.items():
        print(f"{name}: {mask.sum():,} orders")

    # Train only on the training period and measure just the main model fit.
    model = lgb.LGBMClassifier(**LGB_PARAMS)
    started = time.perf_counter()
    model.fit(X.loc[tr, HONEST], labels[tr])
    training_seconds = time.perf_counter() - started
    prediction = model.predict_proba(X[HONEST])[:, 1]

    # Compare with the notebook's rules, random queue and reduced-feature model.
    no_rule = [c for c in HONEST if c not in ("mode", "promise_days", "hour")]
    comparison = lgb.LGBMClassifier(**LGB_PARAMS).fit(X.loc[tr, no_rule], labels[tr])
    comparison_prediction = comparison.predict_proba(X[no_rule])[:, 1]
    s_mode = rule_score(orders[["mode"]], labels, tr)
    s_noon = rule_score(pd.DataFrame({"mode": orders["mode"], "pm": orders.placed.dt.hour >= 12}), labels, tr)
    random_score = np.random.default_rng(SEED).random(len(orders))
    variants = [
        ("random queue", random_score),
        ("rule: late rate by shipping mode", s_mode),
        ("rule: by mode and before/after noon", s_noon),
        ("LightGBM: everything known at placement", prediction),
        ("LightGBM: without mode, promise and hour", comparison_prediction),
    ]
    # Evaluate every approach on the same later test orders and daily capacity.
    results = pd.DataFrame([
        evaluate(score[te.values], labels[te], day[te].values, name)
        for name, score in variants
    ]).set_index("model")
    print(f"\nBaseline model fit only: {training_seconds:.3f} seconds")
    print(f"Daily capacity: {EXPEDITE_PER_DAY}")
    print(results.to_string(float_format=lambda v: f"{v:.6f}"))
    # Check recall and allow AUPRC to be at most 0.01 below the simple rule.
    baseline = results.loc["LightGBM: everything known at placement"]
    rule = results.loc["rule: by mode and before/after noon"]
    recall_pass = baseline["recall@capacity"] >= GATE_MIN_RECALL
    ap_pass = baseline["AUPRC"] >= rule["AUPRC"] - GATE_AUPRC_MARGIN
    print("\nRecall gate:", "PASS" if recall_pass else "FAIL")
    print("AUPRC non-inferiority gate:", "PASS" if ap_pass else "FAIL")
    if not (recall_pass and ap_pass):
        raise RuntimeError("Quality checks failed; the saved model was not replaced")
    save_model(model, countries, X.loc[te, HONEST], prediction[te.values], baseline)
    return model, results, countries


# Run training only when this file is executed, not when another file imports it.
if __name__ == "__main__":
    train()
