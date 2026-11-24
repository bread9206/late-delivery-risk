"""Train the supplied model with late-delivery-train or python -m late_delivery.train."""
import time
import logging
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from late_delivery.config import (SEED, N_JOBS, EXPEDITE_PER_DAY, GATE_MIN_RECALL,
                    GATE_AUPRC_MARGIN, LABEL_MATURITY_DAYS, TRAIN_END, VALID_END, TEST_END)
from late_delivery.data import load_lines
from late_delivery.features import HONEST, build_orders, build_features, split_orders, training_countries

from late_delivery.config import LOG_LEVEL
from late_delivery.logging_setup import setup_logging
from late_delivery.model import LGB_PARAMS, save_model

logger = logging.getLogger(__name__)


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
        logger.info("%s: %s orders", name, f"{mask.sum():,}")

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
    logger.info("Baseline model fit only: %.3f seconds", training_seconds)
    logger.info("Daily capacity: %s", EXPEDITE_PER_DAY)
    logger.info("Results:\n%s", results.to_string(float_format=lambda v: f"{v:.6f}"))
    # Check recall and allow AUPRC to be at most 0.01 below the simple rule.
    baseline = results.loc["LightGBM: everything known at placement"]
    rule = results.loc["rule: by mode and before/after noon"]
    recall_pass = baseline["recall@capacity"] >= GATE_MIN_RECALL
    ap_pass = baseline["AUPRC"] >= rule["AUPRC"] - GATE_AUPRC_MARGIN
    logger.info("Recall gate: %s", "PASS" if recall_pass else "FAIL")
    logger.info("AUPRC non-inferiority gate: %s", "PASS" if ap_pass else "FAIL")
    if not (recall_pass and ap_pass):
        raise RuntimeError("Quality checks failed; the saved model was not replaced")
    save_model(model, countries, X.loc[te, HONEST], prediction[te.values], baseline)
    return model, results, countries


def main():
    setup_logging(LOG_LEVEL)
    try:
        train()
    except Exception:
        logger.exception("Training failed")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
