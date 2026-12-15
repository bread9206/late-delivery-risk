"""Train the supplied model with late-delivery-train or python -m late_delivery.train."""
import logging
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from late_delivery.config import (SEED, EXPEDITE_PER_DAY)

from late_delivery.config import LOG_LEVEL
from late_delivery.logging_setup import setup_logging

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
    # Preserve the notebook call while logging the supplied model to MLflow.
    from late_delivery.entry2 import run_single
    return run_single()


def main():
    setup_logging(LOG_LEVEL)
    try:
        train()
    except Exception:
        logger.exception("Training failed")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
