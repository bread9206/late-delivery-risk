"""Day-level uncertainty and the unchanged Task 18 quality checks."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from late_delivery.train import daily_queue, untie


def metrics(labels, scores, days, capacity=15):
    """Use whole orders and the same daily capacity as the given notebook."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    if len(y) == 0 or len(y) != len(s) or len(y) != len(days):
        raise ValueError("Labels, scores and dates must be nonempty and aligned")
    if not np.isfinite(s).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Scores must be finite and labels must be binary")
    if len(np.unique(y)) != 2 or capacity < 1:
        raise ValueError("Evaluation needs both label classes and positive capacity")
    q = daily_queue(s, days, capacity)
    return {
        "auprc": float(average_precision_score(y, untie(s))),
        "roc_auc": float(roc_auc_score(y, untie(s))),
        "recall_at_capacity": float(y[q].sum() / y.sum()),
        "precision_at_capacity": float(y[q].mean()),
    }


def bootstrap(labels, scores, baseline, days, capacity=15, n_boot=200, seed=3217):
    """Resample complete days together, using the same sample for model and rule.

    Daily selections are made once. Repeating a day repeats its whole queue,
    rather than incorrectly sharing 15 places across copies of that day.
    """
    y = np.asarray(labels, dtype=int)
    s, b = untie(scores), untie(baseline)
    d = pd.Series(pd.to_datetime(np.asarray(days))).dt.floor("D")
    groups = list(d.groupby(d, sort=True).indices.values())
    if len(groups) < 2 or n_boot < 2:
        raise ValueError("Bootstrap needs at least two days and two resamples")
    qs = daily_queue(scores, days, capacity)
    qb = daily_queue(baseline, days, capacity)
    rng = np.random.default_rng(seed)
    samples = {f"{kind}_{m}": [] for kind in ("model", "baseline", "difference")
               for m in ("auprc", "recall_at_capacity")}
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if len(np.unique(y[idx])) != 2:
            continue
        for name, a, rule in (
            ("auprc", average_precision_score(y[idx], s[idx]), average_precision_score(y[idx], b[idx])),
            ("recall_at_capacity", y[idx][qs[idx]].sum() / y[idx].sum(),
             y[idx][qb[idx]].sum() / y[idx].sum()),
        ):
            for kind, value in (("model", a), ("baseline", rule), ("difference", a - rule)):
                samples[f"{kind}_{name}"].append(float(value))
    if len(samples["model_auprc"]) < n_boot * 0.9:
        raise ValueError("Too few valid day-bootstrap samples")
    return {"method": "paired whole-day percentile bootstrap", "confidence": 0.95,
            "seed": seed, "resamples": n_boot,
            "intervals": {k: np.quantile(v, [0.025, 0.975]).tolist() for k, v in samples.items()}}


def gate_result(model, rule, policy):
    """Recall is primary. AUPRC non-inferiority is the card's extra guard."""
    checks = {
        "recall_at_capacity": bool(model["recall_at_capacity"] >= policy["min_recall"]),
        "auprc_non_inferiority": bool(model["auprc"] >= rule["auprc"] - policy["auprc_margin"]),
    }
    return {"passed": all(checks.values()), "checks": checks,
            "primary_metric": "recall_at_capacity", "policy": policy}
