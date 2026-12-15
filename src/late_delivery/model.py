"""The supplied learner settings and saved model bundle."""
import hashlib
import importlib.metadata
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from late_delivery.config import (SETTINGS, MODEL_PATH, CONFIG_PATH, SEED, N_JOBS,
                                 LABEL_MATURITY_DAYS, TRAIN_END, VALID_END, TEST_END)
from late_delivery.features import HONEST

logger = logging.getLogger(__name__)
# Same values as the notebook, now read from the YAML configuration.
LGB_PARAMS = dict(SETTINGS["model"], random_state=SEED, n_jobs=N_JOBS)


def save_model(model, countries, X_test, expected_predictions, metrics, path=None):
    """Save the fitted model and check that reloading keeps predictions identical."""
    root = Path(__file__).resolve().parent
    path = Path(path) if path is not None else MODEL_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the input order, text categories and training country list with the model.
    categories = {
        column: X_test[column].cat.categories.tolist()
        for column in HONEST
        if isinstance(X_test[column].dtype, pd.CategoricalDtype)
    }
    # Fingerprint the source files so this model can be traced to its exact code.
    digest = hashlib.sha256()
    for name in ["config.py", "data.py", "features.py", "model.py", "train.py"]:
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    digest.update(CONFIG_PATH.read_bytes())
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
    logger.info("Saved model: %s (%.1f KB)", path, path.stat().st_size / 1024)
    logger.info("Reload check: identical predictions for all %s test orders", len(X_test))
    return path

