"""Keep API unit checks runnable on CI before any dataset download or model fit."""
from pathlib import Path

import numpy as np
import pytest


class ExampleModel:
    """Deterministic test double, never used for results or the quality gate."""
    def predict_proba(self, frame):
        return np.tile([0.3, 0.7], (len(frame), 1))


@pytest.fixture(scope="session", autouse=True)
def api_test_bundle():
    from late_delivery import api
    if Path(api.MODEL_PATH).exists():
        yield
        return
    from late_delivery.features import HONEST
    import tempfile
    temp = tempfile.TemporaryDirectory(prefix="late-delivery-api-test-")
    original_path = api.MODEL_PATH
    api.MODEL_PATH = Path(temp.name) / "unit-test.joblib"
    api.MODEL_PATH.write_bytes(b"unit-test-only")
    original = api.joblib.load
    categories = {
        "mode": ["First Class", "Same Day", "Second Class", "Standard Class"],
        "segment": ["Consumer"], "main_category": ["Fishing"],
        "main_dept": ["Fan Shop"], "market": ["Europe"],
        "region": ["Northern Europe"], "country": ["Reino Unido", "other"],
    }
    bundle = {"model": ExampleModel(), "features": HONEST, "top_countries": ["Reino Unido"],
              "categories": categories, "label_maturity_days": 7, "source_sha256": "unit-test-only"}
    # Only the missing service bundle is substituted, not arbitrary joblib files.
    def load(path, *args, **kwargs):
        if Path(path) == Path(api.MODEL_PATH):
            return bundle.copy()
        return original(path, *args, **kwargs)
    api.joblib.load = load
    yield
    api.joblib.load = original
    api.MODEL_PATH = original_path
    temp.cleanup()
