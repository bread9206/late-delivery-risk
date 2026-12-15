"""Local MLflow storage and reproducible source identifiers."""
import hashlib
import os
import subprocess

import mlflow
from mlflow.tracking import MlflowClient

from late_delivery.config import PROJECT_ROOT, SETTINGS


def source_info():
    paths = sorted((PROJECT_ROOT / "src").rglob("*.py"))
    paths += [PROJECT_ROOT / p for p in ("config/config.yaml", "requirements.txt", "pyproject.toml")]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(PROJECT_ROOT)).encode())
        digest.update(path.read_bytes())
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, text=True))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unavailable", True
    return {"git_commit": commit, "working_tree_dirty": str(dirty).lower(), "source_sha256": digest.hexdigest()}


def configure():
    # SQLite supports both tracking and the registry without a paid server.
    root = PROJECT_ROOT / "mlruns"
    root.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{root / 'mlflow.db'}"))
    name = SETTINGS["entry2"]["experiment"]
    client = MlflowClient()
    if client.get_experiment_by_name(name) is None:
        client.create_experiment(name, artifact_location=(root / "artifacts").as_uri())
    mlflow.set_experiment(name)
    return client


def log_common(manifest, split, fit_seconds):
    info = source_info()
    mlflow.set_tags({**info, "mlflow.source.git.commit": info["git_commit"], "split": split,
                     "promotion_eligible": str(split == "forward").lower()})
    mlflow.log_params({"seed": SETTINGS["seed"], "capacity": SETTINGS["expedite_per_day"],
                       "train_end": SETTINGS["train_end"], "valid_end": SETTINGS["valid_end"],
                       "test_end": SETTINGS["test_end"], "label_maturity_days": SETTINGS["label_maturity_days"],
                       "expedite_cost_eur": SETTINGS["expedite_cost_eur"],
                       "late_cost_eur": SETTINGS["late_cost_eur"],
                       "promise_quantile": SETTINGS["promise_quantile"],
                       "holdout_sha256": manifest["sha256"], "data_sha256": manifest["data_sha256"],
                       **SETTINGS["model"]})
    if fit_seconds is not None:
        mlflow.log_metric("fit_seconds", fit_seconds)
    mlflow.log_dict(manifest, "holdout.json")
    from late_delivery.features import HONEST
    mlflow.log_dict({"allowed_features": HONEST}, "feature_whitelist.json")
    mlflow.log_artifact(str(PROJECT_ROOT / "config/config.yaml"), "configuration")
    mlflow.log_artifact(str(PROJECT_ROOT / "requirements.txt"), "configuration")
    mlflow.log_artifacts(str(PROJECT_ROOT / "src/late_delivery"), "source")
    return info
