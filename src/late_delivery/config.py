"""Read shared settings; environment variables can override machine-specific paths."""
import os
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

# Resolve paths from the project, so commands also work from another directory.
PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
load_dotenv(PROJECT_ROOT / ".env", override=False)
CONFIG_PATH = Path(os.environ.get("CONFIG_PATH", PROJECT_ROOT / "config/config.yaml"))
if not CONFIG_PATH.is_absolute():
    CONFIG_PATH = PROJECT_ROOT / CONFIG_PATH


def load_config(path=None):
    with Path(path or CONFIG_PATH).open() as file:
        return yaml.safe_load(file)


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


SETTINGS = load_config()
SEED = SETTINGS["seed"]
N_JOBS = SETTINGS["n_jobs"]
KAGGLE_HANDLE = SETTINGS["kaggle_handle"]
WINDOW_START = pd.Timestamp(SETTINGS["window_start"])
WINDOW_END = pd.Timestamp(SETTINGS["window_end"])
TRAIN_END = pd.Timestamp(SETTINGS["train_end"])
VALID_END = pd.Timestamp(SETTINGS["valid_end"])
TEST_END = pd.Timestamp(SETTINGS["test_end"])
LABEL_MATURITY_DAYS = SETTINGS["label_maturity_days"]
EXPEDITE_PER_DAY = SETTINGS["expedite_per_day"]
EXPEDITE_COST_EUR = SETTINGS["expedite_cost_eur"]
LATE_COST_EUR = SETTINGS["late_cost_eur"]
PROMISE_QUANTILE = SETTINGS["promise_quantile"]
GATE_MIN_RECALL = SETTINGS["gate_min_recall"]
GATE_AUPRC_MARGIN = SETTINGS["gate_auprc_margin"]
N_BOOT = SETTINGS["n_boot"]
PSI_ALERT = SETTINGS["psi_alert"]
DATA_DIR = project_path(os.environ.get("DATASETS_TASKS_DATA", SETTINGS["data_dir"]))
MODEL_PATH = project_path(os.environ.get("MODEL_PATH", SETTINGS["model_path"]))
LOG_LEVEL = os.environ.get("LOG_LEVEL", SETTINGS["log_level"])
