import pandas as pd

SEED = 3217
N_JOBS = 1

KAGGLE_HANDLE = "shashwatwork/dataco-smart-supply-chain-for-big-data-analysis"

WINDOW_START = pd.Timestamp("2015-01-01")
WINDOW_END = pd.Timestamp("2018-02-01")

TRAIN_END = pd.Timestamp("2016-07-01")
VALID_END = pd.Timestamp("2017-01-01")
TEST_END = pd.Timestamp("2017-10-01")

LABEL_MATURITY_DAYS = 7

EXPEDITE_PER_DAY = 15
EXPEDITE_COST_EUR = 6.0
LATE_COST_EUR = 20.0
PROMISE_QUANTILE = 0.75

GATE_MIN_RECALL = 0.40
GATE_AUPRC_MARGIN = 0.01
N_BOOT = 200
PSI_ALERT = 0.25
