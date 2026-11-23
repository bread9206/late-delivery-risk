import pandas as pd

# Fix randomness and use one thread so results are easier to reproduce.
SEED = 3217
N_JOBS = 1

KAGGLE_HANDLE = "shashwatwork/dataco-smart-supply-chain-for-big-data-analysis"

# Dates covered by the dataset.
WINDOW_START = pd.Timestamp("2015-01-01")
WINDOW_END = pd.Timestamp("2018-02-01")

# Train on earlier orders and evaluate on later orders.
TRAIN_END = pd.Timestamp("2016-07-01")
VALID_END = pd.Timestamp("2017-01-01")
TEST_END = pd.Timestamp("2017-10-01")

# Wait seven days before using an earlier order's outcome in customer history.
LABEL_MATURITY_DAYS = 7

# Daily warehouse capacity and the notebook's assumed business costs.
EXPEDITE_PER_DAY = 15
EXPEDITE_COST_EUR = 6.0
LATE_COST_EUR = 20.0
PROMISE_QUANTILE = 0.75

# Minimum results for the quality checks; N_BOOT is the bootstrap sample count.
GATE_MIN_RECALL = 0.40
GATE_AUPRC_MARGIN = 0.01
N_BOOT = 200
# Drift warning threshold used later for monitoring.
PSI_ALERT = 0.25
