# Entry 2 honest gate

## Decision made before the new runs

Keep the supplied LightGBM settings, 16 input features, seed 3217 and dates.
Freeze all 15,586 orders placed from 1 January to 30 September 2017, including
never-shipped orders. config/config.yaml records the canonical SHA-256 for the
holdout and the full order-level data. A changed value must fail validation.
The holdout is already used in Entry 1, so it is a fixed regression window, not a
new untouched final test. Do not select hyperparameters or thresholds on it.

## Gate choice and rejected alternatives

Use recall at 15 orders per day as the primary metric, with threshold 0.40.
Keep AUPRC non-inferiority to the mode-and-half-day rule as an extra guard:
model AUPRC must be at least rule AUPRC minus 0.01. These are the task card's
thresholds. A point estimate passes; bootstrap bounds describe uncertainty and
are not a new unannounced gate. Do not lower a threshold to rescue a failed run.

AUPRC alone was rejected because it measures ranking over many operating points,
whereas staff can actually handle only 15 orders per day. It could let through a
model with good overall ranking but recall below 0.40 at the real capacity.
Recall alone could miss a material ranking regression, so retain the AUPRC guard.
Accuracy and a default probability cut-off do not express the capacity limit.

Use a paired bootstrap of 200 complete days, seed 3217, with percentile 95%
intervals for model, rule and their differences. Repeating a day repeats its
whole 15-place queue. Do not bootstrap product lines or share capacity across
copies of the same sampled day. These intervals depend on the days being a
reasonable sampling unit; the generated-looking records limit external claims.

## Random split comparison

Use orders, never product lines. Use the same pre-stream population and the same
training, validation and test counts as the forward split. Random split is a
comparison only, ineligible for promotion. Feature history still uses only
customer outcomes at least seven days old at each placement, as in the supplied
model. This allows mature earlier evaluation outcomes in later features and is
a rolling deployment simulation, not a claim that labels are never read.
Random evaluation orders are scattered over many more days, so capacity is much
less constrained. Report test days and orders per day; do not describe the larger
random recall as better ranking. AUPRC is the more useful split comparison.

## CI and registry

make ci runs lint, tests, validation and the quality gate in that order. CI
fits the given model and logs the run. There is no downloaded approved score file
that could make a failing model appear to pass. GitHub run evidence must come
from real failing and passing Actions executions after the public repo exists.
Local exit-code checks are useful but do not stand in for GitHub links.

The first passing forward version is the initial champion. A second identical
forward fit is a reproducibility check, not an improved model. Move champion to
that version and back to the original to test registry rollback. The random
version must not become champion. Keep challenger pointing at the repeat.
Only the project owner moves champion with an audit reason; shared hosting
would need real access control. Existing API deployment remains a separate step.

## Monitoring policy

Use training data as the PSI reference. Investigate score or mode PSI above 0.25
for two consecutive monthly periods. Log market, region and category drift for
context. Their drift alone does not justify retraining because the dataset serves
markets in blocks and risk is mainly tied to mode and time.

Backfill weekly quality after a seven-day label delay and check demand daily.
A recall below 0.40 with no AUPRC regression against the rule prompts an operations
review of capacity and promises. It must not be labelled an automatic need for a
new learner. An AUPRC difference below -0.01 for two mature monthly periods
triggers a retraining investigation. Any resulting model still needs the frozen
gate and owner approval. These thresholds are proposed teaching policies, not
validated production service levels. reports/entry2 records the measured periods.
