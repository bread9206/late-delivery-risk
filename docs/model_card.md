# Late delivery risk model card

## Intended use and decision owner

Rank retail orders at placement so a warehouse shift lead can review up to 15
priority orders per day. This is a teaching prototype, not an approved warehouse
system. A risk score is not a delivery guarantee. It must not be used to judge
workers, decide fraud, or automatically contact customers.

## Data and privacy

DataCo Smart Supply Chain, Constante, Silva and Pereira (2019), Mendeley Data V5,
https://doi.org/10.17632/8gx2fvg2k6.5, CC BY 4.0, downloaded through Kaggle.
Names, addresses and IPs are not model inputs. Customer IDs are pseudonymised.
Order placement runs from January 2015 to January 2018. Behaviour looks generated,
with regular arrival times and markets appearing in blocks. Real-world benefit
cannot be inferred from these records alone.

Training is January 2015 to June 2016, validation July to December 2016, frozen
holdout January to September 2017. Stream checks cover October 2017 to January
2018. Product lines are combined into one order. The holdout and full order data
are fingerprinted in config/config.yaml. No filtering by future order status.
Equal-value product lines use the lowest line ID to choose the main category,
so Mac and Linux prepare the same records. The correction and old/new
fingerprints are recorded in reports/entry2/preprocessing_fix.json.

## Inputs and labels

Use only the 16 placement-time features in features.HONEST. Outcomes live in a
separate frame. Customer history uses outcomes at least seven days old, including
mature earlier holdout outcomes in the rolling simulation, as in the given model.
The current outcome never enters its own features. This is an assumption about
label availability that a real warehouse must verify.

The label is actual shipping days greater than promised days for shipped orders.
The 2,855 orders that never shipped carry label zero. A not-late label therefore
does not always mean successful delivery. Actual shipping days, status, payment
type and shipping date must not become model inputs. Negative profit is retained.

## Model and evaluation

The supplied LightGBM settings are unchanged. Recall at 15 orders per day is the
primary gate, at least 0.40. AUPRC must also be within 0.01 of the shipping-mode
and half-day rule. Intervals use a paired bootstrap of complete days. Point
thresholds follow the task card, not holdout-driven tuning. The random-order
comparison uses equal split counts and is not eligible for promotion. Its orders
are spread across more days, reducing daily test demand. Its recall at fixed
capacity is therefore not directly comparable with full forward-window recall. Per-version
metrics, run IDs and fingerprints are appended below when registered.

## Limits and failure response

The simple rule is nearly as good, so registration is not evidence that the model
is better. Markets drift strongly without necessarily affecting prediction quality.
In October 2017, the catalogue and customer mix change and daily volume rises.
With only 15 places per day, recall can fall even if ranking quality stays stable.
No retraining or threshold changes happen automatically.

If scoring is unavailable, the proposed response is to flag missing scores, alert
the shift lead and use the simple rule or a manual list. This fallback is a plan,
not an implemented live business integration. The API still reads a local bundle
on startup. The registry champion alias is not automatically deployed to that API.

## Monitoring and rollback

monitor_drift.py measures monthly feature/score PSI and performance on the same
axis. Input PSI is available immediately. Metrics are backfilled after a seven-day
label delay. Score and mode PSI above 0.25 for two periods prompt investigation.
Market, region and category drift are logged for context rather than triggering
retraining by themselves. Check daily demand against 15 places and backfill recall
weekly in a real deployment; the current evidence aggregates by month.

A sustained AUPRC gap worse than -0.01 against the rule for two mature periods
triggers a retraining investigation, not automatic model replacement. Low recall
with stable relative AUPRC prompts a capacity/promise review by the operations
lead. These are proposed policies to review against the measured periods.

Only Nathan Tanti as project owner may move champion locally. A real shared server
must restrict registry writes to its authorised owner. registry.py checks the
frozen holdout, forward split and gate before an alias move and logs the reason.
A rollback moves champion to a previously passing version and reads the alias
back. It does not roll back external databases or a running service automatically.

## Peer review

Pending: swap this card with another student. Review it for a manager, a regulator
and the engineer on call. Record actual feedback and the resulting change after
that review. No student review or feedback is claimed yet.
