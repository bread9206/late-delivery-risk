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

Customer IDs are replaced with a keyed hash for linking earlier orders. The
prototype falls back to a public teaching key; this is not a production privacy
control or anonymisation. The original downloaded CSV still contains its source
IDs, and pseudonymised records can still be linked. Raw files, processed data,
local secrets and model files are excluded from Git, but that does not restrict
who can read them on the Mac.

At present, access depends on local file permissions. The API accepts history
from its caller and does not implement authentication or check that the caller
is allowed to see that customer's history. Do not expose it as a public service.
For deployment, the proposed policy is that the authorised order-system service
fetches only the relevant customer's mature history. The project owner and
engineer on call should have access only when needed for support. Warehouse
staff should see the priority list without raw customer history. Secret-key
storage, authenticated access, retention rules and access auditing still need
to be implemented and agreed before using real customer records.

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

## What the results mean for a manager

On the fixed January to September 2017 holdout, 8,484 orders were labelled late.
With the same limit of 15 priority places per day, the model selected 3,552 of
those late orders (41.87%). The shipping-mode and time rule selected 3,571
(42.09%). The model therefore selected 19 fewer late orders, a difference of
0.22 percentage points. It has not shown that it finds more late orders than the
simple rule. These are identified late orders, not measured prevented delays.

AUPRC summarises ranking across different cut-offs. It was 0.8106 for the model
and 0.8089 for the rule. The 95% paired-day bootstrap interval for that difference
was -0.0038 to +0.0076, which includes zero. This does not establish a clear gain.
Given the extra model and monitoring work, keep the simple rule as the practical
comparison and fallback. Require consistent gains on later representative data,
and evidence about actual delivery outcomes and costs, before recommending the
more complex model for business use.

Evidence: forward run 83ef132fc7d84861978b49aa45ae73db and matching source
commit 5f4ddfd. The repeat run gives the same predictions. The model settings,
labels, split and thresholds were not changed after peer review.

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

## Checks when scoring fails

Already available: /health reports that the model has loaded. /monitoring and
/metrics count successful requests, rejected inputs and server errors. Successful
prediction logs contain a hashed order reference and model version, without
customer history. Counts are per process and reset on restart. A successful
health check does not prove that every order received a score, and request totals
can include retries of the same order.

Proposed operating procedure, not automated in this prototype:

1. Check health and new server errors every five minutes during scoring. Treat
   rejected input separately from model/server failure. Keep request/error logs
   outside the process so restarts do not erase the incident history.
2. Before each priority-list cut-off, compare the eligible order list with unique
   successful order references and the expected model version. Investigate every
   missing or stale score. Monitoring counters alone cannot prove full coverage.
3. If scoring is unavailable or coverage is incomplete, alert the engineer on call
   and shift lead. Acknowledge within 15 minutes as a proposed target to agree
   with the warehouse. Use the simple mode-and-time rule or a manual list until
   scoring is restored; do not silently treat missing scores as low risk.
4. Check the model file, errors and inputs. Verify a known test order, then
   reconcile affected orders again before returning to model scoring. Record
   the incident, action and model version. Do not move champion as a substitute
   for checking the running service's local model file.

The order-system reconciliation, persistent incident logs, alerts, response-time
commitment and staff fallback integration are plans, not completed features.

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

Feedback from another student was supplied by Nathan on 20 December 2026;
the reviewer's name and the date they wrote it were not supplied. The review
covered a manager, regulator and engineer on call.

The main recommendation was to explain the business comparison in plain language.
The added manager section shows 3,552 late orders selected by the model against
3,571 by the rule and explains that a practical gain has not been demonstrated.
The regulator's comments led to clearer wording about the teaching key, linkable
customer history and access controls still needed. The engineer's comments led
to the scoring checks above, separating available counters from proposed
coverage checks and alerts. The feedback and responses are recorded in
reports/entry2/peer_review.json. Nathan's review of the other student's card
has not been recorded here yet.
