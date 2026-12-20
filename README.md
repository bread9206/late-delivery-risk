# Late delivery risk

ARI3217 Task 18. The supplied model ranks whole orders for a shift lead to review
up to 15 per day. The learner and features are not tuned for Entry 2.

Data: Constante, Silva and Pereira (2019), DataCo Smart Supply Chain, Mendeley Data
V5, https://doi.org/10.17632/8gx2fvg2k6.5, CC BY 4.0, via Kaggle
`shashwatwork/dataco-smart-supply-chain-for-big-data-analysis`.
The records behave like a generator. Names, addresses and IPs are not inputs.

## Setup

Use Python 3.12. On macOS, LightGBM requires OpenMP (already installed in the
late-delivery Conda environment); Linux needs libgomp1.

```sh
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

Copy env.example to .env and set DATASETS_TASKS_DATA to the local dataset folder.
Keep .env out of Git. The loader reuses the data or downloads the public Kaggle
files when missing. Do not commit the dataset or the trained model.

## Windows and frozen data

Training: January 2015 to June 2016. Validation: July to December 2016.
Frozen CI holdout: January to September 2017, 15,586 whole orders.
Stream: October 2017 to January 2018. Dates and SHA-256 are in config/config.yaml.
Freeze is one-time and refuses to replace an existing fingerprint. Ordinary CI
checks the values instead. Outcomes are separate from inputs. Customer history
uses only outcomes at least seven days old at the time of each order.

## Entry 2 commands

```sh
make ci                    # lint, tests, validate frozen data, then quality gate
make experiments           # random comparison and two identical forward fits
make monitor               # frozen champion drift, delayed quality and capacity
```

The current environment can use `make PYTHON=/opt/anaconda3/envs/late-delivery/bin/python ci`.
`late-delivery-train` and the notebook's train() call also log the forward run to
MLflow. The final gate uses recall at capacity >= 0.40 plus AUPRC within 0.01 of
the simple rule. Details are in docs/decisions/002_honest_gate.md.

MLflow uses local SQLite and model artifacts under ignored mlruns/. View them:

```sh
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --host 127.0.0.1 --port 5000
```

The three training runs record parameters, metrics, Git commit, source hash,
data/holdout fingerprints, rule baseline and paired day-bootstrap intervals.
Random split uses the same order counts as forward and cannot be promoted.
The two forward versions are intentionally identical reproducibility fits.
The experiment command registers them, moves champion to the repeat and rolls
it back, verifying each alias. Challenger stays on the repeat. This tests registry
rollback, not automatic deployment to the existing API. Per-version model cards
are attached to the registry description and training run artifacts.

```sh
python -m late_delivery.registry --version 1 --actor 'nathan tanti' --reason 'Restore previous passing model'
```

Only the project owner should run that command. Local actor checking is an audit
convention, not secure authentication. Shared hosting needs actual registry access
control. model_card.md describes intended use, limits, monitoring and rollback.

## Outputs and remaining external steps

reports/entry2 stores reproducible JSON results, a monthly drift/quality plot,
weekly delayed metrics and daily capacity checks. mlruns holds the real MLflow
run and model records. Keep it locally or as a GitHub Actions artifact. The monitoring
command runs retrospectively; it does not send live alerts or retrain automatically.

Public repository: https://github.com/bread9206/late-delivery-risk
The workflow runs on every push. Actual GitHub Actions evidence is recorded
in reports/entry2/github_actions.json, separately from local test logs.

- [Passing main run](https://github.com/bread9206/late-delivery-risk/actions/runs/50358758958)
- [Intentional validation failure](https://github.com/bread9206/late-delivery-risk/actions/runs/50355153172)

The entry2-validation-check branch demonstrates
an incorrect frozen fingerprint being rejected before model scoring.

The first Linux run found different main categories for equal-value product lines.
The code now chooses the lowest line ID when values tie. The documented correction
in reports/entry2/preprocessing_fix.json affects three orders, one in the holdout.
Dates, labels, raw records and gate thresholds did not change. Experiments and
monitoring were rerun. Earlier local_ci_* and raw_download_check reports describe
the earlier source and fingerprints; their original evidence is retained.

Student feedback has been received and addressed in the model card. The main
change explains the practical model-versus-rule result in plain language.
reports/entry2/peer_review.json records the feedback and responses for all three
readers. Nathan still needs to record his review of the other student's card to
complete the reciprocal swap.

## Service

```sh
python -m uvicorn late_delivery.api:app
```

The API reads models/model.joblib at startup. It does not automatically use the
registry alias. The caller supplies customer history in this prototype.

Runs made before the final code commit retain the original parent commit and
working-tree flag. Their source SHA-256 and saved source artifacts identify the
exact code used. A verified_source_commit tag links matching runs to the final
commit without rewriting the original run provenance. The raw-download check
also reproduced the frozen fingerprints without reusing processed Parquet data.
