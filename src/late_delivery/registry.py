"""Attach model cards and record controlled champion moves in MLflow."""
import argparse
import json
from datetime import datetime, timezone

import mlflow
from mlflow.tracking import MlflowClient

from late_delivery.config import SETTINGS, PROJECT_ROOT
from late_delivery.evaluation import gate_result
from late_delivery.tracking import configure


def attach_card(evidence):
    name = SETTINGS["entry2"]["registered_model"]
    version = evidence["registered_version"]
    card = (PROJECT_ROOT / "docs/model_card.md").read_text()
    card += (f"\n## This registered version\n\nModel: {name}, version {version}\n\n"
             f"Run: {evidence['run_id']}\n\nHoldout SHA-256: {evidence['manifest']['sha256']}\n\n"
             f"Source SHA-256: {evidence['source']['source_sha256']}\n\n"
             f"Metrics: {json.dumps(evidence['metrics'], sort_keys=True)}\n\n"
             f"Paired day bootstrap: {json.dumps(evidence['bootstrap'], sort_keys=True)}\n")
    client = MlflowClient()
    client.update_model_version(name, version, description=card)
    client.set_model_version_tag(name, version, "holdout_sha256", evidence["manifest"]["sha256"])
    client.set_model_version_tag(name, version, "peer_review", "pending")
    mlflow.log_text(card, f"model_cards/version-{version}.md")


def move_champion(version, reason, actor):
    """Only a forward run passing today's fixed policy is eligible.

    This is a local audit trail, not authentication. A shared server needs real
    write permissions restricted to the named owner in the monitoring policy.
    """
    if actor != "nathan tanti" or not reason.strip():
        raise ValueError("Champion moves need the project owner and a reason")
    client = configure()
    name = SETTINGS["entry2"]["registered_model"]
    target = client.get_model_version(name, str(version))
    run = client.get_run(target.run_id)
    if run.info.status != "FINISHED":
        raise ValueError("Only successfully completed runs can become champion")
    if run.data.tags.get("split") != "forward":
        raise ValueError("Random-split runs cannot become champion")
    if run.data.params.get("holdout_sha256") != SETTINGS["entry2"]["holdout"]["sha256"]:
        raise ValueError("Model was scored on another holdout")
    model = {k: run.data.metrics[k] for k in ("recall_at_capacity", "auprc")}
    rule = {k: run.data.metrics["baseline_" + k] for k in model}
    if not gate_result(model, rule, SETTINGS["entry2"]["gate"])["passed"]:
        raise ValueError("Registered version fails the current gate")
    # Download and load the saved version before changing its alias.
    import mlflow.lightgbm
    mlflow.lightgbm.load_model(f"models:/{name}/{version}")
    registered = client.get_registered_model(name)
    previous = registered.aliases.get("champion")
    client.set_registered_model_alias(name, "champion", str(version))
    actual = client.get_model_version_by_alias(name, "champion").version
    if str(actual) != str(version):
        raise RuntimeError("Champion read-back did not match")
    event = {"at_utc": datetime.now(timezone.utc).isoformat(), "actor": actor,
             "from_version": previous, "to_version": str(version), "reason": reason}
    with mlflow.start_run(run_name="champion-alias-change"):
        mlflow.log_dict(event, "alias_change.json")
        mlflow.set_tags({"event": "alias_change", "training": "false"})
    return event


def demonstrate_rollback(versions):
    if len(versions) != 2 or versions[0] == versions[1]:
        raise ValueError("Rollback needs two distinct registered versions")
    client = configure()
    name = SETTINGS["entry2"]["registered_model"]
    client.set_registered_model_alias(name, "challenger", versions[1])
    events = [move_champion(versions[0], "Initial passing forward version", "nathan tanti"),
              move_champion(versions[1], "Reproducibility repeat; same learner and data", "nathan tanti"),
              move_champion(versions[0], "Rollback exercise to previous passing version", "nathan tanti")]
    return {"events": events, "champion": client.get_model_version_by_alias(name, "champion").version,
            "challenger": client.get_model_version_by_alias(name, "challenger").version,
            "scope": "Registry alias rollback tested; existing API loads a local bundle on startup, not this alias"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--actor", required=True)
    args = parser.parse_args()
    print(json.dumps(move_champion(args.version, args.reason, args.actor), indent=2))


if __name__ == "__main__":
    main()
