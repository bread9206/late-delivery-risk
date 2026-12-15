"""CI gate: validate frozen data, score the unchanged model, return a real exit code."""
import json
import sys

import mlflow

from late_delivery.config import SETTINGS, PROJECT_ROOT
from late_delivery.entry2 import run_experiment
from late_delivery.evaluation import gate_result


def main():
    _, result, _ = run_experiment("forward", name="ci", export=False)
    gate = gate_result(result["metrics"], result["baseline"], SETTINGS["entry2"]["gate"])
    evidence = {**gate, "run_id": result["run_id"], "metrics": result["metrics"],
                "baseline": result["baseline"], "bootstrap": result["bootstrap"],
                "holdout_sha256": result["manifest"]["sha256"]}
    path = PROJECT_ROOT / "reports/entry2/gate.json"
    path.write_text(json.dumps(evidence, indent=2))
    with mlflow.start_run(run_id=result["run_id"]):
        mlflow.log_artifact(str(path), "ci_gate")
    print(json.dumps(evidence, indent=2))
    sys.exit(0 if gate["passed"] else 1)


if __name__ == "__main__":
    main()
