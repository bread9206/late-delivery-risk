"""Checks for frozen data, capacity metrics, uncertainty and monitoring actions."""
import numpy as np
import pandas as pd
import pytest

from late_delivery.evaluation import metrics, bootstrap, gate_result
from late_delivery.holdout import fingerprint, validate_lines
from late_delivery.monitor_drift import psi_categories, psi_numeric, decisions
from test_features import example_lines


def test_fingerprint_ignores_row_order_but_detects_changed_values():
    frame = pd.DataFrame({"order_id": [2, 1], "value": [10.5, 20.0],
                          "placed": pd.to_datetime(["2017-01-02", "2017-01-01"])})
    assert fingerprint(frame) == fingerprint(frame.iloc[::-1])
    changed = frame.copy()
    changed.loc[0, "value"] = 10.6
    assert fingerprint(frame) != fingerprint(changed)
    changed = frame.copy()
    changed.loc[0, "placed"] += pd.Timedelta(seconds=1)
    assert fingerprint(frame) != fingerprint(changed)


@pytest.mark.parametrize("corruption", ["duplicate", "label", "negative_quantity", "mode", "nan", "missing_column"])
def test_data_validation_rejects_bad_records(corruption):
    lines = example_lines()
    if corruption == "duplicate":
        lines.loc[1, "line_id"] = lines.loc[0, "line_id"]
    elif corruption == "label":
        lines.loc[0, "late"] = 0
    elif corruption == "negative_quantity":
        lines.loc[0, "quantity"] = -1
    elif corruption == "mode":
        lines.loc[0, "mode"] = "Invalid"
    elif corruption == "nan":
        lines.loc[0, "line_total"] = np.nan
    else:
        lines = lines.drop(columns="customer")
    with pytest.raises(ValueError):
        validate_lines(lines)


def test_negative_profit_is_valid_and_cancelled_orders_stay():
    lines = example_lines()
    lines.loc[0, "line_profit"] = -100
    validate_lines(lines)


def test_day_bootstrap_repeats_a_whole_queue_without_sharing_capacity():
    y = np.array([1, 0, 1, 1, 0, 1])
    days = pd.to_datetime(["2017-01-01"] * 3 + ["2017-01-02"] * 3)
    scores = [0.9, 0.8, 0.1] * 2
    rule = [0.1, 0.8, 0.9] * 2
    result = metrics(y, scores, days, capacity=1)
    assert result["recall_at_capacity"] == 0.5
    ci = bootstrap(y, scores, rule, days, capacity=1, n_boot=50)
    assert ci["intervals"]["model_recall_at_capacity"] == [0.5, 0.5]
    assert ci["intervals"]["difference_recall_at_capacity"] == [0.0, 0.0]


def test_gate_blocks_high_auprc_with_inadequate_recall_and_vice_versa():
    policy = {"min_recall": 0.4, "auprc_margin": 0.01}
    baseline = {"auprc": 0.8, "recall_at_capacity": 0.42}
    assert not gate_result({"auprc": 0.95, "recall_at_capacity": 0.39}, baseline, policy)["passed"]
    assert not gate_result({"auprc": 0.78, "recall_at_capacity": 0.45}, baseline, policy)["passed"]
    assert gate_result({"auprc": 0.79, "recall_at_capacity": 0.4}, baseline, policy)["passed"]


def test_psi_handles_new_categories_missing_values_and_constant_reference():
    assert psi_categories(["A", "B"], ["B", "A"]) == pytest.approx(0)
    assert psi_categories(["A"] * 100, ["new"] * 100) > 0.25
    assert np.isfinite(psi_numeric([1, 1, np.nan], [2, 2, np.nan]))
    assert psi_numeric([1] * 100, [2] * 100) > 0.25


def test_loud_market_drift_does_not_trigger_retraining():
    policy = {"psi_alert": 0.25, "consecutive_periods": 2, "retrain_auprc_margin": 0.01,
              "recall_alert": 0.4}
    frame = pd.DataFrame({"market_psi": [10, 12], "score_psi": [0.01, 0.01],
                          "mode_psi": [0.001, 0.001], "auprc_difference": [0, 0],
                          "recall_at_capacity": [0.36, 0.36]})
    result = decisions(frame, policy)
    assert not result.retraining_review.any()
    assert not result.investigate_drift.any()
    assert result.capacity_review.all()
    frame["score_psi"] = 0.3
    frame["auprc_difference"] = -0.02
    result = decisions(frame, policy)
    assert result.retraining_review.tolist() == [False, True]
    assert result.investigate_drift.tolist() == [False, True]


def test_frozen_hash_is_checked_before_scoring(monkeypatch):
    import late_delivery.holdout as module
    lines = example_lines()
    monkeypatch.setattr(module, "load_lines", lambda: lines)
    with pytest.raises(ValueError, match="Frozen"):
        module.load_verified()


@pytest.mark.parametrize("status,split", [("FAILED", "forward"), ("FINISHED", "random")])
def test_registry_rejects_failed_and_random_runs(monkeypatch, status, split):
    from types import SimpleNamespace
    import late_delivery.registry as module
    class Client:
        def get_model_version(self, *args):
            return SimpleNamespace(run_id="ineligible")
        def get_run(self, *args):
            return SimpleNamespace(info=SimpleNamespace(status=status),
                                   data=SimpleNamespace(tags={"split": split}))
    monkeypatch.setattr(module, "configure", Client)
    with pytest.raises(ValueError):
        module.move_champion("99", "Test rejected version", "nathan tanti")


def test_registry_rejects_unapproved_actor_without_changing_alias():
    from late_delivery.registry import move_champion
    with pytest.raises(ValueError, match="project owner"):
        move_champion("1", "Attempted change", "someone else")
