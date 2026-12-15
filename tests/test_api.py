"""Check the service and compare its preprocessing with offline training."""
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from late_delivery.config import MODEL_PATH
from late_delivery.api import app, OrderRequest, prepare_order
from late_delivery.data import load_lines
from late_delivery.features import build_orders, build_features


def example_request():
    return dict(order_ref="demo-order", placed="2017-09-15T10:00:00",
                mode="First Class", promise_days=1, n_lines=1, units=1,
                value=100, list_value=100, segment="Consumer",
                main_category="Fishing", main_dept="Fan Shop", market="Europe",
                region="Northern Europe", country="Reino Unido", customer_history=[])


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_service_scores_without_retraining(client):
    response = client.post("/risk", json=example_request())
    assert response.status_code == 200
    assert 0 <= response.json()["risk_score"] <= 1
    assert response.json()["order_ref"] == "demo-order"
    assert response.json()["model_version"] == client.get("/health").json()["model_version"]


def test_service_rejects_outcome_leakage(client):
    payload = example_request()
    payload["real_days"] = 5
    assert client.post("/risk", json=payload).status_code == 422
    payload = example_request()
    payload["customer_history"] = [{"placed": "2017-09-14T10:00:00", "late": 1}]
    assert client.post("/risk", json=payload).status_code == 422


def test_service_rejects_bad_totals_and_missing_history(client):
    payload = example_request()
    payload["list_value"] = 0
    assert client.post("/risk", json=payload).status_code == 422
    payload = example_request()
    del payload["customer_history"]
    assert client.post("/risk", json=payload).status_code == 422


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Real-data parity runs after training; API unit tests use a test double")
def test_online_features_match_offline_for_real_orders():
    # Use existing cached data; this test does not train or write model files.
    bundle = joblib.load(MODEL_PATH)
    orders, outcomes = build_orders(load_lines())
    expected = build_features(orders, outcomes.late, pd.Index(bundle["top_countries"]))
    for column, categories in bundle["categories"].items():
        expected[column] = pd.Categorical(expected[column], categories=categories)
    test_rows = orders.index[(orders.placed >= "2017-01-01") & (orders.placed < "2017-10-01")]
    # Include new customers and repeat customers, rather than just one easy request.
    new = test_rows[expected.loc[test_rows, "cust_prior_orders"].eq(0).to_numpy()][:3]
    repeat = test_rows[expected.loc[test_rows, "cust_prior_orders"].gt(0).to_numpy()][:7]
    for index in list(new) + list(repeat):
        row = orders.loc[index]
        cutoff = row.placed - pd.Timedelta(days=bundle["label_maturity_days"])
        earlier = orders.index[(orders.customer == row.customer) & (orders.placed <= cutoff)]
        payload = {key: row[key] for key in example_request() if key not in {"customer_history", "order_ref"}}
        payload["order_ref"] = str(row.order_id)
        payload["customer_history"] = [{"placed": orders.loc[i, "placed"].to_pydatetime(),
                                        "late": int(outcomes.loc[i, "late"])} for i in earlier]
        online = prepare_order(OrderRequest(**payload), bundle)
        offline = expected.loc[[index], bundle["features"]].reset_index(drop=True)
        pd.testing.assert_frame_equal(online, offline)
        np.testing.assert_array_equal(bundle["model"].predict_proba(online),
                                      bundle["model"].predict_proba(offline))


def test_monitoring_counts_and_prediction_log(caplog):
    import json
    import logging
    # A new service instance starts with empty counters.
    with TestClient(app) as monitored:
        assert monitored.get("/monitoring").json()["requests"] == 0
        with caplog.at_level(logging.INFO, logger="late_delivery.predictions"):
            response = monitored.post("/risk", json=example_request())
        assert response.status_code == 200
        events = [json.loads(record.message) for record in caplog.records
                  if record.name == "late_delivery.predictions"]
        assert len(events) == 1
        event = events[0]
        assert event["event"] == "prediction"
        assert event["model_version"] == response.json()["model_version"]
        assert event["risk_score"] == response.json()["risk_score"]
        assert event["latency_ms"] > 0
        assert "customer_history" not in event and "order_ref" not in event
        snapshot = monitored.get("/monitoring").json()
        assert snapshot["requests"] == snapshot["successful"] == 1
        assert snapshot["shipping_modes"]["First Class"] == 1
        assert snapshot["mean_latency_ms"] > 0
        text = monitored.get("/metrics").text
        assert 'risk_requests_total{status="200"} 1.0' in text
        assert 'risk_request_duration_seconds_count 1.0' in text
        assert 'risk_shipping_mode_total{mode="First Class"} 1.0' in text
        assert monitored.get("/dashboard").status_code == 200
        # Inspecting the panel and metrics must not count as prediction traffic.
        assert monitored.get("/monitoring").json()["requests"] == 1


def test_rejected_inputs_are_counted_without_prediction_log(caplog):
    import logging
    with TestClient(app) as monitored:
        payload = example_request()
        payload["real_days"] = 5
        with caplog.at_level(logging.INFO, logger="late_delivery.predictions"):
            assert monitored.post("/risk", json=payload).status_code == 422
        snapshot = monitored.get("/monitoring").json()
        assert snapshot["requests"] == snapshot["rejected"] == 1
        assert snapshot["successful"] == snapshot["failed"] == 0
        assert sum(snapshot["shipping_modes"].values()) == 0
        assert not [record for record in caplog.records if record.name == "late_delivery.predictions"]


def test_failed_predictions_are_counted(monkeypatch):
    with TestClient(app, raise_server_exceptions=False) as monitored:
        def fail(*args, **kwargs):
            raise RuntimeError("Simulated model failure")
        monkeypatch.setattr(app.state.bundle["model"], "predict_proba", fail)
        assert monitored.post("/risk", json=example_request()).status_code == 500
        snapshot = monitored.get("/monitoring").json()
        assert snapshot["requests"] == snapshot["failed"] == 1
        assert snapshot["successful"] == 0
