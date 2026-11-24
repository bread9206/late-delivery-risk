"""Check the service and compare its preprocessing with offline training."""
import joblib
import numpy as np
import pandas as pd
import pytest
from pathlib import Path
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
