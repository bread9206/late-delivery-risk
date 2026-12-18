"""Safety checks for the supplied model's features. Run: python -B -m pytest -p no:cacheprovider -v test_features.py"""
import numpy as np
import pandas as pd

from late_delivery.features import (
    HONEST, build_orders, build_features, customer_history,
    split_orders, training_countries,
)


# Small made-up records let the tests run without loading the full dataset.
def example_lines():
    """Two orders, each with two product lines; one was cancelled."""
    rows = []
    for oid, placed, late, status in [
        (101, "2016-06-30 10:00", 1, "COMPLETE"),
        (202, "2016-07-01 10:00", 0, "CANCELED"),
    ]:
        for number, value in enumerate([10.0, 20.0]):
            rows.append(dict(
                order_id=oid, line_id=oid * 10 + number,
                placed=pd.Timestamp(placed), customer=f"customer-{oid}",
                mode="Standard Class", promise_days=4, market="Europe",
                region="Southern Europe", country="Malta", segment="Consumer",
                quantity=1, line_total=value, sales=value, line_profit=2.0,
                category="Sports", dept="Outdoors", late=late, real_days=5,
                delivery_status="Shipping canceled" if status == "CANCELED" else "Late delivery",
                status=status, pay_type="TRANSFER" if status == "CANCELED" else "DEBIT",
                shipped=pd.Timestamp(placed) + pd.Timedelta(days=5),
            ))
    return pd.DataFrame(rows)


def test_outcome_columns_cannot_enter_features():
    orders, outcome = build_orders(example_lines())
    forbidden = {"late", "real_days", "delivery_status", "status", "pay_type",
                 "shipped", "days_to_ship", "suspected_fraud", "profit_ratio"}
    # Inject future information: build_features must ignore it even if present.
    polluted = orders.copy()
    for column in forbidden:
        polluted[column] = 999
    clean = build_features(orders, outcome.late, training_countries(orders))
    actual = build_features(polluted, outcome.late, training_countries(orders))
    assert not forbidden.intersection(actual.columns)
    assert not forbidden.intersection(HONEST)
    assert set(actual.columns) == set(HONEST)
    pd.testing.assert_frame_equal(actual, clean)


# Check orders immediately before and exactly on each split boundary.
def test_forward_split_boundaries_and_order_separation():
    orders = pd.DataFrame({
        "order_id": range(6),
        "placed": pd.to_datetime([
            "2016-06-30 23:59", "2016-07-01 00:00",
            "2016-12-31 23:59", "2017-01-01 00:00",
            "2017-09-30 23:59", "2017-10-01 00:00",
        ]),
    })
    splits = split_orders(orders)
    assert {name: orders.loc[mask, "order_id"].tolist() for name, mask in splits.items()} == {
        "train": [0], "valid": [1, 2], "test": [3, 4], "stream": [5],
    }
    assert pd.DataFrame(splits).sum(axis=1).eq(1).all()
    ids = [set(orders.loc[mask, "order_id"]) for mask in splits.values()]
    for i, first in enumerate(ids):
        for second in ids[i + 1:]:
            assert first.isdisjoint(second)


# Check both the seven-day wait and separation between different customers.
def test_history_waits_seven_days_and_stays_with_customer():
    orders = pd.DataFrame({
        "customer": ["A", "B", "A", "A", "A"],
        "placed": pd.to_datetime([
            "2016-01-01", "2016-01-01", "2016-01-07",
            "2016-01-08", "2016-01-15",
        ]),
    })
    labels = pd.Series([1, 0, 0, 0, 1])
    history = customer_history(orders, labels)
    np.testing.assert_array_equal(history.cust_prior_orders, [0, 0, 0, 1, 3])
    np.testing.assert_allclose(history.cust_prior_late_rate,
                               [np.nan, np.nan, np.nan, 1.0, 1 / 3], equal_nan=True)
    # Changing the current/future outcomes must not change earlier features.
    changed = labels.copy()
    changed.iloc[3:] = 1 - changed.iloc[3:]
    pd.testing.assert_frame_equal(history.iloc[:4], customer_history(orders, changed).iloc[:4])


def test_lines_become_one_order_and_outcomes_stay_aligned():
    orders, outcome = build_orders(example_lines())
    assert orders.order_id.tolist() == [101, 202]
    assert orders.order_id.is_unique
    assert orders.n_lines.tolist() == [2, 2]
    assert orders.value.tolist() == [30.0, 30.0]
    assert outcome.late.tolist() == [1, 0]
    assert not set(outcome.columns).intersection(orders.columns)
    # Cancelled orders stay in evaluation; do not filter on a future outcome.
    assert outcome.status.tolist() == ["COMPLETE", "CANCELED"]
    splits = split_orders(orders)
    assert orders.loc[splits["train"], "order_id"].tolist() == [101]
    assert orders.loc[splits["valid"], "order_id"].tolist() == [202]


# A country seen only in the future must not enter the training vocabulary.
def test_country_vocabulary_uses_training_orders_only():
    orders = pd.DataFrame({
        "placed": pd.to_datetime(["2016-06-01", "2017-01-01", "2017-01-02"]),
        "country": ["Malta", "Future-only country", "Future-only country"],
    })
    assert training_countries(orders).tolist() == ["Malta"]


def test_equal_value_lines_choose_same_category_after_reordering():
    lines = example_lines()
    lines.loc[lines.order_id == 101, "line_total"] = 20.0
    lines.loc[lines.line_id == 1010, ["category", "dept"]] = ["Fishing", "Fan Shop"]
    lines.loc[lines.line_id == 1011, ["category", "dept"]] = ["Camping", "Outdoors"]
    first, _ = build_orders(lines)
    reversed_rows, _ = build_orders(lines.iloc[::-1])
    assert first.loc[first.order_id == 101, "main_category"].item() == "Fishing"
    pd.testing.assert_series_equal(first.main_category, reversed_rows.main_category)
    pd.testing.assert_series_equal(first.main_dept, reversed_rows.main_dept)
