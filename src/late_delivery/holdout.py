"""Freeze and verify the January to September 2017 order-level holdout."""
import hashlib
import json

import numpy as np
import pandas as pd

from late_delivery.config import SETTINGS, PROJECT_ROOT
from late_delivery.data import load_lines
from late_delivery.features import build_orders


def fingerprint(frame):
    """Hash canonical values, independent of Parquet encoding or row order."""
    value = frame.copy().sort_values("order_id").reset_index(drop=True)
    for c in value.select_dtypes(include="category"):
        value[c] = value[c].astype(str)
    payload = value.to_json(orient="records", date_format="iso", date_unit="ns", double_precision=15)
    return hashlib.sha256(payload.encode()).hexdigest()


def validate_lines(lines):
    """Fail on schema, range, label or order-level disagreements before scoring."""
    required = {"order_id", "line_id", "placed", "customer", "mode", "promise_days", "quantity",
                "line_total", "sales", "line_profit", "late", "real_days", "shipped", "delivery_status",
                "status", "pay_type", "market", "region", "country", "segment", "category", "dept"}
    missing = required - set(lines)
    if missing:
        raise ValueError(f"Missing data columns: {sorted(missing)}")
    if lines.empty or lines[list(required)].isna().any().any():
        raise ValueError("Empty data or missing required values")
    if lines.line_id.duplicated().any():
        raise ValueError("Duplicate line IDs")
    for col in ("placed", "shipped"):
        if not pd.api.types.is_datetime64_any_dtype(lines[col]):
            raise ValueError(f"{col} must contain parsed dates")
    for col in ("promise_days", "quantity", "line_total", "sales", "line_profit", "real_days", "late"):
        if not pd.api.types.is_numeric_dtype(lines[col]) or not np.isfinite(lines[col]).all():
            raise ValueError(f"{col} must contain finite numbers")
    if not lines.late.isin([0, 1]).all() or not lines.quantity.ge(1).all():
        raise ValueError("Invalid labels or quantities")
    if not lines.sales.gt(0).all() or not lines.line_total.ge(0).all():
        raise ValueError("Invalid order values")
    if not lines.promise_days.ge(0).all() or not lines.real_days.ge(0).all():
        raise ValueError("Negative shipping days")
    modes = {"First Class", "Same Day", "Second Class", "Standard Class"}
    if not lines["mode"].isin(modes).all():
        raise ValueError("Unexpected shipping mode")
    if (lines.shipped < lines.placed).any():
        raise ValueError("Shipment predates order")
    for col in ("late", "mode", "status", "promise_days", "customer", "placed"):
        if lines.groupby("order_id", observed=True)[col].nunique().gt(1).any():
            raise ValueError(f"Conflicting {col} within an order")
    shipped = lines.delivery_status != "Shipping canceled"
    if not lines.loc[~shipped, "late"].eq(0).all():
        raise ValueError("Never-shipped label convention changed")
    if not (lines.loc[shipped, "real_days"].gt(lines.loc[shipped, "promise_days"]).astype(int)
            == lines.loc[shipped, "late"]).all():
        raise ValueError("Shipped-order label rule changed")
    # Negative profit is allowed: it is a business observation, not an error.


def frame_with_outcomes(orders, outcomes):
    return pd.concat([orders.reset_index(drop=True), outcomes.reset_index(drop=True)], axis=1)


def describe(orders, outcomes, spec):
    all_rows = frame_with_outcomes(orders, outcomes)
    mask = (orders.placed >= spec["start"]) & (orders.placed < spec["end"])
    held = all_rows.loc[mask]
    if held.empty:
        raise ValueError("Frozen holdout window is empty")
    return {"start": spec["start"], "end": spec["end"], "rows": len(held),
            "sha256": fingerprint(held), "data_sha256": fingerprint(all_rows),
            "format": "sorted order-level JSON values, dates ISO nanoseconds, float precision 15"}


def load_verified():
    lines = load_lines()
    validate_lines(lines)
    orders, outcomes = build_orders(lines)
    expected = SETTINGS["entry2"]["holdout"]
    actual = describe(orders, outcomes, expected)
    for key in ("start", "end", "rows", "sha256", "data_sha256"):
        if actual[key] != expected.get(key):
            raise ValueError(f"Frozen data mismatch for {key}: {actual[key]} != {expected.get(key)}")
    return orders, outcomes, actual


def main():
    import argparse
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="One-time freeze; refuses an existing fingerprint")
    args = parser.parse_args()
    if args.freeze:
        path = PROJECT_ROOT / "config/config.yaml"
        config = yaml.safe_load(path.read_text())
        spec = config["entry2"]["holdout"]
        if spec.get("sha256"):
            raise SystemExit("Holdout is already frozen. Do not silently replace it.")
        lines = load_lines()
        validate_lines(lines)
        orders, outcomes = build_orders(lines)
        config["entry2"]["holdout"] = describe(orders, outcomes, spec)
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        print(json.dumps(config["entry2"]["holdout"], indent=2))
    else:
        _, _, evidence = load_verified()
        print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
