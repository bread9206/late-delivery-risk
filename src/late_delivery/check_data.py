"""Entry 1 data investigation. Run: python -B -m late_delivery.check_data.

Reads the existing data through the supplied loader and prints evidence only.
"""
import pandas as pd

from late_delivery.data import load_lines
from late_delivery.features import HONEST, build_orders


def investigate():
    # Keep the original records and build an order-level view for the checks.
    lines = load_lines()
    orders, outcome = build_orders(lines)
    g = lines.groupby("order_id", sort=False)
    # Separate shipped and never-shipped orders to check the label convention.
    shipped = outcome.delivery_status != "Shipping canceled"
    never_shipped = ~shipped
    rule = (outcome.real_days > orders.promise_days).astype(int)
    # Count disagreements between lines that belong to the same order.
    disagree_label = int((g.late.nunique() > 1).sum())
    disagree_mode = int((g["mode"].nunique() > 1).sum())
    disagree_status = int((g.status.nunique() > 1).sum())
    cancelled_late = int(outcome.loc[never_shipped, "late"].sum())
    rule_matches = int((rule[shipped] == outcome.late[shipped]).sum())
    # Investigate an extra finding that is not listed in the dataset card.
    negative_profit = orders.profit < 0
    # Print exact counts and denominators for the diary's evidence table.
    counts = pd.DataFrame([
        {"Check": "Orders with conflicting line labels", "Count": disagree_label, "Out of": len(orders)},
        {"Check": "Orders with conflicting shipping modes", "Count": disagree_mode, "Out of": len(orders)},
        {"Check": "Orders with conflicting statuses", "Count": disagree_status, "Out of": len(orders)},
        {"Check": "Orders that never shipped", "Count": int(never_shipped.sum()), "Out of": len(orders)},
        {"Check": "Never-shipped orders labelled late", "Count": cancelled_late, "Out of": int(never_shipped.sum())},
        {"Check": "Shipped orders matching actual > promised label rule", "Count": rule_matches, "Out of": int(shipped.sum())},
        {"Check": "Orders with negative total recorded profit (additional finding)", "Count": int(negative_profit.sum()), "Out of": len(orders)},
        {"Check": "Lines with at least one missing loaded value", "Count": int(lines.isna().any(axis=1).sum()), "Out of": len(lines)},
        {"Check": "Duplicate line IDs beyond first occurrence", "Count": int(lines.line_id.duplicated().sum()), "Out of": len(lines)},
    ])
    counts["Percent"] = (100 * counts["Count"] / counts["Out of"]).map(lambda v: f"{v:.2f}%")
    print(f"DATA CHECKS: {len(lines):,} lines; {len(orders):,} orders\n")
    print(counts.to_string(index=False))
    print("\nNEVER-SHIPPED ORDERS BY STATUS")
    print(outcome.loc[never_shipped, "status"].value_counts().loc[lambda v: v > 0].to_string())
    print("\nADDITIONAL FINDING: NEGATIVE RECORDED PROFIT")
    # Describe negative-profit orders without treating them as invalid records.
    profit_summary = pd.DataFrame({
        "orders": [int(negative_profit.sum()), int((~negative_profit).sum())],
        "mean_recorded_profit": [orders.loc[negative_profit, "profit"].mean(), orders.loc[~negative_profit, "profit"].mean()],
        "late_rate": [outcome.loc[negative_profit, "late"].mean(), outcome.loc[~negative_profit, "late"].mean()],
    }, index=["negative profit", "non-negative profit"])
    print(profit_summary.to_string(float_format=lambda v: f"{v:.4f}"))
    print("Negative profit is an additional business-data observation, not proof of an error.")
    print("Retain these orders. Do not assume negative values are invalid or delete them.")
    print("The supplied cost simulation uses fixed costs; it does not model order-level margin.")
    print("Profit is excluded from HONEST features; no feature or model change is proposed.")
    print("\nCONSEQUENCES AND EXISTING GUARDS")
    print("1. Aggregate and split whole orders: guarded by test_lines_become_one_order_and_outcomes_stay_aligned.")
    print("2. Keep never-shipped orders: the same test includes a cancelled order.")
    print("3. Keep future outcomes out: guarded by test_outcome_columns_cannot_enter_features.")
    print("4. Keep negative-profit orders; use this finding to qualify business-value claims.")
    # Stop with a clear error if the listed data conventions no longer hold.
    assert disagree_label == disagree_mode == disagree_status == 0, "Conflicting order-level fields need investigation"
    assert cancelled_late == 0, "Never-shipped label convention changed"
    assert rule_matches == int(shipped.sum()), "Shipped-order label rule changed"
    assert "profit" not in HONEST and "profit_ratio" not in HONEST, "Profit must not enter the supplied model"
    print("\nAll three listed-quirk checks passed.")
    return counts


def main():
    investigate()


if __name__ == "__main__":
    main()
