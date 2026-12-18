"""Order aggregation and the supplied placement-time features.

No data is loaded or model trained when this module is imported.
"""
import numpy as np
import pandas as pd

from late_delivery.config import TRAIN_END, VALID_END, TEST_END, LABEL_MATURITY_DAYS

# Only these 16 features are passed to the supplied model.
ORDER = ["mode", "promise_days", "hour", "dow", "n_lines", "units", "value", "discount_rate", "segment"]
PRODUCT = ["main_category", "main_dept"]
GEO = ["market", "region", "country"]
HISTORY = ["cust_prior_orders", "cust_prior_late_rate"]
HONEST = ORDER + PRODUCT + GEO + HISTORY


def split_orders(orders: pd.DataFrame):
    """Keep the notebook's forward split dates unchanged."""
    return {
        "train": orders.placed < TRAIN_END,
        "valid": (orders.placed >= TRAIN_END) & (orders.placed < VALID_END),
        "test": (orders.placed >= VALID_END) & (orders.placed < TEST_END),
        "stream": orders.placed >= TEST_END,
    }


def training_countries(orders: pd.DataFrame):
    """Fit the top-40 country vocabulary using training orders only."""
    return orders.loc[orders.placed < TRAIN_END, "country"].value_counts().index[:40]


def build_orders(lines: pd.DataFrame):
    """Return one row per order and a separate, aligned outcome frame."""
    g = lines.groupby("order_id", sort=False)
    # Highest value wins; the lowest line ID breaks ties consistently on Mac and Linux.
    main = lines.sort_values(["line_total", "line_id"], ascending=[False, True]).drop_duplicates("order_id").set_index("order_id")
    # Combine product lines so each order is counted once.
    orders = g.agg(placed=("placed", "first"), customer=("customer", "first"), mode=("mode", "first"),
                   promise_days=("promise_days", "first"), market=("market", "first"), region=("region", "first"),
                   country=("country", "first"), segment=("segment", "first"), n_lines=("line_id", "size"),
                   units=("quantity", "sum"), value=("line_total", "sum"), list_value=("sales", "sum"), profit=("line_profit", "sum"))
    orders["main_category"] = main.category.reindex(orders.index)
    orders["main_dept"] = main.dept.reindex(orders.index)
    # Store future outcomes separately so they cannot accidentally become inputs.
    outcome = g.agg(late=("late", "first"), real_days=("real_days", "first"), delivery_status=("delivery_status", "first"),
                    status=("status", "first"), pay_type=("pay_type", "first"), shipped=("shipped", "first"))
    orders = orders.sort_values("placed").reset_index()
    outcome = outcome.reindex(orders.order_id).reset_index(drop=True)      # the outcome lives in its own frame
    return orders, outcome


def customer_history(orders: pd.DataFrame, label: pd.Series, lag_days: int = LABEL_MATURITY_DAYS) -> pd.DataFrame:
    """Prior orders and late rate of the customer, counting only orders whose outcome was known `lag_days` before."""
    # Build running totals for each customer's earlier orders.
    hist = pd.DataFrame({"customer": orders.customer, "t": orders.placed, "late": label.values}).sort_values("t")
    hist["n_cum"] = hist.groupby("customer").cumcount() + 1
    hist["late_cum"] = hist.groupby("customer").late.cumsum()
    # Look back seven days so recent, unfinished orders do not reveal the answer.
    q = pd.DataFrame({"customer": orders.customer, "cutoff": orders.placed - pd.Timedelta(days=lag_days),
                      "row": np.arange(len(orders))}).sort_values("cutoff")
    m = pd.merge_asof(q, hist[["customer", "t", "n_cum", "late_cum"]], left_on="cutoff", right_on="t", by="customer",
                      direction="backward", allow_exact_matches=True).sort_values("row")
    n = m.n_cum.fillna(0).values
    return pd.DataFrame({"cust_prior_orders": n, "cust_prior_late_rate": np.where(n > 0, m.late_cum.values / np.maximum(n, 1), np.nan)},
                        index=orders.index)


def build_features(orders: pd.DataFrame, label: pd.Series, top_countries) -> pd.DataFrame:
    # Offline training calculates history from earlier, mature order outcomes.
    history = customer_history(orders, label)
    return features_with_history(orders, history, top_countries)


def features_with_history(orders: pd.DataFrame, history: pd.DataFrame, top_countries) -> pd.DataFrame:
    # Training and the service share this exact feature preparation code.
    X = pd.DataFrame(index=orders.index)
    X["mode"] = orders["mode"]
    X["promise_days"] = orders.promise_days
    X["hour"] = orders.placed.dt.hour
    X["dow"] = orders.placed.dt.day_of_week
    X["n_lines"], X["units"], X["value"] = orders.n_lines, orders.units, orders.value
    X["discount_rate"] = 1 - orders.value / orders.list_value
    X["segment"] = orders.segment
    X["main_category"], X["main_dept"] = orders.main_category, orders.main_dept
    X["market"], X["region"] = orders.market, orders.region
    # Reuse the training country list; group other countries under "other".
    X["country"] = pd.Categorical(orders.country.astype(str).where(orders.country.isin(top_countries), "other"))
    return X.join(history)
