"""The supplied notebook's data loaders; importing this file does not load data."""
import hashlib
import os
import time
from pathlib import Path

import pandas as pd

from config import KAGGLE_HANDLE, WINDOW_START, WINDOW_END

# Same default location as the notebook when run from the project folder.
DATA_DIR = Path(os.environ.get("DATASETS_TASKS_DATA", Path(__file__).resolve().parent.parent.parent / "data"))
RAW = DATA_DIR / "raw" / "dataco"
PROCESSED = DATA_DIR / "processed"

# Skip personal details and columns that the supplied model does not need.
PERSONAL = ["Customer Fname", "Customer Lname", "Customer Email", "Customer Password", "Customer Street",
            "Customer City", "Customer State", "Customer Zipcode", "Customer Country", "Latitude", "Longitude"]
NOT_USED = ["Product Description", "Product Image", "Product Status", "Order Customer Id", "Order Zipcode",
            "Product Category Id", "Order Item Cardprod Id", "Product Price", "Sales per customer", "Benefit per order"]
# Give the original CSV columns shorter names for the Python code.
RENAME = {"Type": "pay_type", "Days for shipping (real)": "real_days", "Days for shipment (scheduled)": "promise_days",
          "Delivery Status": "delivery_status", "Late_delivery_risk": "late", "Category Id": "category_id",
          "Category Name": "category", "Customer Id": "customer_id", "Customer Segment": "segment",
          "Department Id": "dept_id", "Department Name": "dept", "Market": "market", "Order City": "city",
          "Order Country": "country", "order date (DateOrders)": "placed", "Order Id": "order_id",
          "Order Item Discount": "discount", "Order Item Discount Rate": "discount_rate", "Order Item Id": "line_id",
          "Order Item Product Price": "price", "Order Item Profit Ratio": "profit_ratio", "Order Item Quantity": "quantity",
          "Sales": "sales", "Order Item Total": "line_total", "Order Profit Per Order": "line_profit",
          "Order Region": "region", "Order State": "state", "Order Status": "status", "Product Card Id": "product_id",
          "Product Name": "product", "shipping date (DateOrders)": "shipped", "Shipping Mode": "mode"}

def get_raw(filename: str) -> Path:
    # Use a local raw file if available; otherwise let Kaggle fetch it.
    local = RAW / filename
    if local.exists():
        return local
    import kagglehub
    return Path(kagglehub.dataset_download(KAGGLE_HANDLE, path=filename))

def pseudonym(ids: pd.Series) -> pd.Series:
    """Keyed hash of the customer ID: joins still work, the shop's ID does not leave this frame."""
    key = os.environ.get("DATACO_PSEUDONYM_KEY", "teaching-only-key").encode()     # production: a secret store
    lut = {i: hashlib.blake2b(str(i).encode(), key=key, digest_size=6).hexdigest() for i in ids.unique()}
    return ids.map(lut)

def load_lines() -> pd.DataFrame:
    # Reuse processed data instead of reading and cleaning the CSV every time.
    cache = PROCESSED / "18_dataco_lines.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    t = time.time()
    path = get_raw("DataCoSupplyChainDataset.csv")
    header = pd.read_csv(path, encoding="latin-1", nrows=0).columns
    df = pd.read_csv(path, encoding="latin-1", usecols=[c for c in header if c not in PERSONAL + NOT_USED])
    df = df.rename(columns=RENAME)                           # the personal columns were never read
    # Keep customer records linkable without retaining the original customer ID.
    df["customer"] = pseudonym(df.customer_id)
    df = df.drop(columns="customer_id")
    # Parse dates, keep the chosen time window and mark text categories.
    for c in ["placed", "shipped"]:
        df[c] = pd.to_datetime(df[c], format="%m/%d/%Y %H:%M")
    df = df[(df.placed >= WINDOW_START) & (df.placed < WINDOW_END)]
    for c in ["pay_type", "delivery_status", "category", "segment", "dept", "market", "city", "country", "region",
              "state", "status", "product", "mode"]:
        df[c] = df[c].astype("category")
    # Keep a consistent row order and cache the processed result.
    df = df.sort_values(["placed", "order_id", "line_id"]).reset_index(drop=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    print(f"loaded + cached in {time.time()-t:.0f}s")
    return df

def load_clicks() -> pd.DataFrame:
    # Load product browsing data separately, without IP addresses.
    cache = PROCESSED / "18_dataco_clicks.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    cols = ["Product", "Category", "Department", "Date"]                 # the `ip` column is never read
    ck = pd.read_csv(get_raw("tokenized_access_logs.csv"), usecols=cols)
    ck["ts"] = pd.to_datetime(ck.pop("Date"), format="%m/%d/%Y %H:%M")
    ck = ck.rename(columns=str.lower)
    for c in ["product", "category", "department"]:
        ck[c] = ck[c].astype("category")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    ck.to_parquet(cache)
    return ck
