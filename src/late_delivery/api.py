"""Local order-risk service. Start with: python -B -m uvicorn late_delivery.api:app"""
from contextlib import asynccontextmanager
from datetime import datetime
import hashlib
import time
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from late_delivery.monitoring import Monitoring, DASHBOARD
from late_delivery.config import MODEL_PATH, LOG_LEVEL
from late_delivery.logging_setup import setup_logging
from late_delivery.features import customer_history, features_with_history


class PriorOrder(BaseModel):
    # Only this customer's earlier, mature outcomes belong in this list.
    model_config = ConfigDict(extra="forbid")
    placed: datetime
    late: Literal[0, 1]

    @field_validator("placed")
    @classmethod
    def require_dataset_clock(cls, value):
        if value.tzinfo is not None:
            raise ValueError("Use the same timezone-free business clock as the dataset")
        return value


class OrderRequest(BaseModel):
    # These are order-level fields from the order system, not future outcomes.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, json_schema_extra={
        "example": {
            "order_ref": "demo-order", "placed": "2017-09-15T10:00:00",
            "mode": "First Class", "promise_days": 1, "n_lines": 1, "units": 1,
            "value": 100, "list_value": 100, "segment": "Consumer",
            "main_category": "Fishing", "main_dept": "Fan Shop", "market": "Europe",
            "region": "Northern Europe", "country": "Reino Unido", "customer_history": []
        }
    })
    order_ref: str = Field(min_length=1, max_length=100)
    placed: datetime
    mode: Literal["First Class", "Same Day", "Second Class", "Standard Class"]
    promise_days: int = Field(ge=0)
    n_lines: int = Field(ge=1)
    units: int = Field(ge=1)
    value: float = Field(ge=0)
    list_value: float = Field(gt=0)
    segment: str = Field(min_length=1)
    main_category: str = Field(min_length=1)
    main_dept: str = Field(min_length=1)
    market: str = Field(min_length=1)
    region: str = Field(min_length=1)
    country: str = Field(min_length=1)
    # The order system must supply genuine history; [] explicitly means none.
    # A database lookup will replace this caller-supplied history in a real system.
    customer_history: list[PriorOrder] = Field(max_length=10000)

    @field_validator("placed")
    @classmethod
    def require_dataset_clock(cls, value):
        if value.tzinfo is not None:
            raise ValueError("Use the same timezone-free business clock as the dataset")
        return value

    @model_validator(mode="after")
    def check_order_totals(self):
        if self.units < self.n_lines:
            raise ValueError("Total units cannot be smaller than the number of lines")
        return self


class RiskResponse(BaseModel):
    order_ref: str
    risk_score: float = Field(ge=0, le=1)
    model_version: str


def prepare_order(order, bundle):
    # Reject outcomes too recent to be known when the current order was placed.
    cutoff = pd.Timestamp(order.placed) - pd.Timedelta(days=bundle["label_maturity_days"])
    if any(pd.Timestamp(h.placed) > cutoff for h in order.customer_history):
        raise ValueError("Customer history may contain only orders at least seven days old")
    prior = pd.DataFrame({
        "customer": ["same-customer"] * (len(order.customer_history) + 1),
        "placed": [h.placed for h in order.customer_history] + [order.placed],
    })
    labels = pd.Series([h.late for h in order.customer_history] + [0])
    # The current placeholder label is too recent to be used by customer_history.
    history = customer_history(prior, labels, lag_days=bundle["label_maturity_days"]).tail(1).reset_index(drop=True)
    values = order.model_dump(exclude={"customer_history", "order_ref"})
    orders = pd.DataFrame([values])
    X = features_with_history(orders, history, bundle["top_countries"])
    # Apply exactly the category order stored alongside the fitted model.
    for column, categories in bundle["categories"].items():
        X[column] = pd.Categorical(X[column], categories=categories)
    return X.loc[:, bundle["features"]]


@asynccontextmanager
async def lifespan(app):
    # Load the saved model once; requests never train or download data.
    setup_logging(LOG_LEVEL)
    path = MODEL_PATH
    app.state.bundle = joblib.load(path)
    app.state.model_version = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    app.state.monitoring = Monitoring(app.state.model_version)
    yield


app = FastAPI(title="Late-delivery risk", lifespan=lifespan)


# Measure only prediction requests, so dashboard refreshes do not inflate traffic.
@app.middleware("http")
async def monitor_risk_requests(request: Request, call_next):
    if request.url.path != "/risk" or request.method != "POST":
        return await call_next(request)
    started = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        prediction = getattr(request.state, "prediction", None) if status == 200 else None
        request.app.state.monitoring.record(status, time.perf_counter() - started, prediction)


@app.get("/metrics")
def metrics(request: Request):
    return Response(content=request.app.state.monitoring.export(), headers={"Content-Type": CONTENT_TYPE_LATEST})


@app.get("/monitoring")
def monitoring(request: Request):
    return request.app.state.monitoring.snapshot()


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD


@app.get("/health")
def health(request: Request):
    return {"status": "ready", "model_version": request.app.state.model_version}


@app.post("/risk", response_model=RiskResponse)
def risk(order: OrderRequest, request: Request):
    from fastapi import HTTPException
    bundle = request.app.state.bundle
    try:
        X = prepare_order(order, bundle)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    score = float(bundle["model"].predict_proba(X)[0, 1])
    request.state.prediction = {"order_ref": order.order_ref, "mode": order.mode, "risk_score": score}
    return RiskResponse(order_ref=order.order_ref, risk_score=score,
                        model_version=request.app.state.model_version)
