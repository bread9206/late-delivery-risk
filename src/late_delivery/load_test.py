"""Replay real held-out orders against a running service and report latency."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import urllib.request
import urllib.error

import joblib
import numpy as np
import pandas as pd

from late_delivery.config import SEED, MODEL_PATH, PROJECT_ROOT, LABEL_MATURITY_DAYS
from late_delivery.data import load_lines
from late_delivery.features import build_orders, build_features, split_orders


def make_payloads(count):
    # Use actual test-period orders and only their customer's mature history.
    orders, outcome = build_orders(load_lines())
    test = split_orders(orders)["test"]
    indices = orders.index[test].to_numpy()
    if count > len(indices):
        raise ValueError("Request count exceeds the number of distinct test orders")
    chosen = np.random.default_rng(SEED).choice(indices, count, replace=False)
    bundle = joblib.load(MODEL_PATH)
    X = build_features(orders, outcome.late, bundle["top_countries"])
    expected = bundle["model"].predict_proba(X.loc[chosen, bundle["features"]])[:, 1]
    payloads = []
    keys = ["placed", "mode", "promise_days", "n_lines", "units", "value", "list_value",
            "segment", "main_category", "main_dept", "market", "region", "country"]
    for index, score in zip(chosen, expected):
        row = orders.loc[index]
        cutoff = row.placed - pd.Timedelta(days=LABEL_MATURITY_DAYS)
        past = orders.index[(orders.customer == row.customer) & (orders.placed <= cutoff)]
        payload = {key: row[key] for key in keys}
        payload["order_ref"] = hashlib.sha256(str(row.order_id).encode()).hexdigest()[:16]
        payload["customer_history"] = [
            {"placed": orders.loc[i, "placed"], "late": int(outcome.loc[i, "late"])} for i in past
        ]
        # Encode before timing so the measured latency covers HTTP and service work.
        encoded = json.dumps(payload, default=lambda v: v.isoformat() if isinstance(v, pd.Timestamp) else v.item()).encode()
        payloads.append((encoded, payload["order_ref"], float(score)))
    volume = test.sum() / orders.loc[test, "placed"].dt.floor("D").nunique()
    return payloads, float(volume)


def get_json(url):
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.load(response)


def send(url, payload, model_version, scheduled):
    body, reference, expected = payload
    started = time.perf_counter()
    status = "connection_error"
    correct = False
    try:
        request = urllib.request.Request(url + "/risk", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=10) as response:
            status = str(response.status)
            result = json.load(response)
        correct = (result["order_ref"] == reference and result["model_version"] == model_version
                   and abs(result["risk_score"] - expected) < 1e-12)
    except urllib.error.HTTPError as error:
        status = str(error.code)
    except (OSError, TimeoutError, ValueError, KeyError):
        pass
    return {"status": status, "correct_prediction": correct,
            "latency_ms": (time.perf_counter() - started) * 1000,
            "scheduling_delay_ms": max(0, started - scheduled) * 1000}


def run(url, count, rps, warmup):
    if count < 20 or rps <= 0 or warmup < 0:
        raise ValueError("Use at least 20 requests, positive requests/second and non-negative warmup")
    payloads, daily_orders = make_payloads(count)
    health = get_json(url + "/health")
    version = health["model_version"]
    # Warmup is recorded separately and excluded from the measured percentiles.
    for i in range(warmup):
        result = send(url, payloads[i % count], version, time.perf_counter())
        if not result["correct_prediction"]:
            raise RuntimeError("Warmup failed or the service is using a different model")
    before = get_json(url + "/monitoring")
    futures = []
    start = time.perf_counter()
    # Fixed arrival pacing avoids turning this into an unbounded stress test.
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, payload in enumerate(payloads):
            scheduled = start + i / rps
            delay = scheduled - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            futures.append(pool.submit(send, url, payload, version, scheduled))
            if (i + 1) % 20 == 0:
                print(f"Sent {i + 1}/{count} measured orders", flush=True)
        results = [future.result() for future in futures]
    elapsed = time.perf_counter() - start
    after = get_json(url + "/monitoring")
    values = [row["latency_ms"] for row in results]
    successful_values = [row["latency_ms"] for row in results if row["status"] == "200"]
    try:
        commit = subprocess.check_output(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], text=True).strip()
        pending = subprocess.check_output(["git", "-C", str(PROJECT_ROOT), "status", "--porcelain"], text=True).splitlines()
    except subprocess.CalledProcessError:
        commit, pending = None, []
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "source_commit": commit,
        "uncommitted_changes": pending, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model_version": version, "seed": SEED, "requests": count, "warmup_requests_excluded": warmup,
        "target_requests_per_second": rps, "elapsed_seconds": elapsed,
        "achieved_requests_per_second": count / elapsed,
        "status_counts": dict(Counter(row["status"] for row in results)),
        "prediction_mismatches_or_errors": sum(not row["correct_prediction"] for row in results),
        "client_latency_ms_all_attempts": {"p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)), "max": max(values)},
        "successful_request_p95_ms": float(np.percentile(successful_values, 95)) if successful_values else None,
        "max_scheduling_delay_ms": max(row["scheduling_delay_ms"] for row in results),
        "server_requests_during_measurement": after["requests"] - before["requests"],
        "monitoring_after_test": after,
        "test_period_mean_orders_per_day": daily_orders,
        "load_multiple_of_24h_mean": rps / (daily_orders / 86400),
        "machine": {"os": platform.system(), "architecture": platform.machine(), "logical_cpus": os.cpu_count()},
        "limitations": [
            "Real held-out payloads, with assumed burst pacing; not an observed production peak.",
            "Client elapsed time includes a fresh local HTTP connection, service handling and response parsing.",
            "Warm service on this Mac through Docker Desktop; no cold-start, WAN, database or failover measurement.",
            "Eight client workers; scheduling delay is reported so overload is not hidden.",
            "Counters must be read from a dedicated single-worker service with no unrelated prediction traffic.",
        ],
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--rps", type=float, default=2)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run(args.url.rstrip("/"), args.requests, args.rps, args.warmup)
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)
    if report["prediction_mismatches_or_errors"] or report["server_requests_during_measurement"] != args.requests:
        raise SystemExit("Load test failed; inspect the report")


if __name__ == "__main__":
    main()
