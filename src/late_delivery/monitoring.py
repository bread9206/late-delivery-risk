"""Prediction logs and small, process-local service metrics."""
from datetime import datetime, timezone
import hashlib
import json
import logging
from threading import Lock
import time

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

logger = logging.getLogger("late_delivery.predictions")
logger.setLevel(logging.INFO)


class Monitoring:
    def __init__(self, model_version):
        # Each running service has its own counters; tests do not share a registry.
        self.model_version = model_version
        self.registry = CollectorRegistry()
        self.requests = Counter("risk_requests_total", "Risk requests by HTTP status", ["status"], registry=self.registry)
        self.latency = Histogram("risk_request_duration_seconds", "Time spent handling a risk request", registry=self.registry,
                                 buckets=(.001, .005, .01, .025, .05, .1, .25, .5, 1, 2, 5))
        self.modes = Counter("risk_shipping_mode_total", "Scored orders by shipping mode", ["mode"], registry=self.registry)
        self.lock = Lock()
        self.started = time.monotonic()
        self.total = self.successful = self.rejected = self.failed = 0
        self.seconds = 0.0
        self.mode_counts = {m: 0 for m in ["First Class", "Same Day", "Second Class", "Standard Class"]}

    def record(self, status, seconds, prediction=None):
        # Count failed validation too; a healthy service can still reject bad input.
        self.requests.labels(status=str(status)).inc()
        self.latency.observe(seconds)
        with self.lock:
            self.total += 1
            self.seconds += seconds
            self.successful += int(200 <= status < 300)
            self.rejected += int(400 <= status < 500)
            self.failed += int(status >= 500)
            if prediction is not None:
                self.mode_counts[prediction["mode"]] += 1
        if prediction is not None:
            self.modes.labels(mode=prediction["mode"]).inc()
            # Log every prediction to stdout without the full order or customer history.
            event = {
                "event": "prediction", "timestamp": datetime.now(timezone.utc).isoformat(),
                "model_version": self.model_version,
                "order_ref_hash": hashlib.sha256(prediction["order_ref"].encode()).hexdigest()[:16],
                "risk_score": prediction["risk_score"], "shipping_mode": prediction["mode"],
                "status": status, "latency_ms": round(seconds * 1000, 3),
            }
            logger.info(json.dumps(event))

    def snapshot(self):
        # The dashboard shows observed service behaviour, not model accuracy.
        with self.lock:
            return {
                "model_version": self.model_version, "requests": self.total,
                "successful": self.successful, "rejected": self.rejected, "failed": self.failed,
                "mean_latency_ms": self.seconds * 1000 / self.total if self.total else None,
                "shipping_modes": dict(self.mode_counts),
                "uptime_seconds": round(time.monotonic() - self.started, 1),
                "scope": "This single service process; counters reset when it restarts.",
            }

    def export(self):
        return generate_latest(self.registry)


# One small panel for the diary evidence, with no external dashboard dependency.
DASHBOARD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Late-delivery service monitoring</title>
<style>
body{font-family:system-ui,sans-serif;background:#f4f6f8;color:#18252e;margin:0;padding:36px}
main{max-width:960px;margin:auto}h1{margin-bottom:8px}p{color:#52616c;line-height:1.5}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px;margin:24px 0}
.card,section{background:white;border:1px solid #dce3e9;border-radius:10px;padding:20px}
.card span{display:block;color:#52616c;font-size:14px}.card strong{display:block;font-size:30px;margin-top:10px}
.row{display:grid;grid-template-columns:145px 1fr 55px;gap:12px;align-items:center;margin:15px 0}
meter{width:100%;height:25px}small{color:#52616c}#error{color:#a32828}
</style></head><body><main>
<h1>Late-delivery service monitoring</h1><p>Model version: <strong id="version">Loading…</strong></p>
<div class="cards">
<div class="card"><span>Risk requests</span><strong id="requests">—</strong></div>
<div class="card"><span>Successful</span><strong id="successful">—</strong></div>
<div class="card"><span>Rejected input</span><strong id="rejected">—</strong></div>
<div class="card"><span>Server errors</span><strong id="failed">—</strong></div>
<div class="card"><span>Mean handling latency</span><strong id="latency">—</strong></div>
</div><section><h2>Shipping mode of scored orders</h2><div id="modes"></div></section>
<p id="scope"></p><p>Latency covers server handling of POST /risk, including validation and scoring.
Accuracy and late-order recall require later outcome labels; this panel does not measure them.</p>
<small>Refreshes every two seconds. <a href="/metrics">Raw metrics</a> · <a href="/docs">Test an order</a></small>
<p id="error" role="status"></p>
<script>
async function refresh(){try{
 const response=await fetch('/monitoring');if(!response.ok)throw new Error('Monitoring unavailable');
 const d=await response.json();
 document.getElementById('version').textContent=d.model_version;
 for(const key of ['requests','successful','rejected','failed'])document.getElementById(key).textContent=d[key];
 document.getElementById('latency').textContent=d.mean_latency_ms===null?'No requests':d.mean_latency_ms.toFixed(1)+' ms';
 document.getElementById('scope').textContent=d.scope+' Uptime: '+d.uptime_seconds+' seconds.';
 const area=document.getElementById('modes');area.replaceChildren();
 const total=Object.values(d.shipping_modes).reduce((a,b)=>a+b,0);
 for(const [mode,count]of Object.entries(d.shipping_modes)){
  const row=document.createElement('div');row.className='row';
  const label=document.createElement('span');label.textContent=mode;
  const bar=document.createElement('meter');bar.min=0;bar.max=Math.max(1,total);bar.value=count;bar.setAttribute('aria-label',mode);
  const value=document.createElement('span');value.textContent=count;
  row.append(label,bar,value);area.append(row);
 }
 document.getElementById('error').textContent='';
}catch(e){document.getElementById('error').textContent='Could not refresh monitoring. Is the service running?';}}
refresh();setInterval(refresh,2000);
</script></main></body></html>"""
