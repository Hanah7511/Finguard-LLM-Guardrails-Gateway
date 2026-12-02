"""Warning lights: compare the /metrics numbers with the limits in the policy.

Checked each time /metrics is read, so no background job runs. Someone (or Prometheus,
with Alertmanager) has to read /metrics for a warning to be seen.
"""
from __future__ import annotations

from typing import Any, Optional

from src.config.policy_schema import AlertsPolicy


def _alert(name: str, value: Any, limit: Any, message: str) -> dict[str, Any]:
    return {"name": name, "value": value, "limit": limit, "message": message}


def check_alerts(metrics: dict[str, Any], cfg: AlertsPolicy, drift: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
    """Active alerts for one /metrics reading. Empty when the policy has alerts switched off."""
    if not cfg.enabled:
        return []
    found = []
    requests = metrics["requests"]
    # Too few requests make a rate meaningless: 1 held out of 4 is not "25% of traffic".
    if requests["total"] >= cfg.min_requests:
        rate = requests["held_rate"]
        if rate > cfg.held_rate_max:
            found.append(_alert("held_rate_high", rate, cfg.held_rate_max,
                                f"More than {cfg.held_rate_max:.0%} of requests are held for a person: analysts may be flooded."))
        if rate < cfg.held_rate_min:
            found.append(_alert("held_rate_low", rate, cfg.held_rate_min,
                                f"Fewer than {cfg.held_rate_min:.0%} of requests are held for a person: too little may be checked."))
        for handler, t in metrics["request_time_ms"].items():
            if t["count"] >= cfg.min_requests and t["p95_ms"] is not None and t["p95_ms"] > cfg.request_p95_ms_max:
                found.append(_alert(f"slow_{handler}", t["p95_ms"], cfg.request_p95_ms_max,
                                    f"The slowest 5% of {handler} requests take over {cfg.request_p95_ms_max:.0f} ms."))
    llm = metrics["llm"]
    if llm["unpriced_calls"]:
        found.append(_alert("cost_incomplete", llm["unpriced_calls"], 0,
                            "Some AI calls used a model with no price in data/llm_pricing.json: the cost total is too low."))
    if drift and drift.get("level") == "check":
        found.append(_alert("attack_score_drift", drift["psi"], None, drift["message"]))
    return found
