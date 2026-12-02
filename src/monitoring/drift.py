"""Drift: is the attack classifier scoring today's requests differently from before?

Live requests have no right answers, so recall cannot be measured while FinGuard runs. The
scores can be watched, though: put them in buckets and compare each bucket's share now with
its share in a saved baseline, using the population stability index (PSI):

    PSI = sum over buckets of (now - before) * ln(now / before)

Below 0.10: stable. 0.10 to 0.25: some change, watch it. Above 0.25: a big change, check the model.
Only scores are kept (numbers), never the text they came from.
"""
from __future__ import annotations

import json
import math
import threading
from collections import deque
from pathlib import Path
from typing import Any, Optional, Sequence

EMPTY = 0.001  # stands in for an empty bucket share, so ln(now / before) never divides by zero


def bucket_shares(scores: Sequence[float], edges: Sequence[float]) -> list[float]:
    """Share of the scores in each bucket. edges [0, 0.1, 0.5, 0.7, 1] make 4 buckets;
    a score equal to an inner edge goes to the higher bucket, as the cut-offs do."""
    counts = [0] * (len(edges) - 1)
    for s in scores:
        i = sum(1 for e in edges[1:-1] if s >= e)
        counts[i] += 1
    total = len(scores)
    return [c / total for c in counts] if total else [0.0] * len(counts)


def psi(before: Sequence[float], now: Sequence[float]) -> float:
    total = 0.0
    for b, n in zip(before, now):
        b, n = max(b, EMPTY), max(n, EMPTY)
        total += (n - b) * math.log(n / b)
    return total


def load_baseline(path: Path, model_file: str, escalate_at: float, block_at: float) -> dict[str, Any]:
    """The saved 'before' picture. Refuses a baseline built for another model or other cut-offs:
    comparing against it would report drift that is really just a different setup."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["model_file"] != model_file:
        raise ValueError(f"{path.name} was built for {data['model_file']}, but the policy uses {model_file}")
    edges = data["edges"]
    if escalate_at not in edges or block_at not in edges:
        raise ValueError(f"{path.name}: bucket edges {edges} do not include the cut-offs {escalate_at} and {block_at}")
    if len(data["shares"]) != len(edges) - 1 or abs(sum(data["shares"]) - 1) > 1e-6:
        raise ValueError(f"{path.name}: shares must be one per bucket and add up to 1")
    return data


class DriftMonitor:
    def __init__(self, baseline: dict[str, Any], min_scores: int, warn_at: float, alert_at: float,
                 window: int = 1000) -> None:
        self.baseline = baseline
        self.min_scores, self.warn_at, self.alert_at = min_scores, warn_at, alert_at
        self._scores: deque = deque(maxlen=window)  # the last `window` scores only
        self._lock = threading.Lock()

    def record(self, score: float) -> None:
        with self._lock:
            self._scores.append(score)

    def report(self) -> dict[str, Any]:
        """A plain-English answer a person can act on, plus the numbers behind it."""
        with self._lock:
            scores = list(self._scores)
        base = self.baseline
        about_baseline = f"{base['size']} sentences" + (" (small: treat as a rough signal)" if base["size"] < 200 else "")
        if len(scores) < self.min_scores:
            return {
                "level": "not_enough_scores",
                "scores_seen": len(scores),
                "message": f"Drift is checked after {self.min_scores} requests; {len(scores)} so far.",
                "baseline": about_baseline,
            }
        names, before = base["bucket_names"], base["shares"]
        now = bucket_shares(scores, base["edges"])
        value = round(psi(before, now), 3)
        level = "check" if value >= self.alert_at else "watch" if value >= self.warn_at else "stable"
        moved = max(range(len(now)), key=lambda i: abs(now[i] - before[i]))
        report = {
            "level": level,
            "psi": value,
            "scores_seen": len(scores),
            "message": {
                "stable": "The attack checker scores requests about the same as before.",
                "watch": "The attack checker is scoring requests somewhat differently from before.",
                "check": "The attack checker is scoring requests very differently from before.",
            }[level],
            "biggest_change": f"'{names[moved]}': {before[moved]:.0%} before, {now[moved]:.0%} now",
            "buckets": {name: f"{b:.0%} before, {n:.0%} now" for name, b, n in zip(names, before, now)},
            "baseline": about_baseline,
        }
        if level != "stable":
            report["what_to_do"] = (
                "Look at some recently held and blocked requests. If most are normal work, the classifier "
                "needs retraining (scored on exam 2). If most are attacks, attackers are more active and "
                "the model may be fine."
            )
        return report
