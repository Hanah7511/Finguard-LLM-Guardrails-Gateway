"""Requests FinGuard held for a person, and what that person decided.

A hold used to end as a status and an audit line, with nowhere for an analyst to act on it.
Now every held request becomes one item here. An analyst lists the open items (most serious
first, then oldest) and approves or rejects each one once. Nothing is ever changed or deleted:
a decision is a second record next to the item, so the history stays complete.

Approve means "the hold was not needed, the request was fine". Reject means "the hold was
right". That answer is also a label: later it can help retrain the attack classifier.
A decision does not re-run the request; it records the person's answer.

ReviewQueue keeps items in memory, so a restart loses them; src/storage/postgres.py is the lasting one.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Literal, Optional

Priority = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
PRIORITY_ORDER: tuple[str, ...] = ("CRITICAL", "HIGH", "MEDIUM", "LOW")
ReviewDecision = Literal["approve", "reject"]
DECISIONS: tuple[str, ...] = ("approve", "reject")


class ReviewError(Exception):
    """not_found or already_decided. The message is a fixed code, safe to return to the caller."""


@dataclass(frozen=True)
class ReviewItem:
    item_id: str                    # the held request's request_id: one item per held request
    event: str                      # which handler held it, e.g. "chat" or "validate"
    case_id: Optional[str]
    layer: str                      # the most serious layer that held it
    reason: str                     # every holding layer and its reason, e.g. "input.attack_classifier: score=0.62"
    priority: str
    masked_text: Optional[str]      # what was asked, with personal data already replaced by tokens
    held_at: datetime
    status: str = "open"            # open, approve or reject
    decided_by: Optional[str] = None
    decided_at: Optional[datetime] = None
    note: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "event": self.event,
            "case_id": self.case_id,
            "layer": self.layer,
            "reason": self.reason,
            "priority": self.priority,
            "masked_text": self.masked_text,
            "held_at": self.held_at.isoformat(),
            "waiting_seconds": None if self.decided_at else round(seconds_since(self.held_at)),
            "status": self.status,
            "decided_by": self.decided_by,
            "decided_at": self.decided_at.isoformat() if self.decided_at else None,
            "note": self.note,
        }


def now() -> datetime:
    return datetime.now(timezone.utc)


def seconds_since(moment: datetime) -> float:
    return max(0.0, (now() - moment).total_seconds())


def priority_rank(priority: str) -> int:
    return PRIORITY_ORDER.index(priority)


def check_decision(decision: str) -> None:
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}")


class BaseReviewQueue:
    """Same behaviour in memory and in PostgreSQL; the tests run against both."""

    def add(self, item: ReviewItem) -> None:
        raise NotImplementedError

    def open_items(self, limit: int = 50) -> list[ReviewItem]:
        """Most serious first, then the one waiting longest."""
        raise NotImplementedError

    def get(self, item_id: str) -> ReviewItem:
        """Raises ReviewError("not_found")."""
        raise NotImplementedError

    def decide(self, item_id: str, decision: str, analyst: str, note: Optional[str] = None) -> ReviewItem:
        """Records one decision. Raises ReviewError("not_found") or ReviewError("already_decided"):
        a second analyst can never overwrite the first answer."""
        raise NotImplementedError

    def stats(self) -> dict:
        """For GET /metrics: counts only, never text."""
        raise NotImplementedError


class ReviewQueue(BaseReviewQueue):
    def __init__(self) -> None:
        self._items: dict[str, ReviewItem] = {}
        self._lock = threading.Lock()

    def add(self, item: ReviewItem) -> None:
        with self._lock:
            self._items.setdefault(item.item_id, item)  # the same request is never queued twice

    def open_items(self, limit: int = 50) -> list[ReviewItem]:
        with self._lock:
            waiting = [i for i in self._items.values() if i.status == "open"]
        waiting.sort(key=lambda i: (priority_rank(i.priority), i.held_at))
        return waiting[:limit]

    def get(self, item_id: str) -> ReviewItem:
        with self._lock:
            item = self._items.get(item_id)
        if item is None:
            raise ReviewError("not_found")
        return item

    def decide(self, item_id: str, decision: str, analyst: str, note: Optional[str] = None) -> ReviewItem:
        check_decision(decision)
        with self._lock:  # check and write under one lock: two analysts cannot both decide
            item = self._items.get(item_id)
            if item is None:
                raise ReviewError("not_found")
            if item.status != "open":
                raise ReviewError("already_decided")
            decided = replace(item, status=decision, decided_by=analyst, decided_at=now(), note=note)
            self._items[item_id] = decided
        return decided

    def stats(self) -> dict:
        with self._lock:
            items = list(self._items.values())
        waiting = [i for i in items if i.status == "open"]
        return {
            "open": len(waiting),
            "oldest_open_seconds": round(max(seconds_since(i.held_at) for i in waiting)) if waiting else None,
            "approved": sum(i.status == "approve" for i in items),
            "rejected": sum(i.status == "reject" for i in items),
        }
