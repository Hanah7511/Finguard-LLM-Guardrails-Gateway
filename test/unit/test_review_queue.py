"""Tests for the review queue storage and policy v1.16.0 (part A). All keys and text are made up.

Part B (the hook that fills the queue, and the REST routes) adds its own tests below these.

Run:  python -m pytest test/unit/test_review_queue.py -v
"""
from __future__ import annotations

import threading
from dataclasses import replace
from datetime import timedelta

import pytest
from pydantic import SecretStr, ValidationError

from src.config.policy_loader import load_policy
from src.config.settings import get_settings
from src.core.orchestrator import AccessDenied, Orchestrator
from src.core.review_queue import ReviewError, ReviewItem, ReviewQueue, now
from src.core.sanctions_screener import SanctionsScreener
from src.monitoring.decision_logger import DecisionLogger
from src.monitoring.telemetry import Decision, GuardrailDecision
from src.output_guardrails.grounding.base import Grounder, GroundingResult, GroundingVerdict

POLICY = load_policy("1.16.0")
API_KEY = "test-app-key-not-a-real-secret"
KEYS = {"investigation_agent": "test-key-investigation-0001", "summarization_agent": "test-key-summarization-0003"}


def item(item_id: str, priority: str = "MEDIUM", minutes_ago: int = 0, **changes) -> ReviewItem:
    base = ReviewItem(
        item_id=item_id, event="validate", case_id="CASE-001", layer="input.attack_classifier",
        reason="input.attack_classifier: score=0.62", priority=priority, masked_text="Wire funds to [IBAN_CODE_1]",
        held_at=now() - timedelta(minutes=minutes_ago),
    )
    return replace(base, **changes)


# ── the in-memory queue ─────────────────────────────────────────────

def test_most_serious_first_then_oldest():
    q = ReviewQueue()
    q.add(item("low-old", "LOW", minutes_ago=90))
    q.add(item("medium-new", "MEDIUM", minutes_ago=1))
    q.add(item("medium-old", "MEDIUM", minutes_ago=30))
    q.add(item("critical", "CRITICAL", minutes_ago=0))
    assert [i.item_id for i in q.open_items()] == ["critical", "medium-old", "medium-new", "low-old"]
    assert [i.item_id for i in q.open_items(limit=2)] == ["critical", "medium-old"]


def test_one_decision_per_item_and_it_leaves_the_open_list():
    q = ReviewQueue()
    q.add(item("r1"))
    decided = q.decide("r1", "reject", "primary", "real attack")
    assert (decided.status, decided.decided_by, decided.note) == ("reject", "primary", "real attack")
    assert decided.decided_at is not None
    assert q.open_items() == []
    with pytest.raises(ReviewError, match="already_decided"):
        q.decide("r1", "approve", "primary")
    assert q.get("r1").status == "reject"  # the first answer stands


def test_unknown_item_and_unknown_decision_are_refused():
    q = ReviewQueue()
    q.add(item("r1"))
    with pytest.raises(ReviewError, match="not_found"):
        q.decide("nope", "approve", "primary")
    with pytest.raises(ReviewError, match="not_found"):
        q.get("nope")
    with pytest.raises(ValueError):
        q.decide("r1", "maybe", "primary")
    assert q.get("r1").status == "open"


def test_the_same_request_is_queued_once():
    q = ReviewQueue()
    q.add(item("r1", reason="first"))
    q.add(item("r1", reason="second"))
    assert [i.reason for i in q.open_items()] == ["first"]


def test_two_analysts_at_once_only_one_wins():
    q = ReviewQueue()
    q.add(item("r1"))
    results: list[str] = []

    def answer(decision: str) -> None:
        try:
            q.decide("r1", decision, "primary")
            results.append("ok")
        except ReviewError as exc:
            results.append(str(exc))

    threads = [threading.Thread(target=answer, args=(d,)) for d in ("approve", "reject") * 5]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count("ok") == 1
    assert results.count("already_decided") == 9


def test_stats_count_only():
    q = ReviewQueue()
    assert q.stats() == {"open": 0, "oldest_open_seconds": None, "approved": 0, "rejected": 0}
    q.add(item("a", minutes_ago=10))
    q.add(item("b", minutes_ago=2))
    q.add(item("c"))
    q.decide("a", "approve", "primary")
    q.decide("b", "reject", "primary")
    stats = q.stats()
    assert (stats["open"], stats["approved"], stats["rejected"]) == (1, 1, 1)
    assert 0 <= stats["oldest_open_seconds"] < 60  # "a" was older, but it is decided


def test_to_dict_shows_waiting_time_only_while_open():
    q = ReviewQueue()
    q.add(item("r1", minutes_ago=5))
    assert 290 <= q.get("r1").to_dict()["waiting_seconds"] <= 310
    assert q.decide("r1", "approve", "primary").to_dict()["waiting_seconds"] is None


# ── policy v1.16.0 ──────────────────────────────────────────────────

def test_policy_turns_the_queue_on_with_sanctions_first():
    cfg = POLICY.review_queue
    assert cfg.enabled and cfg.allowed_analysts == ["primary"]
    assert cfg.priority_by_layer["compliance.sanctions"] == "CRITICAL"
    assert not load_policy("1.15.0").review_queue.enabled  # older policies keep it off


def test_policy_refuses_a_queue_without_analysts():
    data = POLICY.model_dump()
    data["review_queue"]["allowed_analysts"] = []
    with pytest.raises(ValidationError, match="review_queue needs at least one allowed analyst"):
        type(POLICY).model_validate(data)


def test_policy_refuses_an_unknown_priority():
    data = POLICY.model_dump()
    data["review_queue"]["default_priority"] = "URGENT"
    with pytest.raises(ValidationError):
        type(POLICY).model_validate(data)


# ── analyst keys are shared, permissions are not ────────────────────

def orchestrator(policy, analyst_keys) -> Orchestrator:
    settings = get_settings().model_copy(update={"finguard_api_key": SecretStr(API_KEY)})
    test_list = SanctionsScreener.from_policy(settings.sanctions_test_list_path, policy.sanctions_screening, "test")

    class FakeGrounder(Grounder):
        method = "fake"

        def score(self, source, claim):
            return GroundingResult(GroundingVerdict.GROUNDED, 1.0, 0.0, 0.0, self.method)

    return Orchestrator(
        policy, settings, sanctions=test_list, grounder=FakeGrounder(), audit=DecisionLogger(None),
        agent_keys=KEYS, analyst_keys=analyst_keys,
    )


def policy_with(queue_analysts, release_analysts):
    data = POLICY.model_dump()
    data["review_queue"]["allowed_analysts"] = queue_analysts
    data["analyst_release"]["allowed_analysts"] = release_analysts
    return type(POLICY).model_validate(data)


def test_a_queue_only_analyst_cannot_release_real_values():
    policy = policy_with(["reviewer"], ["primary"])
    orch = orchestrator(policy, {"primary": "key-primary-not-a-real-secret", "reviewer": "key-reviewer-not-a-real-secret"})
    with pytest.raises(AccessDenied, match="invalid_analyst_key"):
        orch.handle_release("CASE-001", "report", "key-reviewer-not-a-real-secret")


def test_the_door_refuses_to_start_without_a_queue_analyst_key():
    policy = policy_with(["reviewer"], ["primary"])
    orch = orchestrator(policy, {"primary": "key-primary-not-a-real-secret"})
    with pytest.raises(RuntimeError, match="review_queue needs a key for one of: reviewer"):
        orch.require_analyst_key_is_set()


def test_memory_mode_gives_the_orchestrator_an_empty_queue():
    orch = orchestrator(POLICY, {"primary": "key-primary-not-a-real-secret"})
    assert isinstance(orch.review_queue, ReviewQueue)
    assert orch.review_queue.stats()["open"] == 0


# ── part B, step 1: held requests fill the queue ────────────────────

def test_a_held_request_waits_in_the_queue_with_its_text_masked():
    orch = orchestrator(POLICY, {"primary": "key-primary-not-a-real-secret"})
    held = GuardrailDecision(layer="input.attack_classifier", decision=Decision.ESCALATE,
                             reasoning_trace="score=0.62", policy_version=POLICY.policy_metadata.version)
    request_id = orch._audit("validate", [held], "CASE-001", held_text="Send it to jane.doe@example.com")
    item = orch.review_queue.get(request_id)
    assert (item.status, item.priority, item.layer) == ("open", "MEDIUM", "input.attack_classifier")
    assert item.reason == "input.attack_classifier: score=0.62"
    assert "jane.doe@example.com" not in item.masked_text and "[EMAIL_ADDRESS_1]" in item.masked_text


def test_the_most_serious_holding_layer_sets_the_priority():
    orch = orchestrator(POLICY, {"primary": "key-primary-not-a-real-secret"})
    v = POLICY.policy_metadata.version
    decisions = [
        GuardrailDecision(layer="output.confidence_gate", decision=Decision.ESCALATE, reasoning_trace="low", policy_version=v),
        GuardrailDecision(layer="compliance.sanctions", decision=Decision.ESCALATE, reasoning_trace="matches=1", policy_version=v),
    ]
    item = orch.review_queue.get(orch._audit("screen", decisions, "CASE-001"))
    assert (item.priority, item.layer) == ("CRITICAL", "compliance.sanctions")
    assert item.masked_text is None  # no text was given


@pytest.mark.parametrize("decision", [Decision.PASS, Decision.BLOCK])
def test_allowed_or_blocked_requests_are_not_queued(decision):
    orch = orchestrator(POLICY, {"primary": "key-primary-not-a-real-secret"})
    v = POLICY.policy_metadata.version
    decisions = [
        GuardrailDecision(layer="input.attack_classifier", decision=Decision.ESCALATE, reasoning_trace="x", policy_version=v),
        GuardrailDecision(layer="input.injection", decision=decision, reasoning_trace="y", policy_version=v),
    ]
    request_id = orch._audit("validate", decisions if decision is Decision.BLOCK else decisions[1:], None)
    with pytest.raises(ReviewError, match="not_found"):
        orch.review_queue.get(request_id)


def test_every_request_counted_as_held_is_in_the_queue():
    orch = orchestrator(POLICY, {"primary": "key-primary-not-a-real-secret"})
    v = POLICY.policy_metadata.version
    for i in range(3):
        held = GuardrailDecision(layer="input.attack_classifier", decision=Decision.ESCALATE, reasoning_trace=f"{i}", policy_version=v)
        orch._audit("validate", [held], None)
    assert orch.metrics.snapshot()["requests"]["held_for_review"] == orch.review_queue.stats()["open"] == 3


def test_the_text_never_reaches_the_audit_log():
    records = []

    class Capture(DecisionLogger):
        def log(self, record):
            records.append(super().log(record))
            return records[-1]

    orch = orchestrator(POLICY, {"primary": "key-primary-not-a-real-secret"})
    orch.audit = Capture(None)
    held = GuardrailDecision(layer="input.attack_classifier", decision=Decision.ESCALATE,
                             reasoning_trace="score=0.62", policy_version=POLICY.policy_metadata.version)
    orch._audit("validate", [held], None, held_text="a secret sentence")
    assert "a secret sentence" not in str(records)


# ── part B, step 2: the analyst's two routes ────────────────────────

ANALYST_KEY = "key-primary-not-a-real-secret"
BOTH = {"X-API-Key": API_KEY, "X-Analyst-Key": ANALYST_KEY}


def hold(orch: Orchestrator, layer: str = "input.attack_classifier", text: str = "Send it to jane.doe@example.com",
         case_id: str = "CASE-001") -> str:
    d = GuardrailDecision(layer=layer, decision=Decision.ESCALATE, reasoning_trace="score=0.62",
                          policy_version=POLICY.policy_metadata.version)
    return orch._audit("validate", [d], case_id, held_text=text)


@pytest.fixture
def rest():
    from fastapi.testclient import TestClient
    from src.api.main import app
    from src.core.orchestrator import get_orchestrator

    orch = orchestrator(POLICY, {"primary": ANALYST_KEY})
    app.dependency_overrides[get_orchestrator] = lambda: orch
    yield TestClient(app), orch
    app.dependency_overrides.clear()


def test_the_analyst_sees_open_items_most_serious_first(rest):
    client, orch = rest
    medium = hold(orch)
    critical = hold(orch, layer="compliance.sanctions", text="")
    r = client.get("/review-queue", headers=BOTH)
    assert r.status_code == 200 and r.headers["Cache-Control"] == "no-store"
    body = r.json()
    assert [i["item_id"] for i in body["items"]] == [critical, medium]
    assert "jane.doe@example.com" not in r.text
    assert body["stats"]["open"] == 2


@pytest.mark.parametrize("headers", [{"X-API-Key": API_KEY}, {"X-API-Key": API_KEY, "X-Analyst-Key": "wrong-key-xxxxxxxxxxxx"}])
def test_no_analyst_key_no_queue(rest, headers):
    client, orch = rest
    hold(orch)
    assert client.get("/review-queue", headers=headers).status_code == 401
    r = client.post(f"/review-queue/{hold(orch)}/decide", json={"decision": "approve"}, headers=headers)
    assert r.status_code == 401
    assert orch.review_queue.stats()["approved"] == 0


def test_an_agent_key_is_not_an_analyst_key(rest):
    client, orch = rest
    headers = {"X-API-Key": API_KEY, "X-Analyst-Key": KEYS["investigation_agent"]}
    assert client.get("/review-queue", headers=headers).status_code == 401


def test_decide_once_then_409(rest):
    client, orch = rest
    item_id = hold(orch)
    r = client.post(f"/review-queue/{item_id}/decide", json={"decision": "reject", "note": "real attack"}, headers=BOTH)
    assert r.status_code == 200
    assert (r.json()["item"]["status"], r.json()["item"]["decided_by"]) == ("reject", "primary")
    again = client.post(f"/review-queue/{item_id}/decide", json={"decision": "approve"}, headers=BOTH)
    assert (again.status_code, again.json()["detail"]) == (409, "already_decided")
    assert client.get("/review-queue", headers=BOTH).json()["items"] == []


def test_unknown_item_404_and_bad_answer_422(rest):
    client, orch = rest
    assert client.post("/review-queue/REQ-NOPE/decide", json={"decision": "approve"}, headers=BOTH).status_code == 404
    assert client.post(f"/review-queue/{hold(orch)}/decide", json={"decision": "maybe"}, headers=BOTH).status_code == 422


def test_a_long_note_is_refused_and_nothing_is_decided(rest):
    client, orch = rest
    item_id = hold(orch)
    r = client.post(f"/review-queue/{item_id}/decide", json={"decision": "approve", "note": "x" * 501}, headers=BOTH)
    assert (r.status_code, r.json()["detail"]) == (422, "note_too_long")
    assert orch.review_queue.get(item_id).status == "open"


def test_personal_data_in_the_note_is_masked(rest):
    client, orch = rest
    item_id = hold(orch)
    r = client.post(f"/review-queue/{item_id}/decide",
                    json={"decision": "approve", "note": "Customer jane.doe@example.com asked this"}, headers=BOTH)
    assert "jane.doe@example.com" not in r.text
    assert "[EMAIL_ADDRESS_1]" in orch.review_queue.get(item_id).note  # the same token as in the held text


def test_metrics_show_the_queue(rest):
    client, orch = rest
    hold(orch)
    client.post(f"/review-queue/{hold(orch)}/decide", json={"decision": "approve"}, headers=BOTH)
    m = client.get("/metrics", headers=BOTH).json()
    assert (m["review_queue"]["open"], m["review_queue"]["approved"]) == (1, 1)
    prom = client.get("/metrics/prometheus", headers=BOTH).text
    assert "finguard_review_queue_open 1" in prom
    assert 'finguard_review_decisions{decision="approve"} 1' in prom


def test_agents_cannot_reach_the_queue():
    """Deliberately not an MCP tool: an agent must never decide its own held request."""
    from src.mcp_server import server
    source = open(server.__file__, encoding="utf-8").read()
    assert "handle_review" not in source and "review_queue" not in source
