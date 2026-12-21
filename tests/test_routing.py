"""Decision logic without any LLM: supervisor rules, decision gate, priority, intake short-cuts."""
import pytest

from agentic.agents.decision_gate import evaluate_resolution
from agentic.agents.escalation import assign_priority
from agentic.agents.intake import route_after_intake
from agentic.agents.supervisor import decide_route, supervisor_node


def classification(**overrides) -> dict:
    base = {"category": "general_question", "urgency": "medium", "sentiment": "neutral",
            "summary": "test", "requests_human": False, "needs_account_data": False,
            "is_sensitive": False, "previous_answer_failed": False, "confidence": 0.9}
    return {**base, **overrides}


def state(customer=None, **kwargs) -> dict:
    c = kwargs.pop("classification", classification())
    return {"ticket_id": "t-test", "ticket_status": "in_progress", "classification": c,
            "customer": customer, "clarification_count": 0, "failed_resolutions": 0, **kwargs}


BLOCKED = {"name": "Alice", "is_blocked": True, "subscription": {"status": "active"}}
ACTIVE = {"name": "Bob", "is_blocked": False, "subscription": {"status": "active"}}


# --- Supervisor routing policy -------------------------------------------------

@pytest.mark.parametrize("st, expected", [
    (state(ticket_status="escalated"), ("escalation", "already_escalated")),
    (state(BLOCKED, classification=classification(category="login_access")), ("escalation", "blocked_account")),
    (state(ACTIVE, classification=classification(category="billing_refund")), ("escalation", "refund_request")),
    (state(ACTIVE, classification=classification(requests_human=True)), ("escalation", "human_requested")),
    (state(ACTIVE, classification=classification(is_sensitive=True)), ("escalation", "sensitive")),
    (state(ACTIVE, classification=classification(category="small_talk")), ("clarify", "small_talk")),
    (state(ACTIVE, classification=classification(confidence=0.4)), ("clarify", "low_classification_confidence")),
    (state(ACTIVE, classification=classification(category="other")), ("clarify", "low_classification_confidence")),
    (state(ACTIVE, classification=classification(confidence=0.4), clarification_count=2),
     ("escalation", "unclear_request")),
    (state(ACTIVE, classification=classification(category="reservation", needs_account_data=True)),
     ("account_operations", "account_specific")),
    (state(ACTIVE, classification=classification(category="login_access")), ("knowledge_resolver", "knowledge_question")),
])
def test_supervisor_rules(st, expected):
    assert decide_route(st) == expected


def test_blocked_account_wins_over_human_request():
    st = state(BLOCKED, classification=classification(category="login_access", requests_human=True))
    assert decide_route(st) == ("escalation", "blocked_account")


def test_blocked_customer_with_non_account_issue_is_still_served():
    st = state(BLOCKED, classification=classification(category="technical_issue"))
    assert decide_route(st) == ("knowledge_resolver", "knowledge_question")


def test_refund_is_escalated_even_when_confident_and_account_specific():
    st = state(ACTIVE, classification=classification(category="billing_refund", needs_account_data=True, confidence=1.0))
    assert decide_route(st)[0] == "escalation"


def test_second_failed_answer_escalates():
    first = supervisor_node(state(ACTIVE, classification=classification(previous_answer_failed=True)))
    assert first["failed_resolutions"] == 1 and first["route"] != "escalation"
    second = supervisor_node(state(ACTIVE, classification=classification(previous_answer_failed=True),
                                   failed_resolutions=1))
    assert (second["route"], second["route_reason"]) == ("escalation", "repeat_failure")


# --- Decision gate -------------------------------------------------------------

def resolution(**overrides) -> dict:
    base = {"answer": "Here is how...", "status": "answered", "confidence": 0.9, "sources": [],
            "tool_errors": [], "retrieval_mode": "embeddings"}
    return {**base, **overrides}


@pytest.mark.parametrize("res, expected", [
    (resolution(), ("respond", "confident_resolution", "resolved")),
    (resolution(status="needs_customer_info", confidence=0.3), ("respond", "needs_customer_info", "awaiting_customer")),
    (resolution(status="cannot_resolve"), ("escalation", "cannot_resolve", None)),
    (resolution(confidence=0.5), ("escalation", "low_confidence", None)),
    (resolution(tool_errors=["boom"]), ("escalation", "tool_failure", None)),
    (resolution(answer="Your plan includes [insert specific features here]."), ("escalation", "low_confidence", None)),
    (resolution(confidence=0.75, retrieval_mode="keyword"), ("escalation", "low_confidence", None)),
    (resolution(confidence=0.75), ("respond", "confident_resolution", "resolved")),
])
def test_decision_gate(res, expected):
    assert evaluate_resolution(res) == expected


# --- Escalation priority (decided in code, not by the LLM) ----------------------

@pytest.mark.parametrize("cls, customer, reason, expected", [
    (classification(urgency="high", sentiment="angry"), ACTIVE, "human_requested", "P1"),
    (classification(urgency="high"), BLOCKED, "blocked_account", "P1"),
    (classification(urgency="low"), BLOCKED, "blocked_account", "P2"),
    (classification(urgency="low"), ACTIVE, "refund_request", "P2"),
    (classification(urgency="high"), ACTIVE, "cannot_resolve", "P2"),
    (classification(urgency="low"), ACTIVE, "cannot_resolve", "P3"),
])
def test_priority(cls, customer, reason, expected):
    assert assign_priority({"classification": cls, "customer": customer}, reason) == expected


# --- Intake short-cuts for multi-turn tickets ------------------------------------

def test_intake_shortcuts():
    assert route_after_intake({"ticket_status": "escalated"}) == "escalation"
    assert route_after_intake({"ticket_status": "awaiting_customer", "pending_action": {"action": "x"}}) \
        == "account_operations"
    assert route_after_intake({"ticket_status": "in_progress"}) == "classifier"
