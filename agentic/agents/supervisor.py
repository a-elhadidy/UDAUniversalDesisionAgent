"""Supervisor (deterministic): the routing policy.

The LLM classifier says WHAT the ticket is; this module decides WHO handles it.
Rules are checked in order and the first match wins (see
agentic/design/03_routing_and_escalation.md, section 3.3). Each rule is a
pure function of the state, so the policy can be unit-tested without an LLM.
"""
from typing import Callable

from agentic.config import CLASSIFIER_MIN_CONFIDENCE, MAX_CLARIFICATIONS, MAX_FAILED_RESOLUTIONS
from agentic.observability import log_event

ACCOUNT_CATEGORIES_BLOCKED = {"login_access", "account_status", "reservation", "subscription"}

Route = tuple[str, str]  # (node, reason)


def _c(state) -> dict:
    return state.get("classification") or {}


def rule_already_escalated(state) -> Route | None:
    if state.get("ticket_status") == "escalated":
        return "escalation", "already_escalated"


def rule_human_requested(state) -> Route | None:
    if _c(state).get("requests_human"):
        return "escalation", "human_requested"


def rule_refund(state) -> Route | None:
    if _c(state).get("category") == "billing_refund":
        return "escalation", "refund_request"


def rule_blocked_account(state) -> Route | None:
    customer = state.get("customer") or {}
    if customer.get("is_blocked") and _c(state).get("category") in ACCOUNT_CATEGORIES_BLOCKED:
        return "escalation", "blocked_account"


def rule_sensitive(state) -> Route | None:
    if _c(state).get("is_sensitive"):
        return "escalation", "sensitive"


def rule_repeat_failure(state) -> Route | None:
    if _c(state).get("previous_answer_failed") and state.get("failed_resolutions", 0) > MAX_FAILED_RESOLUTIONS:
        return "escalation", "repeat_failure"


def rule_small_talk(state) -> Route | None:
    if _c(state).get("category") == "small_talk":
        return "clarify", "small_talk"


def rule_low_confidence(state) -> Route | None:
    c = _c(state)
    if c.get("confidence", 0) < CLASSIFIER_MIN_CONFIDENCE or c.get("category") == "other":
        if state.get("clarification_count", 0) < MAX_CLARIFICATIONS:
            return "clarify", "low_classification_confidence"
        return "escalation", "unclear_request"


def rule_account_specific(state) -> Route | None:
    if _c(state).get("needs_account_data"):
        return "account_operations", "account_specific"


def rule_knowledge(state) -> Route | None:
    return "knowledge_resolver", "knowledge_question"


RULES: list[Callable] = [
    rule_already_escalated,
    rule_blocked_account,       # before human_requested: the more specific reason helps the human team
    rule_refund,
    rule_human_requested,
    rule_sensitive,
    rule_repeat_failure,
    rule_small_talk,
    rule_low_confidence,
    rule_account_specific,
    rule_knowledge,
]


def decide_route(state) -> Route:
    for rule in RULES:
        decision = rule(state)
        if decision:
            return decision
    return "knowledge_resolver", "knowledge_question"


def supervisor_node(state) -> dict:
    failed = state.get("failed_resolutions", 0)
    if _c(state).get("previous_answer_failed"):
        failed += 1
    state = {**state, "failed_resolutions": failed}
    route, reason = decide_route(state)
    c = _c(state)
    log_event("supervisor.route", state.get("ticket_id"), route=route, reason=reason,
              category=c.get("category"), confidence=c.get("confidence"), urgency=c.get("urgency"))
    return {"route": route, "route_reason": reason, "failed_resolutions": failed}


def route_after_supervisor(state) -> str:
    return state["route"]
