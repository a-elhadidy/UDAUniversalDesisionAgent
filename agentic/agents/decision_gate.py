"""Decision gate (deterministic): send the resolver's answer, or escalate.

Checks the Resolution against the confidence thresholds in config.py. Only an
answer that passes the gate is sent to the customer.
"""
import re

from langchain_core.messages import AIMessage

from agentic.config import RESOLUTION_MIN_CONFIDENCE, RESOLUTION_MIN_CONFIDENCE_FALLBACK
from agentic.observability import log_event


PLACEHOLDER = re.compile(r"\[(insert|add|your|customer|specific)[^\]]*\]", re.IGNORECASE)


def evaluate_resolution(resolution: dict) -> tuple[str, str, str | None]:
    """Returns (next node, reason, new ticket status)."""
    if resolution.get("tool_errors"):
        return "escalation", "tool_failure", None
    if PLACEHOLDER.search(resolution.get("answer", "")):
        return "escalation", "low_confidence", None  # a template answer must never reach a customer
    if resolution["status"] == "needs_customer_info":
        return "respond", "needs_customer_info", "awaiting_customer"
    if resolution["status"] == "cannot_resolve":
        return "escalation", "cannot_resolve", None
    threshold = (RESOLUTION_MIN_CONFIDENCE_FALLBACK if resolution.get("retrieval_mode") == "keyword"
                 else RESOLUTION_MIN_CONFIDENCE)
    if resolution["confidence"] < threshold:
        return "escalation", "low_confidence", None
    return "respond", "confident_resolution", "resolved"


def decision_gate_node(state) -> dict:
    resolution = state["resolution"]
    route, reason, status = evaluate_resolution(resolution)
    log_event("gate.decision", state.get("ticket_id"), route=route, reason=reason,
              resolver=resolution.get("agent"), status=resolution["status"],
              confidence=resolution["confidence"])
    if route == "respond":
        return {"route": "memory_writer", "route_reason": reason, "ticket_status": status,
                "clarification_count": 0, "messages": [AIMessage(resolution["answer"])]}
    return {"route": "escalation", "route_reason": reason}


def route_after_gate(state) -> str:
    return state["route"]
