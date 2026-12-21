"""Escalation Agent (LLM, structured output): hand the ticket to a human cleanly.

- priority is decided in code (assign_priority), not by the LLM;
- the LLM writes the summary for the human team and the reply to the customer,
  quoting response times from the knowledge base;
- if the ticket is already escalated, the new message is only acknowledged.
"""
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agentic.agents.common import STYLE_RULES, account_name, context_block, last_customer_message, llm, transcript
from agentic.observability import log_event
from agentic.state import EscalationNote
from agentic.tools.mcp_client import call_mcp
from agentic.tools.udahub_tools import escalate_ticket, save_messages

REASON_TEXT = {
    "human_requested": "the customer asked for a human",
    "refund_request": "refund requests need approval by a support lead",
    "blocked_account": "the account is blocked and only the account security team can review it",
    "sensitive": "the message contains a sensitive matter (legal, safety or abuse)",
    "repeat_failure": "earlier answers did not solve the problem",
    "unclear_request": "the request stayed unclear after clarifying questions",
    "tool_failure": "a system error prevented the action",
    "cannot_resolve": "the knowledge base and tools could not resolve the request",
    "low_confidence": "the drafted answer was not reliable enough to send",
}

SYSTEM_PROMPT = """You hand {account} support tickets over to the human support team.
Reason for escalation: {reason_text}.
Priority: {priority}.

Write:
- summary: 3-5 lines for the human agent: who the customer is, what they need, what was already
  tried in the conversation, and what is needed from the team. Include the relevant account facts.
- suggested_next_step: one concrete action for the human agent.
- customer_reply: a short, empathetic message that first acknowledges their specific issue, then
  says their case was passed to the team, that they will not need to repeat themselves, and when
  to expect an answer (use the response times below that fit this case). Do not copy the example
  phrasing word for word. Do not promise any outcome (no refund or unblock promises).
{style}

Support response times (from the knowledge base):
{response_times}

Known context about the customer:
{context}"""


def assign_priority(state, reason: str) -> str:
    c = state.get("classification") or {}
    customer = state.get("customer") or {}
    paying = ((customer.get("subscription") or {}).get("status") == "active")
    urgent = c.get("urgency") == "high"
    if urgent and (c.get("sentiment") == "angry" or (customer.get("is_blocked") and paying)):
        return "P1"
    if urgent or reason in {"refund_request", "blocked_account", "tool_failure", "sensitive", "repeat_failure"}:
        return "P2"
    return "P3"


def _response_times(account_id: str) -> str:
    try:
        result = call_mcp("udahub", "search_knowledge",
                          {"account_id": account_id, "query": "contacting human support response times"})
        articles = result["data"]["articles"] if result["ok"] else []
        return articles[0]["content"] if articles else "Not available."
    except Exception:
        return "Not available."


def escalation_node(state) -> dict:
    ticket_id = state["ticket_id"]

    if state.get("ticket_status") == "escalated":
        save_messages(ticket_id, [("system", f"Customer added while escalated: {last_customer_message(state)}")])
        reply = ("Thanks for the extra details. I've added them to your case, which is already with our "
                 "support team, so you won't need to repeat anything. They'll reply to you by email and "
                 "in the app under 'Help' > 'My Tickets'.")
        log_event("escalation.acknowledged", ticket_id)
        return {"messages": [AIMessage(reply)], "ticket_status": "escalated"}

    reason = state.get("route_reason") or "cannot_resolve"
    priority = assign_priority(state, reason)
    prompt = [
        SystemMessage(SYSTEM_PROMPT.format(
            account=account_name(state), reason_text=REASON_TEXT.get(reason, reason), priority=priority,
            style=STYLE_RULES, response_times=_response_times(state["account_id"]), context=context_block(state))),
        HumanMessage(f"Conversation so far:\n{transcript(state, n=10)}"),
    ]
    note: EscalationNote = llm().with_structured_output(EscalationNote).invoke(prompt)
    escalate_ticket(ticket_id, reason, priority, note.summary, note.suggested_next_step)

    escalation = {"reason": reason, "priority": priority, **note.model_dump()}
    log_event("escalation.created", ticket_id, reason=reason, priority=priority)
    return {"messages": [AIMessage(note.customer_reply)], "escalation": escalation,
            "ticket_status": "escalated", "pending_action": None}
