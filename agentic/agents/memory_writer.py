"""Memory Writer: persist the turn to long-term memory (every path ends here).

- saves the assistant's reply to ticket_messages and updates ticket_metadata;
- when a ticket is resolved or escalated, stores a resolution summary in customer_memory
  and makes resolved cases searchable for future tickets (anonymised);
- extracts lasting preferences the customer stated (language, interests, ...).
"""
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agentic.agents.common import last_customer_message, llm
from agentic.observability import log_event
from agentic.tools.knowledge import add_past_ticket
from agentic.tools.udahub_tools import save_customer_memory, save_messages, update_ticket


class Preference(BaseModel):
    key: Literal["language", "contact_channel", "interests", "accessibility", "other"]
    value: str = Field(description="Short value, e.g. 'Portuguese', 'email', 'samba, live music'.")


class Preferences(BaseModel):
    items: list[Preference] = Field(description="Empty when the message states no lasting preference.")


PREFERENCE_PROMPT = """Extract lasting personal preferences the customer EXPLICITLY states about
themselves: preferred language, preferred contact channel, interests (kinds of experiences they
say they like), accessibility needs. Only statements like "I prefer...", "please always...",
"I love...", "I use a wheelchair". Most messages contain none: return an empty list.

NOT preferences: booking or cancelling an event, asking about an event, giving an email
address or other details, complaints, thanks.
If the customer writes in a language other than English, record language as that language."""


def _anonymise(text: str, customer: dict | None) -> str:
    if customer:
        for part in [customer["name"], *customer["name"].split()]:
            text = text.replace(part, "the customer")
        text = text.replace(customer.get("email", "") or "\0", "<email>")
    return text


def _extract_preferences(message: str) -> list[Preference]:
    try:
        result = llm().with_structured_output(Preferences).invoke(
            [SystemMessage(PREFERENCE_PROMPT), HumanMessage(message)])
        return result.items
    except Exception as exc:
        log_event("memory.preference_error", error=repr(exc))
        return []


def memory_writer_node(state) -> dict:
    ticket_id, account_id = state["ticket_id"], state["account_id"]
    external_user_id = state.get("external_user_id")
    status = state.get("ticket_status", "in_progress")
    classification = state.get("classification") or {}
    category = classification.get("category")

    last = state["messages"][-1] if state.get("messages") else None
    if isinstance(last, AIMessage):
        save_messages(ticket_id, [("ai", last.content)])

    tags = [category] if category and category not in ("small_talk", "other") else []
    update_ticket(ticket_id, status=status,
                  main_issue_type=category if tags else None, add_tags=tags)

    saved = []
    if status in ("resolved", "escalated") and category not in (None, "small_talk"):
        resolution = state.get("resolution") or {}
        if status == "escalated":
            esc = state.get("escalation") or {}
            outcome = f"escalated to human support ({esc.get('reason', 'unknown')}, {esc.get('priority', '')})"
        else:
            done = "; ".join(resolution.get("actions_taken") or [])
            outcome = f"resolved: {done or 'answered'}. Answer given: {resolution.get('answer', '')[:400]}"
        summary = f"[{category}] {classification.get('summary', '')} -> {outcome}"
        if save_customer_memory(account_id, external_user_id, "resolution", ticket_id, summary, ticket_id):
            saved.append("resolution")
        if status == "resolved" and resolution.get("grounded"):
            add_past_ticket(account_id, ticket_id, _anonymise(summary, state.get("customer")))

    if state.get("is_new_human_message") and state.get("customer"):
        for pref in _extract_preferences(last_customer_message(state)):
            if save_customer_memory(account_id, external_user_id, "preference", pref.key, pref.value, ticket_id):
                saved.append(f"preference:{pref.key}")

    log_event("memory.saved", ticket_id, status=status, category=category, saved=saved)
    return {"ticket_status": status}
