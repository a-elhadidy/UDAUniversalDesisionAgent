"""Intake (deterministic): turn an incoming message into a ticket with context.

- loads the ticket from udahub.db, or creates it (thread_id = ticket_id);
- restores earlier messages from the DB when the checkpointer has none (after a restart);
- stores the new customer message right away (audit trail);
- loads the customer's profile from the account's system and their long-term memory.
"""
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from agentic.config import DEFAULT_ACCOUNT_ID, DEFAULT_CHANNEL
from agentic.observability import log_event
from agentic.tools.registry import get_integration
from agentic.tools.udahub_tools import (
    create_ticket, link_ticket_to_customer, load_ticket, recall_customer_memory, save_messages,
)


def intake_node(state, config: RunnableConfig) -> dict:
    cfg = (config or {}).get("configurable", {})
    ticket_id = state.get("ticket_id") or cfg.get("thread_id")
    if not ticket_id:
        raise ValueError("A thread_id (the ticket id) is required in config['configurable'].")
    account_id = state.get("account_id") or cfg.get("account_id") or DEFAULT_ACCOUNT_ID
    channel = state.get("channel") or cfg.get("channel") or DEFAULT_CHANNEL
    external_user_id = state.get("external_user_id") or cfg.get("external_user_id")
    integration = get_integration(account_id)

    messages = state.get("messages", [])
    is_new_human = bool(messages) and isinstance(messages[-1], HumanMessage)
    updates: dict = {}
    first_turn = not state.get("ticket_id")
    ticket_status = state.get("ticket_status", "open")

    if first_turn:
        stored = load_ticket(ticket_id)
        if stored:
            external_user_id = stored["external_user_id"] or external_user_id
            ticket_status = stored["status"]
            history = [HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"])
                       for m in stored["messages"] if m["role"] in ("user", "ai", "agent")]
            if history:
                updates["messages"] = [RemoveMessage(id=REMOVE_ALL_MESSAGES), *history, *messages]
            if stored["external_user_id"] is None and external_user_id:
                snapshot = integration.get_customer_snapshot(external_user_id)
                link_ticket_to_customer(ticket_id, account_id, external_user_id,
                                        snapshot["name"] if snapshot else external_user_id)
        else:
            snapshot = integration.get_customer_snapshot(external_user_id)
            create_ticket(ticket_id, account_id, channel, external_user_id if snapshot else None,
                          snapshot["name"] if snapshot else None)
            ticket_status = "open"
        if not messages and not stored:
            raise ValueError("No message to process and no stored ticket with this id.")

    if is_new_human:
        save_messages(ticket_id, [("user", messages[-1].content)])
        if ticket_status != "escalated":
            ticket_status = "in_progress"

    customer = integration.get_customer_snapshot(external_user_id)
    memory = recall_customer_memory(account_id, external_user_id, exclude_ticket_id=ticket_id)

    log_event("intake.loaded", ticket_id, account_id=account_id, channel=channel,
              customer_known=customer is not None, status=ticket_status, first_turn=first_turn,
              pending_action=bool(state.get("pending_action")))
    return {
        **updates,
        "ticket_id": ticket_id,
        "account_id": account_id,
        "channel": channel,
        "external_user_id": external_user_id,
        "customer": customer,
        "long_term_memory": memory,
        "ticket_status": ticket_status,
        "is_new_human_message": is_new_human,
        "clarification_count": state.get("clarification_count", 0),
        "failed_resolutions": state.get("failed_resolutions", 0),
    }


def route_after_intake(state) -> str:
    """Short-cuts for multi-turn tickets; otherwise classify."""
    if state.get("ticket_status") == "escalated":
        return "escalation"
    if state.get("pending_action"):
        return "account_operations"
    return "classifier"
