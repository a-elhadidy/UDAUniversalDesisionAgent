"""Clarify (LLM): ask ONE targeted question when the request is unclear, or answer small talk.

Two modes, chosen by the supervisor's route_reason:
- low_classification_confidence: ask a single question instead of guessing;
- small_talk: a short friendly reply (greeting, thanks, goodbye).
"""
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agentic.agents.common import STYLE_RULES, account_name, context_block, llm, transcript
from agentic.observability import log_event

CLARIFY_PROMPT = """You are a {account} support assistant. The customer's request is unclear.
Ask exactly ONE short question that helps identify what they need. When useful, offer two or
three likely options (for example logging in, a reservation, their subscription, the app).
Do not try to solve anything yet.
{style}

Known context about the customer:
{context}"""

SMALL_TALK_PROMPT = """You are a {account} support assistant. The customer sent a greeting,
thanks or goodbye. Reply in one or two friendly sentences and offer further help if it fits.
{style}

Known context about the customer:
{context}"""


def clarify_node(state) -> dict:
    small_talk = state.get("route_reason") == "small_talk"
    template = SMALL_TALK_PROMPT if small_talk else CLARIFY_PROMPT
    prompt = [
        SystemMessage(template.format(account=account_name(state), style=STYLE_RULES, context=context_block(state))),
        HumanMessage(f"Conversation so far:\n{transcript(state)}\n\nWrite your reply to the customer."),
    ]
    reply = llm().invoke(prompt).content

    if small_talk:
        previous = (state.get("resolution") or {}).get("status")
        status = "resolved" if previous in ("resolved", "answered") else "awaiting_customer"
        count = state.get("clarification_count", 0)
    else:
        status = "awaiting_customer"
        count = state.get("clarification_count", 0) + 1
    log_event("clarify.reply", state.get("ticket_id"), mode="small_talk" if small_talk else "clarify",
              clarification_count=count)
    return {"messages": [AIMessage(reply)], "ticket_status": status, "clarification_count": count}
