"""Classifier Agent (LLM, structured output): understand what the customer needs."""
from langchain_core.messages import HumanMessage, SystemMessage

from agentic.agents.common import account_name, context_block, llm, transcript
from agentic.observability import log_event
from agentic.state import Classification

SYSTEM_PROMPT = """You are the ticket classifier of UDA-Hub, the support system for {account}.
Classify the customer's LATEST message. Use the earlier conversation only as context
(e.g. "yes", "the second one" or an email address continue the previous topic).

Categories:
- login_access: cannot log in, password reset, reset email not arriving
- subscription: what the plan includes, tiers, monthly quota, pause, cancel, upgrade or downgrade
- billing_refund: refunds, charges, double charges, failed payments, money back
- reservation: booking, cancelling or changing reservations, no-shows, late arrival, guests, QR code of a booking
- experience_info: which experiences exist, where and when, premium or not, accessibility at venues
- account_status: blocked or suspended account, changing email or profile, privacy and data deletion
- technical_issue: the app crashes, freezes, bugs, QR code not loading
- general_question: any other question about {account} or how support works
- small_talk: only greetings, thanks or goodbye, with no request
- other: unrelated to {account}, or impossible to understand

Field rules:
- needs_account_data: true when the answer depends on THIS customer's own records or needs an
  action on their account: "my reservations", "how many do I have left", "what does MY plan
  include", "is my subscription active", "book/cancel X for me", "what's on in Rio next week".
  ANY request to book, reserve, cancel or change something for the customer is true.
  False for general how-to or policy questions ("how do I cancel?", "what is included in a
  subscription?") and for login or password problems (those are solved with how-to steps).
- Earlier tickets in the context are closed background: classify the current request on its own.
- requests_human: true ONLY if the customer literally asks to talk to a person, human or agent.
  A difficult problem, a complaint or "any update?" is not a request for a human.
- confidence: below 0.5 when the message is vague (e.g. "it doesn't work", "help") and the
  conversation does not make it clear; above 0.8 when the need is obvious.
- summary: one neutral sentence, no names, emails or ids.

Known context about the customer:
{context}"""


def classifier_node(state) -> dict:
    prompt = [
        SystemMessage(SYSTEM_PROMPT.format(account=account_name(state), context=context_block(state))),
        HumanMessage(f"Conversation so far:\n{transcript(state)}\n\nClassify the latest customer message."),
    ]
    result: Classification = llm().with_structured_output(Classification).invoke(prompt)
    classification = result.model_dump()
    classification["confidence"] = min(max(float(classification["confidence"]), 0.0), 1.0)
    log_event("classifier.result", state.get("ticket_id"), **classification)
    return {"classification": classification}
