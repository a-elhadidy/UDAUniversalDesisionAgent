"""Shared graph state and the structured outputs the agents produce.

Structured outputs are pydantic models (validated LLM output). They are stored
in the state as plain dicts (`model_dump()`), which keeps the checkpointer
simple and the state easy to print.
"""
from typing import Literal

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field

Category = Literal[
    "login_access", "subscription", "billing_refund", "reservation",
    "experience_info", "account_status", "technical_issue",
    "general_question", "small_talk", "other",
]

TicketStatus = Literal["open", "in_progress", "awaiting_customer", "resolved", "escalated"]


class Classification(BaseModel):
    """Classifier Agent output: what the customer needs."""
    category: Category
    urgency: Literal["low", "medium", "high"]
    sentiment: Literal["positive", "neutral", "negative", "angry"]
    summary: str = Field(description="One sentence restating the customer's need. No names, emails or ids.")
    requests_human: bool = Field(description="The customer explicitly asks for a human, person or agent.")
    needs_account_data: bool = Field(
        description="Answering needs THIS customer's records or an action on their account "
                    "(their plan, quota, reservations, booking or cancelling).")
    is_sensitive: bool = Field(description="Legal threats, safety issues, harassment or abuse.")
    previous_answer_failed: bool = Field(
        description="The customer says an earlier answer in this conversation did not work.")
    confidence: float = Field(description="How sure you are about the category, 0 to 1.")


class Resolution(BaseModel):
    """Output of the resolver agents (Knowledge Resolver, Account Operations)."""
    answer: str = Field(description="The message to send to the customer.")
    status: Literal["resolved", "answered", "needs_customer_info", "cannot_resolve"] = Field(
        description="resolved: an action was completed. answered: question fully answered. "
                    "needs_customer_info: you asked the customer something (incl. confirmation). "
                    "cannot_resolve: you could not help with the available information or tools.")
    confidence: float = Field(description="How confident you are the answer is correct and complete.")
    sources: list[str] = Field(description="Titles of knowledge articles or names of tools you relied on.")


class EscalationNote(BaseModel):
    """Escalation Agent output: the hand-off for a human and the reply to the customer."""
    summary: str = Field(description="3-5 lines for the human agent: who, what, what was tried, what is needed.")
    suggested_next_step: str = Field(description="What the human agent should do next.")
    customer_reply: str = Field(description="Empathetic message to the customer. No promises about the outcome.")


class UDAHubState(MessagesState):
    # Ticket context (input metadata)
    ticket_id: str
    account_id: str
    channel: str
    external_user_id: str | None
    # Loaded by intake
    customer: dict | None
    long_term_memory: dict
    ticket_status: str
    is_new_human_message: bool
    # Produced during the run
    classification: dict | None
    route: str | None
    route_reason: str | None
    resolution: dict | None
    escalation: dict | None
    pending_action: dict | None
    clarification_count: int
    failed_resolutions: int
    retrieval_mode: str | None
