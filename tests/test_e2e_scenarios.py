"""End-to-end scenarios through the whole graph with the real LLM.

These tests check behaviour (route, reason, ticket status, database effects, memory),
not the exact wording of the replies. Skipped without an API key.
"""
import uuid

import pytest
from langchain_core.messages import HumanMessage

from agentic.workflow import orchestrator

pytestmark = pytest.mark.e2e


class Ticket:
    """One conversation (thread_id = ticket id) with helpers to inspect each turn."""

    def __init__(self, customer=None, ticket_id=None):
        self.id = ticket_id or f"e2e-{uuid.uuid4().hex[:8]}"
        self.config = {"configurable": {"thread_id": self.id, "account_id": "cultpass"}}
        if customer:
            self.config["configurable"]["external_user_id"] = customer

    def send(self, text):
        path = []
        for update in orchestrator.stream({"messages": [HumanMessage(text)]}, self.config, stream_mode="updates"):
            path.extend(update.keys())
        self.path = path
        self.state = orchestrator.get_state(self.config).values
        self.reply = self.state["messages"][-1].content
        return self

    @property
    def reason(self):
        return self.state.get("route_reason")

    @property
    def status(self):
        return self.state.get("ticket_status")


def test_faq_answered_from_knowledge_base(customers, udahub_db):
    t = Ticket(customers["bob"]).send("The app crashes every time I open it, what can I do?")
    assert "knowledge_resolver" in t.path and t.status == "resolved"
    assert t.state["resolution"]["grounded"] and t.state["resolution"]["best_retrieval_score"] >= 0.35
    assert udahub_db("SELECT status FROM ticket_metadata WHERE ticket_id = ?", (t.id,))[0][0] == "resolved"


def test_cancel_reservation_with_confirmation(customers, cultpass_db):
    t = Ticket(customers["bob"]).send("Please cancel my Samba Night reservation")
    assert "account_operations" in t.path and t.status == "awaiting_customer"
    pending = t.state["pending_action"]
    assert pending and pending["action"] == "cancel_reservation"
    assert not any(w in t.reply.lower() for w in ("initiated", "registered", "has been cancel"))
    assert cultpass_db("SELECT status FROM reservations WHERE reservation_id = ?", (pending["target_id"],))[0][0] \
        == "reserved"                                         # nothing changed before the customer agreed

    t.send("Yes, please cancel it")
    assert "classifier" not in t.path                         # short-cut straight back to the account agent
    assert t.status == "resolved" and not t.state["pending_action"]
    assert cultpass_db("SELECT status FROM reservations WHERE reservation_id = ?", (pending["target_id"],))[0][0] \
        == "cancelled"

    t.send("thanks!")
    assert t.reason == "small_talk" and t.status == "resolved"


def test_premium_event_refused_on_basic_plan(customers, cultpass_db):
    before = cultpass_db("SELECT COUNT(*) FROM reservations WHERE user_id = ?", (customers["cathy"],))[0][0]
    t = Ticket(customers["cathy"]).send("Book me the Amazon Theatre Opera Evening")
    assert "account_operations" in t.path and t.status != "escalated"
    assert "premium" in t.reply.lower()
    assert cultpass_db("SELECT COUNT(*) FROM reservations WHERE user_id = ?", (customers["cathy"],))[0][0] == before


def test_quota_question_uses_account_data(customers):
    t = Ticket(customers["eva"]).send("How many experiences do I have left this month?")
    assert "account_operations" in t.path and t.status == "resolved" and "0" in t.reply


def test_blocked_account_is_escalated_then_follow_up_acknowledged(customers, udahub_db):
    t = Ticket(customers["alice"]).send("I can't log in to my account")
    assert t.path[-2:] == ["escalation", "memory_writer"] and "knowledge_resolver" not in t.path
    assert t.reason == "blocked_account" and t.status == "escalated"
    assert t.state["escalation"]["priority"] in {"P1", "P2"}
    notes = udahub_db("SELECT content FROM ticket_messages WHERE ticket_id = ? AND role = 'system'", (t.id,))
    assert notes and "ESCALATION" in notes[0][0]

    t.send("Also, I have an event tomorrow!")
    assert t.path == ["intake", "escalation", "memory_writer"]   # no new resolution attempt


def test_refund_always_goes_to_a_human(customers):
    t = Ticket(customers["frank"]).send("I want my money back for last month, I never used it")
    assert t.reason == "refund_request" and t.status == "escalated" and t.state["escalation"]["priority"] == "P2"


def test_human_requested(customers):
    t = Ticket(customers["cathy"]).send("I want to talk to a real person now")
    assert t.reason == "human_requested" and t.status == "escalated"


def test_question_not_in_knowledge_base_is_escalated(customers):
    t = Ticket(customers["bob"]).send("Can I bring my dog to the samba night?")
    assert "knowledge_resolver" in t.path and "escalation" in t.path
    assert t.status == "escalated" and t.state["escalation"]["reason"] in {"cannot_resolve", "low_confidence"}


def test_vague_message_gets_a_clarifying_question(customers):
    t = Ticket(customers["bob"]).send("it doesn't work")
    assert t.reason == "low_classification_confidence" and t.status == "awaiting_customer"
    t.send("the app crashes every time I open it")
    assert "knowledge_resolver" in t.path and t.status == "resolved"


def test_unidentified_customer_is_identified_by_email(customers):
    t = Ticket().send("What reservations do I have?")
    assert t.status == "awaiting_customer" and t.state["customer"] is None
    t.send("my email is cathy.bloom@florals.org")
    assert t.state["external_user_id"] == customers["cathy"] and t.status == "resolved"
    assert "Street Art Tour" in t.reply


def test_long_term_memory_across_tickets(customers, udahub_db):
    first = Ticket(customers["cathy"]).send("Olá! Prefiro falar em português. Como funciona o QR code no evento?")
    assert first.status == "resolved"
    prefs = dict(udahub_db("""SELECT m.key, m.value FROM customer_memory m JOIN users u USING(user_id)
                              WHERE u.external_user_id = ? AND m.kind = 'preference'""", (customers["cathy"],)))
    assert "portugu" in prefs.get("language", "").lower()

    second = Ticket(customers["cathy"]).send("Hi, what does my plan include?")   # a NEW ticket
    memory = second.state["long_term_memory"]
    assert "portugu" in memory["preferences"]["language"].lower()
    assert any(t["issue_type"] for t in memory["recent_tickets"])               # earlier tickets recalled


def test_seeded_ticket_is_reloaded_from_the_database(customers, udahub_db):
    seeded_id, = udahub_db("""SELECT t.ticket_id FROM tickets t JOIN users u ON u.user_id = t.user_id
                              WHERE u.external_user_id = ? AND t.ticket_id NOT LIKE 'e2e-%' AND t.ticket_id NOT LIKE 't-%'
                              ORDER BY t.created_at LIMIT 1""", (customers["alice"],))[0]
    t = Ticket(ticket_id=seeded_id).send("Any update on this? I still can't log in.")
    assert t.state["external_user_id"] == customers["alice"]            # identity loaded from the ticket
    assert len(t.state["messages"]) >= 3                                # stored message + new one + reply
    assert t.reason == "blocked_account" and t.status == "escalated"
