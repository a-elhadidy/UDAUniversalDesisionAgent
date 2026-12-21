"""Tickets, short-term state restore and long-term memory in udahub.db (no LLM)."""
import uuid

from langchain_core.messages import AIMessage, HumanMessage

from agentic.agents.intake import intake_node
from agentic.tools import udahub_tools as ut


def new_id(prefix="t") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def test_anonymous_ticket_is_linked_when_customer_is_identified(customers):
    tid = new_id()
    ut.create_ticket(tid, "cultpass", "chat", None, None)
    assert ut.load_ticket(tid)["external_user_id"] is None
    ut.link_ticket_to_customer(tid, "cultpass", customers["bob"], "Bob Stone")
    assert ut.load_ticket(tid)["external_user_id"] == customers["bob"]


def test_messages_keep_their_order():
    tid = new_id()
    ut.create_ticket(tid, "cultpass", "chat", None, None)
    ut.save_messages(tid, [("user", "one"), ("ai", "two"), ("user", "three")])
    assert [m["content"] for m in ut.load_ticket(tid)["messages"]] == ["one", "two", "three"]


def test_escalation_updates_status_tags_and_adds_note(udahub_db):
    tid = new_id()
    ut.create_ticket(tid, "cultpass", "chat", None, None)
    ut.update_ticket(tid, main_issue_type="billing_refund", add_tags=["billing_refund"])
    ut.escalate_ticket(tid, "refund_request", "P2", "Customer wants a refund.", "Review the charge.")
    status, issue, tags = udahub_db("SELECT status, main_issue_type, tags FROM ticket_metadata WHERE ticket_id = ?",
                                    (tid,))[0]
    assert status == "escalated" and issue == "billing_refund"
    assert tags.split(", ") == ["billing_refund", "escalated", "refund_request", "P2"]
    roles = [m["role"] for m in ut.load_ticket(tid)["messages"]]
    assert roles == ["system"]


def test_long_term_memory_upsert_and_recall(customers):
    bob = customers["frank"]
    tid = new_id()
    ut.create_ticket(tid, "cultpass", "chat", bob, "Frank Ocean")
    assert ut.save_customer_memory("cultpass", bob, "preference", "language", "Spanish", tid)
    assert ut.save_customer_memory("cultpass", bob, "preference", "language", "Portuguese", tid)  # update
    ut.save_customer_memory("cultpass", bob, "resolution", tid, "[reservation] cancelled X -> resolved", tid)
    ut.update_ticket(tid, status="resolved", main_issue_type="reservation")

    memory = ut.recall_customer_memory("cultpass", bob)
    assert memory["preferences"]["language"] == "Portuguese"
    recent = {t["summary"] for t in memory["recent_tickets"]}
    assert "[reservation] cancelled X -> resolved" in recent
    # the current ticket is excluded from "earlier tickets"
    assert all(t["summary"] != "[reservation] cancelled X -> resolved"
               for t in ut.recall_customer_memory("cultpass", bob, exclude_ticket_id=tid)["recent_tickets"])


def test_no_memory_for_unidentified_customers():
    assert not ut.save_customer_memory("cultpass", None, "preference", "language", "French")
    assert ut.recall_customer_memory("cultpass", None) == {"preferences": {}, "recent_tickets": []}


def test_intake_creates_ticket_and_loads_customer(customers):
    tid = new_id()
    config = {"configurable": {"thread_id": tid, "external_user_id": customers["eva"]}}
    out = intake_node({"messages": [HumanMessage("hello")]}, config)
    assert out["ticket_id"] == tid and out["ticket_status"] == "in_progress"
    assert out["customer"]["name"] == "Eva Green" and out["customer"]["subscription"]["remaining_this_month"] == 0
    stored = ut.load_ticket(tid)
    assert stored["external_user_id"] == customers["eva"] and stored["messages"][0]["content"] == "hello"


def test_intake_restores_history_from_db_after_restart(customers):
    """Short-term memory lives in the checkpointer; if it is gone, intake rebuilds it from udahub.db."""
    tid = new_id()
    ut.create_ticket(tid, "cultpass", "chat", customers["bob"], "Bob Stone")
    ut.save_messages(tid, [("user", "first question"), ("ai", "first answer"), ("system", "internal note")])

    out = intake_node({"messages": [HumanMessage("follow-up")]}, {"configurable": {"thread_id": tid}})
    restored = [m for m in out["messages"] if isinstance(m, (HumanMessage, AIMessage))]
    assert [m.content for m in restored] == ["first question", "first answer", "follow-up"]
    assert out["external_user_id"] == customers["bob"]   # identity comes from the stored ticket
