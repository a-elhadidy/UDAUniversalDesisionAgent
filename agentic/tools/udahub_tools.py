"""UDA-Hub core tools: tickets, messages, escalation, long-term memory, knowledge search.

Ticket and memory functions are called by the deterministic nodes (intake,
escalation, memory writer). `make_knowledge_tool` builds the LLM-facing
search tool for the resolver agents.
"""
import uuid
from datetime import datetime, timezone

from langchain_core.tools import tool

from agentic.tools.context import ToolContext, ok
from agentic.tools.db import core_session, udahub
from agentic.tools.mcp_client import call_mcp

ANONYMOUS_PREFIX = "anonymous-"


def _now() -> datetime:
    # UTC like the DB defaults, with microseconds so messages keep their order.
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _is_anonymous(external_user_id: str | None) -> bool:
    return not external_user_id or external_user_id.startswith(ANONYMOUS_PREFIX)


def _find_or_create_user(session, account_id: str, external_user_id: str, user_name: str):
    user = (session.query(udahub.User)
            .filter_by(account_id=account_id, external_user_id=external_user_id).first())
    if not user:
        user = udahub.User(user_id=str(uuid.uuid4()), account_id=account_id,
                           external_user_id=external_user_id, user_name=user_name)
        session.add(user)
        session.flush()
    return user


def _merge_tags(existing: str | None, new: list[str]) -> str:
    tags = [t.strip() for t in (existing or "").split(",") if t.strip()]
    for tag in new:
        if tag and tag not in tags:
            tags.append(tag)
    return ", ".join(tags)


# ---------------------------------------------------------------------------
# Tickets
# ---------------------------------------------------------------------------

def load_ticket(ticket_id: str) -> dict | None:
    with core_session() as session:
        ticket = session.get(udahub.Ticket, ticket_id)
        if not ticket:
            return None
        messages = sorted(ticket.messages, key=lambda m: m.created_at or datetime.min)
        external_id = ticket.user.external_user_id
        return {
            "ticket_id": ticket.ticket_id,
            "account_id": ticket.account_id,
            "channel": ticket.channel,
            "status": ticket.ticket_metadata.status if ticket.ticket_metadata else "open",
            "external_user_id": None if _is_anonymous(external_id) else external_id,
            "messages": [{"role": m.role.value, "content": m.content} for m in messages],
        }


def create_ticket(ticket_id: str, account_id: str, channel: str,
                  external_user_id: str | None, user_name: str | None) -> None:
    """Create a ticket. Without a known customer it is owned by a per-ticket placeholder user
    until the customer is identified (tickets.user_id cannot be empty)."""
    with core_session() as session:
        user = _find_or_create_user(
            session, account_id,
            external_user_id or f"{ANONYMOUS_PREFIX}{ticket_id}",
            user_name or "Unidentified customer",
        )
        session.add(udahub.Ticket(ticket_id=ticket_id, account_id=account_id,
                                  user_id=user.user_id, channel=channel, created_at=_now()))
        session.add(udahub.TicketMetadata(ticket_id=ticket_id, status="open", tags=""))


def link_ticket_to_customer(ticket_id: str, account_id: str, external_user_id: str, user_name: str) -> None:
    with core_session() as session:
        user = _find_or_create_user(session, account_id, external_user_id, user_name)
        ticket = session.get(udahub.Ticket, ticket_id)
        if ticket and ticket.user_id != user.user_id:
            ticket.user_id = user.user_id


def save_messages(ticket_id: str, messages: list[tuple[str, str]]) -> None:
    """messages: (role, content) with role in user | agent | ai | system."""
    with core_session() as session:
        for role, content in messages:
            session.add(udahub.TicketMessage(
                message_id=str(uuid.uuid4()), ticket_id=ticket_id,
                role=udahub.RoleEnum(role), content=content, created_at=_now(),
            ))


def update_ticket(ticket_id: str, status: str | None = None, main_issue_type: str | None = None,
                  add_tags: list[str] | None = None) -> None:
    with core_session() as session:
        meta = session.get(udahub.TicketMetadata, ticket_id)
        if meta is None:
            meta = udahub.TicketMetadata(ticket_id=ticket_id, status=status or "open", tags="")
            session.add(meta)
        if status:
            meta.status = status
        if main_issue_type:
            meta.main_issue_type = main_issue_type
        if add_tags:
            meta.tags = _merge_tags(meta.tags, add_tags)


def escalate_ticket(ticket_id: str, reason: str, priority: str, summary: str, suggested_next_step: str) -> None:
    """Hand the ticket to the human team: status, tags and an internal note with the summary."""
    update_ticket(ticket_id, status="escalated", add_tags=["escalated", reason, priority])
    note = (f"ESCALATION [{priority}] reason={reason}\n"
            f"Summary: {summary}\n"
            f"Suggested next step: {suggested_next_step}")
    save_messages(ticket_id, [("system", note)])


# ---------------------------------------------------------------------------
# Long-term memory
# ---------------------------------------------------------------------------

def recall_customer_memory(account_id: str, external_user_id: str | None,
                           exclude_ticket_id: str | None = None, recent: int = 3) -> dict:
    memory = {"preferences": {}, "recent_tickets": []}
    if _is_anonymous(external_user_id):
        return memory
    with core_session() as session:
        user = (session.query(udahub.User)
                .filter_by(account_id=account_id, external_user_id=external_user_id).first())
        if not user:
            return memory
        rows = session.query(udahub.CustomerMemory).filter_by(user_id=user.user_id).all()
        memory["preferences"] = {r.key: r.value for r in rows if r.kind == "preference"}
        resolutions = {r.key: r.value for r in rows if r.kind == "resolution"}
        tickets = sorted((t for t in user.tickets if t.ticket_id != exclude_ticket_id),
                         key=lambda t: t.created_at or datetime.min, reverse=True)[:recent]
        for t in tickets:
            meta = t.ticket_metadata
            memory["recent_tickets"].append({
                "date": t.created_at.date().isoformat() if t.created_at else None,
                "issue_type": meta.main_issue_type if meta else None,
                "status": meta.status if meta else None,
                "summary": resolutions.get(t.ticket_id),
            })
    return memory


def save_customer_memory(account_id: str, external_user_id: str | None, kind: str, key: str,
                         value: str, ticket_id: str | None = None) -> bool:
    """Insert or update one memory item (unique per user, kind and key)."""
    if _is_anonymous(external_user_id):
        return False
    with core_session() as session:
        user = (session.query(udahub.User)
                .filter_by(account_id=account_id, external_user_id=external_user_id).first())
        if not user:
            return False
        row = session.query(udahub.CustomerMemory).filter_by(user_id=user.user_id, kind=kind, key=key).first()
        if row:
            row.value, row.source_ticket_id = value, ticket_id or row.source_ticket_id
        else:
            session.add(udahub.CustomerMemory(
                memory_id=str(uuid.uuid4()), account_id=account_id, user_id=user.user_id,
                kind=kind, key=key, value=value, source_ticket_id=ticket_id,
            ))
    return True


# ---------------------------------------------------------------------------
# LLM-facing tool
# ---------------------------------------------------------------------------

def make_knowledge_tool(ctx: ToolContext):
    """search_knowledge for the resolver agents, served by the UDA-Hub knowledge MCP server.
    The account is bound from the ticket, so tenants never see each other's knowledge."""
    @tool
    def search_knowledge(query: str) -> dict:
        """Search the help-center knowledge base (policies, how-to guides, troubleshooting) and
        resolved past cases. Returns only articles relevant enough to rely on."""
        def body():
            result = call_mcp("udahub", "search_knowledge", {"account_id": ctx.account_id, "query": query})
            if not result["ok"]:
                return result
            data = result["data"]
            ctx.retrieval_scores.append(data["best_score"])
            ctx.retrieval_mode = data["mode"]
            if not data["articles"]:
                return ok({"articles": [], "best_score": data["best_score"],
                           "note": "No relevant article found. Do not guess an answer."})
            return ok({"articles": data["articles"], "best_score": data["best_score"]})
        return ctx.run("search_knowledge", {"query": query}, body)
    return search_knowledge
