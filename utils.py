# reset_udahub.py
import os
import sys
from sqlalchemy import create_engine, Engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.ext.declarative import declarative_base
from contextlib import contextmanager
from langchain_core.messages import (
    SystemMessage,
    HumanMessage, 
)
from langgraph.graph.state import CompiledStateGraph


Base = declarative_base()

def reset_db(db_path: str, echo: bool = True):
    """Drops the existing udahub.db file and recreates all tables."""

    # Remove the file if it exists
    if os.path.exists(db_path):
        os.remove(db_path)
        print(f"✅ Removed existing {db_path}")

    # Create a new engine and recreate tables
    engine = create_engine(f"sqlite:///{db_path}", echo=echo)
    Base.metadata.create_all(engine)
    print(f"✅ Recreated {db_path} with fresh schema")


@contextmanager
def get_session(engine: Engine):
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
        session.commit()
    except:
        session.rollback()
        raise
    finally:
        session.close()


def model_to_dict(instance):
    """Convert a SQLAlchemy model instance to a dictionary."""
    return {
        column.name: getattr(instance, column.name)
        for column in instance.__table__.columns
    }

QUIT_COMMANDS = {"quit", "exit", "q"}

CHAT_HELP = """Commands: 'quit' to exit | '/status' ticket details | '/trace' show or hide routing | '/help'"""


def _status_line(values: dict) -> str:
    """One-line summary of how the turn was handled (works with any graph state)."""
    parts = []
    classification = values.get("classification") or {}
    if classification:
        parts.append(f"category={classification.get('category')} "
                     f"(confidence {classification.get('confidence')})")
    if values.get("route_reason"):
        parts.append(f"reason={values['route_reason']}")
    if values.get("ticket_status"):
        parts.append(f"status={values['ticket_status']}")
    escalation = values.get("escalation") or {}
    if values.get("ticket_status") == "escalated" and escalation:
        parts.append(f"escalated {escalation.get('priority')} ({escalation.get('reason')})")
    if values.get("pending_action"):
        parts.append("waiting for confirmation")
    return " | ".join(parts)


def _print_status(agent: CompiledStateGraph, config: dict) -> None:
    values = agent.get_state(config).values
    if not values:
        print("   (no conversation yet for this ticket)")
        return
    customer = values.get("customer") or {}
    subscription = customer.get("subscription") or {}
    print(f"   ticket:        {values.get('ticket_id', config['configurable']['thread_id'])}"
          f"  status={values.get('ticket_status')}")
    if customer:
        print(f"   customer:      {customer.get('name')}"
              f"{'  [BLOCKED]' if customer.get('is_blocked') else ''}"
              f"  plan={subscription.get('tier')}/{subscription.get('status')}"
              f"  quota left={subscription.get('remaining_this_month')}")
    else:
        print("   customer:      not identified yet")
    memory = values.get("long_term_memory") or {}
    if memory.get("preferences"):
        print(f"   remembered:    {memory['preferences']}")
    if values.get("classification"):
        c = values["classification"]
        print(f"   last intent:   {c.get('category')} / urgency {c.get('urgency')} / {c.get('summary')}")
    if values.get("pending_action"):
        print(f"   pending:       {values['pending_action'].get('summary')}")
    if values.get("escalation"):
        e = values["escalation"]
        print(f"   escalation:    {e.get('priority')} {e.get('reason')}: {e.get('summary')}")
    print(f"   messages:      {len(values.get('messages', []))}")


def chat_interface(agent: CompiledStateGraph, ticket_id: str, external_user_id: str | None = None,
                   account_id: str = "cultpass", channel: str = "chat", show_trace: bool = True,
                   script: list[str] | None = None) -> None:
    """Chat with the agent on one ticket (thread_id = ticket_id, i.e. short-term memory).

    Args:
        agent: the compiled graph, e.g. `orchestrator` from agentic.workflow.
        ticket_id: the ticket / conversation id. Reuse it to continue the same conversation.
        external_user_id: the customer's id in the client system (e.g. "f556c0" for Bob).
            Leave empty to chat as an unidentified customer (the agent will ask for an email).
        account_id, channel: ticket metadata passed to the graph.
        show_trace: print the path through the graph and the decision after each reply.
        script: a list of messages to send instead of typing them (for demos and tests).
    """
    configurable = {"thread_id": ticket_id, "account_id": account_id, "channel": channel}
    if external_user_id:
        configurable["external_user_id"] = external_user_id
    config = {"configurable": configurable}
    scripted = iter(script) if script is not None else None
    # In a terminal the typed line stays visible; in notebooks and scripts, echo it.
    echo = scripted is not None or not sys.stdin.isatty()

    print(f"UDA-Hub chat | ticket {ticket_id} | customer {external_user_id or 'not identified'}")
    print(CHAT_HELP)

    while True:
        if scripted is not None:
            user_input = next(scripted, None)
            if user_input is None:
                break
        else:
            try:
                user_input = input("User: ")
            except (EOFError, KeyboardInterrupt):
                print("\nAssistant: Goodbye!")
                break
        user_input = user_input.strip()
        if not user_input:
            continue
        if echo:
            print("User:", user_input)

        command = user_input.lower()
        if command in QUIT_COMMANDS:
            print("Assistant: Goodbye!")
            break
        if command == "/help":
            print(CHAT_HELP)
            continue
        if command == "/trace":
            show_trace = not show_trace
            print(f"   (routing trace {'on' if show_trace else 'off'})")
            continue
        if command == "/status":
            _print_status(agent, config)
            continue

        path = []
        try:
            for update in agent.stream({"messages": [HumanMessage(content=user_input)]},
                                       config=config, stream_mode="updates"):
                path.extend(update.keys())
        except Exception as exc:  # keep the session alive (e.g. API timeout)
            print(f"Assistant: Sorry, something went wrong on our side ({type(exc).__name__}). "
                  f"Please try again.\n   error: {exc}")
            continue

        values = agent.get_state(config).values
        print("Assistant:", values["messages"][-1].content)
        if show_trace:
            print(f"   -> path: {' > '.join(path)}")
            line = _status_line(values)
            if line:
                print(f"   -> {line}")