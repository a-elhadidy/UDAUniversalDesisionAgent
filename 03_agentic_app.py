"""UDA-Hub: run the multi-agent customer support system from the command line.

Prerequisites (once): run 01_external_db_setup.ipynb and 02_core_db_setup.ipynb,
which create data/external/cultpass.db and data/core/udahub.db.

Usage (from the starter/ folder):
    python 03_agentic_app.py                        chat as an unidentified customer (new ticket)
    python 03_agentic_app.py --customer f556c0      chat as a known customer (Bob)
    python 03_agentic_app.py --ticket <ticket_id>   continue an existing ticket
    python 03_agentic_app.py --customers            list the test customers
    python 03_agentic_app.py --demo                 run all scripted demo scenarios
    python 03_agentic_app.py --demo cancel refund   run selected scenarios
    python 03_agentic_app.py --graph                save the graph image (agentic/design/uda_hub_graph.png)

Add --sandbox to work on temporary copies of both databases (your real data is not changed).
Add --no-trace to hide the routing details printed after each reply.
In the chat: 'quit' exits, '/status' shows the ticket, '/trace' toggles routing details.
"""
import argparse
import os
import shutil
import sqlite3
import sys
import tempfile
import uuid
from pathlib import Path

STARTER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STARTER_DIR))  # works from any working directory
CORE_DB = STARTER_DIR / "data" / "core" / "udahub.db"
EXTERNAL_DB = STARTER_DIR / "data" / "external" / "cultpass.db"

# name -> (description, customer id or None, messages)
DEMO_SCENARIOS = {
    "knowledge": ("FAQ answered from the knowledge base (RAG)", "f556c0",
                  ["The app crashes every time I open it, what can I do?"]),
    "cancel": ("Account action with confirmation, then small talk", "f556c0",
               ["Please cancel my Samba Night reservation", "Yes, please cancel it", "thanks!"]),
    "premium": ("Business rule refusal: premium event on a basic plan", "88382b",
                ["Book me the Amazon Theatre Opera Evening"]),
    "blocked": ("Blocked account -> escalation, then a follow-up on the escalated ticket", "a4ab87",
                ["I can't log in to my account", "Also, I have an event tomorrow!"]),
    "refund": ("Refund request -> always escalated to a human", "e6376d",
               ["I want my money back for last month, I never used it"]),
    "unknown": ("Question the knowledge base can't answer -> escalation", "f556c0",
                ["Can I bring my dog to the samba night?"]),
    "clarify": ("Vague message -> one clarifying question, then resolved", "f556c0",
                ["it doesn't work", "the app crashes every time I open it"]),
    "identify": ("Unidentified customer -> asked for email -> account lookup", None,
                 ["What reservations do I have?", "my email is cathy.bloom@florals.org"]),
    "memory": ("Long-term memory: preference saved in one ticket, used in the next", "88382b",
               ["Olá! Prefiro falar em português. Como funciona o QR code no evento?",
                "__new_ticket__", "Hi, what does my plan include?"]),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="UDA-Hub multi-agent customer support (LangGraph).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage", 1)[1].split("\n", 1)[1],
    )
    parser.add_argument("--customer", help="customer id in CultPass (see --customers)")
    parser.add_argument("--ticket", help="ticket id to continue (default: a new ticket)")
    parser.add_argument("--account", default="cultpass", help="client account (default: cultpass)")
    parser.add_argument("--demo", nargs="*", metavar="SCENARIO",
                        help=f"run demo scenarios: {', '.join(DEMO_SCENARIOS)} (default: all)")
    parser.add_argument("--customers", action="store_true", help="list the test customers")
    parser.add_argument("--graph", action="store_true", help="save the graph image and exit")
    parser.add_argument("--sandbox", action="store_true", help="use temporary copies of the databases")
    parser.add_argument("--no-trace", action="store_true", help="hide routing details after replies")
    return parser.parse_args()


def check_databases():
    missing = [p for p in (EXTERNAL_DB, CORE_DB) if not p.exists()]
    if missing:
        print("Database not found: " + ", ".join(str(p.relative_to(STARTER_DIR)) for p in missing))
        print("Run 01_external_db_setup.ipynb and 02_core_db_setup.ipynb first (Run All in each).")
        sys.exit(1)


def use_sandbox():
    """Point the app at temporary copies of both databases. Must run before importing agentic."""
    folder = Path(tempfile.mkdtemp(prefix="udahub_sandbox_"))
    shutil.copy(CORE_DB, folder / "udahub.db")
    shutil.copy(EXTERNAL_DB, folder / "cultpass.db")
    os.environ["UDAHUB_DB_PATH"] = str(folder / "udahub.db")
    os.environ["CULTPASS_DB_PATH"] = str(folder / "cultpass.db")
    print(f"Sandbox: working on copies in {folder} (real databases unchanged)\n")


def list_customers():
    db = os.environ.get("CULTPASS_DB_PATH", str(EXTERNAL_DB))
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        rows = conn.execute("""
            SELECT u.user_id, u.full_name, u.email, u.is_blocked, s.status, s.tier,
                   (SELECT COUNT(*) FROM reservations r WHERE r.user_id = u.user_id AND r.status = 'reserved')
            FROM users u LEFT JOIN subscriptions s ON s.user_id = u.user_id ORDER BY u.full_name""").fetchall()
    print(f"{'id':<8} {'name':<16} {'email':<32} {'blocked':<8} {'plan':<18} upcoming")
    for uid, name, email, blocked, status, tier, upcoming in rows:
        print(f"{uid:<8} {name:<16} {email:<32} {'yes' if blocked else 'no':<8} {f'{tier}/{status}':<18} {upcoming}")
    print("\nChat as one of them:  python 03_agentic_app.py --customer <id>")


def run_demo(names, show_trace):
    from agentic.workflow import orchestrator
    from utils import chat_interface

    unknown = [n for n in names if n not in DEMO_SCENARIOS]
    if unknown:
        sys.exit(f"Unknown scenario(s): {', '.join(unknown)}. Choose from: {', '.join(DEMO_SCENARIOS)}")
    for name in names:
        description, customer, messages = DEMO_SCENARIOS[name]
        print(f"\n{'=' * 100}\nSCENARIO '{name}': {description}\n{'=' * 100}")
        # "__new_ticket__" splits a scenario into two tickets (same customer)
        tickets, current = [], []
        for message in messages:
            if message == "__new_ticket__":
                tickets.append(current)
                current = []
            else:
                current.append(message)
        tickets.append(current)
        for script in tickets:
            chat_interface(orchestrator, f"demo-{name}-{uuid.uuid4().hex[:6]}", external_user_id=customer,
                           account_id="cultpass", show_trace=show_trace, script=script)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # replies may contain non-English text
    args = parse_args()
    check_databases()
    if args.sandbox:
        use_sandbox()

    if args.customers:
        list_customers()
        return
    if args.graph:
        from agentic.workflow import draw_graph
        out = STARTER_DIR / "agentic" / "design" / "uda_hub_graph.png"
        draw_graph(str(out))
        print(f"Graph saved to {out}")
        return
    if args.demo is not None:
        run_demo(args.demo or list(DEMO_SCENARIOS), show_trace=not args.no_trace)
    else:
        from agentic.workflow import orchestrator
        from utils import chat_interface
        ticket = args.ticket or f"chat-{uuid.uuid4().hex[:8]}"
        chat_interface(orchestrator, ticket, external_user_id=args.customer, account_id=args.account,
                       show_trace=not args.no_trace)

    from agentic.config import LOG_PATH
    print(f"\nStructured logs of every decision: {LOG_PATH}")


if __name__ == "__main__":
    main()
