"""Per-run context shared by the tools of one agent invocation.

Identity binding: tools that act on "the current customer" read the customer id
from this context, which the system fills from the ticket. The LLM never passes
a user id, so a prompt cannot make a tool act on another customer's account.

The context also collects what happened during the run (pending confirmation,
actions taken, retrieval scores, system errors), which the agent node turns
into state updates.
"""
import time
from dataclasses import dataclass, field
from typing import Callable

from agentic.observability import log_event


def ok(data) -> dict:
    return {"ok": True, "data": data, "error": None}


def fail(error: str) -> dict:
    return {"ok": False, "data": None, "error": error}


@dataclass
class ToolContext:
    account_id: str
    ticket_id: str
    external_user_id: str | None = None
    pending_action: dict | None = None        # awaiting confirmation from a previous turn
    new_pending_action: dict | None = None    # set during this run
    actions_taken: list[str] = field(default_factory=list)
    tool_errors: list[str] = field(default_factory=list)   # system failures, not business-rule refusals
    retrieval_scores: list[float] = field(default_factory=list)
    retrieval_mode: str | None = None
    identified_now: bool = False

    def run(self, tool_name: str, args: dict, fn: Callable[[], dict]) -> dict:
        """Run a tool body with error capture and a structured log line."""
        start = time.perf_counter()
        try:
            result = fn()
        except Exception as exc:  # a tool must never crash the agent
            result = fail(f"Internal error in {tool_name}. Please escalate.")
            self.tool_errors.append(f"{tool_name}: {exc!r}")
        log_event(
            "tool.call", self.ticket_id,
            tool=tool_name, args=args, ok=result["ok"], error=result["error"],
            duration_ms=round((time.perf_counter() - start) * 1000, 1),
        )
        return result
