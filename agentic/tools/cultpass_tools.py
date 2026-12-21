"""CultPass tools for the Account Operations Agent.

These LangChain tools are thin, customer-bound wrappers around the CultPass MCP
server (cultpass_mcp_server.py):
- the customer id comes from the ToolContext (filled from the ticket), never from
  the LLM, so a prompt cannot reach another customer's account;
- write actions need a confirmation given in a LATER customer message: the first
  call runs the MCP action with dry_run=True and records a pending action; the real
  write only happens when the agent calls again with confirmed=True for the same
  action and id while that pending action exists.
"""
from langchain_core.tools import tool

from agentic.tools.context import ToolContext, fail, ok
from agentic.tools.mcp_client import call_mcp

NOT_IDENTIFIED = ("The customer is not identified yet. Ask for the email address of their "
                  "CultPass account, then call identify_customer.")


# Used by intake and the registry (not LLM tools)
def get_customer_snapshot(external_user_id: str | None) -> dict | None:
    if not external_user_id:
        return None
    result = call_mcp("cultpass", "get_account", {"customer_id": external_user_id})
    return result["data"] if result["ok"] else None


def find_customer_by_email(email: str) -> dict | None:
    result = call_mcp("cultpass", "find_customer_by_email", {"email": email})
    return result["data"] if result["ok"] else None


def make_cultpass_tools(ctx: ToolContext) -> list:
    """Build the CultPass tools bound to one ticket's customer."""

    def _write_action(action: str, id_arg: str, target_id: str, confirmed: bool) -> dict:
        if not ctx.external_user_id:
            return fail(NOT_IDENTIFIED)
        args = {"customer_id": ctx.external_user_id, id_arg: target_id}
        pending = ctx.pending_action or {}
        go = confirmed and pending.get("action") == action and pending.get("target_id") == target_id
        if not go:
            preview = call_mcp("cultpass", action, {**args, "dry_run": True})
            if not preview["ok"]:
                return preview
            summary = preview["data"]["summary"]
            ctx.new_pending_action = {"action": action, "target_id": target_id, "summary": summary}
            return ok({
                "requires_confirmation": True,
                "summary": summary,
                "instruction": ("Nothing has been changed yet. Describe this exact action to the customer "
                                "and ask them to confirm. Call again with confirmed=true only after the "
                                "customer says yes in their next message."),
            })
        result = call_mcp("cultpass", action, {**args, "dry_run": False})
        if result["ok"]:
            ctx.pending_action = None
            done = {"cancel_reservation": "cancelled reservation for", "reserve_experience": "reserved"}[action]
            ctx.actions_taken.append(f"{done} '{result['data'].get('title', '')}'")  # no internal ids in memory
        return result

    @tool
    def identify_customer(email: str) -> dict:
        """Link this conversation to the customer's CultPass account using the email they gave.
        Use only when the customer is not identified yet."""
        def body():
            if ctx.external_user_id:
                return fail("The customer is already identified for this ticket.")
            found = call_mcp("cultpass", "find_customer_by_email", {"email": email})
            if found["ok"]:
                ctx.external_user_id = found["data"]["user_id"]
                ctx.identified_now = True
                return ok({"identified": True, "name": found["data"]["name"]})
            return found
        return ctx.run("identify_customer", {"email": "<redacted>"}, body)

    @tool
    def get_my_account() -> dict:
        """Get the current customer's account: name, blocked flag, subscription status and tier,
        monthly quota, how many experiences are used and remaining this month."""
        def body():
            if not ctx.external_user_id:
                return fail(NOT_IDENTIFIED)
            return call_mcp("cultpass", "get_account", {"customer_id": ctx.external_user_id})
        return ctx.run("get_my_account", {}, body)

    @tool
    def list_my_reservations(include_past: bool = False) -> dict:
        """List the current customer's reservations (upcoming only unless include_past is true)."""
        def body():
            if not ctx.external_user_id:
                return fail(NOT_IDENTIFIED)
            return call_mcp("cultpass", "list_reservations",
                            {"customer_id": ctx.external_user_id, "include_past": include_past})
        return ctx.run("list_my_reservations", {"include_past": include_past}, body)

    @tool
    def search_experiences(query: str = "", location: str = "", premium_only: bool = False,
                           include_sold_out: bool = False) -> dict:
        """Search upcoming CultPass experiences. `query` matches words in the title or description
        (e.g. 'samba', 'museum'); `location` matches city or state (e.g. 'Rio de Janeiro')."""
        args = {"query": query, "location": location, "premium_only": premium_only,
                "include_sold_out": include_sold_out}
        return ctx.run("search_experiences", args, lambda: call_mcp("cultpass", "search_experiences", args))

    @tool
    def reserve_experience(experience_id: str, confirmed: bool = False) -> dict:
        """Reserve an experience for the current customer. First call with confirmed=false: this
        checks the rules and returns a summary to confirm with the customer. Call with
        confirmed=true only after the customer agreed in their next message."""
        return ctx.run("reserve_experience", {"experience_id": experience_id, "confirmed": confirmed},
                       lambda: _write_action("reserve_experience", "experience_id", experience_id, confirmed))

    @tool
    def cancel_reservation(reservation_id: str, confirmed: bool = False) -> dict:
        """Cancel one of the current customer's reservations. First call with confirmed=false to get
        a summary to confirm with the customer. Call with confirmed=true only after the customer
        agreed in their next message."""
        return ctx.run("cancel_reservation", {"reservation_id": reservation_id, "confirmed": confirmed},
                       lambda: _write_action("cancel_reservation", "reservation_id", reservation_id, confirmed))

    return [identify_customer, get_my_account, list_my_reservations, search_experiences,
            reserve_experience, cancel_reservation]
