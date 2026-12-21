"""CultPass MCP server: exposes the external CultPass database as MCP tools.

UDA-Hub reaches the customer's system only through this server, the same way it
would reach Zendesk or a CRM. Inside the app it is used in-process (FastMCP
in-memory transport, see mcp_client.py). It can also run on its own over stdio:

    python -m agentic.tools.cultpass_mcp_server      (from the starter/ folder)

Database paths are absolute (agentic/config.py), so the server works from any
working directory.
"""
import sys
from pathlib import Path

# Allow running as a script (python agentic/tools/<server>.py): put starter/ on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastmcp import FastMCP  # noqa: E402

from agentic.tools import cultpass_service as svc

mcp = FastMCP("cultpass")


@mcp.tool
def get_account(customer_id: str) -> dict:
    """Profile, subscription and monthly quota of a CultPass customer."""
    return svc.get_account(customer_id)


@mcp.tool
def find_customer_by_email(email: str) -> dict:
    """Find a CultPass customer id by the account email."""
    return svc.find_customer_by_email(email)


@mcp.tool
def list_reservations(customer_id: str, include_past: bool = False) -> dict:
    """Reservations of a customer (upcoming only unless include_past)."""
    return svc.list_reservations(customer_id, include_past)


@mcp.tool
def search_experiences(query: str = "", location: str = "", premium_only: bool = False,
                       include_sold_out: bool = False) -> dict:
    """Search upcoming experiences by words in title/description and by location."""
    return svc.search_experiences(query, location, premium_only, include_sold_out)


@mcp.tool
def reserve_experience(customer_id: str, experience_id: str, dry_run: bool = True) -> dict:
    """Reserve an experience. dry_run=True only validates and returns a summary."""
    return svc.reserve_experience(customer_id, experience_id, dry_run)


@mcp.tool
def cancel_reservation(customer_id: str, reservation_id: str, dry_run: bool = True) -> dict:
    """Cancel a reservation. dry_run=True only validates and returns a summary."""
    return svc.cancel_reservation(customer_id, reservation_id, dry_run)


if __name__ == "__main__":
    mcp.run()
