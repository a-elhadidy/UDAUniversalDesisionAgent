"""CultPass tools and MCP servers against the sandbox database (no LLM)."""
import pytest

from agentic.tools import cultpass_service as svc
from agentic.tools.context import ToolContext
from agentic.tools.cultpass_tools import make_cultpass_tools
from agentic.tools.mcp_client import call_mcp, mcp


def tools_for(customer_id, pending=None):
    ctx = ToolContext(account_id="cultpass", ticket_id="t-tools", external_user_id=customer_id,
                      pending_action=pending)
    return ctx, {t.name: t for t in make_cultpass_tools(ctx)}


def experience_id(cultpass_db, title):
    return cultpass_db("SELECT experience_id FROM experiences WHERE title = ?", (title,))[0][0]


def reservation_id(cultpass_db, customer, title):
    return cultpass_db("""SELECT r.reservation_id FROM reservations r JOIN experiences e USING(experience_id)
                          WHERE r.user_id = ? AND e.title = ?""", (customer, title))[0][0]


# --- MCP servers ---------------------------------------------------------------

def test_mcp_servers_expose_the_tools():
    assert set(mcp.list_tools("cultpass")) == {"get_account", "find_customer_by_email", "list_reservations",
                                               "search_experiences", "reserve_experience", "cancel_reservation"}
    assert mcp.list_tools("udahub") == ["search_knowledge"]


def test_mcp_call_returns_tool_result(customers):
    result = call_mcp("cultpass", "get_account", {"customer_id": customers["eva"]})
    sub = result["data"]["subscription"]
    assert result["ok"] and result["data"]["name"] == "Eva Green"
    assert (sub["monthly_quota"], sub["used_this_month"], sub["remaining_this_month"]) == (4, 4, 0)


# --- Business rules (service layer) ---------------------------------------------

@pytest.mark.parametrize("who, title, error", [
    ("cathy", "Amazon Theatre Opera Evening", "premium experience"),
    ("eva", "Street Art Tour in Vila Madalena", "quota used up"),
    ("frank", "Street Art Tour in Vila Madalena", "subscription is not active"),
    ("david", "Street Art Tour in Vila Madalena", "blocked"),
    ("bob", "Bossa Nova Night in Ipanema", "sold out"),
    ("bob", "Capoeira Roda in Salvador", "already taken place"),
])
def test_reservation_rules(customers, cultpass_db, who, title, error):
    result = svc.reserve_experience(customers[who], experience_id(cultpass_db, title), dry_run=True)
    assert not result["ok"] and error in result["error"]


def test_dry_run_never_writes(customers, cultpass_db):
    before = cultpass_db("SELECT COUNT(*) FROM reservations")[0][0]
    result = svc.reserve_experience(customers["cathy"], experience_id(cultpass_db, "Frevo Dance Workshop"), dry_run=True)
    assert result["ok"] and result["data"]["dry_run"] and "Frevo Dance Workshop" in result["data"]["summary"]
    assert cultpass_db("SELECT COUNT(*) FROM reservations")[0][0] == before


def test_cannot_cancel_another_customers_reservation(customers, cultpass_db):
    davids = reservation_id(cultpass_db, customers["david"], "Samba Night at Lapa")
    result = svc.cancel_reservation(customers["bob"], davids, dry_run=False)
    assert not result["ok"] and "No reservation with this id" in result["error"]
    assert cultpass_db("SELECT status FROM reservations WHERE reservation_id = ?", (davids,))[0][0] == "reserved"


# --- Identity binding and confirmation (LLM-facing tools) -------------------------

def test_tools_never_expose_a_customer_id_argument():
    _, tools = tools_for("f556c0")
    for tool in tools.values():
        assert "customer_id" not in tool.args and "user_id" not in tool.args


def test_tools_require_an_identified_customer():
    _, tools = tools_for(None)
    result = tools["get_my_account"].invoke({})
    assert not result["ok"] and "not identified" in result["error"]


def test_identify_customer_by_email(customers):
    ctx, tools = tools_for(None)
    result = tools["identify_customer"].invoke({"email": "  Cathy.Bloom@Florals.org "})
    assert result["ok"] and ctx.external_user_id == customers["cathy"] and ctx.identified_now
    again = tools["identify_customer"].invoke({"email": "bob.stone@granite.com"})
    assert not again["ok"] and ctx.external_user_id == customers["cathy"]  # cannot switch customer


def test_write_needs_confirmation_from_a_previous_turn(customers, cultpass_db):
    res_id = reservation_id(cultpass_db, customers["bob"], "Amazon Theatre Opera Evening")
    slots_before = cultpass_db("SELECT slots_available FROM experiences WHERE title = 'Amazon Theatre Opera Evening'")[0][0]

    # Turn 1: even confirmed=True does nothing without a pending action -> preview only
    ctx, tools = tools_for(customers["bob"])
    first = tools["cancel_reservation"].invoke({"reservation_id": res_id, "confirmed": True})
    assert first["ok"] and first["data"]["requires_confirmation"]
    assert ctx.new_pending_action["target_id"] == res_id and not ctx.actions_taken
    assert cultpass_db("SELECT status FROM reservations WHERE reservation_id = ?", (res_id,))[0][0] == "reserved"

    # A different id than the one the customer confirmed -> preview again, no write
    _, other_tools = tools_for(customers["bob"], pending={"action": "cancel_reservation", "target_id": "zzzzzz"})
    assert other_tools["cancel_reservation"].invoke({"reservation_id": res_id, "confirmed": True})["data"]["requires_confirmation"]

    # Turn 2: the customer said yes -> executed
    ctx2, tools2 = tools_for(customers["bob"], pending=ctx.new_pending_action)
    second = tools2["cancel_reservation"].invoke({"reservation_id": res_id, "confirmed": True})
    assert second["ok"] and second["data"]["cancelled"] and second["data"]["credit_returned"]
    assert ctx2.actions_taken
    assert cultpass_db("SELECT status FROM reservations WHERE reservation_id = ?", (res_id,))[0][0] == "cancelled"
    assert cultpass_db("SELECT slots_available FROM experiences WHERE title = 'Amazon Theatre Opera Evening'")[0][0] \
        == slots_before + 1


def test_search_experiences_filters(customers):
    _, tools = tools_for(customers["bob"])
    found = tools["search_experiences"].invoke({"query": "samba", "location": "rio"})
    assert [e["title"] for e in found["data"]] == ["Samba Night at Lapa"]
    titles = [e["title"] for e in tools["search_experiences"].invoke({})["data"]]
    assert "Bossa Nova Night in Ipanema" not in titles        # sold out hidden by default
    assert "Capoeira Roda in Salvador" not in titles          # past experiences never shown
