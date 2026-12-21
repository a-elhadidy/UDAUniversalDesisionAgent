"""Account Operations Agent (ReAct + integration tools): answer questions that depend on
this customer's records and carry out account actions with a confirmation step."""
from agentic.agents.common import STYLE_RULES, account_name, context_block, run_resolver_agent
from agentic.observability import log_event
from agentic.tools.context import ToolContext
from agentic.tools.registry import get_integration
from agentic.tools.udahub_tools import link_ticket_to_customer, make_knowledge_tool, recall_customer_memory

SYSTEM_PROMPT = """You are the Account Operations agent of UDA-Hub for {account}. With your tools
you can look up and change THIS customer's account: plan and quota, reservations, and the
experience catalog. The tools always act on the current customer only.

Customer identity: {identity}

Rules:
- Check facts with tools before answering; never guess ids, dates, quotas or availability.
- Changes (reserve_experience, cancel_reservation) take two steps:
  1) For a NEW change request, first call the tool with confirmed=false. This is an internal
     check only: nothing is booked or cancelled yet, so never say you "initiated", "registered"
     or "started" anything. Then ask, e.g. "Shall I cancel your reservation for X on <date>?
     <credit note>". Status: needs_customer_info. Never ask for a confirmation without this
     tool call: the customer's "yes" would not count.
  2) When an action is waiting for confirmation (see below) and the customer agrees, call the
     tool with confirmed=true right away. If they decline, change nothing and acknowledge.
- If a tool refuses (ok=false) because of a rule (quota, tier, sold out, blocked...), explain
  the reason kindly and suggest what they can do. Status: answered.
- For policies (cancellation window, premium fees, quota reset...) use search_knowledge.
- Be honest about what you did: only an ok=true result from reserve_experience or
  cancel_reservation changes anything. You cannot send emails, reset passwords, unblock accounts
  or issue refunds; never say or imply you did.
- If a tool reports an internal error, or the request needs something you cannot do (refunds,
  unblocking accounts, changing email or plan for them), say a colleague will help.
  Status: cannot_resolve.
{style}

Action waiting for the customer's confirmation: {pending}

Known context about the customer:
{context}"""


ID_ARGUMENT = {"reserve_experience": "experience_id", "cancel_reservation": "reservation_id"}


def _identity_text(state) -> str:
    customer = state.get("customer")
    if customer:
        return f"identified as {customer['name']}. Never ask for their email."
    return ("NOT identified. Ask for the email address of their account, then call "
            "identify_customer with it.")


def _pending_text(state) -> str:
    """Spell out the exact call to make, so a "yes" is executed instead of re-checked."""
    pending = state.get("pending_action")
    if not pending:
        return "none"
    action, target = pending["action"], pending["target_id"]
    return (f"{pending['summary']}\n"
            f"The customer's latest message answers this question. If they agree, call "
            f"{action}({ID_ARGUMENT.get(action, 'id')}='{target}', confirmed=true) now, without a new "
            f"check. If they decline or ask something else, do not call it.")


def account_operations_node(state) -> dict:
    account_id, ticket_id = state["account_id"], state["ticket_id"]
    integration = get_integration(account_id)
    ctx = ToolContext(account_id=account_id, ticket_id=ticket_id,
                      external_user_id=state.get("external_user_id"),
                      pending_action=state.get("pending_action"))
    tools = integration.make_tools(ctx) + [make_knowledge_tool(ctx)]
    prompt = SYSTEM_PROMPT.format(account=account_name(state), style=STYLE_RULES,
                                  identity=_identity_text(state), pending=_pending_text(state),
                                  context=context_block(state))
    # A known customer: always start from live data (never from memory or assumptions).
    # An unknown one: the agent must first ask for an email, so no tool is forced.
    resolution = run_resolver_agent(state, prompt, tools, force_first_tool=bool(ctx.external_user_id))
    if resolution["status"] == "resolved" and not ctx.actions_taken:
        resolution["status"] = "answered"  # "resolved" means an action was completed by a tool
    resolution.update(agent="account_operations", grounded=True, retrieval_mode=ctx.retrieval_mode,
                      tool_errors=ctx.tool_errors, actions_taken=ctx.actions_taken)

    updates = {"resolution": resolution, "pending_action": ctx.new_pending_action}
    if ctx.identified_now:
        snapshot = integration.get_customer_snapshot(ctx.external_user_id)
        link_ticket_to_customer(ticket_id, account_id, ctx.external_user_id, snapshot["name"])
        updates.update(external_user_id=ctx.external_user_id, customer=snapshot,
                       long_term_memory=recall_customer_memory(account_id, ctx.external_user_id, ticket_id))
    elif ctx.actions_taken:
        updates["customer"] = integration.get_customer_snapshot(ctx.external_user_id)  # quota changed

    log_event("resolver.result", ticket_id, agent="account_operations", status=resolution["status"],
              confidence=resolution["confidence"], actions=ctx.actions_taken,
              pending_action=bool(ctx.new_pending_action), tool_errors=ctx.tool_errors,
              identified_now=ctx.identified_now)
    return updates
