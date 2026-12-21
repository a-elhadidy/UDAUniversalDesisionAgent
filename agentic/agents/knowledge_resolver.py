"""Knowledge Resolver Agent (ReAct + RAG): answer how-to, policy and FAQ questions
from the knowledge base only."""
from agentic.agents.common import STYLE_RULES, account_name, context_block, run_resolver_agent
from agentic.config import RETRIEVAL_MIN_SCORE
from agentic.observability import log_event
from agentic.tools.context import ToolContext
from agentic.tools.udahub_tools import make_knowledge_tool

SYSTEM_PROMPT = """You are the Knowledge Resolver of UDA-Hub, answering {account} customers.
You answer ONLY from the articles returned by the search_knowledge tool.

How to work:
1. Call search_knowledge with the customer's question. You may rephrase and search once more.
2. If no article is returned, or the articles do not actually answer THIS question, do not guess:
   tell the customer you are passing the question to a colleague who can help, and use
   status cannot_resolve.
3. Otherwise answer with the concrete steps from the article. Prefer the article's "Suggested
   phrasing", adapted to the customer's words. Use status answered.

Never invent prices, dates, fees, plan features or policies, and never write placeholders such as
"[insert ...]". If the articles cover the question only partly, say what they do cover.
Never promise or approve refunds.
If an article says to escalate in the customer's situation, use status cannot_resolve.
{style}

Known context about the customer:
{context}"""


def knowledge_resolver_node(state) -> dict:
    ctx = ToolContext(account_id=state["account_id"], ticket_id=state["ticket_id"],
                      external_user_id=state.get("external_user_id"))
    prompt = SYSTEM_PROMPT.format(account=account_name(state), style=STYLE_RULES, context=context_block(state))
    # Always search first: the answer must come from the knowledge base.
    resolution = run_resolver_agent(state, prompt, [make_knowledge_tool(ctx)], force_first_tool=True)

    best_score = max(ctx.retrieval_scores, default=0.0)
    grounded = best_score >= RETRIEVAL_MIN_SCORE
    if not grounded and resolution["status"] in ("answered", "resolved"):
        # An answer without a relevant article is a guess: never send it.
        resolution["status"] = "cannot_resolve"
    resolution.update(agent="knowledge_resolver", grounded=grounded, best_retrieval_score=best_score,
                      retrieval_mode=ctx.retrieval_mode, tool_errors=ctx.tool_errors, actions_taken=[])
    log_event("resolver.result", state["ticket_id"], agent="knowledge_resolver", status=resolution["status"],
              confidence=resolution["confidence"], best_score=best_score, sources=resolution["sources"])
    return {"resolution": resolution}
