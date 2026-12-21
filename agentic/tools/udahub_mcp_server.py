"""UDA-Hub knowledge MCP server: retrieval over the core database's knowledge base.

Used in-process by the agents (see mcp_client.py); can also run over stdio:

    python -m agentic.tools.udahub_mcp_server      (from the starter/ folder)
"""
import sys
from pathlib import Path

# Allow running as a script (python agentic/tools/<server>.py): put starter/ on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastmcp import FastMCP  # noqa: E402

from agentic.tools.context import ok
from agentic.tools.knowledge import search_knowledge_base

mcp = FastMCP("udahub-knowledge")


@mcp.tool
def search_knowledge(account_id: str, query: str) -> dict:
    """Semantic search over the account's knowledge articles and resolved past cases.
    Returns only articles above the relevance threshold, plus the best score and retrieval mode."""
    articles, best, mode = search_knowledge_base(account_id, query)
    return ok({"articles": articles, "best_score": best, "mode": mode})


if __name__ == "__main__":
    mcp.run()
