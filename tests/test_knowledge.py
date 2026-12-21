"""Knowledge retrieval (RAG): keyword fallback offline, semantic search with the embeddings API."""
import pytest

from agentic.config import RETRIEVAL_MIN_SCORE
from agentic.tools import knowledge
from agentic.tools.context import ToolContext
from agentic.tools.udahub_tools import make_knowledge_tool


def test_knowledge_base_has_at_least_14_articles():
    index = knowledge.KnowledgeIndex("cultpass")
    kb = [d for d in index._load_documents() if d.metadata["source"] == "kb"]
    assert len(kb) >= 14


def test_keyword_fallback_when_embeddings_are_unavailable(monkeypatch):
    def broken():
        raise ConnectionError("embeddings endpoint down")
    monkeypatch.setattr(knowledge, "get_embeddings", broken)
    index = knowledge.KnowledgeIndex("cultpass")
    index.build()
    assert index.mode == "keyword"
    results, best = index.search("forgot password, cannot login")
    assert results and results[0]["title"] == "How to Handle Login Issues?"


@pytest.mark.api
@pytest.mark.parametrize("question, expected_title", [
    ("I can't log in to my account", "How to Handle Login Issues?"),
    ("my QR code won't scan at the door", "QR Code Not Working at the Venue"),
    ("the app keeps crashing", "App Crashes or Won't Load: Troubleshooting"),
    ("can I bring my friend along", "Bringing a Guest to an Experience"),
    ("my account got suspended", "Blocked or Suspended Accounts"),
])
def test_semantic_search_finds_the_right_article(question, expected_title):
    results, best, mode = knowledge.search_knowledge_base("cultpass", question)
    assert mode == "embeddings"
    assert results[0]["title"] == expected_title and best >= RETRIEVAL_MIN_SCORE


@pytest.mark.api
@pytest.mark.parametrize("question", ["what's the weather in Rio tomorrow", "can I bring my dog to samba night"])
def test_unrelated_questions_return_no_article(question):
    results, best, _ = knowledge.search_knowledge_base("cultpass", question)
    assert results == [] and best < RETRIEVAL_MIN_SCORE


@pytest.mark.api
def test_search_tool_goes_through_mcp_and_records_scores():
    ctx = ToolContext(account_id="cultpass", ticket_id="t-kb")
    result = make_knowledge_tool(ctx).invoke({"query": "how many experiences do I get each month"})
    assert result["ok"] and result["data"]["articles"]
    assert ctx.retrieval_scores and ctx.retrieval_mode == "embeddings"


@pytest.mark.api
def test_resolved_cases_become_searchable():
    """Long-term memory by semantic search: a resolved case is found for a similar later question."""
    knowledge.get_index("cultpass")
    knowledge.add_past_ticket("cultpass", "t-past-1",
                              "[technical_issue] Ticket scanner at the Lapa venue rejected the code -> resolved: "
                              "staff checked the customer in manually with the reservation id.")
    results, _, _ = knowledge.search_knowledge_base("cultpass", "scanner at Lapa rejected my code", k=5)
    assert any(r["source"] == "past_ticket" for r in results)
