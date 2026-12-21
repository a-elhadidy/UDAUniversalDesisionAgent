"""Knowledge retrieval (RAG) over the UDA-Hub knowledge base.

One index per account, built lazily on the first search:
- documents = knowledge articles (source "kb") + summaries of resolved past
  tickets (source "past_ticket"), filtered by account_id;
- one document per article (articles are short; chunking would split the
  "Suggested phrasing" from its steps);
- embeddings + cosine similarity (InMemoryVectorStore). If the embeddings
  endpoint fails, a keyword-overlap fallback is used and the mode is reported,
  so the decision gate can demand more confidence.
"""
import re
import threading

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from agentic.config import KB_TOP_K, PAST_TICKET_SCORE_PENALTY, RETRIEVAL_MIN_SCORE, get_embeddings
from agentic.observability import log_event
from agentic.tools.db import core_session, udahub

_STOPWORDS = set("""a an and are as at be but by can do does for from have how i if in is it its
me my no not of on or our so that the their them there this to was we what when where which who
why will with you your yours cultpass""".split())


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-zà-ú0-9]+", text.lower()) if len(w) > 2 and w not in _STOPWORDS}


class KnowledgeIndex:
    def __init__(self, account_id: str):
        self.account_id = account_id
        self.documents: list[Document] = []
        self.store: InMemoryVectorStore | None = None
        self.mode = "uninitialised"

    def _load_documents(self) -> list[Document]:
        docs = []
        with core_session() as session:
            for art in session.query(udahub.Knowledge).filter_by(account_id=self.account_id):
                docs.append(Document(
                    page_content=f"{art.title}\nTags: {art.tags}\n\n{art.content}",
                    metadata={"source": "kb", "id": art.article_id, "title": art.title},
                ))
            for mem in (session.query(udahub.CustomerMemory)
                        .filter_by(account_id=self.account_id, kind="resolution")):
                docs.append(_past_ticket_doc(mem.key, mem.value))
        return docs

    def build(self) -> None:
        self.documents = self._load_documents()
        try:
            store = InMemoryVectorStore(get_embeddings())
            store.add_documents(self.documents)
            self.store, self.mode = store, "embeddings"
        except Exception as exc:
            self.store, self.mode = None, "keyword"
            log_event("knowledge.fallback", account_id=self.account_id, error=repr(exc))
        log_event("knowledge.index_built", account_id=self.account_id, mode=self.mode,
                  documents=len(self.documents))

    def add(self, doc: Document) -> None:
        self.documents.append(doc)
        if self.store is not None:
            try:
                self.store.add_documents([doc])
            except Exception as exc:
                log_event("knowledge.add_failed", account_id=self.account_id, error=repr(exc))

    def _scored(self, query: str, k: int) -> list[tuple[Document, float]]:
        if self.store is not None:
            return self.store.similarity_search_with_score(query, k=k)
        q = _tokens(query)
        if not q:
            return []
        scored = []
        for doc in self.documents:
            head = _tokens(doc.metadata.get("title", "") + " " + doc.page_content.split("\n\n")[0])
            body = _tokens(doc.page_content)
            score = (len(q & head) * 2 + len(q & body)) / (3 * len(q))
            scored.append((doc, score))
        return sorted(scored, key=lambda x: x[1], reverse=True)[:k]

    def search(self, query: str, k: int = KB_TOP_K) -> tuple[list[dict], float]:
        results = []
        for doc, score in self._scored(query, k + 2):
            if doc.metadata["source"] == "past_ticket":
                score -= PAST_TICKET_SCORE_PENALTY
            results.append({
                "source": doc.metadata["source"],
                "title": doc.metadata.get("title"),
                "score": round(float(score), 3),
                "content": doc.page_content,
            })
        results.sort(key=lambda r: r["score"], reverse=True)
        best = results[0]["score"] if results else 0.0
        relevant = [r for r in results if r["score"] >= RETRIEVAL_MIN_SCORE][:k]
        return relevant, best


def _past_ticket_doc(ticket_id: str, summary: str) -> Document:
    return Document(
        page_content=f"Resolved support case\n\n{summary}",
        metadata={"source": "past_ticket", "id": ticket_id, "title": f"Past case {ticket_id[:8]}"},
    )


_indexes: dict[str, KnowledgeIndex] = {}
_lock = threading.Lock()


def get_index(account_id: str) -> KnowledgeIndex:
    with _lock:
        if account_id not in _indexes:
            index = KnowledgeIndex(account_id)
            index.build()
            _indexes[account_id] = index
        return _indexes[account_id]


def search_knowledge_base(account_id: str, query: str, k: int = KB_TOP_K) -> tuple[list[dict], float, str]:
    """Returns (relevant articles, best score, retrieval mode)."""
    index = get_index(account_id)
    results, best = index.search(query, k)
    return results, best, index.mode


def add_past_ticket(account_id: str, ticket_id: str, summary: str) -> None:
    """Make a resolved ticket's (anonymised) summary searchable for future tickets."""
    if account_id in _indexes:
        _indexes[account_id].add(_past_ticket_doc(ticket_id, summary))
