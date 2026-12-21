# 4. Memory and Knowledge Retrieval

## 4.1 Three layers of memory

```mermaid
flowchart LR
    subgraph L1["State (one graph run)"]
        S[UDAHubState<br/>classification, route,<br/>resolution, escalation]
    end
    subgraph L2["Short-term (one ticket/session)"]
        CP[(Checkpointer<br/>MemorySaver<br/>key: thread_id = ticket_id)]
    end
    subgraph L3["Long-term (across tickets)"]
        TM[(ticket_messages<br/>ticket_metadata)]
        CM[(customer_memory<br/>preferences + resolution summaries)]
    end

    S -- saved after every node --> CP
    CP -- restored on next message --> S
    S -- memory_writer --> TM
    S -- memory_writer --> CM
    TM -- intake: recent tickets --> S
    CM -- intake: recall --> S
    CM -- indexed --> VS[(Vector index)]
```

| Layer | What | Where | Lifetime | Used for |
|---|---|---|---|---|
| **State** | the fields of `UDAHubState` | in the graph | one invocation | passing results between nodes |
| **Short-term** | conversation `messages` + the per-ticket fields | `MemorySaver` checkpointer, `thread_id = ticket_id` | the session (process lifetime) | multi-turn chat: follow-ups, confirmations, clarification answers |
| **Long-term: ticket history** | every message, status, issue type, tags | `udahub.db` (`ticket_messages`, `ticket_metadata`) | permanent | audit trail, reloading a ticket after a restart, giving the escalation human the full story |
| **Long-term: customer memory** | preferences and resolution summaries | `udahub.db` (`customer_memory`, new) | permanent | personalisation and "you contacted us about X last week" |

**Recovery after a restart.** `MemorySaver` lives in memory only. If a thread is not in the checkpointer but the ticket exists in `udahub.db`, intake rebuilds the recent `messages` from `ticket_messages` (the last 10). The conversation continues, and no extra persistent checkpointer is needed. (`langgraph-checkpoint-sqlite` could replace this later. It isn't in `requirements.txt`, so the design does not depend on it.)

**Context-window control.** Specialist agents receive the last 6 messages plus the context block, not the whole history. Older turns of long tickets are represented by the stored summary.

## 4.2 Long-term memory schema (new table)

Added to `data/models/udahub.py`, so `02_core_db_setup.ipynb` creates it through `Base.metadata.create_all`:

```python
class CustomerMemory(Base):
    __tablename__ = "customer_memory"
    memory_id  = Column(String, primary_key=True)
    account_id = Column(String, ForeignKey("accounts.account_id"), nullable=False)
    user_id    = Column(String, ForeignKey("users.user_id"), nullable=False)
    kind       = Column(String, nullable=False)   # "preference" | "resolution"
    key        = Column(String, nullable=False)   # e.g. "language", "interest", ticket_id
    value      = Column(Text,   nullable=False)
    source_ticket_id = Column(String, ForeignKey("tickets.ticket_id"))
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    __table_args__ = (UniqueConstraint("user_id", "kind", "key", name="uq_memory_key"),)
```

Example rows:

| kind | key | value |
|---|---|---|
| preference | language | `pt-BR` |
| preference | interests | `samba, live music` |
| resolution | `<ticket_id>` | `login_access: blocked account, escalated P2, unblocked by support lead` |

**Preference extraction** runs on each new customer message with a strict prompt: only explicit statements about themselves ("I prefer...", "I love..."). In testing, an earlier, looser prompt stored "interests: Samba Night" from a cancellation request, and "contact_channel: email" from a customer giving their email address. The strict prompt removed both, and still stored `language = Portuguese` from "Prefiro falar em português". A later ticket from the same customer, written in English, was answered in Portuguese.

**What is stored, and what is not:** only facts the customer stated or outcomes of the ticket. Nothing the model infers about the customer's personality, and no payment data. A preference is updated (not duplicated) when the same `kind` and `key` appear again.

**How it is used.** Intake loads the user's memory into `long_term_memory`. Each LLM prompt gets a short context block, for example:
```
Customer: Bob Stone, premium tier, subscription active, 3 of 7 monthly experiences left.
Preferences: language=pt-BR; interest=samba, live music.
Recent tickets: 2026-12-10 reservation (resolved): cancelled Samba Night booking.
```

## 4.3 Knowledge retrieval (RAG)

**How it works, end to end:**
1. A resolver agent calls `search_knowledge(query)`. The tool adds the ticket's `account_id` and calls the `udahub-knowledge` **MCP server** ([udahub_mcp_server.py](../tools/udahub_mcp_server.py)).
2. On the first search for an account, [knowledge.py](../tools/knowledge.py) builds the index. It loads that account's knowledge articles and resolved past cases from `udahub.db`, embeds them (`text-embedding-3-small`) and keeps them in an `InMemoryVectorStore`.
3. The query is embedded and compared by cosine similarity. Past cases get a 0.05 penalty so approved articles rank first. Only results scoring at least `RETRIEVAL_MIN_SCORE` (0.35) are returned, with the best score and the retrieval mode.
4. The agent must answer only from the returned articles, or report `cannot_resolve`. If no search reached the threshold, the node forces `cannot_resolve`, and the decision gate escalates.

**Long-term memory uses the same semantic search.** When a ticket is resolved, its anonymised summary is embedded into the account's index (`source = "past_ticket"`). A later, similar ticket from any customer can find how it was solved, by meaning rather than by keywords. The customer's own preferences and recent tickets are recalled exactly, by user, at intake.

```mermaid
flowchart LR
    subgraph Build["Index build (startup, per account)"]
        KB[(knowledge table<br/>14+ articles)] --> D1[doc = title + content + tags]
        RS[(customer_memory<br/>kind = resolution)] --> D2[doc = anonymised resolution summary]
        D1 --> EMB[OpenAI embeddings<br/>text-embedding-3-small]
        D2 --> EMB
        EMB --> VS[(InMemoryVectorStore<br/>metadata: account_id, article_id,<br/>source = kb or past_ticket)]
    end
    subgraph Query["search_knowledge(query)"]
        Q[customer question] --> QE[embed]
        QE --> VS
        VS --> TOP[top-k = 3 with cosine scores,<br/>filtered by account_id]
        TOP --> F{top score >= 0.35?}
        F -->|yes| CTX[articles returned to agent]
        F -->|no| NONE[empty result + low score,<br/>agent returns cannot_resolve]
    end
```

Design choices:

* **One document per article, no chunking.** The articles are short (well under 1,000 tokens), and chunking would split the *Suggested phrasing* away from its steps.
* **Embedding text** = `title + tags + content`. The tags (for example `login, password, access`) help short queries match.
* **Past resolutions are a second source** (`source="past_ticket"`) and are added to the index when Memory Writer stores them. They are anonymised (no names or emails) and shared at **account level**, so a fix found for one customer helps the next. The KB article always ranks higher when the scores are close, because it is the approved policy.
* **Fallback.** If the embeddings endpoint is unavailable, `search_knowledge` falls back to keyword-overlap scoring on title and tags. It logs a `knowledge.fallback` event, and the decision gate requires 0.8 confidence while this mode is active.
* **Account isolation.** Every search filters on `account_id`, so tenants never see each other's knowledge.

## 4.4 Knowledge base coverage

The starter had 4 articles and the project requires at least 14. `data/external/cultpass_articles.jsonl` now has **20**, chosen so every routing category has a source. Articles also say **when to escalate**, which gives the resolvers a policy basis for handing off.

| # | Article | Category it supports | Escalation cue in the article |
|---|---|---|---|
| 1 | How to Reserve a Spot for an Event *(original)* | reservation | none |
| 2 | What's Included in a CultPass Subscription *(original)* | subscription | none |
| 3 | How to Cancel or Pause a Subscription *(original)* | subscription | no refunds without a support lead |
| 4 | How to Handle Login Issues? *(original)* | login_access | persistent login issues |
| 5 | How to Cancel or Change a Reservation | reservation | none |
| 6 | No-Show and Late Arrival Policy | reservation | venue at fault |
| 7 | QR Code Not Working at the Venue | technical_issue / reservation | code still fails or entry refused |
| 8 | Premium Experiences and Extra Fees | experience_info / subscription | none |
| 9 | Monthly Quota: Reset Date and Unused Experiences | subscription | none |
| 10 | Upgrading or Downgrading Your Plan | subscription | none |
| 11 | Refund Policy and How Refund Requests Are Handled | billing_refund | always |
| 12 | Payment Failed or Card Declined | billing_refund | double charge |
| 13 | Blocked or Suspended Accounts | account_status | always |
| 14 | Updating Email or Profile Details | account_status | lost access to old email |
| 15 | App Crashes or Won't Load: Troubleshooting | technical_issue | persists after the steps |
| 16 | Finding Experiences by City, Date or Type | experience_info | none |
| 17 | Bringing a Guest to an Experience | reservation / experience_info | none |
| 18 | Accessibility and Special Assistance at Experiences | experience_info | venue confirmation needed |
| 19 | Privacy and Data Deletion Requests | account_status | formal data or legal requests |
| 20 | Contacting Human Support and Response Times | general_question / escalation | user asks for a human |

When the Escalation Agent tells the customer what happens next, it quotes the response times from article 20 (4 hours for urgent issues, 2 business days for billing, 1 business day otherwise). It looks them up with `search_knowledge`, so the times are never hard-coded in a prompt.
