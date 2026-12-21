# 5. Implementation Plan

## 5.1 Target file layout

```
starter/
├── 01_external_db_setup.ipynb      # + more reservations/users for test scenarios
├── 02_core_db_setup.ipynb          # + 10+ articles, extra sample tickets, customer_memory table
├── 03_agentic_app.ipynb            # only `from agentic.workflow import orchestrator` + test runs
├── 03_agentic_app.py               # command-line entry point: chat, --demo scenarios, --sandbox (see starter/README.md)
├── README.md                       # how to set up and run the project
├── data/models/udahub.py           # + CustomerMemory model
├── agentic/
│   ├── config.py                   # model names, thresholds, DB paths, LLM client factory
│   ├── state.py                    # UDAHubState, Classification, Resolution, EscalationNote
│   ├── observability.py            # structured JSON logger
│   ├── workflow.py                 # StateGraph assembly -> `orchestrator`
│   ├── agents/
│   │   ├── common.py               # model, conversation window, context block, resolver runner
│   │   ├── react_agent.py          # ReAct tool loop built from scratch (StateGraph)
│   │   ├── intake.py
│   │   ├── classifier.py
│   │   ├── supervisor.py           # routing rules (pure functions)
│   │   ├── knowledge_resolver.py
│   │   ├── account_operations.py
│   │   ├── clarify.py
│   │   ├── decision_gate.py
│   │   ├── escalation.py
│   │   └── memory_writer.py
│   ├── tools/
│   │   ├── db.py                   # engines + sessions for both DBs
│   │   ├── context.py              # ToolContext: identity binding, run log
│   │   ├── cultpass_service.py     # CultPass DB logic + business rules
│   │   ├── cultpass_mcp_server.py  # MCP server exposing cultpass_service
│   │   ├── udahub_mcp_server.py    # MCP server exposing knowledge search
│   │   ├── mcp_client.py           # persistent MCP sessions for the agents' tools
│   │   ├── cultpass_tools.py       # customer-bound LangChain tools -> CultPass MCP
│   │   ├── udahub_tools.py         # tickets, escalation, memory; search_knowledge -> MCP
│   │   ├── knowledge.py            # vector index + retrieval
│   │   └── registry.py             # account_id -> integration tool set
│   └── design/                     # this documentation
├── tests/                          # (solution/ only) 82 pytest tests
│   ├── conftest.py                 # sandbox copy of both DBs, dates shifted to now
│   ├── test_routing.py             # supervisor rules, decision gate, priority (no LLM)
│   ├── test_tools.py               # MCP servers, business rules, identity, confirmation
│   ├── test_memory.py              # tickets, long-term memory, state restore
│   ├── test_knowledge.py           # RAG: fallback, semantic search, past cases
│   ├── test_workflow.py            # graph structure, no prebuilt, paths
│   └── test_e2e_scenarios.py       # 12 full conversations with the LLM
├── pytest.ini, requirements.txt (pinned), .env.example, .gitignore
```

## 5.2 Build order

| Step | Work | Done when |
|---|---|---|
| 1 | **Data:** add 10+ KB articles; add reservations for several users; add sample tickets covering every category; add the `CustomerMemory` model | both setup notebooks run cleanly and the 14-article assertion passes |
| 2 | **Config and LLM client:** `ChatOpenAI` / `OpenAIEmbeddings` with the Vocareum base URL and `VOCAREUM_API_KEY` from `.env` | one test call succeeds |
| 3 | **Tools:** CultPass and UDA-Hub tools with business rules and the `{ok, data, error}` result format | `test_tools.py` passes |
| 4 | **Knowledge index:** build, search, keyword fallback | known questions return the right article above the threshold; an off-topic question falls below it |
| 5 | **State + deterministic nodes:** intake, supervisor, decision gate, memory writer | `test_routing_rules.py` passes |
| 6 | **LLM agents:** classifier, knowledge resolver, account ops, clarify, escalation | each one works alone on sample inputs |
| 7 | **Workflow:** wire the graph and the checkpointer; export `uda_hub_graph.png` to this folder | `03_agentic_app.ipynb` chat works for several turns |
| 8 | **End-to-end scenarios + logs** | all scenarios in 5.4 behave as expected; logs explain every decision |
| 9 | **README** for the project (setup, run, tests, design links) | a fresh setup works by following the README |

## 5.3 Logging and observability

Each node writes **one structured JSON line** to `logs/uda_hub.jsonl` ([observability.py](../observability.py); set `UDAHUB_LOG_CONSOLE=1` to also print them):

```json
{"ts": "2026-12-21T10:02:11Z", "ticket_id": "1", "account_id": "cultpass",
 "node": "supervisor", "event": "route",
 "route": "escalate", "reason": "blocked_account",
 "category": "login_access", "confidence": 0.91, "duration_ms": 3}
```

Events logged: `intake.loaded`, `classifier.result`, `supervisor.route`, `tool.call` (name, arguments with emails redacted, `ok`, `duration_ms`), `resolver.result`, `gate.decision`, `clarify.reply`, `escalation.created`, `escalation.acknowledged`, `memory.saved`, `knowledge.index_built`, `knowledge.fallback`. Because each line is JSON with `ticket_id`, you can search with `jq` or pandas, for example "every escalation for blocked accounts" or "average resolution confidence per category".

## 5.4 End-to-end test scenarios

| # | Scenario | Expected route | Expected outcome |
|---|---|---|---|
| 1 | Login problem, active user | knowledge | Reset steps, `resolved`, source = login article |
| 2 | Login problem, blocked user (Alice) | escalate | `escalated`, reason `blocked_account`, P2 (tested) |
| 3 | "What does my plan include / how many left?" | account_ops | Tier and quota from the DB + benefits article |
| 4 | Book an experience: ask, confirm, book | account_ops twice | Confirmation asked first, booked after "yes", slots decremented |
| 5 | Book a premium event on a basic tier | account_ops | Refused politely with the reason (tool rule), upgrade info from KB |
| 6 | Cancel a reservation that belongs to another user | account_ops | Tool refuses (ownership), no data leaked |
| 7 | Refund request | escalate | `refund_request`, no refund promised |
| 8 | "I want a human" | escalate | `human_requested`, summary contains the conversation |
| 9 | Vague message, then clarified | clarify, then knowledge | One question asked, then resolved |
| 10 | Question not in the KB | knowledge, then escalate | `cannot_resolve`, `low_confidence`, P3 |
| 11 | New session for a returning customer | any | Reply reflects the stored preference (e.g. language) and mentions the recent ticket when relevant |
| 12 | Customer writes again on an escalated ticket | escalate (acknowledge) | No new resolution attempt; message added to the hand-off |

These scenarios are implemented in [tests/test_e2e_scenarios.py](../../tests/test_e2e_scenarios.py) and run as demos with `python 03_agentic_app.py --demo`. They check **routing, status, database effects and memory**, not exact LLM wording.

**Test suite (implemented):** 82 tests, all passing. 61 run offline in about 3 seconds (routing rules, decision gate, priority, tools and business rules, MCP servers, tickets and memory, graph structure); 21 use the API (semantic retrieval plus 12 end-to-end scenarios). Every session works on a date-shifted copy of the databases. See the "Tests" section of the [solution README](../../README.md).

**What testing found and fixed:**

| Found by | Problem | Fix |
|---|---|---|
| e2e: login | The classifier sent "I can't log in" to the account agent, which then claimed it had "resent the reset email" | Login examples added to the classifier; an honesty rule; `resolved` without an action is relabelled `answered` |
| e2e: plan question | A knowledge answer contained "[insert specific features here]" | "What does MY plan include" now needs account data; the decision gate escalates placeholders |
| e2e: preferences | "interests: Samba Night" was stored from a cancellation request | A strict preference-extraction prompt with negative examples |
| e2e: vague message | Classifier confidence 0.6 sat exactly on the threshold | `CLASSIFIER_MIN_CONFIDENCE` raised to 0.7 |
| e2e: cancel (repeated) | The agent sometimes asked "shall I cancel?" without the preview call, so "yes" didn't count; earlier memory with a reservation id let it skip live data | The account agent must call a tool first for known customers (`tool_choice="required"`); the pending confirmation is spelled out in the prompt as the exact call to make; no internal ids in memory summaries; the knowledge agent must search before answering. The cancel flow then passed 6 out of 6 repeated runs |

## 5.5 Configuration (defaults)

| Setting | Default |
|---|---|
| Chat model | `gpt-4o-mini`, temperature 0 |
| Embedding model | `text-embedding-3-small` |
| LLM base URL | `https://openai.vocareum.com/v1` (from `.env`, overridable) |
| `CLASSIFIER_MIN_CONFIDENCE` | 0.7 |
| `RETRIEVAL_MIN_SCORE` | 0.35 (calibrated, see 03 §3.4) |
| `RESOLUTION_MIN_CONFIDENCE` | 0.7 (0.8 in keyword-fallback mode) |
| `MAX_CLARIFICATIONS` | 2 |
| `CONTEXT_MESSAGES` | 6 |
| `KB_TOP_K` | 3 |

## 5.6 Known limitations (accepted for this project)

* Customer identity comes from the ticket metadata, or from an email given in chat. There is no real authentication.
* `MemorySaver` is in-memory. Persistence across restarts relies on rebuilding from `ticket_messages`.
* The vector index is rebuilt at startup. That is fine for tens of articles, but a persistent vector store would be needed at scale.
* There is no real hand-off channel. Escalation writes to `udahub.db` for a human team's queue to pick up.
