# 2. Agents and Tools

## 2.1 Overview

| Node | File (`agentic/agents/`) | Kind | Tools | Writes to state |
|---|---|---|---|---|
| Intake | `intake.py` | code | ticket + memory functions, integration snapshot | `customer`, `long_term_memory`, `ticket_status`, ticket context |
| Classifier Agent | `classifier.py` | LLM, structured output | none | `classification` |
| Supervisor | `supervisor.py` | code (routing policy) | none | `route`, `route_reason`, `failed_resolutions` |
| Knowledge Resolver Agent | `knowledge_resolver.py` | ReAct agent (hand-built, `react_agent.py`) | `search_knowledge` | `resolution` |
| Account Operations Agent | `account_operations.py` | ReAct agent (hand-built, `react_agent.py`) | CultPass tools, `search_knowledge` | `resolution`, `pending_action`, identity |
| Clarify | `clarify.py` | LLM | none | `messages`, `clarification_count`, `ticket_status` |
| Decision gate | `decision_gate.py` | code | none | `route`, `route_reason`, `messages` (the approved answer), `ticket_status` |
| Escalation Agent | `escalation.py` | LLM, structured output | `escalate_ticket`, knowledge search (response times) | `escalation`, `messages`, `ticket_status` |
| Memory Writer | `memory_writer.py` | code + small LLM extraction | ticket + memory functions | DB only; `ticket_status` |

All LLM nodes use gpt-4o-mini at temperature 0 (`agentic/config.py`). Shared helpers (conversation window, context block, the ReAct runner) are in `agentic/agents/common.py`. Resolver agents do **not** write to `messages`: the decision gate adds their answer only if it passes, so a rejected draft never reaches the customer.

Every LLM node receives a **context block** built from state: the customer's name, subscription tier and status, the blocked flag, remembered preferences (for example the language they prefer) and summaries of recent tickets. Answers are personalised without the agent having to look these up again.

## 2.2 Agent specifications

### Intake (code)
* **Purpose:** turn a raw message into a ticket with context.
* **Steps:**
  1. Read `thread_id`, `account_id`, `external_user_id` and `channel` from the config or state.
  2. Load the ticket from `udahub.db`, or create `Ticket`, `TicketMetadata(status="open")` and the first `TicketMessage`.
  3. Resolve the customer: map the UDA-Hub `User` to `external_user_id`, then load the CultPass user, subscription and quota (`get_customer_snapshot` of the account's integration).
  4. Save the new customer message to `ticket_messages` right away (audit trail even if a later step fails). If the checkpointer has no history but the ticket exists in the DB, rebuild `messages` from it.
  5. Load long-term memory: `customer_memory` rows plus the last 3 tickets of this user (category, status, resolution summary).
  6. Choose a short-cut if one applies (escalated ticket, or a pending confirmation).
* **Why code:** loading data needs no judgement. Doing it deterministically saves LLM calls and avoids made-up profile facts.

### Classifier Agent (LLM)
* **Purpose:** understand the ticket.
* **Input:** the last customer message, the previous turns (up to 6), the context block, channel and tags.
* **Output:** a `Classification` (see [01 §1.5](01_architecture.md#15-shared-state)) through `with_structured_output`.
* **Prompt essentials:** category definitions with examples (taken from the knowledge-base topics); `needs_account_data` examples ("what does MY plan include" is true, "how do I cancel?" and login problems are false); `requests_human=true` only when the customer literally asks for a person; low `confidence` when the message is vague ("it doesn't work") rather than guessing.
* **Tested lesson:** without the login example the classifier sent "I can't log in" to the account agent, which then invented an action. The example in the prompt and the honesty rule in the account agent fixed it.

### Supervisor (code)
* **Purpose:** decide the route from the classification, the customer record and the policy rules.
* **Logic:** the ordered rule table in [03 §3.3](03_routing_and_escalation.md#33-routing-policy-supervisor). The first matching rule wins. It writes `route_reason` so every decision can be explained in the logs.

### Knowledge Resolver Agent (ReAct)
* **Purpose:** answer how-to, policy and FAQ questions from the knowledge base only.
* **Tools:** `search_knowledge(query, k=3)`.
* **Behaviour:**
  1. Search with the customer's question (it may rephrase and search again, at most 2 searches).
  2. If no article is returned, or the articles don't answer this question, return `status="cannot_resolve"`. Do not improvise policy.
  3. Answer in the customer's language, using the article's *Suggested phrasing* where it exists, and give the steps.
  4. Return a `Resolution` with `sources` = the article titles used and a confidence value.
* **Guardrails:** state no facts that are missing from the retrieved articles (no prices, dates, plan features or promises) and no placeholders. Never offer refunds.
* **Enforced in code:** if no search scored at or above the retrieval threshold, an `answered` status is changed to `cannot_resolve` (the answer is a guess).

### Account Operations Agent (ReAct)
* **Purpose:** answer questions that depend on this customer's data, and carry out account actions.
* **Tools:** `identify_customer`, `get_my_account`, `list_my_reservations`, `search_experiences`, `reserve_experience`, `cancel_reservation`, and also `search_knowledge` for policy context (for example the premium-event rules).
* **Behaviour:**
  * Read before writing: check the profile, quota and slots before suggesting an action.
  * **Write actions need two steps.** First it describes the exact action and sets `pending_action`, then waits for the customer. The write tool runs only with `confirmed=True` after the customer says yes. Tools refuse to run if they are not confirmed.
  * Business checks happen inside the tools, not only in the prompt: blocked user, cancelled subscription, quota used up, no slots, premium event on a basic tier, reservation not owned by the customer.
  * The prompt states the situation explicitly, built in code: "identified as <name>, never ask for the email" (or "NOT identified"), and for a pending confirmation, the exact call to make if the customer agrees (`cancel_reservation(reservation_id='…', confirmed=true)`).
  * For a known customer, the first step must call a tool (`tool_choice="required"`), so answers always start from live data, never from memory. The Knowledge Resolver is likewise forced to search before answering.
  * Honesty rule: only an `ok=true` result from a write tool changes anything. The agent cannot send emails, reset passwords, unblock accounts or refund, and must never claim it did. In code, a `resolved` status without any completed action is relabelled `answered`.
* **Output:** a `Resolution`. If a tool returns an error the agent cannot fix, it returns `cannot_resolve`, which goes to escalation.

### Clarify (LLM)
* **Purpose:** when the classifier is unsure, ask **one** specific question instead of guessing (for example "Is this about logging in to the app, or about a booking?").
* Increases `clarification_count`. The supervisor escalates after 2 clarifications without progress.
* **Second mode, small talk:** greetings, thanks and goodbyes (category `small_talk`) get a short friendly reply. This stops "thanks!" from being sent to the knowledge base and escalated for lack of an article.

### Decision gate (code)
* Checks the resolver's `Resolution` against the thresholds in [03 §3.4](03_routing_and_escalation.md#34-confidence-thresholds) and sends the ticket either on to Memory Writer (reply to customer) or to Escalation.

### Escalation Agent (LLM)
* **Purpose:** hand the ticket to a human cleanly, and tell the customer what happens next.
* **Reason and priority are decided in code** (`route_reason` from the supervisor or gate; `assign_priority`, see [03 §3.5](03_routing_and_escalation.md#35-urgency-and-priority)).
* **LLM output (structured):**
  ```python
  class EscalationNote(BaseModel):
      summary: str              # 3 to 5 lines: who, what, what was tried, what is needed
      suggested_next_step: str
      customer_reply: str       # empathetic, quotes response times, no promises about outcome
  ```
* The response times come from the "Contacting Human Support" article, looked up with the knowledge search, so they are not hard-coded in a prompt.
* The node then calls `escalate_ticket(...)`, which sets `ticket_metadata.status="escalated"`, stores the summary as a `system` ticket message, and adds the tags `escalated, <reason>, <priority>`.
* If the ticket is already escalated and the customer writes again, it only acknowledges the message and adds it to the hand-off.

### Memory Writer (code + small LLM extraction)
* Saves the turn's AI reply to `ticket_messages` (the customer message was saved by intake).
* Updates `ticket_metadata.status`, `main_issue_type` (the category) and `tags`.
* When a ticket becomes `resolved` or `escalated`, it writes a **resolution summary** to `customer_memory` (and indexes it for retrieval; see [04](04_memory_and_rag.md)).
* Runs a small structured extraction for **lasting preferences** that the customer stated (language, preferred contact channel, interests such as "loves samba", accessibility needs) and adds or updates them in `customer_memory`.

## 2.3 Tool catalogue

Tools live in `agentic/tools/`. Each one is a LangChain `@tool` with a clear docstring, typed arguments, and a JSON-serialisable result of the form `{"ok": bool, "data": ..., "error": str | None}`. Tools do not raise errors to the LLM. They return `ok=false` with a readable reason. Every call is logged (`tool.call`) with arguments (emails redacted), result and duration.

| File | Contents |
|---|---|
| `tools/db.py` | engines and sessions for both databases (absolute paths from `config.py`) |
| `tools/context.py` | `ToolContext`: identity binding, run log, collected outcomes |
| `tools/cultpass_service.py` | all CultPass DB reads and writes, with the business rules |
| `tools/cultpass_mcp_server.py` | **MCP server** `cultpass`: exposes the service as MCP tools |
| `tools/udahub_mcp_server.py` | **MCP server** `udahub-knowledge`: exposes knowledge search |
| `tools/mcp_client.py` | MCP client: one persistent session per server on a background event loop |
| `tools/cultpass_tools.py` | the LLM-facing CultPass tools: customer-bound wrappers that call the CultPass MCP server |
| `tools/udahub_tools.py` | tickets, escalation, long-term memory; the `search_knowledge` tool (calls the knowledge MCP server) |
| `tools/knowledge.py` | the vector index and retrieval |
| `tools/registry.py` | `account_id` → integration (customer snapshot, email lookup, tool factory) |

### MCP layer

```mermaid
flowchart LR
    A[Agent LLM] -->|tool call, no ids| T[LangChain tool<br/>bound to ToolContext]
    T -->|adds customer_id / account_id| C[MCP client<br/>mcp_client.py]
    C -->|MCP protocol| S1[cultpass MCP server] --> SV[cultpass_service.py] --> X[(cultpass.db)]
    C -->|MCP protocol| S2[udahub-knowledge MCP server] --> K[knowledge.py] --> U[(udahub.db)]
```

* All agent-facing database access, for retrieval and for actions, goes through MCP. The customer's system is reached the same way an external Zendesk or CRM integration would be.
* Inside the app the servers use FastMCP's in-memory transport, which is the same MCP protocol without a subprocess. Sessions are opened once and kept on a background event loop, so synchronous graph nodes can call them, even inside Jupyter.
* Each server also runs on its own over stdio: `python -m agentic.tools.cultpass_mcp_server` (or the file path, from any working directory). This was tested by launching both from `C:\` with a FastMCP stdio client.
* **Why not `langchain-mcp-adapters`' `load_mcp_tools`?** It would give the raw MCP tools to the LLM, including their `customer_id` argument. The wrappers keep the identity binding on the client side.
* The deterministic nodes (intake, escalation, memory writer) write tickets and memory through plain functions in `udahub_tools.py`. That is the system's own bookkeeping, not an agent tool, so it never depends on an LLM deciding to call it.
* **Paths:** both databases are located from `config.py`'s own location (`STARTER_DIR / "data" / ...`), with environment-variable overrides (`UDAHUB_DB_PATH`, `CULTPASS_DB_PATH`) for tests. There are no paths relative to the working directory, so the notebooks, scripts and stdio servers all find the same files.

**Identity binding:** the tools are built for each run by a factory (`make_cultpass_tools(ctx)`) and close over a `ToolContext` that the system fills from the ticket (`account_id`, `external_user_id`, the pending confirmation). The wrapper adds `customer_id` to the MCP call. The LLM never supplies a user id, so a message like "cancel Bob's reservation" cannot reach another user's data. In testing, a request to cancel another user's reservation id was refused.

### CultPass integration tools (`agentic/tools/cultpass_tools.py`, external DB)

| Tool | Arguments (LLM-visible) | Returns / effect | Rules enforced in code |
|---|---|---|---|
| `identify_customer` | `email` | links the ticket to a CultPass user; returns the name | only when the ticket has no customer yet; sets `external_user_id` |
| `get_my_account` | none | name, `is_blocked`, subscription status and tier, monthly quota, used and remaining this month | customer must be identified |
| `list_my_reservations` | `include_past?` | reservations with id, status, experience title, date, location | the customer's own reservations only |
| `search_experiences` | `query?`, `location?`, `premium_only?`, `include_sold_out?` | matching experiences with slots available | future dates only |
| `reserve_experience` | `experience_id`, `confirmed` | new reservation, slots decremented | confirmation; not blocked; subscription active; quota left; slots > 0; premium requires premium tier; no duplicate |
| `cancel_reservation` | `reservation_id`, `confirmed` | status `cancelled` (or `cancelled_late` under 24 h: credit not returned), slot released | confirmation; reservation belongs to the customer; experience is in the future |

**How confirmation is enforced:** a write tool called with `confirmed=false` (or with `confirmed=true` but no matching pending action) calls the MCP action with `dry_run=true`, which validates every rule and changes nothing. It records `{action, target_id, summary}` as the pending action and returns the summary for the agent to show the customer. On the customer's next message, intake sends the ticket straight back to the account agent, and the tool runs only if `confirmed=true` **and** the action and id match the pending one from the previous turn. An LLM cannot skip the question.

**Quota:** used this month = the customer's reservations created this month with status `reserved`, `attended`, `no_show` or `cancelled_late`.

### UDA-Hub core tools (`agentic/tools/udahub_tools.py`, core DB)

`search_knowledge` is the only one the LLM calls. The others are functions called by the deterministic nodes, so persistence never depends on an LLM deciding to call a tool.

| Function / tool | Used by | Purpose |
|---|---|---|
| `search_knowledge(query)` (LLM tool) | Knowledge Resolver, Account Ops | RAG over the `knowledge` table and resolved past cases for this account; returns only relevant articles with score and source type |
| `load_ticket`, `create_ticket`, `link_ticket_to_customer` | Intake, Account Ops | read or create the ticket; attach it to the customer once identified |
| `save_messages` | Intake, Memory Writer, Escalation | adds rows to `ticket_messages` |
| `update_ticket(status?, main_issue_type?, add_tags?)` | Memory Writer | ticket metadata |
| `escalate_ticket(reason, priority, summary, suggested_next_step)` | Escalation | sets status, writes the summary as a system message, adds tags |
| `recall_customer_memory` | Intake, Account Ops | preferences, plus the user's recent tickets with their resolution summaries |
| `save_customer_memory(kind, key, value)` | Memory Writer | adds or updates a row in `customer_memory` |

A ticket created before the customer is known (no `external_user_id`) belongs to a placeholder user `anonymous-<ticket_id>` (`tickets.user_id` cannot be empty). It is moved to the real user when `identify_customer` succeeds.

### Refunds
The brief lists refund as an optional internal tool. The CultPass knowledge base says *"Do NOT offer refunds unless approved by support lead"*. So there is **no tool that issues a refund**. A refund request is classified as `billing_refund`, always routed to escalation with `reason="refund_request"`, and the summary includes the subscription details the support lead needs to approve it.
