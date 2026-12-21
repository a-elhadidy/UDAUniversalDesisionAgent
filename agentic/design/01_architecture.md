# 1. Architecture

## 1.1 Requirements this design must meet

| Requirement (from the project brief) | Where it is handled |
|---|---|
| Understand tickets across channels, with metadata (platform, urgency, history) | Intake node + Classifier Agent |
| Decide which agent or tool handles each case | Supervisor (routing policy) |
| Retrieve answers when possible | Knowledge Resolver Agent (RAG over the knowledge base and past resolutions) |
| Use internal tools (e.g. account lookup, reservations, refund) | Account Operations Agent; refunds go through the Escalation Agent |
| Resolve or escalate based on confidence and context | Decision gate + escalation rules ([03](03_routing_and_escalation.md)) |
| Keep state during a run | `UDAHubState` (section 1.5) |
| Short-term memory within a session | LangGraph checkpointer, `thread_id = ticket_id` |
| Long-term memory across sessions | `udahub.db`: ticket history + `customer_memory` table ([04](04_memory_and_rag.md)) |

## 1.2 Pattern choice

**Pattern: Orchestrator (supervisor) with a short fixed pipeline in front of it.**

| Option considered | Verdict |
|---|---|
| One ReAct agent with every tool | Rejected. Escalation would depend entirely on what the prompt makes the model do. This is hard to test and easy to get wrong for refunds or blocked accounts. |
| Peer-to-peer network (agents hand off to each other) | Rejected. Each ticket would follow a path nobody can predict, and audit logging would be harder. Support work needs one place where the decision is made. |
| Prebuilt `langgraph-supervisor` | Considered. Here the supervisor itself is an LLM that picks the next agent by tool-call. It is convenient, but the routing policy would live inside a prompt. |
| **Custom `StateGraph`: Intake → Classifier → Supervisor (code) → specialist → decision gate** | **Chosen.** The LLM does what it is good at (understanding the ticket). Code applies the business rules (who can be served automatically, when to escalate). Every routing decision is a plain function that can be unit-tested and logged. |

The specialist agents are themselves small ReAct agents with their own tools, so the system is **hierarchical**: one supervising graph that calls tool-using sub-agents. Nothing prebuilt is used. The orchestrator in `workflow.py` and the ReAct loop in [agents/react_agent.py](../agents/react_agent.py) (model → tools → model … → structured response) are both hand-built `StateGraph`s.

## 1.3 System context

```mermaid
flowchart TB
    subgraph Channels["Support channels"]
        CH1[Chat]
        CH2[Email]
        CH3[Zendesk / Intercom / Freshdesk]
    end

    subgraph UDA["UDA-Hub (this project)"]
        WF[LangGraph orchestrator<br/>agentic/workflow.py]
        AG[Agents<br/>agentic/agents/]
        TL[Customer-bound tools<br/>agentic/tools/]
        MC1[CultPass MCP server]
        MC2[Knowledge MCP server]
        CP[(Checkpointer<br/>short-term memory)]
        WF --> AG --> TL
        TL -->|MCP| MC1
        TL -->|MCP| MC2
        WF <--> CP
    end

    subgraph Core["UDA-Hub core DB: data/core/udahub.db"]
        ACC[accounts / users]
        TK[tickets / ticket_metadata / ticket_messages]
        KB[knowledge]
        MEM[customer_memory NEW]
    end

    subgraph Ext["Customer system: data/external/cultpass.db"]
        CU[users]
        SU[subscriptions]
        EX[experiences]
        RE[reservations]
    end

    LLM[[OpenAI-compatible LLM + embeddings<br/>gpt-4o-mini, text-embedding-3-small]]
    HUMAN[Human support team]

    Channels -->|ticket text + metadata| WF
    WF -->|reply| Channels
    MC2 <--> KB
    MC1 <--> Ext
    WF <-->|tickets, memory| Core
    AG <--> LLM
    TL -->|escalation summary| HUMAN
```

**Multi-account design.** Every ticket carries an `account_id`. The account decides which *integration tool set* is loaded: `cultpass` gives the CultPass tools. Knowledge, users and memory are filtered by `account_id` in every query. A new customer system (for example an internal CRM) is added by writing a new tool module and registering it under its `account_id`. The graph does not change.

## 1.4 The LangGraph graph

Generated from the compiled graph (`from agentic.workflow import draw_graph; draw_graph("uda_hub_graph.png")`). Solid arrows are fixed edges, and dotted arrows are conditional routes chosen by code:

![UDA-Hub orchestrator graph](uda_hub_graph.png)

The two resolver agents each run this hand-built ReAct sub-graph ([react_agent.py](../agents/react_agent.py)). The model calls tools until it has an answer, or until it reaches the step limit, then `respond` produces the structured `Resolution`:

![ReAct sub-graph](react_agent_graph.png)

The same graph with the routing conditions written on the edges:

```mermaid
flowchart TD
    START([START]) --> intake

    intake["intake<br/><i>code</i><br/>load or create ticket, customer profile,<br/>long-term memory"]
    classify["classifier<br/><i>LLM, structured output</i><br/>category, urgency, sentiment, confidence"]
    supervisor{"supervisor<br/><i>code: routing policy</i>"}
    knowledge["knowledge_resolver<br/><i>ReAct agent</i><br/>tools: search_knowledge"]
    account["account_operations<br/><i>ReAct agent</i><br/>tools: CultPass tools + search_knowledge"]
    clarify["clarify<br/><i>LLM</i><br/>ask one targeted question"]
    gate{"decision_gate<br/><i>code</i>"}
    escalation["escalation<br/><i>LLM</i><br/>summary for human + customer reply"]
    memory["memory_writer<br/><i>code + small LLM extraction</i><br/>persist messages, status, preferences"]
    END_([END])

    intake --> classify
    intake -->|"ticket already escalated"| escalation
    intake -->|"agent awaiting customer confirmation"| account
    classify --> supervisor
    supervisor -->|route = knowledge| knowledge
    supervisor -->|route = account_ops| account
    supervisor -->|route = clarify| clarify
    supervisor -->|route = escalate| escalation
    knowledge --> gate
    account --> gate
    gate -->|resolved / answered, confidence >= threshold| memory
    gate -->|needs info from customer| memory
    gate -->|low confidence, tool failure, out of scope| escalation
    clarify --> memory
    escalation --> memory
    memory --> END_
```

Notes:

* **Every path ends in `memory_writer`.** Nothing that is said to the customer is lost, and the ticket status is always updated.
* **Conditional edges are plain Python functions** (`route_after_intake`, `route_after_supervisor`, `route_after_gate`). Each one returns a node name and logs why it chose it.
* **Short-cuts in `intake`** handle multi-turn cases without re-classifying:
  * if the ticket is already `escalated`, the customer's new message is acknowledged and attached to the human hand-off;
  * if the Account Operations Agent asked the customer to confirm an action (`pending_action` is set), the next message goes straight back to that agent.

## 1.5 Shared state

Implemented in [agentic/state.py](../state.py):

```python
class Classification(BaseModel):
    category: Literal[
        "login_access", "subscription", "billing_refund", "reservation",
        "experience_info", "account_status", "technical_issue",
        "general_question", "small_talk", "other",
    ]
    urgency: Literal["low", "medium", "high"]
    sentiment: Literal["positive", "neutral", "negative", "angry"]
    summary: str                  # one neutral sentence, no names or ids
    requests_human: bool          # customer literally asked for a person
    needs_account_data: bool      # answer depends on this customer's records or an account action
    is_sensitive: bool            # legal threat, safety, harassment
    previous_answer_failed: bool  # "that didn't work"
    confidence: float             # 0..1, classifier's self-assessment


class Resolution(BaseModel):
    answer: str                   # text for the customer
    status: Literal["resolved", "answered", "needs_customer_info", "cannot_resolve"]
    confidence: float             # 0..1
    sources: list[str]            # knowledge article titles / tool names used
    # the node adds: agent, grounded, best_retrieval_score, retrieval_mode, tool_errors, actions_taken


class UDAHubState(MessagesState):
    # ticket context (input metadata)
    ticket_id: str
    account_id: str                    # e.g. "cultpass"
    channel: str                       # chat | email | zendesk | ...
    external_user_id: str | None       # id in the customer's own system
    # loaded by intake
    customer: dict | None              # name, blocked flag, subscription tier/status/quota
    long_term_memory: dict             # preferences + recent ticket summaries
    ticket_status: str                 # open | in_progress | awaiting_customer | resolved | escalated
    is_new_human_message: bool
    # produced during the run (structured outputs are stored as dicts)
    classification: dict | None
    route: str | None
    route_reason: str | None
    resolution: dict | None
    escalation: dict | None            # reason, priority, summary for the human
    pending_action: dict | None        # write action awaiting customer confirmation
    clarification_count: int
    failed_resolutions: int
    retrieval_mode: str | None
```

`messages` (from `MessagesState`) holds the conversation and is the short-term memory saved by the checkpointer. It contains only customer messages and the replies actually sent. Tool calls stay inside the sub-agents and in the logs. Every other field is per-ticket working state. It is also saved by the checkpointer, so a ticket picks up where it stopped when the next message arrives.

## 1.6 Multi-turn flow (one ticket, several messages)

```mermaid
sequenceDiagram
    autonumber
    actor C as Customer
    participant W as Orchestrator graph
    participant CP as Checkpointer (thread = ticket_id)
    participant AO as Account Ops Agent
    participant DB as cultpass.db / udahub.db

    C->>W: "Cancel my Samba Night reservation"
    W->>CP: load state (new thread, so empty)
    W->>DB: intake: create ticket, load profile and memory
    W->>W: classifier: category=reservation, confidence 0.92
    W->>W: supervisor: route=account_ops
    W->>AO: run
    AO->>DB: list_my_reservations()
    AO-->>W: "Confirm cancelling 'Samba Night at Lapa' on Fri?" (pending_action set)
    W->>DB: memory_writer: save messages, status=awaiting_customer
    W->>CP: save state
    W-->>C: confirmation question

    C->>W: "Yes, please"
    W->>CP: load state (pending_action present)
    W->>AO: intake short-cut: go straight to account_ops
    AO->>DB: cancel_reservation(reservation_id) [confirmed=true]
    AO-->>W: Resolution(status=resolved, confidence 0.95)
    W->>W: decision_gate: confident, so continue
    W->>DB: memory_writer: status=resolved, store resolution summary
    W-->>C: "Done, your reservation is cancelled."
```

## 1.7 Input contract

The orchestrator is called the same way as in the starter `chat_interface`:

```python
orchestrator.invoke(
    {"messages": [HumanMessage(content=text)]},
    config={"configurable": {
        "thread_id": ticket_id,            # required: short-term memory key
        "account_id": "cultpass",          # optional, default "cultpass"
        "external_user_id": "a4ab87",      # optional: the customer, if the channel knows them
        "channel": "chat",                 # optional
    }},
)
```

* If `thread_id` matches a ticket in `udahub.db`, intake loads that ticket (metadata, user, previous messages).
* Otherwise intake **creates** a ticket with that id. If no `external_user_id` was given, the Account Operations Agent asks for the account email and links it with `identify_customer`. This is a demo simplification. In production the channel's authenticated identity would be used.
