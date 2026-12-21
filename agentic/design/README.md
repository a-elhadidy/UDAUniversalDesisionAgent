# UDA-Hub: Design Documentation

UDA-Hub (Universal Decision Agent) is a multi-agent system built with LangGraph. It reads a customer support ticket, decides who should handle it, resolves it with knowledge retrieval (RAG) or account tools, and escalates to a human when it isn't confident. It remembers each customer between tickets.

The first customer account plugged into UDA-Hub is **CultPass** (a cultural-experiences subscription). CultPass's own system is the *external* database (`data/external/cultpass.db`). UDA-Hub's own data (tickets, messages, knowledge base, memory) is the *core* database (`data/core/udahub.db`).

## Documents

| # | Document | What it covers |
|---|----------|----------------|
| 1 | [01_architecture.md](01_architecture.md) | Pattern choice, system context, the LangGraph graph, shared state, multi-turn flow |
| 2 | [02_agents_and_tools.md](02_agents_and_tools.md) | Each agent's role, inputs, outputs and tools; the tool catalogue |
| 3 | [03_routing_and_escalation.md](03_routing_and_escalation.md) | Ticket categories, routing table, confidence thresholds, escalation rules, ticket status lifecycle |
| 4 | [04_memory_and_rag.md](04_memory_and_rag.md) | State, short-term and long-term memory, knowledge retrieval, data model changes |
| 5 | [05_implementation_plan.md](05_implementation_plan.md) | File layout, build order, data setup, logging, test scenarios |

All diagrams are [Mermaid](https://mermaid.js.org/) blocks. They render on GitHub and in VS Code (with a Mermaid preview extension). The images of the **compiled** graphs are generated from the code with `agentic.workflow.draw_graph()`: [uda_hub_graph.png](uda_hub_graph.png) (orchestrator) and [react_agent_graph.png](react_agent_graph.png) (the resolver agents' ReAct loop). They match the designed graph in [01 §1.4](01_architecture.md#14-the-langgraph-graph).

## Design at a glance

```mermaid
flowchart LR
    T([Ticket / chat message<br/>+ metadata]) --> I[Intake]
    I --> C[Classifier Agent]
    C --> S{Supervisor<br/>routing policy}
    S -->|how-to, policy, FAQ| K[Knowledge Resolver Agent<br/>RAG]
    S -->|account data or actions| A[Account Operations Agent<br/>CultPass tools]
    S -->|refund, blocked, human asked,<br/>low confidence| E[Escalation Agent]
    S -->|unclear ticket| Q[Clarify]
    K --> G{Decision gate<br/>confidence}
    A --> G
    G -->|confident| M[Memory Writer]
    G -->|not confident| E
    E --> M
    Q --> M
    M --> R([Reply to customer])
```

## Key decisions

1. **Supervisor pattern built as a custom `StateGraph`** rather than one large ReAct agent, the prebuilt `create_react_agent` or `langgraph-supervisor`. Routing is made from an LLM classification and then checked against **explicit rules in code**. This keeps escalation behaviour predictable, testable and auditable.
2. **Four LLM agents with narrow jobs** (Classifier, Knowledge Resolver, Account Operations, Escalation) plus **three plain-code nodes** (Intake, Supervisor, Memory Writer). LLMs are used only where language understanding is needed.
3. **Confidence is scored, not assumed.** The classifier, the retriever and the resolvers each return a confidence value. Anything below a threshold is clarified or escalated, never guessed.
4. **Database tools are served over MCP, and nothing is prebuilt.** Two FastMCP servers (`cultpass`, `udahub-knowledge`) expose retrieval and actions. The orchestrator and the agents' ReAct loop are hand-built `StateGraph`s.
5. **Two kinds of memory.** Short-term: the LangGraph checkpointer, with `thread_id = ticket_id`. Long-term: `udahub.db`, which stores the ticket history, the ticket status, and a new `customer_memory` table for preferences and resolution summaries.
6. **The customer's identity is bound by the system, not chosen by the LLM.** Tools that read or change a customer's account take the user id from the graph state, so a prompt cannot make the agent act on someone else's account. Any action that changes data (book or cancel a reservation) needs explicit confirmation from the customer in the conversation.
7. **Refunds are never granted by the AI.** The knowledge base says refunds need approval from a support lead, so refund requests always go to a human with a prepared summary.
