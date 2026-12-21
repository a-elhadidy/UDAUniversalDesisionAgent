"""UDA-Hub orchestrator: a supervisor-style LangGraph StateGraph.

    START -> intake -> classifier -> supervisor -> knowledge_resolver  -> decision_gate -> memory_writer -> END
                 |                       |------> account_operations  ->       |
                 |                       |------> clarify ----------------------------> memory_writer
                 |                       '------> escalation -------------------------> memory_writer
                 |-> account_operations (customer is answering a confirmation question)
                 '-> escalation (ticket already escalated: acknowledge only)
    decision_gate -> escalation when the answer is not confident enough.

Short-term memory: MemorySaver checkpointer, thread_id = ticket id.
Long-term memory: udahub.db (ticket history, customer_memory), written by memory_writer.
See agentic/design/ for the full design.
"""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agentic.agents import (
    account_operations_node, clarify_node, classifier_node, decision_gate_node, escalation_node,
    intake_node, knowledge_resolver_node, memory_writer_node, route_after_gate, route_after_intake,
    route_after_supervisor, supervisor_node,
)
from agentic.state import UDAHubState


def build_graph():
    graph = StateGraph(UDAHubState)

    graph.add_node("intake", intake_node)
    graph.add_node("classifier", classifier_node)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("knowledge_resolver", knowledge_resolver_node)
    graph.add_node("account_operations", account_operations_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("decision_gate", decision_gate_node)
    graph.add_node("escalation", escalation_node)
    graph.add_node("memory_writer", memory_writer_node)

    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", route_after_intake,
                                ["classifier", "account_operations", "escalation"])
    graph.add_edge("classifier", "supervisor")
    graph.add_conditional_edges("supervisor", route_after_supervisor,
                                ["knowledge_resolver", "account_operations", "clarify", "escalation"])
    graph.add_edge("knowledge_resolver", "decision_gate")
    graph.add_edge("account_operations", "decision_gate")
    graph.add_conditional_edges("decision_gate", route_after_gate, ["memory_writer", "escalation"])
    graph.add_edge("clarify", "memory_writer")
    graph.add_edge("escalation", "memory_writer")
    graph.add_edge("memory_writer", END)

    return graph.compile(checkpointer=MemorySaver())


orchestrator = build_graph()


def draw_graph(output_file_path: str | None = None) -> bytes:
    """Render the orchestrator as a PNG (Mermaid), optionally saving it to a file.

    In a notebook:  from IPython.display import Image; Image(draw_graph())
    Rendering uses the mermaid.ink web service (only node and edge names are sent).
    Offline alternative: print(orchestrator.get_graph().draw_mermaid()) and paste
    the text into any Mermaid viewer.
    """
    return orchestrator.get_graph().draw_mermaid_png(output_file_path=output_file_path)
