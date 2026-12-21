"""Graph structure and project constraints (no LLM)."""
from pathlib import Path

from agentic import config
from agentic.workflow import orchestrator

AGENTIC_DIR = Path(config.__file__).resolve().parent


def edges():
    graph = orchestrator.get_graph()
    return {(e.source, e.target) for e in graph.edges}


def test_graph_has_all_agents():
    nodes = set(orchestrator.get_graph().nodes) - {"__start__", "__end__"}
    assert nodes == {"intake", "classifier", "supervisor", "knowledge_resolver", "account_operations",
                     "clarify", "decision_gate", "escalation", "memory_writer"}


def test_graph_routes_match_the_design():
    expected = {
        ("__start__", "intake"),
        ("intake", "classifier"), ("intake", "account_operations"), ("intake", "escalation"),
        ("classifier", "supervisor"),
        ("supervisor", "knowledge_resolver"), ("supervisor", "account_operations"),
        ("supervisor", "clarify"), ("supervisor", "escalation"),
        ("knowledge_resolver", "decision_gate"), ("account_operations", "decision_gate"),
        ("decision_gate", "memory_writer"), ("decision_gate", "escalation"),
        ("clarify", "memory_writer"), ("escalation", "memory_writer"),
        ("memory_writer", "__end__"),
    }
    assert edges() == expected


def test_every_path_ends_in_memory_writer():
    into_end = {s for s, t in edges() if t == "__end__"}
    assert into_end == {"memory_writer"}


def test_short_term_memory_uses_a_checkpointer():
    assert orchestrator.checkpointer is not None


def test_no_prebuilt_agents_or_workflows():
    for path in AGENTIC_DIR.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        for forbidden in ("langgraph.prebuilt", "create_react_agent", "langgraph_supervisor"):
            assert forbidden not in source, f"{forbidden} used in {path.name}"


def test_database_paths_are_absolute_and_independent_of_cwd():
    defaults = [config.STARTER_DIR / "data" / "core" / "udahub.db",
                config.STARTER_DIR / "data" / "external" / "cultpass.db"]
    assert all(p.is_absolute() and p.exists() for p in defaults)


def test_react_subgraph_is_hand_built():
    from langchain_core.tools import tool
    from langchain_openai import ChatOpenAI

    from agentic.agents.react_agent import build_react_agent
    from agentic.state import Resolution

    @tool
    def noop(query: str) -> dict:
        """Does nothing."""
        return {}

    agent = build_react_agent(ChatOpenAI(model="gpt-4o-mini", api_key="not-used"), [noop], "system",
                              Resolution, "respond")
    assert set(agent.get_graph().nodes) - {"__start__", "__end__"} == {"model", "tools", "respond"}
