"""A ReAct tool-using agent built from scratch as a small LangGraph StateGraph.

Used by the Knowledge Resolver and Account Operations agents (no prebuilt agent):

    START -> model --(tool calls?)--> tools -> model ...
                   '--(no tool calls or step limit)--> respond -> END

- model:   the LLM with the tools bound decides to call tools or answer;
- tools:   executes the requested tools and returns ToolMessages (errors become
           tool results, never exceptions);
- respond: asks the LLM for the structured Resolution of the conversation.
"""
import json

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from pydantic import BaseModel


class ReactState(MessagesState):
    steps: int
    structured_response: dict | None


def build_react_agent(model, tools: list, system_prompt: str, response_schema: type[BaseModel],
                      response_prompt: str, max_steps: int = 8, force_first_tool: bool = False):
    """force_first_tool: the first model step must call a tool (e.g. always search before answering)."""
    tools_by_name = {t.name: t for t in tools}
    model_with_tools = model.bind_tools(tools)
    first_model = model.bind_tools(tools, tool_choice="required") if force_first_tool else model_with_tools
    system = SystemMessage(system_prompt)

    def call_model(state: ReactState) -> dict:
        bound = first_model if state.get("steps", 0) == 0 else model_with_tools
        reply = bound.invoke([system, *state["messages"]])
        return {"messages": [reply], "steps": state.get("steps", 0) + 1}

    def call_tools(state: ReactState) -> dict:
        results = []
        for call in state["messages"][-1].tool_calls:
            tool = tools_by_name.get(call["name"])
            if tool is None:
                output = {"ok": False, "data": None, "error": f"Unknown tool {call['name']}"}
            else:
                try:
                    output = tool.invoke(call["args"])
                except Exception as exc:  # e.g. invalid arguments from the model
                    output = {"ok": False, "data": None, "error": f"Tool call failed: {exc}"}
            results.append(ToolMessage(content=json.dumps(output, default=str, ensure_ascii=False),
                                       tool_call_id=call["id"], name=call["name"]))
        return {"messages": results}

    def should_continue(state: ReactState) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None) and state.get("steps", 0) < max_steps:
            return "tools"
        return "respond"

    def respond(state: ReactState) -> dict:
        messages = list(state["messages"])
        if getattr(messages[-1], "tool_calls", None):
            messages = messages[:-1]  # step limit reached mid tool call: drop the unanswered call
        structured = model.with_structured_output(response_schema).invoke(
            [system, *messages, HumanMessage(response_prompt)])
        return {"structured_response": structured.model_dump()}

    graph = StateGraph(ReactState)
    graph.add_node("model", call_model)
    graph.add_node("tools", call_tools)
    graph.add_node("respond", respond)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", should_continue, ["tools", "respond"])
    graph.add_edge("tools", "model")
    graph.add_edge("respond", END)
    return graph.compile()
