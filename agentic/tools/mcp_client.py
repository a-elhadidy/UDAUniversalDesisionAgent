"""MCP client used by the agents' tools.

- One persistent MCP session per server, opened lazily over FastMCP's
  in-memory transport (same MCP protocol, no subprocess to manage).
- The sessions live on a dedicated background event loop, so synchronous graph
  nodes can call MCP tools even inside Jupyter (which already runs a loop).

Why not langchain-mcp-adapters' load_mcp_tools? It would hand the raw MCP tools
to the LLM, including their `customer_id` argument. UDA-Hub binds the customer
on the client side instead (see cultpass_tools.py), so the model can never act
on another customer's account.
"""
import asyncio
import json
import threading

from fastmcp import Client

from agentic.tools.context import fail


def _servers() -> dict:
    from agentic.tools import cultpass_mcp_server, udahub_mcp_server
    return {"cultpass": cultpass_mcp_server.mcp, "udahub": udahub_mcp_server.mcp}


def _parse(result) -> dict:
    if getattr(result, "is_error", False):
        text = " ".join(getattr(c, "text", "") for c in result.content or [])
        return fail(text or "MCP tool error")
    data = getattr(result, "structured_content", None)
    if isinstance(data, dict) and set(data) == {"result"}:
        data = data["result"]
    if not isinstance(data, dict):
        data = json.loads(result.content[0].text)
    return data


class MCPBridge:
    def __init__(self):
        self._loop: asyncio.AbstractEventLoop | None = None
        self._clients: dict[str, Client] = {}
        self._start_lock = threading.Lock()
        self._connect_lock: asyncio.Lock | None = None

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._start_lock:
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                threading.Thread(target=self._loop.run_forever, name="uda-hub-mcp", daemon=True).start()
        return self._loop

    async def _client(self, server: str) -> Client:
        if self._connect_lock is None:
            self._connect_lock = asyncio.Lock()
        async with self._connect_lock:
            if server not in self._clients:
                client = Client(_servers()[server])
                await client.__aenter__()
                self._clients[server] = client
        return self._clients[server]

    async def _call(self, server: str, tool: str, arguments: dict) -> dict:
        client = await self._client(server)
        result = await client.call_tool(tool, arguments, raise_on_error=False)
        return _parse(result)

    def call(self, server: str, tool: str, arguments: dict, timeout: float = 60) -> dict:
        """Call an MCP tool and return its {"ok", "data", "error"} result."""
        future = asyncio.run_coroutine_threadsafe(self._call(server, tool, arguments), self._ensure_loop())
        return future.result(timeout)

    def list_tools(self, server: str) -> list[str]:
        async def _list():
            return [t.name for t in await (await self._client(server)).list_tools()]
        return asyncio.run_coroutine_threadsafe(_list(), self._ensure_loop()).result(30)


mcp = MCPBridge()


def call_mcp(server: str, tool: str, arguments: dict) -> dict:
    return mcp.call(server, tool, arguments)
