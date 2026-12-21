"""Account -> integration registry.

UDA-Hub serves several client companies. Each account plugs in its own customer
system through an Integration. Adding a client (e.g. an internal CRM) means
writing its tool module and registering it here; the graph does not change.
"""
from dataclasses import dataclass
from typing import Callable

from agentic.tools import cultpass_tools
from agentic.tools.context import ToolContext


@dataclass(frozen=True)
class Integration:
    name: str
    get_customer_snapshot: Callable[[str | None], dict | None]
    find_customer_by_email: Callable[[str], dict | None]
    make_tools: Callable[[ToolContext], list]


INTEGRATIONS: dict[str, Integration] = {
    "cultpass": Integration(
        name="CultPass",
        get_customer_snapshot=cultpass_tools.get_customer_snapshot,
        find_customer_by_email=cultpass_tools.find_customer_by_email,
        make_tools=cultpass_tools.make_cultpass_tools,
    ),
}


def get_integration(account_id: str) -> Integration:
    try:
        return INTEGRATIONS[account_id]
    except KeyError:
        raise ValueError(f"No integration registered for account '{account_id}'") from None
