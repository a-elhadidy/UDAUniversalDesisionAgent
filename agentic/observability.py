"""Structured, searchable logs: one JSON object per line in logs/uda_hub.jsonl.

Every node and tool call logs an event with the ticket id, so a ticket's whole
path through the graph can be rebuilt, e.g. with pandas:
    pd.read_json("logs/uda_hub.jsonl", lines=True).query("event == 'supervisor.route'")
Set UDAHUB_LOG_CONSOLE=1 to also print events.
"""
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from agentic.config import LOG_PATH

_lock = threading.Lock()


def log_event(event: str, ticket_id: str | None = None, **fields) -> None:
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "ticket_id": ticket_id,
        "event": event,
        **fields,
    }
    line = json.dumps(record, ensure_ascii=False, default=str)
    with _lock:
        Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    if os.getenv("UDAHUB_LOG_CONSOLE") == "1":
        print(f"[log] {line}")
