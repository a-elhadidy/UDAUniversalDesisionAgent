"""Test setup: every test session runs on a sandbox copy of both databases.

- The real databases (data/core/udahub.db, data/external/cultpass.db) are never changed.
- Dates in the copy are shifted so the data looks freshly generated: notebook 01 creates
  experiences relative to the time it ran, so an older database would otherwise have
  "upcoming" events in the past.
- Environment variables are set here, before any `agentic` module is imported, because
  agentic/config.py reads them at import time.
"""
import os
import shutil
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest
from dotenv import load_dotenv

SOLUTION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOLUTION_DIR))
load_dotenv(SOLUTION_DIR / ".env")

CORE_DB = SOLUTION_DIR / "data" / "core" / "udahub.db"
EXTERNAL_DB = SOLUTION_DIR / "data" / "external" / "cultpass.db"
SANDBOX = Path(tempfile.mkdtemp(prefix="udahub_tests_"))

CUSTOMERS = {"alice": "a4ab87", "bob": "f556c0", "cathy": "88382b",
             "david": "888fb2", "eva": "f1f10d", "frank": "e6376d"}


def _shift_dates_to_now(db_path: Path) -> None:
    """Move every date in the CultPass copy forward by the time elapsed since it was built."""
    with sqlite3.connect(db_path) as conn:
        built = conn.execute("SELECT MIN(created_at) FROM experiences").fetchone()[0]
        if not built:
            return
        built_utc = datetime.fromisoformat(built).replace(tzinfo=timezone.utc)
        seconds = int((datetime.now(timezone.utc) - built_utc).total_seconds())
        if seconds <= 60:
            return
        shift = f"+{seconds} seconds"
        columns = {
            "experiences": ["when", "created_at", "updated_at"],
            "reservations": ["created_at", "updated_at"],
            "subscriptions": ["started_at", "ended_at", "created_at", "updated_at"],
            "users": ["created_at", "updated_at"],
        }
        for table, cols in columns.items():
            for col in cols:
                conn.execute(f'UPDATE {table} SET "{col}" = strftime(\'%Y-%m-%d %H:%M:%f\', "{col}", ?) '
                             f'WHERE "{col}" IS NOT NULL', (shift,))


def _prepare_sandbox() -> None:
    missing = [p for p in (CORE_DB, EXTERNAL_DB) if not p.exists()]
    if missing:
        pytest.exit("Databases not found. Run 01_external_db_setup.ipynb and 02_core_db_setup.ipynb first.",
                    returncode=4)
    shutil.copy(CORE_DB, SANDBOX / "udahub.db")
    shutil.copy(EXTERNAL_DB, SANDBOX / "cultpass.db")
    _shift_dates_to_now(SANDBOX / "cultpass.db")
    os.environ["UDAHUB_DB_PATH"] = str(SANDBOX / "udahub.db")
    os.environ["CULTPASS_DB_PATH"] = str(SANDBOX / "cultpass.db")
    os.environ["UDAHUB_LOG_PATH"] = str(SANDBOX / "test_log.jsonl")


_prepare_sandbox()

HAS_API_KEY = bool(os.getenv("VOCAREUM_API_KEY") or os.getenv("OPENAI_API_KEY"))


def pytest_collection_modifyitems(config, items):
    if HAS_API_KEY:
        return
    skip = pytest.mark.skip(reason="needs VOCAREUM_API_KEY or OPENAI_API_KEY in solution/.env")
    for item in items:
        if "e2e" in item.keywords or "api" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def customers() -> dict:
    return CUSTOMERS


@pytest.fixture(scope="session")
def cultpass_db():
    """Read-only helper: run a query on the sandbox CultPass DB."""
    def query(sql: str, params: tuple = ()):
        with sqlite3.connect(SANDBOX / "cultpass.db") as conn:
            return conn.execute(sql, params).fetchall()
    return query


@pytest.fixture(scope="session")
def udahub_db():
    def query(sql: str, params: tuple = ()):
        with sqlite3.connect(SANDBOX / "udahub.db") as conn:
            return conn.execute(sql, params).fetchall()
    return query
