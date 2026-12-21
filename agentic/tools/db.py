"""Database engines and sessions for the two databases.

- core: data/core/udahub.db (UDA-Hub's own data: tickets, knowledge, memory)
- external: data/external/cultpass.db (the CultPass customer system)
"""
import sys
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from agentic.config import CULTPASS_DB_PATH, STARTER_DIR, UDAHUB_DB_PATH

if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

from data.models import cultpass, udahub  # noqa: E402


@lru_cache(maxsize=None)
def core_engine():
    engine = create_engine(f"sqlite:///{UDAHUB_DB_PATH}", echo=False)
    # Creates only missing tables (e.g. customer_memory on a DB built before it existed).
    udahub.Base.metadata.create_all(engine)
    return engine


@lru_cache(maxsize=None)
def external_engine():
    return create_engine(f"sqlite:///{CULTPASS_DB_PATH}", echo=False)


@contextmanager
def _session(engine):
    session = sessionmaker(bind=engine, expire_on_commit=False)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def core_session():
    return _session(core_engine())


def external_session():
    return _session(external_engine())


__all__ = ["core_session", "external_session", "cultpass", "udahub"]
