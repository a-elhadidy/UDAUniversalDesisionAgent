"""Central configuration: paths, models and decision thresholds.

Every threshold the routing logic uses lives here, so behaviour can be tuned
without touching the graph. Paths and models can be overridden with
environment variables (useful for tests that run against a copy of the DBs).
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

STARTER_DIR = Path(__file__).resolve().parent.parent
load_dotenv(STARTER_DIR / ".env")

# --- Data -------------------------------------------------------------------
UDAHUB_DB_PATH = os.getenv("UDAHUB_DB_PATH", str(STARTER_DIR / "data" / "core" / "udahub.db"))
CULTPASS_DB_PATH = os.getenv("CULTPASS_DB_PATH", str(STARTER_DIR / "data" / "external" / "cultpass.db"))
LOG_PATH = os.getenv("UDAHUB_LOG_PATH", str(STARTER_DIR / "logs" / "uda_hub.jsonl"))
DEFAULT_ACCOUNT_ID = "cultpass"
DEFAULT_CHANNEL = "chat"

# --- Models -----------------------------------------------------------------
VOCAREUM_BASE_URL = "https://openai.vocareum.com/v1"
CHAT_MODEL = os.getenv("MODEL_NAME", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))

# --- Decision thresholds (see agentic/design/03_routing_and_escalation.md) ---
CLASSIFIER_MIN_CONFIDENCE = 0.7     # below: clarify, then escalate (vague messages score 0.4-0.6)
RETRIEVAL_MIN_SCORE = 0.35          # cosine similarity; below: article not relevant
RESOLUTION_MIN_CONFIDENCE = 0.7     # below: escalate
RESOLUTION_MIN_CONFIDENCE_FALLBACK = 0.8  # when retrieval runs in keyword-fallback mode
MAX_CLARIFICATIONS = 2
MAX_FAILED_RESOLUTIONS = 1          # a second "that didn't work" escalates
CONTEXT_MESSAGES = 6                # conversation turns passed to each agent
KB_TOP_K = 3
PAST_TICKET_SCORE_PENALTY = 0.05    # approved KB articles rank above past tickets

# --- CultPass business rules --------------------------------------------------
QUOTA_STATUSES = ("reserved", "attended", "no_show", "cancelled_late")
FREE_CANCELLATION_HOURS = 24


def _api_settings() -> dict:
    """Vocareum key (course workspace) first, then a plain OpenAI key."""
    if os.getenv("VOCAREUM_API_KEY"):
        return {"api_key": os.getenv("VOCAREUM_API_KEY"),
                "base_url": os.getenv("OPENAI_BASE_URL", VOCAREUM_BASE_URL)}
    settings = {"api_key": os.getenv("OPENAI_API_KEY")}
    if os.getenv("OPENAI_BASE_URL"):
        settings["base_url"] = os.getenv("OPENAI_BASE_URL")
    return settings


def get_chat_model(temperature: float | None = None) -> ChatOpenAI:
    return ChatOpenAI(
        model=CHAT_MODEL,
        temperature=TEMPERATURE if temperature is None else temperature,
        **_api_settings(),
    )


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=EMBEDDING_MODEL, **_api_settings())
