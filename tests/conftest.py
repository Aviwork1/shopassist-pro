import os

# Configure BEFORE the app is imported: settings are read once.
os.environ.update({
    "ENV": "test",
    "AUTH_JWT_SECRET": "test-secret-that-is-long-enough-for-hs256-0123456789",
    "LITELLM_MASTER_KEY": "sk-test",
    "REDIS_URL": "",
    "EMBEDDINGS_ENABLED": "false",
    "MEMORY": "summary",
    "KEEP_TURNS": "2",
    "RATE_LIMIT_PER_MIN": "1000",
    "LOG_LEVEL": "WARNING",
})

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import agent, main  # noqa: E402
from app.auth import make_token  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.sessions import MemoryStore, set_session_store  # noqa: E402
from tests.fakes import FakeLLM  # noqa: E402

ASHA, RAVI = "CUST-1001", "CUST-1002"


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    """Every test gets an empty session store, a fake model and a 'reachable' gateway."""
    store = MemoryStore(ttl_s=1800)
    set_session_store(store)
    llm = FakeLLM()
    monkeypatch.setattr(agent, "LLM", llm)
    monkeypatch.setattr(agent, "PLAIN_LLM", llm)
    monkeypatch.setattr(main, "gateway_ok", lambda: True)
    monkeypatch.setattr(main.settings, "rate_limit_per_min", 1000)
    yield store
    set_session_store(None)


@pytest.fixture
def llm() -> FakeLLM:
    return agent.LLM


@pytest.fixture
def store(fresh_state) -> MemoryStore:
    return fresh_state


@pytest.fixture(scope="session")
def client():
    with TestClient(main.app) as c:
        yield c


def auth(customer_id: str = ASHA, **kw) -> dict:
    return {"Authorization": f"Bearer {make_token(customer_id, get_settings().auth_jwt_secret.get_secret_value(), **kw)}"}
