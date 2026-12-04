"""All runtime configuration in one typed place.

Every value can be set from the environment (or a local .env). Bad values fail at startup with a clear error,
instead of failing on the first customer request.
"""
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- environment
    env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"

    # --- LLM gateway (the app never sees the provider key)
    gateway_url: str = "http://localhost:4000"
    litellm_master_key: SecretStr = SecretStr("")
    model: str = "shopassist"                       # a MODEL GROUP in gateway/config.yaml
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 1                        # the gateway already retries + falls back; keep this low
    llm_max_tokens: int = 1500
    max_steps: int = Field(4, ge=1, le=8)           # tool-loop cap per turn

    # --- auth: the storefront signs a short-lived JWT; "sub" is the customer id
    auth_jwt_secret: SecretStr = SecretStr("")
    auth_jwt_algorithm: str = "HS256"
    auth_jwt_audience: str = "shopassist"
    auth_jwt_issuer: str = "northwind-storefront"

    # --- sessions
    redis_url: str = ""                             # empty -> in-process store (dev/tests only, single replica)
    session_ttl_s: int = 1800                       # idle sessions expire after 30 min
    session_max_messages: int = 60                  # hard cap on stored history per session

    # --- memory (what the model sees of the history)
    memory: Literal["window", "summary"] = "summary"
    keep_turns: int = Field(4, ge=1, le=20)

    # --- rate limiting (per customer)
    rate_limit_per_min: int = 20

    # --- RAG
    qdrant_url: str = ""                            # empty -> embedded Qdrant (in memory)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embeddings_enabled: bool = True                 # False -> keyword (BM25) retrieval only
    rag_top_k: int = 3
    rag_min_score: float = 0.40                     # min share of query words a passage must contain, OR
    rag_min_dense: float = 0.67                     # calibrated to reject unrelated near-matches while retaining eval paraphrases

    # --- data
    orders_file: Path = ROOT / "data" / "orders.json"
    products_file: Path = ROOT / "data" / "products.json"
    knowledge_dir: Path = ROOT / "knowledge"
    prompt_file: Path = ROOT / "prompts" / "system.md"
    store_today: str = ""                           # empty -> the date in orders.json (fixed for the eval)

    # --- misc
    max_tickets_per_session: int = 1
    cors_origins: list[str] = []

    @field_validator("gateway_url")
    @classmethod
    def _strip_slash(cls, v: str) -> str:
        return v.rstrip("/")

    def check_for_prod(self) -> list[str]:
        """Problems that are fine on a laptop but must never reach production."""
        problems = []
        if len(self.auth_jwt_secret.get_secret_value()) < 32:
            problems.append("AUTH_JWT_SECRET must be at least 32 characters")
        if not self.litellm_master_key.get_secret_value():
            problems.append("LITELLM_MASTER_KEY is not set")
        if not self.redis_url:
            problems.append("REDIS_URL is not set (in-process sessions break with more than one replica)")
        return problems


@lru_cache
def get_settings() -> Settings:
    return Settings()
