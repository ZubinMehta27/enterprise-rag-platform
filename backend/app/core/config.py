# backend/app/config.py
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the Enterprise RAG Platform.

    All values are read from environment variables or a .env file at startup.
    No secrets are ever hardcoded here — only their names and default values.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # --- LLM & Embedding ---
    openai_api_key: str
    anthropic_api_key: str
    embedding_model: str = "text-embedding-3-large"
    embedding_dimensions: int = 3072
    llm_model: str = "claude-sonnet-4-20250514"
    llm_max_tokens: int = 2048
    llm_temperature: float = 0.1

    # --- Cohere Reranker ---
    cohere_api_key: str
    reranker_model: str = "rerank-english-v3.0"
    reranker_top_n: int = 5

    # --- Qdrant Vector Store ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None

    # --- Chunking ---
    chunk_size_fixed: int = 512
    chunk_size_semantic: int = 1024
    chunk_overlap: int = 50
    retrieval_top_k: int = 20

    # --- PostgreSQL ---
    database_url: str = "postgresql+asyncpg://raguser:ragpassword@localhost:5432/ragdb"

    # --- Auth & Tenancy ---
    jwt_secret_key: str
    jwt_algorithm: str = "HS256"
    jwt_expiry_minutes: int = 60

    # --- Langfuse Observability ---
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "http://localhost:3001"

    # --- App ---
    app_env: str = "development"
    log_level: str = "INFO"
    api_v1_prefix: str = "/api/v1"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance.

    The @lru_cache decorator ensures Settings() is only instantiated once
    per process — not on every request. FastAPI's dependency injection
    calls this function repeatedly, but the actual object is built once.
    """
    return Settings()