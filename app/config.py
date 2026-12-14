"""Application configuration loaded exclusively from environment variables / .env."""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "EduTutor AI API"
    app_env: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"
    enable_docs: bool | None = None

    # Client Authentication (Frontend/Clients -> FastAPI)
    auth_enabled: bool = True
    app_api_keys: SecretStr = Field(default=SecretStr(""))

    # CORS
    cors_allow_origins: str = (
        "http://localhost:3000,http://localhost:5173,http://localhost:8501,"
        "http://127.0.0.1:3000,http://127.0.0.1:5173,http://127.0.0.1:8501"
    )
    cors_allow_credentials: bool = False

    # Rate Limiting
    rate_limit_enabled: bool = True
    rate_limit_default: str = "60/minute"
    rate_limit_chat: str = "20/minute"
    rate_limit_embed: str = "60/minute"
    rate_limit_storage_uri: str = "memory://"
    trust_proxy_headers: bool = False

    # Upstream LLM (Backend-only secrets)
    llm_provider: str = "ollama"
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_api_key: SecretStr = Field(default=SecretStr("ollama"))
    llm_model: str = "qwen3:8b"
    llm_timeout_seconds: float = 120.0
    allow_model_override: bool = False

    # Upstream Embeddings (defaults to LLM base URL / key if blank)
    embedding_base_url: str = ""
    embedding_api_key: SecretStr = Field(default=SecretStr(""))
    embedding_model: str = "bge-m3"
    embedding_dimensions: int | None = None

    # Optional Ollama native base URL for readiness / model checks
    ollama_native_url: str = "http://127.0.0.1:11434"

    # RAG / Vector DB (Embedded Qdrant local by default; set QDRANT_URL for remote/Docker Qdrant)
    qdrant_path: str = "data/qdrant"
    qdrant_url: str = ""
    qdrant_api_key: SecretStr = Field(default=SecretStr(""))
    subjects_dir: str = "subjects"
    rag_top_k_knowledge: int = 5
    rag_top_k_persona: int = 3
    rag_top_k_pedagogy: int = 2
    rag_rerank_candidates: int = 16
    reranker_backend: str = "hybrid"  # "hybrid" (fast, 0 extra RAM) | "llm" (qwen3 listwise)
    rag_enable_verification: bool = True
    rag_math_timeout_seconds: float = 8.0
    auto_bootstrap_data: bool = False

    @property
    def is_production(self) -> bool:
        return self.app_env.strip().lower() == "production"

    @property
    def docs_enabled(self) -> bool:
        if self.enable_docs is not None:
            return self.enable_docs
        return not self.is_production

    @property
    def valid_api_keys(self) -> tuple[str, ...]:
        raw = self.app_api_keys.get_secret_value()
        return tuple(k.strip() for k in raw.split(",") if k.strip())

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_allow_origins.split(",") if origin.strip()]

    @property
    def effective_embedding_base_url(self) -> str:
        return self.embedding_base_url.strip() or self.llm_base_url.strip()

    @property
    def effective_embedding_api_key(self) -> str:
        override = self.embedding_api_key.get_secret_value().strip()
        return override or self.llm_api_key.get_secret_value().strip()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
