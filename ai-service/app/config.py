from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ChunkStrategy = Literal["fixed", "recursive", "semantic"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    env: Literal["development", "test", "production"] = "development"

    # Postgres (psycopg 3 for everything; the LangGraph checkpointer requires it).
    # Plain libpq URL, e.g. postgresql://user:pass@host:5432/db
    database_url: str = "postgresql://blistro:blistro@localhost:55433/blistro_ai"
    # Set True behind PgBouncer / Neon pooler (transaction pooling): disables
    # server-side prepared statements, which those poolers can't keep per client.
    db_pooled: bool = False

    # Models
    # Claude (Anthropic API) for every LLM call: routing, grading, tools, answers,
    # grounding checks and the eval judge.
    anthropic_api_key: str | None = None
    # Answers and the tool loop: Sonnet 5.5. Routing, grading, rewriting,
    # grounding checks and map-step summaries: Haiku 5.5 (20x cheaper per token).
    chat_model: str = "claude-sonnet-5-5"
    fast_model: str = "claude-haiku-5-5"
    judge_model: str = "claude-sonnet-5-5"
    answer_effort: Literal["low", "medium", "high"] = "low"
    max_output_tokens: int = 16000
    # Embeddings run locally (sentence-transformers); Anthropic has no embeddings
    # API. bge-base-en-v1.5: 768 dims, 512-token input limit. "fake" = deterministic
    # hash embeddings for tests.
    embeddings_provider: Literal["local", "fake"] = "local"
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_dims: int = 768

    # Retrieval
    active_strategy: ChunkStrategy = "recursive"
    ingest_strategies: list[ChunkStrategy] = Field(default_factory=lambda: ["recursive"])
    # Counted with tiktoken; 384 leaves room under bge's 512-wordpiece limit.
    chunk_tokens: int = 384
    chunk_overlap: int = 48
    retrieval_k: int = 5
    retrieval_candidates: int = 30
    rrf_k: int = 60
    # Reranker: "cohere" (hosted, needs COHERE_API_KEY), "local" (cross-encoder on
    # this machine), or "none".
    rerank_provider: Literal["cohere", "local", "none"] = "cohere"
    cohere_api_key: str | None = None
    rerank_model: str = "rerank-v5.0-fast"
    local_rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_enabled: bool = True

    # Agent guardrails
    agent_recursion_limit: int = 25
    llm_timeout_s: float = 45.0
    tool_timeout_s: float = 20.0

    # Auth: Kinde issues the tokens Blistro's Next.js app already holds.
    auth_mode: Literal["kinde", "dev"] = "kinde"
    kinde_issuer_url: str | None = None  # e.g. https://blistro.kinde.com
    kinde_audience: str | None = None
    # Shared secret for calls from Blistro's Next.js server, which has already
    # authenticated the user and passes their id in X-User-Id. Needed because
    # uploadthing's onUploadComplete runs without a user session to forward.
    service_token: str | None = None
    rate_limit_per_minute: int = 20

    # Langfuse (Cloud). Tracing and prompt management turn on when keys are set.
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    # Ingestion
    max_pdf_bytes: int = 32 * 1024 * 1024
    # PDFs are fetched only from these hosts (uploadthing's CDNs by default), so a
    # caller can't make the worker fetch internal URLs (SSRF). Suffix match.
    allowed_source_hosts: list[str] = Field(
        default_factory=lambda: ["utfs.io", "ufs.sh", "uploadthing.com"]
    )
    worker_poll_s: float = 2.0
    job_max_attempts: int = 3

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    if s.env == "production" and s.auth_mode == "dev":
        raise RuntimeError("AUTH_MODE=dev is not allowed when ENV=production")
    if s.service_token is not None and len(s.service_token) < 32:
        raise RuntimeError("SERVICE_TOKEN must be at least 32 characters")
    return s
