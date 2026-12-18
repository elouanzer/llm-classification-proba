"""Settings loaded from environment variables (and an optional ``.env`` file)."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration of the LLM endpoint and of the client behaviour.

    Every field maps to an ``LLM_``-prefixed environment variable, e.g. ``LLM_BASE_URL``.
    """

    model_config = SettingsConfigDict(
        env_prefix="LLM_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    base_url: str = Field(description="Base URL of the OpenAI-compatible API, e.g. .../v1.")
    api_key: SecretStr = Field(description="API key sent as a bearer token.")
    model: str = Field(description="Model name as exposed by the server.")

    timeout_s: float = Field(60.0, gt=0, description="Per-request timeout in seconds.")
    max_retries: int = Field(5, ge=0, description="Retries on rate limits / transient errors.")
    retry_initial_delay_s: float = Field(1.0, gt=0, description="First backoff delay.")
    retry_max_delay_s: float = Field(30.0, gt=0, description="Maximum backoff delay.")
    max_concurrency: int = Field(8, ge=1, description="Maximum number of in-flight requests.")
    top_logprobs: int = Field(20, ge=1, le=20, description="Alternatives per token (max 20).")
    max_tokens: int = Field(64, ge=8, description="Generation budget for the JSON answer.")

    cache_enabled: bool = Field(True, description="Cache raw responses on disk.")
    cache_dir: Path = Field(Path(".cache/llm"), description="Directory of the response cache.")

    tokenizer: str | None = Field(
        None,
        description="Hugging Face tokenizer id for the full-scoring strategy (default: model).",
    )
