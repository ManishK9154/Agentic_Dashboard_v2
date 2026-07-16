"""
Central configuration for the agentic dashboard project.

Every other module reads config from here rather than calling os.environ
directly, so there is exactly one place that knows about env var names,
defaults, and derived paths.

Usage:
    from config.settings import settings
    settings.openai_model_orchestrator
    settings.project_root / "config" / "semantic_schema.yaml"
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- OpenAI ---
    openai_api_key: str = ""
    openai_model_orchestrator: str = "gpt-5.4-mini"
    openai_model_sql: str = "gpt-5.4-mini"

    # --- Ollama ---
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5-coder:7b-instruct-q4_K_M"

    # --- DuckDB / TPC-DS ---
    duckdb_path: str = "data/tpcds.duckdb"
    tpcds_scale_factor: int = 1
    semantic_schema_path: str = "config/semantic_schema.yaml"

    # --- Orchestrator guardrails ---
    max_retries_per_task: int = 2
    max_llm_calls_per_run: int = 25
    pipeline_timeout_seconds: int = 60
    sql_row_limit: int = 5000

    # --- Telemetry ---
    telemetry_db_path: str = "logs/telemetry.duckdb"

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    @property
    def duckdb_full_path(self) -> Path:
        return PROJECT_ROOT / self.duckdb_path

    @property
    def semantic_schema_full_path(self) -> Path:
        return PROJECT_ROOT / self.semantic_schema_path

    @property
    def telemetry_db_full_path(self) -> Path:
        return PROJECT_ROOT / self.telemetry_db_path

    def validate_for_runtime(self) -> list[str]:
        """Returns a list of human-readable problems, empty if config looks usable.
        Called by scripts/verify_setup.py -- not enforced at import time, so
        modules can still be imported (e.g. for tests) without a live .env.
        """
        problems = []
        if not self.openai_api_key or self.openai_api_key == "sk-your-key-here":
            problems.append("OPENAI_API_KEY is not set in .env")
        if not self.semantic_schema_full_path.exists():
            problems.append(f"Semantic schema not found at {self.semantic_schema_full_path}")
        return problems


settings = Settings()
