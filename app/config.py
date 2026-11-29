"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Literal, Tuple

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for ForgeAI backend and factory pipeline."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App identity
    app_name: str = "ForgeAI"
    app_subtitle: str = "OceanAI GenAI Agent Factory"

    # LLM provider configuration (credentials and models are supplied by environment).
    llm_provider: Literal["gemini", "openrouter"] = Field(
        default="gemini", alias="LLM_PROVIDER"
    )
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_factory_model: str = Field(default="gemini-3.7-flash", alias="GEMINI_FACTORY_MODEL")
    gemini_agent_model: str = Field(default="gemini-3.7-flash", alias="GEMINI_AGENT_MODEL")
    gemini_judge_model: str = Field(default="gemini-3.7-flash", alias="GEMINI_JUDGE_MODEL")
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    openrouter_model: str = Field(default="", alias="OPENROUTER_MODEL")

    # Embedding model
    embedding_model: str = Field(default="all-MiniLM-L6-v2", alias="EMBEDDING_MODEL")

    # Server & frontend settings
    backend_host: str = Field(default="127.0.0.1", alias="BACKEND_HOST")
    backend_port: int = Field(default=8000, alias="BACKEND_PORT")
    backend_url: str = Field(default="http://127.0.0.1:8000", alias="BACKEND_URL")

    # Directories
    data_dir: Path = Field(default=Path("data"), alias="DATA_DIR")
    demo_runs_dir: Path = Field(default=Path("demo_runs"), alias="DEMO_RUNS_DIR")

    # Upload security limits
    max_upload_file_mb: int = Field(default=15, alias="MAX_UPLOAD_FILE_MB")
    max_files_per_agent: int = Field(default=20, alias="MAX_FILES_PER_AGENT")
    allowed_extensions: Tuple[str, ...] = (".pdf", ".csv", ".txt", ".md", ".json")

    # Optimization and budget controls
    max_optimization_iterations: int = Field(default=3, alias="MAX_OPTIMIZATION_ITERATIONS")
    min_improvement_delta: float = Field(default=0.01, alias="MIN_IMPROVEMENT_DELTA")
    max_total_tokens_per_run: int = Field(default=400000, alias="MAX_TOTAL_TOKENS_PER_RUN")
    max_estimated_cost_usd: float = Field(default=2.50, alias="MAX_ESTIMATED_COST_USD")
    llm_timeout_seconds: int = Field(default=45, alias="LLM_TIMEOUT_SECONDS", ge=1)
    llm_max_retries: int = Field(default=3, alias="LLM_MAX_RETRIES", ge=1)

    # Safe configurable public HTTP API tool
    public_http_tool_base_url: str = Field(
        default="https://api.frankfurter.app",
        alias="PUBLIC_HTTP_TOOL_BASE_URL",
    )
    public_http_tool_timeout_seconds: int = Field(
        default=8, alias="PUBLIC_HTTP_TOOL_TIMEOUT_SECONDS"
    )

    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "forgeai.db"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_file_mb * 1024 * 1024

    @property
    def factory_model(self) -> str:
        return (
            self.openrouter_model
            if self.llm_provider == "openrouter"
            else self.gemini_factory_model
        )

    @property
    def agent_model(self) -> str:
        return (
            self.openrouter_model
            if self.llm_provider == "openrouter"
            else self.gemini_agent_model
        )

    @property
    def judge_model(self) -> str:
        return (
            self.openrouter_model
            if self.llm_provider == "openrouter"
            else self.gemini_judge_model
        )

    @property
    def llm_api_configured(self) -> bool:
        if self.llm_provider == "openrouter":
            return bool(
                self.openrouter_api_key
                and self.openrouter_api_key != "your_openrouter_api_key_here"
                and self.openrouter_model
                and self.openrouter_model != "your_openrouter_model_id_here"
            )
        return bool(self.gemini_api_key and self.gemini_api_key != "your_gemini_api_key_here")

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.demo_runs_dir.mkdir(parents=True, exist_ok=True)


# Approximate per-1M token pricing (USD) used solely for transparent estimation.
# None/unknown models fall back to conservative flash-tier estimate and mark estimate=True.
MODEL_PRICING_PER_1M_USD: Dict[str, Tuple[float, float]] = {
    # Standard paid tier, USD per 1M tokens; Google's published rate changes
    # on 2027-01-01, handled in app.llm.client._estimate_cost.
    "gemini-3.7-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.075, 0.30),
    "gemini-3.1-pro-preview": (1.25, 5.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 5.00),
}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
