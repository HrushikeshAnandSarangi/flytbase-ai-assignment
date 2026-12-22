"""Runtime configuration and pipeline mode flags."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PipelineMode = Literal["hybrid", "arch2", "arch3"]
LLMProvider = Literal["auto", "gemini", "openai", "mock"]


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: LLMProvider = Field(default="auto")
    google_api_key: str = Field(default="")
    openai_api_key: str = Field(default="")

    gemini_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_embedding_model: str = Field(default="models/gemini-embedding-001")
    openai_model: str = Field(default="gpt-4o-mini")
    openai_embedding_model: str = Field(default="text-embedding-3-small")

    qdrant_url: str = Field(default="")
    qdrant_api_key: str = Field(default="")
    qdrant_collection_prefix: str = Field(default="drone_frames")

    langsmith_tracing: bool = Field(default=True)
    langsmith_api_key: str = Field(default="")
    langsmith_project: str = Field(default="flytbase-drone-analyst")
    langsmith_endpoint: str = Field(default="https://api.smith.langchain.com")

    pipeline_mode: PipelineMode = Field(default="hybrid")
    sqlite_db_path: str = Field(default="data/drone_ops.db")
    frame_heartbeat_sec: float = Field(default=10.0)
    tracked_zone_sample_sec: float = Field(default=3.0)
    motion_delta_threshold: float = Field(default=0.045)
    visit_absence_gap_sec: float = Field(default=15.0)
    loitering_dwell_threshold_sec: float = Field(default=10.0)

    # Telemetry safety thresholds (bypass Critic & Reflex Gate)
    low_battery_pct: float = Field(default=20.0)
    min_signal_pct: float = Field(default=25.0)
    min_altitude_m: float = Field(default=2.0)
    max_altitude_m: float = Field(default=120.0)
    max_geofence_radius_m: float = Field(default=250.0)
    home_latitude: float = Field(default=37.4220)
    home_longitude: float = Field(default=-122.0841)
    port: int = Field(default=8000)

    def resolve_provider(self, override: str | None = None) -> Literal["gemini", "openai", "mock"]:
        """Resolve which LLM/VLM provider is active based on config and available keys."""
        choice = (override or self.llm_provider).lower()
        if choice == "mock":
            return "mock"
        if choice == "gemini":
            return "gemini" if self.google_api_key else "mock"
        if choice == "openai":
            return "openai" if self.openai_api_key else "mock"
        # auto
        if self.google_api_key:
            return "gemini"
        if self.openai_api_key:
            return "openai"
        return "mock"

    @property
    def db_parent_dir(self) -> Path:
        return Path(self.sqlite_db_path).parent


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
