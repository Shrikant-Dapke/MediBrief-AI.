"""Typed runtime configuration for Medibrief AI (NVIDIA NIM-only LLM architecture)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from medibrief.privacy.data_class import DataClass


class MedibriefSettings(BaseSettings):
    """Central configuration loaded from environment variables and optional .env file.

    Privacy defaults are strictly fail-closed:
    - default_data_class defaults to DataClass.PRIVATE_REAL (prohibited from NVIDIA NIM)
    - API credentials use SecretStr and are excluded from repr output
    - NVIDIA NIM model IDs are intentionally unpopulated until verified via GET /v1/models
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Runtime environment & fail-closed privacy controls
    medibrief_env: Literal["local", "eval", "hf_demo"] = "local"
    default_data_class: DataClass = DataClass.PRIVATE_REAL
    enable_nvidia_nim: bool = True

    # NVIDIA NIM Provider (ONLY LLM provider; SYNTHETIC & PUBLIC datasets ONLY)
    nvidia_api_key: SecretStr | None = Field(default=None, repr=False)
    nvidia_nim_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_classification_model: str | None = None
    nvidia_extraction_model: str | None = None
    nvidia_writer_model: str | None = None
    nvidia_planning_model: str | None = None
    nvidia_judge_model: str | None = None
    nvidia_timeout_seconds: float = Field(default=60.0, gt=0.0)
    nvidia_max_retries: int = Field(default=2, ge=0, le=5)
    nvidia_structured_output_mode: Literal["json_schema", "json_object", "prompt_only"] = (
        "json_schema"
    )
    nvidia_verify_model_before_generate: bool = False

    # Non-LLM local supporting infrastructure paths (OCR, RAG, Qdrant, BM25, cache)
    data_dir: Path = Path("./data")
    models_dir: Path = Path("./data/models")
    qdrant_path: Path = Path("./data/qdrant")
    bm25_path: Path = Path("./data/bm25")
    cache_path: Path = Path("./data/cache")

    # Local PostgreSQL 16 (loopback only)
    database_url: str = "postgresql+psycopg://medibrief:medibrief_local@127.0.0.1:5432/medibrief"

    # Optional non-LLM download tokens & local observability
    hf_token: SecretStr | None = Field(default=None, repr=False)
    umls_api_key: SecretStr | None = Field(default=None, repr=False)
    phoenix_enabled: bool = False
    phoenix_endpoint: str = "http://127.0.0.1:6006"

    def has_nvidia_api_key(self) -> bool:
        """Return True when a non-empty NVIDIA_API_KEY is configured."""
        return bool(self.nvidia_api_key and self.nvidia_api_key.get_secret_value().strip())

    def secret_values(self) -> tuple[str, ...]:
        """Return raw configured secret strings solely for redaction filters."""
        values: list[str] = []
        for field in (self.nvidia_api_key, self.hf_token, self.umls_api_key):
            if field is not None:
                raw = field.get_secret_value().strip()
                if raw:
                    values.append(raw)
        return tuple(values)

    def nvidia_model_for_role(self, role: str) -> str | None:
        """Return explicitly configured NVIDIA NIM model ID for a role (no silent fallback)."""
        mapping = {
            "classification": self.nvidia_classification_model,
            "extraction": self.nvidia_extraction_model,
            "writer": self.nvidia_writer_model,
            "planning": self.nvidia_planning_model,
            "judge": self.nvidia_judge_model,
        }
        chosen = mapping.get(role)
        if chosen and chosen.strip():
            return chosen.strip()
        return None
