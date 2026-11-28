"""Settings for the Learning Lab, from the environment.

Everything configurable is an environment variable with a sensible local
default, so the application starts with no configuration at all and can be
pointed elsewhere without editing code.

Two defaults that are deliberate rather than incidental:

* **The host is 127.0.0.1**, not 0.0.0.0. This is a personal educational
  application with no authentication; binding it to every interface would
  expose it to the network it happens to be on.
* **CORS allows only the configured frontend origin.** A wildcard would let
  any page a browser visits call this API, and while the API exposes no
  secrets it does execute real tensor work.

The database file lives under ``data/learning_lab/`` and is not committed.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Where the repository root is, found from this file rather than from the
# working directory, so the database lands in the same place however the
# application is started.
PACKAGE_ROOT = Path(__file__).resolve().parents[2]

REPOSITORY_ROOT = PACKAGE_ROOT.parents[0]

DEFAULT_DATABASE_PATH = (
    REPOSITORY_ROOT / "data" / "learning_lab" / "learning.db"
)


class Settings(BaseSettings):
    """Configuration, read once from the environment."""

    model_config = SettingsConfigDict(
        env_prefix="LEARNING_LAB_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- service ------------------------------------------------------
    host: str = Field(
        default="127.0.0.1",
        description=(
            "Bind address. Localhost by default: this application has no "
            "authentication."
        ),
    )

    port: int = Field(default=8000, ge=1, le=65535)

    reload: bool = Field(default=False)

    log_level: str = Field(default="info")

    # --- frontend -----------------------------------------------------
    frontend_origins: list[str] = Field(
        default=["http://localhost:3000", "http://127.0.0.1:3000"],
        description=(
            "Origins allowed by CORS. Never a wildcard; the frontend's own "
            "origin and nothing else."
        ),
    )

    # --- database -----------------------------------------------------
    database_path: Path = Field(default=DEFAULT_DATABASE_PATH)

    database_echo: bool = Field(default=False)

    # --- behaviour ----------------------------------------------------
    default_device: str = Field(
        default="auto",
        description=(
            "Device for demonstrations that do not name one. 'auto' asks "
            "the engine's DeviceManager."
        ),
    )

    # Opt-in, because loading a real model downloads about a gigabyte.
    allow_model_download: bool = Field(
        default=False,
        description=(
            "Whether the API may fetch model weights. False by default: the "
            "application must start without downloading anything, and a "
            "real-model lesson asks explicitly."
        ),
    )

    model_id: str = Field(default="Qwen/Qwen2.5-0.5B")

    @field_validator("frontend_origins", mode="before")
    @classmethod
    def _split_origins(cls, value):
        """Accept a comma-separated list from an environment variable."""

        if isinstance(value, str):
            return [
                origin.strip()
                for origin in value.split(",")
                if origin.strip()
            ]

        return value

    @field_validator("frontend_origins")
    @classmethod
    def _refuse_wildcard(cls, value):

        if "*" in value:
            raise ValueError(
                "A wildcard CORS origin is refused. This API runs real "
                "tensor work on a local machine; name the frontend's origin "
                "explicitly."
            )

        return value

    @property
    def api_prefix(self) -> str:
        """Where the educational routes live.

        Namespaced under /learning so that adding a non-educational API to
        this package later cannot collide, and so an existing /api/v1 in
        another service is unaffected.
        """

        return "/api/v1/learning"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def as_dict(self) -> dict:
        """Settings, for the API to report. No secrets exist to redact."""

        return {
            "host": self.host,
            "port": self.port,
            "frontend_origins": list(self.frontend_origins),
            "database_path": str(self.database_path),
            "default_device": self.default_device,
            "allow_model_download": self.allow_model_download,
            "model_id": self.model_id,
            "api_prefix": self.api_prefix,
        }


@lru_cache
def get_settings() -> Settings:
    """The settings, cached. Cleared by tests that need their own."""

    return Settings()
