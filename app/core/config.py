"""Application settings, read once from the environment (and `.env`)."""

import enum
import os
from functools import cached_property
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(enum.StrEnum):
    LOCAL = "local"
    TEST = "test"
    PRODUCTION = "production"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=os.environ.get("ENV_FILE", ".env"), extra="ignore")

    ENVIRONMENT: Environment = Environment.LOCAL
    SECRET_KEY: str = "change-me"
    APP_NAME: str = "Amarnama"

    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_USER: str = "amarnama"
    POSTGRES_PASSWORD: str = "amarnama"
    POSTGRES_DB: str = "amarnama"
    DATABASE_URL: str | None = None          # overrides the POSTGRES_* parts when set
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20

    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_BROKER_URL: str = "redis://localhost:6379/1"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/2"
    CACHE_TTL_SECONDS: int = 86400

    # Accounts (username + password, projects kept) are the main way in. A visitor can also choose "Continue as guest":
    # a private, temporary account whose data is erased after GUEST_TTL_MINUTES of inactivity (GUEST_ENABLED=false hides that choice).
    # AUTH_ENABLED=false is the old single-mode setup: nobody signs in and every visitor is a guest automatically.
    AUTH_ENABLED: bool = True
    AUTH_DEFAULT_USER: str = "local"
    GUEST_ENABLED: bool = True

    # Guests: a guest and all their data are deleted after this many idle minutes (or when they end the session).
    GUEST_TTL_MINUTES: int = 180
    GUEST_CLEANUP_MINUTES: int = 10

    DATA_DIR: Path = Path("/data")
    MAX_UPLOAD_MB: int = 100
    ASYNC_ROW_LIMIT: int = 20000            # bigger datasets fit models in the Celery worker

    @cached_property
    def database_url(self) -> str:
        if self.DATABASE_URL:
            return self.DATABASE_URL
        return (
            f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == Environment.PRODUCTION


settings = Settings()

# Alembic imports these so every table gets a migration.
MODEL_MODULES = [
    "app.users.models",
    "app.projects.models",
    "app.datasets.models",
    "app.regression.models",
]
