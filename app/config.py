from functools import lru_cache
from os import getenv
from pathlib import Path
from urllib.parse import quote_plus

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dependency is optional at import time
    load_dotenv = None


if load_dotenv:
    load_dotenv()


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _csv_env(value: str | None, default: str = "") -> list[str]:
    source = default if value is None else value
    return [item.strip() for item in source.split(",") if item.strip()]


def _int_env(name: str, default: int | None = None) -> int | None:
    value = getenv(name)
    if value is None or not value.strip():
        return default
    return int(value)


def _bool_env(name: str, default: bool = False) -> bool:
    value = getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    pg_user: str = getenv("PG_USER", "agent")
    pg_password: str = getenv("PG_PASSWORD", "agent")
    pg_database: str = getenv("PG_DATABASE", "agent_backend")
    pg_host: str = getenv("PG_HOST", "127.0.0.1")
    pg_port: str = getenv("PG_PORT", "5432")
    agent_backend: str = getenv("AGENT_BACKEND", "echo")
    agent_model: str = getenv("AGENT_MODEL") or getenv("MODEL", "qwen-plus")
    agent_backend_provider: str = getenv("AGENT_BACKEND_PROVIDER", "filesystem")
    agent_filesystem_root: str = getenv("AGENT_FILESYSTEM_ROOT", str(PROJECT_ROOT))
    agent_skills_paths: tuple[str, ...] = tuple(_csv_env(getenv("AGENT_SKILLS_PATHS"), "skills"))
    openai_api_key: str | None = getenv("OPENAI_API_KEY") or getenv("DASHSCOPE_API_KEY")
    openai_base_url: str | None = getenv("OPENAI_BASE_URL") or getenv("BASE_URL")
    public_base_url: str = getenv("PUBLIC_BASE_URL", "http://127.0.0.1:8000")
    bocha_api_key: str | None = getenv("BOCHA_API_KEY")
    bocha_api_url: str = getenv("BOCHA_API_URL", "https://api.bocha.cn/v1/ai-search")

    daytona_api_key: str | None = getenv("DAYTONA_API_KEY")
    daytona_api_url: str | None = getenv("DAYTONA_API_URL")
    daytona_target: str | None = getenv("DAYTONA_TARGET")
    daytona_snapshot: str | None = getenv("DAYTONA_SNAPSHOT")
    daytona_auto_stop_interval: int | None = _int_env("DAYTONA_AUTO_STOP_INTERVAL", 60)
    daytona_auto_delete_interval: int | None = _int_env("DAYTONA_AUTO_DELETE_INTERVAL", 1440)
    daytona_ttl_minutes: int | None = _int_env("DAYTONA_TTL_MINUTES")
    daytona_ephemeral: bool = _bool_env("DAYTONA_EPHEMERAL", False)

    cos_secret_id: str | None = getenv("COS_SECRET_ID")
    cos_secret_key: str | None = getenv("COS_SECRET_KEY")
    cos_region: str = getenv("COS_REGION", "ap-guangzhou")
    cos_bucket: str | None = getenv("COS_BUCKET")


@lru_cache
def get_settings() -> Settings:
    return Settings()
