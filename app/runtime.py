from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

from deepagents import create_deep_agent
from deepagents.backends.filesystem import FilesystemBackend
from langchain_core.messages import AnyMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.postgres import PostgresSaver

from app.config import Settings, get_settings
from app.tools import get_agent_tools


class AgentRuntime:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._checkpointer_cm: AbstractContextManager[PostgresSaver] | None = None
        self.checkpointer: PostgresSaver | None = None
        self.agent: Any | None = None

    def start(self) -> None:
        if self.settings.agent_backend == "echo":
            return
        database_uri = self.build_database_uri()
        self._checkpointer_cm = PostgresSaver.from_conn_string(database_uri)
        self.checkpointer = self._checkpointer_cm.__enter__()
        self.checkpointer.setup()
        agent_kwargs = self.deep_agent_kwargs()
        self.agent = create_deep_agent(**agent_kwargs)

    def deep_agent_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.create_model(),
            "tools": get_agent_tools(),
            "checkpointer": self.checkpointer,
        }
        skills = self.skill_paths()
        if skills:
            kwargs["backend"] = FilesystemBackend(root_dir=str(self.filesystem_root()))
            kwargs["skills"] = skills
        return kwargs

    def filesystem_root(self) -> Path:
        return Path(self.settings.agent_filesystem_root).expanduser().resolve()

    def skill_paths(self) -> list[str]:
        root = self.filesystem_root()
        paths: list[str] = []
        for raw_path in self.settings.agent_skills_paths:
            path = raw_path.strip().replace("\\", "/")
            if not path:
                continue
            candidate = Path(path).expanduser()
            if candidate.is_absolute():
                try:
                    path = candidate.resolve().relative_to(root).as_posix()
                except ValueError as exc:
                    raise ValueError(
                        "AGENT_SKILLS_PATHS entries must be relative to AGENT_FILESYSTEM_ROOT "
                        "or absolute paths inside it"
                    ) from exc
            path = path.strip("/")
            if not path:
                continue
            if not (root / path).exists():
                raise RuntimeError(
                    f"DeepAgents skill path does not exist under AGENT_FILESYSTEM_ROOT: {path}"
                )
            paths.append(f"{path}/")
        return paths

    def stop(self) -> None:
        if self._checkpointer_cm:
            self._checkpointer_cm.__exit__(None, None, None)
        self._checkpointer_cm = None
        self.checkpointer = None
        self.agent = None

    def create_model(self) -> ChatOpenAI:
        if not self.settings.openai_api_key:
            raise RuntimeError("缺少 DASHSCOPE_API_KEY 或 OPENAI_API_KEY")
        if not self.settings.openai_base_url:
            raise RuntimeError("缺少 BASE_URL 或 OPENAI_BASE_URL")
        return ChatOpenAI(
            model=self.settings.agent_model,
            api_key=self.settings.openai_api_key,
            base_url=self.settings.openai_base_url,
            temperature=0.2,
            stream_usage=True,
            max_retries=2,
            timeout=60,
        )

    def build_database_uri(self) -> str:
        user = quote_plus(self.settings.pg_user)
        password = quote_plus(self.settings.pg_password)
        return (
            f"postgresql://{user}:{password}"
            f"@{self.settings.pg_host}:{self.settings.pg_port}/{self.settings.pg_database}"
        )

    def storage_thread_id(self, user_id: str, thread_id: str, context_version: int = 1) -> str:
        return f"{user_id}:{thread_id}:v{context_version}"

    def config(self, user_id: str, thread_id: str, context_version: int = 1) -> dict[str, Any]:
        return {"configurable": {"thread_id": self.storage_thread_id(user_id, thread_id, context_version)}}


runtime = AgentRuntime(get_settings())


def extract_text(message: AnyMessage | Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        if parts:
            return "\n".join(parts)
    return str(content)
