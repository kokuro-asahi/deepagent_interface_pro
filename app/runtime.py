from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

from langchain_core.messages import AnyMessage

from app.config import Settings, get_settings
from app.errors import AppError, ErrorCode
from app.tools import get_agent_tools


class AgentRuntime:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._checkpointer_cm: AbstractContextManager[Any] | None = None
        self.checkpointer: Any | None = None
        self.agent: Any | None = None
        self._thread_agents: dict[str, Any] = {}
        self._thread_sandboxes: dict[str, Any] = {}
        self._daytona_client: Any | None = None

    def start(self) -> None:
        if self.settings.agent_backend == "echo":
            return
        from langgraph.checkpoint.postgres import PostgresSaver

        database_uri = self.build_database_uri()
        self._checkpointer_cm = PostgresSaver.from_conn_string(database_uri)
        self.checkpointer = self._checkpointer_cm.__enter__()
        self.checkpointer.setup()
        if self.backend_provider() == "filesystem":
            self.agent = self.create_agent()

    def create_agent(
        self,
        user_id: str | None = None,
        thread_id: str | None = None,
        context_version: int = 1,
    ) -> Any:
        from deepagents import create_deep_agent

        return create_deep_agent(**self.deep_agent_kwargs(user_id, thread_id, context_version))

    def agent_for_thread(self, user_id: str, thread_id: str, context_version: int = 1) -> Any:
        provider = self.backend_provider()
        if provider == "filesystem":
            if self.agent is None:
                self.start()
            return self.agent

        if self.checkpointer is None:
            self.start()

        if provider == "daytona":
            return self.create_agent(user_id, thread_id, context_version)

        key = self.storage_thread_id(user_id, thread_id, context_version)
        if key not in self._thread_agents:
            self._thread_agents[key] = self.create_agent(user_id, thread_id, context_version)
        return self._thread_agents[key]

    def deep_agent_kwargs(
        self,
        user_id: str | None = None,
        thread_id: str | None = None,
        context_version: int = 1,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.create_model(),
            "tools": get_agent_tools(),
            "checkpointer": self.checkpointer,
        }
        skills = self.skill_paths()
        backend = self.create_backend(user_id, thread_id, context_version)
        if backend is not None:
            kwargs["backend"] = backend
        if skills:
            kwargs["skills"] = skills
        return kwargs

    def backend_provider(self) -> str:
        provider = self.settings.agent_backend_provider.strip().lower()
        if provider == "daytona" and not self.settings.daytona_api_key:
            raise RuntimeError("AGENT_BACKEND_PROVIDER=daytona requires DAYTONA_API_KEY")
        return provider

    def create_backend(
        self,
        user_id: str | None = None,
        thread_id: str | None = None,
        context_version: int = 1,
    ) -> Any | None:
        provider = self.backend_provider()
        if provider == "filesystem":
            from deepagents.backends.filesystem import FilesystemBackend

            if self.skill_paths():
                return FilesystemBackend(root_dir=str(self.filesystem_root()))
            return None
        if provider == "daytona":
            if not user_id or not thread_id:
                raise RuntimeError("Daytona backend requires user_id and thread_id")
            daytona_backend = self.daytona_backend(user_id, thread_id, context_version)
            skill_routes = self.local_skill_routes()
            if not skill_routes:
                return daytona_backend

            from deepagents.backends import CompositeBackend

            return CompositeBackend(default=daytona_backend, routes=skill_routes)
        raise ValueError(f"Unsupported AGENT_BACKEND_PROVIDER: {self.settings.agent_backend_provider}")

    def daytona_backend(self, user_id: str, thread_id: str, context_version: int = 1) -> Any:
        from app.daytona_backend import DaytonaSandboxBackend

        sandbox = self.get_bound_daytona_sandbox(user_id, thread_id, context_version)
        return DaytonaSandboxBackend(sandbox=sandbox)

    def daytona_client(self) -> Any:
        if self._daytona_client is None:
            from daytona import Daytona, DaytonaConfig

            config_kwargs = {"api_key": self.settings.daytona_api_key}
            if self.settings.daytona_api_url:
                config_kwargs["api_url"] = self.settings.daytona_api_url
            if self.settings.daytona_target:
                config_kwargs["target"] = self.settings.daytona_target
            self._daytona_client = Daytona(DaytonaConfig(**config_kwargs))
        return self._daytona_client

    def create_daytona_sandbox_for_thread(
        self,
        user_id: str,
        thread_id: str,
        context_version: int = 1,
    ) -> dict[str, Any]:
        from app.business_store import business_store

        if self.backend_provider() != "daytona":
            return {}

        labels = self.daytona_labels(user_id, thread_id, context_version)
        sandbox = self.daytona_client().create(self.daytona_create_params(labels))
        metadata = self.daytona_sandbox_metadata(sandbox)
        record = business_store.save_thread_sandbox(
            user_id=user_id,
            thread_id=thread_id,
            context_version=context_version,
            provider_sandbox_id=metadata["provider_sandbox_id"],
            provider_sandbox_name=metadata.get("provider_sandbox_name"),
            metadata={"labels": labels},
        )
        self._thread_sandboxes[self.storage_thread_id(user_id, thread_id, context_version)] = sandbox
        return record

    def get_bound_daytona_sandbox(self, user_id: str, thread_id: str, context_version: int = 1) -> Any:
        from app.business_store import business_store

        record = business_store.get_thread_sandbox(user_id, thread_id, context_version)
        if not record:
            raise AppError(
                ErrorCode.SANDBOX_NOT_FOUND,
                "当前线程没有绑定可用的 Daytona 沙盒，请清空上下文或开启新线程后重试。",
                retryable=False,
            )

        sandbox_ref = record.get("daytona_sandbox_id") or record.get("daytona_sandbox_name")
        try:
            sandbox = self.daytona_client().get(sandbox_ref)
            return self.ensure_daytona_sandbox_started(sandbox)
        except Exception as exc:
            raise AppError(
                ErrorCode.SANDBOX_NOT_FOUND,
                "当前线程绑定的 Daytona 沙盒已不存在或不可访问，可能已被自动删除；请清空上下文或开启新线程后重试。",
                retryable=False,
            ) from exc

    def ensure_daytona_sandbox_started(self, sandbox: Any) -> Any:
        from app.daytona_backend import ensure_sandbox_started

        return ensure_sandbox_started(sandbox)

    def daytona_sandbox_metadata(self, sandbox: Any) -> dict[str, str | None]:
        sandbox_id = str(getattr(sandbox, "id", "") or getattr(sandbox, "name", "") or "")
        sandbox_name = getattr(sandbox, "name", None)
        if not sandbox_id:
            raise RuntimeError("Daytona sandbox was created but did not expose id or name")
        return {
            "provider_sandbox_id": sandbox_id,
            "provider_sandbox_name": str(sandbox_name) if sandbox_name else None,
        }

    def daytona_create_params(self, labels: dict[str, str]) -> Any:
        kwargs: dict[str, Any] = {
            "labels": labels,
            "auto_stop_interval": self.settings.daytona_auto_stop_interval,
            "auto_delete_interval": self.settings.daytona_auto_delete_interval,
            "ttl_minutes": self.settings.daytona_ttl_minutes,
            "ephemeral": self.settings.daytona_ephemeral,
        }
        if self.settings.daytona_snapshot:
            if ":" in self.settings.daytona_snapshot or "/" in self.settings.daytona_snapshot:
                from daytona import CreateSandboxFromImageParams

                kwargs["image"] = self.settings.daytona_snapshot
                return CreateSandboxFromImageParams(**{key: value for key, value in kwargs.items() if value is not None})

            from daytona import CreateSandboxFromSnapshotParams

            kwargs["snapshot"] = self.settings.daytona_snapshot
            return CreateSandboxFromSnapshotParams(**{key: value for key, value in kwargs.items() if value is not None})

        from daytona import CreateSandboxFromSnapshotParams

        return CreateSandboxFromSnapshotParams(**{key: value for key, value in kwargs.items() if value is not None})

    def daytona_labels(self, user_id: str, thread_id: str, context_version: int = 1) -> dict[str, str]:
        return {
            "app": "deepagent_interface_pro",
            "user_id": user_id,
            "thread_id": thread_id,
            "context_version": str(context_version),
            "checkpoint_thread_id": self.storage_thread_id(user_id, thread_id, context_version),
        }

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
            paths.append(f"/{path}/")
        return paths

    def local_skill_routes(self) -> dict[str, Any]:
        from deepagents.backends.filesystem import FilesystemBackend

        root = self.filesystem_root()
        routes: dict[str, Any] = {}
        for skill_path in self.skill_paths():
            local_path = root / skill_path.strip("/")
            routes[skill_path] = FilesystemBackend(root_dir=local_path)
        return routes

    def stop(self) -> None:
        for key in list(self._thread_sandboxes):
            self.stop_thread_sandbox_by_key(key)
        self._thread_agents.clear()
        if self._checkpointer_cm:
            self._checkpointer_cm.__exit__(None, None, None)
        self._checkpointer_cm = None
        self.checkpointer = None
        self.agent = None
        self._daytona_client = None

    def stop_thread_sandbox(self, user_id: str, thread_id: str, context_version: int = 1) -> None:
        key = self.storage_thread_id(user_id, thread_id, context_version)
        self._thread_agents.pop(key, None)
        provider = self.backend_provider()
        sandbox = self._thread_sandboxes.pop(key, None)
        if provider == "daytona" and sandbox is None:
            from app.business_store import business_store

            record = business_store.get_thread_sandbox(user_id, thread_id, context_version)
            sandbox_ref = record and (record.get("daytona_sandbox_id") or record.get("daytona_sandbox_name"))
            if sandbox_ref:
                try:
                    sandbox = self.daytona_client().get(sandbox_ref)
                except Exception:
                    sandbox = None
        if sandbox is not None:
            self.stop_sandbox_object(sandbox)
        if provider == "daytona":
            from app.business_store import business_store

            business_store.stop_thread_sandbox(user_id, thread_id, context_version)

    def stop_thread_sandbox_by_key(self, key: str) -> None:
        sandbox = self._thread_sandboxes.pop(key, None)
        if sandbox is None:
            return
        self.stop_sandbox_object(sandbox)

    def stop_sandbox_object(self, sandbox: Any) -> None:
        stop = getattr(sandbox, "stop", None)
        if callable(stop):
            stop()

    def create_model(self) -> Any:
        from langchain_openai import ChatOpenAI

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
