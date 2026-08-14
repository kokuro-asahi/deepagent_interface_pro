from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from deepagents.backends.protocol import ExecuteResponse, FileDownloadResponse, FileUploadResponse
from deepagents.backends.sandbox import BaseSandbox


SyncPollingInterval = float | Callable[[float], float]


class DaytonaSandboxBackend(BaseSandbox):
    """DeepAgents sandbox backend adapter for Daytona SDK."""

    def __init__(
        self,
        *,
        sandbox: Any,
        timeout: int = 30 * 60,
        sync_polling_interval: SyncPollingInterval = 0.1,
    ) -> None:
        self._sandbox = sandbox
        self._default_timeout = timeout
        self._sync_polling_interval = sync_polling_interval

    @property
    def id(self) -> str:
        return str(self._sandbox.id)

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        effective_timeout = timeout if timeout is not None else self._default_timeout
        try:
            return self._execute_via_session_logs(command, timeout=effective_timeout)
        except Exception as exc:
            if not _looks_like_stopped_sandbox_error(exc):
                raise
            self._sandbox = ensure_sandbox_started(self._sandbox, force=True)
            return self._execute_via_session_logs(command, timeout=effective_timeout)

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        responses: list[FileDownloadResponse] = []
        for path in paths:
            if not path.startswith("/"):
                responses.append(FileDownloadResponse(path=path, content=None, error="invalid_path"))
                continue
            try:
                content = self._sandbox.fs.download_file(path)
            except Exception:
                responses.append(FileDownloadResponse(path=path, content=None, error="file_not_found"))
                continue
            responses.append(FileDownloadResponse(path=path, content=content, error=None))
        return responses

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        responses: list[FileUploadResponse] = []
        for path, content in files:
            if not path.startswith("/"):
                responses.append(FileUploadResponse(path=path, error="invalid_path"))
                continue
            try:
                self._sandbox.fs.upload_file(content, path)
            except Exception as exc:
                responses.append(FileUploadResponse(path=path, error=str(exc)))
                continue
            responses.append(FileUploadResponse(path=path, error=None))
        return responses

    def _execute_via_session_logs(self, command: str, *, timeout: int) -> ExecuteResponse:
        from daytona.common.process import SessionExecuteRequest

        session_id = str(uuid4())
        self._sandbox.process.create_session(session_id)
        try:
            started_at = time.monotonic()
            result = self._sandbox.process.execute_session_command(
                session_id,
                SessionExecuteRequest(command=command, run_async=True),
                timeout=timeout,
            )
            while True:
                if timeout != 0 and time.monotonic() - started_at >= timeout:
                    return ExecuteResponse(
                        output=f"Command timed out after {timeout} seconds",
                        exit_code=124,
                        truncated=False,
                    )
                command_result = self._sandbox.process.get_session_command(session_id, result.cmd_id)
                if command_result.exit_code is not None:
                    break
                elapsed = time.monotonic() - started_at
                time.sleep(self._polling_interval(elapsed))
            logs = self._sandbox.process.get_session_command_logs(session_id, result.cmd_id)
        finally:
            self._sandbox.process.delete_session(session_id)

        output = logs.stdout or ""
        if logs.stderr is not None and logs.stderr.strip():
            output += f"\n<stderr>{logs.stderr.strip()}</stderr>"

        return ExecuteResponse(
            output=output,
            exit_code=command_result.exit_code,
            truncated=False,
        )

    def _polling_interval(self, elapsed: float) -> float:
        if callable(self._sync_polling_interval):
            return self._sync_polling_interval(elapsed)
        return self._sync_polling_interval


def ensure_sandbox_started(sandbox: Any, *, force: bool = False) -> Any:
    """Best-effort Daytona wakeup for thread-bound sandboxes."""
    status = _sandbox_status(sandbox)
    if status in {"started", "running", "active", "ready"}:
        return sandbox

    if force or status in {"stopped", "paused", "suspended", "sleeping", "idle"}:
        return _call_first_available(sandbox, ("start", "resume")) or sandbox

    return sandbox


def _call_first_available(sandbox: Any, method_names: tuple[str, ...]) -> Any | None:
    for method_name in method_names:
        method = getattr(sandbox, method_name, None)
        if not callable(method):
            continue
        result = method()
        return result or sandbox
    return None


def _sandbox_status(sandbox: Any) -> str:
    for attr_name in ("status", "state", "lifecycle_state", "lifecycleState"):
        value = getattr(sandbox, attr_name, None)
        if value is None:
            continue
        if callable(value):
            value = value()
        raw_value = getattr(value, "value", value)
        return str(raw_value).strip().lower()
    return ""


def _looks_like_stopped_sandbox_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(
        fragment in message
        for fragment in (
            "is the sandbox started",
            "no ip address found",
            "failed to resolve container ip",
            "sandbox is not started",
            "sandbox not started",
        )
    )
