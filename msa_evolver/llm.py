"""Minimal OpenAI-compatible and local Codex-backed chat transport."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import tempfile
import time
from datetime import datetime, timezone
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.client import HTTPResponse
from pathlib import Path
from typing import Any, Protocol, Sequence

from .config import LLMConfig


class LLMAPIError(RuntimeError):
    """Raised when the configured LLM endpoint cannot return a completion."""

    def __init__(self, message: str, *, debug_info: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.debug_info = debug_info


class ChatClient(Protocol):
    def complete(self, messages: Sequence[dict[str, str]]) -> str:
        """Return assistant text for the supplied chat messages."""


@dataclass(frozen=True)
class LLMCompletionRecord:
    backend: str
    text: str
    raw_response: dict[str, Any]
    message: dict[str, Any]
    reasoning: Any | None = None


def _chat_completions_url(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    if normalized.endswith("/chat/completions"):
        return normalized
    return normalized + "/chat/completions"


def _message_text(message: object) -> str:
    if isinstance(message, str):
        return message
    if isinstance(message, list):
        parts: list[str] = []
        for item in message:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        if parts:
            return "".join(parts)
    raise LLMAPIError("LLM response message content is not text")


def _body_preview(body: str, *, limit: int = 1000) -> str:
    if not body:
        return "<empty response body>"
    compact = body.replace("\r", "\\r").replace("\n", "\\n")
    if len(compact) > limit:
        return compact[:limit] + "...<truncated>"
    return compact


def _utc_debug_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _coerce_process_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _prompt_debug_summary(
    messages: Sequence[dict[str, str]],
    *,
    prompt: str,
    schema: dict[str, Any],
) -> dict[str, Any]:
    payload = _latest_prompt_payload(messages)
    constraints = payload.get("constraints") if isinstance(payload, dict) else None
    row_sampling = payload.get("row_sampling") if isinstance(payload, dict) else None
    current_state = payload.get("current_state") if isinstance(payload, dict) else None
    history = payload.get("history") if isinstance(payload, dict) else None
    row_indices = (
        current_state.get("row_indices")
        if isinstance(current_state, dict)
        else None
    )
    return {
        "message_count": len(messages),
        "prompt_chars": len(prompt),
        "prompt_bytes": len(prompt.encode("utf-8")),
        "schema_chars": len(json.dumps(schema, separators=(",", ":"), ensure_ascii=True)),
        "iteration": payload.get("iteration") if isinstance(payload, dict) else None,
        "row_sampling": row_sampling if isinstance(row_sampling, dict) else None,
        "constraints": {
            key: constraints.get(key)
            for key in (
                "n_options",
                "row_counts_per_option",
                "final_row_counts_per_option",
                "hidden_random_row_counts_per_option",
                "mask_count_per_option",
            )
            if isinstance(constraints, dict) and key in constraints
        },
        "current_state_row_count": len(row_indices) if isinstance(row_indices, list) else None,
        "history_count": len(history) if isinstance(history, list) else None,
    }


def _debug_error_suffix(debug_info: dict[str, Any] | None) -> str:
    if not debug_info:
        return ""
    debug_dir = debug_info.get("debug_dir")
    if debug_dir:
        return f"; debug_dir={debug_dir}"
    return ""


def _response_metadata(response: HTTPResponse) -> str:
    status = getattr(response, "status", None)
    reason = getattr(response, "reason", None)
    content_type = response.headers.get("Content-Type", "<missing>")
    status_text = f"HTTP {status}" if status is not None else "HTTP response"
    if reason:
        status_text += f" {reason}"
    return f"{status_text}, content-type {content_type}"


def _http_error_detail(code: int, detail: str, config: LLMConfig) -> str:
    if code == 403 and "only allows Codex official clients" in detail:
        return (
            detail
            + "\nProvider rejected this request because the selected "
            + "account/model is restricted to Codex official clients. "
            + "MSA-Evolver is a standard OpenAI-compatible HTTP client; "
            + "use a normal API-enabled key/model for this gateway or switch "
            + "to the local Codex backend. "
            + f"Current model={config.model!r}, base_url={config.base_url!r}."
        )
    return detail


def _reasoning_payload(message: dict[str, Any]) -> Any | None:
    reasoning: dict[str, Any] = {}
    for key in ("reasoning", "reasoning_content", "thinking", "thoughts"):
        value = message.get(key)
        if value not in (None, ""):
            reasoning[key] = value

    content = message.get("content")
    if isinstance(content, list):
        reasoning_items = []
        for item in content:
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type", "")).lower()
            if any(token in item_type for token in ("reason", "think", "thought")):
                reasoning_items.append(item)
        if reasoning_items:
            reasoning["content_items"] = reasoning_items

    return reasoning or None


def _should_fallback_to_codex(exc: Exception) -> bool:
    return isinstance(exc, LLMAPIError) and (
        "only allows Codex official clients" in str(exc)
    )


def _build_codex_prompt(messages: Sequence[dict[str, str]]) -> str:
    parts = [
        "You are acting as the LLM backend for MSA-Evolver.",
        "Return exactly one JSON object and nothing else.",
        "Follow the SYSTEM and USER messages verbatim.",
        "",
    ]
    for index, message in enumerate(messages, start=1):
        role = message.get("role", f"message_{index}").upper()
        content = message.get("content", "")
        parts.extend([f"[{role}]", content, ""])
    return "\n".join(parts)


def _latest_prompt_payload(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and "output_schema" in payload:
            return payload
    return {}


def _codex_output_schema(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
    properties: dict[str, Any] = {
        "options": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "row_indices": {
                        "type": "array",
                        "items": {"type": "integer"},
                    },
                    "masked_columns": {
                        "type": "array",
                        "items": {"type": "integer"},
                    },
                },
                "required": ["row_indices", "masked_columns"],
                "additionalProperties": False,
            },
            "minItems": 1,
        }
    }
    required = ["options"]
    payload = _latest_prompt_payload(messages)
    constraints = payload.get("constraints")
    if isinstance(constraints, dict):
        n_options = constraints.get("n_options")
        if isinstance(n_options, int) and n_options > 0:
            properties["options"]["minItems"] = n_options
            properties["options"]["maxItems"] = n_options
        row_counts = constraints.get("row_counts_per_option")
        if (
            isinstance(row_counts, list)
            and row_counts
            and all(isinstance(item, int) and item >= 0 for item in row_counts)
        ):
            properties["options"]["items"]["properties"]["row_indices"]["maxItems"] = max(row_counts)
    output_schema = payload.get("output_schema")
    if isinstance(output_schema, dict) and "activity_summary" in output_schema:
        properties["activity_summary"] = {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "selection_basis": {"type": "string"},
                "expected_effect": {"type": "string"},
            },
            "required": [
                "summary",
                "selection_basis",
                "expected_effect",
            ],
            "additionalProperties": False,
        }
        required.append("activity_summary")
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }



class OpenAICompatibleClient:
    """Calls an OpenAI-compatible POST /chat/completions endpoint."""

    def __init__(self, config: LLMConfig) -> None:
        self._config = config
        self.last_completion: LLMCompletionRecord | None = None

    def complete(self, messages: Sequence[dict[str, str]]) -> str:
        self.last_completion = None
        payload = {
            "model": self._config.model,
            "messages": list(messages),
            "temperature": self._config.temperature,
            "response_format": {"type": "json_object"},
        }
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        request = urllib.request.Request(
            _chat_completions_url(self._config.base_url),
            data=body,
            method="POST",
            headers={
                "Authorization": "Bearer " + self._config.api_key,
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "msa-evolver/0.1",
            },
        )

        attempts = self._config.transport_retries + 1
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(
                    request,
                    timeout=self._config.timeout_seconds,
                ) as response:
                    response_body = response.read().decode("utf-8")
                    response_meta = _response_metadata(response)
                try:
                    decoded = json.loads(response_body)
                except json.JSONDecodeError as exc:
                    raise LLMAPIError(
                        "LLM endpoint returned a non-JSON response from "
                        f"{request.full_url} ({response_meta}): "
                        f"{_body_preview(response_body)}"
                    ) from exc
                if isinstance(decoded, dict) and "error" in decoded:
                    error_preview = _body_preview(
                        json.dumps(decoded["error"], ensure_ascii=True)
                    )
                    raise LLMAPIError(
                        "LLM endpoint returned an error payload: "
                        f"{error_preview}"
                    )
                if not isinstance(decoded, dict):
                    raise LLMAPIError(
                        "LLM response root must be a JSON object, got "
                        f"{type(decoded).__name__}"
                    )
                choices = decoded.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise LLMAPIError("LLM response has no choices")
                message = choices[0].get("message")
                if not isinstance(message, dict):
                    raise LLMAPIError("LLM response choice has no message")
                text = _message_text(message.get("content"))
                self.last_completion = LLMCompletionRecord(
                    backend="openai_compatible",
                    text=text,
                    raw_response=decoded,
                    message=message,
                    reasoning=_reasoning_payload(message),
                )
                return text
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:1000]
                retryable = exc.code == 429 or 500 <= exc.code < 600
                if not retryable or attempt + 1 == attempts:
                    detail = _http_error_detail(exc.code, detail, self._config)
                    raise LLMAPIError(
                        f"LLM endpoint returned HTTP {exc.code}: {detail}"
                    ) from exc
            except (
                urllib.error.URLError,
                TimeoutError,
                socket.timeout,
            ) as exc:
                if attempt + 1 == attempts:
                    raise LLMAPIError(f"LLM request failed: {exc}") from exc
            except LLMAPIError:
                raise

            time.sleep(min(2**attempt, 8))

        raise AssertionError("unreachable")


class CodexCLIClient:
    """Runs a local Codex CLI agent for each completion."""

    def __init__(
        self,
        *,
        model: str | None = None,
        reasoning_effort: str = "medium",
        sandbox: str = "read-only",
        binary: str = "codex",
        cwd: str | os.PathLike[str] | None = None,
        timeout_seconds: float = 120.0,
        debug_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._sandbox = sandbox
        self._binary = binary
        self._cwd = str(cwd or Path.cwd())
        self._timeout_seconds = timeout_seconds
        self._debug_dir = Path(debug_dir) if debug_dir is not None else None
        self.last_completion: LLMCompletionRecord | None = None
        self.last_debug: dict[str, Any] | None = None

    def _write_debug_artifacts(
        self,
        *,
        reason: str,
        command: Sequence[str],
        prompt: str,
        schema: dict[str, Any],
        messages: Sequence[dict[str, str]],
        output_path: Path,
        stdout: Any = None,
        stderr: Any = None,
        returncode: int | None = None,
        elapsed_seconds: float | None = None,
        exception: str | None = None,
    ) -> dict[str, Any]:
        stdout_text = _coerce_process_text(stdout)
        stderr_text = _coerce_process_text(stderr)
        debug_info: dict[str, Any] = {
            "reason": reason,
            "returncode": returncode,
            "timeout_seconds": self._timeout_seconds,
            "elapsed_seconds": round(elapsed_seconds, 6) if elapsed_seconds is not None else None,
            "command": list(command),
            "cwd": self._cwd,
            "binary": self._binary,
            "model": self._model,
            "reasoning_effort": self._reasoning_effort,
            "sandbox": self._sandbox,
            "exception": exception,
            "stdout_preview": _body_preview(stdout_text),
            "stderr_preview": _body_preview(stderr_text),
            "prompt_summary": _prompt_debug_summary(messages, prompt=prompt, schema=schema),
        }
        if self._debug_dir is None:
            self.last_debug = debug_info
            return debug_info

        debug_root = self._debug_dir
        debug_root.mkdir(parents=True, exist_ok=True)
        run_dir = debug_root / f"{_utc_debug_stamp()}_{reason}"
        run_dir.mkdir(parents=True, exist_ok=False)
        files = {
            "prompt_path": run_dir / "prompt.txt",
            "messages_path": run_dir / "messages.json",
            "schema_path": run_dir / "output_schema.json",
            "stdout_path": run_dir / "stdout.txt",
            "stderr_path": run_dir / "stderr.txt",
        }
        files["prompt_path"].write_text(prompt, encoding="utf-8")
        files["messages_path"].write_text(
            json.dumps(list(messages), indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        files["schema_path"].write_text(
            json.dumps(schema, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        files["stdout_path"].write_text(stdout_text, encoding="utf-8")
        files["stderr_path"].write_text(stderr_text, encoding="utf-8")
        if output_path.exists():
            last_message_path = run_dir / "last_message.txt"
            last_message_path.write_text(output_path.read_text(encoding="utf-8"), encoding="utf-8")
            files["last_message_path"] = last_message_path
        debug_info["debug_dir"] = str(run_dir)
        for key, value in files.items():
            debug_info[key] = str(value)
        metadata_path = run_dir / "metadata.json"
        debug_info["metadata_path"] = str(metadata_path)
        metadata_path.write_text(
            json.dumps(debug_info, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        self.last_debug = debug_info
        return debug_info


    def complete(self, messages: Sequence[dict[str, str]]) -> str:
        self.last_completion = None
        self.last_debug = None
        prompt = _build_codex_prompt(messages)
        schema = _codex_output_schema(messages)
        with tempfile.TemporaryDirectory(prefix="msa-evolver-codex-") as tmpdir:
            tmp_path = Path(tmpdir)
            schema_path = tmp_path / "output_schema.json"
            output_path = tmp_path / "last_message.txt"
            schema_path.write_text(
                json.dumps(schema, indent=2, ensure_ascii=True) + "\n",
                encoding="utf-8",
            )
            command = [
                self._binary,
                "exec",
                "--skip-git-repo-check",
                "--ephemeral",
                "--sandbox",
                self._sandbox,
                "-C",
                self._cwd,
                "--output-schema",
                str(schema_path),
                "-o",
                str(output_path),
                "-",
            ]
            if self._model:
                command.extend(["-m", self._model])
            if self._reasoning_effort:
                command.extend(
                    [
                        "-c",
                        f'model_reasoning_effort="{self._reasoning_effort}"',
                    ]
                )
            started = time.perf_counter()
            try:
                result = subprocess.run(
                    command,
                    input=prompt,
                    text=True,
                    capture_output=True,
                    check=False,
                    timeout=self._timeout_seconds,
                )
            except FileNotFoundError as exc:
                debug_info = self._write_debug_artifacts(
                    reason="binary_not_found",
                    command=command,
                    prompt=prompt,
                    schema=schema,
                    messages=messages,
                    output_path=output_path,
                    elapsed_seconds=time.perf_counter() - started,
                    exception=f"{type(exc).__name__}: {exc}",
                )
                raise LLMAPIError(
                    f"Codex CLI binary not found: {self._binary}"
                    + _debug_error_suffix(debug_info),
                    debug_info=debug_info,
                ) from exc
            except subprocess.TimeoutExpired as exc:
                debug_info = self._write_debug_artifacts(
                    reason="timeout",
                    command=command,
                    prompt=prompt,
                    schema=schema,
                    messages=messages,
                    output_path=output_path,
                    stdout=getattr(exc, "stdout", None) or getattr(exc, "output", None),
                    stderr=getattr(exc, "stderr", None),
                    elapsed_seconds=time.perf_counter() - started,
                    exception=f"{type(exc).__name__}: {exc}",
                )
                raise LLMAPIError(
                    f"Codex CLI completion timed out after {self._timeout_seconds} seconds"
                    + _debug_error_suffix(debug_info),
                    debug_info=debug_info,
                ) from exc
            if result.returncode != 0:
                debug_info = self._write_debug_artifacts(
                    reason="nonzero_exit",
                    command=command,
                    prompt=prompt,
                    schema=schema,
                    messages=messages,
                    output_path=output_path,
                    stdout=result.stdout,
                    stderr=result.stderr,
                    returncode=result.returncode,
                    elapsed_seconds=time.perf_counter() - started,
                )
                detail = (result.stderr or result.stdout).strip()
                raise LLMAPIError(
                    "Codex CLI completion failed: "
                    + (detail or f"exit status {result.returncode}")
                    + _debug_error_suffix(debug_info),
                    debug_info=debug_info,
                )
            if not output_path.exists():
                debug_info = self._write_debug_artifacts(
                    reason="missing_output",
                    command=command,
                    prompt=prompt,
                    schema=schema,
                    messages=messages,
                    output_path=output_path,
                    stdout=result.stdout,
                    stderr=result.stderr,
                    returncode=result.returncode,
                    elapsed_seconds=time.perf_counter() - started,
                )
                raise LLMAPIError(
                    "Codex CLI produced no final message output"
                    + _debug_error_suffix(debug_info),
                    debug_info=debug_info,
                )
            text = output_path.read_text(encoding="utf-8").strip()
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError as exc:
            debug_info = self.last_debug
            if self._debug_dir is not None:
                debug_root = self._debug_dir
                debug_root.mkdir(parents=True, exist_ok=True)
                run_dir = debug_root / f"{_utc_debug_stamp()}_non_json_output"
                run_dir.mkdir(parents=True, exist_ok=False)
                output_copy = run_dir / "last_message.txt"
                output_copy.write_text(text, encoding="utf-8")
                metadata_path = run_dir / "metadata.json"
                debug_info = {
                    "reason": "non_json_output",
                    "debug_dir": str(run_dir),
                    "last_message_path": str(output_copy),
                    "metadata_path": str(metadata_path),
                    "error": str(exc),
                    "output_preview": _body_preview(text),
                }
                metadata_path.write_text(
                    json.dumps(debug_info, indent=2, ensure_ascii=True) + "\n",
                    encoding="utf-8",
                )
                self.last_debug = debug_info
            raise LLMAPIError(
                "Codex CLI returned a non-JSON completion: "
                + _body_preview(text)
                + _debug_error_suffix(debug_info),
                debug_info=debug_info,
            ) from exc
        raw_response: dict[str, Any] = {
            "provider": "codex_cli",
            "response": decoded,
        }
        self.last_completion = LLMCompletionRecord(
            backend="codex_cli",
            text=text,
            raw_response=raw_response,
            message={"content": text},
            reasoning=None,
        )
        return text


class FallbackChatClient:
    """Use the primary client until a known provider restriction requires fallback."""

    def __init__(self, primary: ChatClient, fallback: ChatClient) -> None:
        self._primary = primary
        self._fallback = fallback
        self._force_fallback = False
        self.last_completion: LLMCompletionRecord | None = None

    def complete(self, messages: Sequence[dict[str, str]]) -> str:
        if self._force_fallback:
            text = self._fallback.complete(messages)
            self.last_completion = getattr(self._fallback, "last_completion", None)
            return text
        try:
            text = self._primary.complete(messages)
        except Exception as exc:
            if not _should_fallback_to_codex(exc):
                raise
            self._force_fallback = True
            text = self._fallback.complete(messages)
            self.last_completion = getattr(self._fallback, "last_completion", None)
            return text
        self.last_completion = getattr(self._primary, "last_completion", None)
        return text
