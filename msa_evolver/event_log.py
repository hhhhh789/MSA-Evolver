"""Structured JSONL logging without credentials or raw MSA sequences."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol


class EventSink(Protocol):
    def write(self, event: str, **payload: Any) -> None:
        """Persist one structured event."""


class NullEventSink:
    def write(self, event: str, **payload: Any) -> None:
        del event, payload


class TimingSink(Protocol):
    def write_llm_call(self, **payload: Any) -> None:
        """Persist timing details for one LLM API call."""

    def write_folding_call(self, **payload: Any) -> None:
        """Persist timing details for one folding call."""


class NullTimingSink:
    def write_llm_call(self, **payload: Any) -> None:
        del payload

    def write_folding_call(self, **payload: Any) -> None:
        del payload


class TimingJsonSink:
    """Dynamically rewrites a target-scoped JSON timing summary."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        resume: bool = False,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        if resume and self.path.exists():
            self._data = json.loads(self.path.read_text(encoding="utf-8"))
            self._data["updated_at"] = utc_now_iso()
            self._update_summary_locked()
            self._flush_locked()
            return
        now = utc_now_iso()
        self._data: dict[str, Any] = {
            "schema_version": 1,
            "started_at": now,
            "updated_at": now,
            "summary": {
                "llm_calls": 0,
                "llm_total_seconds": 0.0,
                "folding_calls": 0,
                "folding_total_seconds": 0.0,
            },
            "llm_calls": [],
            "folding_calls": [],
        }
        self._flush_locked()

    def write_llm_call(self, **payload: Any) -> None:
        self._append("llm_calls", payload)

    def write_folding_call(self, **payload: Any) -> None:
        self._append("folding_calls", payload)

    def _append(self, key: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._data[key].append(payload)
            self._data["updated_at"] = utc_now_iso()
            self._update_summary_locked()
            self._flush_locked()

    def _update_summary_locked(self) -> None:
        llm_calls = self._data["llm_calls"]
        folding_calls = self._data["folding_calls"]
        self._data["summary"] = {
            "llm_calls": len(llm_calls),
            "llm_total_seconds": round(
                sum(float(call.get("duration_seconds", 0.0)) for call in llm_calls),
                6,
            ),
            "folding_calls": len(folding_calls),
            "folding_total_seconds": round(
                sum(
                    float(call.get("duration_seconds", 0.0))
                    for call in folding_calls
                ),
                6,
            ),
        }

    def _flush_locked(self) -> None:
        tmp_path = self.path.with_name(self.path.name + ".tmp")
        content = json.dumps(self._data, indent=2, ensure_ascii=True)
        tmp_path.write_text(content + "\n", encoding="utf-8")
        tmp_path.replace(self.path)


class LLMCallLogSink(Protocol):
    def write_call(self, **payload: Any) -> None:
        """Persist one round-separated LLM output log entry."""


class NullLLMCallLogSink:
    def write_call(self, **payload: Any) -> None:
        del payload


class MarkdownLLMCallLogSink:
    """Human-readable, round-separated LLM output log."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        resume: bool = False,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        if resume and self.path.exists():
            return
        header = "# LLM Calls\n\n"
        header += f"Started: {utc_now_iso()}\n"
        self.path.write_text(header + "\n", encoding="utf-8")

    def write_call(self, **payload: Any) -> None:
        iteration = payload.get("iteration", "unknown")
        attempt = payload.get("attempt", "unknown")
        status = payload.get("status", "unknown")
        lines = [
            f"## Round {iteration} Attempt {attempt}",
            "",
            f"- Started: {payload.get('started_at', '')}",
            f"- Ended: {payload.get('ended_at', '')}",
            f"- Duration seconds: {payload.get('duration_seconds', '')}",
            f"- Status: {status}",
        ]
        if payload.get("validation_error"):
            lines.append(f"- Validation error: {payload['validation_error']}")
        if payload.get("error"):
            lines.append(f"- Error: {payload['error']}")
        if payload.get("debug_info"):
            debug_info = payload["debug_info"]
            if isinstance(debug_info, dict) and debug_info.get("debug_dir"):
                lines.append(f"- Debug dir: {debug_info['debug_dir']}")
            lines.extend([
                "",
                "### Debug Info",
                "```json",
                _format_log_value(debug_info),
                "```",
            ])
        lines.extend([
            "",
            "### Activity Summary",
            "```json",
            _format_log_value(payload.get("activity_summary")),
            "```",
            "",
            "### Assistant Output",
            "```json",
            _format_log_value(payload.get("assistant_output")),
            "```",
            "",
            "### Reasoning Or Thinking Fields",
            "```json",
            _format_log_value(payload.get("reasoning")),
            "```",
            "",
            "### Raw Response",
            "```json",
            _format_log_value(payload.get("raw_response")),
            "```",
            "",
        ])
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(lines))


def _format_log_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return json.dumps(value, ensure_ascii=True)
        return json.dumps(decoded, indent=2, ensure_ascii=True)
    return json.dumps(value, indent=2, ensure_ascii=True)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class JsonlEventSink:
    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, event: str, **payload: Any) -> None:
        record = {
            "timestamp": utc_now_iso(),
            "event": event,
            **payload,
        }
        line = json.dumps(record, separators=(",", ":"), ensure_ascii=True)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
