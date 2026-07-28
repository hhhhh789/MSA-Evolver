"""LLM option generation with strict structural validation."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from typing import Any, Sequence

from .event_log import (
    EventSink,
    LLMCallLogSink,
    NullEventSink,
    NullLLMCallLogSink,
    NullTimingSink,
    TimingSink,
    utc_now_iso,
)
from .llm import ChatClient
from .models import HistoryEntry, MSAOption
from .prompts import ProposalPrompt, build_messages


class ResponseValidationError(ValueError):
    """Raised when an LLM response violates the option contract."""


@dataclass(frozen=True)
class ProposalRequest:
    iteration: int
    original_msa_depth: int
    msa_length: int
    current_option: MSAOption
    n_clustering: int
    mask_ratio: float
    remaining_fold_budget: int
    history: Sequence[HistoryEntry]
    max_input_depth: int = 5120
    random_seed: int = 0
    explain: bool = False


@dataclass(frozen=True)
class RowSamplingContext:
    visible_option: MSAOption
    hidden_rows: tuple[int, ...]
    final_row_counts: tuple[int, ...]
    visible_row_counts: tuple[int, ...]
    hidden_row_counts: tuple[int, ...]


def balanced_partition_sizes(depth: int, n_parts: int) -> tuple[int, ...]:
    if depth <= 0:
        raise ValueError("depth must be greater than 0")
    if n_parts <= 0:
        raise ValueError("n_parts must be greater than 0")
    if n_parts > depth:
        raise ValueError("n_parts cannot exceed current MSA depth")
    quotient, remainder = divmod(depth, n_parts)
    return tuple(
        quotient + (1 if index < remainder else 0)
        for index in range(n_parts)
    )


def _partition_sizes_allow_empty(depth: int, n_parts: int) -> tuple[int, ...]:
    if depth < 0:
        raise ValueError("depth must be non-negative")
    if n_parts <= 0:
        raise ValueError("n_parts must be greater than 0")
    quotient, remainder = divmod(depth, n_parts)
    return tuple(
        quotient + (1 if index < remainder else 0)
        for index in range(n_parts)
    )


def target_mask_count(msa_length: int, mask_ratio: float) -> int:
    if msa_length <= 0:
        raise ValueError("msa_length must be greater than 0")
    if not 0.0 <= mask_ratio <= 1.0:
        raise ValueError("mask_ratio must be between 0 and 1")
    if mask_ratio == 0:
        return 0
    return min(msa_length, max(1, int(msa_length * mask_ratio + 0.5)))


def _strict_int_list(value: object, field: str) -> list[int]:
    if not isinstance(value, list):
        raise ResponseValidationError(f"{field} must be an array")
    if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
        raise ResponseValidationError(f"{field} must contain only integers")
    return value


def _decode_json_object(raw_response: str, *, explain: bool) -> dict[str, Any]:
    text = raw_response.strip()
    if text.startswith(chr(96) * 3) or text.endswith(chr(96) * 3):
        raise ResponseValidationError("Markdown code fences are not allowed")
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ResponseValidationError(f"response is not valid JSON: {exc.msg}") from exc
    if not isinstance(decoded, dict):
        raise ResponseValidationError("response root must be a JSON object")
    expected_keys = {"options", "activity_summary"} if explain else {"options"}
    if set(decoded) != expected_keys:
        expected = ", ".join(sorted(expected_keys))
        actual = ", ".join(sorted(str(key) for key in decoded))
        raise ResponseValidationError(
            f"response root must contain only: {expected}; got: {actual}"
        )
    return decoded


def _validate_activity_summary(decoded: dict[str, Any]) -> dict[str, str]:
    value = decoded.get("activity_summary")
    if not isinstance(value, dict):
        raise ResponseValidationError("activity_summary must be an object")
    expected_keys = {"summary", "selection_basis", "expected_effect"}
    if set(value) != expected_keys:
        expected = ", ".join(sorted(expected_keys))
        raise ResponseValidationError(
            f"activity_summary must contain only: {expected}"
        )
    result: dict[str, str] = {}
    for key in sorted(expected_keys):
        item = value[key]
        if not isinstance(item, str) or not item.strip():
            raise ResponseValidationError(f"activity_summary.{key} must be text")
        if len(item) > 500:
            raise ResponseValidationError(f"activity_summary.{key} is too long")
        result[key] = item
    return result


def _activity_summary(raw_response: str) -> dict[str, Any] | None:
    try:
        decoded = json.loads(raw_response)
    except json.JSONDecodeError:
        return None
    if not isinstance(decoded, dict):
        return None
    value = decoded.get("activity_summary")
    return value if isinstance(value, dict) else None


def _completion_log_payload(client: ChatClient, assistant_output: str) -> dict[str, Any]:
    completion = getattr(client, "last_completion", None)
    if completion is None:
        return {
            "assistant_output": assistant_output,
            "activity_summary": _activity_summary(assistant_output),
            "reasoning": None,
            "raw_response": None,
        }
    text = getattr(completion, "text", assistant_output)
    return {
        "assistant_output": text,
        "activity_summary": _activity_summary(text),
        "reasoning": getattr(completion, "reasoning", None),
        "raw_response": getattr(completion, "raw_response", None),
    }


def _duration_seconds(started: float) -> float:
    return round(time.perf_counter() - started, 6)


def _llm_timing_payload(payload: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "iteration",
        "attempt",
        "started_at",
        "ended_at",
        "duration_seconds",
        "status",
        "validation_error",
        "error",
        "debug_info",
    )
    return {key: payload[key] for key in keys if key in payload}


def _row_sampling_seed(request: ProposalRequest) -> int:
    weighted_sum = 0
    for index, row in enumerate(request.current_option.row_indices, start=1):
        weighted_sum = (weighted_sum + index * (row + 1)) % 2_147_483_647
    return (
        int(request.random_seed)
        + int(request.iteration) * 1_000_003
        + len(request.current_option.row_indices) * 9_176
        + request.n_clustering * 101
        + weighted_sum
    )


def build_row_sampling_context(request: ProposalRequest) -> RowSamplingContext:
    if request.max_input_depth <= 0:
        raise ResponseValidationError("max_input_depth must be greater than 0")
    final_counts = balanced_partition_sizes(
        len(request.current_option.row_indices),
        request.n_clustering,
    )
    shuffled_rows = list(request.current_option.row_indices)
    random.Random(_row_sampling_seed(request)).shuffle(shuffled_rows)
    visible_count = min(len(shuffled_rows), request.max_input_depth)
    visible_rows = tuple(shuffled_rows[:visible_count])
    hidden_rows = tuple(shuffled_rows[visible_count:])
    visible_counts = _partition_sizes_allow_empty(visible_count, request.n_clustering)
    hidden_counts = tuple(
        final_count - visible_count
        for final_count, visible_count in zip(final_counts, visible_counts)
    )
    if any(count < 0 for count in hidden_counts):
        raise ResponseValidationError("max_input_depth produced invalid row partitions")
    return RowSamplingContext(
        visible_option=MSAOption(
            row_indices=visible_rows,
            masked_columns=request.current_option.masked_columns,
            option_id=request.current_option.option_id,
            parent_id=request.current_option.parent_id,
        ),
        hidden_rows=hidden_rows,
        final_row_counts=final_counts,
        visible_row_counts=visible_counts,
        hidden_row_counts=hidden_counts,
    )


def validate_response(
    raw_response: str,
    request: ProposalRequest,
) -> tuple[MSAOption, ...]:
    context = build_row_sampling_context(request)
    decoded = _decode_json_object(raw_response, explain=request.explain)
    if request.explain:
        _validate_activity_summary(decoded)
    raw_options = decoded["options"]
    if not isinstance(raw_options, list):
        raise ResponseValidationError("options must be an array")
    if len(raw_options) != request.n_clustering:
        raise ResponseValidationError(
            f"expected {request.n_clustering} options, got {len(raw_options)}"
        )

    mask_count = target_mask_count(request.msa_length, request.mask_ratio)
    visible_rows = set(context.visible_option.row_indices)
    visible_seen: set[int] = set()
    visible_parts: list[list[int]] = []
    masks_by_option: list[list[int]] = []

    for option_index, raw_option in enumerate(raw_options):
        label = f"options[{option_index}]"
        if not isinstance(raw_option, dict):
            raise ResponseValidationError(f"{label} must be an object")
        if set(raw_option) != {"row_indices", "masked_columns"}:
            raise ResponseValidationError(
                f"{label} must contain only row_indices and masked_columns"
            )

        rows = _strict_int_list(raw_option["row_indices"], f"{label}.row_indices")
        masks = _strict_int_list(
            raw_option["masked_columns"],
            f"{label}.masked_columns",
        )
        expected_visible_count = context.visible_row_counts[option_index]
        if len(rows) != expected_visible_count:
            raise ResponseValidationError(
                f"{label}.row_indices expected {expected_visible_count} visible items, "
                f"got {len(rows)}"
            )
        if len(set(rows)) != len(rows):
            raise ResponseValidationError(f"{label}.row_indices contains duplicates")
        invalid_rows = set(rows) - visible_rows
        if invalid_rows:
            raise ResponseValidationError(
                f"{label}.row_indices contains rows outside the LLM-visible set: "
                f"{sorted(invalid_rows)}"
            )
        overlap = visible_seen.intersection(rows)
        if overlap:
            raise ResponseValidationError(
                f"visible row selections overlap across options: {sorted(overlap)}"
            )
        visible_seen.update(rows)

        if len(masks) != mask_count:
            raise ResponseValidationError(
                f"{label}.masked_columns expected {mask_count} items, "
                f"got {len(masks)}"
            )
        if len(set(masks)) != len(masks):
            raise ResponseValidationError(f"{label}.masked_columns contains duplicates")
        if any(column < 0 or column >= request.msa_length for column in masks):
            raise ResponseValidationError(
                f"{label}.masked_columns contains an out-of-range index"
            )

        visible_parts.append(rows)
        masks_by_option.append(masks)

    if visible_seen != visible_rows:
        missing = sorted(visible_rows - visible_seen)
        raise ResponseValidationError(
            f"visible row selections do not exhaust LLM-visible rows; missing {missing}"
        )

    hidden_offset = 0
    options: list[MSAOption] = []
    for option_index, rows in enumerate(visible_parts):
        hidden_count = context.hidden_row_counts[option_index]
        hidden_fill = context.hidden_rows[hidden_offset : hidden_offset + hidden_count]
        if len(hidden_fill) != hidden_count:
            raise ResponseValidationError("not enough hidden rows for local completion")
        hidden_offset += hidden_count
        options.append(
            MSAOption(
                row_indices=tuple([*rows, *hidden_fill]),
                masked_columns=tuple(masks_by_option[option_index]),
            )
        )

    if hidden_offset != len(context.hidden_rows):
        raise ResponseValidationError("local hidden-row completion left unused rows")
    completed_rows = set().union(*(set(option.row_indices) for option in options))
    expected_rows = set(request.current_option.row_indices)
    if completed_rows != expected_rows:
        missing = sorted(expected_rows - completed_rows)
        raise ResponseValidationError(
            f"completed row selections do not exhaust current state; missing {missing}"
        )
    return tuple(options)


def decoded_response(raw_response: str) -> dict[str, Any] | None:
    try:
        decoded = json.loads(raw_response)
    except json.JSONDecodeError:
        return None
    return decoded if isinstance(decoded, dict) else None


def row_completion_log(
    decoded: dict[str, Any] | None,
    context: RowSamplingContext,
    options: tuple[MSAOption, ...],
) -> dict[str, Any]:
    raw_options = decoded.get("options") if isinstance(decoded, dict) else None
    visible_selected_counts: list[int | None] = []
    if isinstance(raw_options, list):
        for raw_option in raw_options:
            if isinstance(raw_option, dict) and isinstance(raw_option.get("row_indices"), list):
                visible_selected_counts.append(len(raw_option["row_indices"]))
            else:
                visible_selected_counts.append(None)
    completed_counts = [len(option.row_indices) for option in options]
    while len(visible_selected_counts) < len(completed_counts):
        visible_selected_counts.append(None)
    return {
        "llm_input_row_count": len(context.visible_option.row_indices),
        "hidden_row_count": len(context.hidden_rows),
        "llm_visible_row_counts": visible_selected_counts,
        "hidden_random_row_counts": list(context.hidden_row_counts),
        "completed_row_counts": completed_counts,
    }


def materialized_response(raw_response: str, options: tuple[MSAOption, ...]) -> dict[str, Any]:
    decoded = decoded_response(raw_response)
    if decoded is None:
        return {"options": [option.prompt_dict() for option in options]}
    result = dict(decoded)
    result["options"] = [option.prompt_dict() for option in options]
    return result


class LLMOptionGenerator:
    def __init__(
        self,
        client: ChatClient,
        *,
        validation_retries: int = 2,
        event_sink: EventSink | None = None,
        timing_sink: TimingSink | None = None,
        llm_call_log_sink: LLMCallLogSink | None = None,
    ) -> None:
        if validation_retries < 0:
            raise ValueError("validation_retries must be non-negative")
        self._client = client
        self._validation_retries = validation_retries
        self._events = event_sink or NullEventSink()
        self._timing = timing_sink or NullTimingSink()
        self._llm_calls = llm_call_log_sink or NullLLMCallLogSink()

    def generate(self, request: ProposalRequest) -> tuple[MSAOption, ...]:
        context = build_row_sampling_context(request)
        mask_count = target_mask_count(request.msa_length, request.mask_ratio)
        prompt = ProposalPrompt(
            iteration=request.iteration,
            msa_depth=request.original_msa_depth,
            msa_length=request.msa_length,
            current_option=context.visible_option,
            n_options=request.n_clustering,
            row_counts=context.visible_row_counts,
            mask_count=mask_count,
            mask_ratio=request.mask_ratio,
            remaining_fold_budget=request.remaining_fold_budget,
            history=request.history,
            final_row_counts=context.final_row_counts,
            hidden_row_counts=context.hidden_row_counts,
            full_current_row_count=len(request.current_option.row_indices),
            hidden_row_count=len(context.hidden_rows),
            max_input_depth=request.max_input_depth,
            explain=request.explain,
        )
        messages = build_messages(prompt)
        self._events.write(
            "llm_request",
            iteration=request.iteration,
            attempt=1,
            parent_option_id=request.current_option.option_id,
            full_current_row_count=len(request.current_option.row_indices),
            llm_input_row_count=len(context.visible_option.row_indices),
            hidden_row_count=len(context.hidden_rows),
            input=prompt.payload(),
        )

        attempts = self._validation_retries + 1
        last_error: ResponseValidationError | None = None
        for attempt in range(1, attempts + 1):
            started_at = utc_now_iso()
            started = time.perf_counter()
            try:
                raw_response = self._client.complete(messages)
            except Exception as exc:
                debug_info = getattr(exc, "debug_info", None) or getattr(
                    self._client,
                    "last_debug",
                    None,
                )
                call_payload = {
                    "iteration": request.iteration,
                    "attempt": attempt,
                    "started_at": started_at,
                    "ended_at": utc_now_iso(),
                    "duration_seconds": _duration_seconds(started),
                    "status": "api_error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "debug_info": debug_info,
                    "assistant_output": None,
                    "reasoning": None,
                    "raw_response": None,
                }
                self._timing.write_llm_call(**_llm_timing_payload(call_payload))
                self._llm_calls.write_call(**call_payload)
                self._events.write(
                    "llm_response",
                    iteration=request.iteration,
                    attempt=attempt,
                    validated=False,
                    status="api_error",
                    error=call_payload["error"],
                    debug_info=debug_info,
                    duration_seconds=call_payload["duration_seconds"],
                )
                raise

            call_payload = {
                "iteration": request.iteration,
                "attempt": attempt,
                "started_at": started_at,
                "ended_at": utc_now_iso(),
                "duration_seconds": _duration_seconds(started),
                **_completion_log_payload(self._client, raw_response),
            }
            try:
                options = validate_response(raw_response, request)
            except ResponseValidationError as exc:
                last_error = exc
                call_payload.update(
                    status="validation_error",
                    validation_error=str(exc),
                )
                self._timing.write_llm_call(**_llm_timing_payload(call_payload))
                self._llm_calls.write_call(**call_payload)
                self._events.write(
                    "llm_response",
                    iteration=request.iteration,
                    attempt=attempt,
                    validated=False,
                    validation_error=str(exc),
                    response=raw_response,
                    duration_seconds=call_payload["duration_seconds"],
                )
                if attempt == attempts:
                    break
                messages = [
                    *messages,
                    {"role": "assistant", "content": raw_response},
                    {
                        "role": "user",
                        "content": (
                            "Your previous JSON violated the contract: "
                            + str(exc)
                            + ". Return a complete replacement JSON object only."
                        ),
                    },
                ]
                self._events.write(
                    "llm_request",
                    iteration=request.iteration,
                    attempt=attempt + 1,
                    parent_option_id=request.current_option.option_id,
                    full_current_row_count=len(request.current_option.row_indices),
                    llm_input_row_count=len(context.visible_option.row_indices),
                    hidden_row_count=len(context.hidden_rows),
                    validation_feedback=str(exc),
                    input=prompt.payload(),
                )
                continue

            call_payload.update(status="ok", validation_error=None)
            self._timing.write_llm_call(**_llm_timing_payload(call_payload))
            self._llm_calls.write_call(**call_payload)
            raw_decoded = decoded_response(raw_response)
            completion_log = row_completion_log(raw_decoded, context, options)
            self._events.write(
                "llm_response",
                iteration=request.iteration,
                attempt=attempt,
                validated=True,
                response=materialized_response(raw_response, options),
                raw_response=raw_decoded,
                duration_seconds=call_payload["duration_seconds"],
                activity_summary=call_payload.get("activity_summary"),
                checks={
                    "option_count": len(options),
                    "row_counts": [len(option.row_indices) for option in options],
                    **completion_log,
                    "configured_max_input_depth": request.max_input_depth,
                    "mask_counts": [len(option.masked_columns) for option in options],
                    "mask_ratios": [
                        len(option.masked_columns) / request.msa_length
                        for option in options
                    ],
                    "rows_partition_current_state": True,
                },
            )
            return options

        assert last_error is not None
        raise ResponseValidationError(
            f"LLM response remained invalid after {attempts} attempts: {last_error}"
        )
