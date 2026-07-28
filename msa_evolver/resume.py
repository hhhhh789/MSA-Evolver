"""Resume search state from a partially completed output directory."""

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import SearchConfig
from .models import HistoryEntry, MSAOption, SearchNode


@dataclass(frozen=True)
class PendingIteration:
    iteration: int
    parent: SearchNode
    proposed: tuple[MSAOption, ...]
    completed_count: int = 0


@dataclass(frozen=True)
class SearchResumeState:
    history: tuple[HistoryEntry, ...]
    best_option: MSAOption | None
    best_score: float | None
    evaluation_id: int
    iteration: int
    sequence: int
    queue: tuple[tuple[int, float, int, SearchNode], ...]
    pending_iteration: PendingIteration | None = None


@dataclass(frozen=True)
class ResumeDetection:
    state: SearchResumeState | None
    reason: str


def _queue_item(
    node: SearchNode,
    sequence: int,
) -> tuple[int, float, int, SearchNode]:
    return (-node.depth, -node.score, sequence, node)


def _trim_queue(
    queue: list[tuple[int, float, int, SearchNode]],
    beam_width: int,
) -> None:
    if len(queue) <= beam_width:
        return
    by_depth: dict[int, list[tuple[int, float, int, SearchNode]]] = {}
    for item in queue:
        by_depth.setdefault(item[3].depth, []).append(item)
    retained: list[tuple[int, float, int, SearchNode]] = []
    for depth_items in by_depth.values():
        retained.extend(heapq.nsmallest(beam_width, depth_items))
    queue[:] = retained
    heapq.heapify(queue)


def _option_from_payload(
    payload: dict[str, Any],
    *,
    option_id: str = "",
    parent_id: str = "",
) -> MSAOption:
    return MSAOption(
        row_indices=tuple(int(item) for item in payload["row_indices"]),
        masked_columns=tuple(int(item) for item in payload["masked_columns"]),
        option_id=option_id,
        parent_id=parent_id,
    )


def _matches_current_state(node: SearchNode, current_state: dict[str, Any]) -> bool:
    row_indices = tuple(current_state["row_indices"])
    masked_columns = tuple(current_state["masked_columns"])
    if masked_columns != node.option.masked_columns:
        return False
    if row_indices == node.option.row_indices:
        return True
    return set(row_indices).issubset(set(node.option.row_indices))


def _pop_matching_parent(
    queue: list[tuple[int, float, int, SearchNode]],
    request: dict[str, Any],
) -> SearchNode:
    if not queue:
        raise ValueError("resume queue is empty while matching current state")
    parent_option_id = request.get("parent_option_id")
    if isinstance(parent_option_id, str) and parent_option_id:
        for index, item in enumerate(queue):
            if item[3].option.option_id == parent_option_id:
                queue.pop(index)
                heapq.heapify(queue)
                return item[3]
    current_state = request["input"]["current_state"]
    for index, item in enumerate(queue):
        if _matches_current_state(item[3], current_state):
            queue.pop(index)
            heapq.heapify(queue)
            return item[3]
    raise ValueError("could not match logged current_state to any queued node")


def _run_segments(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    indices = [
        index for index, record in enumerate(records)
        if record.get("event") == "run_config"
    ]
    segments: list[list[dict[str, Any]]] = []
    for position, start in enumerate(indices):
        end = indices[position + 1] if position + 1 < len(indices) else len(records)
        segments.append(records[start:end])
    return segments


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        records.append(json.loads(line))
    return records


def detect_resume_state(
    log_path: str | Path,
    *,
    config: SearchConfig,
    msa_depth: int,
    explain: bool,
) -> ResumeDetection:
    path = Path(log_path)
    if not path.exists():
        return ResumeDetection(None, "log_missing")

    records = _read_jsonl(path)
    if not records:
        return ResumeDetection(None, "log_empty")

    segments = _run_segments(records)
    if not segments:
        return ResumeDetection(None, "run_config_missing")

    compatibility = {
        "n_clustering": config.n_clustering,
        "mask_ratio": config.mask_ratio,
        "fold_budget": config.fold_budget,
        "max_depth": config.max_depth,
        "beam_width": config.beam_width,
        "max_input_depth": config.max_input_depth,
        "random_seed": config.random_seed,
    }
    candidates: list[ResumeDetection] = []

    for segment in segments:
        if any(record.get("event") == "search_complete" for record in segment):
            continue
        run_config = segment[0]
        search = run_config.get("search", {})
        incompatible = False
        for key, value in compatibility.items():
            observed = search.get(key, value)
            if observed != value:
                incompatible = True
                break
        if incompatible:
            continue
        if run_config.get("msa_depth") != msa_depth:
            continue
        if bool(run_config.get("explain")) != explain:
            continue

        requests: list[dict[str, Any]] = []
        responses: dict[int, dict[str, Any]] = {}
        evaluations: dict[int, list[dict[str, Any]]] = {}
        for record in segment[1:]:
            event = record.get("event")
            if event == "llm_request" and record.get("attempt") == 1:
                requests.append(record)
            elif event == "llm_response" and record.get("validated"):
                responses[int(record["iteration"])] = record
            elif event == "evaluation":
                evaluations.setdefault(int(record["iteration"]), []).append(record)

        root = SearchNode(
            option=MSAOption(
                row_indices=tuple(range(msa_depth)),
                masked_columns=(),
                option_id="root",
            ),
            depth=0,
            score=0.0,
        )
        queue: list[tuple[int, float, int, SearchNode]] = [_queue_item(root, 0)]
        history: list[HistoryEntry] = []
        best_option: MSAOption | None = None
        best_score: float | None = None
        evaluation_id = 0
        iteration = 0
        sequence = 0
        pending_iteration: PendingIteration | None = None

        for request in requests:
            request_iteration = int(request["iteration"])
            response = responses.get(request_iteration)
            if response is None:
                break

            parent = _pop_matching_parent(queue, request)
            proposed = tuple(
                _option_from_payload(option)
                for option in response["response"]["options"]
            )
            completed = evaluations.get(request_iteration, [])

            for record in completed:
                option = _option_from_payload(
                    record,
                    option_id=record.get("option_id", ""),
                    parent_id=record.get("parent_id", ""),
                )
                entry = HistoryEntry(
                    iteration=request_iteration,
                    evaluation_id=int(record["evaluation_id"]),
                    option=option,
                    score=record.get("score"),
                    status=str(record.get("status", "ok")),
                    error=record.get("error"),
                )
                history.append(entry)
                evaluation_id = max(evaluation_id, entry.evaluation_id)
                if entry.status == "ok" and entry.score is not None:
                    child = SearchNode(
                        option=option,
                        depth=parent.depth + 1,
                        score=float(entry.score),
                    )
                    sequence += 1
                    heapq.heappush(queue, _queue_item(child, sequence))
                    if best_score is None or float(entry.score) > best_score:
                        best_score = float(entry.score)
                        best_option = option

            if len(completed) < len(proposed):
                pending_iteration = PendingIteration(
                    iteration=request_iteration,
                    parent=parent,
                    proposed=proposed,
                    completed_count=len(completed),
                )
                iteration = request_iteration
                break

            _trim_queue(queue, config.beam_width)
            iteration = request_iteration

        if history:
            reason = "resume_available"
        elif requests:
            reason = "resume_available_no_completed_folds"
        else:
            reason = "run_started_without_requests"
        candidates.append(
            ResumeDetection(
                SearchResumeState(
                    history=tuple(history),
                    best_option=best_option,
                    best_score=best_score,
                    evaluation_id=evaluation_id,
                    iteration=iteration,
                    sequence=sequence,
                    queue=tuple(queue),
                    pending_iteration=pending_iteration,
                ),
                reason,
            )
        )

    if not candidates:
        return ResumeDetection(None, "no_compatible_incomplete_run")
    candidates.sort(
        key=lambda item: (
            item.state.evaluation_id if item.state is not None else -1,
            item.state.iteration if item.state is not None else -1,
        )
    )
    return candidates[-1]
