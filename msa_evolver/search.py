"""Feedback-guided priority-beam search from MSA-Evolver Algorithm 1."""

from __future__ import annotations

import heapq
import time
from dataclasses import replace
from typing import Protocol

from .config import SearchConfig
from .event_log import (
    EventSink,
    NullEventSink,
    NullTimingSink,
    TimingSink,
    utc_now_iso,
)
from .models import Evaluation, HistoryEntry, MSAOption, SearchNode, SearchResult
from .resume import SearchResumeState
from .proposal import ProposalRequest


class OptionGenerator(Protocol):
    def generate(self, request: ProposalRequest) -> tuple[MSAOption, ...]:
        """Generate validated child options."""


class OptionEvaluator(Protocol):
    def __call__(self, option: MSAOption, evaluation_id: int) -> Evaluation:
        """Fold one option and return its structural-diversity score."""


class BeamSearch:
    """Depth-first priority queue with score tie-breaking and bounded width."""

    def __init__(
        self,
        generator: OptionGenerator,
        evaluator: OptionEvaluator,
        config: SearchConfig,
        *,
        event_sink: EventSink | None = None,
        timing_sink: TimingSink | None = None,
        explain: bool = False,
    ) -> None:
        self._generator = generator
        self._evaluator = evaluator
        self._config = config
        self._events = event_sink or NullEventSink()
        self._timing = timing_sink or NullTimingSink()
        self._explain = explain

    def run(
        self,
        *,
        msa_depth: int,
        msa_length: int,
        resume_state: SearchResumeState | None = None,
    ) -> SearchResult:
        if msa_depth < self._config.n_clustering:
            raise ValueError(
                "initial MSA depth must be at least n_clustering"
            )
        if msa_length <= 0:
            raise ValueError("msa_length must be greater than 0")

        if resume_state is None:
            root = SearchNode(
                option=MSAOption(
                    row_indices=tuple(range(msa_depth)),
                    masked_columns=(),
                    option_id="root",
                ),
                depth=0,
                score=0.0,
            )
            queue: list[tuple[int, float, int, SearchNode]] = []
            sequence = 0
            heapq.heappush(queue, self._queue_item(root, sequence))
            history: list[HistoryEntry] = []
            best_option: MSAOption | None = None
            best_score: float | None = None
            evaluation_id = 0
            iteration = 0
            pending_iteration = None
        else:
            queue = list(resume_state.queue)
            sequence = resume_state.sequence
            history = list(resume_state.history)
            best_option = resume_state.best_option
            best_score = resume_state.best_score
            evaluation_id = resume_state.evaluation_id
            iteration = resume_state.iteration
            pending_iteration = resume_state.pending_iteration

        if pending_iteration is not None:
            evaluation_id, sequence, best_option, best_score = (
                self._evaluate_options(
                    pending_iteration.proposed[pending_iteration.completed_count :],
                    iteration=pending_iteration.iteration,
                    start_option_number=pending_iteration.completed_count + 1,
                    parent=pending_iteration.parent,
                    evaluation_id=evaluation_id,
                    queue=queue,
                    history=history,
                    sequence=sequence,
                    best_option=best_option,
                    best_score=best_score,
                )
            )
            self._trim_queue(queue)
            pending_iteration = None

        while queue and evaluation_id < self._config.fold_budget:
            _, _, _, parent = heapq.heappop(queue)
            if not self._can_expand(parent):
                continue

            iteration += 1
            request = ProposalRequest(
                iteration=iteration,
                original_msa_depth=msa_depth,
                msa_length=msa_length,
                current_option=parent.option,
                n_clustering=self._config.n_clustering,
                mask_ratio=self._config.mask_ratio,
                remaining_fold_budget=(
                    self._config.fold_budget - evaluation_id
                ),
                history=tuple(history),
                max_input_depth=self._config.max_input_depth,
                random_seed=self._config.random_seed,
                explain=self._explain,
            )
            proposed = self._generator.generate(request)
            evaluation_id, sequence, best_option, best_score = self._evaluate_options(
                proposed,
                iteration=iteration,
                start_option_number=1,
                parent=parent,
                evaluation_id=evaluation_id,
                queue=queue,
                history=history,
                sequence=sequence,
                best_option=best_option,
                best_score=best_score,
            )
            self._trim_queue(queue)

        self._events.write(
            "search_complete",
            iterations=iteration,
            evaluations=evaluation_id,
            best_score=best_score,
            best_option=(
                best_option.prompt_dict() if best_option is not None else None
            ),
        )
        return SearchResult(
            history=tuple(history),
            best_option=best_option,
            best_score=best_score,
            iterations=iteration,
        )

    def _can_expand(self, node: SearchNode) -> bool:
        if node.depth >= self._config.max_depth:
            return False
        minimum_required = (
            self._config.n_clustering
            * self._config.min_sub_msa_depth
        )
        return len(node.option.row_indices) >= minimum_required

    @staticmethod
    def _queue_item(
        node: SearchNode,
        sequence: int,
    ) -> tuple[int, float, int, SearchNode]:
        return (-node.depth, -node.score, sequence, node)

    def _trim_queue(
        self,
        queue: list[tuple[int, float, int, SearchNode]],
    ) -> None:
        if len(queue) <= self._config.beam_width:
            return
        by_depth: dict[int, list[tuple[int, float, int, SearchNode]]] = {}
        for item in queue:
            by_depth.setdefault(item[3].depth, []).append(item)
        retained: list[tuple[int, float, int, SearchNode]] = []
        for depth_items in by_depth.values():
            retained.extend(
                heapq.nsmallest(self._config.beam_width, depth_items)
            )
        queue[:] = retained
        heapq.heapify(queue)
    def _evaluate_options(
        self,
        proposed: tuple[MSAOption, ...],
        *,
        iteration: int,
        start_option_number: int,
        parent: SearchNode,
        evaluation_id: int,
        queue: list[tuple[int, float, int, SearchNode]],
        history: list[HistoryEntry],
        sequence: int,
        best_option: MSAOption | None,
        best_score: float | None,
    ) -> tuple[int, int, MSAOption | None, float | None]:
        for option_number, raw_option in enumerate(
            proposed,
            start=start_option_number,
        ):
            if evaluation_id >= self._config.fold_budget:
                break
            evaluation_id += 1
            option = replace(
                raw_option,
                option_id=f"iter_{iteration}_option_{option_number}",
                parent_id=parent.option.option_id,
            )
            fold_started_at = utc_now_iso()
            fold_started = time.perf_counter()
            try:
                evaluation = self._evaluator(option, evaluation_id)
            except Exception as exc:
                duration_seconds = round(time.perf_counter() - fold_started, 6)
                error = f"{type(exc).__name__}: {exc}"
                self._timing.write_folding_call(
                    iteration=iteration,
                    evaluation_id=evaluation_id,
                    option_id=option.option_id,
                    parent_id=option.parent_id,
                    started_at=fold_started_at,
                    ended_at=utc_now_iso(),
                    duration_seconds=duration_seconds,
                    status="fold_error",
                    error=error,
                    row_count=len(option.row_indices),
                    mask_count=len(option.masked_columns),
                )
                entry = HistoryEntry(
                    iteration=iteration,
                    evaluation_id=evaluation_id,
                    option=option,
                    score=None,
                    status="fold_error",
                    error=error,
                )
                history.append(entry)
                self._events.write(
                    "evaluation",
                    **entry.prompt_dict(),
                    option_id=option.option_id,
                    parent_id=option.parent_id,
                    duration_seconds=duration_seconds,
                )
                continue

            duration_seconds = round(time.perf_counter() - fold_started, 6)
            self._timing.write_folding_call(
                iteration=iteration,
                evaluation_id=evaluation_id,
                option_id=option.option_id,
                parent_id=option.parent_id,
                started_at=fold_started_at,
                ended_at=utc_now_iso(),
                duration_seconds=duration_seconds,
                status="ok",
                score=evaluation.score,
                row_count=len(option.row_indices),
                mask_count=len(option.masked_columns),
                artifacts=evaluation.artifacts,
            )
            entry = HistoryEntry(
                iteration=iteration,
                evaluation_id=evaluation_id,
                option=option,
                score=evaluation.score,
            )
            history.append(entry)
            self._events.write(
                "evaluation",
                **entry.prompt_dict(),
                option_id=option.option_id,
                parent_id=option.parent_id,
                duration_seconds=duration_seconds,
                artifacts=evaluation.artifacts,
            )
            child = SearchNode(
                option=option,
                depth=parent.depth + 1,
                score=evaluation.score,
            )
            sequence += 1
            heapq.heappush(queue, self._queue_item(child, sequence))

            if best_score is None or evaluation.score > best_score:
                best_score = evaluation.score
                best_option = option

        return evaluation_id, sequence, best_option, best_score

