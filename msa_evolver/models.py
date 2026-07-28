"""Data contracts shared by proposal, search, and folding layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MSAOption:
    row_indices: tuple[int, ...]
    masked_columns: tuple[int, ...]
    option_id: str = ""
    parent_id: str = ""

    def prompt_dict(self) -> dict[str, list[int]]:
        return {
            "row_indices": list(self.row_indices),
            "masked_columns": list(self.masked_columns),
        }


@dataclass(frozen=True)
class HistoryEntry:
    iteration: int
    evaluation_id: int
    option: MSAOption
    score: float | None
    status: str = "ok"
    error: str | None = None

    def prompt_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "iteration": self.iteration,
            "evaluation_id": self.evaluation_id,
            "row_indices": list(self.option.row_indices),
            "masked_columns": list(self.option.masked_columns),
            "score": self.score,
            "status": self.status,
        }
        if self.error:
            result["error"] = self.error
        return result


@dataclass(frozen=True)
class Evaluation:
    score: float
    artifacts: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchNode:
    option: MSAOption
    depth: int
    score: float


@dataclass(frozen=True)
class SearchResult:
    history: tuple[HistoryEntry, ...]
    best_option: MSAOption | None
    best_score: float | None
    iterations: int
