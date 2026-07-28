"""Paper-aligned prompts for compact MSA option generation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Sequence

from .models import HistoryEntry, MSAOption


SYSTEM_PROMPT = """You are the policy controller for MSA-Evolver, an iterative search
over Multiple Sequence Alignment edit options for protein conformation discovery.

You never receive amino-acid sequences and must never claim to inspect residues,
motifs, conservation, or co-evolution directly. You operate only on original-MSA
row indices, aligned-column indices, and folding feedback from prior candidates.

Follow these policy goals:
1. Balance exploration and exploitation. Avoid exact options already evaluated,
   explore different index partitions and mask locations, and refine index patterns
   associated with higher AF3-default-baseline divergence scores.
2. Apply the composed action used in this implementation: row shadowing followed
   by column masking/re-masking. Row indices always refer to the original homolog
   rows. Column indices always refer to the original aligned columns.
3. Return exactly the requested number of sub-MSA options. Across the options,
   row selections must form a disjoint, exhaustive, balanced partition of the
   visible current_state.row_indices only. Hidden rows are not shown to you;
   MSA-Evolver randomly assigns hidden rows to options using the same balanced
   n_clustering proportions before folding.
4. For every option return exactly the requested number of unique masked columns.
   The order of masked_columns is your preference order and must be preserved.
5. Use historical scores as partial observations. Scores measure structural
   divergence from one fixed AF3-default baseline prediction; higher is more
   divergent. They never use experimental/reference conformations. Failed
   candidates should not be repeated.
6. Obey bounds and output schema exactly. Do not add Markdown, code fences,
   unrequested keys, or amino-acid sequence content. In default mode do not add
   explanations.
7. Never request, infer, or use reference-conformation files or reference-derived
   metrics. Those are reserved for offline evaluation after search completes.

Return one JSON object of this exact shape in default mode:
{"options":[{"row_indices":[0,1],"masked_columns":[2,5]}]}"""


EXPLAIN_SYSTEM_APPENDIX = """

Explain mode is enabled. Return one JSON object of this exact shape:
{"options":[{"row_indices":[0,1],"masked_columns":[2,5]}],"activity_summary":{"summary":"short observable description of this round","selection_basis":"short basis using only indices, constraints, and prior scores","expected_effect":"short expectation for structural-divergence exploration"}}

The activity_summary must be concise and observable, similar to an activity log.
Do not include hidden chain-of-thought, private reasoning traces, reference
conformations, experimental structures, raw sequences, or unrequested keys.
"""


@dataclass(frozen=True)
class ProposalPrompt:
    iteration: int
    msa_depth: int
    msa_length: int
    current_option: MSAOption
    n_options: int
    row_counts: tuple[int, ...]
    mask_count: int
    mask_ratio: float
    remaining_fold_budget: int
    history: Sequence[HistoryEntry]
    final_row_counts: tuple[int, ...] | None = None
    hidden_row_counts: tuple[int, ...] | None = None
    full_current_row_count: int | None = None
    hidden_row_count: int = 0
    max_input_depth: int = 5120
    explain: bool = False

    def payload(self) -> dict[str, Any]:
        output_schema: dict[str, Any] = {
            "options": [
                {
                    "row_indices": ["integer"],
                    "masked_columns": ["integer"],
                }
            ]
        }
        if self.explain:
            output_schema["activity_summary"] = {
                "summary": "string",
                "selection_basis": "string",
                "expected_effect": "string",
            }

        visible_rows = set(self.current_option.row_indices)
        final_row_counts = self.final_row_counts or self.row_counts
        hidden_row_counts = self.hidden_row_counts or tuple(0 for _ in self.row_counts)
        full_current_row_count = (
            self.full_current_row_count
            if self.full_current_row_count is not None
            else len(self.current_option.row_indices)
        )

        return {
            "task": "propose_next_msa_options",
            "coordinate_system": {
                "row_indices": "0-based indices into original homolog rows; query row excluded",
                "column_indices": "0-based aligned columns in the original MSA",
            },
            "iteration": self.iteration,
            "msa": {
                "original_homolog_depth": self.msa_depth,
                "aligned_length": self.msa_length,
            },
            "current_state": self.current_option.prompt_dict(),
            "row_sampling": {
                "max_input_depth": self.max_input_depth,
                "full_current_row_count": full_current_row_count,
                "visible_row_count": len(self.current_option.row_indices),
                "hidden_row_count": self.hidden_row_count,
                "visible_rows": (
                    "current_state.row_indices is a deterministic shuffle sample "
                    "of the current rows, capped by max_input_depth"
                ),
                "hidden_rows": (
                    "hidden rows are not shown to the LLM and are randomly "
                    "assigned locally by n_clustering proportions"
                ),
            },
            "constraints": {
                "n_options": self.n_options,
                "row_counts_per_option": list(self.row_counts),
                "final_row_counts_per_option": list(final_row_counts),
                "hidden_random_row_counts_per_option": list(hidden_row_counts),
                "rows_across_options": (
                    "disjoint exhaustive partition of visible current_state.row_indices"
                ),
                "row_completion_policy": (
                    "MSA-Evolver appends the hidden_random_row_counts_per_option "
                    "rows locally from hidden rows only; do not invent hidden row indices."
                ),
                "mask_count_per_option": self.mask_count,
                "target_mask_ratio": self.mask_ratio,
                "unique_indices": True,
                "preserve_array_order": True,
            },
            "search": {
                "objective": "maximize divergence from fixed AF3-default baseline",
                "feedback_metric": "sequence-mapped CA-RMSD to AF3-default baseline",
                "reference_policy": (
                    "reference conformations are unavailable to search or proposal model"
                ),
                "remaining_fold_budget": self.remaining_fold_budget,
            },
            "history": [
                _history_prompt_dict(item, visible_rows)
                for item in self.history
            ],
            "output_schema": output_schema,
        }


def _history_prompt_dict(item: HistoryEntry, visible_rows: set[int]) -> dict[str, Any]:
    visible_history_rows = [
        row for row in item.option.row_indices
        if row in visible_rows
    ]
    result: dict[str, Any] = {
        "iteration": item.iteration,
        "evaluation_id": item.evaluation_id,
        "row_indices": visible_history_rows,
        "row_count": len(item.option.row_indices),
        "visible_row_count": len(visible_history_rows),
        "masked_columns": list(item.option.masked_columns),
        "score": item.score,
        "status": item.status,
    }
    if item.error:
        result["error"] = item.error
    return result


def build_user_prompt(prompt: ProposalPrompt) -> str:
    return json.dumps(prompt.payload(), separators=(",", ":"), ensure_ascii=True)


def build_messages(prompt: ProposalPrompt) -> list[dict[str, str]]:
    system_prompt = SYSTEM_PROMPT
    if prompt.explain:
        system_prompt += EXPLAIN_SYSTEM_APPENDIX
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": build_user_prompt(prompt)},
    ]
