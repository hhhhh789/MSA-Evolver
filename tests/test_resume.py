import json

from msa_evolver.config import SearchConfig
from msa_evolver.event_log import MarkdownLLMCallLogSink, TimingJsonSink
from msa_evolver.resume import detect_resume_state


def _write_jsonl(path, records):
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )


def test_detect_resume_state_restores_queue_before_failed_llm_call(tmp_path):
    log_path = tmp_path / "llm_iterations.jsonl"
    records = [
        {
            "event": "run_config",
            "explain": True,
            "msa_depth": 4,
            "search": {
                "n_clustering": 2,
                "mask_ratio": 0.5,
                "fold_budget": 4,
                "max_depth": 3,
                "beam_width": 2,
            },
        },
        {
            "event": "llm_request",
            "iteration": 1,
            "attempt": 1,
            "input": {
                "current_state": {
                    "row_indices": [0, 1, 2, 3],
                    "masked_columns": [],
                }
            },
        },
        {
            "event": "llm_response",
            "iteration": 1,
            "attempt": 1,
            "validated": True,
            "response": {
                "options": [
                    {"row_indices": [0, 1], "masked_columns": [0, 2]},
                    {"row_indices": [2, 3], "masked_columns": [1, 3]},
                ],
                "activity_summary": {
                    "summary": "round 1",
                    "selection_basis": "basis",
                    "expected_effect": "effect",
                },
            },
        },
        {
            "event": "evaluation",
            "iteration": 1,
            "evaluation_id": 1,
            "option_id": "iter_1_option_1",
            "parent_id": "root",
            "row_indices": [0, 1],
            "masked_columns": [0, 2],
            "score": 1.0,
            "status": "ok",
        },
        {
            "event": "evaluation",
            "iteration": 1,
            "evaluation_id": 2,
            "option_id": "iter_1_option_2",
            "parent_id": "root",
            "row_indices": [2, 3],
            "masked_columns": [1, 3],
            "score": 2.0,
            "status": "ok",
        },
        {
            "event": "llm_request",
            "iteration": 2,
            "attempt": 1,
            "input": {
                "current_state": {
                    "row_indices": [2, 3],
                    "masked_columns": [1, 3],
                }
            },
        },
    ]
    _write_jsonl(log_path, records)

    detection = detect_resume_state(
        log_path,
        config=SearchConfig(
            n_clustering=2,
            mask_ratio=0.5,
            fold_budget=4,
            max_depth=3,
            min_sub_msa_depth=1,
            beam_width=2,
        ),
        msa_depth=4,
        explain=True,
    )

    assert detection.reason == "resume_available"
    assert detection.state is not None
    assert detection.state.evaluation_id == 2
    assert detection.state.iteration == 1
    assert len(detection.state.history) == 2
    queued_nodes = [item[3] for item in detection.state.queue]
    assert queued_nodes[0].option.row_indices == (2, 3)
    assert queued_nodes[1].option.row_indices == (0, 1)
    assert detection.state.pending_iteration is None


def test_detect_resume_state_preserves_partial_iteration_after_validated_response(tmp_path):
    log_path = tmp_path / "llm_iterations.jsonl"
    records = [
        {
            "event": "run_config",
            "explain": True,
            "msa_depth": 4,
            "search": {
                "n_clustering": 2,
                "mask_ratio": 0.5,
                "fold_budget": 4,
                "max_depth": 3,
                "beam_width": 2,
            },
        },
        {
            "event": "llm_request",
            "iteration": 1,
            "attempt": 1,
            "input": {
                "current_state": {
                    "row_indices": [0, 1, 2, 3],
                    "masked_columns": [],
                }
            },
        },
        {
            "event": "llm_response",
            "iteration": 1,
            "attempt": 1,
            "validated": True,
            "response": {
                "options": [
                    {"row_indices": [0, 1], "masked_columns": [0, 2]},
                    {"row_indices": [2, 3], "masked_columns": [1, 3]},
                ],
                "activity_summary": {
                    "summary": "round 1",
                    "selection_basis": "basis",
                    "expected_effect": "effect",
                },
            },
        },
        {
            "event": "evaluation",
            "iteration": 1,
            "evaluation_id": 1,
            "option_id": "iter_1_option_1",
            "parent_id": "root",
            "row_indices": [0, 1],
            "masked_columns": [0, 2],
            "score": 1.0,
            "status": "ok",
        },
        {
            "event": "evaluation",
            "iteration": 1,
            "evaluation_id": 2,
            "option_id": "iter_1_option_2",
            "parent_id": "root",
            "row_indices": [2, 3],
            "masked_columns": [1, 3],
            "score": 2.0,
            "status": "ok",
        },
        {
            "event": "llm_request",
            "iteration": 2,
            "attempt": 1,
            "input": {
                "current_state": {
                    "row_indices": [2, 3],
                    "masked_columns": [1, 3],
                }
            },
        },
        {
            "event": "llm_response",
            "iteration": 2,
            "attempt": 1,
            "validated": True,
            "response": {
                "options": [
                    {"row_indices": [2], "masked_columns": [0, 1]},
                    {"row_indices": [3], "masked_columns": [2, 3]},
                ],
                "activity_summary": {
                    "summary": "round 2",
                    "selection_basis": "basis",
                    "expected_effect": "effect",
                },
            },
        },
        {
            "event": "evaluation",
            "iteration": 2,
            "evaluation_id": 3,
            "option_id": "iter_2_option_1",
            "parent_id": "iter_1_option_2",
            "row_indices": [2],
            "masked_columns": [0, 1],
            "score": 2.5,
            "status": "ok",
        },
    ]
    _write_jsonl(log_path, records)

    detection = detect_resume_state(
        log_path,
        config=SearchConfig(
            n_clustering=2,
            mask_ratio=0.5,
            fold_budget=4,
            max_depth=3,
            min_sub_msa_depth=1,
            beam_width=2,
        ),
        msa_depth=4,
        explain=True,
    )

    assert detection.state is not None
    assert detection.state.evaluation_id == 3
    assert detection.state.iteration == 2
    assert detection.state.pending_iteration is not None
    assert detection.state.pending_iteration.completed_count == 1
    assert detection.state.pending_iteration.iteration == 2
    queued_rows = [item[3].option.row_indices for item in detection.state.queue]
    assert (0, 1) in queued_rows
    assert (2,) in queued_rows


def test_resume_sinks_preserve_existing_files(tmp_path):
    timing_path = tmp_path / "timing_metrics.json"
    timing_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "started_at": "t0",
                "updated_at": "t0",
                "summary": {
                    "llm_calls": 1,
                    "llm_total_seconds": 1.0,
                    "folding_calls": 0,
                    "folding_total_seconds": 0.0,
                },
                "llm_calls": [{"duration_seconds": 1.0}],
                "folding_calls": [],
            }
        ),
        encoding="utf-8",
    )
    sink = TimingJsonSink(timing_path, resume=True)
    sink.write_llm_call(duration_seconds=2.0)
    timing = json.loads(timing_path.read_text())
    assert timing["summary"]["llm_calls"] == 2

    llm_log_path = tmp_path / "llm_calls.log"
    llm_log_path.write_text("existing\n", encoding="utf-8")
    MarkdownLLMCallLogSink(llm_log_path, resume=True)
    assert llm_log_path.read_text(encoding="utf-8") == "existing\n"

def test_detect_resume_state_prefers_most_advanced_incomplete_segment(tmp_path):
    log_path = tmp_path / "llm_iterations.jsonl"
    records = [
        {
            "event": "run_config",
            "explain": True,
            "msa_depth": 4,
            "search": {
                "n_clustering": 2,
                "mask_ratio": 0.5,
                "fold_budget": 4,
                "max_depth": 3,
                "beam_width": 2,
            },
        },
        {
            "event": "llm_request",
            "iteration": 1,
            "attempt": 1,
            "input": {"current_state": {"row_indices": [0, 1, 2, 3], "masked_columns": []}},
        },
        {
            "event": "llm_response",
            "iteration": 1,
            "attempt": 1,
            "validated": True,
            "response": {
                "options": [
                    {"row_indices": [0, 1], "masked_columns": [0, 2]},
                    {"row_indices": [2, 3], "masked_columns": [1, 3]},
                ],
                "activity_summary": {
                    "summary": "round 1",
                    "selection_basis": "basis",
                    "expected_effect": "effect",
                },
            },
        },
        {
            "event": "evaluation",
            "iteration": 1,
            "evaluation_id": 1,
            "option_id": "iter_1_option_1",
            "parent_id": "root",
            "row_indices": [0, 1],
            "masked_columns": [0, 2],
            "score": 1.0,
            "status": "ok",
        },
        {
            "event": "run_config",
            "explain": True,
            "msa_depth": 4,
            "search": {
                "n_clustering": 2,
                "mask_ratio": 0.5,
                "fold_budget": 4,
                "max_depth": 3,
                "beam_width": 2,
            },
        },
        {
            "event": "llm_request",
            "iteration": 1,
            "attempt": 1,
            "input": {"current_state": {"row_indices": [0, 1, 2, 3], "masked_columns": []}},
        },
    ]
    _write_jsonl(log_path, records)

    detection = detect_resume_state(
        log_path,
        config=SearchConfig(
            n_clustering=2,
            mask_ratio=0.5,
            fold_budget=4,
            max_depth=3,
            min_sub_msa_depth=1,
            beam_width=2,
        ),
        msa_depth=4,
        explain=True,
    )

    assert detection.state is not None
    assert detection.state.evaluation_id == 1
    assert detection.reason == "resume_available"



def test_detect_resume_state_matches_visible_subset_request_by_parent_id(tmp_path):
    log_path = tmp_path / "llm_iterations.jsonl"
    records = [
        {
            "event": "run_config",
            "explain": True,
            "msa_depth": 8,
            "search": {
                "n_clustering": 2,
                "mask_ratio": 0.5,
                "fold_budget": 4,
                "max_depth": 3,
                "beam_width": 2,
                "max_input_depth": 2,
                "random_seed": 0,
            },
        },
        {
            "event": "llm_request",
            "iteration": 1,
            "attempt": 1,
            "parent_option_id": "root",
            "input": {"current_state": {"row_indices": [0, 1], "masked_columns": []}},
        },
        {
            "event": "llm_response",
            "iteration": 1,
            "attempt": 1,
            "validated": True,
            "response": {
                "options": [
                    {"row_indices": [0, 1, 2, 3], "masked_columns": [0, 2]},
                    {"row_indices": [4, 5, 6, 7], "masked_columns": [1, 3]},
                ],
                "activity_summary": {
                    "summary": "round 1",
                    "selection_basis": "basis",
                    "expected_effect": "effect",
                },
            },
        },
        {
            "event": "evaluation",
            "iteration": 1,
            "evaluation_id": 1,
            "option_id": "iter_1_option_1",
            "parent_id": "root",
            "row_indices": [0, 1, 2, 3],
            "masked_columns": [0, 2],
            "score": 1.0,
            "status": "ok",
        },
        {
            "event": "evaluation",
            "iteration": 1,
            "evaluation_id": 2,
            "option_id": "iter_1_option_2",
            "parent_id": "root",
            "row_indices": [4, 5, 6, 7],
            "masked_columns": [1, 3],
            "score": 2.0,
            "status": "ok",
        },
        {
            "event": "llm_request",
            "iteration": 2,
            "attempt": 1,
            "parent_option_id": "iter_1_option_2",
            "input": {"current_state": {"row_indices": [4, 6], "masked_columns": [1, 3]}},
        },
        {
            "event": "llm_response",
            "iteration": 2,
            "attempt": 1,
            "validated": True,
            "response": {
                "options": [
                    {"row_indices": [4, 5], "masked_columns": [0, 1]},
                    {"row_indices": [6, 7], "masked_columns": [2, 3]},
                ],
                "activity_summary": {
                    "summary": "round 2",
                    "selection_basis": "basis",
                    "expected_effect": "effect",
                },
            },
        },
        {
            "event": "evaluation",
            "iteration": 2,
            "evaluation_id": 3,
            "option_id": "iter_2_option_1",
            "parent_id": "iter_1_option_2",
            "row_indices": [4, 5],
            "masked_columns": [0, 1],
            "score": 2.5,
            "status": "ok",
        },
    ]
    _write_jsonl(log_path, records)

    detection = detect_resume_state(
        log_path,
        config=SearchConfig(
            n_clustering=2,
            mask_ratio=0.5,
            fold_budget=4,
            max_depth=3,
            min_sub_msa_depth=1,
            beam_width=2,
            max_input_depth=2,
            random_seed=0,
        ),
        msa_depth=8,
        explain=True,
    )

    assert detection.state is not None
    assert detection.state.pending_iteration is not None
    assert detection.state.pending_iteration.parent.option.row_indices == (4, 5, 6, 7)
    assert detection.state.pending_iteration.completed_count == 1
