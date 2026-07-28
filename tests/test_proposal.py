import json

import pytest

from msa_evolver.config import LLMConfig
from msa_evolver.models import MSAOption
from msa_evolver.proposal import (
    LLMOptionGenerator,
    ProposalRequest,
    ResponseValidationError,
    balanced_partition_sizes,
    build_row_sampling_context,
    target_mask_count,
    validate_response,
)


class SequenceClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, messages):
        self.calls.append(messages)
        return self.responses.pop(0)


class MemoryEvents:
    def __init__(self):
        self.records = []

    def write(self, event, **payload):
        self.records.append({"event": event, **payload})


class MemoryLLMCalls:
    def __init__(self):
        self.records = []

    def write_call(self, **payload):
        self.records.append(payload)


def request(*, explain=False):
    return ProposalRequest(
        iteration=1,
        original_msa_depth=10,
        msa_length=10,
        current_option=MSAOption(tuple(range(10)), ()),
        n_clustering=3,
        mask_ratio=0.4,
        remaining_fold_budget=9,
        history=(),
        explain=explain,
    )


def valid_json():
    return json.dumps(
        {
            "options": [
                {
                    "row_indices": [9, 0, 3, 6],
                    "masked_columns": [8, 1, 4, 2],
                },
                {
                    "row_indices": [1, 4, 7],
                    "masked_columns": [0, 9, 3, 5],
                },
                {
                    "row_indices": [2, 5, 8],
                    "masked_columns": [6, 2, 7, 1],
                },
            ]
        }
    )


def valid_explain_json():
    decoded = json.loads(valid_json())
    decoded["activity_summary"] = {
        "summary": "Round 1 partitions the current rows into three balanced options.",
        "selection_basis": "Rows are spread by index order and masks cover distinct column bands.",
        "expected_effect": "The options broaden structural-divergence exploration.",
    }
    return json.dumps(decoded)


def test_balanced_counts_and_mask_rounding():
    assert balanced_partition_sizes(10, 3) == (4, 3, 3)
    assert target_mask_count(10, 0.4) == 4
    assert target_mask_count(7, 0.4) == 3


def test_valid_response_preserves_llm_order():
    options = validate_response(valid_json(), request())

    assert options[0].row_indices == (9, 0, 3, 6)
    assert options[0].masked_columns == (8, 1, 4, 2)
    assert set().union(*(set(option.row_indices) for option in options)) == set(
        range(10)
    )


def test_invalid_response_is_retried_with_validation_feedback():
    invalid = json.dumps(
        {
            "options": [
                {"row_indices": [0], "masked_columns": [1]},
            ]
        }
    )
    client = SequenceClient([invalid, valid_json()])
    events = MemoryEvents()
    generator = LLMOptionGenerator(
        client,
        validation_retries=1,
        event_sink=events,
    )

    options = generator.generate(request())

    assert len(options) == 3
    assert len(client.calls) == 2
    assert "violated the contract" in client.calls[1][-1]["content"]
    response_events = [
        record for record in events.records
        if record["event"] == "llm_response"
    ]
    assert [record["validated"] for record in response_events] == [False, True]


def test_overlap_is_rejected():
    decoded = json.loads(valid_json())
    decoded["options"][1]["row_indices"][0] = 9
    with pytest.raises(ResponseValidationError, match="overlap"):
        validate_response(json.dumps(decoded), request())


def test_hidden_rows_are_completed_from_rows_not_sent_to_llm():
    req = ProposalRequest(
        iteration=2,
        original_msa_depth=12,
        msa_length=10,
        current_option=MSAOption(tuple(range(12)), ()),
        n_clustering=3,
        mask_ratio=0.4,
        remaining_fold_budget=9,
        history=(),
        max_input_depth=6,
        random_seed=11,
    )
    context = build_row_sampling_context(req)
    visible = list(context.visible_option.row_indices)
    raw = json.dumps(
        {
            "options": [
                {"row_indices": visible[0:2], "masked_columns": [0, 1, 2, 3]},
                {"row_indices": visible[2:4], "masked_columns": [1, 2, 3, 4]},
                {"row_indices": visible[4:6], "masked_columns": [2, 3, 4, 5]},
            ]
        }
    )

    options = validate_response(raw, req)

    assert list(context.visible_row_counts) == [2, 2, 2]
    assert list(context.hidden_row_counts) == [2, 2, 2]
    assert [len(option.row_indices) for option in options] == [4, 4, 4]
    assert options[0].row_indices[:2] == tuple(visible[0:2])
    assert options[1].row_indices[:2] == tuple(visible[2:4])
    assert options[2].row_indices[:2] == tuple(visible[4:6])
    assert set().union(*(set(option.row_indices) for option in options)) == set(range(12))
    assert set(context.hidden_rows).isdisjoint(context.visible_option.row_indices)


def test_llm_cannot_select_rows_outside_visible_input():
    req = ProposalRequest(
        iteration=2,
        original_msa_depth=12,
        msa_length=10,
        current_option=MSAOption(tuple(range(12)), ()),
        n_clustering=3,
        mask_ratio=0.4,
        remaining_fold_budget=9,
        history=(),
        max_input_depth=6,
        random_seed=11,
    )
    context = build_row_sampling_context(req)
    visible = list(context.visible_option.row_indices)
    hidden = list(context.hidden_rows)
    raw = json.dumps(
        {
            "options": [
                {"row_indices": [visible[0], hidden[0]], "masked_columns": [0, 1, 2, 3]},
                {"row_indices": visible[2:4], "masked_columns": [1, 2, 3, 4]},
                {"row_indices": visible[4:6], "masked_columns": [2, 3, 4, 5]},
            ]
        }
    )

    with pytest.raises(ResponseValidationError, match="outside the LLM-visible set"):
        validate_response(raw, req)


def test_api_key_is_redacted_from_config_repr():
    config = LLMConfig(api_key="top-secret")
    assert "top-secret" not in repr(config)

def test_default_response_rejects_explain_key():
    with pytest.raises(ResponseValidationError, match="activity_summary"):
        validate_response(valid_explain_json(), request())


def test_explain_response_accepts_activity_summary_and_logs_it():
    client = SequenceClient([valid_explain_json()])
    events = MemoryEvents()
    llm_calls = MemoryLLMCalls()
    generator = LLMOptionGenerator(
        client,
        validation_retries=0,
        event_sink=events,
        llm_call_log_sink=llm_calls,
    )

    options = generator.generate(request(explain=True))

    assert len(options) == 3
    response_event = next(
        record for record in events.records
        if record["event"] == "llm_response" and record["validated"]
    )
    assert response_event["response"]["activity_summary"]["summary"].startswith(
        "Round 1"
    )
    assert response_event["activity_summary"] == (
        response_event["response"]["activity_summary"]
    )
    assert llm_calls.records[0]["activity_summary"]["selection_basis"].startswith(
        "Rows are spread"
    )
    payload = json.loads(client.calls[0][1]["content"])
    assert "activity_summary" in payload["output_schema"]

