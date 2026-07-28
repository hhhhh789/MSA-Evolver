import json

from msa_evolver.models import HistoryEntry, MSAOption
from msa_evolver.prompts import ProposalPrompt, SYSTEM_PROMPT, build_messages, build_user_prompt


def test_prompt_contains_compact_full_history_without_sequences():
    prior = HistoryEntry(
        iteration=1,
        evaluation_id=1,
        option=MSAOption(
            row_indices=(7, 2),
            masked_columns=(5, 1),
        ),
        score=2.75,
    )
    prompt = ProposalPrompt(
        iteration=2,
        msa_depth=8,
        msa_length=10,
        current_option=MSAOption(
            row_indices=(7, 2, 6, 1),
            masked_columns=(0, 3, 5, 7),
        ),
        n_options=2,
        row_counts=(2, 2),
        mask_count=4,
        mask_ratio=0.4,
        remaining_fold_budget=4,
        history=(prior,),
    )

    payload = json.loads(build_user_prompt(prompt))

    assert payload["history"] == [
        {
            "iteration": 1,
            "evaluation_id": 1,
            "row_indices": [7, 2],
            "row_count": 2,
            "visible_row_count": 2,
            "masked_columns": [5, 1],
            "score": 2.75,
            "status": "ok",
        }
    ]
    assert payload["current_state"]["row_indices"] == [7, 2, 6, 1]
    assert payload["constraints"]["mask_count_per_option"] == 4
    assert payload["row_sampling"]["max_input_depth"] == 5120
    assert payload["row_sampling"]["visible_row_count"] == 4
    assert payload["constraints"]["row_counts_per_option"] == [2, 2]
    assert payload["constraints"]["hidden_random_row_counts_per_option"] == [0, 0]
    serialized = json.dumps(payload)
    assert "ACDEFG" not in serialized
    assert "amino-acid sequences" not in build_user_prompt(prompt)


def test_history_rows_are_limited_to_visible_current_rows():
    prior = HistoryEntry(
        iteration=1,
        evaluation_id=1,
        option=MSAOption(row_indices=(0, 1, 2, 3), masked_columns=(5, 1)),
        score=2.75,
    )
    prompt = ProposalPrompt(
        iteration=2,
        msa_depth=8,
        msa_length=10,
        current_option=MSAOption(row_indices=(1, 3), masked_columns=()),
        n_options=2,
        row_counts=(1, 1),
        mask_count=4,
        mask_ratio=0.4,
        remaining_fold_budget=4,
        history=(prior,),
        full_current_row_count=8,
        hidden_row_count=6,
        hidden_row_counts=(3, 3),
        final_row_counts=(4, 4),
        max_input_depth=2,
    )

    payload = prompt.payload()

    assert payload["current_state"]["row_indices"] == [1, 3]
    assert payload["history"][0]["row_indices"] == [1, 3]
    assert payload["history"][0]["row_count"] == 4
    assert payload["history"][0]["visible_row_count"] == 2
    assert payload["row_sampling"]["hidden_row_count"] == 6


def test_system_prompt_forbids_sequence_claims_and_requires_json():
    assert "never receive amino-acid sequences" in SYSTEM_PROMPT
    assert "Return one JSON object" in SYSTEM_PROMPT
    assert "visible current_state.row_indices" in SYSTEM_PROMPT
    assert "randomly assigns hidden rows" in SYSTEM_PROMPT
    assert "fixed AF3-default baseline" in SYSTEM_PROMPT
    assert "never use experimental/reference conformations" in SYSTEM_PROMPT


def test_user_prompt_exposes_only_baseline_feedback_semantics():
    prompt = ProposalPrompt(
        iteration=1,
        msa_depth=6,
        msa_length=10,
        current_option=MSAOption(row_indices=tuple(range(6)), masked_columns=()),
        n_options=3,
        row_counts=(2, 2, 2),
        mask_count=4,
        mask_ratio=0.4,
        remaining_fold_budget=20,
        history=(),
    )

    payload = prompt.payload()
    serialized = json.dumps(payload)
    assert payload["search"]["feedback_metric"].endswith("AF3-default baseline")
    assert payload["search"]["reference_policy"] == (
        "reference conformations are unavailable to search or proposal model"
    )
    forbidden_terms = (
        "ref_conf1_struct",
        "ref_conf2_struct",
        "rmsd_ref_conf",
        "conf1",
        "conf2",
        "gt_structure",
        "gt-structure",
        "ground_truth",
    )
    for term in forbidden_terms:
        assert term not in serialized

def test_explain_prompt_adds_activity_schema_without_gt_structure_inputs():
    prompt = ProposalPrompt(
        iteration=1,
        msa_depth=6,
        msa_length=10,
        current_option=MSAOption(row_indices=tuple(range(6)), masked_columns=()),
        n_options=3,
        row_counts=(2, 2, 2),
        mask_count=4,
        mask_ratio=0.4,
        remaining_fold_budget=20,
        history=(),
        explain=True,
    )

    messages = build_messages(prompt)
    payload = json.loads(messages[1]["content"])

    assert "activity_summary" in payload["output_schema"]
    assert "Explain mode is enabled" in messages[0]["content"]
    serialized_messages = json.dumps(messages)
    for term in (
        "ref_conf1_struct",
        "ref_conf2_struct",
        "rmsd_ref_conf",
        "conf1",
        "conf2",
        "gt_structure",
        "gt-structure",
    ):
        assert term not in serialized_messages

