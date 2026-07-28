import json

from msa_evolver.config import SearchConfig
from msa_evolver.event_log import MarkdownLLMCallLogSink, TimingJsonSink
from msa_evolver.models import Evaluation
from msa_evolver.proposal import LLMOptionGenerator
from msa_evolver.search import BeamSearch


class HistoryAwareClient:
    def __init__(self):
        self.payloads = []

    def complete(self, messages):
        payload = json.loads(messages[1]["content"])
        self.payloads.append(payload)
        rows = payload["current_state"]["row_indices"]
        counts = payload["constraints"]["row_counts_per_option"]
        length = payload["msa"]["aligned_length"]
        mask_count = payload["constraints"]["mask_count_per_option"]
        shift = payload["iteration"] % len(rows)
        ordered = rows[shift:] + rows[:shift]

        options = []
        offset = 0
        for index, count in enumerate(counts):
            masks = [
                (payload["iteration"] + index + step) % length
                for step in range(mask_count)
            ]
            options.append(
                {
                    "row_indices": ordered[offset:offset + count],
                    "masked_columns": masks,
                }
            )
            offset += count
        return json.dumps({"options": options})


class MemoryEvents:
    def __init__(self):
        self.records = []

    def write(self, event, **payload):
        self.records.append({"event": event, **payload})


class ScoreEvaluator:
    def __call__(self, option, evaluation_id):
        return Evaluation(score=float(sum(option.row_indices) + evaluation_id))


def test_every_iteration_receives_all_prior_compact_history(tmp_path):
    client = HistoryAwareClient()
    events = MemoryEvents()
    timing_path = tmp_path / "timing_metrics.json"
    llm_call_log_path = tmp_path / "llm_calls.log"
    timing_sink = TimingJsonSink(timing_path)
    llm_call_log_sink = MarkdownLLMCallLogSink(llm_call_log_path)
    generator = LLMOptionGenerator(
        client,
        event_sink=events,
        timing_sink=timing_sink,
        llm_call_log_sink=llm_call_log_sink,
    )
    result = BeamSearch(
        generator,
        ScoreEvaluator(),
        SearchConfig(
            n_clustering=3,
            mask_ratio=0.4,
            fold_budget=9,
            max_depth=3,
            min_sub_msa_depth=1,
            beam_width=3,
        ),
        event_sink=events,
        timing_sink=timing_sink,
    ).run(msa_depth=12, msa_length=10)

    assert len(result.history) == 9
    assert len(client.payloads) == 3
    assert [len(payload["history"]) for payload in client.payloads] == [0, 3, 6]
    second_history = client.payloads[1]["history"]
    second_visible = set(client.payloads[1]["current_state"]["row_indices"])
    assert second_history[0]["row_indices"] == [
        row for row in result.history[0].option.row_indices
        if row in second_visible
    ]
    assert second_history[0]["row_count"] == len(result.history[0].option.row_indices)
    assert second_history[0]["visible_row_count"] == len(second_history[0]["row_indices"])
    assert second_history[0]["masked_columns"] == list(
        result.history[0].option.masked_columns
    )
    assert second_history[0]["score"] == result.history[0].score

    valid_responses = [
        record for record in events.records
        if record["event"] == "llm_response" and record["validated"]
    ]
    assert len(valid_responses) == 3
    for record in valid_responses:
        assert record["checks"]["option_count"] == 3
        assert record["checks"]["mask_counts"] == [4, 4, 4]
        assert record["checks"]["mask_ratios"] == [0.4, 0.4, 0.4]
        assert record["checks"]["rows_partition_current_state"] is True
        assert record["duration_seconds"] >= 0

    evaluation_events = [
        record for record in events.records
        if record["event"] == "evaluation"
    ]
    assert len(evaluation_events) == 9
    assert all(record["duration_seconds"] >= 0 for record in evaluation_events)

    timing = json.loads(timing_path.read_text())
    assert timing["summary"]["llm_calls"] == 3
    assert timing["summary"]["folding_calls"] == 9
    assert len(timing["llm_calls"]) == 3
    assert len(timing["folding_calls"]) == 9
    assert timing["llm_calls"][0]["status"] == "ok"
    assert "assistant_output" not in timing["llm_calls"][0]
    assert timing["folding_calls"][0]["option_id"] == "iter_1_option_1"

    llm_log = llm_call_log_path.read_text()
    assert "## Round 1 Attempt 1" in llm_log
    assert "## Round 2 Attempt 1" in llm_log
    assert "### Activity Summary" in llm_log
    assert "### Assistant Output" in llm_log
    assert '"options"' in llm_log
