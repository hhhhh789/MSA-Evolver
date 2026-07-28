import json
from pathlib import Path
import subprocess
import urllib.error

import pytest

from msa_evolver.config import LLMConfig
from msa_evolver.llm import (
    CodexCLIClient,
    FallbackChatClient,
    LLMAPIError,
    OpenAICompatibleClient,
    _chat_completions_url,
    _codex_output_schema,
)


class FakeResponse:
    def __init__(
        self,
        payload=None,
        *,
        body=None,
        status=200,
        reason="OK",
        content_type="application/json",
    ):
        self.payload = payload
        self.body = body
        self.status = status
        self.reason = reason
        self.headers = {"Content-Type": content_type}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        if self.body is not None:
            return self.body.encode()
        return json.dumps(self.payload).encode()

    def close(self):
        pass


def test_openai_compatible_transport(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeResponse(
            {
                "id": "chatcmpl-test",
                "choices": [
                    {
                        "message": {
                            "content": '{"options":[]}',
                            "reasoning_content": "visible reasoning",
                        }
                    }
                ],
                "usage": {"total_tokens": 12},
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OpenAICompatibleClient(
        LLMConfig(
            api_key="secret",
            base_url="https://llm.example/v1/",
            model="gpt-5.1",
            timeout_seconds=7,
            transport_retries=0,
        )
    )

    content = client.complete([{"role": "user", "content": "{}"}])

    assert content == '{"options":[]}'
    assert captured["request"].full_url == (
        "https://llm.example/v1/chat/completions"
    )
    assert captured["request"].headers["Authorization"] == "Bearer secret"
    payload = json.loads(captured["request"].data)
    assert payload["model"] == "gpt-5.1"
    assert payload["response_format"] == {"type": "json_object"}
    assert captured["timeout"] == 7
    assert client.last_completion is not None
    assert client.last_completion.raw_response["id"] == "chatcmpl-test"
    assert client.last_completion.reasoning == {
        "reasoning_content": "visible reasoning"
    }


def test_complete_endpoint_is_not_duplicated():
    url = "https://llm.example/v1/chat/completions"
    assert _chat_completions_url(url) == url


def test_non_json_response_reports_endpoint_details(monkeypatch):
    def fake_urlopen(request, timeout):
        return FakeResponse(
            body="",
            content_type="text/html",
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OpenAICompatibleClient(
        LLMConfig(
            api_key="secret",
            base_url="https://llm.example/v1",
            model="gpt-5.1",
            transport_retries=0,
        )
    )

    with pytest.raises(LLMAPIError) as exc_info:
        client.complete([{"role": "user", "content": "{}"}])

    message = str(exc_info.value)
    assert "non-JSON response" in message
    assert "https://llm.example/v1/chat/completions" in message
    assert "content-type text/html" in message
    assert "<empty response body>" in message


def test_json_error_payload_is_reported(monkeypatch):
    def fake_urlopen(request, timeout):
        return FakeResponse(
            {
                "error": {
                    "message": "model not found",
                    "type": "invalid_request_error",
                }
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OpenAICompatibleClient(
        LLMConfig(
            api_key="secret",
            base_url="https://llm.example/v1",
            model="missing-model",
            transport_retries=0,
        )
    )

    with pytest.raises(LLMAPIError, match="model not found"):
        client.complete([{"role": "user", "content": "{}"}])

def test_codex_only_forbidden_error_explains_model_restriction(monkeypatch):
    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url,
            403,
            "Forbidden",
            {},
            FakeResponse(
                body=(
                    '{"error":{"message":"This account only allows Codex '
                    'official clients","type":"forbidden_error"}}'
                )
            ),
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OpenAICompatibleClient(
        LLMConfig(
            api_key="secret",
            base_url="https://api.example.invalid/v1",
            model="gpt-5.1",
            transport_retries=0,
        )
    )

    with pytest.raises(LLMAPIError) as exc_info:
        client.complete([{"role": "user", "content": "{}"}])

    message = str(exc_info.value)
    assert "restricted to Codex official clients" in message
    assert "standard OpenAI-compatible HTTP client" in message
    assert "model='gpt-5.1'" in message

class DummyClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = 0
        self.last_completion = None

    def complete(self, messages):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.response


def test_codex_cli_client_reads_json_output(monkeypatch, tmp_path):
    def fake_run(command, input, text, capture_output, check, timeout):
        output_path = Path(command[command.index('-o') + 1])
        schema_path = Path(command[command.index('--output-schema') + 1])
        assert schema_path.exists()
        assert '--ephemeral' in command
        assert '--sandbox' in command
        output_path.write_text('{"options": []}', encoding='utf-8')

        class Result:
            returncode = 0
            stdout = ''
            stderr = ''

        return Result()

    monkeypatch.setattr('subprocess.run', fake_run)
    client = CodexCLIClient(
        model='gpt-5.5',
        reasoning_effort='medium',
        sandbox='read-only',
        binary='codex',
        cwd=tmp_path,
        timeout_seconds=5,
    )

    content = client.complete([
        {'role': 'system', 'content': 'Return JSON.'},
        {'role': 'user', 'content': '{"constraints":{"n_options":3},"output_schema":{"options":[]}}'},
    ])

    assert content == '{"options": []}'
    assert client.last_completion is not None
    assert client.last_completion.backend == 'codex_cli'
    assert client.last_completion.raw_response['provider'] == 'codex_cli'


def test_codex_cli_timeout_writes_debug_artifacts(monkeypatch, tmp_path):
    def fake_run(command, input, text, capture_output, check, timeout):
        raise subprocess.TimeoutExpired(
            cmd=command,
            timeout=timeout,
            output="partial stdout",
            stderr="partial stderr",
        )

    monkeypatch.setattr('subprocess.run', fake_run)
    client = CodexCLIClient(
        model='gpt-5.5',
        reasoning_effort='low',
        sandbox='read-only',
        binary='codex',
        cwd=tmp_path,
        timeout_seconds=5,
        debug_dir=tmp_path / 'debug',
    )

    with pytest.raises(LLMAPIError, match='debug_dir=') as raised:
        client.complete([
            {'role': 'system', 'content': 'Return JSON.'},
            {
                'role': 'user',
                'content': (
                    '{"iteration":1,"row_sampling":{"visible_row_count":2},'
                    '"constraints":{"n_options":3,"row_counts_per_option":[1,1,0]},'
                    '"current_state":{"row_indices":[3,4]},'
                    '"output_schema":{"options":[]}}'
                ),
            },
        ])

    debug_info = raised.value.debug_info
    assert debug_info is not None
    debug_dir = Path(debug_info['debug_dir'])
    assert (debug_dir / 'metadata.json').is_file()
    assert (debug_dir / 'prompt.txt').is_file()
    assert (debug_dir / 'output_schema.json').is_file()
    assert (debug_dir / 'stdout.txt').read_text() == 'partial stdout'
    assert (debug_dir / 'stderr.txt').read_text() == 'partial stderr'
    metadata = json.loads((debug_dir / 'metadata.json').read_text())
    assert metadata['reason'] == 'timeout'
    assert metadata['prompt_summary']['iteration'] == 1
    assert client.last_debug['debug_dir'] == str(debug_dir)


def test_fallback_chat_client_switches_after_codex_only_error():
    primary = DummyClient(
        error=LLMAPIError('LLM endpoint returned HTTP 403: This account only allows Codex official clients')
    )
    fallback = DummyClient(response='{"options": []}')
    client = FallbackChatClient(primary, fallback)

    first = client.complete([{'role': 'user', 'content': '{}'}])
    second = client.complete([{'role': 'user', 'content': '{}'}])

    assert first == '{"options": []}'
    assert second == '{"options": []}'
    assert primary.calls == 1
    assert fallback.calls == 2

def test_codex_output_schema_keeps_activity_summary_on_retry_feedback():
    messages = [
        {"role": "system", "content": "Return JSON."},
        {
            "role": "user",
            "content": (
                '{"constraints":{"n_options":3},'
                '"output_schema":{"options":[],"activity_summary":{'
                '"summary":"string","selection_basis":"string",'
                '"expected_effect":"string"}}}'
            ),
        },
        {"role": "assistant", "content": '{"options": []}'},
        {
            "role": "user",
            "content": "Your previous JSON violated the contract: missing activity_summary.",
        },
    ]

    schema = _codex_output_schema(messages)

    assert "activity_summary" in schema["properties"]
    assert "activity_summary" in schema["required"]
    assert schema["properties"]["options"]["maxItems"] == 3

