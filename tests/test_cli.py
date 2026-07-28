import argparse

import pytest

from msa_evolver.cli import _build_chat_client, _validate_base_url, build_parser


def test_validate_base_url_rejects_host_root(capsys):
    parser = argparse.ArgumentParser(prog="msa-evolver-test")
    args = argparse.Namespace(base_url="https://api.example.invalid")

    with pytest.raises(SystemExit):
        _validate_base_url(args, parser)

    assert "must include an API path" in capsys.readouterr().err


def test_validate_base_url_accepts_api_path():
    parser = argparse.ArgumentParser(prog="msa-evolver-test")

    _validate_base_url(
        argparse.Namespace(base_url="https://api.example.invalid/v1"),
        parser,
    )
    _validate_base_url(
        argparse.Namespace(
            base_url="https://api.example.invalid/v1/chat/completions"
        ),
        parser,
    )

def test_parser_accepts_explain_flag():
    args = build_parser().parse_args(
        [
            "--input-path",
            "input.a3m",
            "--af3-path",
            "baseline.pdb",
            "--output-dir",
            "out",
            "--explain",
        ]
    )

    assert args.explain is True

def test_parser_accepts_target_name_override():
    args = build_parser().parse_args(
        [
            "--input-path",
            "target/init_searched_msa.a3m",
            "--af3-path",
            "target/af3_default_struct.pdb",
            "--output-dir",
            "out",
            "--target-name",
            "mdfA",
        ]
    )

    assert args.target_name == "mdfA"

def test_parser_accepts_llm_backend_codex():
    args = build_parser().parse_args(
        [
            "--input-path",
            "input.a3m",
            "--af3-path",
            "baseline.pdb",
            "--output-dir",
            "out",
            "--llm-backend",
            "codex",
        ]
    )

    assert args.llm_backend == "codex"


def test_build_chat_client_uses_codex_without_api_key():
    parser = build_parser()
    args = parser.parse_args(
        [
            "--input-path",
            "input.a3m",
            "--af3-path",
            "baseline.pdb",
            "--output-dir",
            "out",
        ]
    )
    args.api_key = None

    client, api_key = _build_chat_client(args, parser)

    assert client.__class__.__name__ == "CodexCLIClient"
    assert api_key is None

