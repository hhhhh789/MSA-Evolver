"""Command-line entry point for LLM-guided MSA search."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Sequence
from urllib.parse import urlparse

from .config import LLMConfig, SearchConfig
from .evaluator import ProtenixEvaluator
from .event_log import JsonlEventSink, MarkdownLLMCallLogSink, TimingJsonSink
from .llm import CodexCLIClient, FallbackChatClient, OpenAICompatibleClient
from .msa import read_a3m
from .proposal import LLMOptionGenerator
from .resume import detect_resume_state
from .search import BeamSearch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run feedback-guided LLM search over compact MSA options."
    )
    parser.add_argument("--input-path", "--input_path", required=True)
    parser.add_argument("--af3-path", "--af3_path", required=True)
    parser.add_argument("--output-dir", "--output_dir", required=True)
    parser.add_argument(
        "--target-name",
        default=None,
        help="Override the target output directory and artifact filename prefix.",
    )
    parser.add_argument("--fold-budget", "--N", type=int, default=21)
    parser.add_argument(
        "--n-clustering",
        "--n_clusters",
        type=int,
        default=3,
    )
    parser.add_argument("--mask-ratio", "--mask_ratio", type=float, default=0.4)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--min-sub-msa-depth", type=int, default=1)
    parser.add_argument("--beam-width", type=int, default=3)
    parser.add_argument("--max-input-depth", type=int, default=5120)
    parser.add_argument("--max-msa-depth", type=int, default=None)
    parser.add_argument("--folding-seed", type=int, default=101)

    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--api-key-env",
        default="MSA_EVOLVER_API_KEY",
        help="Environment variable used when --api-key is omitted.",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get(
            "MSA_EVOLVER_BASE_URL",
            "https://api.openai.com/v1",
        ),
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("MSA_EVOLVER_MODEL", "gpt-5.4"),
    )
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    parser.add_argument("--transport-retries", type=int, default=2)
    parser.add_argument("--validation-retries", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--llm-log", default=None)
    parser.add_argument("--timing-json", default=None)
    parser.add_argument("--llm-call-log", default=None)
    parser.add_argument("--llm-debug-dir", default=None)
    parser.add_argument(
        "--llm-backend",
        choices=("auto", "openai", "codex"),
        default=os.environ.get("MSA_EVOLVER_LLM_BACKEND", "auto"),
        help=(
            "Choose the LLM backend: remote OpenAI-compatible HTTP, local Codex "
            "CLI, or auto fallback."
        ),
    )
    parser.add_argument(
        "--codex-model",
        default=os.environ.get("MSA_EVOLVER_CODEX_MODEL", None),
    )
    parser.add_argument(
        "--codex-reasoning-effort",
        default=os.environ.get("MSA_EVOLVER_CODEX_REASONING_EFFORT", "medium"),
    )
    parser.add_argument(
        "--codex-sandbox",
        choices=("read-only", "workspace-write", "danger-full-access"),
        default=os.environ.get("MSA_EVOLVER_CODEX_SANDBOX", "read-only"),
    )
    parser.add_argument(
        "--codex-bin",
        default=os.environ.get("MSA_EVOLVER_CODEX_BIN", "codex"),
    )
    parser.add_argument(
        "--protenix-bin",
        default=os.environ.get("PROTENIX_BIN"),
        help="Path to the Protenix executable; otherwise resolve it from PATH.",
    )
    parser.add_argument(
        "--protenix-checkpoint-path",
        default=os.environ.get("PROTENIX_CHECKPOINT_PATH"),
        help="Path to the Protenix checkpoint.",
    )
    parser.add_argument(
        "--protenix-root-dir",
        default=os.environ.get("PROTENIX_ROOT_DIR"),
        help="Protenix installation root directory.",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Ask the LLM to include a concise activity_summary in each JSON response.",
    )
    parser.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=True,
        help="Detect partial progress in the target output directory and resume it.",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Ignore any partial progress in the target output directory and start a fresh run segment.",
    )

    parser.add_argument("--masking", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--random-seed", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--metrics-path", default="", help=argparse.SUPPRESS)
    return parser


def _resolve_api_key(args: argparse.Namespace, parser: argparse.ArgumentParser) -> str:
    api_key = args.api_key or os.environ.get(args.api_key_env)
    if not api_key:
        parser.error(
            "missing API key: pass --api-key or set " + args.api_key_env
        )
    return api_key


def _optional_api_key(args: argparse.Namespace) -> str | None:
    return args.api_key or os.environ.get(args.api_key_env)


def _validate_base_url(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> None:
    parsed = urlparse(args.base_url)
    has_host_root = (
        parsed.scheme in {"http", "https"}
        and parsed.netloc
        and parsed.path in {"", "/"}
    )
    if has_host_root:
        parser.error(
            "--base-url must include an API path, usually '/v1', or the full "
            "'/chat/completions' endpoint. Got host root: "
            + args.base_url
        )


def _build_codex_client(
    args: argparse.Namespace,
    *,
    debug_dir: Path | None = None,
) -> CodexCLIClient:
    return CodexCLIClient(
        model=args.codex_model,
        reasoning_effort=args.codex_reasoning_effort,
        sandbox=args.codex_sandbox,
        binary=args.codex_bin,
        cwd=Path.cwd(),
        timeout_seconds=args.timeout_seconds,
        debug_dir=debug_dir,
    )


def _build_openai_client(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> tuple[OpenAICompatibleClient, str]:
    api_key = _resolve_api_key(args, parser)
    _validate_base_url(args, parser)
    client = OpenAICompatibleClient(
        LLMConfig(
            api_key=api_key,
            base_url=args.base_url,
            model=args.model,
            timeout_seconds=args.timeout_seconds,
            transport_retries=args.transport_retries,
            validation_retries=args.validation_retries,
            temperature=args.temperature,
        )
    )
    return client, api_key


def _build_chat_client(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    debug_dir: Path | None = None,
):
    codex_client = _build_codex_client(args, debug_dir=debug_dir)
    if args.llm_backend == "codex":
        return codex_client, None
    if args.llm_backend == "openai":
        return _build_openai_client(args, parser)

    api_key = _optional_api_key(args)
    if not api_key:
        return codex_client, None
    openai_client, resolved_api_key = _build_openai_client(args, parser)
    return FallbackChatClient(openai_client, codex_client), resolved_api_key


def run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict[str, object]:
    dataset = read_a3m(
        args.input_path,
        max_homolog_depth=args.max_msa_depth,
    )
    if args.n_clustering > dataset.depth:
        parser.error("n_clustering cannot exceed original homolog depth")

    target_name = args.target_name or Path(args.input_path).stem
    target_dir = Path(args.output_dir) / target_name
    target_dir.mkdir(parents=True, exist_ok=True)
    initial_a3m = target_dir / f"{target_name}_out_0.a3m"
    initial_pdb = target_dir / f"{target_name}_0.pdb"

    log_path = Path(args.llm_log) if args.llm_log else (
        target_dir / "llm_iterations.jsonl"
    )
    timing_path = Path(args.timing_json) if args.timing_json else (
        target_dir / "timing_metrics.json"
    )
    llm_call_log_path = Path(args.llm_call_log) if args.llm_call_log else (
        target_dir / "llm_calls.log"
    )
    llm_debug_dir = Path(args.llm_debug_dir) if args.llm_debug_dir else (
        target_dir / "llm_debug"
    )
    client, api_key = _build_chat_client(args, parser, llm_debug_dir)
    search_config = SearchConfig(
        n_clustering=args.n_clustering,
        mask_ratio=args.mask_ratio,
        fold_budget=args.fold_budget,
        max_depth=args.max_depth,
        min_sub_msa_depth=args.min_sub_msa_depth,
        beam_width=args.beam_width,
        max_input_depth=args.max_input_depth,
        random_seed=args.random_seed,
    )
    resume_detection = (
        detect_resume_state(
            log_path,
            config=search_config,
            msa_depth=dataset.depth,
            explain=args.explain,
        )
        if args.resume
        else None
    )
    resume_state = resume_detection.state if resume_detection is not None else None
    if not initial_a3m.exists():
        shutil.copyfile(args.input_path, initial_a3m)
    if not initial_pdb.exists():
        shutil.copyfile(args.af3_path, initial_pdb)

    event_sink = JsonlEventSink(log_path)
    timing_sink = TimingJsonSink(timing_path, resume=resume_state is not None)
    llm_call_log_sink = MarkdownLLMCallLogSink(
        llm_call_log_path,
        resume=resume_state is not None,
    )
    llm_model = args.model if api_key is not None else (
        args.codex_model or "codex-default"
    )
    llm_base_url = args.base_url if api_key is not None else "codex://local"
    if resume_state is None:
        event_sink.write(
            "run_config",
            mode="live",
            model=llm_model,
            base_url=llm_base_url,
            llm_backend=args.llm_backend,
            codex_model=args.codex_model,
            codex_reasoning_effort=args.codex_reasoning_effort,
            codex_sandbox=args.codex_sandbox,
            timing_json=str(timing_path),
            llm_call_log=str(llm_call_log_path),
            llm_debug_dir=str(llm_debug_dir),
            explain=args.explain,
            msa_depth=dataset.depth,
            msa_length=dataset.aligned_length,
            search={
                "n_clustering": search_config.n_clustering,
                "mask_ratio": search_config.mask_ratio,
                "fold_budget": search_config.fold_budget,
                "max_depth": search_config.max_depth,
                "beam_width": search_config.beam_width,
                "max_input_depth": search_config.max_input_depth,
                "random_seed": search_config.random_seed,
            },
        )
    else:
        event_sink.write(
            "resume_detected",
            reason=resume_detection.reason,
            evaluation_id=resume_state.evaluation_id,
            completed_iterations=resume_state.iteration,
            pending_iteration=(
                resume_state.pending_iteration.iteration
                if resume_state.pending_iteration is not None
                else None
            ),
            queue_size=len(resume_state.queue),
            explain=args.explain,
        )
    generator = LLMOptionGenerator(
        client,
        validation_retries=args.validation_retries,
        event_sink=event_sink,
        timing_sink=timing_sink,
        llm_call_log_sink=llm_call_log_sink,
    )
    evaluator = ProtenixEvaluator(
        dataset,
        args.af3_path,
        str(target_dir),
        target_name,
        folding_seed=args.folding_seed,
        protenix_bin=args.protenix_bin,
        protenix_checkpoint_path=args.protenix_checkpoint_path,
        protenix_root_dir=args.protenix_root_dir,
    )
    result = BeamSearch(
        generator,
        evaluator,
        search_config,
        event_sink=event_sink,
        timing_sink=timing_sink,
        explain=args.explain,
    ).run(
        msa_depth=dataset.depth,
        msa_length=dataset.aligned_length,
        resume_state=resume_state,
    )

    summary: dict[str, object] = {
        "target": target_name,
        "iterations": result.iterations,
        "evaluations": len(result.history),
        "best_score": result.best_score,
        "best_option": (
            result.best_option.prompt_dict()
            if result.best_option is not None
            else None
        ),
        "llm_log": str(log_path),
        "timing_json": str(timing_path),
        "llm_call_log": str(llm_call_log_path),
        "llm_debug_dir": str(llm_debug_dir),
        "llm_backend": args.llm_backend,
        "codex_model": args.codex_model,
        "resumed": resume_state is not None,
        "resume_reason": (
            resume_detection.reason if resume_detection is not None else None
        ),
        "explain": args.explain,
    }
    if args.metrics_path:
        metrics_path = Path(args.metrics_path)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(summary, ensure_ascii=True) + "\n")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_input_depth <= 0:
        parser.error("--max-input-depth must be greater than 0")
    summary = run(args, parser)
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
