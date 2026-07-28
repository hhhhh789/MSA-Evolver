"""Run MSA-Evolver over an input-root with one concurrent worker per GPU."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from queue import Queue
from typing import Any, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent

@dataclass(frozen=True)
class TargetJob:
    target_name: str
    a3m_path: Path
    pdb_path: Path
    output_dir: Path
    target_dir: Path
    batch_log: Path
    llm_log: Path
    timing_json: Path
    llm_call_log: Path
    llm_debug_dir: Path


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()




def default_run_name() -> str:
    return datetime.now(timezone.utc).strftime("batch_run_%Y%m%dT%H%M%SZ")


def batch_run_dir(output_root: Path, run_name: str) -> Path:
    return output_root / run_name

def parse_gpus(value: str) -> list[str]:
    gpus = [item.strip() for item in value.split(",") if item.strip()]
    if not gpus:
        raise ValueError("--gpus must contain at least one GPU id")
    return gpus


def input_msa_dir(input_root: Path, msa_dir_name: str) -> Path:
    candidate = input_root / msa_dir_name
    return candidate if candidate.is_dir() else input_root


def pdb_root_dir(input_root: Path, pdb_dir_name: str) -> Path:
    candidate = input_root / pdb_dir_name
    return candidate if candidate.is_dir() else input_root


def resolve_pdb_path(
    target_name: str,
    target_dir: Path | None,
    pdb_root: Path,
    *,
    af3_pdb_name: str,
    pdb_choice: str,
) -> Path | None:
    candidates: list[Path] = []
    if target_dir is not None:
        candidates.extend([
            target_dir / af3_pdb_name,
            target_dir / f"{target_name}.pdb",
            target_dir / f"{target_name}.i.pdb",
            target_dir / f"{target_name}.o.pdb",
            target_dir / "af3" / f"{target_name}.pdb",
        ])

    candidates.append(pdb_root / target_name / "af3" / f"{target_name}.pdb")
    candidates.append(pdb_root / f"{target_name}.pdb")
    if pdb_choice == "i":
        candidates.append(pdb_root / f"{target_name}.i.pdb")
    elif pdb_choice == "o":
        candidates.append(pdb_root / f"{target_name}.o.pdb")
    elif pdb_choice == "auto":
        if target_name.endswith("_in"):
            candidates.extend([
                pdb_root / f"{target_name}.i.pdb",
                pdb_root / f"{target_name}.o.pdb",
            ])
        elif target_name.endswith("_out"):
            candidates.extend([
                pdb_root / f"{target_name}.o.pdb",
                pdb_root / f"{target_name}.i.pdb",
            ])
        candidates.extend([
            pdb_root / f"{target_name}.i.pdb",
            pdb_root / f"{target_name}.o.pdb",
        ])
    elif pdb_choice != "exact":
        raise ValueError(f"unsupported pdb_choice: {pdb_choice}")

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file():
            return candidate
    return None


def discover_targets(args: argparse.Namespace) -> tuple[list[TargetJob], list[dict[str, Any]]]:
    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = batch_run_dir(output_root, args.run_name)
    run_dir.mkdir(parents=True, exist_ok=True)

    msa_dir = input_msa_dir(input_root, args.msa_dir_name)
    pdb_root = Path(args.pdb_root).resolve() if args.pdb_root else pdb_root_dir(
        input_root,
        args.pdb_dir_name,
    )

    discovered: list[tuple[str, Path, Path | None]] = []
    flat_a3ms = sorted(msa_dir.glob("*.a3m"))
    if flat_a3ms:
        discovered.extend((path.stem, path, None) for path in flat_a3ms)
    else:
        for target_dir in sorted(path for path in input_root.iterdir() if path.is_dir()):
            a3m_path = target_dir / args.input_a3m_name
            if a3m_path.is_file():
                discovered.append((target_dir.name, a3m_path, target_dir))

    skipped: list[dict[str, Any]] = []
    if args.single_target:
        allowed = set(args.single_target)
        discovered = [item for item in discovered if item[0] in allowed]

    selected = discovered[args.start:args.end]
    jobs: list[TargetJob] = []

    for target_name, a3m_path, target_input_dir in selected:
        pdb_path = resolve_pdb_path(
            target_name,
            target_input_dir,
            pdb_root,
            af3_pdb_name=args.af3_pdb_name,
            pdb_choice=args.pdb_choice,
        )
        target_output_dir = run_dir / target_name
        if pdb_path is None:
            skipped.append({
                "target": target_name,
                "reason": "pdb_not_found",
                "a3m_path": str(a3m_path),
            })
            continue
        if not args.force and is_complete(target_output_dir, args.fold_budget):
            skipped.append({
                "target": target_name,
                "reason": "already_complete",
                "target_dir": str(target_output_dir),
            })
            continue

        jobs.append(TargetJob(
            target_name=target_name,
            a3m_path=a3m_path,
            pdb_path=pdb_path,
            output_dir=run_dir,
            target_dir=target_output_dir,
            batch_log=target_output_dir / "batch_runner.log",
            llm_log=target_output_dir / "llm_iterations.jsonl",
            timing_json=target_output_dir / "timing_metrics.json",
            llm_call_log=target_output_dir / "llm_calls.log",
            llm_debug_dir=target_output_dir / "llm_debug",
        ))

    return jobs, skipped


def is_complete(target_dir: Path, fold_budget: int) -> bool:
    if not target_dir.is_dir():
        return False
    expected = fold_budget + 1
    a3m_count = len(list(target_dir.glob("*.a3m")))
    pdb_count = len(list(target_dir.glob("*.pdb")))
    return a3m_count >= expected and pdb_count >= expected


def build_command(args: argparse.Namespace, job: TargetJob) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "msa_evolver",
        "--input-path",
        str(job.a3m_path),
        "--af3-path",
        str(job.pdb_path),
        "--output-dir",
        str(job.output_dir),
        "--target-name",
        job.target_name,
        "--fold-budget",
        str(args.fold_budget),
        "--n-clustering",
        str(args.n_clustering),
        "--mask-ratio",
        str(args.mask_ratio),
        "--max-depth",
        str(args.max_depth),
        "--beam-width",
        str(args.beam_width),
        "--max-input-depth",
        str(args.max_input_depth),
        "--min-sub-msa-depth",
        str(args.min_sub_msa_depth),
        "--folding-seed",
        str(args.folding_seed),
        "--llm-log",
        str(job.llm_log),
        "--timing-json",
        str(job.timing_json),
        "--llm-call-log",
        str(job.llm_call_log),
        "--llm-debug-dir",
        str(job.llm_debug_dir),
    ]
    if args.max_msa_depth is not None:
        cmd.extend(["--max-msa-depth", str(args.max_msa_depth)])
    if args.validation_retries is not None:
        cmd.extend(["--validation-retries", str(args.validation_retries)])
    if args.transport_retries is not None:
        cmd.extend(["--transport-retries", str(args.transport_retries)])
    if args.timeout_seconds is not None:
        cmd.extend(["--timeout-seconds", str(args.timeout_seconds)])
    if args.temperature is not None:
        cmd.extend(["--temperature", str(args.temperature)])
    if args.llm_backend is not None:
        cmd.extend(["--llm-backend", args.llm_backend])
    if args.model is not None:
        cmd.extend(["--model", args.model])
    if args.base_url is not None:
        cmd.extend(["--base-url", args.base_url])
    if args.codex_model is not None:
        cmd.extend(["--codex-model", args.codex_model])
    if args.codex_reasoning_effort is not None:
        cmd.extend(["--codex-reasoning-effort", args.codex_reasoning_effort])
    if args.codex_sandbox is not None:
        cmd.extend(["--codex-sandbox", args.codex_sandbox])
    if args.codex_bin is not None:
        cmd.extend(["--codex-bin", args.codex_bin])
    if args.protenix_bin is not None:
        cmd.extend(["--protenix-bin", args.protenix_bin])
    if args.protenix_checkpoint_path is not None:
        cmd.extend(["--protenix-checkpoint-path", args.protenix_checkpoint_path])
    if args.protenix_root_dir is not None:
        cmd.extend(["--protenix-root-dir", args.protenix_root_dir])
    if args.resume:
        cmd.append("--resume")
    else:
        cmd.append("--no-resume")
    if args.explain:
        cmd.append("--explain")
    return cmd


class BatchSummary:
    def __init__(self, path: Path, args: argparse.Namespace, gpus: Sequence[str]) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        now = utc_now_iso()
        self._data: dict[str, Any] = {
            "schema_version": 1,
            "started_at": now,
            "updated_at": now,
            "input_root": str(Path(args.input_root).resolve()),
            "output_dir": str(Path(args.output_dir).resolve()),
            "run_name": args.run_name,
            "run_dir": str(path.parent.resolve()),
            "fold_budget": args.fold_budget,
            "gpus": list(gpus),
            "summary": {"queued": 0, "running": 0, "succeeded": 0, "failed": 0, "skipped": 0},
            "targets": {},
            "skipped": [],
        }
        self.flush()

    def set_jobs(self, jobs: Sequence[TargetJob], skipped: Sequence[dict[str, Any]]) -> None:
        with self._lock:
            self._data["summary"]["queued"] = len(jobs)
            self._data["summary"]["skipped"] = len(skipped)
            self._data["skipped"] = list(skipped)
            for job in jobs:
                self._data["targets"][job.target_name] = {
                    "status": "queued",
                    "a3m_path": str(job.a3m_path),
                    "pdb_path": str(job.pdb_path),
                    "target_dir": str(job.target_dir),
                    "batch_log": str(job.batch_log),
                    "llm_log": str(job.llm_log),
                    "timing_json": str(job.timing_json),
                    "llm_call_log": str(job.llm_call_log),
                    "llm_debug_dir": str(job.llm_debug_dir),
                }
            self._flush_locked()

    def mark_running(self, job: TargetJob, gpu: str, cmd: Sequence[str]) -> str:
        started_at = utc_now_iso()
        with self._lock:
            record = self._data["targets"][job.target_name]
            record.update({
                "status": "running",
                "gpu": gpu,
                "started_at": started_at,
                "cmd": list(cmd),
            })
            self._recompute_summary_locked()
            self._flush_locked()
        return started_at

    def mark_done(
        self,
        job: TargetJob,
        *,
        status: str,
        started_at: str,
        started: float,
        returncode: int | None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            record = self._data["targets"][job.target_name]
            record.update({
                "status": status,
                "started_at": started_at,
                "ended_at": utc_now_iso(),
                "duration_seconds": round(time.perf_counter() - started, 6),
                "returncode": returncode,
            })
            if error:
                record["error"] = error
            self._recompute_summary_locked()
            self._flush_locked()

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def _recompute_summary_locked(self) -> None:
        statuses = [record["status"] for record in self._data["targets"].values()]
        self._data["summary"].update({
            "queued": statuses.count("queued"),
            "running": statuses.count("running"),
            "succeeded": statuses.count("succeeded"),
            "failed": statuses.count("failed"),
            "skipped": len(self._data["skipped"]),
        })

    def _flush_locked(self) -> None:
        self._data["updated_at"] = utc_now_iso()
        tmp_path = self.path.with_name(self.path.name + ".tmp")
        tmp_path.write_text(json.dumps(self._data, indent=2, ensure_ascii=True) + "\n")
        tmp_path.replace(self.path)


def run_job(args: argparse.Namespace, job: TargetJob, gpu: str, summary: BatchSummary) -> tuple[str, str, int | str]:
    job.target_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_command(args, job)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    started = time.perf_counter()
    started_at = summary.mark_running(job, gpu, cmd)
    max_attempts = args.max_retries + 1

    try:
        with job.batch_log.open("w", encoding="utf-8") as handle:
            handle.write(f"started_at={started_at}\n")
            handle.write(f"gpu={gpu}\n")
            handle.write("cmd=" + " ".join(cmd) + "\n")
            handle.write(f"max_attempts={max_attempts}\n\n")
            handle.flush()
            result = None
            for attempt in range(1, max_attempts + 1):
                handle.write(
                    f"[attempt {attempt}/{max_attempts}] started_at={utc_now_iso()}\n"
                )
                handle.flush()
                result = subprocess.run(
                    cmd,
                    cwd=str(SCRIPT_DIR),
                    env=env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                handle.write(
                    f"[attempt {attempt}/{max_attempts}] returncode={result.returncode}\n\n"
                )
                handle.flush()
                if result.returncode == 0:
                    summary.mark_done(
                        job,
                        status="succeeded",
                        started_at=started_at,
                        started=started,
                        returncode=0,
                    )
                    return job.target_name, gpu, 0
                if attempt < max_attempts:
                    time.sleep(args.retry_delay_seconds)
        assert result is not None
        summary.mark_done(
            job,
            status="failed",
            started_at=started_at,
            started=started,
            returncode=result.returncode,
            error=f"failed after {max_attempts} attempts",
        )
        return job.target_name, gpu, result.returncode
    except Exception as exc:
        summary.mark_done(
            job,
            status="failed",
            started_at=started_at,
            started=started,
            returncode=None,
            error=f"{type(exc).__name__}: {exc}",
        )
        return job.target_name, gpu, f"{type(exc).__name__}: {exc}"


def worker(args: argparse.Namespace, gpu: str, queue: Queue, results: Queue, summary: BatchSummary) -> None:
    while True:
        job = queue.get()
        if job is None:
            queue.task_done()
            return
        try:
            results.put(run_job(args, job, gpu, summary))
        finally:
            queue.task_done()


def run_batch(args: argparse.Namespace) -> int:
    gpus = parse_gpus(args.gpus)
    jobs, skipped = discover_targets(args)
    summary = BatchSummary(batch_run_dir(Path(args.output_dir).resolve(), args.run_name) / args.batch_summary, args, gpus)
    summary.set_jobs(jobs, skipped)

    print(f"Discovered runnable targets: {len(jobs)}; skipped: {len(skipped)}", flush=True)
    print(f"Batch summary: {summary.path}", flush=True)
    if not jobs:
        return 0

    worker_gpus = gpus[: min(len(gpus), len(jobs))]
    queue: Queue = Queue()
    results: Queue = Queue()
    threads = []
    for gpu in worker_gpus:
        thread = threading.Thread(
            target=worker,
            args=(args, gpu, queue, results, summary),
            daemon=True,
        )
        thread.start()
        threads.append(thread)

    for job in jobs:
        queue.put(job)
    for _ in threads:
        queue.put(None)

    failures = 0
    completed = 0
    while completed < len(jobs):
        target_name, gpu, result = results.get()
        completed += 1
        if result == 0:
            print(f"[{completed}/{len(jobs)}][OK][GPU {gpu}] {target_name}", flush=True)
        else:
            failures += 1
            print(f"[{completed}/{len(jobs)}][FAILED][GPU {gpu}] {target_name}: {result}", flush=True)

    queue.join()
    for thread in threads:
        thread.join()
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run MSA-Evolver over many targets with one process per GPU."
    )
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--pdb-root", default=None)
    parser.add_argument("--msa-dir-name", default="msa_seq")
    parser.add_argument("--pdb-dir-name", default="pdbs")
    parser.add_argument("--input-a3m-name", default="init_searched_msa.a3m")
    parser.add_argument("--af3-pdb-name", default="af3_default_struct.pdb")
    parser.add_argument(
        "--pdb-choice",
        choices=("auto", "i", "o", "exact"),
        default="auto",
        help="For flat pdbs/{target}.*.pdb layouts, choose auto/i/o/exact.",
    )
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--fold-budget", "--N", type=int, default=20)
    parser.add_argument("--n-clustering", "--n_clusters", type=int, default=3)
    parser.add_argument("--mask-ratio", "--mask_ratio", type=float, default=0.4)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--beam-width", type=int, default=3)
    parser.add_argument("--max-input-depth", type=int, default=5120)
    parser.add_argument("--min-sub-msa-depth", type=int, default=1)
    parser.add_argument("--max-msa-depth", type=int, default=None)
    parser.add_argument("--folding-seed", type=int, default=101)
    parser.add_argument("--validation-retries", type=int, default=None)
    parser.add_argument("--transport-retries", type=int, default=None)
    parser.add_argument("--timeout-seconds", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--llm-backend", choices=("auto", "openai", "codex"), default="codex")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--codex-model", default=None)
    parser.add_argument("--codex-reasoning-effort", default="low")
    parser.add_argument(
        "--codex-sandbox",
        choices=("read-only", "workspace-write", "danger-full-access"),
        default="read-only",
    )
    parser.add_argument("--codex-bin", default=None)
    parser.add_argument("--protenix-bin", default=None)
    parser.add_argument("--protenix-checkpoint-path", default=None)
    parser.add_argument("--protenix-root-dir", default=None)
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-delay-seconds", type=float, default=1.0)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--single-target", action="append", default=[])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--batch-summary", default="batch_summary.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.fold_budget <= 0:
        parser.error("--fold-budget must be greater than 0")
    if args.max_input_depth <= 0:
        parser.error("--max-input-depth must be greater than 0")
    if args.max_retries < 0:
        parser.error("--max-retries must be non-negative")
    if args.retry_delay_seconds < 0:
        parser.error("--retry-delay-seconds must be non-negative")
    if args.end is None:
        args.end = 10**9
    if args.run_name is None:
        args.run_name = default_run_name()
    return run_batch(args)


if __name__ == "__main__":
    raise SystemExit(main())
