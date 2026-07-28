from pathlib import Path

import batch_msa_evolver_gpu as batch
from batch_msa_evolver_gpu import BatchSummary, build_command, build_parser, discover_targets, run_job


def parse_args(tmp_path, input_root, *extra):
    args = build_parser().parse_args([
        "--input-root",
        str(input_root),
        "--output-dir",
        str(tmp_path / "out"),
        "--run-name",
        "batch_test_run",
        *extra,
    ])
    if args.end is None:
        args.end = 10**9
    return args


def test_flat_tp16_layout_discovers_targets_and_auto_pdb_choice(tmp_path):
    input_root = tmp_path / "tp16"
    msa_dir = input_root / "msa_seq"
    pdb_dir = input_root / "pdbs"
    msa_dir.mkdir(parents=True)
    pdb_dir.mkdir()
    (msa_dir / "AAC3_in.a3m").write_text(">q\nAAAA\n")
    (msa_dir / "MFSD2A_out.a3m").write_text(">q\nAAAA\n")
    (pdb_dir / "AAC3_in.i.pdb").write_text("END\n")
    (pdb_dir / "AAC3_in.o.pdb").write_text("END\n")
    (pdb_dir / "MFSD2A_out.i.pdb").write_text("END\n")
    (pdb_dir / "MFSD2A_out.o.pdb").write_text("END\n")

    jobs, skipped = discover_targets(parse_args(tmp_path, input_root))

    assert skipped == []
    by_name = {job.target_name: job for job in jobs}
    assert by_name["AAC3_in"].pdb_path == pdb_dir / "AAC3_in.i.pdb"
    assert by_name["MFSD2A_out"].pdb_path == pdb_dir / "MFSD2A_out.o.pdb"
    assert by_name["AAC3_in"].target_dir == tmp_path / "out" / "batch_test_run" / "AAC3_in"


def test_directory_layout_discovers_target_name_from_parent(tmp_path):
    input_root = tmp_path / "inputs"
    target_dir = input_root / "mdfA"
    target_dir.mkdir(parents=True)
    (target_dir / "init_searched_msa.a3m").write_text(">q\nAAAA\n")
    (target_dir / "af3_default_struct.pdb").write_text("END\n")

    jobs, skipped = discover_targets(parse_args(tmp_path, input_root))

    assert skipped == []
    assert len(jobs) == 1
    assert jobs[0].target_name == "mdfA"
    assert jobs[0].a3m_path == target_dir / "init_searched_msa.a3m"
    assert jobs[0].pdb_path == target_dir / "af3_default_struct.pdb"
    assert jobs[0].target_dir == tmp_path / "out" / "batch_test_run" / "mdfA"


def test_build_command_sets_target_name_budget_logs_and_resume(tmp_path):
    input_root = tmp_path / "tp16"
    msa_dir = input_root / "msa_seq"
    pdb_dir = input_root / "pdbs"
    msa_dir.mkdir(parents=True)
    pdb_dir.mkdir()
    (msa_dir / "mdfA.a3m").write_text(">q\nAAAA\n")
    (pdb_dir / "mdfA.i.pdb").write_text("END\n")
    args = parse_args(
        tmp_path,
        input_root,
        "--fold-budget",
        "20",
        "--max-input-depth",
        "5120",
        "--explain",
        "--llm-backend",
        "codex",
    )
    jobs, skipped = discover_targets(args)

    assert skipped == []
    cmd = build_command(args, jobs[0])

    assert "--target-name" in cmd
    assert cmd[cmd.index("--target-name") + 1] == "mdfA"
    assert cmd[cmd.index("--fold-budget") + 1] == "20"
    assert cmd[cmd.index("--max-input-depth") + 1] == "5120"
    assert cmd[cmd.index("--output-dir") + 1] == str((tmp_path / "out" / "batch_test_run").resolve())
    assert cmd[cmd.index("--llm-log") + 1].endswith("batch_test_run/mdfA/llm_iterations.jsonl")
    assert cmd[cmd.index("--timing-json") + 1].endswith("batch_test_run/mdfA/timing_metrics.json")
    assert cmd[cmd.index("--llm-call-log") + 1].endswith("batch_test_run/mdfA/llm_calls.log")
    assert "--llm-backend" in cmd
    assert cmd[cmd.index("--llm-backend") + 1] == "codex"
    assert "--resume" in cmd
    assert "--explain" in cmd

def test_run_job_retries_and_succeeds(tmp_path, monkeypatch):
    input_root = tmp_path / "tp16"
    msa_dir = input_root / "msa_seq"
    pdb_dir = input_root / "pdbs"
    msa_dir.mkdir(parents=True)
    pdb_dir.mkdir()
    (msa_dir / "mdfA.a3m").write_text(">q\nAAAA\n")
    (pdb_dir / "mdfA.i.pdb").write_text("END\n")
    args = parse_args(tmp_path, input_root, "--max-retries", "1")
    jobs, skipped = discover_targets(args)

    assert skipped == []
    summary = BatchSummary((tmp_path / "out" / "batch_test_run" / "batch_summary.json"), args, ["0"])
    summary.set_jobs(jobs, skipped)

    attempts = {"count": 0}

    class Result:
        def __init__(self, returncode):
            self.returncode = returncode

    def fake_run(cmd, cwd, env, stdout, stderr, text):
        attempts["count"] += 1
        stdout.write(f"attempt={attempts['count']}\n")
        return Result(1 if attempts["count"] == 1 else 0)

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr("time.sleep", lambda _: None)

    target_name, gpu, result = run_job(args, jobs[0], "0", summary)

    assert target_name == "mdfA"
    assert gpu == "0"
    assert result == 0
    assert attempts["count"] == 2

