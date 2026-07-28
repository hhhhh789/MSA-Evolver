# MSA-Evolver release

This package provides feedback-guided search over MSA row-selection and aligned-column masking options. It includes a batch GPU launcher and a direct single-target CLI. Input data and generated results stay outside the release directory and are supplied at runtime.

## Requirements

- Protenix and its checkpoint for folding
- TMalign available on PATH
- A local codex CLI for the codex backend, an OpenAI-compatible HTTP endpoint for the openai backend, or direct use base-url and api-key



## Batch GPU Search

The batch launcher discovers all A3M files from input-root/msa_seq and matching PDB files from input-root/pdbs. It also supports a directory layout where each target directory contains init_searched_msa.a3m and af3_default_struct.pdb. Use --single-target to restrict a run.

Example:

    python batch_msa_evolver_gpu.py --input-root /path/to/input_root --output-dir /path/to/generated_results --run-name batch_2048_timeout600 --gpus 0,1 --fold-budget 20 --n-clustering 3 --mask-ratio 0.4 --max-depth 4 --beam-width 3 --max-input-depth 512 --timeout-seconds 600 --llm-backend [codex] [--codex-reasoning-effort low] --resume --max-retries 2 --retry-delay-seconds 10 --protenix-bin /path/to/protenix --protenix-checkpoint-path /path/to/protenix_checkpoint.pt --protenix-root-dir /path/to/protenix_root

The last three options are optional when Protenix is already configured through PATH, PROTENIX_BIN, PROTENIX_CHECKPOINT_PATH, and PROTENIX_ROOT_DIR. Input and output paths are supplied by the caller.

The batch launcher creates one target directory below output-dir/run-name and writes generated A3M/PDB files and runtime records there. Runtime records are intentionally outside this release package. A fixed run-name with --resume continues compatible partial target runs.

The batch wrapper forwards search, LLM, retry, resume, and Protenix options to the inner CLI. Its supported options are visible with:

    python batch_msa_evolver_gpu.py --help

## Direct Search

For one target, provide both the input MSA and AF3-default baseline explicitly:

    python -m msa_evolver --input-path /path/to/input.a3m --af3-path /path/to/af3_default_struct.pdb --output-dir /path/to/output --fold-budget 20 --n-clustering 3 --mask-ratio 0.4 --max-depth 4 --beam-width 3 --max-input-depth 512 --timeout-seconds 600 --llm-backend [codex] --resume

Use --no-resume to force a fresh run segment. Use --llm-backend openai with MSA_EVOLVER_API_KEY, MSA_EVOLVER_BASE_URL, and MSA_EVOLVER_MODEL, or pass the corresponding explicit CLI options.


