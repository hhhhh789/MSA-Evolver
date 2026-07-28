"""Adapters that materialize options only at folding time."""

from __future__ import annotations

from pathlib import Path

from .models import Evaluation, MSAOption
from .msa import MSADataset, materialize_option


class ProtenixEvaluator:
    def __init__(
        self,
        dataset: MSADataset,
        baseline_pdb: str,
        output_dir: str,
        target_name: str,
        *,
        folding_seed: int = 101,
        protenix_bin: str | None = None,
        protenix_checkpoint_path: str | None = None,
        protenix_root_dir: str | None = None,
    ) -> None:
        self._dataset = dataset
        self._baseline_pdb = baseline_pdb
        self._output_dir = Path(output_dir)
        self._target_name = target_name
        self._folding_seed = folding_seed
        self._protenix_bin = protenix_bin
        self._protenix_checkpoint_path = protenix_checkpoint_path
        self._protenix_root_dir = protenix_root_dir
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def __call__(self, option: MSAOption, evaluation_id: int) -> Evaluation:
        from fold import fold_msa_simple

        homologs = materialize_option(self._dataset, option)
        a3m_path = self._output_dir / (
            f"{self._target_name}_out_{evaluation_id}.a3m"
        )
        pdb_path = self._output_dir / f"{self._target_name}_{evaluation_id}.pdb"
        rmsd, saved_a3m, saved_pdb = fold_msa_simple(
            homologs,
            self._dataset.query,
            self._baseline_pdb,
            str(a3m_path),
            str(pdb_path),
            folding_seed=self._folding_seed,
            protenix_bin=self._protenix_bin,
            protenix_checkpoint_path=self._protenix_checkpoint_path,
            protenix_root_dir=self._protenix_root_dir,
        )
        return Evaluation(
            score=float(rmsd),
            artifacts={
                "score_definition": "RMSD to fixed AF3-default baseline",
                "a3m_path": str(saved_a3m),
                "pdb_path": str(saved_pdb),
            },
        )
