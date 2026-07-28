"""A3M parsing and compact option materialization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .models import MSAOption


@dataclass(frozen=True)
class MSADataset:
    query: str
    homolog_rows: tuple[str, ...]
    aligned_length: int

    @property
    def depth(self) -> int:
        return len(self.homolog_rows)


def aligned_length(sequence: str) -> int:
    return sum(1 for residue in sequence if not residue.islower() and residue != ".")


def _read_records(path: str | Path) -> list[str]:
    records: list[str] = []
    current: list[str] = []
    saw_header = False
    with Path(path).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                saw_header = True
                if current:
                    records.append("".join(current))
                    current = []
                continue
            if not saw_header:
                raise ValueError("A3M sequence data appeared before the first header")
            current.append(line)
    if current:
        records.append("".join(current))
    if not records:
        raise ValueError("A3M file contains no sequences")
    return records


def read_a3m(path: str | Path, *, max_homolog_depth: int | None = None) -> MSADataset:
    records = _read_records(path)
    query = records[0]
    homologs = records[1:]
    if max_homolog_depth is not None:
        if max_homolog_depth <= 0:
            raise ValueError("max_homolog_depth must be greater than 0")
        homologs = homologs[:max_homolog_depth]
    length = aligned_length(query)
    if length <= 0:
        raise ValueError("query has no aligned columns")
    invalid = [
        index
        for index, sequence in enumerate(homologs)
        if aligned_length(sequence) != length
    ]
    if invalid:
        preview = invalid[:10]
        raise ValueError(
            "homolog rows have inconsistent aligned lengths at indices "
            + str(preview)
        )
    if not homologs:
        raise ValueError("A3M file contains no homolog rows")
    return MSADataset(
        query=query,
        homolog_rows=tuple(homologs),
        aligned_length=length,
    )


def mask_aligned_columns(sequence: str, columns: Iterable[int]) -> str:
    requested = set(columns)
    if not requested:
        return sequence
    result: list[str] = []
    column = 0
    for residue in sequence:
        if residue.islower() or residue == ".":
            result.append(residue)
            continue
        result.append("X" if column in requested else residue)
        column += 1
    if requested and max(requested) >= column:
        raise IndexError("masked column is outside the aligned sequence")
    return "".join(result)


def materialize_option(dataset: MSADataset, option: MSAOption) -> list[str]:
    rows: list[str] = []
    for row_index in option.row_indices:
        if row_index < 0 or row_index >= dataset.depth:
            raise IndexError(f"row index {row_index} is outside the original MSA")
        rows.append(
            mask_aligned_columns(
                dataset.homolog_rows[row_index],
                option.masked_columns,
            )
        )
    return rows
