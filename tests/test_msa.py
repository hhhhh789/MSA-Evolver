from msa_evolver.models import MSAOption
from msa_evolver.msa import (
    aligned_length,
    mask_aligned_columns,
    materialize_option,
    read_a3m,
)


def test_a3m_original_coordinates_ignore_lowercase_insertions(tmp_path):
    path = tmp_path / "sample.a3m"
    path.write_text(
        ">query\nAC-DE\n>row0\nAcC-DE\n>row1\nAT-DE\n",
        encoding="utf-8",
    )

    dataset = read_a3m(path)
    option = MSAOption(row_indices=(1, 0), masked_columns=(1, 3))
    rows = materialize_option(dataset, option)

    assert dataset.depth == 2
    assert dataset.aligned_length == 5
    assert rows == ["AX-XE", "AcX-XE"]


def test_mask_order_does_not_change_selected_sites():
    sequence = "AcC-DE"
    assert aligned_length(sequence) == 5
    assert mask_aligned_columns(sequence, [3, 1]) == "AcX-XE"
