"""Regression tests for design table run_id string coercion, validation, and empty-result attachment."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import cupella


def _write_dummy_mgf_and_fasta(tmp_path: Path, stem: str) -> tuple[Path, Path]:
    mgf = tmp_path / f"{stem}.mgf"
    mgf.write_text(
        "BEGIN IONS\nTITLE=s1\nRTINSECONDS=60\nPEPMASS=500.0 100\nCHARGE=2+\n200.0 50.0\nEND IONS\n",
        encoding="utf-8",
    )
    fa = tmp_path / "db.fasta"
    fa.write_text(">P1\nELVISLIVESK\n", encoding="utf-8")
    return mgf, fa


def test_numeric_and_zero_padded_design_run_ids_join_cleanly(tmp_path: Path):
    mgf, fa = _write_dummy_mgf_and_fasta(tmp_path, "001")
    design_tsv = tmp_path / "design.tsv"
    design_tsv.write_text("run_id\tcondition\tbatch\n001\ttreated\tB1\n002\tcontrol\tB2\n", encoding="utf-8")

    res = cupella.search([mgf], fa, design=design_tsv, threads=1)
    assert res.run_metadata.loc["001", "condition"] == "treated"
    assert res.run_metadata.loc["001", "batch"] == "B1"

    # Integer run_id DataFrame also aligns against string run stems
    mgf2, fa2 = _write_dummy_mgf_and_fasta(tmp_path, "1")
    df_int = pd.DataFrame({"run_id": [1, 2], "condition": ["ctrl", "trt"]})
    res2 = cupella.search([mgf2], fa2, design=df_int, threads=1)
    assert res2.run_metadata.loc["1", "condition"] == "ctrl"


def test_duplicate_or_missing_design_run_ids_fail_fast(tmp_path: Path):
    mgf, fa = _write_dummy_mgf_and_fasta(tmp_path, "runA")
    dup_tsv = tmp_path / "dup.tsv"
    dup_tsv.write_text("run_id\tcondition\nrunA\tctrl\nrunA\ttrt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate run_id"):
        cupella.search([mgf], fa, design=dup_tsv, threads=1)

    na_df = pd.DataFrame({"run_id": ["runA", None], "condition": ["ctrl", "trt"]})
    with pytest.raises(ValueError, match="missing values"):
        cupella.search([mgf], fa, design=na_df, threads=1)
