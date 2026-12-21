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


def test_float_bool_whitespace_and_unmatched_design_run_ids_fail_fast(tmp_path: Path):
    mgf, fa = _write_dummy_mgf_and_fasta(tmp_path, "1")

    df_float = pd.DataFrame({"run_id": [1.0, 2.0], "condition": ["ctrl", "trt"]})
    with pytest.raises(ValueError, match="not float or bool"):
        cupella.search([mgf], fa, design=df_float, threads=1)
    assert pd.api.types.is_float_dtype(df_float["run_id"])

    df_bool = pd.DataFrame({"run_id": [True, False], "condition": ["ctrl", "trt"]})
    with pytest.raises(ValueError, match="not float or bool"):
        cupella.search([mgf], fa, design=df_bool, threads=1)

    df_blank = pd.DataFrame({"run_id": ["1", "   "], "condition": ["ctrl", "trt"]})
    with pytest.raises(ValueError, match="empty or whitespace"):
        cupella.search([mgf], fa, design=df_blank, threads=1)

    df_unmatched = pd.DataFrame({"run_id": ["other_run"], "condition": ["ctrl"]})
    with pytest.raises(ValueError, match="no 'run_id' matching"):
        cupella.search([mgf], fa, design=df_unmatched, threads=1)


def test_attach_design_on_populated_run_obs_and_non_mutation():
    from cupella.engine import _attach_design, _normalize_design

    caller_df = pd.DataFrame({"run_id": [1, 2], "condition": ["ctrl", "trt"], "batch": ["B1", "B2"]})
    norm = _normalize_design(caller_df)
    assert pd.api.types.is_integer_dtype(caller_df["run_id"])

    run_obs = pd.DataFrame(
        {"file": ["2.mgf", "1.mgf"], "mode": ["dda", "dda"], "n_spectra": [10, 12], "norm_shift_log2": [0.1, -0.1]},
        index=pd.Index(["2", "1"], name="run_id"),
    )
    _attach_design(run_obs, norm)
    assert list(run_obs["condition"]) == ["trt", "ctrl"]
    assert list(run_obs["batch"]) == ["B2", "B1"]
