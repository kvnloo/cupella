"""Regression tests ensuring Categorical run_id columns enforce float/bool validation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cupella
from cupella.engine import _normalize_design


@pytest.mark.parametrize(
    "col_factory",
    [
        lambda: pd.Categorical([1.0, 2.0]),
        lambda: pd.Categorical(np.array([1.0, 2.0], dtype=np.float32)),
        lambda: pd.Categorical([True, False]),
        lambda: pd.Categorical(["a", 1.0]),
        lambda: pd.Categorical(["a", True]),
        lambda: pd.Categorical(pd.array([1.0, 2.0], dtype="Float64")),
        lambda: pd.Categorical(pd.array([True, False], dtype="boolean")),
        lambda: pd.Categorical([], categories=pd.Index([], dtype="float64")),
        lambda: pd.Categorical(["001"], categories=["001", 1.5]),
    ],
    ids=[
        "float64",
        "float32",
        "bool",
        "obj_float",
        "obj_bool",
        "ext_Float64",
        "ext_boolean",
        "empty_float64",
        "unused_float_category",
    ],
)
def test_categorical_float_or_bool_run_id_rejected(col_factory) -> None:
    col = col_factory()
    df = pd.DataFrame({"run_id": col, "condition": ["ctrl"] * len(col)})
    with pytest.raises(ValueError, match="not float or bool"):
        _normalize_design(df)


def test_categorical_float_run_id_rejected_end_to_end_matching_stem(tmp_path: Path) -> None:
    mgf = tmp_path / "1.0.mgf"
    mgf.write_text(
        "BEGIN IONS\nTITLE=s1\nRTINSECONDS=60\nPEPMASS=500.0 100\nCHARGE=2+\n200.0 50.0\nEND IONS\n",
        encoding="utf-8",
    )
    fa = tmp_path / "db.fasta"
    fa.write_text(">P1\nELVISLIVESK\n", encoding="utf-8")
    df = pd.DataFrame({"run_id": pd.Categorical([1.0]), "condition": ["ctrl"]})
    with pytest.raises(ValueError, match="not float or bool"):
        cupella.search([mgf], fa, design=df, threads=1)


def test_categorical_string_and_int_run_ids_still_accepted() -> None:
    df_str = pd.DataFrame({"run_id": pd.Categorical(["001", "002"]), "condition": ["ctrl", "trt"]})
    out_str = _normalize_design(df_str)
    assert out_str is not None
    assert out_str["run_id"].tolist() == ["001", "002"]

    df_int = pd.DataFrame({"run_id": pd.Categorical([1, 2]), "condition": ["ctrl", "trt"]})
    out_int = _normalize_design(df_int)
    assert out_int is not None
    assert out_int["run_id"].tolist() == ["1", "2"]

    df_ext_int = pd.DataFrame(
        {"run_id": pd.Categorical(pd.array([1, 2], dtype="Int64")), "condition": ["ctrl", "trt"]}
    )
    out_ext = _normalize_design(df_ext_int)
    assert out_ext is not None
    assert out_ext["run_id"].tolist() == ["1", "2"]
    # Input DataFrame dtype must remain untouched
    assert isinstance(df_int["run_id"].dtype, pd.CategoricalDtype)
