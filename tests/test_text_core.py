"""The compiled table writer equals pandas byte for byte; the compiled hash equals hashlib."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cupella import _cupella_ext as ext
from cupella.engine import _atomic_write_tsv, _tsv_columns
from cupella.fdr import sequence_cv_group_ids


def _numbers(rng: np.random.Generator, n: int) -> np.ndarray:
    edge = [0.0, -0.0, 1.0, -1.0, 0.1, 1e-4, 9.999e-5, 1e-5, 1.5e-5, 1e15, 9999999999999998.0, 1e16, 1.2345e16, 1e22, 1e23, 5e-324, 1.7976931348623157e308,
            2.2250738585072014e-308, 123456789.0, 0.30000000000000004, 1 / 3, 2 / 3, 100.0, 1e2, 12345.678, np.nan, np.inf, -np.inf, 4.35, 0.000123, 9007199254740993.0]
    bits = rng.integers(0, 2**64, n, dtype=np.uint64).view(np.float64)
    return np.concatenate([edge, bits, rng.normal(size=n), np.round(rng.normal(size=n), 3), rng.normal(size=n) * 10.0 ** rng.integers(-12, 22, n)])


def test_writer_equals_pandas(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    x = _numbers(rng, 20000)
    n = x.size
    with np.errstate(over="ignore", invalid="ignore"):
        small = x.astype(np.float32)
    df = pd.DataFrame({
        "f64": x, "f32": small, "i8": rng.integers(-128, 128, n).astype(np.int8), "i32": rng.integers(-2**31, 2**31, n).astype(np.int32),
        "i64": rng.integers(-2**62, 2**62, n), "u8": rng.integers(0, 256, n).astype(np.uint8), "flag": rng.random(n) < 0.5,
        "text": [f"sp|P{i:05d}|X;µ{i % 7}" for i in range(n)], "empty": [""] * n,
    })
    assert _tsv_columns(df) is not None
    _atomic_write_tsv(tmp_path / "a.tsv", df, 3)
    df.to_csv(tmp_path / "b.tsv", sep="\t", index=False, lineterminator="\n")
    assert (tmp_path / "a.tsv").read_bytes() == (tmp_path / "b.tsv").read_bytes()


@pytest.mark.parametrize("column", [["a\tb", "c"], ['say "x"', "c"], ["two\nlines", "c"], ["x", None], [1, "x"], [np.nan, "x"]])
def test_special_text_takes_the_general_writer(tmp_path: Path, column: list) -> None:
    df = pd.DataFrame({"t": pd.Series(column, dtype=object), "v": [1.5, np.nan]})
    _atomic_write_tsv(tmp_path / "a.tsv", df)
    df.to_csv(tmp_path / "b.tsv", sep="\t", index=False, lineterminator="\n")
    assert (tmp_path / "a.tsv").read_bytes() == (tmp_path / "b.tsv").read_bytes()


def test_empty_tables_and_bad_input(tmp_path: Path) -> None:
    df = pd.DataFrame({"a": pd.Series([], dtype=float), "b": pd.Series([], dtype=str)})
    _atomic_write_tsv(tmp_path / "a.tsv", df)
    assert (tmp_path / "a.tsv").read_text() == "a\tb\n"
    with open(tmp_path / "c.tsv", "w") as f:
        with pytest.raises(ValueError):
            ext.write_tsv(f.fileno(), ["a", "b"], [np.zeros(3), np.zeros(4)], 3, 1)
        with pytest.raises(ValueError):
            ext.write_tsv(f.fileno(), ["a"], [np.zeros(3), np.zeros(3)], 3, 1)
        assert ext.write_tsv(f.fileno(), ["a\t"], [np.zeros(3)], 3, 1) is False
    fd = os.open(tmp_path / "c.tsv", os.O_RDONLY)
    try:
        with pytest.raises(RuntimeError):
            ext.write_tsv(fd, ["a"], [np.zeros(3)], 3, 1)
    finally:
        os.close(fd)


def test_hash_equals_hashlib() -> None:
    rng = np.random.default_rng(1)
    texts = ["", "A", "PEPTIDEK", "x" * 127, "x" * 128, "x" * 129, "x" * 256, "x" * 1000, "µ" * 70]
    texts += ["".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), int(k))) for k in rng.integers(1, 64, 3000)]
    want = np.array([int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "little") for t in texts], dtype=np.uint64)
    np.testing.assert_array_equal(ext.blake2b_64(texts), want)
    with np.errstate(over="ignore"):
        x = want + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    np.testing.assert_array_equal(sequence_cv_group_ids(texts), x)
    np.testing.assert_array_equal(ext.analytical_irts(texts[1:3]), [ext.analytical_irt(t) for t in texts[1:3]])
