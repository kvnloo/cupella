"""The bounded table writer keeps the established pandas wire format."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cupella import engine


def _reference(path: Path, df: pd.DataFrame) -> bytes:
    with np.errstate(all="ignore"):
        df.to_csv(path, sep="\t", index=False, lineterminator="\n")
    return path.read_bytes()


def _measurements(n: int) -> np.ndarray:
    # Every binary exponent, adjacent significands, extreme subnormals,
    # decimal boundaries on both sides, infinities and both signed zeros.
    rng = np.random.default_rng(412)
    bits = rng.integers(0, 2**32, n, dtype=np.uint32)
    leading = np.arange(256, dtype=np.uint32)[:, None] << 23
    tail = np.array([0, 1, 2, 2**22 - 1, 2**22, 2**23 - 2, 2**23 - 1], dtype=np.uint32)
    raw = (leading | tail).ravel()
    bits[:len(raw)] = raw
    bits[len(raw):2 * len(raw)] = raw | np.uint32(1 << 31)
    x = bits.view(np.float32)
    x[np.isnan(x)] = np.nan
    with np.errstate(under="ignore"):
        a = (10.0 ** np.arange(-45, 39)).astype(np.float32)
        b = np.r_[a, np.nextafter(a, np.float32(0)), np.nextafter(a, np.float32(np.inf))]
    x[-len(b):] = b
    return x


def test_writer_keeps_one_page_of_columns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    n = 65_539
    # Misaligned contiguous arrays and columns which must be copied.
    x = np.ndarray((n,), dtype=np.float32, buffer=bytearray(4 * n + 1), offset=1)
    y = np.ndarray((n,), dtype=np.float64, buffer=bytearray(8 * n + 1), offset=1)
    x[:] = _measurements(n)
    y[:] = x
    df = pd.DataFrame({"peak": x, "backwards": x[::-1], "area": y, "run": "Å", "id": np.arange(n)}, copy=False)
    ref = _reference(tmp_path / "old.tsv", df)
    write = engine.ext.write_tsv
    calls = []

    def tracked(*args):
        ok = write(*args)
        calls.append((args[3], ok, isinstance(args[2][0], np.ndarray)))
        return ok

    monkeypatch.setattr(engine.ext, "write_tsv", tracked)
    for threads in (1, 3):
        calls.clear()
        engine._atomic_write_tsv(tmp_path / "new.tsv", df, threads)
        assert (tmp_path / "new.tsv").read_bytes() == ref
        assert len(calls) > 1
        assert sum(c[0] for c in calls) == n
        assert max(c[0] for c in calls) <= engine.ext.tsv_page_rows(threads)
        assert all(c[1] for c in calls)
        if engine._single_print_boundary():
            assert all(c[2] for c in calls)


@pytest.mark.parametrize("last", ['a\t"quoted"\nfield', None])
def test_late_quote_restarts_cleanly(tmp_path: Path, last: str | None) -> None:
    n = 16_391
    text = pd.Series(["µ"] * (n - 1) + [last], dtype=object)
    df = pd.DataFrame({"v": _measurements(n), "field": text})
    engine._atomic_write_tsv(tmp_path / "new.tsv", df, 1)
    assert (tmp_path / "new.tsv").read_bytes() == _reference(tmp_path / "old.tsv", df)


def test_late_error_does_not_publish_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "table.tsv"
    path.write_bytes(b"previous output")
    write = engine.ext.write_tsv
    pages = 0

    def fail_after_one(*args):
        nonlocal pages
        pages += 1
        if pages == 2:
            raise RuntimeError("second page")
        return write(*args)

    monkeypatch.setattr(engine.ext, "write_tsv", fail_after_one)
    with pytest.raises(RuntimeError, match="second page"):
        engine._atomic_write_tsv(path, pd.DataFrame({"v": _measurements(16_391)}), 1)
    assert path.read_bytes() == b"previous output"
    assert list(tmp_path.iterdir()) == [path]


def test_printer_fallback_keeps_original_digits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "_single_print_boundary", lambda: 0., raising=False)
    x = _measurements(16_391)
    df = pd.DataFrame({"native": x, "swapped": x.astype(x.dtype.newbyteorder())})
    engine._atomic_write_tsv(tmp_path / "new.tsv", df, 1)
    assert (tmp_path / "new.tsv").read_bytes() == _reference(tmp_path / "old.tsv", df)


def test_equivalent_single_dtype_stays_native(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A dtype may be equivalent but not identical (e.g. after transport).
    dtype = np.dtype(np.float32, metadata={"unit": "intensity"})
    assert dtype == np.dtype(np.float32) and dtype is not np.dtype(np.float32)
    v = _measurements(16_391).astype(dtype, copy=True)
    df = pd.DataFrame({"intensity": v, "row": np.arange(v.size)}, copy=False)
    assert df["intensity"].dtype is not np.dtype(np.float32)
    calls = []
    write = engine.ext.write_tsv

    def tracked(*args):
        ok = write(*args)
        calls.append(ok and isinstance(args[2][0], np.ndarray))
        return ok

    monkeypatch.setattr(engine.ext, "write_tsv", tracked)
    engine._atomic_write_tsv(tmp_path / "new.tsv", df, 1)
    assert (tmp_path / "new.tsv").read_bytes() == _reference(tmp_path / "old.tsv", df)
    if getattr(engine.ext, "tsv_single", True):
        assert calls and all(calls)
