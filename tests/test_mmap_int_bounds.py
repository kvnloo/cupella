"""Regression tests for integer bounds checking in the mmap TSV library loader."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cupella import _cupella_ext as ext
from cupella import library

_HDR = (
    "ModifiedPeptideSequence\tPrecursorCharge\tPrecursorMz\tNormalizedRetentionTime\t"
    "ProteinId\tProductMz\tLibraryIntensity\tFragmentType\tFragmentSeriesNumber\t"
    "FragmentCharge\tDecoy\n"
)


def _write_rows(
    tmp_path: Path,
    name: str,
    *,
    charge: str = "2",
    fnum_base: int = 2,
    fz: str = "1",
    decoy: str = "0",
) -> Path:
    lines = [_HDR.rstrip("\n")]
    for k in range(3):
        lines.append(
            f"ALGYVDSQGK\t2\t503.75125\t10.0\tP_OK\t{300.0 + k * 100.0:.4f}\t1.0\ty\t{k + 2}\t1\t0"
        )
    for k in range(3):
        lines.append(
            f"VLSPADKTNVK\t{charge}\t586.33200\t15.0\tP_BAD\t{300.0 + k * 100.0:.4f}\t1.0\ty\t{fnum_base + k}\t{fz}\t{decoy}"
        )
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_mmap_rejects_out_of_range_decoy_and_drops_in_fallback(tmp_path: Path) -> None:
    """decoy=+/-2^32 and int64 overflow must not truncate/UB to int32(0) and enter as targets."""
    for tag, val in (
        ("pos_2p32", "4294967296"),
        ("neg_2p32", "-4294967296"),
        ("float_2p32", "4294967296.0"),
        ("i64_overflow", "99999999999999999999"),
    ):
        tsv = _write_rows(tmp_path, f"decoy_{tag}.tsv", decoy=val)
        assert ext.load_tsv_library_mmap(str(tsv), 3, 12, 1) is None
        lib = library.load_tsv_library(tsv, n_decoys_per_target=3, max_frags_per_prec=12, n_threads=1)
        tgt_mask = np.asarray(lib.decoy_rank) == 0
        tgt_prots = [lib.proteins[i] for i in np.flatnonzero(tgt_mask).tolist()]
        assert tgt_prots == ["P_OK"]


def test_mmap_rejects_out_of_range_charge_fnum_and_fz(tmp_path: Path) -> None:
    """Out-of-range charge (int32), fragment series number (int16), and fragment charge (uint8) fall back."""
    cases = [
        ("charge_wrap.tsv", dict(charge="4294967298")),
        ("charge_neg_wrap.tsv", dict(charge="-4294967294")),
        ("charge_i64_ov.tsv", dict(charge="99999999999999999999")),
        ("fnum_wrap_hi.tsv", dict(fnum_base=65538)),
        ("fnum_wrap_lo.tsv", dict(fnum_base=-40000)),
        ("fz_wrap.tsv", dict(fz="257")),
    ]
    for fname, kw in cases:
        tsv = _write_rows(tmp_path, fname, **kw)
        assert ext.load_tsv_library_mmap(str(tsv), 3, 12, 1) is None


def test_mmap_accepts_exact_boundary_integers(tmp_path: Path) -> None:
    """Exact int32/int16/uint8 boundary values still take the C++ mmap fast path."""
    cases = [
        ("valid_default.tsv", dict(charge="2", fnum_base=2, fz="1", decoy="1")),
        ("charge_i32_max.tsv", dict(charge="2147483647", fnum_base=2, fz="1", decoy="0")),
        ("fnum_i16_max.tsv", dict(charge="2", fnum_base=32765, fz="1", decoy="0")),
        ("fnum_i16_min.tsv", dict(charge="2", fnum_base=-32768, fz="1", decoy="0")),
        ("fz_u8_max.tsv", dict(charge="2", fnum_base=2, fz="255", decoy="0")),
    ]
    for fname, kw in cases:
        tsv = _write_rows(tmp_path, fname, **kw)
        raw = ext.load_tsv_library_mmap(str(tsv), 3, 12, 1)
        assert raw is not None, fname
        tmask = np.asarray(raw["decoy_rank"]) == 0
        expected_n = 1 if kw["decoy"] == "1" else 2
        assert int(tmask.sum()) == expected_n, fname


def test_mmap_fallback_decoy_overflow_without_pyarrow(tmp_path: Path, monkeypatch) -> None:
    """Minimal clean install without optional pyarrow must still keep Decoy==0 targets when another row overflows int64."""
    import pandas as pd

    def _pandas_only_read(path: Path, usecols: list[str]) -> tuple[dict[str, np.ndarray], int]:
        uniq = list(dict.fromkeys(usecols))
        df = pd.read_csv(path, sep="\t", usecols=uniq, low_memory=False)
        return {c: df[c].to_numpy() for c in uniq}, len(df)

    monkeypatch.setattr(library, "_read_tsv_columns", _pandas_only_read)
    for tag, val in (
        ("i64_overflow", "99999999999999999999"),
        ("neg_2p32", "-4294967296"),
        ("str_true", "true"),
        ("pos_2p32", "4294967296"),
    ):
        tsv = _write_rows(tmp_path, f"nopa_decoy_{tag}.tsv", decoy=val)
        lib = library.load_tsv_library(tsv, n_decoys_per_target=3, max_frags_per_prec=12, n_threads=1)
        tgt_mask = np.asarray(lib.decoy_rank) == 0
        tgt_prots = [lib.proteins[i] for i in np.flatnonzero(tgt_mask).tolist()]
        assert tgt_prots == ["P_OK"]
