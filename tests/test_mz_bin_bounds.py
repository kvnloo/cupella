"""Regression tests for float-to-int32 m/z bin overflow safety across DIA, DDA, and PTM."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cupella import _cupella_ext as ext
from cupella import twin


def _write_extreme_mz_mgf(path: Path, seq: str, n_scans: int = 1) -> None:
    pm = twin.MASS_H2O + sum(twin.AA[c] for c in seq)
    pmz = (pm + 2.0 * twin.MASS_PROTON) / 2.0
    base_peaks: list[tuple[float, float]] = [(pmz, 10000.0)]
    pref = 0.0
    for j, c in enumerate(seq):
        pref += twin.AA[c]
        if 1 <= j < len(seq) - 1:
            base_peaks.append((pref + twin.MASS_PROTON, 3000.0))
            base_peaks.append((pm - pref + twin.MASS_PROTON, 5000.0))
    # Extreme m/z values that overflow int32 when multiplied by 10.0, 1.0, or divided by 100.0
    base_peaks.extend([(3.0e8, 1000.0), (5.0e9, 1000.0), (5.0e11, 1000.0)])
    base_peaks.sort()
    mid = (n_scans - 1) / 2.0
    with path.open("w", encoding="utf-8") as f:
        for s in range(n_scans):
            scale = float(np.exp(-0.5 * ((s - mid) / 1.5) ** 2))
            rt_s = 120.0 + (s - mid) * 6.0
            f.write("BEGIN IONS\n")
            f.write(f"TITLE=extreme_mz_{s}\nSCANS={s + 1}\nRTINSECONDS={rt_s:.1f}\n")
            f.write(f"PEPMASS={pmz:.6f} 100000\nCHARGE=2+\n")
            for m, v in base_peaks:
                f.write(f"{m:.6f} {v * scale:.1f}\n")
            f.write("END IONS\n")


def test_dia_mz_inverted_index_no_overflow_on_huge_mz(tmp_path: Path) -> None:
    """m/z >= 2.15e8 must clamp into the top bin instead of overflowing int32 and segfaulting."""
    mgf = tmp_path / "huge.mgf"
    # Use 5 scans so score_dia_window passes n_win_scans >= 3 and runs full indexing/binning/scoring.
    _write_extreme_mz_mgf(mgf, "ELVISLIVESK", n_scans=5)
    run = ext.read_mgf(str(mgf))
    scans = np.arange(5, dtype=np.int32)
    idx = ext.build_ms1_index(run, scans)
    assert idx.n_scans == 5
    # Exercise MzInvertedIndex::query, scan_rho binning, and fragment BIN_W clamping on huge m/z
    out = ext.score_dia_window(
        run,
        scans,
        scans,
        np.array([0], dtype=np.int32),
        np.array([3.0e8], dtype=np.float64),
        np.array([2], dtype=np.int32),
        np.array([0.0], dtype=np.float32),
        np.array([10.0], dtype=np.float32),
        np.array([0, 2], dtype=np.int64),
        np.array([3.0e8, 5.0e11], dtype=np.float64),
        np.array([1.0, 0.5], dtype=np.float32),
        20.0,
        0.0,
        15.0,
        0.0,
        1.5,
        1,
        1,
    )
    assert isinstance(out["ms1_area"], np.ndarray)
    assert out["ms1_area"].dtype == np.float64
    assert np.all(np.isfinite(out["ms1_area"]))
    assert np.all(np.isfinite(out["lib_cos"]))
    # Also verify a valid precursor in the same extreme-peak spectrum still scores cleanly
    pm = twin.MASS_H2O + sum(twin.AA[c] for c in "ELVISLIVESK")
    pmz = (pm + 2.0 * twin.MASS_PROTON) / 2.0
    pref = 0.0
    b_mzs = []
    for j, c in enumerate("ELVISLIVESK"):
        pref += twin.AA[c]
        if 1 <= j < 5:
            b_mzs.append(pref + twin.MASS_PROTON)
    out_ok = ext.score_dia_window(
        run,
        scans,
        scans,
        np.array([0], dtype=np.int32),
        np.array([pmz], dtype=np.float64),
        np.array([2], dtype=np.int32),
        np.array([0.0], dtype=np.float32),
        np.array([10.0], dtype=np.float32),
        np.array([0, len(b_mzs)], dtype=np.int64),
        np.array(b_mzs, dtype=np.float64),
        np.ones(len(b_mzs), dtype=np.float32),
        20.0,
        0.0,
        15.0,
        0.0,
        1.5,
        1,
        1,
    )
    assert out_ok["ms1_area"].shape == (1,)
    assert np.all(np.isfinite(out_ok["ms1_area"]))
    assert float(out_ok["n_frag_matched"][0]) >= 3.0
    assert float(out_ok["lib_cos"][0]) > 0.5


def test_dda_and_ptm_no_ub_on_huge_mz(tmp_path: Path) -> None:
    """DDA scoring and PTM localization must safely handle extreme m/z peaks without UB."""
    seq = "ELVSSKIVESK"
    mgf = tmp_path / "huge_dda.mgf"
    _write_extreme_mz_mgf(mgf, seq)
    run = ext.read_mgf(str(mgf))

    db = ext.build_digest_db(["P1"], [seq], 7, 30, 0, 1, False, False, False, 0, True, True, 1)
    hits = ext.search_dda(run, db, 20.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0, 0, 1, 4, 2, True, False, 1)
    assert len(hits["hyperscore"]) > 0
    assert np.all(np.isfinite(hits["hyperscore"]))
    assert float(np.max(hits["hyperscore"])) > 0.0
    assert int(np.max(hits["n_b"] + hits["n_y"])) > 0

    from test_sites import place
    r = place(run, 0, seq, 2)
    assert r["sites"].tolist() == [[3], [4], [9]] and (r["own"] > 0).all()
    assert np.isfinite(r["score"]).all() and abs(float(r["prob"].sum()) - 1.0) < 1e-12
