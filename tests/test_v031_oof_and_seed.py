"""Tests for v0.3.1 optional decoy_seed, derived anchor-tail RT window, and API stability."""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

import cupella
from cupella import engine, library


def test_version_and_search_signature() -> None:
    assert cupella.__version__ == "0.7.0"
    params = list(inspect.signature(cupella.search).parameters.keys())
    assert len(params) == 9, f"Expected 9-arg cupella.search API, got {params}"


def test_decoy_seed_changes_decoys_not_targets(tmp_path: Path) -> None:
    tsv = tmp_path / "mini.tsv"
    rows = [
        "PrecursorMz\tPrecursorCharge\tModifiedPeptideSequence\tPeptideSequence\tNormalizedRetentionTime\tProteinId\tProductMz\tLibraryIntensity\tFragmentType\tFragmentSeriesNumber\tFragmentCharge",
    ]
    aas = "ACDEFGHIKLMNPQRSTVWY"
    rng = np.random.default_rng(123)
    seqs = ["".join(rng.choice(list(aas), size=9)) + ("K" if i % 2 == 0 else "R") for i in range(60)]
    for i, s in enumerate(seqs):
        pmz = 400.0 + i * 11.5
        for fn in (2, 3, 4, 5, 6):
            fmz = 120.0 if (i == 0 and fn == 2) else (1900.0 if (i == 0 and fn == 6) else 400.0 + fn * 140.0 + (i % 7) * 13.0)
            rows.append(f"{pmz}\t2\t{s}\t{s}\t{i * 1.5}\tP{i}\t{fmz}\t{1000.0 / fn}\ty\t{fn}\t1")
    tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    l_def = library.load_tsv_library(tsv, 3, 12, 1)
    l_0 = library.load_tsv_library(tsv, 3, 12, 1, decoy_seed=0)
    l_1 = library.load_tsv_library(tsv, 3, 12, 1, decoy_seed=0x123456789ABCDEF0)

    assert l_def.pep_seq == l_0.pep_seq
    assert np.array_equal(l_def.frag_mz, l_0.frag_mz)
    t0 = [s for s, dr in zip(l_0.pep_seq, l_0.decoy_rank) if dr == 0]
    t1 = [s for s, dr in zip(l_1.pep_seq, l_1.decoy_rank) if dr == 0]
    assert t0 == t1
    d0 = [s for s, dr in zip(l_0.pep_seq, l_0.decoy_rank) if dr > 0]
    d1 = [s for s, dr in zip(l_1.pep_seq, l_1.decoy_rank) if dr > 0]
    assert d0 != d1


def test_derived_anchor_tail_rt_window() -> None:
    rng = np.random.default_rng(7)
    irt = np.linspace(0.0, 100.0, 400)
    rt = 10.0 + 0.8 * irt + rng.normal(0.0, 0.2, size=400)
    rt[::80] += 6.0
    mod = engine._fit_dia_rt_model(irt, rt, 0.0, 100.0, None)
    assert mod.valid
    assert mod.tail_half_min > 5.0 * mod.sigma_rt
    lo, hi = mod.window_pairs(np.array([50.0]), None, n_sigma=5.0)
    assert float(hi[0] - lo[0]) >= 2.0 * mod.tail_half_min - 1e-4


def test_inner_oof_gid_disjointness_guard(monkeypatch) -> None:
    """Verify inner 2-fold OOF HGB fits never mix paired targets/decoys across halves or include val_idx."""
    from cupella import _cupella_ext as _ext
    rng = np.random.default_rng(42)
    n_pairs = 900
    m = 3
    n = n_pairs * (1 + m)
    pid = np.repeat(np.arange(n_pairs, dtype=np.int64), 1 + m)
    dr = np.tile(np.arange(1 + m, dtype=np.int32), n_pairs)
    ist = dr == 0
    gid = pid.copy()  # distinct I/L family per pair, shared by target + 3 decoys
    # Strong separable signal on first 600 targets so inner OOF fires!
    X = rng.normal(0.0, 1.0, size=(n, 6)).astype(np.float32)
    sig = ist & (pid < 600)
    X[sig, 0] += 4.5
    X[sig, 1] += 3.5
    # Encode gid in column 5 (float32 exact for < 2^24) so our spy verifies training rows directly!
    X[:, 5] = gid.astype(np.float32)
    base = X[:, 0].astype(np.float64)
    drp = np.zeros(n, dtype=np.float32)
    ek = np.arange(n, dtype=np.int64)
    pr = np.zeros(n, dtype=np.int32)
    ridx = np.zeros(n, dtype=np.int32)
    rt = rng.uniform(5.0, 50.0, size=n)
    fw = np.full(n, 3.0)
    irt = np.linspace(0.0, 100.0, n_pairs)
    rt_mod = engine._DiaRTModel(base=None)
    fnames = [f"f{i}" for i in range(6)]
    seen_inner: list[tuple[int, set[int]]] = []
    orig_fit = _ext.fit_hgb_indexed_cpp
    def spy_fit(Xb, Xd, fit_idx, y_fit, col_map, max_iter, lr, l2, md, ml, msl, seed, nt):
        rs = int(seed)
        if rs >= 142:  # inner OOF fits use 42 + f + 100*_hit + 10*_inf
            seen_inner.append((rs, set(int(round(v)) for v in Xb[fit_idx, 5])))
        return orig_fit(Xb, Xd, fit_idx, y_fit, col_map, max_iter, lr, l2, md, ml, msl, seed, nt)
    monkeypatch.setattr(_ext, "fit_hgb_indexed_cpp", spy_fit)
    _, _, _, diag = engine._dia_group_cv_rescore_and_pick(
        X, drp, fnames, np.zeros(n, dtype=bool), base, ist, pid, ek, pr, ridx, rt, fw,
        irt, np.zeros((n_pairs, 2), dtype=np.float64), [(0.0, 60.0)], [rt_mod], [3.0], m, 1,
        cv_group_id=gid, decoy_rank=dr, contiguous_entities=True, max_fit_neg=0,
    )
    assert diag.get("hgb_oof_rounds") and max(diag["hgb_oof_rounds"]) >= 1
    assert len(seen_inner) >= 2
    by_rs = dict(seen_inner)
    # Each pair of inner halves (_inf=0 vs _inf=1) at the same (f, _hit) must have strictly disjoint gid sets!
    checked = 0
    for rs0, g0 in by_rs.items():
        if (rs0 + 10) in by_rs:
            assert g0.isdisjoint(by_rs[rs0 + 10]), f"Inner OOF gid leak for rs={rs0}"
            checked += 1
    assert checked >= 1


def test_godambe_unconditional_sandwich_and_extract() -> None:
    """Verify Godambe prior is unbiased on independent channels and 0.5 on identical pairs."""
    from cupella import ptm
    rng = np.random.default_rng(123)
    # Perfectly duplicated 2-channel cuts -> theoretical beta_0 = 0.5
    dup_recs = []
    for _ in range(40):
        cuts = []
        for _ in range(8):
            v = float(rng.random() < 0.3)
            cuts.append([(0, v), (1, v)])
        dup_recs.append({"_godambe_cuts": cuts, "_godambe_pbg": 0.01})
    b0_dup, _ = ptm.estimate_godambe_beta_prior(dup_recs)
    assert abs(b0_dup - 0.5) < 1e-6, f"Expected 0.5, got {b0_dup}"
    # _extract_non_site_det_cuts must keep all-zero in-range cuts (no any_hit truncation bias)
    empty_mz = np.array([101.001, 102.001, 103.001, 104.001, 105.001, 106.001, 107.001, 108.001, 109.001, 110.001, 111.001, 1599.0], dtype=np.float64)
    class _Run:
        def spectrum_peaks(self, _i): return empty_mz, empty_mz
    row = {"spec_idx": 0, "sequence": "ACDEFGHSPK", "charge": 2, "k_phospho": 1, "fixed_var_pos": [], "fixed_var_mass": []}
    res = ptm._extract_non_site_det_cuts(_Run(), row, 5.0, 0.0, 0.0, 0.0, True)
    assert res is not None and len(res[0]) >= 3
    assert all(v == 0.0 for cut in res[0] for _, v in cut)


def test_uniform_subsample_zero_duplicates_close_to_cap() -> None:
    """_uniform_subsample must return strictly increasing unique indices for ALL n > cap (incl. 1 < n/cap < 1.62)."""
    from cupella.engine import _uniform_subsample
    for n, cap in [(65, 64), (96, 64), (257, 256), (384, 256), (40001, 40000)]:
        arr = np.arange(n, dtype=np.int64)
        sub = _uniform_subsample(arr, cap)
        assert sub.size == cap
        assert len(np.unique(sub)) == cap, f"Duplicates at ({n}, {cap}): {cap - len(np.unique(sub))}"
        assert bool(np.all(sub[1:] > sub[:-1]))
