"""Regression tests for all v0.8.0 dual-audit C++ safety, wraparound, NaN, FFI, and distinct-sequence fixes."""
from __future__ import annotations

import numpy as np
import pytest

from cupella import _cupella_ext as ext
from cupella.fdr import picked_protein_group_fdr


def _mini_run(n_peaks: int = 4, extra_mz: float | None = None, nan_peak: bool = False):
    mzs = [300.0 + 100.0 * i for i in range(n_peaks)]
    ivs = [1000.0] * n_peaks
    if extra_mz is not None:
        mzs.append(extra_mz); ivs.append(5000.0)
    if nan_peak:
        mzs.append(550.0); ivs.append(float("nan"))
    # MS1 survey + MS2 spectrum
    offs = np.array([0, 2, 2 + len(mzs)], dtype=np.int64)
    all_mz = np.array([500.0, 500.5] + mzs, dtype=np.float64)
    all_iv = np.array([1e5, 5e4] + ivs, dtype=np.float32)
    return ext.from_arrays(
        offs, all_mz, all_iv,
        np.array([1, 2], np.int32), np.array([1, 2], np.uint8), np.array([1.0, 1.01], np.float32),
        np.array([0.0, 500.0], np.float64), np.array([0.0, 499.0], np.float64), np.array([0.0, 501.0], np.float64),
        np.array([0, 2], np.int32),
    )


def test_ffi_bounds_precursor_share_unclaimed_rough_full_pge_and_nan_pg() -> None:
    """Every PR #18 FFI bug flagged by FFI bounds, calibration, and fragment competition raises ValueError/IndexError cleanly instead of SIGSEGV or over-read."""
    r1 = _mini_run(2)
    r2 = _mini_run(20)
    # 1. precursor_share OOB spec_idx & non-positive charge
    with pytest.raises((IndexError, ValueError)):
        ext.precursor_share(r1, np.array([999999], np.int32), np.array([500.0]), np.array([2], np.int32), 20.0, 1)
    with pytest.raises(ValueError):
        ext.precursor_share(r1, np.array([1], np.int32), np.array([500.0]), np.array([0], np.int32), 20.0, 1)

    # 2. unclaimed_spectra mismatched run peak count
    db = ext.build_digest_db(["P0"], ["AAAAAPEPTIDEK"], 7, 35, 1, 3, False, False, False, 0, True, True, 1, [], [], 0, 0, 1)
    tol = ext.FragmentTolerance(20.0, 0.0, 0.0, 0.0)
    mt_empty = ext.MatchTable(np.empty(0, np.int32), [], np.empty(0, np.int32), np.zeros((0, 2), np.int16), np.zeros((0, 2), np.float64))
    u1 = ext.unmix_spectra(r1, mt_empty, db.residue_masses(), tol, 0.0, 20.0, False, 1)
    with pytest.raises(ValueError, match="peak count"):
        ext.unclaimed_spectra(r2, [1], u1)

    # 3. rough_search mismatched run peak count
    st = ext.SearchSettings(20.0, 0.0, 20.0, 0.0, 0.0, 0.0, -1, 2, 2, 4, False, 5.0, 5.0, 0.0, (0.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="peak count"):
        ext.rough_search(r2, db, st, u1, 1)

    # 4. protein_group_evidence negative bayes_factor & infer_protein_groups NaN weight
    with pytest.raises(ValueError, match="probabilities"):
        ext.infer_protein_groups(np.array([0, 1], np.int64), np.array([0], np.int32), np.array([np.nan]), np.array([1], np.uint64), np.array([0], np.int32), [0])
    with pytest.raises(ValueError, match="bayes_factor"):
        ext.protein_group_evidence([0], [0], [0, 1], np.array([0.9]), np.array([0], np.int32), np.array([0], np.int32), np.array([1.0]), np.array([-5.0]), 3, [0.1]*8, [0.125]*8, 1)


def test_unmix_nan_peak_does_not_corrupt_left_or_ub_sort() -> None:
    """A NaN MS2 peak must be skipped cleanly without corrupting u.left or invoking NaN std::sort UB."""
    r_nan = _mini_run(4, nan_peak=True)
    db = ext.build_digest_db(["P0"], ["AAAAAPEPTIDEK"], 7, 35, 1, 3, False, False, False, 0, True, True, 1, [], [], 0, 0, 1)
    tol = ext.FragmentTolerance(20.0, 0.0, 0.0, 0.0)
    mt = ext.MatchTable(np.array([1], np.int32), ["AAAAAPEPTIDEK"], np.array([2], np.int32), np.full((1, 2), -1, np.int16), np.zeros((1, 2), np.float64))
    u = ext.unmix_spectra(r_nan, mt, db.residue_masses(), tol, 0.0, 20.0, False, 1)
    left_arr = np.asarray(u.left()); assert np.isfinite(left_arr[1]) and left_arr[1] > 0.0


def test_rough_search_skips_high_mz_wraparound_peaks() -> None:
    """Peaks at >= 8000 Da (or +16384 Da) must not wrap uint32 fixed-point m/z into valid fragment matches."""
    r_wrap = _mini_run(0, extra_mz=16700.0)
    db = ext.build_digest_db(["P0"], ["AAAAAPEPTIDEK"], 7, 35, 1, 3, False, False, False, 0, True, True, 1, [], [], 0, 0, 1)
    tol = ext.FragmentTolerance(20.0, 0.0, 0.0, 0.0)
    mt_empty = ext.MatchTable(np.empty(0, np.int32), [], np.empty(0, np.int32), np.zeros((0, 2), np.int16), np.zeros((0, 2), np.float64))
    u = ext.unmix_spectra(r_wrap, mt_empty, db.residue_masses(), tol, 0.0, 20.0, False, 1)
    st = ext.SearchSettings(20.0, 0.0, 20.0, 0.0, 0.0, 0.0, -1, 2, 2, 4, False, 5.0, 5.0, 0.0, (0.0, 0.0, 0.0, 0.0))
    rs = ext.rough_search(r_wrap, db, st, u, 1)
    for q in range(len(rs)):
        assert len(rs.candidates(q)) == 0



def test_directed_1aa_neighbour_sharing_absorbs_weaker_relative_and_preserves_parent() -> None:
    """Weaker 1-AA relative borrows stronger confident parent's protein; parent is NOT merged into weaker relative."""
    from cupella.fdr import infer_protein_groups
    rng = np.random.default_rng(7)
    n_base = 80
    n_pep = n_base + 2
    pnames = [f"P{i:03d}" for i in range(n_pep)]
    offs = np.arange(n_pep + 1, dtype=np.int64)
    pids = np.arange(n_pep, dtype=np.int32)
    il_map = {i: f"A{i:05d}PEPK" for i in range(n_base)}
    il_map[80] = "PEPTLDEAK"
    il_map[81] = "PEPTLDEGK"

    scores, ranks, ops = [], [], []
    for i in range(n_base):
        scores.append(10.0 + float(rng.normal(0, 0.2))); ranks.append(0); ops.append(i)
        for d in (1, 2, 3):
            scores.append(-5.0 + float(rng.normal(0, 0.2))); ranks.append(d); ops.append(i)
    scores += [12.0, -5.0, -5.0, -5.0, 6.0, -5.0, -5.0, -5.0]
    ranks  += [0, 1, 2, 3, 0, 1, 2, 3]
    ops    += [80, 80, 80, 80, 81, 81, 81, 81]

    sc_a = np.asarray(scores, np.float64); rk_a = np.asarray(ranks, np.int32); op_a = np.asarray(ops, np.int32)
    g_base = infer_protein_groups(sc_a, rk_a, op_a, offs, pids, pnames, 3, 1, pep_il_seqs=None)
    g_1aa  = infer_protein_groups(sc_a, rk_a, op_a, offs, pids, pnames, 3, 1, pep_il_seqs=il_map)

    assert "P081" in set(g_base.table["protein_group"])
    assert "P080" in set(g_1aa.table["protein_group"])
    assert "P081" not in set(g_1aa.table["protein_group"])
    assert g_1aa.group_of[81] == g_1aa.group_of[80]


def test_block_tree_evaluator_shared_child_and_nan_threshold_fallback_bit_exact() -> None:
    """Hand-built shared-child or NaN-threshold trees fall back cleanly to pointer walk and match exact traversal."""
    rng = np.random.default_rng(123)
    X_b = rng.normal(size=(128, 3)).astype(np.float32)
    X_d = np.zeros((128, 0), dtype=np.float32)
    idx = np.arange(128, dtype=np.int32)
    t_off = np.array([0, 5], np.int32)
    feat = np.array([0, 1, 1, -1, -1], np.int32)
    thr  = np.array([0.0, -0.5, 0.5, 0.0, 0.0], np.float64)
    val  = np.array([0.0, 0.0, 0.0, 1.5, -2.5], np.float64)
    left = np.array([1, 3, 3, -1, -1], np.int32)
    right = np.array([2, 4, 4, -1, -1], np.int32)
    is_l = np.array([0, 0, 0, 1, 1], np.uint8)
    ml   = np.array([1, 1, 1, 0, 0], np.uint8)
    got = ext.score_hgb_trees_indexed(X_b, X_d, idx, t_off, feat, thr, val, left, right, is_l, ml, 0.25, 1)
    ref = np.full(128, 0.25, dtype=np.float64)
    for i in range(128):
        n = 0
        while not is_l[n]:
            xv = float(X_b[i, feat[n]])
            n = int(left[n]) if (xv <= thr[n]) else int(right[n])
        ref[i] += val[n]
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-12)



def test_continuous_dia_fragment_competition_u_2_minus_u_and_ffi_bounds() -> None:
    """Zero-constant continuous spectral-cosine competition: u=1 unchanged, 0<u<1 scales excess by u*(2-u), u=0 demotes."""
    # Two distinct precursors in same (run=0, strip=0, RT=10.0) sharing fragment m/z=500.0; precursor 1 also has unclaimed m/z=600.0!
    scores = np.array([10.0, 6.0, 2.0, 0.0, -2.0], dtype=np.float64)
    prec_idx = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    pair_id = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    dr = np.zeros(5, dtype=np.int32)
    ridx = np.zeros(5, dtype=np.int32)
    sidx = np.zeros(5, dtype=np.int32)
    rt = np.array([10.0, 10.0, 10.0, 30.0, 40.0], dtype=np.float64)
    # prec 0: [500, 700] -> winner, claims 500 & 700
    # prec 1: [500, 600] -> 500 claimed, 600 unclaimed; equal areas & lib intensities -> u = 0.5 -> w = 0.5*(2-0.5) = 0.75!
    # prec 2: [500, 700] -> BOTH claimed -> u = 0 -> demoted below floor_sc - 1.0!
    fa = np.array([[100.0, 100.0], [100.0, 100.0], [100.0, 100.0], [100.0, 0.0], [100.0, 0.0]], dtype=np.float64)
    foff = np.array([0, 2, 4, 6, 8, 10], dtype=np.int32)
    fmz = np.array([500.0, 700.0, 500.0, 600.0, 500.0, 700.0, 800.0, 810.0, 900.0, 910.0], dtype=np.float64)
    fint = np.ones(10, dtype=np.float64)
    null_med = 0.0
    out = ext.compete_dia_fragments(
        scores, prec_idx, pair_id, dr, ridx, sidx, rt, fa, foff, fmz,
        np.array([20.0]), np.array([1.0]), 0.5, -2.0, 10.0, 0, 1, null_med, fint,
    )
    assert out[0] == pytest.approx(10.0)
    assert out[1] == pytest.approx(null_med + 0.75 * (6.0 - null_med), abs=1e-9)
    assert out[2] < -2.5
    # FFI bounds check: mismatched fint_lib raises ValueError
    with pytest.raises(ValueError, match="fint_lib"):
        ext.compete_dia_fragments(
            scores, prec_idx, pair_id, dr, ridx, sidx, rt, fa, foff, fmz,
            np.array([20.0]), np.array([1.0]), 0.5, -2.0, 10.0, 0, 1, null_med, np.ones(3, dtype=np.float64),
        )


def test_dia_positional_ptm_isomers_exempt_while_oxm_still_competes_and_scores_nonincreasing() -> None:
    """Positional PTM isomers (Delta_m == 0) must not steal each other's fragments, unmod vs Ox@M must still compete,
    scores below null_med must never increase, and short mod_seqs must raise ValueError."""
    from types import SimpleNamespace
    from cupella import engine, _cupella_ext as ext

    # Two positional phospho isomers (S2-Phos vs S5-Phos: exact same seq, z=2, pmz=600.25)
    # plus a distinct Ox@M (+15.9949 Da -> +8.00 Th) sharing the same two fragment peaks!
    lib = SimpleNamespace(
        n_prec=4,
        pair_id=np.array([0, 1, 2, 3], dtype=np.int32),
        decoy_rank=np.array([0, 0, 0, 0], dtype=np.int32),
        pep_seq=["ASIGSMK", "ASIGSMK", "ASIGSMK", "ASLGSMK"],
        mod_seq=["AS[+79.9663]IGSMK", "ASIGS[+79.9663]MK", "ASIGSM[+15.9949]K", "AS[+79.9663]LGSMK"],
        charge=np.array([2, 2, 2, 2], dtype=np.int32),
        precursor_mz=np.array([600.25, 600.25, 608.25, 600.25], dtype=np.float64),
        frag_offsets=np.array([0, 2, 4, 6, 8], dtype=np.int64),
        frag_mz=np.array([300.15, 450.25, 300.15, 450.25, 300.15, 450.25, 300.15, 450.25], dtype=np.float64),
        frag_int=np.ones(8, dtype=np.float64),
    )
    scores = np.array([10.0, 8.0, 6.0, 7.0], dtype=np.float64)
    prec_idx = np.array([0, 1, 2, 3], dtype=np.int32)
    out = engine._compete_dia_fragments(
        scores=scores,
        prec_idx=prec_idx,
        pair_id=np.array([0, 1, 2, 3], dtype=np.int32),
        decoy_rank=np.array([0, 0, 0, 0], dtype=np.int32),
        run_idx=np.array([0, 0, 0, 0], dtype=np.int32),
        rt_apex=np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float32),
        frag_areas=np.array([[1000.0, 1000.0], [1000.0, 1000.0], [1000.0, 1000.0], [1000.0, 1000.0]], dtype=np.float32),
        library=lib,
        run_strip_lo=[np.array([580.0], dtype=np.float64)],
        run_ms2_tol_ppm=np.array([20.0], dtype=np.float64),
        run_rt_tol_min=np.array([1.0], dtype=np.float64),
        n_threads=1,
    )
    # Positional phospho isomer 1 retains exact score (8.0); BOTH distinct-mass Ox@M (2) AND I<->L ortholog (3) are demoted!
    assert out[1] == pytest.approx(8.0), f"Positional isomer demoted: {out}"
    assert out[2] < 5.5, f"Distinct-mass Ox@M not competed below floor_sc=6.0: {out}"
    assert out[3] < 5.5, f"Distinct I<->L sequence ortholog not competed below floor_sc=6.0: {out}"

    # Strictly non-increasing when score < null_med (e.g. <50 decoys, sc_cut = -inf, winner at +5 claims 1 of 2 peaks of loser at -5)
    sc_low = np.array([5.0, -5.0], dtype=np.float64)
    res_low = np.asarray(ext.compete_dia_fragments(
        sc_low, np.array([0, 1], np.int32), np.array([0, 1], np.int32), np.array([0, 0], np.int32),
        np.array([0, 0], np.int32), np.array([0, 0], np.int32), np.array([10.0, 10.0], np.float32),
        np.array([[100.0, 100.0], [100.0, 100.0]], np.float32),
        np.array([0, 2, 4], np.int64), np.array([300.1, 400.1, 300.1, 500.1], np.float64),
        np.array([20.0]), np.array([1.0]), -1e9, -5.0, 5.0, 0, 1, 0.0, np.ones(4, np.float64),
    ))
    assert res_low[1] <= -5.0 + 1e-12, f"Score below null_med was raised: {res_low}"

    # Short mod_seqs must raise ValueError rather than silently skipping library entries
    with pytest.raises(ValueError, match="mod_seqs"):
        ext.compete_dia_fragments(
            sc_low, np.array([0, 1], np.int32), np.array([0, 1], np.int32), np.array([0, 0], np.int32),
            np.array([0, 0], np.int32), np.array([0, 0], np.int32), np.array([10.0, 10.0], np.float32),
            np.array([[100.0, 100.0], [100.0, 100.0]], np.float32),
            np.array([0, 2, 4], np.int64), np.array([300.1, 400.1, 300.1, 500.1], np.float64),
            np.array([20.0]), np.array([1.0]), -1e9, -5.0, 5.0, 0, 1, 0.0, np.ones(4, np.float64),
            ["ONLY_ONE_ENTRY"],
        )



def test_spectrum_models_agreement_mismatched_unmixed_refused(tmp_path: Path) -> None:
    """SpectrumModels.agreement must reject an Unmixed object whose claimed length disagrees with the run."""
    from cupella import _cupella_ext as ext
    m1 = tmp_path / "r1.mgf"
    m1.write_text("BEGIN IONS\nTITLE=s1\nSCANS=1\nRTINSECONDS=30\nPEPMASS=500.0 1000\nCHARGE=2+\n250.1 100\n350.2 200\nEND IONS\n")
    m2 = tmp_path / "r2.mgf"
    m2.write_text("BEGIN IONS\nTITLE=s1\nSCANS=1\nRTINSECONDS=30\nPEPMASS=500.0 1000\nCHARGE=2+\n250.1 100\n350.2 200\n450.3 300\nEND IONS\n")
    r1 = ext.read_mgf(str(m1))
    r2 = ext.read_mgf(str(m2))
    db = ext.build_digest_db(["P0"], ["AAAAAPEPTIDEK"], 7, 35, 1, 3, False, False, False, 0, True, True, 1, [], [], 0, 0, 1)
    tol = ext.FragmentTolerance(20.0, 0.0, 0.0, 0.0)
    mt = ext.MatchTable(np.array([0], np.int32), ["AAAAAPEPTIDEK"], np.array([2], np.int32), np.full((1, 2), -1, np.int16), np.zeros((1, 2), np.float64))
    models = ext.fit_spectrum_models(r1, mt, np.array([1], np.uint8), np.array([1], np.uint8), np.array([0], np.int32), 2, db.residue_masses(), tol, 1)
    u2 = ext.Unmixed(r2, [0], [2], [500.0])
    with pytest.raises(ValueError, match="peak count"):
        models.agreement(r1, mt, np.array([0], np.int32), u2, 1)


def test_libfree_dia_unmodified_only_controls_false_oxm_at_10th_and_40th(tmp_path: Path) -> None:
    """Single deterministic-seed regression check (one fixed draw per width: 10 Th and 40 Th) verifying <=1.5% false Ox@M on unmodified-only synthetic DIA.

    Directly reproduces the two fragment-competition defects (decoy-only threshold + symmetric theoretical b/y ion
    claiming); fails on the pre-fix tree and passes once both fixes are active.
    """
    import cupella
    from cupella import _cupella_ext as ext
    from test_mixture import C13, _fasta, _fragments, _Mzml, _peptides

    rng_base = np.random.default_rng(1)
    peptides = _peptides(rng_base, 5000)
    present = [peptides[i] for i in np.sort(rng_base.choice(len(peptides), 2000, replace=False))]
    fa = tmp_path / "unmod_only.fasta"
    _fasta(fa, peptides)
    irts = np.asarray(ext.analytical_irts(present), dtype=np.float64)
    charges = np.where(rng_base.random(len(present)) < 0.7, 2, 3)
    pmzs = np.array([_fragments(p, int(c))[2] for p, c in zip(present, charges)], dtype=np.float64)
    n_cycles = 220
    apex = 12.0 + (n_cycles - 24.0) * (np.argsort(np.argsort(irts)) + 0.5) / irts.size + rng_base.normal(0.0, 4.0, irts.size)
    amount = np.exp(rng_base.normal(7.0, 0.9, irts.size))

    for width in (10.0, 40.0):
        rng = np.random.default_rng(700 + int(width))
        windows = [(400.0 + width * k, 400.0 + width * (k + 1)) for k in range(int(round(600.0 / width)))]
        mw = _Mzml()
        for cy in range(n_cycles):
            rt = cy * 0.05
            near = np.flatnonzero(np.abs(apex - cy) < 7.0)
            height = amount[near] * np.exp(-0.5 * ((apex[near] - cy) / 1.8) ** 2)
            m1 = [rng.uniform(380.0, 1020.0, 150)]
            i1 = [rng.exponential(60.0, 150)]
            for j, a in zip(near.tolist(), height.tolist()):
                m1.append((pmzs[j] + np.arange(4) * C13 / charges[j]) * (1.0 + rng.normal(0.0, 2.0, 4) * 1e-6))
                i1.append(a * 5.0 * np.array([1.0, 0.7, 0.3, 0.1]))
            mw.survey(rt, np.concatenate(m1), np.concatenate(i1))
            for wi, (wlo, whi) in enumerate(windows):
                mz = [rng.uniform(150.0, 1800.0, 120)]
                iv = [rng.exponential(6.0, 120)]
                for j, a in zip(near.tolist(), height.tolist()):
                    if wlo <= pmzs[j] < whi and a > 5.0:
                        fmz, share, _ = _fragments(present[j], int(charges[j]))
                        cnt = rng.poisson(a * share)
                        on = cnt > 0
                        if on.any():
                            mz.append(fmz[on] * (1.0 + rng.normal(0.0, 3.0, int(on.sum())) * 1e-6))
                            iv.append(cnt[on] * 10.0)
                mw.fragment(rt + 0.001 * (wi + 1), 0.5 * (wlo + whi), 0, 0.5 * (whi - wlo), np.concatenate(mz), np.concatenate(iv))
        mzml = tmp_path / f"unmod_only_{int(width)}th.mzML"
        mw.write(mzml)
        res = cupella.search(mzml, fa, threads=4)
        ps = res.psms[res.psms["is_target"] & (res.psms["precursor_q"] <= 0.01)].drop_duplicates("prec_idx")
        n_called = len(ps)
        assert n_called >= 500, f"{width} Th: expected >= 500 called unmodified precursors, got {n_called}"
        n_ox = int(ps["mod_sequence"].astype(str).str.contains("UniMod:35|Oxidation", regex=True).sum())
        ox_share = n_ox / max(1, n_called)
        assert ox_share <= 0.015, f"{width} Th unmodified-only DIA: false Ox@M share {ox_share:.3%} ({n_ox}/{n_called}) exceeds 1.5%!"
