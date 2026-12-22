"""Tests for chromatographic XIC-weighted DIA-PTM site localization (chimeric interference rejection)."""
from __future__ import annotations

import numpy as np

from cupella import _cupella_ext as ext
from cupella.ptm import score_phospho_psms_raw
from test_custom_mods_and_tmt import _theo_by_peaks


def test_xic_weighted_dia_ptm_rejects_chimeric_interference() -> None:
    """Inject a huge flat/off-apex chimeric fragment signal at rt_apex supporting WRONG site 7
    while the true peptide (phospho at site 3) elutes as a clean Gaussian across 9 scans.
    Raw single-apex scoring is fooled by the chimeric peaks; XIC co-elution filtering rejects
    them (corr <= 0) and recovers true site 3 cleanly!"""
    seq = "AAASVVVSAAAAR"  # S at 0-based pos 3 (true!) and pos 7 (wrong chimeric site!)
    ph = 79.966331
    _, mzs_true = _theo_by_peaks(seq, pos_mods={3: ph})
    _, mzs_wrong = _theo_by_peaks(seq, pos_mods={7: ph})
    # Separate shared backbone ions from site-determining ions
    s_true = set(round(m, 4) for m in mzs_true)
    s_wrong = set(round(m, 4) for m in mzs_wrong)
    shared = sorted(s_true & s_wrong)
    det_true = sorted(s_true - s_wrong)
    det_wrong = sorted(s_wrong - s_true)
    assert len(shared) >= 4 and len(det_true) >= 4 and len(det_wrong) >= 4

    # 9 consecutive DIA window scans: true peptide elutes as Gaussian peaking at scan 4
    n_scans = 9
    g_true = np.exp(-0.5 * ((np.arange(n_scans) - 4.0) / 1.5) ** 2)
    # Chimeric co-isolated interferer peaks at scan 0 (monotonically falling -> negative corr with true apex!)
    g_chim = np.exp(-0.5 * ((np.arange(n_scans) - 0.0) / 2.0) ** 2) + 0.8

    offs = [0]; mzs_all = []; ints_all = []
    for k in range(n_scans):
        pm, pi = [], []
        for m in shared:
            pm.append(m); pi.append(float(5000.0 * g_true[k]))
        for m in det_true[:3]:
            # Partial true site-determining ions co-eluting with backbone!
            pm.append(m); pi.append(float(600.0 * g_true[k]))
        for m in det_wrong:
            # Massive chimeric interference ions (10x brighter at scan 4!) with non-co-eluting profile!
            pm.append(m); pi.append(float(6000.0 * g_chim[k]))
        ord_p = np.argsort(pm)
        mzs_all.extend(np.asarray(pm)[ord_p].tolist())
        ints_all.extend(np.asarray(pi)[ord_p].tolist())
        offs.append(len(mzs_all))

    run = ext.from_arrays(
        np.asarray(offs, dtype=np.int64), np.asarray(mzs_all, dtype=np.float64),
        np.asarray(ints_all, dtype=np.float32), np.arange(1, n_scans + 1, dtype=np.int32),
        np.full(n_scans, 2, dtype=np.uint8), np.linspace(10.0, 10.8, n_scans, dtype=np.float32),
        np.full(n_scans, 600.0, dtype=np.float64), np.full(n_scans, 590.0), np.full(n_scans, 610.0),
        np.full(n_scans, 2, dtype=np.int32),
    )
    req = {
        "run_id": "r1", "spec_idx": 4, "scan_num": 5, "sequence": seq, "proteins": "P1",
        "is_target": True, "pair_id": 0, "decoy_rank": 0, "charge": 2, "k_phospho": 1,
        "fixed_var_pos": [], "fixed_var_mass": [], "base_score": 50.0,
    }
    # 1. Raw apex scoring gets fooled by the 10x brighter wrong-site chimeric peaks!
    raw_res = score_phospho_psms_raw(ext, run, [req], 20.0, 0.0015, 0.0, 0.0, include_pala_decoy=False, static_carbam_c=True)[0]
    raw_best = list(raw_res["isomer_sites"][int(np.argmax(raw_res["ll"]))])
    assert raw_best == [7], f"Expected chimeric peak to fool raw apex, got {raw_best}"

    # 2. XIC-weighted DIA-PTM eliminates the chimeric interference and recovers true site 3 cleanly!
    xic_run = ext.build_xic_filtered_dia_ptm_run(
        run, [4], [seq], [2], [1], [[]], [[]], [0], [list(range(n_scans))],
        20.0, 0.0, 3, False, True, 2,
    )
    req_x = dict(req, spec_idx=0)
    xic_res = score_phospho_psms_raw(ext, xic_run, [req_x], 20.0, 0.0015, 0.0, 0.0, include_pala_decoy=False, static_carbam_c=True)[0]
    ll_x = np.asarray(xic_res["ll"], dtype=np.float64)
    xic_best = list(xic_res["isomer_sites"][int(np.argmax(ll_x))])
    assert xic_best == [3], f"Expected XIC filter to recover true site [3], got {xic_best}"
    assert float(ll_x[int(np.argmax(ll_x))]) - float(np.sort(ll_x)[-2]) > 15.0

    # 3. 1t == 4t bit-for-bit identical!
    xic_r1 = ext.build_xic_filtered_dia_ptm_run(run, [4], [seq], [2], [1], [[]], [[]], [0], [list(range(n_scans))], 20.0, 0.0, 3, False, True, 1)
    xic_r4 = ext.build_xic_filtered_dia_ptm_run(run, [4], [seq], [2], [1], [[]], [[]], [0], [list(range(n_scans))], 20.0, 0.0, 3, False, True, 4)
    z1, i1 = xic_r1.spectrum_peaks(0); z4, i4 = xic_r4.spectrum_peaks(0)
    assert np.array_equal(z1, z4) and np.array_equal(i1, i4)


def test_xic_dia_ptm_edge_cases_short_flat_and_no_shared() -> None:
    # (a) Short window (n_scans == 2 < 5): falls back cleanly to raw apex with 0 NaN/Inf
    run2 = ext.from_arrays(
        np.array([0, 2, 4], dtype=np.int64),
        np.array([300.1, 450.2, 300.1, 450.2], dtype=np.float64),
        np.array([1000.0, 2000.0, 1000.0, 2000.0], dtype=np.float32),
        np.array([1, 2], dtype=np.int32), np.array([2, 2], dtype=np.uint8),
        np.array([10.0, 10.1], dtype=np.float32), np.array([500.0, 500.0]),
        np.array([490.0, 490.0]), np.array([510.0, 510.0]), np.array([2, 2], dtype=np.int32),
    )
    xr2 = ext.build_xic_filtered_dia_ptm_run(run2, [0], ["AAASVVVSAAAAR"], [2], [1], [[]], [[]], [0], [[0, 1]], 20.0, 0.0, 3, False, True, 2)
    z, i = xr2.spectrum_peaks(0)
    assert len(z) == 2 and np.all(np.isfinite(z)) and np.all(np.isfinite(i))

    # (b) Flat zero-variance 7-scan XIC & (c) 0 shared backbone ions (S at pos 0 and pos L-1): both fall back cleanly
    offs = [0]; mz = []; inten = []
    for _ in range(7):
        mz.extend([300.1, 450.2, 600.3]); inten.extend([500.0, 500.0, 500.0]); offs.append(len(mz))
    run7 = ext.from_arrays(
        np.asarray(offs, dtype=np.int64), np.asarray(mz, dtype=np.float64), np.asarray(inten, dtype=np.float32),
        np.arange(1, 8, dtype=np.int32), np.full(7, 2, dtype=np.uint8), np.linspace(10.0, 10.6, 7, dtype=np.float32),
        np.full(7, 500.0), np.full(7, 490.0), np.full(7, 510.0), np.full(7, 2, dtype=np.int32),
    )
    xr7 = ext.build_xic_filtered_dia_ptm_run(
        run7, [3, 3], ["AAASVVVSAAAAR", "SVVVVVVS"], [2, 2], [1, 1], [[], []], [[], []],
        [0, 0], [list(range(7))], 20.0, 0.0, 3, False, True, 2,
    )
    for k in (0, 1):
        zk, ik = xr7.spectrum_peaks(k)
        assert len(zk) == 3 and np.all(np.isfinite(zk)) and np.all(np.isfinite(ik))


def test_xic_weighted_dia_ptm_handles_nonzero_instrument_mass_shift() -> None:
    """Regression test for double shift_ppm bug: when observed MS2 peaks are shifted by +15 ppm
    (exceeding tol_ppm=10 ppm), theoretical backbone ions must be shifted by +15 ppm while
    observed apex peak queries across neighboring scans must NOT be shifted a second time."""
    seq = "AAASVVVSAAAAR"
    ph = 79.966331
    shift_ppm = 15.0
    tol_ppm = 10.0
    scale = 1.0 + shift_ppm * 1e-6
    _, mzs_true = _theo_by_peaks(seq, pos_mods={3: ph})
    _, mzs_wrong = _theo_by_peaks(seq, pos_mods={7: ph})
    s_true = set(round(m, 4) for m in mzs_true)
    s_wrong = set(round(m, 4) for m in mzs_wrong)
    shared = sorted(s_true & s_wrong)
    det_true = sorted(s_true - s_wrong)
    det_wrong = sorted(s_wrong - s_true)

    n_scans = 9
    g_true = np.exp(-0.5 * ((np.arange(n_scans) - 4.0) / 1.5) ** 2)
    g_chim = np.exp(-0.5 * ((np.arange(n_scans) - 0.0) / 2.0) ** 2) + 0.8
    offs = [0]; mzs_all = []; ints_all = []
    for k in range(n_scans):
        pm, pi = [], []
        for m in shared:
            pm.append(m * scale); pi.append(float(5000.0 * g_true[k]))
        for m in det_true[:3]:
            pm.append(m * scale); pi.append(float(600.0 * g_true[k]))
        for m in det_wrong:
            pm.append(m * scale); pi.append(float(6000.0 * g_chim[k]))
        ord_p = np.argsort(pm)
        mzs_all.extend(np.asarray(pm)[ord_p].tolist())
        ints_all.extend(np.asarray(pi)[ord_p].tolist())
        offs.append(len(mzs_all))

    run = ext.from_arrays(
        np.asarray(offs, dtype=np.int64), np.asarray(mzs_all, dtype=np.float64),
        np.asarray(ints_all, dtype=np.float32), np.arange(1, n_scans + 1, dtype=np.int32),
        np.full(n_scans, 2, dtype=np.uint8), np.linspace(10.0, 10.8, n_scans, dtype=np.float32),
        np.full(n_scans, 600.0), np.full(n_scans, 590.0), np.full(n_scans, 610.0), np.full(n_scans, 2, dtype=np.int32),
    )
    xic_run = ext.build_xic_filtered_dia_ptm_run(
        run, [4], [seq], [2], [1], [[]], [[]], [0], [list(range(n_scans))],
        tol_ppm, shift_ppm, 3, False, True, 2,
    )
    req_x = {
        "run_id": "r1", "spec_idx": 0, "scan_num": 5, "sequence": seq, "proteins": "P1",
        "is_target": True, "pair_id": 0, "decoy_rank": 0, "charge": 2, "k_phospho": 1,
        "fixed_var_pos": [], "fixed_var_mass": [], "base_score": 50.0,
    }
    xic_res = score_phospho_psms_raw(ext, xic_run, [req_x], tol_ppm, 0.0015, shift_ppm, 0.0, include_pala_decoy=False, static_carbam_c=True)[0]
    ll_x = np.asarray(xic_res["ll"], dtype=np.float64)
    assert list(xic_res["isomer_sites"][int(np.argmax(ll_x))]) == [3]
    assert float(ll_x[int(np.argmax(ll_x))]) - float(np.sort(ll_x)[-2]) > 15.0


def test_dia_ptm_spec_idx_stays_aligned_when_prior_request_is_skipped() -> None:
    """Regression test: if score_phospho_psms_raw skips request 0 (e.g. k_phospho=4 > 3),
    subsequent returned records must retain their own original spec_idx rather than shifting by -1."""
    seq = "AAASVVVSAAAAR"
    _, mzs = _theo_by_peaks(seq, pos_mods={3: 79.966331})
    mzs_s = sorted(mzs)
    run = ext.from_arrays(
        np.array([0, len(mzs_s), 2 * len(mzs_s)], dtype=np.int64),
        np.asarray(mzs_s + mzs_s, dtype=np.float64),
        np.full(2 * len(mzs_s), 5000.0, dtype=np.float32),
        np.array([11, 22], dtype=np.int32), np.array([2, 2], dtype=np.uint8),
        np.array([10.0, 12.0], dtype=np.float32), np.array([600.0, 600.0]),
        np.array([590.0, 590.0]), np.array([610.0, 610.0]), np.array([2, 2], dtype=np.int32),
    )
    reqs_d = [
        {"run_id": "r1", "spec_idx": 0, "scan_num": 11, "sequence": "AAAASSTTYK", "proteins": "P0",
         "is_target": True, "pair_id": 0, "decoy_rank": 0, "charge": 2, "k_phospho": 4,
         "fixed_var_pos": [], "fixed_var_mass": [], "base_score": 40.0},
        {"run_id": "r1", "spec_idx": 1, "scan_num": 22, "sequence": seq, "proteins": "P1",
         "is_target": True, "pair_id": 1, "decoy_rank": 0, "charge": 2, "k_phospho": 1,
         "fixed_var_pos": [], "fixed_var_mass": [], "base_score": 50.0},
    ]
    reqs_xic = [dict(r, spec_idx=i) for i, r in enumerate(reqs_d)]
    raw_ptm = score_phospho_psms_raw(ext, run, reqs_xic, 20.0, 0.0015, 0.0, 0.0, include_pala_decoy=False, static_carbam_c=True)
    assert len(raw_ptm) == 1
    for item in raw_ptm:
        item["row"]["spec_idx"] = int(reqs_d[int(item["row"]["spec_idx"])]["spec_idx"])
    assert raw_ptm[0]["row"]["spec_idx"] == 1 and raw_ptm[0]["row"]["scan_num"] == 22


def test_xic_weighted_dia_ptm_staggered_overlapping_windows() -> None:
    """Regression test: overlapping staggered DIA windows (20 Th windows offset by 10 Th) must
    extract each precursor's XIC from its own isolation strip via req_win_idx rather than the
    last strip writing spec_win[s]."""
    seq = "AAASVVVSAAAAR"
    ph = 79.966331
    _, mzs_true = _theo_by_peaks(seq, pos_mods={3: ph})
    _, mzs_wrong = _theo_by_peaks(seq, pos_mods={7: ph})
    s_true = set(round(m, 4) for m in mzs_true)
    s_wrong = set(round(m, 4) for m in mzs_wrong)
    shared = sorted(s_true & s_wrong)
    det_true = sorted(s_true - s_wrong)
    det_wrong = sorted(s_wrong - s_true)

    # 9 cycles x 2 staggered strips: strip 0 = [0,2,4,...,16] (carries peptide),
    # strip 1 = [0,1,2,3,...,17] (overlaps even scans + empty odd scans where peptide is absent!)
    n_cyc = 9
    g_true = np.exp(-0.5 * ((np.arange(n_cyc) - 4.0) / 1.5) ** 2)
    g_chim = np.exp(-0.5 * ((np.arange(n_cyc) - 0.0) / 2.0) ** 2) + 0.8
    offs = [0]; mzs_all = []; ints_all = []
    for k in range(n_cyc):
        pm, pi = [], []
        for m in shared: pm.append(m); pi.append(float(5000.0 * g_true[k]))
        for m in det_true[:3]: pm.append(m); pi.append(float(600.0 * g_true[k]))
        for m in det_wrong: pm.append(m); pi.append(float(6000.0 * g_chim[k]))
        ord_p = np.argsort(pm)
        mzs_all.extend(np.asarray(pm)[ord_p].tolist())
        ints_all.extend(np.asarray(pi)[ord_p].tolist())
        offs.append(len(mzs_all))
        # Interleaved odd scan in overlapping strip 1 without this precursor (chimera only!)
        mzs_all.append(250.0); ints_all.append(10.0); offs.append(len(mzs_all))

    n_sc = 2 * n_cyc
    run = ext.from_arrays(
        np.asarray(offs, dtype=np.int64), np.asarray(mzs_all, dtype=np.float64),
        np.asarray(ints_all, dtype=np.float32), np.arange(1, n_sc + 1, dtype=np.int32),
        np.full(n_sc, 2, dtype=np.uint8), np.linspace(10.0, 11.7, n_sc, dtype=np.float32),
        np.full(n_sc, 665.0), np.full(n_sc, 655.0), np.full(n_sc, 675.0), np.full(n_sc, 2, dtype=np.int32),
    )
    strip0 = list(range(0, n_sc, 2))   # true strip for precursor < 675 Th
    strip1 = list(range(n_sc))          # overlapping strip written LAST (would overwrite spec_win!)
    xic_run = ext.build_xic_filtered_dia_ptm_run(
        run, [8], [seq], [2], [1], [[]], [[]], [0], [strip0, strip1],
        20.0, 0.0, 3, False, True, 2,
    )
    req_x = {
        "run_id": "r1", "spec_idx": 0, "scan_num": 9, "sequence": seq, "proteins": "P1",
        "is_target": True, "pair_id": 0, "decoy_rank": 0, "charge": 2, "k_phospho": 1,
        "fixed_var_pos": [], "fixed_var_mass": [], "base_score": 50.0,
    }
    res = score_phospho_psms_raw(ext, xic_run, [req_x], 20.0, 0.0015, 0.0, 0.0, include_pala_decoy=False, static_carbam_c=True)[0]
    ll = np.asarray(res["ll"], dtype=np.float64)
    assert list(res["isomer_sites"][int(np.argmax(ll))]) == [3]
    assert float(ll[int(np.argmax(ll))]) - float(np.sort(ll)[-2]) > 15.0


def test_xic_r_delta_preserves_censored_apex_only_true_ion() -> None:
    """Derived r / r_delta(C) normalization must preserve 100% intensity (w == 1.0) of a
    detector-threshold-censored apex-only true site ion while rejecting flat background (w == 0)."""
    seq = "AAASVVVSAAAAR"
    ph = 79.966331
    _, mzs_true = _theo_by_peaks(seq, pos_mods={3: ph})
    _, mzs_wrong = _theo_by_peaks(seq, pos_mods={7: ph})
    shared = sorted(set(round(m, 4) for m in mzs_true) & set(round(m, 4) for m in mzs_wrong))
    det_t = sorted(set(round(m, 4) for m in mzs_true) - set(round(m, 4) for m in mzs_wrong))[0]
    flat_mz = 777.7777
    n_scans = 7
    g = np.exp(-0.5 * ((np.arange(n_scans) - 3.0) / 1.4) ** 2)
    offs = [0]; mzs_all = []; ints_all = []
    for k in range(n_scans):
        pm = list(shared) + [flat_mz]
        pi = [float(5000.0 * g[k])] * len(shared) + [2000.0]
        if k == 3:
            # Threshold-censored apex-only true ion (0 on all shoulder scans!)
            pm.append(det_t); pi.append(800.0)
        ord_i = np.argsort(pm)
        mzs_all.extend(np.asarray(pm)[ord_i].tolist())
        ints_all.extend(np.asarray(pi)[ord_i].tolist())
        offs.append(len(mzs_all))
    run = ext.from_arrays(
        np.asarray(offs, np.int64), np.asarray(mzs_all, np.float64), np.asarray(ints_all, np.float32),
        np.arange(1, n_scans + 1, dtype=np.int32), np.full(n_scans, 2, dtype=np.uint8),
        np.linspace(10.0, 10.6, n_scans, dtype=np.float32),
        np.full(n_scans, 600.0), np.full(n_scans, 590.0), np.full(n_scans, 610.0), np.full(n_scans, 2, dtype=np.int32),
    )
    xr = ext.build_xic_filtered_dia_ptm_run(run, [3], [seq], [2], [1], [[]], [[]], [0], [list(range(n_scans))], 20.0, 0.0, 3, False, True, 2)
    z, inten = xr.spectrum_peaks(0)
    # Threshold-censored apex-only ion preserved at exact 100% intensity (800.0), flat background rejected!
    m_det = np.abs(z - det_t) < 0.01
    assert m_det.any() and abs(float(inten[m_det][0]) - 800.0) < 1e-2
    assert not np.any(np.abs(z - flat_mz) < 0.01)


def test_xic_r_delta_exact_on_nonzero_baseline_trace() -> None:
    """Verify r(delta, C) / r_delta(C) == 1.0 to float32 precision even when consensus backbone
    C_raw has a non-zero baseline (e.g. [1, 2, 10, 2, 1]), proving exact mean-centered algebra."""
    seq = "AAASVVVSAAAAR"
    ph = 79.966331
    _, mzs_true = _theo_by_peaks(seq, pos_mods={3: ph})
    _, mzs_wrong = _theo_by_peaks(seq, pos_mods={7: ph})
    shared = sorted(set(round(m, 4) for m in mzs_true) & set(round(m, 4) for m in mzs_wrong))
    det_t = sorted(set(round(m, 4) for m in mzs_true) - set(round(m, 4) for m in mzs_wrong))[0]
    c_raw = [1000.0, 2000.0, 10000.0, 2000.0, 1000.0]  # non-zero baseline!
    offs = [0]; mzs_all = []; ints_all = []
    for k, cv in enumerate(c_raw):
        pm = list(shared); pi = [cv] * len(shared)
        if k == 2: pm.append(det_t); pi.append(1234.5)
        ord_i = np.argsort(pm)
        mzs_all.extend(np.asarray(pm)[ord_i].tolist())
        ints_all.extend(np.asarray(pi)[ord_i].tolist())
        offs.append(len(mzs_all))
    run = ext.from_arrays(
        np.asarray(offs, np.int64), np.asarray(mzs_all, np.float64), np.asarray(ints_all, np.float32),
        np.arange(1, 6, dtype=np.int32), np.full(5, 2, dtype=np.uint8),
        np.linspace(10.0, 10.4, 5, dtype=np.float32),
        np.full(5, 600.0), np.full(5, 590.0), np.full(5, 610.0), np.full(5, 2, dtype=np.int32),
    )
    xr = ext.build_xic_filtered_dia_ptm_run(run, [2], [seq], [2], [1], [[]], [[]], [0], [list(range(5))], 20.0, 0.0, 2, False, True, 2)
    z, inten = xr.spectrum_peaks(0)
    m_det = np.abs(z - det_t) < 0.01
    assert m_det.any() and abs(float(inten[m_det][0]) - 1234.5) < 1e-3
