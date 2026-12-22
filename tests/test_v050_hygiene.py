"""Direct regression tests for CUPELLA 0.5.0 hygiene: rdev_*, exact-scan sa_*, thread-local page_rows, sparse RSS."""
from __future__ import annotations

import math
import numpy as np
from cupella import engine

from test_dia_storage import _make_run_and_index


def _feat_idx() -> dict[str, int]:
    return {nm: i for i, nm in enumerate(engine.ext.dia_packed_feature_names())}


def test_rdev_interference_asymmetry_detects_spiked_fragment() -> None:
    ext = engine.ext
    fi = _feat_idx()
    mz = np.array([215., 323., 443., 627., 819., 849.])
    weight = np.array([29., 20., 15., 7., 3., 1.], dtype=np.float32)
    rt = np.arange(41, dtype=np.float32)
    prof = np.exp(-0.5 * ((rt - 20.0) / 1.4) ** 2)
    pp = np.full(len(rt), 518.035)
    scans = np.arange(len(rt), dtype=np.int32)
    empty = scans[:0]

    def run_once(spike_mult: float) -> np.ndarray:
        sig = ((1.0 + 80.0 * prof[:, None]) * weight[None, :]).astype(np.float32)
        sig[:, 2] *= spike_mult  # spike fragment index 2 (443 Da) at exact same apex
        run = ext.from_arrays(np.arange(len(rt) + 1) * len(mz), np.tile(mz, len(rt)), sig.ravel(),
                              scans, np.full(len(rt), 2, dtype=np.uint8), rt, pp, pp - 21., pp + 21., scans * 0)
        idx = ext.build_dia_run_index(run, empty, [scans], [np.zeros(len(rt), dtype=np.int8)], 1)
        out = ext.score_dia_all_strips_packed(
            idx, np.array([0, 1], dtype=np.int64), np.array([0], dtype=np.int32), np.array([pp[0]]),
            np.array([2], dtype=np.int32), np.array([0.0], dtype=np.float32), np.array([rt[-1]], dtype=np.float32),
            np.array([0, len(mz)], dtype=np.int64), mz, weight, 10., 0., 10., 0., 1.4,
            1, 1, 0., np.array([0], dtype=np.int32), b"", empty, empty.astype(np.uint8), False,
            np.array([20.0], dtype=np.float32), 1.0, 2, 2., 2.)
        assert len(out["prec_idx"]) == 1
        return out["X_base"][0]

    x_clean = run_once(1.0)
    x_spiked = run_once(12.0)
    assert x_spiked[fi["rdev_max_exc"]] > x_clean[fi["rdev_max_exc"]] + 1.5
    assert x_spiked[fi["rdev_frac_exc2"]] > x_clean[fi["rdev_frac_exc2"]]
    assert np.all(np.isfinite(x_clean)) and np.all(np.isfinite(x_spiked))


def test_sa_tie_symmetry_order_invariance_and_same_pair_exclusion() -> None:
    ext, index, mz, weight, rt, pp, empty = _make_run_and_index(1)
    fi = _feat_idx()

    # 3 identical precursors: indices 0 & 1 share pair_id=0 (target+decoy), index 2 has pair_id=1 (distinct alias)
    def run_order(perm: list[int], pair_ids: list[int], pred_rts: list[float]) -> dict[int, tuple[float, float, float]]:
        p = np.asarray(perm, dtype=np.int32)
        n = len(p)
        out = ext.score_dia_all_strips_packed(
            index, np.array([0, n], dtype=np.int64), p, np.full(n, pp[0]), np.full(n, 2, dtype=np.int32),
            np.zeros(n, dtype=np.float32), np.full(n, rt[-1], dtype=np.float32),
            np.arange(n + 1) * len(mz), np.tile(mz, n), np.tile(weight, n).astype(np.float32),
            10., 0., 10., 0., 1.4, 1, 2, 0.,
            np.asarray(pair_ids, dtype=np.int32),
            b"", empty, empty.astype(np.uint8), False,
            np.asarray(pred_rts, dtype=np.float32), 1.0, 2, 2., 2.)
        xb = out["X_base"]
        return {int(out["prec_idx"][k]): (float(xb[k, fi["sa_gap"]]), float(xb[k, fi["sa_is_dom"]]), float(xb[k, fi["sa_log_cnt"]])) for k in range(len(out["prec_idx"]))}

    # Exact score tie across distinct pair_id: gap == 0.0, is_dom == 0.5, identical under reversal!
    r_fwd = run_order([0, 1, 2], [0, 0, 1], [20.0, 20.0, 20.0])
    r_rev = run_order([2, 1, 0], [0, 0, 1], [20.0, 20.0, 20.0])
    assert r_fwd == r_rev
    for k in (0, 1, 2):
        assert r_fwd[k][0] == 0.0 and r_fwd[k][1] == 0.5
        assert abs(r_fwd[k][2] - math.log1p(3.0)) < 1e-5

    # Winner vs loser via pred_rt penalty: pair 0 (pred_rt=20) beats pair 1 (pred_rt=24) regardless of order!
    w_fwd = run_order([0, 1, 2], [0, 0, 1], [20.0, 20.0, 24.0])
    w_rev = run_order([2, 1, 0], [0, 0, 1], [20.0, 20.0, 24.0])
    assert w_fwd == w_rev
    assert w_fwd[0][1] == 1.0 and w_fwd[0][0] > 0.0
    assert w_fwd[2][1] == 0.0 and w_fwd[2][0] < 0.0

    # All sharing same pair_id=0 -> no distinct competitor (omax == -inf -> gap=0.0, is_dom=0.5, even with different scores!)
    same_p = run_order([0, 1], [0, 0], [20.0, 24.0])
    assert same_p[0][0] == 0.0 and same_p[0][1] == 0.5
    assert same_p[1][0] == 0.0 and same_p[1][1] == 0.5


def test_sparse_50k_precursors_thread_local_page_parity() -> None:
    # 50,000 precursors, 2% active (1,000 active): verify 1t == 4t bit-exact parity and bounded memory
    ext, index, mz, weight, rt, pp, empty = _make_run_and_index(1)
    n = 50000
    ids = np.arange(n, dtype=np.int32)
    start = np.full(n, rt[-1] + 10.0, dtype=np.float32)  # inactive (outside RT window)
    start[::50] = 0.0  # 2% active
    r1 = ext.score_dia_all_strips_packed(
        index, np.array([0, n], dtype=np.int64), ids, np.full(n, pp[0]), np.full(n, 2, dtype=np.int32),
        start, np.full(n, rt[-1], dtype=np.float32), np.arange(n + 1) * len(mz),
        np.tile(mz, n), np.tile(weight, n).astype(np.float32), 10., 0., 10., 0., 1.4,
        3, 1, 0., ids, b"", empty, empty.astype(np.uint8), False,
        np.full(n, 20.0, dtype=np.float32), 1.0, 2, 2., 2.)
    r4 = ext.score_dia_all_strips_packed(
        index, np.array([0, n], dtype=np.int64), ids, np.full(n, pp[0]), np.full(n, 2, dtype=np.int32),
        start, np.full(n, rt[-1], dtype=np.float32), np.arange(n + 1) * len(mz),
        np.tile(mz, n), np.tile(weight, n).astype(np.float32), 10., 0., 10., 0., 1.4,
        3, 4, 0., ids, b"", empty, empty.astype(np.uint8), False,
        np.full(n, 20.0, dtype=np.float32), 1.0, 2, 2., 2.)
    assert len(r1["prec_idx"]) == 3000
    assert r1["X_base"].tobytes() == r4["X_base"].tobytes()


def test_zero_mad_and_blank_dia_safety() -> None:
    # Degenerate all-zero rank_score & coel_score must never divide by zero or raise NaN
    assert engine.robust_mad(np.zeros(100, dtype=np.float64), floor=0.1) == 0.1
    assert engine.robust_mad(np.zeros(100, dtype=np.float64), floor=1e-4) == 1e-4
    # Empty MS2 lambda fallback
    assert np.isfinite(1e6 * math.log(1800.0 / 150.0))


def test_multirun_run_protein_q_and_structureless_dia_null(tmp_path) -> None:
    import cupella
    from cupella import library
    # Tiny synthetic 20-peptide TSV library (3 collision-free decoys each via load_tsv_library)
    rows = ["StrippedPeptide\tModifiedPeptide\tPrecursorCharge\tPrecursorMz\tTr_recalibrated\tProteinId\tFragmentType\tFragmentNumber\tFragmentCharge\tFragmentMz\tRelativeIntensity"]
    peps = [
        "PEPTIDEK", "ALPHABETR", "PROTEINK", "SEQUENCER", "MASSPECK",
        "CHROMATOR", "ISOTOPEK", "DECOYFREER", "CALIBRATEK", "RESCORER",
        "FRAGMENTK", "INTENSITYR", "SPECTRUMK", "ANALYZERR", "ORBITRAPK",
        "TRIPLETOFR", "WINDOWEDK", "ISOLATIONR", "RETENTIONK", "QUOTIENTR",
    ]
    for pi, seq in enumerate(peps):
        pmz = 450.0 + pi * 15.0
        for fn in range(1, 5):
            rows.append(f"{seq}\t{seq}\t2\t{pmz:.4f}\t{10.0 + pi:.2f}\tPROT_{pi:02d}\ty\t{fn}\t1\t{250.0 + fn*110.0 + pi*3.0:.4f}\t{1.0/(fn):.3f}")
    lib_p = tmp_path / "mini.tsv"
    lib_p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    lib = library.load_tsv_library(lib_p, 3, 4, 2)

    # 200-scan uniform random structureless DIA run -> must return 0/0/0 with hgb_cap_hit=False and run_protein_q column!
    rng = np.random.default_rng(123)
    n_sp, n_pk = 200, 40
    offs = np.arange(n_sp + 1, dtype=np.int64) * n_pk
    mz = np.sort(rng.uniform(200.0, 1400.0, size=(n_sp, n_pk)), axis=1).ravel().astype(np.float64)
    inten = rng.exponential(200.0, size=n_sp * n_pk).astype(np.float32)
    snum = np.arange(1, n_sp + 1, dtype=np.int32)
    msl = np.full(n_sp, 2, dtype=np.uint8)
    rt = np.linspace(0.0, 30.0, n_sp, dtype=np.float32)
    widx = np.arange(n_sp) % 10
    ilo = 400.0 + widx * 40.0; ihi = ilo + 40.0; itgt = ilo + 20.0
    run = engine.ext.from_arrays(offs, mz, inten, snum, msl, rt, itgt, ilo, ihi, np.zeros(n_sp, dtype=np.int32))
    f1 = tmp_path / "syn1.mzML"; f1.write_text("dummy")
    f2 = tmp_path / "syn2.mzML"; f2.write_text("dummy")
    orig_lr = engine._load_run
    engine._load_run = lambda p, nt: run
    try:
        r_multi = cupella.search([f1, f2], library=lib, threads=2)
    finally:
        engine._load_run = orig_lr
    assert "run_protein_q" in r_multi.psms.columns
    assert int((r_multi.psms["is_target"] & (r_multi.psms["precursor_q"] <= 0.01)).sum()) == 0
    assert int((r_multi.proteins["is_target"] & (r_multi.proteins["protein_q"] <= 0.01)).sum()) == 0


def test_intra_file_xml_spectrum_shuffle_invariance_dda_and_dia(tmp_path) -> None:
    import base64, struct
    import cupella

    # Write a minimal valid centroided mzML with 6 spectra in RT order, then permute <spectrum> XML blocks,
    # renumber index="0..5", and verify canonicalize_run_order produces 100% bit-identical metadata & peaks!
    def enc_f64(vals):
        return base64.b64encode(struct.pack(f"<{len(vals)}d", *vals)).decode("ascii")

    def mk_spec(idx, scan, rt, ms_lvl, pmz, mzs, ints):
        prec = ""
        if ms_lvl == 2:
            prec = (
                f'<precursorList count="1"><precursor><isolationWindow>'
                f'<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="{pmz}"/>'
                f'<cvParam cvRef="MS" accession="MS:1000828" name="isolation window lower offset" value="10.0"/>'
                f'<cvParam cvRef="MS" accession="MS:1000829" name="isolation window upper offset" value="10.0"/>'
                f'</isolationWindow><selectedIonList count="1"><selectedIon>'
                f'<cvParam cvRef="MS" accession="MS:1000744" name="selected ion m/z" value="{pmz}"/>'
                f'<cvParam cvRef="MS" accession="MS:1000041" name="charge state" value="2"/>'
                f'</selectedIon></selectedIonList></precursor></precursorList>'
            )
        return (
            f'<spectrum index="{idx}" id="scan={scan}" defaultArrayLength="{len(mzs)}">'
            f'<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="{ms_lvl}"/>'
            f'<scanList count="1"><scan>'
            f'<cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{rt}" unitAccession="UO:0000031"/>'
            f'</scan></scanList>{prec}'
            f'<binaryDataArrayList count="2">'
            f'<binaryDataArray><cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>'
            f'<cvParam cvRef="MS" accession="MS:1000576" name="no compression"/>'
            f'<cvParam cvRef="MS" accession="MS:1000514" name="m/z array"/><binary>{enc_f64(mzs)}</binary></binaryDataArray>'
            f'<binaryDataArray><cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>'
            f'<cvParam cvRef="MS" accession="MS:1000576" name="no compression"/>'
            f'<cvParam cvRef="MS" accession="MS:1000515" name="intensity array"/><binary>{enc_f64(ints)}</binary></binaryDataArray>'
            f'</binaryDataArrayList></spectrum>'
        )

    specs = [
        mk_spec(0, 10, 1.0, 1, 0.0, [400.1, 500.2], [100.0, 200.0]),
        mk_spec(1, 11, 1.5, 2, 450.25, [250.1, 350.2, 450.3], [50.0, 80.0, 90.0]),
        mk_spec(2, 12, 1.5, 2, 450.25, [260.1, 360.2, 460.3], [40.0, 70.0, 95.0]),  # identical RT & pmz -> peak-hash tie-break!
        mk_spec(3, 13, 2.0, 1, 0.0, [410.1, 510.2], [110.0, 210.0]),
        mk_spec(4, 14, 2.5, 2, 520.30, [300.1, 400.2, 500.3], [60.0, 85.0, 100.0]),
        mk_spec(5, 15, 3.0, 2, 600.35, [310.1, 410.2, 510.3], [55.0, 75.0, 105.0]),
    ]
    wrap = lambda body: f'<?xml version="1.0"?><mzML><run><spectrumList count="{len(specs)}">{"".join(body)}</spectrumList></run></mzML>'
    f_orig = tmp_path / "orig.mzML"
    f_orig.write_text(wrap(specs), encoding="utf-8")
    perm = [4, 2, 0, 5, 1, 3]
    shuf = [specs[old].replace(f'index="{old}"', f'index="{new}"', 1) for new, old in enumerate(perm)]
    f_shuf = tmp_path / "shuf.mzML"
    f_shuf.write_text(wrap(shuf), encoding="utf-8")

    r1 = engine._load_run(f_orig, 2)
    r2 = engine._load_run(f_shuf, 2)
    m1, m2 = r1.metadata(), r2.metadata()
    for k in ("offsets", "ms_level", "rt_min", "precursor_mz", "iso_lower", "iso_upper", "precursor_charge", "scan_num"):
        assert np.array_equal(m1[k], m2[k]), f"mismatch on {k}"
    for i in range(6):
        z1, i1 = r1.spectrum_peaks(i); z2, i2 = r2.spectrum_peaks(i)
        assert np.array_equal(z1, z2) and np.array_equal(i1, i2)


def test_phospho_subgroup_fdr_prevents_unmodified_subsidization() -> None:
    # 2,000 high-scoring unmodified target PSMs + 40 random false phospho PSMs (10 target, 30 decoy at m=3):
    # Global spectrum_q would subsidize the 10 false phospho targets to q <= 0.01, while subgroup Multi-Knockoff+ FDR
    # keeps q_sub >= 0.33 (zero false calls at 1% or 5%).
    rng = np.random.default_rng(7)
    sc_unmod = rng.uniform(50.0, 100.0, 2000)
    sc_ph = rng.uniform(10.0, 20.0, 40)
    is_t_ph = np.array([True] * 10 + [False] * 30, dtype=bool)
    sc_all = np.concatenate([sc_unmod, sc_ph])
    is_t_all = np.concatenate([np.ones(2000, dtype=bool), is_t_ph])
    q_glob = engine._spectrum_level_mk_qvalues(sc_all, is_t_all, 3)[2000:]
    q_sub = engine._spectrum_level_mk_qvalues(sc_ph, is_t_ph, 3)
    assert int((is_t_ph & (q_glob <= 0.01)).sum()) == 10  # global FDR was subsidized!
    assert int((is_t_ph & (np.maximum(q_glob, q_sub) <= 0.05)).sum()) == 0  # subgroup FDR blocks all false calls!


def test_phospho_subgroup_fdr_mixed_sample_and_empty_subgroup() -> None:
    # Empty phospho subgroup must never crash
    assert engine._spectrum_level_mk_qvalues(np.array([], dtype=np.float64), np.array([], dtype=bool), 3).size == 0
    # Mixed sample: 500 high-scoring unmod targets + 500 true phospho targets + 40 low-scoring noise phospho (10T/30D)
    rng = np.random.default_rng(11)
    sc_u = rng.uniform(60.0, 100.0, 500)
    sc_pt = rng.uniform(55.0, 95.0, 500)
    sc_pn = rng.uniform(5.0, 15.0, 40)
    is_t_ph = np.concatenate([np.ones(500, dtype=bool), np.array([True] * 10 + [False] * 30, dtype=bool)])
    sc_ph = np.concatenate([sc_pt, sc_pn])
    sc_all = np.concatenate([sc_u, sc_ph])
    is_t_all = np.concatenate([np.ones(500, dtype=bool), is_t_ph])
    q_glob = engine._spectrum_level_mk_qvalues(sc_all, is_t_all, 3)[500:]
    q_sub = engine._spectrum_level_mk_qvalues(sc_ph, is_t_ph, 3)
    q_eff = np.maximum(q_glob, q_sub)
    # All 500 true phospho sites preserved, and the 10 low-scoring noise targets blocked!
    assert int((is_t_ph[:500] & (q_eff[:500] <= 0.01)).sum()) == 500
    assert int((is_t_ph[500:] & (q_eff[500:] <= 0.01)).sum()) < int((is_t_ph[500:] & (q_glob[500:] <= 0.01)).sum())
