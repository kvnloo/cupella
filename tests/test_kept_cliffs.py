"""Regression and mathematical-property tests for derived cliff replacements."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cupella.calibration import calibrate_dda_mass


def _make_synthetic_pass1(
    rng: np.random.Generator,
    n_sig: int = 800,
    n_bg_t: int = 120,
    scale_ppm: float = 1.0,
    shift_ppm: float = 0.5,
    df: float = 3.0,
    adduct_ppm: float | None = None,
    n_adduct: int = 0,
    half_width: float = 35.0,
) -> dict[str, np.ndarray]:
    sig_err = rng.standard_t(df=df, size=n_sig) * scale_ppm
    sig_err = np.clip(sig_err, -half_width, half_width)
    bg_t = rng.uniform(-half_width, half_width, size=n_bg_t)
    if adduct_ppm is not None and n_adduct > 0:
        add_err = rng.normal(adduct_ppm, 0.4 * scale_ppm, size=n_adduct)
        t_ppm = np.concatenate([sig_err, bg_t, add_err]) + shift_ppm
        t_sc = np.concatenate([
            rng.normal(12.0, 2.0, size=n_sig),
            rng.normal(2.0, 1.0, size=n_bg_t),
            rng.normal(10.0, 2.0, size=n_adduct),
        ])
    else:
        t_ppm = np.concatenate([sig_err, bg_t]) + shift_ppm
        t_sc = np.concatenate([
            rng.normal(12.0, 2.0, size=n_sig),
            rng.normal(2.0, 1.0, size=n_bg_t),
        ])
    n_d = 3 * n_bg_t
    d_ppm = rng.uniform(-half_width, half_width, size=n_d) + shift_ppm
    d_sc = rng.normal(2.0, 1.0, size=n_d)

    n_tot = t_ppm.size + d_ppm.size
    return {
        "rank": np.zeros(n_tot, dtype=np.int32),
        "decoy_rank": np.concatenate([np.zeros(t_ppm.size, dtype=np.int32), np.ones(n_d, dtype=np.int32)]),
        "comb_score": np.concatenate([t_sc, d_sc]).astype(np.float64),
        "pre_ppm": np.concatenate([t_ppm, d_ppm]).astype(np.float64),
        "isotope_err": np.zeros(n_tot, dtype=np.int32),
        "frag_med_ppm": np.zeros(n_tot, dtype=np.float64),
        "frag_mad_ppm": np.full(n_tot, 2.0, dtype=np.float64),
    }


def test_pre_tol_scales_with_error_and_is_order_invariant() -> None:
    p_narrow = _make_synthetic_pass1(np.random.default_rng(11), scale_ppm=0.8, shift_ppm=0.3)
    p_wide = _make_synthetic_pass1(np.random.default_rng(11), scale_ppm=2.0, shift_ppm=0.3)

    cal_n = calibrate_dda_mass(p_narrow, True, 0.01)
    cal_w = calibrate_dda_mass(p_wide, True, 0.01)
    assert math.isfinite(cal_n.pre_tol_ppm) and math.isfinite(cal_w.pre_tol_ppm)
    assert cal_w.pre_tol_ppm > 1.5 * cal_n.pre_tol_ppm
    assert 2.0 * cal_n.pre_sigma_ppm <= cal_n.pre_tol_ppm <= 35.0
    assert 2.0 * cal_w.pre_sigma_ppm <= cal_w.pre_tol_ppm <= 35.0

    # Exact bit-identical row-permutation invariance
    perm = np.random.default_rng(99).permutation(p_narrow["rank"].size)
    p_shuf = {k: v[perm] for k, v in p_narrow.items()}
    cal_shuf = calibrate_dda_mass(p_shuf, True, 0.01)
    assert cal_shuf.pre_tol_ppm == cal_n.pre_tol_ppm




def test_pre_tol_null_and_degenerate_inputs_safe() -> None:
    rng = np.random.default_rng(3)
    # Pure null: targets and decoys have identical uniform mass errors and scores
    n_t, n_d = 200, 600
    p_null = {
        "rank": np.zeros(n_t + n_d, dtype=np.int32),
        "decoy_rank": np.concatenate([np.zeros(n_t, dtype=np.int32), np.ones(n_d, dtype=np.int32)]),
        "comb_score": rng.normal(2.0, 1.0, size=n_t + n_d),
        "pre_ppm": rng.uniform(-35.0, 35.0, size=n_t + n_d),
        "isotope_err": np.zeros(n_t + n_d, dtype=np.int32),
        "frag_med_ppm": np.zeros(n_t + n_d, dtype=np.float64),
        "frag_mad_ppm": np.full(n_t + n_d, 2.0, dtype=np.float64),
    }
    cal = calibrate_dda_mass(p_null, True, 0.01)
    assert math.isfinite(cal.pre_tol_ppm) and cal.pre_tol_ppm > 0.0


def test_dia_hgb_early_stopping_adaptive_and_thread_deterministic() -> None:
    from cupella.engine import _DiaRTModel, _dia_group_cv_rescore_and_pick

    rng = np.random.default_rng(2026)
    n_pairs = 600
    m = 3
    n_rows = n_pairs * (1 + m)
    d_base = 8
    pair_id = np.repeat(np.arange(n_pairs, dtype=np.int32), 1 + m)
    decoy_rank = np.tile(np.arange(1 + m, dtype=np.int32), n_pairs)
    is_target = decoy_rank == 0
    # 500 true-signal targets + 100 null targets + 1800 decoys
    is_sig = is_target & (pair_id < 500)
    X_base = rng.normal(0.0, 1.0, size=(n_rows, d_base)).astype(np.float32)
    X_base[is_sig, 0] += 3.5
    X_base[is_sig, 1] += 2.5
    X_base[is_sig, 2] += 1.5 * np.sign(X_base[is_sig, 3])
    base_score = (X_base[:, 0] + 0.5 * X_base[:, 1]).astype(np.float64)
    delta_rank = np.zeros(n_rows, dtype=np.float32)
    feat_names = [f"f{i}" for i in range(d_base)]
    is_stag = np.zeros(n_rows, dtype=bool)
    entity_key = np.arange(n_rows, dtype=np.int64)
    peak_rank = np.zeros(n_rows, dtype=np.int32)
    run_idx = np.zeros(n_rows, dtype=np.int32)
    pair_irt = np.linspace(0.0, 100.0, n_pairs, dtype=np.float64)
    rt_apex = (pair_irt[pair_id] + rng.normal(0.0, 1.5, size=n_rows)).astype(np.float64)
    fwhm = np.full(n_rows, 5.0, dtype=np.float64)
    pair_rt_feats = np.zeros((n_pairs, 4), dtype=np.float64)
    rt_mod = _DiaRTModel(np.array([0.0, 100.0]), np.array([0.0, 100.0]), 2.0, 0.0, 100.0, True)
    cv_gid = (pair_id.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ np.uint64(0xBF58476D1CE4E5B9)

    ch1, sc1, rz1, diag1 = _dia_group_cv_rescore_and_pick(
        X_base, delta_rank, feat_names, is_stag, base_score, is_target, pair_id, entity_key,
        peak_rank, run_idx, rt_apex, fwhm, pair_irt, pair_rt_feats, [(0.0, 100.0)], [rt_mod],
        [5.0], m, n_threads=1, n_folds=3, n_iters=2, cv_group_id=cv_gid, decoy_rank=decoy_rank,
        contiguous_entities=True,
    )
    ch4, sc4, rz4, diag4 = _dia_group_cv_rescore_and_pick(
        X_base, delta_rank, feat_names, is_stag, base_score, is_target, pair_id, entity_key,
        peak_rank, run_idx, rt_apex, fwhm, pair_irt, pair_rt_feats, [(0.0, 100.0)], [rt_mod],
        [5.0], m, n_threads=4, n_folds=3, n_iters=2, cv_group_id=cv_gid, decoy_rank=decoy_rank,
        contiguous_entities=True,
    )
    assert diag1["used_rescoring"] and diag1.get("nonlinear_backend") == "hgb+irls"
    iters1 = diag1.get("hgb_selected_iters", [])
    assert len(iters1) == 3
    assert all(50 <= it <= 600 and it % 50 == 0 for it in iters1)
    assert diag4.get("hgb_selected_iters") == iters1
    assert np.array_equal(ch1, ch4)
    assert np.allclose(sc1, sc4, atol=1e-12, rtol=0.0)
    assert np.allclose(rz1, rz4, atol=1e-12, rtol=0.0)

