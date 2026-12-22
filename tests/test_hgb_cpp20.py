"""Tests for standalone C++20 HistGBDT (hgb_core.hpp): 1t==Nt exactness, NaNs, l2/lr/early-stop, OMP_THREAD_LIMIT."""
from __future__ import annotations

import os
import subprocess
import sys
import numpy as np
import pytest

from cupella import _cupella_ext as ext


def test_hgb_cpp20_thread_determinism_1_2_3_7_8_and_nans() -> None:
    rng = np.random.default_rng(19)
    n, d = 8000, 24
    X = rng.standard_normal((n, d)).astype(np.float32)
    X[:, 3] = 7.5  # constant column
    X[rng.uniform(size=X.shape) < 0.02] = np.nan  # 2% NaNs
    logit = 1.6 * np.nan_to_num(X[:, 0]) - 1.3 * np.nan_to_num(X[:, 1]) + 0.9 * np.nan_to_num(X[:, 2] * X[:, 4])
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-logit))).astype(np.float32)
    fit_idx = np.arange(n, dtype=np.int32)
    col_map = np.arange(d, dtype=np.int32)
    empty = np.empty((n, 0), dtype=np.float32)

    ref_t = ext.fit_hgb_indexed_cpp(X, empty, fit_idx, y, col_map, 60, 0.20, 20.0, 5, 31, 40, 42, 1)
    ref_p = ext.score_hgb_trees_indexed(X, empty, fit_idx, *ref_t, 1)
    assert np.all(np.isfinite(ref_p))
    for nt in (2, 3, 7, 8):
        t_nt = ext.fit_hgb_indexed_cpp(X, empty, fit_idx, y, col_map, 60, 0.20, 20.0, 5, 31, 40, 42, nt)
        p_nt = ext.score_hgb_trees_indexed(X, empty, fit_idx, *t_nt, nt)
        assert np.array_equal(ref_p, p_nt), f"1t vs {nt}t mismatch: max={np.max(np.abs(ref_p - p_nt))}"


def test_hgb_cpp20_early_stopping_and_indexed_dyn_columns() -> None:
    rng = np.random.default_rng(23)
    n_it, n_iv, d_b, d_d = 6000, 1500, 16, 4
    Xb = rng.standard_normal((n_it + n_iv, d_b)).astype(np.float32)
    Xd = rng.standard_normal((n_it + n_iv, d_d)).astype(np.float32)
    logit = 1.8 * Xb[:, 0] + 1.4 * Xd[:, 2]
    y_all = (rng.uniform(size=n_it + n_iv) < 1.0 / (1.0 + np.exp(-logit))).astype(np.float32)
    it_idx = np.arange(n_it, dtype=np.int32)
    iv_idx = np.arange(n_it, n_it + n_iv, dtype=np.int32)
    col_map = np.array([0, 2, 5, d_b, d_b + 1, d_b + 2, d_b + 3], dtype=np.int32)
    b1 = ext.fit_hgb_early_stop_indexed_cpp(Xb, Xd, it_idx, y_all[:n_it], iv_idx, y_all[n_it:], col_map, 50, 300, 0.05, 10.0, 5, 31, 40, 42, 1)
    b4 = ext.fit_hgb_early_stop_indexed_cpp(Xb, Xd, it_idx, y_all[:n_it], iv_idx, y_all[n_it:], col_map, 50, 300, 0.05, 10.0, 5, 31, 40, 42, 4)
    assert b1 == b4 and 50 <= b1 <= 300 and b1 % 50 == 0


def test_hgb_cpp20_accepts_granted_omp_thread_limit() -> None:
    env = dict(os.environ)
    env["OMP_THREAD_LIMIT"] = "2"
    code = (
        "import numpy as np; from cupella import _cupella_ext as ext; "
        "rng=np.random.default_rng(1); X=rng.standard_normal((1000,8)).astype(np.float32); "
        "y=(X[:,0]>0).astype(np.float32); idx=np.arange(1000,dtype=np.int32); cm=np.arange(8,dtype=np.int32); "
        "t=ext.fit_hgb_indexed_cpp(X, np.empty((1000,0),np.float32), idx, y, cm, 20, 0.05, 10.0, 5, 31, 40, 42, 8); "
        "assert len(t[0]) == 21"
    )
    res = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_hgb_cpp20_invalid_args_fail_closed() -> None:
    X = np.zeros((10, 2), dtype=np.float32)
    y = np.zeros(10, dtype=np.float32)
    idx = np.arange(10, dtype=np.int32)
    cm = np.arange(2, dtype=np.int32)
    with pytest.raises(ValueError):
        ext.fit_hgb_indexed_cpp(X, np.empty((10, 0), np.float32), idx, y, cm, 10, 0.05, 10.0, 5, 20, 40, 42, 1)


def test_hgb_cpp20_edge_cases_one_class_all_nan_overthread() -> None:
    rng = np.random.default_rng(31)
    n, d = 400, 3
    X = rng.standard_normal((n, d)).astype(np.float32)
    X[:, 1] = np.nan  # all-NaN column
    idx = np.arange(n, dtype=np.int32)
    cm = np.arange(d, dtype=np.int32)
    empty = np.empty((n, 0), dtype=np.float32)
    # 1-class y (all 0 and all 1) + n_threads (8) > n_cols (3)
    for y_val in (0.0, 1.0):
        y = np.full(n, y_val, dtype=np.float32)
        t = ext.fit_hgb_indexed_cpp(X, empty, idx, y, cm, 10, 0.05, 10.0, 5, 31, 40, 42, 8)
        p = ext.score_hgb_trees_indexed(X, empty, idx, *t, 8)
        assert np.all(np.isfinite(p))
    # Mixed y with all-NaN column & n_threads > n_cols: 1t == 8t exact
    y_mix = (X[:, 0] > 0.0).astype(np.float32)
    t1 = ext.fit_hgb_indexed_cpp(X, empty, idx, y_mix, cm, 25, 0.1, 10.0, 5, 31, 20, 42, 1)
    t8 = ext.fit_hgb_indexed_cpp(X, empty, idx, y_mix, cm, 25, 0.1, 10.0, 5, 31, 20, 42, 8)
    p1 = ext.score_hgb_trees_indexed(X, empty, idx, *t1, 1)
    p8 = ext.score_hgb_trees_indexed(X, empty, idx, *t8, 8)
    assert np.all(np.isfinite(p1)) and np.array_equal(p1, p8)


def test_hgb_early_stop_invalid_depth_and_leaves_fail_closed() -> None:
    X = np.zeros((20, 2), dtype=np.float32)
    y = np.array([0.0] * 10 + [1.0] * 10, dtype=np.float32)
    it = np.arange(10, dtype=np.int32); iv = np.arange(10, 20, dtype=np.int32)
    cm = np.arange(2, dtype=np.int32); empty = np.empty((20, 0), dtype=np.float32)
    with pytest.raises(ValueError):
        ext.fit_hgb_early_stop_indexed_cpp(X, empty, it, y[:10], iv, y[10:], cm, 5, 10, 0.05, 10.0, 5, 20, 40, 42, 1)
    with pytest.raises(ValueError):
        ext.fit_hgb_early_stop_indexed_cpp(X, empty, it, y[:10], iv, y[10:], cm, 5, 10, 0.05, 10.0, 7, 127, 40, 42, 1)


def test_hgb_fit_invalid_min_leaf_depth1_and_inf_parity() -> None:
    rng = np.random.default_rng(7)
    X = rng.standard_normal((120, 3)).astype(np.float32)
    X[:10, 0] = np.inf; X[10:20, 0] = -np.inf; X[20:30, 1] = np.nan
    y = (X[:, 2] > 0.0).astype(np.float32)
    idx = np.arange(120, dtype=np.int32); cm = np.arange(3, dtype=np.int32)
    empty = np.empty((120, 0), dtype=np.float32)
    with pytest.raises(ValueError):
        ext.fit_hgb_indexed_cpp(X, empty, idx, y, cm, 10, 0.05, 10.0, 5, 31, 0, 42, 1)
    with pytest.raises(ValueError):
        ext.fit_hgb_indexed_cpp(X, empty, idx, y, cm, 10, 0.05, 10.0, 1, 1, 10, 42, 1)
    with pytest.raises(ValueError):
        ext.fit_hgb_early_stop_indexed_cpp(X, empty, idx[:80], y[:80], idx[80:], y[80:], cm, 5, 10, 0.05, 10.0, 1, 1, 10, 42, 1)
    t1 = ext.fit_hgb_indexed_cpp(X, empty, idx, y, cm, 15, 0.05, 10.0, 3, 7, 10, 42, 1)
    t4 = ext.fit_hgb_indexed_cpp(X, empty, idx, y, cm, 15, 0.05, 10.0, 3, 7, 10, 42, 4)
    s1 = ext.score_hgb_trees_indexed(X, empty, idx, *t1, 1)
    s4 = ext.score_hgb_trees_indexed(X, empty, idx, *t4, 4)
    assert np.all(np.isfinite(s1)) and float(np.max(np.abs(s1 - s4))) == 0.0


def test_hgb_independent_analytical_leaf_value_reference() -> None:
    """Verify C++20 HistGBDT 1-tree root+split leaf values match exact closed-form Newton step
    (-lr * sum(g) / (sum(h) + l2)) to <1e-12 with zero external ML library dependency."""
    X = np.array([[0.0], [0.0], [0.0], [1.0], [1.0], [1.0]], dtype=np.float32)
    y = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float32)
    empty = np.empty((6, 0), dtype=np.float32)
    idx = np.arange(6, dtype=np.int32)
    cm = np.array([0], dtype=np.int32)
    lr, l2 = 0.1, 2.0
    trees = ext.fit_hgb_indexed_cpp(X, empty, idx, y, cm, 1, lr, l2, 2, 3, 1, 42, 1)
    sc = ext.score_hgb_trees_indexed(X, empty, idx, *trees, 1)
    # Baseline b0 = log(0.5/0.5) = 0 -> p0 = 0.5; left (3 neg): g=+1.5, h=0.75; right (3 pos): g=-1.5, h=0.75
    exp_left = -lr * (1.5 / (0.75 + l2))
    exp_right = -lr * (-1.5 / (0.75 + l2))
    assert np.max(np.abs(sc[:3] - exp_left)) < 1e-12
    assert np.max(np.abs(sc[3:] - exp_right)) < 1e-12
