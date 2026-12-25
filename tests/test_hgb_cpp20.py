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


def test_hgb_fit_and_early_stop_bounds_and_shape_fail_closed() -> None:
    rng = np.random.default_rng(71)
    n, d_b, d_d = 16, 3, 2
    Xb, Xd = rng.standard_normal((n, d_b)).astype(np.float32), rng.standard_normal((n, d_d)).astype(np.float32)
    e2, e0, e1 = np.empty((n, 0), np.float32), np.empty((0, 0), np.float32), np.empty(0, np.float32)
    idx, it, iv = np.arange(n, dtype=np.int32), np.arange(8, dtype=np.int32), np.arange(8, 16, dtype=np.int32)
    y = (np.arange(n) % 2).astype(np.float32)
    cm, cm_all = np.arange(d_b, dtype=np.int32), np.arange(d_b + d_d, dtype=np.int32)
    y_nan = y.copy(); y_nan[0] = np.nan

    bad_fit = [
        (Xb, e2, np.array([-1, 0, 1, 2], np.int32), y[:4], cm, 0.1, 10.0),
        (Xb, e2, np.array([0, 1, 2, n], np.int32), y[:4], cm, 0.1, 10.0),
        (Xb, e2, idx, y, np.array([-1], np.int32), 0.1, 10.0),
        (Xb, e2, idx, y, np.array([0, d_b], np.int32), 0.1, 10.0),
        (Xb, Xd, idx, y, np.array([0, d_b + d_d], np.int32), 0.1, 10.0),
        (Xb.ravel(), e2, idx, y, cm, 0.1, 10.0),
        (Xb, Xd[: n - 1], idx, y, cm_all, 0.1, 10.0),
        (Xb, np.zeros((2, 2, 2), np.float32), idx, y, cm, 0.1, 10.0),
        (Xb, e2, idx, y[: n - 2], cm, 0.1, 10.0),
        (Xb, e2, idx.reshape(4, 4), y, cm, 0.1, 10.0),
        (Xb, e2, idx, y_nan, cm, 0.1, 1.0),
        *[(Xb, e2, idx, y, cm, lr, l2) for lr, l2 in ((0.0, 1.0), (-0.1, 1.0), (np.nan, 1.0), (np.inf, 1.0), (0.1, -1.0), (0.1, np.nan))],
    ]
    for a, b, ix, yy, c, lr, l2 in bad_fit:
        with pytest.raises(ValueError):
            ext.fit_hgb_indexed_cpp(a, b, ix, yy, c, 2, lr, l2, 2, 3, 1, 42, 1)

    bad_es = [
        (Xb, e2, np.array([-1, 0, 1, 2], np.int32), y[:4], iv, y[8:], cm, 2, 4, 0.1, 10.0),
        (Xb, e2, it, y[:8], np.array([0, 1, 2, n], np.int32), y[:4], cm, 2, 4, 0.1, 10.0),
        (Xb, e2, it, y[:8], iv, y[8:], np.array([0, d_b], np.int32), 2, 4, 0.1, 10.0),
        (Xb, Xd, it, y[:8], iv, y[8:], np.array([0, d_b + d_d], np.int32), 2, 4, 0.1, 10.0),
        (Xb, e2, it, y[:4], iv, y[8:], cm, 2, 4, 0.1, 10.0),
        (Xb, e2, it, y[:8], iv, y[10:], cm, 2, 4, 0.1, 10.0),
        (Xb, e2, it, y_nan[:8], iv, y[8:], cm, 2, 4, 0.1, 1.0),
        (Xb, e2, it, y[:8], iv, y[8:], cm, 0, 4, 0.1, 1.0),
        (Xb, e2, it, y[:8], iv, y[8:], cm, 6, 4, 0.1, 1.0),
        (Xb, e2, it, y[:8], iv, y[8:], cm, 2, 4, 0.0, 1.0),
        (Xb, e2, it, y[:8], iv, y[8:], cm, 2, 4, 0.1, -1.0),
    ]
    for a, b, i1, y1, i2, y2, c, st, cp, lr, l2 in bad_es:
        with pytest.raises(ValueError):
            ext.fit_hgb_early_stop_indexed_cpp(a, b, i1, y1, i2, y2, c, st, cp, lr, l2, 2, 3, 1, 42, 1)

    for xdyn in (e0, e1):
        t = ext.fit_hgb_indexed_cpp(Xb, xdyn, idx, y, cm, 3, 0.1, 1.0, 2, 3, 1, 42, 1)
        assert np.all(np.isfinite(ext.score_hgb_trees_indexed(Xb, xdyn, idx, *t, 1)))
    t_dyn = ext.fit_hgb_indexed_cpp(e2, Xd, idx, y, np.arange(d_d, dtype=np.int32), 3, 0.1, 1.0, 2, 3, 1, 42, 1)
    assert np.all(np.isfinite(ext.score_hgb_trees_indexed(e2, Xd, idx, *t_dyn, 1)))
    assert ext.fit_hgb_early_stop_indexed_cpp(Xb, e0, it[:1], y[:1], iv[:1], y[:1], cm, 5, 10, 0.1, 1.0, 2, 3, 1, 42, 1) == 5


def test_hgb_score_trees_bounds_shape_and_topology_fail_closed() -> None:
    Xb = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]], dtype=np.float32)
    Xd, idx = np.empty((4, 0), np.float32), np.array([0, 1, 2, 3], np.int32)
    toff, fidx = np.array([0, 3], np.int32), np.array([0, 100000, -1], np.int32)
    thr, val = np.array([3.0, 0.0, 0.0]), np.array([0.0, -1.0, 2.0])
    lft, rgt = np.array([1, 100000, -1], np.int32), np.array([2, -1, 100000], np.int32)
    ilf, mlf = np.array([0, 1, 1], np.uint8), np.array([1, 0, 0], np.uint8)
    assert np.allclose(ext.score_hgb_trees_indexed(Xb, Xd, idx, toff, fidx, thr, val, lft, rgt, ilf, mlf, 0.5, 1), [-0.5, -0.5, 2.5, 2.5])

    bad_calls = [
        (Xb, Xd, np.array([-1], np.int32), toff, fidx, thr, val, lft, rgt, ilf, mlf),
        (Xb, Xd, np.array([4], np.int32), toff, fidx, thr, val, lft, rgt, ilf, mlf),
        (Xb.ravel(), Xd, idx, toff, fidx, thr, val, lft, rgt, ilf, mlf),
        (Xb, np.zeros((3, 1), np.float32), idx, toff, fidx, thr, val, lft, rgt, ilf, mlf),
        *[(Xb, Xd, idx, bt, fidx, thr, val, lft, rgt, ilf, mlf) for bt in (np.empty(0, np.int32), np.array([1, 3], np.int32), np.array([0, 0], np.int32), np.array([0, 2, 1], np.int32), np.array([0, 4], np.int32))],
        (Xb, Xd, idx, toff, fidx, thr[:2], val, lft, rgt, ilf, mlf),
        (Xb, Xd, idx, toff, np.array([-1, -1, -1], np.int32), thr, val, lft, rgt, ilf, mlf),
        (Xb, Xd, idx, toff, np.array([2, -1, -1], np.int32), thr, val, lft, rgt, ilf, mlf),
        (Xb, Xd, idx, toff, fidx, thr, val, np.array([-1, -1, -1], np.int32), rgt, ilf, mlf),
        (Xb, Xd, idx, toff, fidx, thr, val, np.array([3, -1, -1], np.int32), rgt, ilf, mlf),
        (Xb, Xd, idx, toff, fidx, thr, val, lft, np.array([-1, -1, -1], np.int32), ilf, mlf),
        (Xb, Xd, idx, toff, fidx, thr, val, lft, np.array([3, -1, -1], np.int32), ilf, mlf),
    ]
    for args in bad_calls:
        with pytest.raises(ValueError):
            ext.score_hgb_trees_indexed(*args, 0.0, 1)

    # Valid edge cases: 0 trees, prefix-sliced tree_off, empty idx, non-preorder DAG (0 -> 2 -> 1)
    assert np.allclose(ext.score_hgb_trees_indexed(Xb, Xd, idx, np.array([0], np.int32), fidx, thr, val, lft, rgt, ilf, mlf, 1.25, 1), 1.25)
    assert np.allclose(ext.score_hgb_trees_indexed(Xb, Xd, idx, toff, np.tile(fidx, 2), np.tile(thr, 2), np.tile(val, 2), np.tile(lft, 2), np.tile(rgt, 2), np.tile(ilf, 2), np.tile(mlf, 2), 0.5, 1), [-0.5, -0.5, 2.5, 2.5])
    assert ext.score_hgb_trees_indexed(Xb, Xd, np.empty(0, np.int32), toff, fidx, thr, val, lft, rgt, ilf, mlf, 0.5, 1).size == 0
    got_np = ext.score_hgb_trees_indexed(
        Xb, Xd, idx, np.array([0, 4], np.int32), np.array([0, -1, 1, -1], np.int32),
        np.array([3.0, 0.0, 6.0, 0.0]), np.array([0.0, 10.0, 0.0, 20.0]),
        np.array([1, -1, 1, -1], np.int32), np.array([2, -1, 3, -1], np.int32),
        np.array([0, 1, 0, 1], np.uint8), np.array([1, 0, 1, 0], np.uint8), 0.0, 1,
    )
    assert np.allclose(got_np, [10.0, 10.0, 10.0, 20.0])


def test_trees_can_start_from_a_score_of_every_row() -> None:
    rng = np.random.default_rng(5)
    n, shape = 6000, (0.05, 10.0, 5, 31, 40, 42, 2)
    x, none, columns = rng.standard_normal((n, 4)).astype(np.float32), np.empty((n, 0), np.float32), np.arange(4, dtype=np.int32)
    truth = 2.0 * x[:, 0] + 1.5 * x[:, 1]
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-truth))).astype(np.float32)
    rows = rng.permutation(n).astype(np.int32)
    fit, check, test = rows[:3500], rows[3500:4500], rows[4500:]
    # From the logarithm of the odds in the data it is the usual fit.
    usual = ext.fit_hgb_indexed_cpp(x, none, fit, y[fit], columns, 80, *shape)
    same = ext.fit_hgb_indexed_cpp(x, none, fit, y[fit], columns, 80, *shape, start=np.full(n, usual[-1]))
    assert same[-1] == 0.0
    for a, b in zip(usual[:-1], same[:-1]):
        np.testing.assert_array_equal(a, b)
    stop = [ext.fit_hgb_early_stop_indexed_cpp(x, none, fit, y[fit], check, y[check], columns, 10, 400, *shape, start=s) for s in (None, np.full(n, np.log(y[fit].mean() / (1 - y[fit].mean()))))]
    assert stop[0] == stop[1] > 50
    # What the start tells about the first column need not be learned; the second column is added to it.
    start = 2.0 * x[:, 0].astype(np.float64)
    trees = ext.fit_hgb_indexed_cpp(x, none, fit, y[fit], columns, 80, *shape, start=start)
    learned = np.asarray(ext.score_hgb_trees_indexed(x, none, test, *trees, 2))
    assert abs(np.corrcoef(learned, x[test, 0])[0, 1]) < 0.2 and np.corrcoef(learned, x[test, 1])[0, 1] > 0.9
    # Nothing is left where the start knows everything: the search for the number of trees ends at the first step.
    assert ext.fit_hgb_early_stop_indexed_cpp(x, none, fit, y[fit], check, y[check], columns, 10, 400, *shape, start=truth.astype(np.float64)) == 10
    for call in (lambda s: ext.fit_hgb_indexed_cpp(x, none, fit, y[fit], columns, 5, *shape, start=s), lambda s: ext.fit_hgb_early_stop_indexed_cpp(x, none, fit, y[fit], check, y[check], columns, 5, 5, *shape, start=s)):
        with pytest.raises(ValueError, match="start"):
            call(start[:-1])
        with pytest.raises(RuntimeError):
            call(np.full(n, np.nan))


def test_hgb_score_trees_cyclic_topology_fails_closed() -> None:
    code = (
        "import numpy as np; from cupella import _cupella_ext as ext\n"
        "Xb = np.zeros((2, 2), np.float32); Xd = np.empty((2, 0), np.float32)\n"
        "idx = np.array([0, 1], np.int32); toff = np.array([0, 2], np.int32)\n"
        "fidx = np.array([0, 0], np.int32); thr = np.zeros(2); val = np.zeros(2)\n"
        "ilf = np.array([0, 0], np.uint8); mlf = np.array([1, 1], np.uint8)\n"
        "for lft, rgt in [(np.array([0, 1], np.int32), np.array([1, 0], np.int32)), (np.array([1, 0], np.int32), np.array([1, 0], np.int32))]:\n"
        "  try:\n"
        "    ext.score_hgb_trees_indexed(Xb, Xd, idx, toff, fidx, thr, val, lft, rgt, ilf, mlf, 0.0, 1)\n"
        "  except ValueError:\n"
        "    pass\n"
        "  else:\n"
        "    raise SystemExit(2)\n"
    )
    res = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=5)
    assert res.returncode == 0, res.stderr
