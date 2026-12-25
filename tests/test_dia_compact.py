"""Exact retention gathers and peak-group reductions on reordered, repeated and empty inputs."""
from types import SimpleNamespace

import numpy as np
import pytest

from cupella import _cupella_ext as ext
from cupella import engine


def test_rt_rows():
    seq = ["ACR", "M" * 301, "", "A*PTXR", "αR", "QQQ"]
    charge = np.arange(len(seq), dtype=np.int32) + 1
    time = np.linspace(-100, 200, len(seq))
    dense = ext.compute_pair_rt_features(seq, charge, time)
    assert dense[1, :20].max() == 301
    rows = ext.DiaRtRows(seq, charge, time)
    for n in [0, 1, 513, 8191, 8192, 17003]:
        ix = np.random.default_rng(n).integers(0, len(seq), n)
        np.testing.assert_array_equal(rows[ix], dense[ix], strict=True)
        curve = engine.MonotoneRTModel(np.array([-10., 10., 100.]), np.array([1., 2., 3.]), 0.8, 0., 4., True)
        beta = np.linspace(-0.05, 0.04, 26)
        model = engine._DiaRTModel(curve, beta, 1.0 + beta, beta, 0.125, 0.8, True)
        ref = model.predict_pairs(time[ix], dense[ix])
        got = model.predict_pairs(time[ix], rows, indices=ix, n_threads=3)
        np.testing.assert_array_equal(ref, got, strict=True)
    with pytest.raises(IndexError):
        rows[np.array([-1])]
    with pytest.raises(IndexError):
        rows[np.array([len(seq)])]
    with pytest.raises(ValueError):
        ext.DiaRtRows(seq, charge[:2], time)


def test_peak_gaps():
    rng = np.random.default_rng(177)
    groups = [rng.integers(-3, 4, size=k).astype(float) for k in (1, 5, 3, 6, 2, 350, 1, 2)]
    g = [np.arange(len(a)) * 0 + i for i, a in enumerate(groups)]
    def gap(a):
        if len(a) == 1:
            return [5.0]
        return [s - np.max(np.delete(a, i)) for i, s in enumerate(a)]
    out = engine._delta_rank_peak_contiguous(np.concatenate(groups), np.concatenate(g))
    np.testing.assert_array_equal(out, np.concatenate([gap(a) for a in groups]).astype('f4'), strict=True)
    assert ext.peak_gaps([], []).size == 0
    with pytest.raises(ValueError):
        ext.peak_gaps([1., 2.], [4])


def test_dia_isomer_groups():
    lib = SimpleNamespace(
        n_prec=9, pair_id=np.array([2, 4, 2, 7, 4, 7, 8, 8, 3]),
        decoy_rank=np.array([1, 0, 0, 0, 0, 1, 1, 2, 0]),
        pep_seq=['IL', 'K', 'IL', 'LI', 'A', 'Q', 'Z', 'A', 'IL'],
        charge=np.array([1, 2, 3, 3, 3, 1, 1, 3, 3]),
        precursor_mz=np.array([12., 23., 55.125, 55.125, 1., 0., 1., 1., 55.12]),
    )
    keys = [(s, int(z), round(float(mz) * 100)) for s, z, mz in zip(lib.pep_seq, lib.charge, lib.precursor_mz)]
    by_pair = {p: k for p, r, k in zip(lib.pair_id, lib.decoy_rank, keys) if r == 0}
    labels = [by_pair.get(p, k) for p, k in zip(lib.pair_id, keys)]
    ref = np.array([sorted(set(labels)).index(v) for v in labels], dtype='i4')
    np.testing.assert_array_equal(engine._dia_isomer_groups(lib), ref, strict=True)


@pytest.mark.parametrize("n", [7, 153, 4096, 8197])
def test_streamed_regression(n):
    rng = np.random.default_rng(n)
    x = rng.standard_normal((n, 23)).astype(np.float32)
    y = rng.integers(0, 2, n).astype(np.float32)
    ix = rng.integers(0, n, n, dtype=np.int32)
    mu = rng.normal(size=x.shape[1])
    inv = rng.standard_normal(x.shape[1])
    hold = np.array([0, 2, 4, 5, 8, 12, 13, 17, 21, 22])
    inv[hold] = 0
    src = np.flatnonzero(inv)
    bias = np.r_[src, x.shape[1]]
    start = rng.uniform(-0.01, 0.01, x.shape[1] + 1)
    ref = ext.fit_l2_logistic_irls_indexed(
        x[:, src].copy(), np.empty((n, 0), dtype=np.float32), ix, y, mu[src], inv[src],
        5., start[bias], 20, 1, 1.25,
    )
    for threads in (1, 8):
        got = ext.fit_l2_logistic_irls_indexed(
            x[:, :13].copy(), x[:, 13:].copy(), ix, y, mu, inv, 5., start, 20, threads, 1.25,
        )
        assert got[1:] == ref[1:]
        np.testing.assert_array_equal(got[0][bias], ref[0], strict=True)
