"""Physical strip boundaries and winner selection for repeated observations."""
from __future__ import annotations

import numpy as np

from cupella import _cupella_ext as ext


def test_mass_error_of_winning_observation_across_scan_words() -> None:
    # Each fragment has two observations in tolerance. The stronger one is
    # at +2 ppm, never the -4 ppm observation that precedes it in m/z order.
    apex = np.array([64, 128], dtype=np.int32)
    scans = np.arange(170, dtype=np.int32)
    rt = scans.astype(np.float32)
    frag = np.array([254., 313., 415., 528., 682., 846.])
    strength = np.array([35., 18., 13., 6., 4., 1.], dtype=np.float32)
    mz = (frag[:, None] * (1. + np.array([-4., 2.]) * 1e-6)).ravel()
    trace = sum(np.exp(-0.5 * ((rt - i) / 1.4) ** 2) for i in apex)
    height = (1. + 60. * trace[:, None, None]) * strength[None, :, None] * np.array([.4, 1.])
    precursor = np.full(scans.size, 510.)
    run = ext.from_arrays(
        np.arange(scans.size + 1) * mz.size, np.tile(mz, scans.size), height.ravel().astype(np.float32),
        scans, np.full(scans.size, 2, dtype=np.uint8), rt, precursor, precursor - 20., precursor + 20., scans * 0,
    )
    empty = scans[:0]
    index = ext.build_dia_run_index(run, empty, [scans], [np.zeros(scans.size, dtype=np.int8)], 1)
    ids = np.arange(257, dtype=np.int32)
    n = ids.size
    # Force overlap, clipped intervals on both sides of bits 63/64, and
    # empty requests interleaved with valid ones, in several work blocks.
    lo = np.choose(ids % 3, [31., 96., 170.]).astype(np.float32)
    hi = np.choose(ids % 3, [94., 161., 169.]).astype(np.float32)

    def extract(threads: int):
        return ext.score_dia_all_strips_packed(
            index, np.array([0, n], dtype=np.int64), ids, np.full(n, precursor[0]), ids * 0 + 2,
            lo, hi, np.arange(n + 1) * frag.size, np.tile(frag, n), np.tile(strength, n), 10., 0., 10., 0., 1.4,
            1, threads, 0., ids // 4, b"", empty, empty.astype(np.uint8), True,
            np.zeros(n, dtype=np.float32), 0., 2, 2., 2.,
        )

    one = extract(1)
    found = ids[ids % 3 != 2]
    np.testing.assert_array_equal(one["prec_idx"], found)
    np.testing.assert_array_equal(one["apex_scan_idx"], apex[found % 3])
    np.testing.assert_allclose(one["frag_med_ppm"], 2., rtol=1e-5)
    many = extract(4)
    assert many.keys() == one.keys()
    for k, v in one.items():
        assert (v.dtype, v.shape, v.tobytes()) == (many[k].dtype, many[k].shape, many[k].tobytes())
