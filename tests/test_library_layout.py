"""One final CSR span per retained target, regardless of input segmentation."""

import os

import numpy as np
import pytest

from cupella import _cupella_ext as ext


def _challenge(path):
    alphabet = "GASPVTCILNDQKEMHFRYW"
    with path.open("w", newline="") as f:
        f.write("PrecursorMz\tProductMz\tLibraryIntensity\tPrecursorCharge\tModifiedPeptideSequence\t"
                "StrippedPeptide\tProteinId\tiRT\tDecoy\tFragmentType\tFragmentNumber\tFragmentCharge\r\n")
        # Break every family's trace and repeat some transition intensities.
        for order in ([4, 5, 2], [3, 1, 0]):
            for i in range(5000):
                suffix = "".join(alphabet[(i // (20**j)) % 20] for j in range(3))
                s = "QCAMPGH" + suffix + "K" if i % 7 else suffix
                ms = s.replace("M", "M(UniMod:35)") if i % 3 else s
                for k in order:
                    if i % 11 == 0 and k > 1:
                        continue
                    f.write(f"{400+i/9}\t{100+50*k}\t{k//2}\t{2+i%3}\t{ms}\t{s}\tG{i%9};P{i%9}\t"
                            f"{i/50}\t{int(i%13 == 0)}\ty\t{k+1}\t1\r\n")
    assert path.stat().st_size > 1024**2


@pytest.mark.skipif(os.name != "posix", reason="mapped TSVs require POSIX")
def test_scattered_runs_own_names_after_input_is_gone(tmp_path):
    path = tmp_path / "library.tsv"
    _challenge(path)
    reference, parallel = [ext.load_tsv_library_mmap(str(path), 3, 4, t) for t in (1, 4)]
    if reference is None:
        if os.uname().sysname != "Darwin":
            pytest.fail("valid TSV fell back to the text reader")
        pytest.skip("mapped TSV input is not compiled")
    path.unlink()
    for name, values in reference.items():
        if isinstance(values, np.ndarray):
            assert values.flags.c_contiguous and values.flags.owndata and values.flags.writeable
            assert values.shape == parallel[name].shape and values.dtype == parallel[name].dtype
            assert values.tobytes() == parallel[name].tobytes()
        else:
            assert values == parallel[name]
    n = sum(1 for i in range(5000) if i % 7 and i % 11 and i % 13)
    assert np.array_equal(parallel["pair_id"], np.repeat(np.arange(n), 4))
    assert np.array_equal(parallel["decoy_rank"], np.tile(np.arange(4), n))
    np.testing.assert_array_equal(np.diff(parallel["frag_offsets"]), np.full(n * 4, 4))
    np.testing.assert_array_equal(parallel["frag_mz"].reshape(n, 4, 4)[:, 0],
                                  np.tile([300., 350., 200., 250.], (n, 1)))
    # Store one string per accession and rank, not per repeated peptide.
    labels = parallel["proteins"]
    assert len(set(labels)) == 9 * 4
    assert len({id(s) for s in labels}) == len(set(labels))
    labels[0] = "renamed"
    assert "renamed" not in labels[1:]


def _parts(offsets, count=3):
    n = 20
    fragments = np.arange(n, dtype=np.float64) + 400.
    return ext.expand_library_with_decoys(
        ["GVCPEPTK", "MCRA", "QVTCGK", "GVVMYR"], np.arange(4, dtype=np.float64) + 420.,
        np.full(4, 2, dtype=np.int32), np.arange(4, dtype=np.float64), np.array(offsets, dtype=np.int64),
        fragments, fragments.astype(np.float32), np.ones(n, dtype=np.uint8),
        np.full(n, 2, dtype=np.int16), np.ones(n, dtype=np.uint8), count, 3,
    )


@pytest.mark.parametrize("count", [0, 1, 3, 11])
def test_selected_families_keep_dense_and_source_indices(count):
    q = _parts([2, 6, 12, 14, 19], count)
    width = 1 + count
    np.testing.assert_array_equal(q["pair_id"], np.repeat([0, 1], width))
    np.testing.assert_array_equal(q["orig_tgt_idx"], np.repeat([0, 3], width))
    np.testing.assert_array_equal(q["decoy_rank"], np.tile(np.arange(width), 2))
    np.testing.assert_array_equal(q["frag_offsets"], np.r_[0, np.cumsum(np.repeat([4, 5], width))])
    np.testing.assert_array_equal(q["frag_int"],
                                  np.r_[np.tile(np.arange(402., 406.), width), np.tile(np.arange(414., 419.), width)])
    np.testing.assert_array_equal(_parts([0, 0, 0, 0, 0], count)["frag_offsets"], [0])


def test_reject_ill_formed_fragment_offsets():
    with pytest.raises(ValueError, match="offsets"):
        _parts([0, 6, 4, 15, 20])
    with pytest.raises(ValueError, match="offsets"):
        _parts([0, 6, 8, 15, 22])
    with pytest.raises(ValueError, match="short"):
        _parts([0, 6, 8, 15])
    with pytest.raises(ValueError, match="decoys"):
        _parts([0, 6, 8, 15, 20], -1)
