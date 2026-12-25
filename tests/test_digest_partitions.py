"""The prepared digest must be indistinguishable from independent calls."""
from concurrent.futures import ThreadPoolExecutor
import hashlib

import numpy as np
import pytest

from cupella import _cupella_ext as ext, engine


def _rows(db):
    fields = (*db.peptidoform_summary(), *db.peptidoform_modifications(), db.peptidoform_semi(),
              *db.pep_prot_csr(), db.variable_mod_masses(), db.sorted_masses())
    return (db.protein_names, db.target_peps_il, db.all_sequences(), db.n_pairs,
            [(a.shape, a.dtype.str, a.tobytes()) for a in map(np.asarray, fields)])


@pytest.mark.parametrize("enzyme", [0, 1, 5, 6])
@pytest.mark.parametrize("modified", [False, True])
def test_repeated_digest_preserves_every_form_and_protein(enzyme, modified):
    # A real target occupies each decoy's first choice. Some targets have no valid shuffle.
    parent = "AVSPEDTLK"
    decoys = ext.build_digest_db(["P"], [parent], 9, 9, 0, 3, False, False, False, 0, True,
                                 enzyme_code=5).all_sequences()[1:]
    assert len(decoys) == 3
    seq = [parent, *decoys, "MTAYIKLGK", "MAAAAALIK", "MAAAAAILK", "AAAAAAAAA", "MPXEKMR"]
    names = [str(i // 2) for i in range(len(seq))]
    index = ext._DigestPartitions()

    def read(shard, threads, parts, proteins=seq):
        db = ext.build_digest_db(names, proteins, 7, 9, 1, 3, modified, modified, modified, 2 if modified else 0,
                                 True, False, threads, [(2, "K", 1.5)] if modified else [], [],
                                 enzyme, shard, 5, _partitions=parts)
        return _rows(db)

    expected = [read(i, 1, None) for i in range(5)]
    assert sum(r[3] for r in expected) > 0
    order = [4, 1, 1, 0, 3, 2, 3, 0, 2, 4, 1]
    with ThreadPoolExecutor(max_workers=2) as workers:
        got = list(workers.map(lambda i: read(i, 2, index), order))
    assert got == [expected[i] for i in order]
    with pytest.raises(ValueError, match="different input"):
        read(0, 1, index, seq[::-1])
    assert read(0, 1, index) == expected[0]


def test_sparse_numbers_preserve_insertion_order_and_decode_local_pairs():
    index = engine._ShardNumbers()
    by_pair = {}
    for shard, keys in [(2, []), (2, [85, 4]), (1, [4, 2]), (2, [1, 4, 7, 85]), (1, [3, 2])]:
        numbers, fresh = index.register(shard, np.asarray(keys, dtype=np.int32))
        assert fresh.tolist() == [i for i, k in enumerate(keys) if (shard, k) not in by_pair]
        expected = [by_pair.setdefault((shard, k), len(by_pair)) for k in keys]
        assert numbers.tolist() == expected
        assert list(zip(*index.inverse())) == list(by_pair)


def test_rivals_are_distinct_sequences_and_ignore_labels():
    def hits(seq, score, q, rank):
        n = len(seq)
        z = np.zeros(n, dtype=np.int32)
        return dict(_hit_seq=seq, _target_il=seq.copy(), spec_idx=z, query_idx=np.array(q), pair_id=z,
                    charge=z + 2, isotope_err=z, n_mods=z, mod_type0=z, mod_type1=z, mod_pos0=z, mod_pos1=z,
                    calc_mass=z + 500., decoy_rank=np.array(rank), rank=z, comb_score=np.array(score),
                    xcorr=np.array(score), poisson_ll=np.array(score), delta_xcorr=z, delta_poisson=z)

    a = hits(["ABC", "DEF", "GHI"], [9., 4., 3.], [0, 0, 1], [1, 0, 1])
    b = hits(["ABC", "KLM"], [8., 9.], [0, 0], [3, 0])
    def key(s):
        text = f"{s}|2|0|0|0:0|0:0|5000000"
        return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")

    winners = sorted(["ABC", "KLM"], key=key)
    for blocks in ([a, b], [b, a]):
        result = engine._merge_dda_p2_top5(blocks)
        assert result["_hit_seq"] == [*winners, "DEF", "GHI"]
        assert result["rank"].tolist() == [0, 1, 2, 0]
        assert result["delta_next"].tolist() == [0., 0., -5., 3.]
        assert result["delta_poisson"].tolist() == [0., 0., -5., 3.]
        assert result["delta_xcorr"].tolist() == [0., 0., -1.25, 1.]
        for chunk in blocks:
            chunk["decoy_rank"] = 3 - chunk["decoy_rank"]
        first = engine._merge_dda_p2_top5(blocks, 1)
        assert first["_hit_seq"] == [winners[0], "GHI"]
        assert first["delta_next"].tolist() == [0., 3.]
