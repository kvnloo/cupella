"""The compiled protein grouping against the plain Python version it replaced."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from protein_groups_reference import picked_protein_group_fdr as reference

from cupella import _cupella_ext as ext
from cupella.fdr import infer_protein_groups, picked_protein_group_fdr


def _instance(seed: int, n_pep: int, n_prot: int, m: int, share: float, ties: bool = False) -> tuple:
    """Peptides in one to four proteins, copies of proteins, peptides without a protein, unobserved ranks."""
    rng = np.random.default_rng(seed)
    lists = []
    for p in range(n_pep):
        k = int(rng.choice([0, 1, 2, 3, 4], p=[0.02, 0.68, 0.2, 0.06, 0.04]))
        a = np.unique(np.minimum(n_prot - 1, rng.integers(0, n_prot, k) // (1 + p % 3)))
        lists.append(np.unique(np.concatenate([a, (a + n_prot // 2) % n_prot])) if p % 5 == 0 and k else a)
    offset = np.concatenate([[0], np.cumsum([len(x) for x in lists])]).astype(np.int64)
    protein = (np.concatenate(lists) if offset[-1] else np.zeros(0)).astype(np.int32)
    names = [f"sp|{'QPO'[i % 3]}{(i * 7919) % 100003:05d}|X{i}" for i in range(n_prot)]
    present = rng.random(n_prot) < 0.4
    true = np.array([len(x) > 0 and present[x].any() for x in lists]) & (rng.random(n_pep) < 0.8)
    op, dr, sc = [], [], []
    for r in range(m + 1):
        seen = np.flatnonzero(rng.random(n_pep) < share)
        op.append(seen)
        dr.append(np.full(seen.size, r))
        sc.append(rng.normal(0, 1, seen.size) + (6.0 * true[seen] if r == 0 else 0.0))
    op, dr, sc = np.concatenate(op), np.concatenate(dr), np.concatenate(sc)
    if ties:
        sc = np.round(sc, 1)
    o = rng.permutation(op.size)
    return sc[o], (dr == 0)[o], dr[o].astype(np.int32), op[o].astype(np.int32), offset, protein, names, m


def _same(args: tuple, q_values: bool = True) -> int:
    want_rows, want_map = reference(*args)
    got_rows, got_map = picked_protein_group_fdr(*args)
    assert got_map == want_map
    if not want_rows:
        assert not got_rows
        return 0
    want, got = pd.DataFrame(want_rows), pd.DataFrame(got_rows)
    assert list(want.columns) == list(got.columns)
    # Sums are formed in another order, so scores agree up to rounding. Between groups whose peptide scores are tied
    # that rounding decides who comes first, in both versions; their q-values are then not comparable.
    key = ["group_id", "decoy_rank"]
    want, got = want.sort_values(key).reset_index(drop=True), got.sort_values(key).reset_index(drop=True)
    np.testing.assert_allclose(got["score"], want["score"], rtol=1e-11, atol=1e-11)
    drop = ["score"] if q_values else ["score", "protein_q", "is_picked_winner"]
    pd.testing.assert_frame_equal(got.drop(columns=drop), want.drop(columns=drop), check_exact=True)
    return int(want["group_id"].nunique())


@pytest.mark.parametrize("m", [1, 3])
@pytest.mark.parametrize("ties", [False, True])
def test_equals_the_reference(m: int, ties: bool) -> None:
    groups = [_same(_instance(seed, 900, 260, m, 0.7, ties), not ties) for seed in range(12)]
    assert min(groups) > 50
    assert _same(_instance(99, 6000, 1500, m, 0.5, ties), not ties) > 500


def test_equals_the_reference_on_small_and_odd_inputs() -> None:
    for seed in range(60):
        _same(_instance(seed, int(1 + seed % 12), int(1 + seed % 5), 3, 0.8))
    for seed in range(20):
        _same(_instance(seed, 80, 30, 3, 0.3))
    sc, t, dr, op, offset, protein, names, m = _instance(1, 40, 10, 3, 0.9)
    _same((sc[:0], t[:0], dr[:0], op[:0], offset, protein, names, m))
    no_protein = np.zeros_like(offset)
    _same((sc, t, dr, op, no_protein, protein[:0], names, m))


def test_does_not_depend_on_the_order_of_rows_or_proteins() -> None:
    sc, t, dr, op, offset, protein, names, m = _instance(5, 3000, 700, 3, 0.6)
    a = infer_protein_groups(sc, dr, op, offset, protein, names, m, 1)
    rng = np.random.default_rng(0)
    o, new = rng.permutation(sc.size), rng.permutation(len(names))
    renamed = [""] * len(names)
    for i, n in enumerate(new.tolist()):
        renamed[n] = names[i]
    b = infer_protein_groups(sc[o], dr[o], op[o], offset, new[protein].astype(np.int32), renamed, m, 5)
    pd.testing.assert_frame_equal(a.table, b.table, check_exact=True)


def test_group_names_and_q_values_of_matches() -> None:
    args = _instance(8, 500, 150, 3, 0.5)
    sc, t, dr, op, offset, protein, names, m = args
    g = infer_protein_groups(sc, dr, op, offset, protein, names, m)
    rows, group_of = reference(*args)
    q_of = {r["protein_group"]: r["protein_q"] for r in rows}
    every_op, every_dr = np.repeat(np.arange(500), m + 1), np.tile(np.arange(m + 1), 500)
    want = [group_of.get((int(p), int(r)), "none") for p, r in zip(every_op, every_dr)]
    assert g.name_of(every_op, every_dr, ["none"] * len(want)) == want
    np.testing.assert_array_equal(g.q_of(every_op, every_dr), [q_of.get(n, 1.0) for n in want])


def test_refuses_inconsistent_arrays() -> None:
    one = np.ones(1)
    with pytest.raises(ValueError):
        ext.infer_protein_groups(np.array([0, 2]), np.array([0]), one, np.array([1], dtype=np.uint64), np.array([0]), [0])
    with pytest.raises(IndexError):
        ext.infer_protein_groups(np.array([0, 1]), np.array([4]), one, np.array([1], dtype=np.uint64), np.array([0]), [0])
    with pytest.raises(ValueError):
        ext.infer_protein_groups(np.array([0, 1, 1]), np.array([0]), np.ones(2), np.array([1], dtype=np.uint64), np.array([0]), [1, 0])


def test_values_that_are_not_numbers_are_refused() -> None:
    args = _instance(3, 200, 60, 3, 0.7, False)
    scores = np.asarray(args[0], dtype=np.float64).copy()
    scores[5] = np.nan
    with pytest.raises(ValueError, match="finite"):
        picked_protein_group_fdr(scores, *args[1:])
    offset, protein, rank = np.array([0, 1, 2]), np.array([0, 1], dtype=np.int32), np.array([0, 1], dtype=np.int32)
    names = np.array([1, 2], dtype=np.uint64)
    for bad in (np.nan, -0.1, np.inf):
        with pytest.raises(ValueError, match="probabilities"):
            ext.infer_protein_groups(offset, protein, np.array([0.5, bad]), names, rank, np.array([0, 1], dtype=np.int32))
