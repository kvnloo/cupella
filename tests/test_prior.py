"""Evidence from the other peptides of a protein: exact arithmetic, exact counting, adversarial cycle/overflow guards, and protein isolation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import isotonic_regression

import cupella
from cupella import _cupella_ext as ext
from cupella import engine, twin
from cupella.fdr import multi_knockoff_qvalues
from cupella.prior import MatchOdds, ScoreRatio, SearchSpace

M = 3


def _space(proteins_of: list[list[int]], n_proteins: int) -> SearchSpace:
    offset = np.concatenate([[0], np.cumsum([len(p) for p in proteins_of])])
    protein = np.array([g for p in proteins_of for g in p], dtype=np.int32)
    return SearchSpace.complete(offset, protein, n_proteins)


def _world(seed: int, n_proteins: int = 1500, per: int = 20, present: float = 0.3, gap: float = 4.0) -> tuple[np.ndarray, ...]:
    """Peptides of proteins that are absent or yield each of their peptides at some rate; a target and M decoys of each."""
    rng = np.random.default_rng(seed)
    protein = np.repeat(np.arange(n_proteins), per)
    rate = np.where(rng.random(n_proteins) < present, rng.beta(2, 3, n_proteins), 0.0)
    there = rng.random(protein.size) < rate[protein]
    score = rng.normal(0.0, 1.0, (protein.size, M + 1))
    score[there, 0] += gap
    return protein, there, score, np.tile(np.arange(M + 1), protein.size), np.repeat(np.arange(protein.size), M + 1)


def _odds(protein: np.ndarray, score: np.ndarray, rank: np.ndarray, peptide: np.ndarray, n_threads: int = 2) -> tuple[np.ndarray, MatchOdds]:
    space = SearchSpace.complete(np.arange(protein.size + 1), protein, int(protein.max()) + 1)
    odds = MatchOdds(score.ravel(), rank == 0, peptide, space, M, True, n_threads)
    return odds(score.ravel(), peptide), odds


def test_prior_equals_the_plain_reference() -> None:
    rng = np.random.default_rng(3)
    for seed in range(8):
        n_proteins, n = 25, 160
        proteins_of = [sorted(set(rng.integers(0, n_proteins - 2, rng.choice([0, 1, 2, 3], p=[0.03, 0.72, 0.2, 0.05])).tolist())) for _ in range(n)]
        proteins_of = [p + [g + n_proteins - 2 for g in p if g < 2] for p in proteins_of]
        present = rng.random(n_proteins) < 0.4
        factor = np.where([bool(p) and present[p].any() for p in proteins_of], np.exp(rng.normal(4, 3, n)), np.exp(rng.normal(-1, 1, n))) * (rng.random(n) < 0.7)
        space = _space(proteins_of, n_proteins)
        extra = rng.integers(0, 6, n_proteins)
        extra[-2:] = extra[:2]
        searched = space.searched + extra
        got, rate, law, _ = ext.protein_prior(space.offset, space.protein, factor, searched, n + int(extra.sum()), 1 + seed % 3)
        want, want_rate, want_law = twin.ref_protein_prior(proteins_of, factor.tolist(), searched.tolist(), n + int(extra.sum()))
        np.testing.assert_allclose(rate, want_rate, rtol=1e-12)
        np.testing.assert_allclose(law, want_law, rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-8)


def test_score_ratio_without_prior_is_isotonic_regression() -> None:
    rng = np.random.default_rng(5)
    score = np.concatenate([rng.normal(2.5, 1.0, 900), rng.normal(0, 1, 700), rng.normal(0, 1, 2100)])
    target = np.arange(score.size) < 1600
    at, value, slope = ext.score_ratio(score, target.astype(np.uint8), np.zeros(score.size), float(M), False)
    order = np.argsort(score)
    # Initial blocks of 16 rows with any trailing <16 remainder merged into the top block.
    start = np.arange(0, score.size, 16)
    if start.size >= 2 and score.size - int(start[-1]) < 16:
        start = start[:-1]
    rows = np.diff(np.append(start, score.size))
    hits = np.add.reduceat(target[order].astype(float), start)
    fit = isotonic_regression(hits / rows, weights=rows)
    wanted = []
    # At log_odds = 0, p = 0.5 and single=False uses odds (1 + p * L) / M => L = 2 * (M * t / (n - t + 0.5) - 1)
    for a, b in zip(fit.blocks[:-1], fit.blocks[1:]):
        t, n = hits[a:b].sum(), rows[a:b].sum()
        wanted.append((np.add.reduceat(score[order], start)[a:b].sum() / n, 2.0 * (M * t / (n - t + 0.5) - 1.0)))
    wanted = [(x, np.log(v)) for x, v in wanted if v > 0]
    kept = {round(float(x), 9): float(v) for x, v in zip(at, value)}
    shared = [(kept[round(float(x), 9)], v) for x, v in wanted if round(float(x), 9) in kept]
    assert len(shared) == len(kept) >= 10
    np.testing.assert_allclose([a for a, _ in shared], [b for _, b in shared], atol=1e-6)
    assert slope > 0 and (np.diff(value) >= 0).all()


def test_score_ratio_finds_the_true_one_under_any_prior() -> None:
    rng = np.random.default_rng(6)
    prior = rng.normal(-1.0, 2.5, 60000)
    there = rng.random(prior.size) < 1 / (1 + np.exp(-prior))
    score = rng.normal(0, 1, (prior.size, M + 1))
    score[there, 0] += 3.0
    rank = np.tile(np.arange(M + 1), prior.size)
    ratio = ScoreRatio(score.ravel(), rank == 0, np.repeat(prior, M + 1), M, True)
    x = np.linspace(0.5, 4.5, 9)
    np.testing.assert_allclose(ratio(x), 3.0 * x - 4.5, atol=0.35)


def test_counting_decoys_stays_exact_and_finds_more() -> None:
    more, false, called = 0, 0, 0
    for seed in range(6):
        protein, there, score, rank, peptide = _world(seed)
        joint, _ = _odds(protein, score, rank, peptide)
        n = {}
        for name, s in (("alone", score.ravel()), ("joint", joint)):
            q, won = multi_knockoff_qvalues(s, rank == 0, peptide, M)
            hit = peptide[(rank == 0) & won & (q <= 0.01)]
            n[name] = int(there[hit].sum())
            if name == "joint":
                false += int((~there[hit]).sum())
                called += hit.size
        more += n["joint"] - n["alone"]
        assert n["joint"] > 1.05 * n["alone"]
    assert false / called < 0.0125, (false, called)


def test_absent_peptides_of_present_proteins_win_and_lose_like_their_decoys() -> None:
    """The prior is high for them, for the target and for its decoys: above any cut there is one target per M decoys."""
    targets = decoys = 0
    for seed in range(6):
        protein, there, score, rank, peptide = _world(seed, present=1.0, gap=5.0)
        joint, _ = _odds(protein, score, rank, peptide)
        q, won = multi_knockoff_qvalues(joint, rank == 0, peptide, M)
        cut = joint[(rank == 0) & won & (q <= 0.05)].min()
        absent = ~there[peptide] & won & (joint >= cut)
        targets += int((absent & (rank == 0)).sum())
        decoys += int((absent & (rank > 0)).sum())
    expected = (targets + decoys) / (M + 1)
    assert targets + decoys > 1500
    assert abs(targets - expected) < 4 * np.sqrt(expected), (targets, decoys)


def test_nothing_is_found_where_nothing_is() -> None:
    for seed in range(40):
        protein, _, score, rank, peptide = _world(seed, n_proteins=150, present=0.0)
        joint, _ = _odds(protein, score, rank, peptide)
        assert np.isfinite(joint).all()
        q, won = multi_knockoff_qvalues(joint, rank == 0, peptide, M)
        assert not ((rank == 0) & won & (q <= 0.01)).any()


def test_order_names_and_threads_do_not_matter() -> None:
    protein, _, score, rank, peptide = _world(1, n_proteins=400)
    joint, _ = _odds(protein, score, rank, peptide, 1)
    assert np.array_equal(joint, _odds(protein, score, rank, peptide, 7)[0])
    rng = np.random.default_rng(0)
    other = rng.permutation(400)
    np.testing.assert_allclose(_odds(other[protein], score, rank, peptide)[0], joint, atol=1e-9)
    p = rng.permutation(rank.size)
    space = SearchSpace.complete(np.arange(protein.size + 1), protein, 400)
    again = MatchOdds(score.ravel()[p], rank[p] == 0, peptide[p], space, M, True, 2)(score.ravel()[p], peptide[p])
    np.testing.assert_allclose(again, joint[p], atol=1e-9)


def test_peptides_that_are_not_listed_count_as_searched() -> None:
    protein, _, score, rank, peptide = _world(2, n_proteins=300)
    rng = np.random.default_rng(4)
    seen = np.sort(rng.choice(protein.size, protein.size // 2, replace=False))
    rows = np.isin(peptide, seen)
    full = SearchSpace.complete(np.arange(protein.size + 1), protein, 300)
    part = SearchSpace(np.arange(seen.size + 1), protein[seen].astype(np.int32), full.searched, full.n_searched)
    number = np.searchsorted(seen, peptide[rows])
    a = MatchOdds(score.ravel()[rows], rank[rows] == 0, peptide[rows], full, M, True, 2)
    b = MatchOdds(score.ravel()[rows], rank[rows] == 0, number, part, M, True, 2)
    np.testing.assert_allclose(a.log_odds[seen], b.log_odds, atol=1e-9)


def test_a_shared_peptide_speaks_for_the_protein_that_is_there() -> None:
    """Every present protein has an absent twin that shares ten of its peptides. The twin's own peptides are as unlikely as those of any absent protein."""
    rng = np.random.default_rng(8)
    n, per = 600, 25
    present = np.arange(n) < 200
    proteins_of = [[k // per] for k in range(n * per)]
    for g in range(200):
        for j in range(10):
            proteins_of[g * per + j].append(n + g)
    of_twins = len(proteins_of)
    proteins_of += [[n + g] for g in range(200) for _ in range(per - 10)]
    there = np.array([p[0] < n and present[p[0]] for p in proteins_of]) & (rng.random(len(proteins_of)) < 0.6)
    score = rng.normal(0, 1, (there.size, M + 1))
    score[there, 0] += 4.5
    rank, peptide = np.tile(np.arange(M + 1), there.size), np.repeat(np.arange(there.size), M + 1)
    prior = MatchOdds(score.ravel(), rank == 0, peptide, _space(proteins_of, n + 200), M, True, 2).log_odds
    own = np.arange(of_twins)
    absent = np.median(prior[own[~present[own // per]]])
    assert np.median(prior[of_twins:]) < absent + 1.0
    assert np.median(prior[own[present[own // per]]]) > absent + 5.0


def test_a_protein_with_one_peptide_gets_the_average_rate() -> None:
    """Nothing is known of it but how proteins are in general: its prior is finite, and lies between those of absent and present proteins."""
    protein, there, score, rank, peptide = _world(9, n_proteins=600)
    lone = 200
    protein = np.concatenate([protein, 600 + np.arange(lone)])
    rng = np.random.default_rng(9)
    extra = rng.normal(0, 1, (lone, M + 1))
    extra[: lone // 2, 0] += 7.0
    score = np.concatenate([score, extra])
    rank, peptide = np.tile(np.arange(M + 1), protein.size), np.repeat(np.arange(protein.size), M + 1)
    joint, odds = _odds(protein, score, rank, peptide)
    single = odds.log_odds[-lone:]
    assert np.isfinite(odds.log_odds).all() and np.ptp(single) < 1e-9
    assert np.quantile(odds.log_odds[:-lone], 0.1) < single[0] < np.quantile(odds.log_odds[:-lone], 0.95)
    q, won = multi_knockoff_qvalues(joint, rank == 0, peptide, M)
    hit = (rank == 0) & won & (q <= 0.01)
    assert hit[(peptide >= protein.size - lone) & (peptide < protein.size - lone // 2)].sum() > 0.9 * lone / 2


def test_peptides_without_a_protein_are_not_starved() -> None:
    """Nothing is known of their proteins: they get the average rate of a protein, and good matches among them are found."""
    protein, there, score, rank, peptide = _world(12, n_proteins=600)
    n = protein.size
    nameless = 300
    rng = np.random.default_rng(12)
    extra = rng.normal(0, 1, (nameless, M + 1))
    extra[: nameless // 2, 0] += 7.0
    score = np.concatenate([score, extra])
    offset = np.concatenate([np.arange(n + 1), np.full(nameless, n)])
    rank, peptide = np.tile(np.arange(M + 1), n + nameless), np.repeat(np.arange(n + nameless), M + 1)
    odds = MatchOdds(score.ravel(), rank == 0, peptide, SearchSpace.complete(offset, protein, 600), M, True, 2)
    q, won = multi_knockoff_qvalues(odds(score.ravel(), peptide), rank == 0, peptide, M)
    hit = (rank == 0) & won & (q <= 0.01)
    assert np.ptp(odds.log_odds[n:]) == 0 and np.quantile(odds.log_odds[:n], 0.1) < odds.log_odds[n] < np.quantile(odds.log_odds[:n], 0.95)
    assert hit[(peptide >= n) & (peptide < n + nameless // 2)].sum() > 0.9 * nameless / 2


def test_a_database_of_three_million_proteins() -> None:
    """500 proteins of a metaproteome are there. Of 75 million peptides only those with a match are listed; the others count by number."""
    rng = np.random.default_rng(13)
    n, per, present = 3_000_000, 25, 500
    rate = rng.beta(2, 3, present)
    there = np.flatnonzero(rng.random(present * per) < np.repeat(rate, per))
    chance = np.unique(rng.integers(0, n * per, 80_000))
    listed = np.union1d(there, chance)
    is_there = np.isin(listed, there)
    peptide = np.concatenate([np.arange(listed.size)] + [rng.integers(0, listed.size, 80_000) for _ in range(M)])
    rank = np.concatenate([np.zeros(listed.size, int)] + [np.full(80_000, r) for r in range(1, M + 1)])
    score = rng.normal(0, 1, rank.size)
    score[: listed.size][is_there] += 4.5
    space = SearchSpace(np.arange(listed.size + 1), (listed // per).astype(np.int32), np.full(n, per), n * per)
    odds = MatchOdds(score, rank == 0, peptide, space, M, False, 4)
    joint = odds(score, peptide)
    assert np.isfinite(odds.log_odds).all()

    def called(s: np.ndarray) -> np.ndarray:
        order = np.argsort(-s)
        decoys = np.cumsum(rank[order] > 0)
        targets = np.cumsum(rank[order] == 0)
        good = np.flatnonzero((1 + decoys) / (M * np.maximum(1, targets)) <= 0.01)
        hit = order[: good[-1] + 1]
        return hit[rank[hit] == 0]

    alone, both = called(score), called(joint)
    assert is_there[both].sum() > 1.05 * is_there[alone].sum()
    assert (~is_there[both]).sum() <= 0.02 * both.size


def test_a_database_with_every_protein_twice_gives_the_same_calls() -> None:
    protein, there, score, rank, peptide = _world(14, n_proteins=800)
    once = MatchOdds(score.ravel(), rank == 0, peptide, SearchSpace.complete(np.arange(protein.size + 1), protein, 800), M, True, 2)
    twice = MatchOdds(score.ravel(), rank == 0, peptide, SearchSpace.complete(2 * np.arange(protein.size + 1), np.column_stack([protein, protein + 800]).ravel(), 1600), M, True, 2)
    called = []
    for odds in (once, twice):
        q, won = multi_knockoff_qvalues(odds(score.ravel(), peptide), rank == 0, peptide, M)
        called.append((rank == 0) & won & (q <= 0.01))
    assert (called[0] == called[1]).all()
    np.testing.assert_allclose(once.log_odds, twice.log_odds, atol=1e-9)


def test_malformed_input_is_refused() -> None:
    one, two = np.array([0, 1]), np.array([0, 1, 2])
    ok = np.array([1.0])
    for args in (
        (two, np.array([0]), ok, np.array([1]), 1),
        (one, np.array([4]), ok, np.array([1]), 1),
        (one, np.array([0]), np.array([np.nan]), np.array([1]), 1),
        (one, np.array([0]), np.array([-1.0]), np.array([1]), 1),
        (np.array([1, 1]), np.array([0]), ok, np.array([1]), 1),
        (one, np.array([0]), ok, np.array([-1]), 1),
        (one, np.array([0]), ok, np.array([1]), -1),
    ):
        with pytest.raises((ValueError, IndexError)):
            ext.protein_prior(*args)
    for score, odds, md in (
        (np.array([np.nan, 1.0]), np.zeros(2), 3.0),
        (np.ones(2), np.array([np.inf, 0.0]), 3.0),
        (np.ones(2), np.zeros(3), 3.0),
        (np.ones(2), np.zeros(2), float("inf")),
        (np.ones(2), np.zeros(2), float("nan")),
        (np.ones(2), np.zeros(2), 0.0),
    ):
        with pytest.raises(ValueError):
            ext.score_ratio(score, np.array([1, 0], dtype=np.uint8), odds, md, False)
    empty = MatchOdds(np.zeros(0), np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int64), _space([[0]], 1), M, True, 1)
    assert empty(np.zeros(0), np.zeros(0, dtype=np.int64)).size == 0


def test_proteins_rest_on_the_peptides_own_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The prior of a peptide comes from its proteins, so it must not come back to them: the protein table is the same without it."""
    from test_mixture import _acquisition, _fasta, _peptides

    rng = np.random.default_rng(17)
    peptides = _peptides(rng, 2400)
    fasta = _fasta(tmp_path / "db.fasta", peptides)
    a, _ = _acquisition(rng, peptides[:900], 1500, 0.5)
    b, _ = _acquisition(rng, peptides[:600], 1500, 0.5)
    files = [str(a.write(tmp_path / "a.mzML")), str(b.write(tmp_path / "b.mzML"))]
    with_prior = cupella.search(files, fasta=str(fasta), threads=2)
    assert with_prior.diagnostics["rescoring"]["protein_prior"]["experiment"]["expected_peptides"] > 100

    class Alone(MatchOdds):
        def __call__(self, score: np.ndarray, peptide: np.ndarray) -> np.ndarray:
            return score

    monkeypatch.setattr(engine, "MatchOdds", Alone)
    without = cupella.search(files, fasta=str(fasta), threads=2)
    pd.testing.assert_frame_equal(with_prior.proteins, without.proteins)
    for column in ("own_score", "protein_q", "run_protein_q"):
        np.testing.assert_array_equal(with_prior.psms[column], without.psms[column])
    np.testing.assert_array_equal(without.psms["score"], without.psms["own_score"])
    found = [int((r.psms["is_target"] & (r.psms["spectrum_q"] <= 0.01)).sum()) for r in (with_prior, without)]
    assert found[0] >= found[1] > 500


# --- Adversarial Regression Tests for Adversarial Regression Tests ---

def test_cyclic_4isoform_exchangeability_no_self_leak() -> None:
    """Fix #1: Label-free W_p + component-disjoint CV eliminates cyclic BP self-feedback on 4-isoform paralog families."""
    t_hits = d_hits = 0
    for seed in range(10):
        rng = np.random.default_rng(100 + seed)
        n_fam = 120
        n_abs = 200
        proteins_of: list[list[int]] = []
        is_present_pep: list[bool] = []
        is_abs_iso_uniq: list[bool] = []
        # Each family: 1 present isoform + 3 absent isoforms sharing 6 present peptides; absent isoforms have 3 unique absent peptides each
        for f in range(n_fam):
            g0 = 4 * f
            fam_g = [g0, g0 + 1, g0 + 2, g0 + 3]
            for _ in range(6):
                proteins_of.append(fam_g)
                is_present_pep.append(True)
                is_abs_iso_uniq.append(False)
            # 1 unique peptide on present isoform g0 (only 50% detected)
            proteins_of.append([g0])
            is_present_pep.append(bool(rng.random() < 0.5))
            is_abs_iso_uniq.append(False)
            for j in (1, 2, 3):
                for _ in range(3):
                    proteins_of.append([g0 + j])
                    is_present_pep.append(False)
                    is_abs_iso_uniq.append(True)
        base_g = 4 * n_fam
        for a in range(n_abs):
            for _ in range(12):
                proteins_of.append([base_g + a])
                is_present_pep.append(False)
                is_abs_iso_uniq.append(False)
        n_pep = len(proteins_of)
        n_prot = base_g + n_abs
        there = np.asarray(is_present_pep, dtype=bool)
        abs_uniq = np.asarray(is_abs_iso_uniq, dtype=bool)
        score = rng.normal(0.0, 1.0, (n_pep, M + 1))
        score[there, 0] += 4.2
        rank = np.tile(np.arange(M + 1), n_pep)
        peptide = np.repeat(np.arange(n_pep), M + 1)
        space = _space(proteins_of, n_prot)
        odds = MatchOdds(score.ravel(), rank == 0, peptide, space, M, True, 2)
        joint = odds(score.ravel(), peptide)

        # Direct target-decoy swap invariance on an absent unique isoform peptide!
        if seed == 0:
            p_test = int(np.flatnonzero(abs_uniq)[0])
            sc_swap = score.copy()
            sc_swap[p_test, 0], sc_swap[p_test, 1] = 4.0, 0.0
            odds_t = MatchOdds(sc_swap.ravel(), rank == 0, peptide, space, M, True, 2)
            sc_swap[p_test, 0], sc_swap[p_test, 1] = 0.0, 4.0
            odds_d = MatchOdds(sc_swap.ravel(), rank == 0, peptide, space, M, True, 2)
            assert float(odds_t.log_odds[p_test] - odds_d.log_odds[p_test]) < 0.05

        _, won = multi_knockoff_qvalues(joint, rank == 0, peptide, M)
        # Fixed top-tail cut on absent unique isoform peptides: T/(T+D) must stay near 1/(M+1) = 0.25!
        m_au = abs_uniq[peptide] & won & (joint >= np.quantile(joint[abs_uniq[peptide] & won], 0.90))
        t_hits += int((m_au & (rank == 0)).sum())
        d_hits += int((m_au & (rank > 0)).sum())
    tot = t_hits + d_hits
    exp_t = tot / (M + 1)
    z = (t_hits - exp_t) / np.sqrt(tot * (1.0 / (M + 1)) * (M / (M + 1)))
    assert abs(z) < 3.0, f"Cyclic isoform T/D bias: T={t_hits}, D={d_hits}, z={z:.2f}"


def test_many_paralog_shared_peptide_no_overflow_or_nan() -> None:
    """Fix #2 & #3: 65 present paralogs sharing 1 peptide must not underflow/overflow protein_prior, twin, or DDA MatchOdds."""
    rng = np.random.default_rng(2026)
    n_par = 65
    per = 15
    proteins_of = [[g] for g in range(n_par) for _ in range(per)]
    proteins_of.append(list(range(n_par)))  # 1 peptide shared across all 65 present paralogs!
    # Add 200 absent proteins
    for a in range(200):
        for _ in range(per):
            proteins_of.append([n_par + a])
    n_pep = len(proteins_of)
    n_prot = n_par + 200
    there = np.zeros(n_pep, dtype=bool)
    there[: n_par * per + 1] = True
    score = rng.normal(0.0, 1.0, (n_pep, M + 1))
    score[there, 0] += 5.0
    rank = np.tile(np.arange(M + 1), n_pep)
    peptide = np.repeat(np.arange(n_pep), M + 1)
    space = _space(proteins_of, n_prot)

    # Direct protein_prior & twin parity without ZeroDivisionError or +690.78 blowup
    factor = np.where(there, 500.0, 0.0)
    got, _, _, _ = ext.protein_prior(space.offset, space.protein, factor, space.searched, space.n_searched, 2)
    want, _, _ = twin.ref_protein_prior(proteins_of, factor.tolist(), space.searched.tolist(), space.n_searched)
    assert np.all(np.isfinite(got)) and float(np.max(np.abs(got))) <= 40.0
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)

    # DDA MatchOdds(single=False) must stay finite and monotone with zero PAVA collapse
    odds = MatchOdds(score.ravel(), rank == 0, peptide, space, M, False, 2)
    joint = odds(score.ravel(), peptide)
    assert np.all(np.isfinite(joint))
    assert odds.ratio is not None and odds.ratio.valid
    assert float(odds.ratio(np.array([5.0]))[0]) > 3.0


def test_bimodal_mixed_prior_block_finds_global_mle() -> None:
    """Fix #4: ScoreRatio::best() finds global MLE on bimodal mixed-prior blocks instead of aborting at -40."""
    # 100 targets at log_odds=-6, 2 decoys at log_odds=+6, plus background null block
    rng = np.random.default_rng(42)
    n_bg = 400
    s_bg = rng.normal(0.0, 0.5, n_bg)
    t_bg = (np.arange(n_bg) % 4 == 0).astype(np.uint8)
    lo_bg = np.zeros(n_bg)
    # High bimodal block at score=6.0
    s_hi = np.full(102, 6.0)
    t_hi = np.array([1] * 100 + [0] * 2, dtype=np.uint8)
    lo_hi = np.array([-6.0] * 100 + [6.0] * 2, dtype=np.float64)
    sc = np.concatenate([s_bg, s_hi])
    tg = np.concatenate([t_bg, t_hi])
    lo = np.concatenate([lo_bg, lo_hi])
    for single in (True, False):
        at, val, slope = ext.score_ratio(sc, tg, lo, 3.0, single)
        assert at.size >= 1 and float(val[-1]) > 5.0, f"Bimodal MLE aborted for single={single}: {at}, {val}"


def test_learn_law_resets_across_bp_sweeps_no_support_collapse() -> None:
    """Fix #5: Resetting r.law per BP sweep revives low-rate grid points after noisy-OR explains away 200 shared peptides."""
    n_pairs = 10
    n_shared = 200
    n_uniq = 50
    proteins_of: list[list[int]] = []
    factor_l: list[float] = []
    for i in range(n_pairs):
        g_pres, g_twin = 2 * i, 2 * i + 1
        for _ in range(n_shared):
            proteins_of.append([g_pres, g_twin])
            factor_l.append(500.0)
        for _ in range(n_uniq):
            proteins_of.append([g_pres])
            factor_l.append(500.0)
        for _ in range(n_uniq):
            proteins_of.append([g_twin])
            factor_l.append(0.0)
    space = _space(proteins_of, 2 * n_pairs)
    factor = np.asarray(factor_l, dtype=np.float64)
    lo, _, law, _ = ext.protein_prior(space.offset, space.protein, factor, space.searched, space.n_searched, 2)
    want, _, want_law = twin.ref_protein_prior(proteins_of, factor_l, space.searched.tolist(), space.n_searched)
    np.testing.assert_allclose(lo, want, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(law, want_law, rtol=1e-6, atol=1e-8)
    # Absent twin unique peptides (last 50 of each pair) must have strongly negative log-odds (< -4.0), never +1.21!
    twin_idx = [i * (n_shared + 2 * n_uniq) + n_shared + n_uniq for i in range(n_pairs)]
    assert float(np.median(lo[twin_idx])) < -4.0


def test_top_tail_remainder_block_and_near_tied_knots_clamped() -> None:
    """Top-tail remainder & near-tied knots: n % 16 == 1 top remainder merges cleanly and near-tied knots never blow up."""
    rng = np.random.default_rng(77)
    n = 16 * 50 + 1  # 801 -> n % 16 == 1
    sc = rng.normal(0.0, 1.0, n)
    tg = (np.arange(n) % 4 == 0).astype(np.uint8)
    sc[tg == 1] += 2.0
    sc[-1] = 10.0  # single top outlier
    lo = np.zeros(n)
    tg[-1] = 1
    sr_t = ScoreRatio(sc, tg, lo, M, True)
    tg[-1] = 0
    sr_d = ScoreRatio(sc, tg, lo, M, True)
    # Trailing 1-row remainder at 10.0 must be absorbed into the preceding >=16-row block (never a 1-row knot at 10.0!)
    assert sr_t.valid and sr_d.valid
    assert float(sr_t.at[-1]) < 6.0 and float(sr_d.at[-1]) < 6.0
    assert abs(float(sr_t.at[-1] - sr_d.at[-1])) < 1e-9

    # Near-tied knots must produce invalid (or clamped [-40, 40]) output, never 1e12!
    sc_tie = np.concatenate([np.full(32, 2.0), np.full(32, 2.0 + 1e-11)])
    tg_tie = np.array([1] * 16 + [0] * 16 + [1] * 28 + [0] * 4, dtype=np.uint8)
    sr_tie = ScoreRatio(sc_tie, tg_tie, np.zeros(64), M, True)
    assert not sr_tie.valid


def test_sparse_search_space_no_false_merge_and_dedup_and_wide_lo() -> None:
    """Sparse SearchSpace & deduplication: partial SearchSpace never collapses distinct proteins; duplicate IDs deduped; wide log_odds bounded."""
    # Two distinct proteins g0, g1 each with searched=10, sharing 1 hit peptide p0 (factor=10) + 9 distinct unlisted peptides each
    full_prots = [[0, 1]] + [[0] for _ in range(9)] + [[1] for _ in range(9)] + [[g] for g in range(2, 22) for _ in range(10)]
    full_sp = _space(full_prots, 22)
    full_f = np.zeros(len(full_prots), dtype=np.float64)
    full_f[0] = 10.0
    # Sparse space listing ONLY hit peptide p0 (as in sharded DDA!)
    part_sp = SearchSpace(np.array([0, 2], dtype=np.int64), np.array([0, 1], dtype=np.int32), full_sp.searched, full_sp.n_searched)
    lo_full, _, _, _ = ext.protein_prior(full_sp.offset, full_sp.protein, full_f, full_sp.searched, full_sp.n_searched, 1)
    lo_part, _, _, _ = ext.protein_prior(part_sp.offset, part_sp.protein, np.array([10.0]), part_sp.searched, part_sp.n_searched, 1)
    assert abs(float(lo_full[0] - lo_part[0])) < 1e-9

    # Duplicate protein IDs [0, 1, 1] must match [0, 1]
    lo_a, _, _, _ = ext.protein_prior(np.array([0, 2]), np.array([0, 1], dtype=np.int32), np.array([5.0]), np.array([5, 5]), 10, 1)
    lo_b, _, _, _ = ext.protein_prior(np.array([0, 3]), np.array([0, 1, 1], dtype=np.int32), np.array([5.0]), np.array([5, 5]), 10, 1)
    np.testing.assert_allclose(lo_a, lo_b, atol=1e-12)

    # Empty known in twin.ref_protein_prior must not raise ZeroDivisionError
    want_e, _, _ = twin.ref_protein_prior([[]], [0.0], [0], 0)
    assert np.all(np.isfinite(want_e))

    # Wide finite log_odds [-1e10, 1e10] must be clamped to [-40, 40] cleanly without OOM
    sc_w = np.linspace(-2.0, 5.0, 64)
    tg_w = (np.arange(64) % 4 == 0).astype(np.uint8)
    lo_w = np.linspace(-1e10, 1e10, 64)
    at_w, val_w, _ = ext.score_ratio(sc_w, tg_w, lo_w, 3.0, False)
    assert np.all(np.isfinite(val_w))


def test_near_copy_families_5_to_60_all_absent_null_symmetry() -> None:
    """Adversarial null: families of 5 to 60 near-copies sharing >=2 peptides, all absent, T and D drawn alike -> null 1/(m+1) win share."""
    t_win = d_win = 0
    for seed in range(6):
        rng = np.random.default_rng(500 + seed)
        proteins_of: list[list[int]] = []
        g_cur = 0
        for fam_sz in (5, 10, 20, 40, 60):
            fam = list(range(g_cur, g_cur + fam_sz))
            # 3 fully shared peptides + 2 pairwise-overlapping peptides + 2 unique peptides per member
            for _ in range(3):
                proteins_of.append(fam)
            for j in range(fam_sz):
                proteins_of.append([fam[j], fam[(j + 1) % fam_sz]])
                proteins_of.append([fam[j], fam[(j + 2) % fam_sz]])
                proteins_of.append([fam[j]])
                proteins_of.append([fam[j]])
            g_cur += fam_sz
        n_pep = len(proteins_of)
        score = rng.normal(0.0, 1.0, (n_pep, M + 1))
        rank = np.tile(np.arange(M + 1), n_pep)
        peptide = np.repeat(np.arange(n_pep), M + 1)
        space = _space(proteins_of, g_cur)
        odds = MatchOdds(score.ravel(), rank == 0, peptide, space, M, True, 2)
        joint = odds(score.ravel(), peptide)
        q, won = multi_knockoff_qvalues(joint, rank == 0, peptide, M)
        assert not ((rank == 0) & won & (q <= 0.01)).any()
        top10 = won & (joint >= np.quantile(joint[won], 0.90))
        t_win += int((top10 & (rank == 0)).sum())
        d_win += int((top10 & (rank > 0)).sum())
    tot = t_win + d_win
    exp_t = tot / (M + 1)
    z = (t_win - exp_t) / np.sqrt(tot * (1.0 / (M + 1)) * (M / (M + 1)))
    assert abs(z) < 3.5, f"All-absent near-copy family null bias: T={t_win}, D={d_win}, z={z:.2f}"
