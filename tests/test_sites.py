"""Which residues carry the phosphates: the evidence of every placement, its weights, and the error of what is reported."""
from __future__ import annotations

import math

import numpy as np
import pytest

from cupella import _cupella_ext as ext
from cupella import ptm
from test_mixture import C13, MASS, PROTON, WATER, _masses, _Mzml, _peptides, _table

PHOS, LOSS = 79.96633089, 97.97689557


def place(run, spec: int, seq: str, z: int, k: int = 1, tol=None, fixed: tuple = (), masses=None, sites: tuple[int, ...] | None = None, alanine: bool = False):
    """The placements of `k` phosphates on one match, by a spectrum model that has learned nothing but the m/z range of the spectrum."""
    tol = ext.FragmentTolerance(20.0, 0.0015, 0.0, 0.0) if tol is None else tol
    masses = ext.ResidueMasses(True) if masses is None else masses
    sites = tuple(i for i, c in enumerate(seq) if c in "STY") if sites is None else sites
    width = max(2, len(fixed) + 1)

    def table(rows: list[list[tuple[int, float]]]):
        pos, mass = np.full((len(rows), width), -1, dtype=np.int16), np.zeros((len(rows), width))
        for i, r in enumerate(rows):
            for j, (p, d) in enumerate(r):
                pos[i, j], mass[i, j] = p, d
        return ext.MatchTable([spec] * len(rows), [seq] * len(rows), [z] * len(rows), pos, mass)

    n = len(sites)
    models = ext.fit_spectrum_models(run, table([[*fixed, (s, PHOS)] for s in sites]), np.ones(n, np.uint8), np.zeros(n, np.uint8), np.zeros(n, np.int32), 2, masses, tol, 1)
    parts = [(table([list(fixed)]), np.array([k], dtype=np.int32), np.zeros(1, dtype=np.int32), None)]
    out = ptm.place_phosphates(run, models, parts, np.zeros(1, dtype=np.int64), np.ones(1), ptm.SiteModel(), alanine, [{"sequence": seq, "spec_idx": spec}], 1)
    return out[0] if out else None


def best(record) -> tuple[list[int], float]:
    i = int(np.argmax(record["prob"]))
    return record["sites"][i].tolist(), float(record["prob"][i])


# --------------------------------------------------------------------------- a run of phosphopeptides with known sites

def _phospho_fragments(seq: str, z: int, sites: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, float]:
    """The simple law of `_fragments`; half of what a fragment with phospho-S or phospho-T gives has lost phosphoric acid."""
    d = np.zeros(len(seq))
    d[list(sites)] = PHOS
    m = np.array([MASS[c] for c in seq]) + d
    n = len(seq)
    pre = np.cumsum(m)[:-1]
    b, y = pre + PROTON, m.sum() - pre + WATER + PROTON
    labile = np.array([i in sites and seq[i] in "ST" for i in range(n)]).astype(int)
    lb, ly = np.cumsum(labile)[:-1] > 0, (labile.sum() - np.cumsum(labile)[:-1]) > 0
    w = np.exp(-2.0 * np.abs(np.arange(1, n) / n - 0.5))
    mz = np.concatenate([y, b, y - LOSS, b - LOSS])
    s = np.concatenate([w * np.where(ly, 0.5, 1.0), 0.4 * w * np.where(lb, 0.5, 1.0) * (np.arange(1, n) > 1), 0.5 * w * ly, 0.2 * w * lb])
    ok = (mz > 150) & (mz < 1900) & (s > 0)
    return mz[ok], s[ok] / s[ok].sum(), float((m.sum() + WATER + z * PROTON) / z)


@pytest.fixture(scope="module")
def phospho_run(tmp_path_factory: pytest.TempPathFactory):
    """1,200 spectra of peptides with one phosphate on one of at least two S, T or Y, from rich to nearly empty."""
    from cupella import engine
    d = tmp_path_factory.mktemp("sites")
    rng = np.random.default_rng(17)
    peptides = [p for p in _peptides(rng, 6000) if sum(c in "STY" for c in p) >= 2][:1200]
    truth = [int(rng.choice([i for i, c in enumerate(p) if c in "STY"])) for p in peptides]
    m = _Mzml()
    for k, (p, s) in enumerate(zip(peptides, truth)):
        z = 2 + k % 2
        mz, share, pmz = _phospho_fragments(p, z, (s,))
        c = rng.multinomial(int(np.exp(rng.uniform(math.log(12), math.log(400)))), share)
        m.survey(k * 0.02, pmz + np.arange(3) * C13 / z, np.array([100.0, 70.0, 30.0]))
        m.fragment(k * 0.02 + 0.005, pmz, z, 0.7, np.concatenate([mz[c > 0] * (1 + rng.normal(0, 3, int((c > 0).sum())) * 1e-6), rng.uniform(150, 1900, 60)]),
                   np.concatenate([c[c > 0] * 10.0, rng.exponential(12.0, 60)]))
    run = engine._load_run(m.write(d / "sites.mzML"), 2)
    n = len(peptides)
    spec = [2 * k + 1 for k in range(n)]
    fold = (rng.permutation(n) % 2).astype(np.int32)
    masses, tol = _masses(d), ext.FragmentTolerance(12.0, 0.0, 0.0, 0.0)
    charge = [2 + k % 2 for k in range(n)]
    taught = _table(list(zip(spec, peptides, charge)), [[(s, PHOS)] for s in truth])
    models = ext.fit_spectrum_models(run, taught, np.ones(n, np.uint8), (rng.random(n) < 0.125).astype(np.uint8), fold, 2, masses, tol, 4)
    return dict(run=run, peptides=peptides, truth=truth, fold=fold, models=models, matches=_table(list(zip(spec, peptides, charge))), k=np.ones(n, np.int32),
                family=np.arange(n, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15), alone=np.arange(n, dtype=np.int64), right=np.ones(n), spec=spec, charge=charge)


def _locate(p, n_threads: int = 2, alanine: bool = False):
    model = ptm.learn_sites(p["run"], p["models"], p["matches"], p["k"], p["fold"], p["family"], p["alone"], p["right"], n_threads)
    rows = [{"run_id": "r", "spec_idx": s, "sequence": q, "is_target": True, "decoy_rank": 0, "spectrum_q": 0.0} for s, q in zip(p["spec"], p["peptides"])]
    records = ptm.place_phosphates(p["run"], p["models"], [(p["matches"], p["k"], p["fold"], None)], p["alone"], p["right"], model, alanine, rows, n_threads)
    return model, records


def test_reported_error_is_the_true_error(phospho_run) -> None:
    """Nobody tells the model a single site; the error it states must still be the one the answer key shows."""
    model, records = _locate(phospho_run)
    assert model.n_matches == len(phospho_run["peptides"]) and model.n_fragments > 5000 and min(model.weights) > 0.0
    prob = np.array([r["prob"].max() for r in records])
    right = np.array([best(r)[0] == [t] for r, t in zip(records, phospho_run["truth"])])
    assert right.mean() > 0.85
    assert abs(float((1.0 - prob).mean()) - float((~right).mean())) < 0.03
    out = ptm.finalize_phospho_localization(records, flr=0.01)
    listed = [r for r in out if r["passes_flr"]]
    truth = dict(zip(phospho_run["spec"], phospho_run["truth"]))
    wrong = sum(r["localized_sites_1based"] != [truth[r["spec_idx"]] + 1] for r in listed)
    assert len(listed) > 0.6 * len(records) and wrong / len(listed) < 0.02


def test_alanine_is_a_decoy_site(phospho_run) -> None:
    _, plain = _locate(phospho_run)
    _, records = _locate(phospho_run, alanine=True)
    out = ptm.finalize_phospho_localization(records, flr=0.01)
    on_alanine = [r for r in out if r["is_pala_decoy"]]
    assert all(not r["passes_flr"] and r["global_flr"] == 1.0 for r in on_alanine)
    sure = [r for r in out if r["lflr"] < 0.01]
    assert len(sure) > 500 and sum(r["is_pala_decoy"] for r in sure) <= 0.01 * len(sure)
    assert all(a["prob"].size >= b["prob"].size for a, b in zip(records, plain))


def test_sites_do_not_depend_on_threads_or_the_order_of_matches(phospho_run) -> None:
    p = phospho_run
    one, a = _locate(p, 1)
    many, b = _locate(p, 6)
    assert one == many
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x["prob"], y["prob"])
    turn = np.random.default_rng(1).permutation(len(p["peptides"]))
    q = dict(p, matches=_table([(p["spec"][i], p["peptides"][i], p["charge"][i]) for i in turn]), fold=p["fold"][turn], family=p["family"][turn],
             spec=[p["spec"][i] for i in turn], peptides=[p["peptides"][i] for i in turn], charge=[p["charge"][i] for i in turn])
    turned, c = _locate(q, 3)
    np.testing.assert_allclose(turned.curves, one.curves, rtol=1e-6)
    np.testing.assert_allclose(turned.weights, one.weights, rtol=1e-4)
    for i, r in zip(turn, c):
        np.testing.assert_allclose(r["prob"], a[i]["prob"], atol=1e-4)


def test_spectra_without_information_are_undecided(tmp_path) -> None:
    from cupella import engine
    m = _Mzml()
    m.fragment(1.0, 600.0, 2, 0.7, np.array([200.1, 1500.2]), np.array([5.0, 5.0]))
    m.fragment(1.1, 600.0, 2, 0.7, np.array([]), np.array([]))
    run = engine._load_run(m.write(tmp_path / "empty.mzML"), 1)
    for spec in (0, 1):
        r = place(run, spec, "ASAAAASK", 2)
        np.testing.assert_allclose(r["prob"], 0.5, atol=0.05)
    assert place(run, 0, "AGAAAAGK", 2) is None                 # no residue can carry a phosphate
    assert place(run, 0, "ASAAAAGK", 2, k=2, sites=(1,)) is None        # two phosphates, one residue
    one = place(run, 0, "ASAAAAGK", 2)
    assert one["prob"].tolist() == [1.0] and best(one)[0] == [1]


# --------------------------------------------------------------------------- parts of the law

def test_curves_are_recovered_and_start_from_the_prior() -> None:
    rng = np.random.default_rng(2)
    n = 40_000
    u = rng.normal(0.0, 1.5, n)
    there = rng.random(n) < 1.0 / (1.0 + np.exp(0.5 - 0.8 * u))
    chance = ~there & (rng.random(n) < 0.05)
    seen = there | chance
    height = np.where(there, 0.6 + 0.7 * u + rng.normal(0.0, 0.9, n), rng.normal(0.0, 1.0, n))
    error = np.where(there, rng.normal(0.0, 0.2, n), rng.uniform(-1.0, 1.0, n))
    log_chance = math.log(0.05) - 0.5 * height ** 2 - 0.5 * math.log(2.0 * math.pi)
    a0, a1, c0, c1, s, t = ptm.fit_curves(u, seen.astype(np.uint8), np.where(seen, height, 0.0), np.where(seen, error, 0.0), np.where(seen, log_chance, 0.0))
    np.testing.assert_allclose([a0, a1, c0, c1, s, t], [-0.5, 0.8, 0.6, 0.7, 0.9, 0.2], atol=0.05)
    nothing = np.zeros(0)
    assert ptm.fit_curves(nothing, nothing, nothing, nothing, nothing) == ptm.SiteModel().curves
    few = ptm.fit_curves(u[:3], seen[:3].astype(np.uint8), height[:3], error[:3], log_chance[:3])
    np.testing.assert_allclose(few, ptm.SiteModel().curves, atol=0.4)


def _evidence(rng: np.random.Generator, n: int, scale: float, told: float = 3.0):
    """Matches with 3 possible and 5 impossible placements; the evidence overstates its log odds by `1 / scale`."""
    first = np.arange(n + 1) * 8
    possible = np.tile(np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=np.uint8), n)
    true = first[:-1] + rng.integers(0, 3, n)
    x = rng.normal(0.0, math.sqrt(2.0 * told), 8 * n)
    x[true] += 2.0 * told           # normal log odds with this shift and spread are calibrated
    return first, possible, true, x / scale


def test_weights_calibrate_the_evidence_without_an_answer_key() -> None:
    rng = np.random.default_rng(3)
    for scale in (0.4, 1.0):
        first, possible, true, x = _evidence(rng, 4000, scale)
        part = rng.random(x.size)
        evidence = np.column_stack([x * part, x * (1.0 - part), np.zeros(x.size), np.zeros(x.size)])
        w = np.array(ptm.fit_weights(first, np.zeros(x.size, np.uint8), possible, evidence, np.ones(4000)))
        np.testing.assert_allclose(w[:2], scale, rtol=0.12)
        e = (evidence @ w).reshape(-1, 8)[:, :3]
        p = np.exp(e - e.max(axis=1, keepdims=True)); p /= p.sum(axis=1, keepdims=True)
        wrong = np.argmax(e, axis=1) != true - first[:-1]
        assert abs(float((1.0 - p.max(axis=1)).mean()) - float(wrong.mean())) < 0.02


def test_weights_do_not_trust_wrong_matches_and_ignore_untold_ones() -> None:
    rng = np.random.default_rng(4)
    first, possible, _, x = _evidence(rng, 3000, 1.0)
    junk = rng.random(3000) < 0.3
    noisy = np.where(np.repeat(junk, 8), rng.normal(0.0, 6.0, x.size), x)
    evidence = np.column_stack([noisy, np.zeros((x.size, 3))])
    kept = ptm.fit_weights(first, np.zeros(x.size, np.uint8), possible, evidence, np.where(junk, 0.0, 1.0))
    trusting = ptm.fit_weights(first, np.zeros(x.size, np.uint8), possible, evidence, np.ones(3000))
    assert abs(kept[0] - 1.0) < 0.12 and trusting[0] < 0.75
    # Without an impossible placement, and without any match, the weights stay where they start.
    assert ptm.fit_weights(first, np.zeros(x.size, np.uint8), np.ones(x.size, np.uint8), evidence, np.ones(3000)) == ptm.SiteModel().weights
    assert ptm.fit_weights(np.zeros(1, np.int64), np.zeros(0, np.uint8), np.zeros(0, np.uint8), np.zeros((0, 4)), np.zeros(0)) == ptm.SiteModel().weights


def test_sulfates_are_told_from_phosphates_by_mass() -> None:
    rng = np.random.default_rng(6)
    mass = rng.uniform(900.0, 2500.0, 600)
    twin = 1e6 * (ptm.SULFATE - ptm.PHOSPHATE) / mass
    sulfate = np.arange(600) < 90
    error = rng.normal(0.4, 0.8, 600) + np.where(sulfate, twin, 0.0)
    p = ptm.sulfate_share(error, mass, np.ones(600, bool), 10.0)
    assert p[sulfate].mean() > 0.85 and p[~sulfate].mean() < 0.05
    none = ptm.sulfate_share(rng.normal(0.4, 0.8, 600), mass, np.ones(600, bool), 10.0)
    assert none.max() < 0.2 and none.mean() < 0.01
    broad = ptm.sulfate_share(rng.normal(0.0, 6.0, 600), mass, np.ones(600, bool), 15.0)    # a run that cannot tell them apart
    assert broad.mean() < 0.1
    assert ptm.sulfate_share(error[:5], mass[:5], np.ones(5, bool), 10.0).tolist() == [0.0] * 5
    assert ptm.sulfate_share(np.array([np.nan] * 30), np.full(30, 1000.0), np.ones(30, bool), 10.0).tolist() == [0.0] * 30


def test_elution_peaks_join_only_what_elutes_together() -> None:
    form = np.array([0, 0, 0, 0, 1, 1])
    at = np.array([10, 12, 13, 40, 12, 13])
    first = np.array([8, 9, 13, 38, 12, 13])
    last = np.array([12, 14, 16, 42, 12, 13])
    g = ptm.elution_groups(form, at, first, last)
    assert g[0] == g[1] and g[2] != g[1] and g[3] != g[2] and g[4] != g[5] and len(set(g[:4]) & set(g[4:])) == 0
    turn = np.array([3, 5, 0, 4, 2, 1])
    h = ptm.elution_groups(form[turn], at[turn], first[turn], last[turn])
    same = g[turn][:, None] == g[turn][None, :]
    np.testing.assert_array_equal(same, h[:, None] == h[None, :])


def test_joined_spectra_count_as_much_as_they_differ() -> None:
    rng = np.random.default_rng(8)
    n, size = 3000, 6
    first = np.arange(2 * n + 1) * size
    peak = np.repeat(np.arange(n), 2)
    possible = np.tile(np.array([1, 1, 0, 0, 0, 0], np.uint8), 2 * n)
    for alike in (0.0, 0.5, 1.0):
        common = np.repeat(rng.normal(0.0, 1.0, (n, 1, size)), 2, axis=1)
        x = (math.sqrt(alike) * common + math.sqrt(1.0 - alike) * rng.normal(0.0, 1.0, (n, 2, size))).reshape(-1)
        evidence = np.column_stack([x, np.zeros((x.size, 3))])
        r = ptm.likeness(first, possible, evidence, peak)
        assert abs(r - alike) < 0.05
        joint = ptm.join_peaks(first, evidence, peak, np.ones(2 * n), r)
        pair = joint[:, 0].reshape(n, 2, size)
        np.testing.assert_allclose(pair[:, 0], pair[:, 1])
        np.testing.assert_allclose(pair[:, 0], x.reshape(n, 2, size).sum(axis=1) / (1.0 + r))
    alone = ptm.join_peaks(first, evidence, np.arange(2 * n), np.ones(2 * n), 0.5)
    np.testing.assert_array_equal(alone, evidence)
    # A match that is surely wrong neither gives to its elution peak nor takes from it.
    right = np.tile([1.0, 0.0], n)
    np.testing.assert_allclose(ptm.join_peaks(first, evidence, peak, right, 0.5), evidence)


def test_finalize_lists_single_placements_apart_and_respects_the_match() -> None:
    def record(i: int, prob: list[float], q: float = 0.0, sulfate: float = 0.0):
        p = np.array(prob)
        return {"row": {"run_id": "r", "spec_idx": i, "sequence": "ASATASK", "is_target": True, "spectrum_q": q, "sulfate_prob": sulfate},
                "sites": np.array([[1], [3], [5]])[:p.size], "score": np.log(p), "prob": p, "own_seen": np.zeros(p.size, int), "own": np.ones(p.size, int)}
    out = {r["spec_idx"]: r for r in ptm.finalize_phospho_localization(
        [record(0, [1.0]), record(1, [0.99, 0.005, 0.005]), record(2, [0.6, 0.3, 0.1]), record(3, [1.0], q=0.03), record(4, [0.999, 0.001], sulfate=0.5), record(5, [1.0], q=0.2)], flr=0.02)}
    assert out[0]["global_flr"] == 0.0 and out[1]["global_flr"] == pytest.approx(0.01) and out[1]["passes_flr"]
    assert not out[2]["passes_flr"] and out[2]["localized_sites_1based"] == [2] and out[2]["delta_prob"] == pytest.approx(0.3)
    assert out[3]["global_flr"] == pytest.approx(0.03) and not out[3]["passes_flr"]
    assert out[4]["lflr"] == pytest.approx(1.0 - 0.5 * 0.999) and not out[4]["passes_flr"]
    assert out[5]["global_flr"] == 1.0
    assert ptm.finalize_phospho_localization([]) == []


def test_malformed_site_requests_are_rejected(phospho_run) -> None:
    p = phospho_run
    good = (p["run"], p["matches"], p["k"], p["fold"])
    with pytest.raises(ValueError):
        p["models"].site_evidence(*good[:2], p["k"][:3], p["fold"], ptm.SiteModel().curves, 0, None, 64)
    with pytest.raises(ValueError):
        p["models"].site_evidence(*good, ptm.SiteModel().curves, 3, None, 64)
    with pytest.raises(ValueError):
        p["models"].site_evidence(*good, (0.0, 1.0, 0.0, 1.0, 0.0, 1.0), 0, None, 64)
    with pytest.raises((IndexError, ValueError)):
        p["models"].site_evidence(*good[:3], np.full(p["k"].size, 7, np.int32), ptm.SiteModel().curves, 0, None, 64)


def test_sulfate_share_invariant_to_plus_minus_10ppm_ms1_drift() -> None:
    """sulfate_share fits a shared centre, so uniform +/-10 ppm MS1 calibration drift leaves sulfate probabilities identical."""
    rng = np.random.default_rng(2026)
    n_phos, n_sulf = 400, 60
    mass = rng.uniform(1200.0, 2200.0, size=n_phos + n_sulf)
    shift_ppm = 1e6 * (ptm.SULFATE - ptm.PHOSPHATE) / mass
    err0 = rng.normal(0.0, 0.7, size=n_phos + n_sulf)
    err0[n_phos:] += shift_ppm[n_phos:]
    conf = np.ones(n_phos + n_sulf, dtype=bool)
    p0 = ptm.sulfate_share(err0, mass, conf, 25.0)
    p_plus = ptm.sulfate_share(err0 + 10.0, mass, conf, 25.0)
    p_minus = ptm.sulfate_share(err0 - 10.0, mass, conf, 25.0)
    assert float(p0[n_phos:].mean()) > 0.75
    assert float(p0[:n_phos].mean()) < 0.05
    assert np.allclose(p_plus, p0, atol=1e-5)
    assert np.allclose(p_minus, p0, atol=1e-5)


def _synth_phospho_peptides(rng: np.random.Generator, n: int) -> list[tuple[str, int]]:
    """Generate n distinct tryptic peptides each carrying >=2 S/T/Y sites with one chosen true site."""
    pool = list("ADEFGHLMNPQRVW")
    out: list[tuple[str, int]] = []
    seen: set[str] = set()
    while len(out) < n:
        core = rng.choice(pool, size=9).tolist()
        p1, p2 = 2, 6
        core[p1] = "S"
        core[p2] = "T"
        seq = "A" + "".join(core) + "K"
        il = seq.replace("I", "L")
        if il in seen:
            continue
        seen.add(il)
        true_pos = 1 + (p1 if len(out) % 2 == 0 else p2)
        out.append((seq, true_pos))
    return out


def _write_synth_dda_phospho_mgf(path: Path, peps: list[tuple[str, int]], rng: np.random.Generator) -> None:
    from cupella import library
    lines: list[str] = []
    for idx, (seq, ppos) in enumerate(peps):
        moff = {ppos: ptm.PHOSPHATE}
        pmz = (sum(library.AA_MASS[c] for c in seq) + ptm.PHOSPHATE + 18.010564684 + 2 * 1.007276466621) / 2.0
        peaks: list[tuple[float, float]] = []
        for inum in range(1, len(seq)):
            for it in ("b", "y"):
                mz_v = library.theoretical_by_mz(seq, 2, it, inum, 1, moff)
                if 150.0 <= mz_v <= 2000.0:
                    peaks.append((mz_v, 500.0 + float(rng.uniform(0.0, 200.0))))
        peaks.sort()
        lines += ["BEGIN IONS", f"TITLE=s{idx}", f"SCANS={idx + 1}", f"RTINSECONDS={60.0 + idx * 5.0:.2f}", f"PEPMASS={pmz:.6f} 10000.0", "CHARGE=2+"]
        lines += [f"{m:.5f} {iv:.1f}" for m, iv in peaks] + ["END IONS"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_small_dda_phospho_below_34_matches_localizes_accurately(tmp_path: Path) -> None:
    """Blocker regression (fails on 1601053e): <34-spectrum DDA phospho run must still localize true sites accurately."""
    import cupella
    rng = np.random.default_rng(42)
    peps = _synth_phospho_peptides(rng, 18)
    fasta = tmp_path / "small_phos.fasta"
    fasta.write_text("\n".join(f">P{i}\n{seq}" for i, (seq, _) in enumerate(peps)) + "\n", encoding="utf-8")
    mgf = tmp_path / "small_phos.mgf"
    _write_synth_dda_phospho_mgf(mgf, peps, rng)
    res = cupella.search(mgf, fasta=fasta, modifications=["Phospho@STY"], threads=2)
    st = res.ptm_sites
    st_t = st[st["is_target"]] if len(st) else st
    assert len(st_t) >= 14, f"Expected >=14 localized target phospho rows, got {len(st_t)}"
    truth = {seq: [pos + 1] for seq, pos in peps}
    right = sum(1 for r in st_t.itertuples() if list(r.localized_sites_1based) == truth.get(str(r.sequence)))
    assert right / len(st_t) >= 0.90, f"Low best-site accuracy on <34-PSM DDA: {right}/{len(st_t)}"
    assert float(st_t["site_prob"].median()) > 0.95, f"Collapsed uniform site_prob: {st_t['site_prob'].tolist()}"


def test_small_dia_and_empty_training_acquired_range_not_collapsed() -> None:
    """Blocker regression (fails on 1601053e): fit_models with 0 confident matches and empty training must retain
    the run's real MS2 m/z range and produce non-uniform, accurate phosphosite probabilities."""
    from cupella import library
    from cupella.engine import _place_dia_phosphates
    rng = np.random.default_rng(99)
    peps = _synth_phospho_peptides(rng, 15)
    offsets = [0]
    all_mz: list[float] = []
    all_iv: list[float] = []
    reqs: list[dict] = []
    for idx, (seq, ppos) in enumerate(peps):
        moff = {ppos: ptm.PHOSPHATE}
        pmz = (sum(library.AA_MASS[c] for c in seq) + ptm.PHOSPHATE + 18.010564684 + 2 * 1.007276466621) / 2.0
        peaks: list[tuple[float, float]] = []
        for inum in range(1, len(seq)):
            for it in ("b", "y"):
                mz_v = library.theoretical_by_mz(seq, 2, it, inum, 1, moff)
                if 150.0 <= mz_v <= 2000.0:
                    peaks.append((mz_v, 600.0))
        peaks.sort()
        all_mz.extend(m for m, _ in peaks)
        all_iv.extend(iv for _, iv in peaks)
        offsets.append(len(all_mz))
        mseq = seq[:ppos + 1] + "(UniMod:21)" + seq[ppos + 1:]
        reqs.append({
            "run_id": "r0", "spec_idx": idx, "scan_num": idx + 1, "prec_idx": idx, "pair_id": idx,
            "decoy_rank": 0, "is_target": True, "sequence": seq, "mod_sequence": mseq, "charge": 2,
            "k_phospho": 1, "prec_mz": pmz, "proteins": f"P{idx}", "fixed_var_pos": [], "fixed_var_mass": [],
            "base_score": 10.0,
        })
    n = len(peps)
    run = ext.from_arrays(
        np.asarray(offsets, np.int64), np.asarray(all_mz, np.float64), np.asarray(all_iv, np.float32),
        np.arange(1, n + 1, dtype=np.int32), np.full(n, 2, np.uint8), np.linspace(1.0, 15.0, n, dtype=np.float32),
        np.array([r["prec_mz"] for r in reqs], np.float64), np.full(n, 400.0, np.float64), np.full(n, 800.0, np.float64),
        np.full(n, 2, np.int32),
    )
    # Case A: 0 per-run 1% confident matches (<34 targets), wrong < 0.5 available!
    recs_a, info_a = _place_dia_phosphates(
        run, [dict(r) for r in reqs], np.full(n, 10.0), np.zeros(n, dtype=bool), np.full(n, 0.05),
        np.arange(n, dtype=np.int64), np.zeros(n), 20.0, np.arange(n, dtype=np.float64), np.full(n, 2.0),
        ext.ResidueMasses(True), ext.FragmentTolerance(20.0, 0.0015, 0.0, 0.0), False, 2,
    )
    assert info_a["n_fragments"] > 0
    loc_a = ptm.finalize_phospho_localization(recs_a, fdr=0.01, flr=0.01)
    right_a = sum(1 for r, (_, pos) in zip(loc_a, peps) if r["localized_sites_1based"] == [pos + 1] and r["site_prob"] > 0.95)
    assert right_a == n, f"Small DIA (<34) failed: {right_a}/{n}"

    # Case B: Unenriched cohort run where BOTH confident AND wrong < 0.5 are empty (like pxd005573_hela_2h_r02)!
    recs_b, _ = _place_dia_phosphates(
        run, [dict(r) for r in reqs], np.full(n, 1.0), np.zeros(n, dtype=bool), np.full(n, 0.95),
        np.arange(n, dtype=np.int64), np.zeros(n), 20.0, np.arange(n, dtype=np.float64), np.full(n, 2.0),
        ext.ResidueMasses(True), ext.FragmentTolerance(20.0, 0.0015, 0.0, 0.0), False, 2,
    )
    loc_b = ptm.finalize_phospho_localization(recs_b, fdr=0.01, flr=0.01)
    right_b = sum(1 for r, (_, pos) in zip(loc_b, peps) if r["localized_sites_1based"] == [pos + 1] and r["site_prob"] > 0.90)
    assert right_b == n, f"Empty-training unenriched run collapsed: {right_b}/{n}"


def test_multirun_small_dia_cohort_localizes_below_34_per_run() -> None:
    """Blocker regression (fails on 1601053e): 4-run DIA cohort with 20 phosphopeptides per run (<34 per-run 1% floor)
    must localize true sites accurately across every run and pass cohort-level 1% FLR."""
    from cupella import library
    from cupella.engine import _place_dia_phosphates
    rng = np.random.default_rng(77)
    all_peps = _synth_phospho_peptides(rng, 80)
    all_recs: list[dict] = []
    truth: dict[str, list[int]] = {}
    for r_i in range(4):
        sub = all_peps[r_i * 20:(r_i + 1) * 20]
        offsets = [0]; all_mz: list[float] = []; all_iv: list[float] = []; reqs: list[dict] = []
        for idx, (seq, ppos) in enumerate(sub):
            truth[seq] = [ppos + 1]
            moff = {ppos: ptm.PHOSPHATE}
            pmz = (sum(library.AA_MASS[c] for c in seq) + ptm.PHOSPHATE + 18.010564684 + 2 * 1.007276466621) / 2.0
            peaks: list[tuple[float, float]] = []
            for inum in range(1, len(seq)):
                for it in ("b", "y"):
                    mz_v = library.theoretical_by_mz(seq, 2, it, inum, 1, moff)
                    if 150.0 <= mz_v <= 2000.0:
                        peaks.append((mz_v, 550.0))
            peaks.sort()
            all_mz.extend(m for m, _ in peaks); all_iv.extend(iv for _, iv in peaks); offsets.append(len(all_mz))
            mseq = seq[:ppos + 1] + "(UniMod:21)" + seq[ppos + 1:]
            reqs.append({
                "run_id": f"run{r_i}", "spec_idx": idx, "scan_num": idx + 1, "prec_idx": r_i * 20 + idx,
                "pair_id": r_i * 20 + idx, "decoy_rank": 0, "is_target": True, "sequence": seq, "mod_sequence": mseq,
                "charge": 2, "k_phospho": 1, "prec_mz": pmz, "proteins": f"P{r_i}_{idx}",
                "fixed_var_pos": [], "fixed_var_mass": [], "base_score": 10.0,
            })
        n = len(sub)
        run = ext.from_arrays(
            np.asarray(offsets, np.int64), np.asarray(all_mz, np.float64), np.asarray(all_iv, np.float32),
            np.arange(1, n + 1, dtype=np.int32), np.full(n, 2, np.uint8), np.linspace(1.0, 20.0, n, dtype=np.float32),
            np.array([r["prec_mz"] for r in reqs], np.float64), np.full(n, 400.0, np.float64), np.full(n, 800.0, np.float64),
            np.full(n, 2, np.int32),
        )
        recs_r, info_r = _place_dia_phosphates(
            run, reqs, np.full(n, 10.0), np.zeros(n, dtype=bool), np.full(n, 0.05),
            np.arange(r_i * 20, (r_i + 1) * 20, dtype=np.int64), np.zeros(n), 20.0,
            np.arange(n, dtype=np.float64), np.full(n, 2.0),
            ext.ResidueMasses(True), ext.FragmentTolerance(20.0, 0.0015, 0.0, 0.0), False, 2,
        )
        assert info_r["n_fragments"] > 0
        all_recs.extend(recs_r)
    loc = ptm.finalize_phospho_localization(all_recs, fdr=0.01, flr=0.01)
    right = sum(1 for r in loc if r["localized_sites_1based"] == truth[r["sequence"]] and r["site_prob"] > 0.95)
    assert right == 80, f"4x20 multi-run DIA localization failed: {right}/80"


def test_elution_groups_missing_ms1_never_pools_and_mgf_isomers_localize(tmp_path: Path) -> None:
    """Blocker regression (fails on ef949df8): missing MS1 coordinates (-1, -1, -1) must never pool spectra
    of positional phospho isomers across an MGF / MS2-only run."""
    import cupella
    from cupella import library
    g = ptm.elution_groups(
        np.array([0, 0, 0], dtype=np.int64),
        np.array([-1, -1, -1], dtype=np.int32),
        np.array([-1, -1, -1], dtype=np.int32),
        np.array([-1, -1, -1], dtype=np.int32),
    )
    assert g.tolist() == [0, 1, 2], f"Missing MS1 rows were pooled: {g.tolist()}"

    # End-to-end MGF with 60 peptides, 24 present as positional isomer pairs (S at pos 3 vs T at pos 7, 25 min apart!)
    rng = np.random.default_rng(2026)
    base_peps = _synth_phospho_peptides(rng, 60)
    fasta = tmp_path / "isomer_mgf.fasta"
    fasta.write_text("\n".join(f">P{i}\n{seq}" for i, (seq, _) in enumerate(base_peps)) + "\n", encoding="utf-8")
    specs: list[tuple[str, int, float]] = []
    for i, (seq, p0) in enumerate(base_peps):
        if i < 24:
            # Both positional isomers of the exact same peptide separated by 25 min!
            specs.append((seq, 3, 600.0 + i * 10.0))
            specs.append((seq, 7, 2100.0 + i * 10.0))
        else:
            specs.append((seq, p0, 900.0 + i * 10.0))
    lines: list[str] = []
    truth_by_scan: dict[int, list[int]] = {}
    isomer_scans: set[int] = set()
    for idx, (seq, ppos, rt_s) in enumerate(specs):
        scan_id = idx + 1
        truth_by_scan[scan_id] = [ppos + 1]
        if idx < 48:
            isomer_scans.add(scan_id)
        moff = {ppos: ptm.PHOSPHATE}
        pmz = (sum(library.AA_MASS[c] for c in seq) + ptm.PHOSPHATE + 18.010564684 + 2 * 1.007276466621) / 2.0
        peaks: list[tuple[float, float]] = []
        for inum in range(1, len(seq)):
            for it in ("b", "y"):
                mz_v = library.theoretical_by_mz(seq, 2, it, inum, 1, moff)
                if 150.0 <= mz_v <= 2000.0:
                    peaks.append((mz_v, 500.0 + float(rng.uniform(0.0, 150.0))))
        peaks.sort()
        lines += ["BEGIN IONS", f"TITLE=s{idx}", f"SCANS={scan_id}", f"RTINSECONDS={rt_s:.2f}", f"PEPMASS={pmz:.6f} 10000.0", "CHARGE=2+"]
        lines += [f"{m:.5f} {iv:.1f}" for m, iv in peaks] + ["END IONS"]
    mgf = tmp_path / "isomer_pairs.mgf"
    mgf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    res = cupella.search(mgf, fasta=fasta, modifications=["Phospho@STY"], threads=2)
    st = res.ptm_sites
    st_iso = st[st["is_target"] & st["scan_num"].isin(isomer_scans) & (st["global_flr"] <= 0.01)]
    assert len(st_iso) >= 40, f"Too few localized isomer-pair sites in MGF: {len(st_iso)}"
    wrong = sum(1 for r in st_iso.itertuples() if list(r.localized_sites_1based) != truth_by_scan[int(r.scan_num)])
    assert wrong <= 1, f"Positional isomers pooled in MGF: {wrong}/{len(st_iso)} wrong!"


def test_sulfate_share_no_near_center_returns_zero_without_zerodiv() -> None:
    """Minor audit regression (fails on ef949df8): sulfate_share must return zeros cleanly when no error lies near center."""
    err = np.concatenate([np.full(15, -200.0), np.full(15, 200.0)]).astype(np.float64)
    mass = np.full(30, 1500.0, dtype=np.float64)
    conf = np.ones(30, dtype=bool)
    out = ptm.sulfate_share(err, mass, conf, tol_ppm=0.5)
    assert out.shape == (30,) and np.all(out == 0.0)


def test_empty_ptm_cols_matches_populated_schema() -> None:
    """Minor audit regression (fails on ef949df8): _EMPTY_PTM_COLS must not contain removed 'beta' column."""
    from cupella.engine import _EMPTY_PTM_COLS
    assert "beta" not in _EMPTY_PTM_COLS


def test_overlapping_dda_isomers_and_sparse_survey_not_merged(tmp_path: Path) -> None:
    """Blocker regression (fails on 7c854ccd): partly overlapping positional phospho isomers (2.5 SD apart)
    and sparse survey scans (every 5 min) must NOT merge into a single wrong site."""
    import cupella
    from test_mixture import _Mzml, _peptides, _fasta, MASS, HYDRO, WATER, PROTON, C13

    def _mk_ions(seq: str, z: int, s: int):
        m = np.array([MASS[c] for c in seq]); m[s] += ptm.PHOSPHATE
        n = len(seq); pre = np.cumsum(m)[:-1]; at = np.arange(1, n) / n
        law = (0.25 * np.array([HYDRO[c] for c in seq[:-1]]) + 1.6 * np.array([c == "P" for c in seq[1:]])
               + 0.7 * np.array([c in "DE" for c in seq[:-1]]) - 2.0 * np.abs(at - 0.5))
        mz = np.r_[m.sum() - pre + WATER + PROTON, pre + PROTON]
        w = np.r_[np.exp(law), np.exp(law - 1.2) * (np.arange(1, n) > 1)]
        ok = (mz > 150) & (mz < 1900)
        return mz[ok], w[ok] / w[ok].sum(), float((m.sum() + WATER + z * PROTON) / z)

    def _run_case(gap: float, cad: float, sig: float = 0.1, npair: int = 50, nsingle: int = 100, seed: int = 11):
        rng = np.random.default_rng(seed)
        peps = [p for p in _peptides(rng, 3500) if sum(c in "STY" for c in p) >= 2][:npair + nsingle]
        ev = []
        span = 60.0
        for i, p in enumerate(peps):
            st = [j for j, c in enumerate(p) if c in "STY"]
            t = float(rng.uniform(2.0, span - 3.0 - gap))
            a = float(np.exp(rng.normal(0.0, 0.5)))
            if i < npair:
                ev.append((p, 2 + i % 2, [(st[0], t, a), (st[-1], t + gap, a * float(np.exp(rng.normal(0.0, 0.5))))]))
            else:
                ev.append((p, 2 + i % 2, [(int(rng.choice(st)), t, a)]))
        scans = []
        T = np.array([e[2][0][1] for e in ev])
        info = [[_mk_ions(p, z, s) for s, _, _ in parts] for p, z, parts in ev]
        H = lambda j, t: np.array([a * math.exp(-0.5 * ((t - c) / sig) ** 2) for _, c, a in ev[j][2]])
        for t in np.arange(0.0, span, cad).tolist():
            mz_l, it_l = [rng.uniform(350, 1500, 40)], [rng.exponential(300, 40)]
            for j in np.flatnonzero(np.abs(T - t) < 4 * sig + gap).tolist():
                h = H(j, t).sum() * 1e6
                if h > 500:
                    mz_l.append(info[j][0][2] + np.arange(3) * C13 / ev[j][1])
                    it_l.append(h * np.array([1.0, 0.7, 0.3]))
            scans.append((t, 1, np.concatenate(mz_l), np.concatenate(it_l), None))
        for j, (p, z, parts) in enumerate(ev):
            for _, c, _ in parts:
                for d in (-0.4 * sig, 0.5 * sig):
                    t = c + d + 1e-4
                    h = H(j, t); sh = h / h.sum()
                    n_ions = int(np.exp(rng.uniform(math.log(20), math.log(100))))
                    mz_l, it_l = [rng.uniform(150, 1900, 30)], [rng.exponential(10, 30)]
                    for q, x in enumerate(info[j]):
                        cnt = rng.multinomial(max(0, int(round(n_ions * sh[q]))), x[1])
                        u = cnt > 0
                        mz_l.append(x[0][u] * (1.0 + rng.normal(0.0, 3.0, int(u.sum())) * 1e-6))
                        it_l.append(cnt[u] * 10.0)
                    scans.append((t, 2, np.concatenate(mz_l), np.concatenate(it_l), (j, int(np.argmax(sh)), float(sh.max()))))
        scans.sort(key=lambda s: (s[0], s[1]))
        mzml = _Mzml(); truth = {}
        for t, lv, mz_a, it_a, x in scans:
            if lv == 1:
                mzml.survey(t, mz_a, it_a)
            else:
                mzml.fragment(t, info[x[0]][0][2], ev[x[0]][1], 0.7, mz_a, it_a)
                truth[len(mzml.spectra)] = x
        f = mzml.write(tmp_path / f"case_{gap:.2f}_{cad:.3f}.mzML")
        fa = _fasta(tmp_path / f"case_{gap:.2f}_{cad:.3f}.fasta", peps)
        res = cupella.search(str(f), fasta=str(fa), modifications=["Phospho@STY"], threads=2).ptm_sites
        r = res[res["is_target"] & (res["global_flr"] <= 0.01)]
        J = [truth[int(s)] for s in r["scan_num"]]
        ok = np.array([a.sequence == ev[j][0] and list(a.localized_sites_1based) == [ev[j][2][q][0] + 1] for a, (j, q, _) in zip(r.itertuples(), J)])
        pair_pure = np.array([j < npair and w >= 0.9 for j, _, w in J])
        got: dict[int, set[tuple[int, ...]]] = {}
        for a, (j, _, _) in zip(r.itertuples(), J):
            if j < npair:
                got.setdefault(j, set()).add(tuple(a.localized_sites_1based))
        both = sum({(x[0] + 1,) for x in ev[j][2]} <= g for j, g in got.items())
        n_pp = int(pair_pure.sum())
        n_wr = int((pair_pure & ~ok).sum())
        return n_wr, n_pp, both, npair

    # Case 1: Normal 1.5s survey scans, isomers 2.5 SD apart (7c854ccd gave ~45% wrong and 0/50 both!)
    wr1, tot1, both1, np1 = _run_case(gap=0.25, cad=0.025)
    assert tot1 >= 60 and wr1 / tot1 <= 0.05, f"2.5 SD overlapping isomers merged: {wr1}/{tot1} wrong"
    assert both1 >= int(0.70 * np1), f"Lost losing isomer in 2.5 SD pairs: only {both1}/{np1} recovered both"

    # Case 2: Sparse survey scans every 5 min, isomers 3 min apart (7c854ccd gave ~20% wrong!)
    wr2, tot2, both2, np2 = _run_case(gap=3.0, cad=5.0)
    assert tot2 >= 60 and wr2 / tot2 <= 0.05, f"Sparse survey merged distant isomers: {wr2}/{tot2} wrong"
    assert both2 >= int(0.70 * np2), f"Sparse survey lost isomers: only {both2}/{np2} recovered both"


def test_join_peaks_agreement_weights_separate_disagreeing_isomers() -> None:
    """Blocker regression (fails on 7c854ccd): agreement-weighted join_peaks must preserve both isomers
    when two spectra in one elution peak disagree while still pooling agreeing spectra (both DDA and DIA)."""
    first = np.arange(0, 22, 2, dtype=np.int64)
    # Peak 0: two disagreeing positional isomers (site 0 strong vs site 1 moderate).
    # Peaks 1..4: four agreeing single-isomer peaks (80% same-isomer run).
    rows_e = [
        [10.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],  [4.0, 0.0, 0.0, 0.0],
    ]
    for _ in range(4):
        rows_e += [[3.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    evidence = np.array(rows_e, dtype=np.float64)
    peak = np.repeat(np.arange(5, dtype=np.int64), 2)
    right = np.ones(10, dtype=np.float64)
    weights = (1.0, 0.0, 0.0, 0.0)
    j = ptm.join_peaks(first, evidence, peak, right, 0.2, weights)
    # In Peak 0, match 1 (site 1) must NOT be flipped to site 0 by match 0!
    assert j[3, 0] > j[2, 0], f"Disagreeing isomer flipped by join_peaks: {j[2:4, 0]}"
    # In Peaks 1..4, agreeing spectra must still pool strongly (> 4.0)!
    assert j[4, 0] > 4.0 and j[6, 0] > 4.0, f"Agreeing spectra failed to pool: {j[4:8, 0]}"
