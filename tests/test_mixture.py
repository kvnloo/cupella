"""Several peptides per DDA spectrum and the spectrum model that a run learns from its own matches."""
from __future__ import annotations

import base64
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cupella
from cupella import _cupella_ext as ext
from cupella import engine
from cupella.mixture import AGREEMENT_COLUMNS, drop_repeats, evidence_matrix, match_table, model_folds

PROTON, WATER, C13, H3PO4 = 1.007276466621, 18.01056468403, 1.00335483507, 97.97689557
MASS = {
    "G": 57.02146372057, "A": 71.03711378471, "S": 87.03202840427, "P": 97.05276384885, "V": 99.06841391299,
    "T": 101.04767846841, "L": 113.08406397713, "N": 114.04292744114, "D": 115.02694302383, "Q": 128.05857750528,
    "K": 128.09496301400, "E": 129.04259308797, "M": 131.04048491299, "H": 137.05891185750, "F": 147.06841391299,
    "R": 156.10111102360, "Y": 163.06332853255, "W": 186.07931294986,
}
HYDRO = {"A": 1.8, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4, "H": -3.2, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5,
         "P": -1.6, "Q": -3.5, "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3}


def _fragments(seq: str, z: int, delta: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """m/z and expected share of the b and y ions of a peptide under a simple known law, and its precursor m/z."""
    m = np.array([MASS[c] for c in seq]) + (0.0 if delta is None else delta)
    n = len(seq)
    pre = np.cumsum(m)[:-1]
    b, y = pre + PROTON, m.sum() - pre + WATER + PROTON
    at = np.arange(1, n) / n
    law = 0.25 * np.array([HYDRO[c] for c in seq[:-1]]) + 1.6 * np.array([c == "P" for c in seq[1:]]) \
        + 0.7 * np.array([c in "DE" for c in seq[:-1]]) - 2.0 * np.abs(at - 0.5)
    mz = np.concatenate([y, b])
    w = np.concatenate([np.exp(law), np.exp(law - 1.2) * (np.arange(1, n) > 1)])
    ok = (mz > 150) & (mz < 1900)
    return mz[ok], w[ok] / w[ok].sum(), float((m.sum() + WATER + z * PROTON) / z)


def _peptides(rng: np.random.Generator, n: int) -> list[str]:
    letters = [c for c in MASS if c not in "KR"]
    freq = np.array([7, 8, 8, 5, 7, 5, 10, 4, 5, 4, 7, 2, 2, 4, 3, 1.2])
    out: set[str] = set()
    while len(out) < n:
        out.add("".join(rng.choice(letters, p=freq / freq.sum(), size=int(rng.integers(7, 18)))) + str(rng.choice(["K", "R"])))
    return sorted(out)


def _encode(a: np.ndarray) -> str:
    return base64.b64encode(zlib.compress(a.tobytes(), 1)).decode()


class _Mzml:
    """Minimal centroided DDA mzML writer with survey scans and isolation windows."""

    def __init__(self) -> None:
        self.spectra: list[tuple] = []

    def survey(self, rt: float, mz: np.ndarray, intensity: np.ndarray) -> None:
        self.spectra.append((1, rt, None, 0, None, mz, intensity))

    def fragment(self, rt: float, pmz: float, z: int, half: float | None, mz: np.ndarray, intensity: np.ndarray) -> None:
        self.spectra.append((2, rt, pmz, z, half, mz, intensity))

    def write(self, path: Path, order: np.ndarray | None = None) -> Path:
        parts = []
        for k in (range(len(self.spectra)) if order is None else order.tolist()):
            level, rt, pmz, z, half, mz, intensity = self.spectra[k]
            o = np.argsort(mz)
            a, b = _encode(np.asarray(mz, dtype=np.float64)[o]), _encode(np.asarray(intensity, dtype=np.float32)[o])
            prec = ""
            if level == 2:
                win = "" if half is None else (
                    f'<isolationWindow><cvParam accession="MS:1000827" name="isolation window target m/z" value="{pmz:.5f}"/>'
                    f'<cvParam accession="MS:1000828" name="isolation window lower offset" value="{half}"/>'
                    f'<cvParam accession="MS:1000829" name="isolation window upper offset" value="{half}"/></isolationWindow>')
                prec = (f'<precursorList count="1"><precursor>{win}<selectedIonList count="1"><selectedIon>'
                        f'<cvParam accession="MS:1000744" name="selected ion m/z" value="{pmz:.6f}"/>'
                        f'<cvParam accession="MS:1000041" name="charge state" value="{z}"/></selectedIon></selectedIonList></precursor></precursorList>')
            parts.append(
                f'<spectrum index="{k}" id="controllerType=0 controllerNumber=1 scan={k + 1}" defaultArrayLength="{len(mz)}">'
                f'<cvParam accession="MS:1000511" name="ms level" value="{level}"/><cvParam accession="MS:1000127" name="centroid spectrum"/>'
                f'<scanList count="1"><scan><cvParam accession="MS:1000016" name="scan start time" value="{rt:.6f}" unitName="minute" unitAccession="UO:0000031"/></scan></scanList>{prec}'
                f'<binaryDataArrayList count="2"><binaryDataArray encodedLength="{len(a)}"><cvParam accession="MS:1000523" name="64-bit float"/><cvParam accession="MS:1000574" name="zlib compression"/><cvParam accession="MS:1000514" name="m/z array"/><binary>{a}</binary></binaryDataArray>'
                f'<binaryDataArray encodedLength="{len(b)}"><cvParam accession="MS:1000521" name="32-bit float"/><cvParam accession="MS:1000574" name="zlib compression"/><cvParam accession="MS:1000515" name="intensity array"/><binary>{b}</binary></binaryDataArray></binaryDataArrayList></spectrum>')
        path.write_text('<?xml version="1.0" encoding="utf-8"?><mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0"><run id="r">'
                        f'<spectrumList count="{len(parts)}">' + "".join(parts) + "</spectrumList></run></mzML>")
        return path


def _acquisition(rng: np.random.Generator, peptides: list[str], n_spectra: int, mixed: float, half: float | None = 0.7,
                 survey: bool = True) -> tuple[_Mzml, dict[int, list[str]]]:
    """DDA run in which a share `mixed` of the fragment spectra holds a second peptide from the isolation window."""
    z = np.where(rng.random(len(peptides)) < 0.75, 2, 3)
    pmz = np.array([_fragments(p, int(c))[2] for p, c in zip(peptides, z)])
    by_mz = np.argsort(pmz)
    run, truth = _Mzml(), {}
    for k in range(n_spectra):
        i = int(rng.integers(len(peptides)))
        members = [i]
        if rng.random() < mixed:
            c = int(np.searchsorted(pmz[by_mz], pmz[i]))
            near = [int(j) for j in by_mz[max(0, c - 6):c + 7] if j != i and 0.06 < abs(pmz[j] - pmz[i]) < 0.6]
            if near:
                members.append(int(rng.choice(near)))
        rt = 3 + 50 * k / n_spectra
        ions = [int(np.exp(rng.normal(4.8, 0.8))) + 40] + [int(np.exp(rng.normal(4.4, 0.8))) + 30 for _ in members[1:]]
        if survey:
            m1, i1 = [rng.uniform(350, 1500, 200)], [rng.exponential(60, 200)]
            for j, a in zip(members, ions):
                iso = pmz[j] + np.arange(4) * C13 / z[j]
                m1.append(iso * (1 + rng.normal(0, 2, 4) * 1e-6)); i1.append(a * 40 * np.array([1.0, 0.7, 0.3, 0.1]))
            run.survey(rt, np.concatenate(m1), np.concatenate(i1))
        mz, inten = [rng.uniform(150, 1800, 60)], [rng.exponential(1.2, 60)]
        for j, a in zip(members, ions):
            fmz, share, _ = _fragments(peptides[j], int(z[j]))
            n = rng.multinomial(a, share)
            mz.append(fmz[n > 0] * (1 + rng.normal(0, 3, int((n > 0).sum())) * 1e-6)); inten.append(n[n > 0] * 10.0)
        run.fragment(rt + 0.003, float(pmz[i]), int(z[i]), half, np.concatenate(mz), np.concatenate(inten))
        truth[len(run.spectra)] = [peptides[j] for j in members]
    return run, truth


def _fasta(path: Path, peptides: list[str], per_protein: int = 5) -> Path:
    path.write_text("".join(f">sp|P{i:05d}|P{i:05d}\n{''.join(peptides[i * per_protein:(i + 1) * per_protein])}\n" for i in range(len(peptides) // per_protein)))
    return path


@pytest.fixture(scope="module")
def mixture(tmp_path_factory: pytest.TempPathFactory):
    d = tmp_path_factory.mktemp("mixture")
    rng = np.random.default_rng(5)
    peptides = _peptides(rng, 2400)
    present = [peptides[i] for i in np.sort(rng.choice(2400, 1000, replace=False))]
    run, truth = _acquisition(rng, present, 1500, 0.6)
    fasta = _fasta(d / "db.fasta", peptides)
    mzml = run.write(d / "mix.mzML")
    return {"dir": d, "run": run, "truth": truth, "fasta": fasta, "mzml": mzml, "result": cupella.search([str(mzml)], fasta=str(fasta), threads=2)}


def _calls(result, truth: dict[int, list[str]]) -> tuple[int, int, int]:
    p = result.psms[result.psms["is_target"] & (result.psms["spectrum_q"] <= 0.01)]
    first = second = wrong = 0
    for scan, seq in zip(p["scan_num"].tolist(), p["sequence"].tolist()):
        t = truth[scan]
        first += seq == t[0]; second += len(t) > 1 and seq == t[1]; wrong += seq not in t
    return first, second, wrong


def test_second_peptides_are_found_at_controlled_error(mixture) -> None:
    truth = mixture["truth"]
    n_second = sum(len(t) > 1 for t in truth.values())
    first, second, wrong = _calls(mixture["result"], truth)
    assert n_second > 600
    assert first > 0.75 * len(truth)
    assert second > 0.60 * n_second
    assert wrong <= 0.03 * (first + second)


def test_further_matches_get_their_own_retention_time(mixture) -> None:
    """Both searches share one retention-time model, so confident matches must agree with it equally well."""
    p = mixture["result"].psms
    good = p["is_target"] & (p["spectrum_q"] <= 0.01)
    first, further = p.loc[good & ~p["co_isolated"], "rt_z"], p.loc[good & p["co_isolated"], "rt_z"]
    assert min(len(first), len(further)) > 300
    assert further.median() < 1.5 * first.median()


def test_one_vote_per_spectrum_and_pair(mixture) -> None:
    p = mixture["result"].psms
    assert not p.duplicated(["run_idx", "spec_idx", "pair_id"]).any()
    assert p["co_isolated"].dtype == bool and 0 < int(p["co_isolated"].sum()) < len(p)
    assert p.loc[~p["co_isolated"], "spec_idx"].is_unique
    assert not [c for c in p.columns if c in AGREEMENT_COLUMNS[1:] or c == "unclaimed_share"]


def test_results_do_not_depend_on_threads_blocks_spectrum_or_protein_order(mixture, monkeypatch: pytest.MonkeyPatch) -> None:
    base = mixture["result"].psms.sort_values(["scan_num", "sequence", "charge"]).reset_index(drop=True)
    monkeypatch.setattr(engine, "_QUERY_BLOCK", 97)
    other = cupella.search([str(mixture["mzml"])], fasta=str(mixture["fasta"]), threads=5).psms
    other = other.sort_values(["scan_num", "sequence", "charge"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(base, other, check_exact=True)
    rng = np.random.default_rng(1)
    shuffled = mixture["run"].write(mixture["dir"] / "mix_shuffled.mzML", rng.permutation(len(mixture["run"].spectra)))
    again = cupella.search([str(shuffled)], fasta=str(mixture["fasta"]), threads=3).psms
    again = again.sort_values(["scan_num", "sequence", "charge"]).reset_index(drop=True)
    assert base["sequence"].tolist() == again["sequence"].tolist()
    np.testing.assert_array_equal(base["score"].to_numpy(), again["score"].to_numpy())
    entries = [">" + e for e in mixture["fasta"].read_text().split(">")[1:]]
    reordered = mixture["dir"] / "reordered.fasta"
    reordered.write_text("".join(entries[i] for i in rng.permutation(len(entries))))
    last = cupella.search([str(mixture["mzml"])], fasta=str(reordered), threads=3).psms
    last = last.sort_values(["scan_num", "sequence", "charge"]).reset_index(drop=True)
    same = [c for c in base.columns if c not in ("pair_id", "orig_pep_id", "query_idx")]
    pd.testing.assert_frame_equal(base[same], last[same], check_exact=True)


def test_a_sharded_database_gives_the_same_peptides(mixture, monkeypatch: pytest.MonkeyPatch) -> None:
    whole = cupella.search([str(mixture["mzml"])], fasta=str(mixture["fasta"]), threads=3, enzyme="semi-tryptic")
    monkeypatch.setattr(engine, "_DDA_SHARD_OCC_THRESHOLD", 10)
    monkeypatch.setattr(engine, "_DDA_SHARD_TARGET_OCC", 25_000.0)
    parts = cupella.search([str(mixture["mzml"])], fasta=str(mixture["fasta"]), threads=3, enzyme="semi-tryptic")
    a, b = _calls(whole, mixture["truth"]), _calls(parts, mixture["truth"])
    assert min(a[0], a[1]) > 400
    assert all(abs(x - y) <= 0.04 * max(x, y) for x, y in zip(a[:2], b[:2]))
    assert max(a[2], b[2]) <= 0.03 * min(sum(a), sum(b))


def test_files_without_survey_scans_or_isolation_windows(tmp_path: Path) -> None:
    rng = np.random.default_rng(8)
    peptides = _peptides(rng, 900)
    fasta = _fasta(tmp_path / "db.fasta", peptides)
    bare, truth = _acquisition(rng, peptides[:500], 700, 0.0, half=None, survey=False)
    r = cupella.search([str(bare.write(tmp_path / "bare.mzML"))], fasta=str(fasta), threads=2)
    assert not r.psms["co_isolated"].any()
    assert (r.psms["precursor_share"] == 0.0).all()
    assert _calls(r, truth)[0] > 0.75 * len(truth)
    windowless, truth = _acquisition(rng, peptides[:500], 700, 0.6, half=None)
    r = cupella.search([str(windowless.write(tmp_path / "windowless.mzML"))], fasta=str(fasta), threads=2)
    assert _calls(r, truth)[1] > 0.4 * sum(len(t) > 1 for t in truth.values())


def test_wrong_database_and_noise_stay_empty(mixture, tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    foreign = _fasta(tmp_path / "foreign.fasta", _peptides(rng, 1500))
    r = cupella.search([str(mixture["mzml"])], fasta=str(foreign), threads=2)
    assert int((r.psms["is_target"] & (r.psms["spectrum_q"] <= 0.01)).sum()) == 0
    for n in (150, 600, 2400):
        noise = _Mzml()
        for k in range(n):
            rt = 50 * k / n
            noise.survey(rt, rng.uniform(400, 1100, 400), rng.exponential(100, 400))
            noise.fragment(rt + 0.003, float(rng.uniform(420, 1080)), int(rng.integers(2, 4)), 0.7, rng.uniform(150, 1500, 120), rng.exponential(100, 120))
        r = cupella.search([str(noise.write(tmp_path / f"noise{n}.mzML"))], fasta=str(mixture["fasta"]), threads=2)
        assert int((r.psms["is_target"] & (r.psms["spectrum_q"] <= 0.05)).sum()) == 0


def _single_run(spectra: list[tuple], tmp_path: Path):
    m = _Mzml()
    for s in spectra:
        (m.survey if s[0] == 1 else m.fragment)(*s[1:])
    return engine._load_run(m.write(tmp_path / "one.mzML"), 1)


def _table(rows: list[tuple[int, str, int]], mods: list[list[tuple[int, float]]] | None = None):
    mods = mods or [[] for _ in rows]
    pos = np.full((len(rows), 2), -1, dtype=np.int16)
    mass = np.zeros((len(rows), 2))
    for i, m in enumerate(mods):
        for j, (p, d) in enumerate(m):
            pos[i, j], mass[i, j] = p, d
    return ext.MatchTable([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], pos, mass)


def _masses(tmp_path: Path):
    f = _fasta(tmp_path / "m.fasta", ["PEPTIDEK", "SAMPLERR", "ELVISLIVESK".replace("I", "L"), "GGGGGGK", "AAAAAAK"])
    names, seqs = engine.read_fasta(f)
    return engine._DdaDatabase(names, seqs, engine._parse_enzyme("trypsin"), True, False, False, True, [], [], 1).residue_masses


def test_claims_cover_exactly_the_explained_peaks(tmp_path: Path) -> None:
    seq, z = "LGEYGFQNALLVR", 2
    fmz, _, pmz = _fragments(seq, z)
    odd = np.array([333.3333, 512.7777, 901.1234])
    other = 700.4321
    iso = lambda m, c: m + np.arange(3) * C13 / c
    survey_mz = np.concatenate([iso(pmz, z), iso(pmz + 0.31, 3), [450.0]])
    survey_in = np.array([100, 80, 40, 60, 50, 30, 500.0])
    run = _single_run([(1, 1.0, survey_mz, survey_in),
                       (2, 1.01, pmz, z, 0.7, np.concatenate([fmz, fmz[:4] + C13, odd, [other]]), np.full(fmz.size + 4 + odd.size + 1, 10.0))], tmp_path)
    tol = ext.FragmentTolerance(10.0, 0.0, 0.0, 0.0)
    u = ext.unmix_spectra(run, _table([(1, seq, z)]), _masses(tmp_path), tol, 0.0, 10.0)
    mz, _ = run.spectrum_peaks(1)
    claimed = u.claimed()[-mz.size:].astype(bool)
    assert claimed[np.isin(np.round(mz, 6), np.round(np.concatenate([fmz, fmz[:4] + C13]), 6))].all()
    assert not claimed[np.isin(np.round(mz, 6), np.round(np.concatenate([odd, [other]]), 6))].any()
    np.testing.assert_allclose(u.left()[1], 4 / mz.size, rtol=1e-6)
    spec, charge, found = u.queries()
    assert spec.tolist() == [1] and charge.tolist() == [3]
    assert abs(found[0] - (pmz + 0.31)) < 1e-4
    left_over = ext.unclaimed_spectra(run, [1, 1], u)
    np.testing.assert_allclose(left_over.spectrum_peaks(1)[0], np.sort(np.concatenate([odd, [other]])))
    share = ext.precursor_share(run, np.array([1, 1], dtype=np.int32), np.array([pmz, pmz + 0.31]), np.array([z, 3], dtype=np.int32), 10.0)
    inside = (survey_mz >= pmz - 0.7) & (survey_mz <= pmz + 0.7)
    np.testing.assert_allclose(share[0], survey_in[:2].sum() / survey_in[inside].sum(), rtol=1e-6)
    np.testing.assert_allclose(share[1], survey_in[3:5].sum() / survey_in[inside].sum(), rtol=1e-6)


def test_phosphate_loss_is_part_of_the_spectrum_model(tmp_path: Path) -> None:
    seq, z = "LGSYGFQNALLVR", 2
    delta = np.zeros(len(seq)); delta[2] = 79.96633089
    fmz, _, pmz = _fragments(seq, z, delta)
    m = np.array([MASS[c] for c in seq]) + delta
    b_loss = np.cumsum(m)[2:-1] - H3PO4 + PROTON
    run = _single_run([(1, 1.0, np.array([pmz]), np.array([1.0])), (2, 1.01, pmz, z, 0.7, np.concatenate([fmz, b_loss]), np.full(fmz.size + b_loss.size, 10.0))], tmp_path)
    tol = ext.FragmentTolerance(10.0, 0.0, 0.0, 0.0)
    u = ext.unmix_spectra(run, _table([(1, seq, z)], [[(2, 79.96633089)]]), _masses(tmp_path), tol, 0.0, 10.0)
    assert u.left()[1] == 0.0
    # The unmodified peptide explains the fragments without the phosphate, and the losses too: b - H3PO4 of the
    # phosphopeptide has the mass of b - H2O of the unmodified one. The intact phosphorylated fragments stay free.
    v = ext.unmix_spectra(run, _table([(1, seq, z)]), _masses(tmp_path), tol, 0.0, 10.0)
    plain = _fragments(seq, z)[0]
    kept = sum(np.abs(plain - x).min() < x * 1e-5 for x in fmz) + b_loss.size
    np.testing.assert_allclose(v.left()[1], 1.0 - kept / (fmz.size + b_loss.size), rtol=1e-6)


def _model_problem(rng: np.random.Generator, n: int, tmp_path: Path):
    peptides = _peptides(rng, n)
    m = _Mzml()
    for k, p in enumerate(peptides):
        z = 2 + k % 2
        fmz, share, pmz = _fragments(p, z)
        c = rng.multinomial(300, share)
        m.fragment(k * 0.01, pmz, z, 0.7, np.concatenate([fmz[c > 0], rng.uniform(150, 1900, 10)]), np.concatenate([c[c > 0], np.full(10, 0.5)]))
    run = engine._load_run(m.write(tmp_path / f"model{n}.mzML"), 2)
    return run, peptides, _table([(k, p, 2 + k % 2) for k, p in enumerate(peptides)])


def test_spectrum_model_learns_out_of_fold_and_is_deterministic(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    run, peptides, table = _model_problem(rng, 3000, tmp_path)
    n = len(peptides)
    fold = rng.integers(0, 2, n).astype(np.int32)
    held = (rng.random(n) < 0.125).astype(np.uint8)
    tol = ext.FragmentTolerance(10.0, 0.0, 0.0, 0.0)
    args = (run, table, np.ones(n, np.uint8), held, fold, 2, _masses(tmp_path), tol)
    a = ext.fit_spectrum_models(*args, n_threads=1)
    b = ext.fit_spectrum_models(*args, n_threads=6)
    x, y = a.agreement(run, table, fold, None, 1), b.agreement(run, table, fold, None, 6)
    np.testing.assert_array_equal(x, y)
    assert a.info() == b.info()
    for i in a.info():
        assert i["deviance_end"] < i["deviance_start"] and i["n_trees"] % 25 == 0
    empty = ext.fit_spectrum_models(run, table, np.zeros(n, np.uint8), held, fold, 2, _masses(tmp_path), tol)
    blank = empty.agreement(run, table, fold, None, 2)
    assert np.isfinite(blank).all() and [i["n_trees"] for i in empty.info()] == [0, 0]
    # Seen or not, a peptide is described by the model of the other fold; a learned model must beat the uniform spectrum.
    assert np.median(x[:, 0]) > 0.85
    few = np.zeros(n, np.uint8); few[:12] = 1
    small = ext.fit_spectrum_models(run, table, few, held, fold, 2, _masses(tmp_path), tol).agreement(run, table, fold, None, 2)
    assert np.isfinite(small).all() and np.median(small[:, 0]) < np.median(x[:, 0])


def test_kernels_reject_malformed_input(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    run, peptides, table = _model_problem(rng, 40, tmp_path)
    tol = ext.FragmentTolerance(10.0, 0.0, 0.0, 0.0)
    masses = _masses(tmp_path)
    with pytest.raises(ValueError):
        ext.MatchTable([0, 1], ["PEPTIDEK"], [2, 2], np.zeros((2, 2), np.int16), np.zeros((2, 2)))
    with pytest.raises(IndexError):
        ext.unmix_spectra(run, _table([(99, "PEPTIDEK", 2)]), masses, tol, 0.0, 10.0)
    with pytest.raises(ValueError):
        ext.fit_spectrum_models(run, table, np.ones(3, np.uint8), np.zeros(40, np.uint8), np.zeros(40, np.int32), 2, masses, tol)
    m = ext.fit_spectrum_models(run, table, np.ones(40, np.uint8), (np.arange(40) % 8 == 0).astype(np.uint8), (np.arange(40) % 2).astype(np.int32), 2, masses, tol)
    with pytest.raises(IndexError):
        m.agreement(run, table, np.full(40, 2, np.int32))
    odd = _table([(0, "K", 2), (1, "PEPT*DEK", 2), (2, "PEPTIDEK", 0)])
    assert np.isfinite(m.agreement(run, odd, np.zeros(3, np.int32))).all()


def test_repeats_and_folds() -> None:
    f = pd.DataFrame({"spec_idx": [1, 1, 1, 2, 3], "pair_id": [7, 7, 8, 7, 9], "base_score": [1.0, 2.0, 0.5, 3.0, 1.0]})
    o = pd.DataFrame({"spec_idx": [1, 2, 3], "pair_id": [8, 6, 9], "base_score": [5.0, 5.0, 5.0]})
    assert drop_repeats(f, o).tolist() == [1, 3]
    assert drop_repeats(f.iloc[:0], o).size == 0
    g = np.arange(20000, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    k = model_folds(g)
    assert set(np.unique(k)) == {0, 1} and abs(k.mean() - 0.5) < 0.02
    from cupella.fdr import assign_group_folds
    rescoring = assign_group_folds(g)
    assert abs(np.mean(k[rescoring == 0]) - 0.5) < 0.03


def test_static_and_custom_modifications_reach_the_spectrum_model(tmp_path: Path) -> None:
    """A static mass on lysine and at the N-terminus moves every fragment; matches must agree as well as unmodified ones."""
    rng = np.random.default_rng(12)
    peptides = [p for p in _peptides(rng, 1600)]
    fasta = _fasta(tmp_path / "db.fasta", peptides)
    present = peptides[:700]
    tag = 229.162932
    m = _Mzml()
    for k in range(900):
        p = present[int(rng.integers(len(present)))]
        z = 2
        d = np.array([tag if c == "K" else 0.0 for c in p]); d[0] += tag
        fmz, share, pmz = _fragments(p, z, d)
        c = rng.multinomial(150, share)
        m.survey(k * 0.02, pmz + np.arange(3) * C13 / z, np.array([100.0, 70.0, 30.0]))
        m.fragment(k * 0.02 + 0.005, pmz, z, 0.7, np.concatenate([fmz[c > 0], rng.uniform(150, 1800, 40)]), np.concatenate([c[c > 0] * 10.0, rng.exponential(8, 40)]))
    path = m.write(tmp_path / "tag.mzML")
    r = cupella.search([str(path)], fasta=str(fasta), modifications=["Oxidation@M", "static:Tag@K:229.162932", "static:Tag@N-term:229.162932"], threads=2)
    p = r.psms[r.psms["is_target"] & (r.psms["spectrum_q"] <= 0.01)]
    assert len(p) > 500
    assert p["spectral_angle"].median() > 0.6


def test_run_level_protein_confidence_needs_evidence_of_the_run() -> None:
    """Proteins 0-149 are in both runs, 150-299 only in the first. In the second run some of the absent ones receive
    chance matches with decoy-like scores: confident in the experiment, they must not be confident in that run."""
    rng = np.random.default_rng(2)
    n_prot, per = 300, 3
    n_pep = n_prot * per

    class Database:
        pep_offsets = np.arange(n_pep + 1, dtype=np.int64)
        pep_proteins = np.repeat(np.arange(n_prot, dtype=np.int32), per)
        protein_names = [f"P{i:03d}" for i in range(n_prot)]

        def target_il_map(self, peptides: np.ndarray) -> None:
            return None

    def rows(run: int, peptides: np.ndarray, rank: np.ndarray, score: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame({"run_idx": run, "pair_id": peptides, "orig_pep_id": peptides, "decoy_rank": rank, "is_target": rank == 0, "own_score": score})

    everything, half = np.arange(n_pep), np.arange(n_pep // 2)
    chance = np.arange(n_pep // 2, n_pep, 5)
    table = [rows(0, everything, np.zeros(n_pep, int), rng.normal(9, 1.5, n_pep)), rows(1, half, np.zeros(half.size, int), rng.normal(9, 1.5, half.size)),
             rows(1, chance, np.zeros(chance.size, int), rng.normal(0, 1, chance.size))]
    for run in (0, 1):
        for k in (1, 2, 3):
            p = rng.choice(n_pep, 250, replace=False)
            table.append(rows(run, p, np.full(250, k), rng.normal(0, 1, 250)))
    psms = pd.concat(table, ignore_index=True)
    q = engine._dda_run_protein_q(psms, 2, Database(), 2)
    target = psms["is_target"].to_numpy()
    second = target & (psms["run_idx"].to_numpy() == 1)
    absent = second & (psms["orig_pep_id"].to_numpy() >= n_pep // 2)
    assert (q[second & ~absent] <= 0.01).mean() > 0.99
    # All of them belong to proteins that are certain in the first run; at most the 1% error of a 150-protein list passes.
    assert absent.sum() == 90 and (q[absent] <= 0.01).sum() <= 5
    assert (q[target & (psms["run_idx"].to_numpy() == 0)] <= 0.01).mean() > 0.99


def test_absent_proteins_get_no_quantity_in_a_run(tmp_path: Path) -> None:
    """Two runs share one half of the proteins; the other half is only in the first. No value may appear for it in the second."""
    rng = np.random.default_rng(21)
    peptides = _peptides(rng, 2000)
    fasta = _fasta(tmp_path / "db.fasta", peptides)
    a, _ = _acquisition(rng, peptides[:1000], 1600, 0.5)
    b, _ = _acquisition(rng, peptides[:500], 1600, 0.5)
    files = [str(a.write(tmp_path / "both.mzML")), str(b.write(tmp_path / "half.mzML"))]
    r = cupella.search(files, fasta=str(fasta), threads=2)
    only_first = {f"sp|P{i:05d}|P{i:05d}" for i in range(100, 200)}
    m = r.protein_matrix
    first = m.index.isin(only_first)
    assert int(m.loc[first, "both"].notna().sum()) > 70
    assert int(m.loc[first, "half"].notna().sum()) <= 1
    assert int(m.loc[~first, "half"].notna().sum()) > 80
    assert (r.psms["run_protein_q"].between(0, 1)).all()
