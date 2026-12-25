"""Isobaric labels: neighbouring channels, co-isolated peptides, proteins, and survey scans at several ion mobility voltages."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cupella
from cupella import _cupella_ext as ext
from cupella import engine
from cupella.isobaric import (
    _HEAVY_PER_DA, _SHIFTS, LabelSignals, _isotope_share, free_of_neighbours, neighbour_matrices, places, quantify_labels, read_impurities, reporter_isotopes, channel_atoms, transmission,
)

TAG, CHANNELS = engine._TMT_KITS["tmtpro"]
NAMES = [name for name, _ in CHANNELS]
LOST, PLACE = places(CHANNELS, "tmtpro")
# Reporter ion isotopic distributions of a TMTpro lot, in percent, as printed on its certificate (NA: not possible).
CERTIFICATE = """Mass Tag\t-2x 13C\t-13C -15N\t-13C\t-15N\tM+\t+15N\t+13C\t+15N +13C\t+2x 13C
TMTpro-126\tNA%\tNA%\tNA%\tNA%\t100%\t0.29%\t7.73% (127C)\t0.02%\t0.22%
TMTpro-127N\tNA%\tNA%\tNA%\t0.68% (126)\t100%\tNA%\t7.46% (128N)\tNA%\t0.22%
TMTpro-127C\tNA%\tNA%\t0.71% (126)\tNA%\t100%\t0.32%\t6.62% (128C)\t0.01%\t0.16%
TMTpro-128N\tNA%\t0.00%\t0.75% (127N)\t1.13%\t100%\tNA%\t6.67% (129N)\tNA%\t0.16%
TMTpro-128C\t0.06%\tNA%\t1.34% (127C)\tNA%\t100%\t0.28%\t5.31% (129C)\t0.02%\t0.11%
TMTpro-129N\t0.01%\t0.1%\t1.29% (128N)\t1.12%\t100%\tNA%\t5.48% (130N)\tNA%\t0.10%
TMTpro-129C\t0.26%\tNA%\t2.34% (128C)\tNA%\t100%\t0.32%\t4.87% (130C)\t0.0%\t0.08%
TMTpro-130N\t0.39%\t0.02%\t2.36% (129N)\t1.17%\t100%\tNA%\t4.57% (131N)\tNA%\t0.07%
TMTpro-130C\t0.05%\tNA%\t2.67% (129C)\tNA%\t100%\t0.31%\t3.85% (131C)\t0.00%\t0.15%
TMTpro-131N\t0.05%\t0.03%\t2.71% (130N)\t1.21%\t100%\tNA%\t3.73% (132N)\tNA%\t0.04%
TMTpro-131C\t0.09%\tNA%\t3.69% (130C)\tNA%\t100%\t0.37%\t2.77% (132C)\t0.0%\t0.01%
TMTpro-132N\t0.09%\t0.01%\t2.51% (131N)\t0.71%\t100%\tNA%\t2.76% (133N)\tNA%\t0.01%
TMTpro-132C\t0.10%\tNA%\t4.11% (131C)\tNA%\t100%\t0.37%\t1.63% (133C)\t0.02%\t0.00%
TMTpro-133N\t0.09%\t0.01%\t3.09% (132N)\t0.76%\t100%\tNA%\t1.58% (134N)\tNA%\t0.00%
TMTpro-133C\t0.36%\tNA%\t4.63% (132C)\tNA%\t100%\t0.30%\t0.88% (134C)\t0.00%\tNA%
TMTpro-134N\t0.38%\t0.04%\t4.82% (133N)\t0.4%\t100%\tNA%\t0.86% (135N)\tNA%\tNA%
"""


def _lot(tmp_path: Path) -> Path:
    path = tmp_path / "lot.tsv"
    path.write_text(CERTIFICATE, encoding="utf-8")
    return path


def test_impurities_follow_from_the_atoms_of_the_reporter_ion(tmp_path: Path) -> None:
    lot = read_impurities(_lot(tmp_path))
    assert list(lot) == NAMES and lot["126"][(1, 0)] == pytest.approx(0.0773) and lot["134N"] == pytest.approx({(-2, 0): 0.0038, (-1, -1): 0.0004, (-1, 0): 0.0482, (0, -1): 0.004, (1, 0): 0.0086})
    away = [reporter_isotopes(*channel_atoms(c), "tmtpro").get(shift, 0.0) - x for c in NAMES for shift, x in lot[c].items()]
    assert np.sqrt(np.mean(np.square(away))) < 0.006 and np.abs(away).max() < 0.017
    predicted, printed = neighbour_matrices(NAMES, "tmtpro"), neighbour_matrices(NAMES, "tmtpro", lot)
    assert predicted.shape == printed.shape == (7, 16, 16)
    np.testing.assert_allclose(predicted[3], np.eye(16), atol=1e-3)          # 13C for 15N: 127C and 127N
    # a heavy carbon too many in the label of 127N is seen in 128N, one mass unit up; in 131C a missing one in 130C
    assert predicted[4, NAMES.index("128N"), NAMES.index("127N")] == pytest.approx(8 * 0.0107 / 0.9893, rel=1e-6)
    assert printed[2, NAMES.index("130C"), NAMES.index("131C")] == pytest.approx(0.0369)
    simple = read_impurities(pd.DataFrame({"tag": ["126", "127N"], "-1": ["0", "0.1%"], "+1": ["8.6% (127C)", "10.5"], "+2": ["0.3", ""]}))
    assert simple == {"126": {(1, 0): pytest.approx(0.086), (2, 0): pytest.approx(0.003)}, "127N": {(-1, 0): pytest.approx(0.001), (1, 0): pytest.approx(0.105)}}
    with pytest.raises(ValueError, match="no row for 127C"):
        neighbour_matrices(NAMES, "tmtpro", simple)
    with pytest.raises(ValueError, match="row per channel"):
        read_impurities(pd.DataFrame({"a": ["x"], "b": [1]}))


def _pass(distance: np.ndarray, half: float) -> np.ndarray:
    return np.clip((half + 0.1 - np.abs(distance)) / 0.2, 0.0, 1.0)


def _signals(rng: np.random.Generator, n: int, half: float = 0.35) -> dict[str, np.ndarray]:
    charge = rng.choice([2, 3], n, p=[0.6, 0.4])
    mass = rng.uniform(900, 2800, n)
    offset = rng.uniform(-0.05, 0.05, n)
    heavy = _HEAVY_PER_DA * mass + 0.045
    passed = _pass(offset[:, None] + _SHIFTS * 1.00335 / charge[:, None], half)
    return dict(charge=charge.astype(np.int32), offset=offset, half=np.full(n, half), heavy=heavy, labels=rng.integers(1, 3, n), passed=passed)


def _measured(own: np.ndarray, s: dict[str, np.ndarray]) -> np.ndarray:
    """Reporter signals of labels with their isotopes: every precursor counts as far as the window lets it pass."""
    neighbours, share = neighbour_matrices(NAMES, "tmtpro"), _isotope_share(s["heavy"], 5)
    right = (share * s["passed"][:, 3:8]).sum(axis=1)
    return sum(np.einsum("ji,si->sj", neighbours[k + 3], own) * ((share * s["passed"][:, 3 + k:8 + k]).sum(axis=1) / right)[:, None] for k in range(-3, 4))


def _complement(own: np.ndarray, s: dict[str, np.ndarray]) -> np.ndarray:
    share, by_place = _isotope_share(s["heavy"], 4) * s["passed"][:, 3:7], np.zeros((own.shape[0], int(PLACE.max()) + 1))
    for i, p in enumerate(PLACE):
        for k in range(min(4, p + 1)):
            by_place[:, p - k] += own[:, i] * share[:, k]
    return by_place


def test_neighbouring_channels_count_as_far_as_the_window_lets_them_pass() -> None:
    rng = np.random.default_rng(1)
    s = _signals(rng, 600)
    truth = rng.uniform(0, 1000, (600, 16)) * (rng.random((600, 16)) > 0.1)
    truth[:, [3, 9]] = 0.0                                      # 128N and 131N are empty
    seen = _measured(truth, s)
    assert seen[:, 3].mean() > 0.01 * truth[:, 1].mean()
    alone, neighbours = np.zeros(600), neighbour_matrices(NAMES, "tmtpro")
    free, positive = free_of_neighbours(seen, s["passed"], s["heavy"], alone, neighbours)
    np.testing.assert_allclose(free, truth, atol=1e-6)
    np.testing.assert_allclose(positive, truth, atol=1e-6)
    # as if every precursor passed, as printed tables are used: the empty channels would be overcorrected
    wide, _ = free_of_neighbours(seen, np.ones_like(s["passed"]), s["heavy"], alone, neighbours)
    assert (wide[:, 3] < 0).mean() > 0.9
    # but so it is for foreign precursors, which lie anywhere in the window
    odds = rng.uniform(0, 3, 600)
    both = seen + _measured(odds[:, None] * truth, {**s, "passed": np.ones_like(s["passed"])})
    free, _ = free_of_neighbours(both, s["passed"], s["heavy"], odds / (1 + odds), neighbours)
    np.testing.assert_allclose(free, truth * (1 + odds)[:, None], atol=1e-6)
    # and with noise no signal is negative
    noisy = np.maximum(0.0, seen + rng.normal(0, 20, seen.shape))
    free, positive = free_of_neighbours(noisy, s["passed"], s["heavy"], alone, neighbours)
    assert free.min() < 0 and positive.min() == 0.0 and np.abs(positive - truth).mean() < 18


def test_the_isolation_window_is_read_off_from_complement_ions() -> None:
    rng = np.random.default_rng(2)
    for half in (0.25, 0.5, 1.0):
        s = _signals(rng, 1500, half)
        own = rng.gamma(5.0, 100.0, (1500, 16))
        ions = rng.poisson(0.1 * _complement(own, s)).astype(float)
        labels = LabelSignals(own, ions, np.ones((1500, 3)), s["offset"], s["half"], s["heavy"], s["charge"], s["labels"])
        average = np.bincount(PLACE, own.sum(axis=0), ions.shape[1]) / own.sum()
        found = transmission(labels, np.arange(1500), average)
        common = _isotope_share(s["heavy"], 11) * s["passed"]
        ratio = found[:, 3:7] / found[:, 3:4]
        assert np.average(np.abs(ratio - s["passed"][:, 3:7] / s["passed"][:, 3:4]), weights=common[:, 3:7] + 0.05).round(3) < 0.1, half


def _experiment(rng: np.random.Generator, changed: float = 0.25, foreign: bool = True, complement: bool = True, n_proteins: int = 500, loading: np.ndarray | None = None) -> dict:
    """A run with proteins of one to eight precursors. The last four channels hold a quarter of the changed proteins; 126 is empty. Or every channel
    holds `loading` times as much."""
    size = rng.integers(1, 9, n_proteins)
    protein = np.repeat(np.arange(n_proteins), size)
    precursor = np.arange(protein.size)
    twice = rng.random(protein.size) < 0.2                      # some precursors have two spectra
    protein, precursor = np.append(protein, protein[twice]), np.append(precursor, precursor[twice])
    n = protein.size
    s = _signals(rng, n)
    level = np.ones((n_proteins, 16))
    is_changed = rng.random(n_proteins) < changed
    level[np.ix_(is_changed, np.arange(12, 16))] = 0.25
    level *= np.append(0.0, np.ones(15)) if loading is None else loading
    own_total = np.exp(rng.normal(9.0, 1.0, n))
    odds = np.exp(rng.normal(-0.5, 1.2, n)) if foreign else np.full(n, 1e-9)
    average = (level[protein] * own_total[:, None]).sum(axis=0)
    average /= average.sum()
    own = level[protein] / level[protein].sum(axis=1, keepdims=True) * own_total[:, None]
    mixed = np.maximum(0.0, average * (1 + rng.normal(0, 0.05, (n, 16)))) * (odds * own_total)[:, None]
    seen = _measured(own, s) + _measured(mixed, {**s, "passed": np.ones_like(s["passed"])})
    seen = np.maximum(0.0, seen + rng.normal(0, 1, seen.shape) * np.sqrt(4.0 * seen + 100.0))
    ions = rng.poisson(0.02 * _complement(own, s)).astype(float) * (s["charge"] == 2)[:, None] * complement
    signal = np.exp(rng.normal(14, 1, n))
    survey = np.column_stack([signal, 0.7 * odds * signal * np.exp(rng.normal(0, 0.4, n)), 0.3 * odds * signal * np.exp(rng.normal(0, 0.4, n))])
    labels = LabelSignals(seen, ions, survey, s["offset"], s["half"], s["heavy"], s["charge"], s["labels"])
    return dict(labels=labels, protein=protein, precursor=precursor, share=odds / (1 + odds), changed=is_changed, size=size, n=n)


def _change(amount: np.ndarray) -> np.ndarray:
    return np.log2(amount[:, 12:16].mean(axis=1) / amount[:, 1:12].mean(axis=1))


def test_co_isolated_peptides_are_taken_out_of_spectra_and_proteins() -> None:
    e = _experiment(np.random.default_rng(3))
    q = quantify_labels(e["labels"], np.ones(e["n"], bool), e["protein"], e["precursor"], CHANNELS, TAG)
    assert q.info["factor_error"] < 0.1
    assert np.corrcoef(q.foreign, e["share"])[0, 1] > 0.9 and abs(q.foreign.mean() - e["share"].mean()) < 0.05
    np.testing.assert_array_equal(q.protein, np.arange(500))
    sums = np.zeros((500, 16))
    np.add.at(sums, e["protein"], e["labels"].reporter)
    change = _change(q.amount)
    error = np.sqrt(((q.amount * q.error)[:, 12:16] ** 2).sum(axis=1)) / q.amount[:, 12:16].sum(axis=1)       # of the log2 of their mean
    changed, sure = e["changed"], e["size"] > 2
    level = np.median(change[~changed])                         # channels are aligned later
    assert abs(level) < 0.1 and np.median(_change(sums)[changed & sure]) > -1.2      # true: -2
    assert abs(np.median(change[changed & sure]) - level + 2.0) < 0.15
    assert (change[changed] < -1.0).mean() > 0.9 and (change[~changed] < -0.7).mean() < 0.02
    z = (change - level) / error
    assert 0.5 < np.median(np.abs(z[~changed])) * 1.4826 < 1.3 and (np.abs(z[~changed]) > 4).mean() < 0.02 and np.median(np.abs(z[changed])) > 5
    assert np.median(q.amount[:, 0] / q.amount[:, 1:].mean(axis=1)) < 0.05 and (q.amount > 0).all() and (q.error < 1.45).all()        # the empty channel stays empty
    # neither the order of the matches nor their numbers matter (beyond the tolerance at which the fit stops)
    order = np.random.default_rng(0).permutation(e["n"])
    mixed = LabelSignals(*(getattr(e["labels"], f)[order] for f in LabelSignals.__dataclass_fields__))
    again = quantify_labels(mixed, np.ones(e["n"], bool), 499 - e["protein"][order], 7 * e["precursor"][order] + 3, CHANNELS, TAG)
    np.testing.assert_allclose(again.foreign, q.foreign[order], atol=1e-3)
    np.testing.assert_allclose(again.amount[::-1], q.amount, rtol=0.01, atol=10.0)


def test_errors_tell_how_far_amounts_are_off() -> None:
    e = _experiment(np.random.default_rng(4), changed=0.0)
    q = quantify_labels(e["labels"], np.ones(e["n"], bool), e["protein"], e["precursor"], CHANNELS, TAG)
    away = np.log2(q.amount[:, 1:])
    away -= np.median(away, axis=1, keepdims=True)
    away -= np.median(away, axis=0)
    z = away / q.error[:, 1:]
    assert 0.8 < np.median(np.abs(z)) * 1.4826 < 1.2 and (np.abs(z) > 4).mean() < 0.01
    few = e["size"] == 1                                        # and they are larger for proteins with less evidence
    assert np.median(q.error[few, 1:]) > 1.5 * np.median(q.error[e["size"] > 5, 1:])


def test_without_complement_ions_the_survey_scans_and_the_proteins_have_to_do() -> None:
    e = _experiment(np.random.default_rng(5), complement=False)
    q = quantify_labels(e["labels"], np.ones(e["n"], bool), e["protein"], e["precursor"], CHANNELS, TAG)
    assert q.info["factor_error"] is None and np.isfinite(q.error).all()
    assert np.corrcoef(q.foreign, e["share"])[0, 1] > 0.9 and abs(q.foreign.mean() - e["share"].mean()) < 0.1
    # nor do the survey scans have to be right: here they show three times too little foreign signal
    e["labels"].survey[:, 1:] /= 3.0
    low = quantify_labels(e["labels"], np.ones(e["n"], bool), e["protein"], e["precursor"], CHANNELS, TAG)
    assert abs(low.foreign.mean() - e["share"].mean()) < 0.1


def test_single_cells_beside_a_carrier() -> None:
    e = _experiment(np.random.default_rng(6), loading=np.array([200.0, 5.0, *np.ones(14)]))
    q = quantify_labels(e["labels"], np.ones(e["n"], bool), e["protein"], e["precursor"], CHANNELS, TAG)
    changed, sure = e["changed"], e["size"] > 3
    change = np.log2(q.amount[:, 12:16].mean(axis=1) / q.amount[:, 4:12].mean(axis=1))
    level = np.median(change[~changed & sure])
    assert abs(level) < 0.1 and abs(np.median(change[changed & sure]) - level + 2.0) < 0.4
    away = np.log2(q.amount[~changed, 4:12])                    # cells differ by counting noise, whatever the carrier does
    z = (away - np.median(away, axis=1, keepdims=True)) / q.error[~changed, 4:12]
    assert 0.7 < np.median(np.abs(z)) * 1.4826 < 1.2 and (np.abs(z) > 4).mean() < 0.01
    assert np.median(q.error[:, 0]) < 0.1 * np.median(q.error[:, 4:12])


def test_little_data_gives_sums() -> None:
    e = _experiment(np.random.default_rng(5), loading=np.ones(16))
    # too few proteins with several precursors to tell the noise: summed signals, no errors
    one = np.arange(40)
    few = LabelSignals(*(getattr(e["labels"], f)[one] for f in LabelSignals.__dataclass_fields__))
    q = quantify_labels(few, np.ones(40, bool), one, one, CHANNELS, TAG)
    assert np.isnan(q.error).all()
    np.testing.assert_allclose(q.amount, q.reporter, rtol=0.02, atol=30.0)
    # and so does a run with a single label
    e["labels"].reporter[:, 1:] = 0.0
    q = quantify_labels(e["labels"], np.ones(e["n"], bool), e["protein"], e["precursor"], CHANNELS, TAG)
    assert np.isfinite(q.amount).all() and np.median(q.amount[:, 0]) > 0.0 and np.isnan(q.error).all()
    none = quantify_labels(few, np.zeros(40, bool), one, one, CHANNELS, TAG)
    assert none.protein.size == 0 and np.isnan(none.foreign).all()


def _two_voltages(voltages: tuple[float, float] | None) -> tuple[object, float]:
    """Survey scans in turn at two voltages, each followed by a fragment spectrum. Only at the first voltage do they show the precursor."""
    mono, charge, scans = 600.3, 2, []
    for c in range(41):
        shape = float(np.exp(-0.5 * ((c - 20) / 5.0) ** 2))
        for lane in (0, 1):
            t = 10.0 + 0.02 * c + 0.01 * lane
            peaks = [(mono + k * 1.00335 / 2, 1e6 * shape * a) for k, a in enumerate((1.0, 0.7, 0.3))] if lane == 0 else [(mono + 0.21, 5e6)]
            scans.append((1, t, 0.0, peaks + [(500.0 + 7.0 * k, 1e4) for k in range(12)], lane))
            scans.append((2, t + 0.004, mono, [(300.0, 10.0)], lane))
    offsets = np.append(0, np.cumsum([len(s[3]) for s in scans]))
    mz, height = (np.array([p[i] for s in scans for p in sorted(s[3])]) for i in (0, 1))
    n = len(scans)
    level, target = np.array([s[0] for s in scans], np.uint8), np.array([s[2] for s in scans])
    run = ext.from_arrays(offsets, mz, height.astype(np.float32), np.arange(1, n + 1, dtype=np.int32), level, np.array([s[1] for s in scans], np.float32), target,
                          np.where(level == 2, target - 0.35, 0.0), np.where(level == 2, target + 0.35, 0.0), np.where(level == 2, charge, 0).astype(np.int32),
                          faims_cv=None if voltages is None else np.array([voltages[s[4]] for s in scans], np.float32))
    return run, mono


def test_survey_scans_at_another_voltage_do_not_count() -> None:
    run, mono = _two_voltages((-40.0, -60.0))
    mixed, _ = _two_voltages(None)
    at = np.array([4 * 20 + 1, 4 * 20 + 3], np.int32)           # fragment spectra at the top of the peak, one per voltage
    assert run.metadata()["faims_cv"][at].tolist() == [-40.0, -60.0] and mixed.metadata()["faims_cv"].size == 0
    mass, charge = np.full(2, (mono - 1.007276466621) * 2), np.full(2, 2, np.int8)
    cosine, _, area, _ = ext.compute_dda_ms1_xic(run, at, mass, charge, 0.0, 10.0, 1)
    assert cosine[0] > 0.99 and cosine[1] == 0.0 and area[1] == 0.0
    _, _, broken, _ = ext.compute_dda_ms1_xic(mixed, at, mass, charge, 0.0, 10.0, 1)
    assert area[0] > broken[0] + 0.5                            # the peak is followed through the scans in between
    share = ext.precursor_share(run, at, np.full(2, mono), np.full(2, 2, np.int32), 10.0, 1)
    assert share[0] == pytest.approx(1.0) and share[1] == 0.0
    own, other, hidden = ext.window_signals(run, at, np.full(2, mono), np.full(2, 2, np.int32), 10.0, 1).T
    assert own[0] > 9e5 and other[0] == 0.0 and other[1] == pytest.approx(5e6) and (hidden > 0).all()
    assert ext.window_signals(mixed, at, np.full(2, mono), np.full(2, 2, np.int32), 10.0, 1)[0, 1] > 1e6


def test_the_reader_keeps_the_voltage_of_every_scan(tmp_path: Path) -> None:
    import base64
    pack = lambda x, t: base64.b64encode(np.asarray(x, t).tobytes()).decode()
    scan = lambda i, volt: f"""<spectrum index="{i}" id="scan={i + 1}" defaultArrayLength="1"><cvParam accession="MS:1000511" value="1"/>{volt}<scanList><scan><cvParam accession="MS:1000016" value="{i + 1}" unitAccession="UO:0000031"/></scan></scanList>
      <binaryDataArrayList><binaryDataArray><cvParam accession="MS:1000514"/><cvParam accession="MS:1000523"/><cvParam accession="MS:1000576"/><binary>{pack([500.0], '<f8')}</binary></binaryDataArray>
      <binaryDataArray><cvParam accession="MS:1000515"/><cvParam accession="MS:1000521"/><cvParam accession="MS:1000576"/><binary>{pack([9.0], '<f4')}</binary></binaryDataArray></binaryDataArrayList></spectrum>"""
    volt = '<cvParam cvRef="MS" accession="MS:1001581" value="-60" name="FAIMS compensation voltage" />'
    for name, volts in (("some", ["", volt]), ("none", ["", ""])):
        path = tmp_path / f"{name}.mzML"
        path.write_text('<mzML><run><spectrumList count="2">' + "".join(scan(i, v) for i, v in enumerate(volts)) + "</spectrumList></run></mzML>", encoding="utf-8")
        found = ext.read_mzml(str(path), 1).metadata()["faims_cv"]
        assert found.size == (2 if name == "some" else 0)
        if found.size:
            assert np.isnan(found[0]) and found[1] == -60.0


def test_impurities_are_refused_before_the_search_when_they_do_not_fit(tmp_path: Path) -> None:
    fasta, spectra = tmp_path / "p.fasta", tmp_path / "s.mgf"
    fasta.write_text(">P\nAAAAAAGGGK\n", encoding="utf-8")
    spectra.write_text("BEGIN IONS\nTITLE=a\nPEPMASS=500.2\nCHARGE=2+\nRTINSECONDS=60\n200.1 10\n300.2 10\nEND IONS\n", encoding="utf-8")
    with pytest.raises(ValueError, match="needs a TMT kit"):
        cupella.search(spectra, fasta, label_impurities=_lot(tmp_path), threads=1)
    with pytest.raises(ValueError, match="no row for 134C, 135N"):
        cupella.search(spectra, fasta, modifications=["TMT18"], label_impurities=_lot(tmp_path), threads=1)
