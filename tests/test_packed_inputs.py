"""Public-record checks for packed digests and acquisition input."""

import base64
from itertools import combinations, product
from pathlib import Path
import zlib

import numpy as np
import pytest

from cupella import _cupella_ext as ext, library


@pytest.mark.parametrize('n_decoys', [0, 3])
def test_digest_family_round_trip(n_decoys):
    # The first peptide has no valid decoys. The next two are one I/L family.
    seqs = ['AAAAAAAAK', 'FCILMSTQK', 'FCLLMSTQK', 'QCWPSAGK', 'W' * 35]
    db = ext.build_digest_db(list('abcde'), seqs, 7, 35, 0, n_decoys, True, True, True, 2, True, True, 2,
                             [(2, '', -3.25)])
    ids, pairs, ranks, original, mass, missed = db.peptidoform_summary()
    positions, types = db.peptidoform_modifications()
    np.testing.assert_array_equal(ids, pairs * (1 + n_decoys) + ranks)
    np.testing.assert_array_equal(mass, db.sorted_masses())
    np.testing.assert_array_equal(missed, 0)
    np.testing.assert_array_equal(db.peptidoform_semi(), 0)
    offsets, proteins = db.pep_prot_csr()
    targets = db.target_peps_il
    assert targets == sorted(set(s.replace('I', 'L') for s in seqs))
    op = targets.index('FCLLMSTQK')
    assert list(proteins[offsets[op]:offsets[op + 1]]) == [1, 2]
    strings = db.all_sequences()
    assert strings == db.get_sequences(list(range(db.n_sequences())))
    assert len(strings) == db.n_pairs * (1 + n_decoys)
    assert ('AAAAAAAAK' in strings) == (n_decoys == 0)
    assert 'FCILMSTQK' in strings
    delta = {1: library.MASS_OX, 2: library.MASS_PHOS, 3: library.MASS_PHOS, 4: -3.25}
    for j, text in enumerate(strings):
        target = strings[j - j % (1 + n_decoys)]
        assert sorted(text) == sorted(target)
        base = library.MASS_H2O
        for residue in target:
            base += library.AA_MASS[residue]
        where = np.flatnonzero(ids == j)
        if target == 'W' * 35:
            assert not where.size  # no forms in the mass range
            continue
        sites = [(len(text) - 1, 4)]
        for pos, residue in enumerate(text):
            if residue in 'MSTYA':
                sites.append((pos, 1 if residue == 'M' else 3 if residue == 'A' else 2))
        expected = []
        for k in range(3):
            for mods in combinations(sites, k):
                m = base
                for _, code in mods:
                    m += delta[code]
                expected.append((mods, m))
        observed = []
        for i in where:
            assert targets[original[i]] == target.replace('I', 'L')
            assert np.all((positions[i] == -1) == (types[i] == 0))
            observed.append((tuple((p, t) for p, t in zip(positions[i], types[i]) if t), mass[i]))
        assert sorted(observed) == sorted(expected)


def test_second_isobaric_code_breaks_mass_ties():
    # Several choices of second site have the same position and mass but
    # different identities. They must have the same indices in either sort.
    seqs = ['W' + ''.join(x) + 'MSAWTK' for x in product('CDEFGHNP', repeat=3)]
    mods = [(0, 'MW', -16.25), (0, 'W', -16.25)]
    packed = []
    for threads, values in [(1, seqs), (4, seqs[::-1])]:
        db = ext.build_digest_db(values, values, 7, 35, 0, 3, True, True, True, 2, True, True, threads, mods)
        ids, _, _, _, mass, _ = db.peptidoform_summary()
        pos, code = db.peptidoform_modifications()
        assert len(mass) > 65536 and np.all(mass > 0)
        count = np.count_nonzero(code, axis=1)
        order = np.lexsort((code[:, 1], code[:, 0], pos[:, 1], pos[:, 0], count, ids, mass))
        np.testing.assert_array_equal(order, np.arange(len(mass)))
        packed.append((ids, mass, pos, code))
    for left, right in zip(*packed):
        np.testing.assert_array_equal(left, right, strict=True)


def _array(values, kind):
    data = zlib.compress(np.array(values, dtype='<f8').tobytes())
    encoded = base64.b64encode(data).decode('ascii')
    return (f'<binaryDataArray><cvParam accession="MS:{kind}"/><cvParam accession="MS:1000523"/>'
            f'<cvParam accession="MS:1000574"/><binary>{encoded}</binary></binaryDataArray>')


def test_mzml_spanning_windows(tmp_path: Path):
    file = tmp_path / 'scans.mzML'
    window = 8 << 20
    child = ('<spectrum id="scan=3"><cvParam accession="MS:1000511" value="3"/>'
             '<precursor spectrumRef="scan=2"/>')
    parent = ('<spectrum id="scan=2"><cvParam accession="MS:1000511" value="2"/>'
              + _array([222., 111., 222., 140.], 1000514) + _array([4., 2., 3., -1.], 1000515) + '</spectrum>')
    # Carry a partial spectrum tag, the whole child, then its partial
    # closing tag. The MS2 parent comes later and sorts first.
    text = '<mzML>'.ljust(window - 4) + child
    text = text.ljust(3 * window - 5) + '</spectrum>' + parent
    file.write_text(text + '</mzML>', encoding='ascii')
    for threads in (1, 4):
        d = ext.read_mzml(str(file), threads).to_dict()
        np.testing.assert_array_equal(d['scan_num'], [2, 3])
        np.testing.assert_array_equal(d['parent_spec_idx'], [-1, 0])
        np.testing.assert_array_equal(d['offsets'], [0, 3, 3])
        np.testing.assert_array_equal(d['mz'], [111., 222., 222.])
        np.testing.assert_array_equal(d['intensity'], [2., 3., 4.])
    file.write_text(text, encoding='ascii')
    with pytest.raises(RuntimeError, match='closing tag'):
        ext.read_mzml(str(file), 2)


def test_mzml_compressed_expansion(tmp_path: Path):
    n = 18000
    text = (f'<mzML><spectrum id="scan=10" defaultArrayLength="{n}">'
            + _array([800.5] * n, 1000514) + _array([2.] * n, 1000515) + '</spectrum></mzML>')
    file = tmp_path / 'compressed.mzML'
    file.write_text(text, encoding='ascii')
    assert file.stat().st_size < n
    mz, intensity = ext.read_mzml(str(file), 2).spectrum_peaks(0)
    np.testing.assert_array_equal(mz, np.full(n, 800.5))
    np.testing.assert_array_equal(intensity, np.full(n, 2.))


@pytest.mark.parametrize('displaced', [False, True])
def test_modification_code_is_not_the_decoy_rank(displaced):
    # A high code on an ordinary modification is not a displacement.
    custom = [] if displaced else [(0, 'U', 3.)] * 60 + [(0, 'C', 23.)]
    db = ext.build_digest_db(['a', 'b'], ['WCILASMSTVK', 'VCAHYYNTMGK'],
                             7, 30, 0, 3, True, True, False, 2, True, True,
                             1, custom, [], displaced_decoys=displaced)
    seq, pair, rank, pep, mass, missed = db.peptidoform_summary()
    pos, code = db.peptidoform_modifications()
    moved = code[:, 0] >> 6
    assert np.any(moved) and np.any(rank[moved != 0])
    adjustment = moved if displaced else 0
    if displaced:
        np.testing.assert_array_equal(rank[moved > 0], moved[moved > 0])
    np.testing.assert_array_equal(seq, 4 * pair + rank - adjustment)
    where = np.arange(seq.size, dtype=np.int64)[::-1].copy()
    for part, all_rows in zip(db.peptidoforms_at(where), (seq, pair, rank, pep, mass, missed, db.peptidoform_semi(), pos, code)):
        np.testing.assert_array_equal(part, all_rows[::-1], strict=True)
