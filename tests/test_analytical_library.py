"""Differential tests of the analytical fallback on the exact unmodified digest."""

from pathlib import Path

import numpy as np
import pytest

from cupella import _cupella_ext as ext, library


@pytest.mark.parametrize("m,charges,limit,enzyme,shards", [
    (0, (2, 3), None, 0, 1), (1, (3, 2, 3), 5, 0, 1), (3, (2, 3), None, 0, 1),
    (3, (3, 1, 2), 7, 1, 2), (3, (4, 2), None, 5, 3), (3, (), None, 0, 1),
])
def test_analytical_library_scalar(tmp_path: Path, m, charges, limit, enzyme, shards):
    fasta = tmp_path / "seq.fa"
    fasta.write_text(
        ">α\nALGYVDSQGKVLSPADKTNVKAAWGKVGAHAGEYGAEALER\n"
        ">two\nALGYVDSQGKPPPVPGNGTKIPETKEFK\n"
        ">three\nMYGGGGGFATCPVARQLGGLPLPK\n", encoding="utf-8",
    )
    lib = library.build_insilico_library(
        ext, fasta, 300.0, 1200.0, m, 1, charges, limit, enzyme, 7, 25, shards,
    )
    names, seqs = library.read_fasta(fasta)
    db = ext.build_digest_db(names, seqs, 7, 25, 1, m, False, False, False, 0, True,
                             enzyme == 0, 1, [], [], enzyme, 0, shards)
    records = {}
    si, pid, rank, op, mass, _ = db.peptidoform_summary()
    for p, r, s, o, x in zip(pid, rank, si, op, mass):
        records.setdefault(p, []).append((r, s, o, float(x)))
    strings = db.all_sequences()
    offsets, ids = db.pep_prot_csr()
    rows, frags, starts = [], [], [0]
    for p in sorted(records):
        family = sorted(records[p])
        assert len(family) == m + 1
        _, s0, o, x = family[0]
        seq = strings[s0]
        proteins = ";".join(db.protein_names[j] for j in ids[offsets[o]:offsets[o + 1]])
        length = len(seq)
        ions = [("y", k, (1 - 0.08 * abs(k - 5)) * (1.6 if seq[-k] == "P" else 1))
                for k in range(3, min(length, 9))]
        ions.extend(("b", k, 0.55 - 0.06 * k) for k in range(2, min(length - 1, 5)))
        for z in charges:
            mz = (x + z * library.MASS_PROTON) / z
            select = [q for q in ions if 200 <= library.theoretical_by_mz(seq, z, *q[:2]) <= 1800]
            if not 300 <= mz <= 1200 or len(select) < 4 or (limit and len(rows) >= limit * (m + 1)):
                continue
            keep = sorted(select, key=lambda q: -q[2])[:8]
            for r, si, _, _ in family:
                name = strings[si]
                rows.append((mz, z, ext.analytical_irt(seq), len(rows) // (m + 1), r, name,
                             f"DECOY_{r}_{name}" if r else name, f"DECOY_{r}|{proteins}" if r else proteins))
                frags.extend((library.theoretical_by_mz(name, z, kind, k), w) for kind, k, w in keep)
                starts.append(len(frags))
    assert lib.n_prec == len(rows)
    assert bool(rows) == bool(charges)
    for j, (key, dt) in enumerate((("precursor_mz", "f8"), ("charge", "i4"), ("irt", "f8"),
                                   ("pair_id", "i4"), ("decoy_rank", "i4"))):
        np.testing.assert_array_equal(getattr(lib, key), np.array([r[j] for r in rows], dt), strict=True)
    for j, key in enumerate(("pep_seq", "mod_seq", "proteins"), 5):
        assert getattr(lib, key) == [r[j] for r in rows]
    np.testing.assert_array_equal(lib.frag_offsets, np.array(starts, "i8"), strict=True)
    np.testing.assert_array_equal(lib.frag_mz, np.array([f for f, w in frags], "f8"), strict=True)
    np.testing.assert_array_equal(lib.frag_int, np.array([w for f, w in frags], "f4"), strict=True)


def test_analytical_library_boundaries(tmp_path: Path):
    fasta = tmp_path / "seq.fa"
    fasta.write_text(">P\nALGYVDSQGK\n", encoding="ascii")
    full = library.build_insilico_library(ext, fasta, charges=(2,))
    assert full.n_prec == 4
    x = float(full.precursor_mz[0])
    assert library.build_insilico_library(ext, fasta, x, x, charges=(2,)).n_prec == 4
    assert not library.build_insilico_library(ext, fasta, np.nextafter(x, np.inf), charges=(2,)).n_prec
    with pytest.raises(ZeroDivisionError):
        library.build_insilico_library(ext, fasta, charges=(0,))
