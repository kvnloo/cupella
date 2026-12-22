"""Tests for enzyme parameter (trypsin, semi-tryptic, lysc, chymotrypsin, gluc, nonspecific/HLA-I) and CLI --enzyme."""
from __future__ import annotations

import numpy as np
import pytest

from cupella import cli, engine, _cupella_ext as ext
from test_custom_mods_and_tmt import _theo_by_peaks


def test_parse_enzyme_and_invalid_raises() -> None:
    assert engine._parse_enzyme(None)[0] == "trypsin"
    assert engine._parse_enzyme("trypsin") == ("trypsin", 0, 7, 35, 2)
    assert engine._parse_enzyme("semi-tryptic")[:2] == ("semi-tryptic", 1)
    assert engine._parse_enzyme("Lys-C")[:2] == ("lysc", 2)
    assert engine._parse_enzyme("chymotrypsin")[:2] == ("chymotrypsin", 3)
    assert engine._parse_enzyme("Glu-C")[:2] == ("gluc", 4)
    assert engine._parse_enzyme("HLA-I") == ("nonspecific", 5, 8, 15, 0)
    with pytest.raises(ValueError, match="Unknown enzyme"):
        engine._parse_enzyme("pepsin_bogus")


def test_all_six_enzymes_digestion_specificity() -> None:
    prot = "MAAAAAARGGGGGGKVVVVVVFTTTTTTEAAPPPPPA"
    peps_of = lambda code, lo=7, hi=35, mc=2: set(
        ext.build_digest_db(["P1"], [prot], lo, hi, mc, 1, False, False, False, 0, True, code == 0, 2, [], [], code).target_peps_il
    )

    tr = peps_of(0)
    assert "AAAAAAR" in tr and "GGGGGGK" in tr

    lc = peps_of(2)
    assert "MAAAAAARGGGGGGK" in lc and "AAAAAAR" not in lc

    ch = peps_of(3)
    assert any(p.endswith("F") for p in ch)

    gl = peps_of(4)
    assert any(p.endswith("E") for p in gl)

    st = peps_of(1)
    assert tr.issubset(st) and len(st) > len(tr)

    ns = peps_of(5, 8, 15, 0)
    assert all(8 <= len(p) <= 15 for p in ns)
    assert "VVFTTTTT" in ns


def test_nonspecific_hla_i_synthetic_end_to_end_and_cli_invalid(tmp_path) -> None:
    prot = "GGGAVVVVVVFLAAAPPP"
    ligand = "VVVVVVFLA"
    nm, fmzs = _theo_by_peaks(ligand)
    run = ext.from_arrays(
        np.array([0, len(fmzs)], dtype=np.int64), np.asarray(fmzs, dtype=np.float64),
        np.full(len(fmzs), 5000.0, dtype=np.float32), np.array([1], dtype=np.int32),
        np.array([2], dtype=np.uint8), np.array([10.0], dtype=np.float32),
        np.array([(nm + 2 * 1.007276466621) / 2.0], dtype=np.float64),
        np.array([0.0]), np.array([0.0]), np.array([2], dtype=np.int32),
    )
    db_tr = ext.build_digest_db(["P1"], [prot], 7, 35, 2, 1, False, False, False, 0, True, True, 2, [], [], 0)
    db_hla = ext.build_digest_db(["P1"], [prot], 8, 15, 0, 1, False, False, False, 0, True, False, 2, [], [], 5)
    h_tr = ext.search_dda(run, db_tr, 20.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0, 0, 2, 2, 1, True, False, 2)
    h_hla = ext.search_dda(run, db_hla, 20.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0, 0, 2, 2, 1, True, False, 2)
    assert len(h_tr["seq_idx"]) == 0
    assert len(h_hla["seq_idx"]) >= 1 and db_hla.get_sequences([int(h_hla["seq_idx"][0])])[0] == ligand

    fa = tmp_path / "p.fasta"; fa.write_text(f">P1\n{prot}\n")
    mgf = tmp_path / "s.mgf"; mgf.write_text("")
    rc = cli.main(["search", str(mgf), "--fasta", str(fa), "--enzyme", "bogus_protease", "--out", str(tmp_path / "o")])
    assert rc == 2
