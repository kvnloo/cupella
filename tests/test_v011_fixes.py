"""Regression tests for CUPELLA 0.11.0 calibration, memory, timsTOF bounds, and compatibility fixes."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cupella
from cupella import _cupella_ext as ext
from cupella.engine import _dda_spectrum_and_peptide_q
from cupella.library import load_tsv_library, write_tsv_library
from cupella.mobility import MobilityModel


def _pack_tims_uncompressed_zstd_frame(words: list[int]) -> bytes:
    """Pack uint32 words in Bruker 4-stream byte layout inside a valid single-block raw Zstd frame + 8-byte header."""
    n = len(words)
    raw = bytearray(4 * n)
    for i, w in enumerate(words):
        raw[i] = w & 0xFF
        raw[n + i] = (w >> 8) & 0xFF
        raw[2 * n + i] = (w >> 16) & 0xFF
        raw[3 * n + i] = (w >> 24) & 0xFF
    # Valid RFC 8878 Zstd frame: magic (4B) + FHD (0x20: single-segment, 1B FCS) + FCS (1B) + raw block header (3B) + payload
    assert len(raw) < 256
    zstd_frame = (
        struct.pack("<I", 0xFD2FB528)
        + bytes([0x20, len(raw)])
        + struct.pack("<I", (len(raw) << 3) | 1)[:3]
        + bytes(raw)
    )
    return struct.pack("<II", 8 + len(zstd_frame), 1) + zstd_frame


def test_dda_decoy_seed_varies_decoys_and_scopes_partitions_and_places_nlililk() -> None:
    """DDA decoy_seed perturbs decoys deterministically, refuses mismatched _DigestPartitions, and places NLILILK."""
    names = ["P1", "P2", "P3"]
    seqs = [
        "MNLILILKACDEFGHIKLMNPQRSTVWYK",
        "MVLSPADKTNVKAAWGKVGAHAGEYGAEALER",
        "MGLSDGEWQLVLNVWGKVEADIPGHGQEVLIR",
    ]
    db0 = ext.build_digest_db(names, seqs, 7, 35, 0, 3, False, False, False, 0, True, True, 2, [], [], 0, 0, 1, False, decoy_seed=0)
    db0_b = ext.build_digest_db(names, seqs, 7, 35, 0, 3, False, False, False, 0, True, True, 1, [], [], 0, 0, 1, False, decoy_seed=0)
    db1 = ext.build_digest_db(names, seqs, 7, 35, 0, 3, False, False, False, 0, True, True, 2, [], [], 0, 0, 1, False, decoy_seed=1)

    t0 = set(db0.get_target_peps_il(list(range(len(db0.get_target_peps_il(list(range(db0.n_pairs))))))))
    assert "NLLLLLK" in t0, "NLILILK must be placed cleanly with 3 distinct decoys under raised attempt bound"

    def _decoy_seqs(db):
        sidx, pid, dr, op, nm, nmc = db.peptidoform_summary()
        seqs_all = db.get_sequences(sidx.tolist())
        return sorted((int(p), int(r), s) for p, r, s in zip(pid.tolist(), dr.tolist(), seqs_all) if r > 0)

    assert _decoy_seqs(db0) == _decoy_seqs(db0_b)
    assert _decoy_seqs(db0) != _decoy_seqs(db1)

    parts = ext._DigestPartitions()
    _ = ext.build_digest_db(names, seqs, 7, 35, 0, 3, False, False, False, 0, True, True, 2, [], [], 0, 0, 2, False, _partitions=parts, decoy_seed=7)
    _ = ext.build_digest_db(names, seqs, 7, 35, 0, 3, False, False, False, 0, True, True, 2, [], [], 0, 1, 2, False, _partitions=parts, decoy_seed=7)
    with pytest.raises(ValueError, match="different input"):
        ext.build_digest_db(names, seqs, 7, 35, 0, 3, False, False, False, 0, True, True, 2, [], [], 0, 0, 2, False, _partitions=parts, decoy_seed=8)


def test_engine_co_isolated_marginal_subgroup_mk_caps_secondary_fdr() -> None:
    """engine._dda_spectrum_and_peptide_q prevents secondary chimeric PSMs and peptides from hitchhiking on primary hits."""
    rng = np.random.default_rng(1234)
    n_pri, n_sec = 500, 120
    n_pairs = n_pri + n_sec
    pid = np.repeat(np.arange(n_pairs, dtype=np.int64), 4)
    dr = np.tile(np.arange(4, dtype=np.int64), n_pairs)
    ist = dr == 0
    co = pid >= n_pri
    sc = np.zeros(pid.size, dtype=np.float64)
    sc[(~co) & ist] = rng.uniform(15.0, 20.0, size=n_pri)
    sc[(~co) & (~ist)] = rng.uniform(0.0, 2.0, size=3 * n_pri)
    # Secondary chimeric pairs are pure null (T and D drawn identically in [6, 10])
    sc[co] = rng.uniform(6.0, 10.0, size=4 * n_sec)

    psms = pd.DataFrame({"score": sc, "is_target": ist, "pair_id": pid, "decoy_rank": dr, "co_isolated": co})
    sq, pq, _, _ = _dda_spectrum_and_peptide_q(psms, 3)

    assert int((co & ist & (sq <= 0.01)).sum()) == 0
    assert int(((~co) & ist & (sq <= 0.01)).sum()) == n_pri
    assert int((co & ist & (pq <= 0.01)).sum()) == 0
    assert int(((~co) & ist & (pq <= 0.01)).sum()) == n_pri


def test_single_pass_tsv_mobility_and_b1_y1_parity(tmp_path: Path) -> None:
    """Single-pass C++ mmap loader and Python fallback agree on mobility and drop b1/y1 single-residue ions."""
    tsv = tmp_path / "mob_lib.tsv"
    tsv_quoted = tmp_path / "mob_lib_quoted.tsv"
    rows = [
        "PrecursorMz\tPrecursorCharge\tNormalizedRetentionTime\tModifiedPeptideSequence\tStrippedPeptide\tProteinId\tProductMz\tLibraryIntensity\tFragmentType\tFragmentSeriesNumber\tFragmentCharge\tPrecursorIonMobility",
        "500.25\t2\t20.0\tACDEFGHK\tACDEFGHK\tP1\t147.1128\t900.0\ty\t1\t1\t0.85",
        "500.25\t2\t20.0\tACDEFGHK\tACDEFGHK\tP1\t284.1717\t1000.0\ty\t2\t1\t0.85",
        "500.25\t2\t20.0\tACDEFGHK\tACDEFGHK\tP1\t341.1932\t800.0\ty\t3\t1\t0.85",
        "500.25\t2\t20.0\tACDEFGHK\tACDEFGHK\tP1\t488.2616\t700.0\ty\t4\t1\t0.85",
        "500.25\t2\t20.0\tACDEFGHK\tACDEFGHK\tP1\t617.3042\t600.0\ty\t5\t1\t0.85",
        "610.30\t2\t40.0\tLNVWGKVR\tLNVWGKVR\tP2\t274.1874\t1000.0\ty\t2\t1\t",
        "610.30\t2\t40.0\tLNVWGKVR\tLNVWGKVR\tP2\t402.2823\t900.0\ty\t3\t1\t",
        "610.30\t2\t40.0\tLNVWGKVR\tLNVWGKVR\tP2\t459.3038\t800.0\ty\t4\t1\t",
        "610.30\t2\t40.0\tLNVWGKVR\tLNVWGKVR\tP2\t645.3831\t700.0\ty\t5\t1\t",
    ]
    tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    q_rows = ['"' + rows[0].replace("\t", '"\t"') + '"'] + rows[1:]
    tsv_quoted.write_text("\n".join(q_rows) + "\n", encoding="utf-8")

    lib_cpp = load_tsv_library(tsv, n_decoys_per_target=3, max_frags_per_prec=12, n_threads=2, decoy_seed=0)
    lib_py = load_tsv_library(tsv_quoted, n_decoys_per_target=3, max_frags_per_prec=12, n_threads=2, decoy_seed=0)

    assert lib_cpp.n_prec == lib_py.n_prec == 8
    assert lib_cpp.mobility is not None and lib_py.mobility is not None
    assert np.all(np.diff(lib_cpp.frag_offsets) == 4)
    assert np.all(np.diff(lib_py.frag_offsets) == 4)
    assert np.allclose(lib_cpp.mobility, lib_py.mobility, equal_nan=True)
    assert np.isfinite(lib_cpp.mobility[0]) and abs(float(lib_cpp.mobility[0]) - 0.85) < 1e-9
    assert np.isnan(lib_cpp.mobility[4])

    out_tsv = tmp_path / "rt_mob.tsv"
    write_tsv_library(lib_cpp, out_tsv)
    lib_rt = load_tsv_library(out_tsv, n_decoys_per_target=3, max_frags_per_prec=12, n_threads=2, decoy_seed=0)
    assert lib_rt.mobility is not None
    assert np.allclose(lib_cpp.mobility, lib_rt.mobility, equal_nan=True)


def test_own_library_reuse_across_runs_no_keyerror(tmp_path: Path) -> None:
    """Passing result.own_library from run 1 as library= to a different DIA run scores cleanly without KeyError."""
    from test_cupella import _write_synthetic_dia_mzml

    mz2 = tmp_path / "run2.mzML"
    spectra = []
    scan = 1
    for cyc in range(12):
        rt = 3.0 + cyc * 0.4
        spectra.append((scan, 1, rt, 0.0, 0.0, np.array([500.25, 610.30], dtype=np.float64), np.array([1000.0, 800.0], dtype=np.float32)))
        scan += 1
        spectra.append((scan, 2, rt + 0.05, 485.0, 515.0, np.array([284.17, 341.19, 488.26], dtype=np.float64), np.array([1000.0, 900.0, 800.0], dtype=np.float32)))
        scan += 1
    _write_synthetic_dia_mzml(mz2, spectra)

    tsv = tmp_path / "lib.tsv"
    tsv.write_text(
        "PrecursorMz\tPrecursorCharge\tNormalizedRetentionTime\tModifiedPeptideSequence\tStrippedPeptide\tProteinId\tProductMz\tLibraryIntensity\tFragmentType\tFragmentSeriesNumber\tFragmentCharge\n"
        "500.25\t2\t5.0\tACDEFGHK\tACDEFGHK\tP1\t284.17\t1000\ty\t2\t1\n"
        "500.25\t2\t5.0\tACDEFGHK\tACDEFGHK\tP1\t341.19\t900\ty\t3\t1\n"
        "500.25\t2\t5.0\tACDEFGHK\tACDEFGHK\tP1\t488.26\t800\ty\t4\t1\n",
        encoding="utf-8",
    )
    lib = load_tsv_library(tsv, n_decoys_per_target=3, max_frags_per_prec=12, n_threads=1)
    lib.direct = {("fake_other_run_fp",): None}  # type: ignore[assignment]
    res2 = cupella.search(mz2, library=lib, threads=1)
    assert res2.mode == "dia"
    assert len(res2.psms) >= 1


def test_tims_reader_bounds_and_edge_cases(tmp_path: Path) -> None:
    """tims_reader.hpp handles corrupt headers, bin==-1, bin>=2^20, signed overflow, zero-intensity, OOB frames, and empty spectra safely."""
    # 1. Oversized head[0] beyond file size -> RuntimeError, no 4 GiB allocation
    bad_bin = tmp_path / "bad.tdf_bin"
    bad_bin.write_bytes(np.array([0xFFFFFFF0, 1], dtype="<u4").tobytes())
    with pytest.raises(RuntimeError, match="bad timsTOF frame"):
        ext.tims_separations(str(bad_bin), [0], [10], [0], 8, 60)

    # 2. Out-of-bounds frame index & negative bins/apart -> clean exception, zero SIGSEGV
    with pytest.raises(IndexError):
        ext.tims_separations(str(bad_bin), [0], [10], [999999], 8, 60)
    with pytest.raises(ValueError):
        ext.tims_separations(str(bad_bin), [0], [10], [0], -1, 60)

    # 3. step == 0 (bin == -1) -> RuntimeError, zero heap-buffer-overflow
    f_neg = tmp_path / "neg_bin.tdf_bin"
    f_neg.write_bytes(_pack_tims_uncompressed_zstd_frame([1, 0, 100, 6, 100]))
    with pytest.raises(RuntimeError, match="bad timsTOF frame"):
        ext.tims_centroids(str(f_neg), [0], [1], [0], 4.0, 1.0, 2.0)

    # 4. Signed 32-bit overflow -> RuntimeError, zero UBSan
    f_ovf = tmp_path / "ovf_bin.tdf_bin"
    f_ovf.write_bytes(_pack_tims_uncompressed_zstd_frame([1, 0x7FFFFFFF, 100, 10, 100]))
    with pytest.raises(RuntimeError, match="bad timsTOF frame"):
        ext.tims_centroids(str(f_ovf), [0], [1], [0], 4.0, 1.0, 2.0)

    # 5. bin >= 2^20 (1,048,580) + zero-intensity point -> adaptive radix sorts cleanly, zero NaN/SEGV/collision
    f_hi = tmp_path / "hi_bin.tdf_bin"
    # scan 0: bin=10 (sig=100), bin=1048580 (sig=200), bin=1048600 (sig=0 -> dropped, no NaN!)
    f_hi.write_bytes(_pack_tims_uncompressed_zstd_frame([1, 11, 100, 1048570, 200, 20, 0]))
    hist = ext.tims_separations(str(f_hi), [0], [1], [0], 8, 4)
    assert len(hist) == 9 * 5
    fr, bn, sc, sig, cnt = ext.tims_centroids(str(f_hi), [0], [1], [0], 4.0, 1.0, 2.0)
    assert np.all(np.isfinite(bn)) and np.all(np.isfinite(sc))
    assert len(bn) == 2
    assert abs(float(bn[0]) - 10.0) < 1e-6 and abs(float(bn[1]) - 1048580.0) < 1e-6

    # 6. Empty spectrum (0 pieces) in ext.read_tims -> succeeds cleanly without SIGSEGV
    scale = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    run = ext.read_tims(
        str(f_hi), [0], [1], [25.0], [25.0], scale, [1.2, 0.6],
        [], [], [], [],
        [1], [1.0], [0.0], [0.0], [0.0], [0],
        (4.0, 1.0), (1, 1), 0, 1,
    )
    assert run.n_spectra == 1


def test_mobility_model_single_protein_group_no_zero_division(tmp_path: Path) -> None:
    """MobilityModel.learn() handles >=50 anchors belonging to a single protein group without ZeroDivisionError."""
    rows = ["PrecursorMz\tPrecursorCharge\tNormalizedRetentionTime\tModifiedPeptideSequence\tStrippedPeptide\tProteinId\tProductMz\tLibraryIntensity\tFragmentType\tFragmentSeriesNumber\tFragmentCharge\tPrecursorIonMobility"]
    aas = "ACDEFGHKLMNPQRSTVWY"
    for i in range(60):
        seq = "A" + aas[i % len(aas)] + aas[(i * 3) % len(aas)] + aas[(i * 7) % len(aas)] + "DEFGK"
        mz = 450.0 + i * 2.5
        mob = 0.75 + 0.004 * i
        for fn, fmz in [(2, 260.1), (3, 370.2), (4, 480.3)]:
            rows.append(f"{mz:.4f}\t2\t{10.0 + i}\t{seq}\t{seq}\tSINGLE_PROT\t{fmz}\t1000\ty\t{fn}\t1\t{mob:.4f}")
    tsv = tmp_path / "single_grp.tsv"
    tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    lib = load_tsv_library(tsv, n_decoys_per_target=3, max_frags_per_prec=12, n_threads=1)
    tgt = np.flatnonzero(lib.decoy_rank == 0)
    seqs = [lib.pep_seq[i] for i in tgt]
    # All 60 entries belong to group 0 -> one CV fold has 0 training rows!
    model = MobilityModel(lib, seqs, np.zeros(len(tgt), dtype=np.int64), peak=0.01)
    seen = np.column_stack([np.linspace(0.75, 1.0, len(tgt)), np.full(len(tgt), 0.005), np.linspace(0.75, 1.0, len(tgt))])
    model.learn(tgt, seen)
    assert model.sigma.shape == (len(tgt),)
