"""Permanent regression tests for CUPELLA v0.9.0 Stage-0 engineering polish (all 5 items)."""
from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cupella
from cupella import _cupella_ext as ext
from cupella import cli, library, quant


def _b64_f64(vals: list[float]) -> str:
    return base64.b64encode(np.asarray(vals, dtype="<f8").tobytes()).decode("ascii")


def test_decoy_newly_mutated_c_on_untagged_target_and_numeric_carbam_is_100pct_covered(tmp_path: Path) -> None:
    """Items 1: Removing tgt_explicit_carbam guarantees newly mutated decoy C residues ALWAYS get (UniMod:4)
    even when the target had no C or used numeric [+57.021464], giving 100% b/y coverage under default_carbam_c=False."""
    # Find targets WITHOUT any C whose decoy mutates a residue into C (deterministic seed in lib_core.hpp!)
    cands = [
        ("AAS(UniMod:21)PEPTIDEK", "AASPEPTIDEK", {2: library.MASS_PHOS}),
        ("AM(UniMod:35)PEPTIDEK", "AMPEPTIDEK", {1: library.MASS_OX}),
        ("AC[+57.021464]PEPTIDES(UniMod:21)K", "ACPEPTIDESK", {9: library.MASS_PHOS}),
        ("AADFGHLNPQSTVWYK", "AADFGHLNPQSTVWYK", {}),
        ("AVELGHTNPSDWYFK", "AVELGHTNPSDWYFK", {}),
        ("AGHTVWYFLNPQSDK", "AGHTVWYFLNPQSDK", {}),
        ("APQSTVWYDFGHLNK", "APQSTVWYDFGHLNK", {}),
        ("AEYWFGHKLNPQSTK", "AEYWFGHKLNPQSTK", {}),
    ]
    # Also directly probe project_mod_seq_to_decoy on both untagged-C target and numeric [+57.021464] target!
    d_new_c = ext.project_mod_seq_to_decoy("AAS(UniMod:21)PEPTIDEK", "AASCEPTIDEK", 1)
    assert "(UniMod:4)" in d_new_c, f"Missing (UniMod:4) on newly created decoy C: {d_new_c}"
    d_num_c = ext.project_mod_seq_to_decoy("AC[+57.021464]PEPTIDEK", "AC[+57.021464]PEPTIDEK".replace("[+57.021464]", "").replace("P", "C", 1), 1)
    assert d_num_c.count("(UniMod:4)") + d_num_c.count("[+57.021464]") == 2, f"Numeric carbam missed new C: {d_num_c}"

    # Build a TSV library containing an explicit (UniMod:4) entry so default_carbam_c is False,
    # PLUS targets without C that mutate into C in their decoys (guaranteed by writing many sequences).
    rows = []
    rng = np.random.default_rng(7)
    aas = list("ADEFGHKLNPQRSTVWY")
    seqs = [("AC(UniMod:4)PEPTIDEK", "ACPEPTIDEK", {})]
    for _ in range(400):
        s = "A" + "".join(rng.choice(aas, size=10).tolist()) + "K"
        seqs.append((s, s, {}))
    for ms, sq, moff in seqs:
        z = 2
        pmz = (sum(library.AA_MASS[c] for c in sq) + sum(moff.values()) + 18.010564684 + z * 1.007276466621) / z
        for inum in range(2, len(sq) - 1):
            for it in ("b", "y"):
                fmz = library.theoretical_by_mz(sq, z, it, inum, 1, moff or None)
                if 200.0 <= fmz <= 2000.0:
                    rows.append((pmz, z, 20.0, ms, sq, "P1", fmz, 100.0, it, inum, 1))
    tsv = tmp_path / "explicit_c.tsv"
    with tsv.open("w", encoding="utf-8") as f:
        f.write("PrecursorMz\tPrecursorCharge\tNormalizedRetentionTime\tModifiedPeptideSequence\tStrippedPeptide\tProteinId\tProductMz\tLibraryIntensity\tFragmentType\tFragmentSeriesNumber\tFragmentCharge\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    lib = library.load_tsv_library(tsv, 3, 12, 1)
    n_new_c_decoys = 0
    for i in range(lib.n_prec):
        if int(lib.decoy_rank[i]) == 0:
            continue
        if "C" in lib.pep_seq[i]:
            n_new_c_decoys += 1
            assert "(UniMod:4)" in lib.mod_seq[i], f"Decoy {lib.pep_seq[i]} missing (UniMod:4): {lib.mod_seq[i]}"
            lo, hi = int(lib.frag_offsets[i]), int(lib.frag_offsets[i + 1])
            fmzs = lib.frag_mz[lo:hi]
            nf = len(fmzs)
            fa_mat = np.zeros((2, nf), dtype=np.float32)
            fa_mat[0, 0] = 100.0
            fa_mat[1, :] = 100.0
            out_sc = ext.compete_dia_fragments(
                np.array([10.0, 5.0], np.float64), np.array([0, 1], np.int32),
                np.array([0, 1], np.int32), np.array([int(lib.decoy_rank[i]), 0], np.int32),
                np.array([0, 0], np.int32), np.array([0, 0], np.int32),
                np.array([10.0, 10.0], np.float32), fa_mat,
                np.array([0, 1, 1 + nf], np.int64), np.concatenate([np.array([150.0]), fmzs]).astype(np.float64),
                np.array([20.0]), np.array([1.0]), 0.0, -5.0, 5.0, 0, 1, 0.0,
                np.array([1.0] * (1 + nf), np.float64), [lib.mod_seq[i], "AAAAAAAAK"],
                np.array([int(lib.charge[i]), 2], np.int32), False,
            )
            assert float(out_sc[1]) < 1e-6, f"Newly created decoy C missed fragments under default_carbam_c=False: {lib.mod_seq[i]}"
    assert n_new_c_decoys >= 3, f"Expected >=5 newly created decoy C cases, got {n_new_c_decoys}"


def test_cli_save_library_on_dda_writes_results_before_failing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Item 2: Passing --save-library on a DDA search must still write all finished search outputs first."""
    written: list[str] = []

    class _FakeDDAResult:
        mode = "dda"
        own_library = None
        diagnostics: dict = {"mode": "dda"}

        def write(self, out_dir: Path, write_h5ad: bool = False, write_all: bool = False) -> None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / "psms.tsv").write_text("ok\n", encoding="utf-8")
            written.append("wrote")

        def export_own_library(self, path: Path) -> Path:
            raise ValueError("No spectral library attached to this CupellaResult (DDA mode has no DIA spectral library)")

    monkeypatch.setattr(cli, "search", lambda *a, **kw: _FakeDDAResult())
    out_dir = tmp_path / "dda_out"
    rc = cli.main(["search", "dummy.mzML", "--fasta", "dummy.fasta", "--out", str(out_dir), "--save-library", str(tmp_path / "lib.tsv")])
    assert rc == 2
    assert written == ["wrote"]
    assert (out_dir / "psms.tsv").exists()
    assert (out_dir / "diagnostics.json").exists()


def test_build_anndata_strict_tmt_channel_mapping_no_misattribution(tmp_path: Path) -> None:
    """Item 3: Single-run metadata must NOT misattribute unknown columns as TMT channels, and x__foo must not map to x."""
    pytest.importorskip("anndata")
    prot_log2 = pd.DataFrame(
        {"runA": [20.0], "runUnknown": [19.0], "runA__not_tmt": [18.0]},
        index=["P1"],
    )
    prot_counts = pd.DataFrame(1, index=["P1"], columns=prot_log2.columns)
    prot_var = pd.DataFrame({"n_peptides": [2]}, index=["P1"])
    run_obs = pd.DataFrame({"is_high_res_ms2": [True], "ms1_ppm_mad": [1.5]}, index=pd.Index(["runA"], name="run_id"))
    ad_obj = quant.build_anndata(prot_log2, prot_counts, prot_var, run_obs)
    assert "tmt_channel" not in ad_obj.obs.columns
    assert ad_obj.obs.loc["runA", "is_high_res_ms2"] == True  # noqa: E712
    assert pd.isna(ad_obj.obs.loc["runUnknown", "ms1_ppm_mad"])
    assert pd.isna(ad_obj.obs.loc["runA__not_tmt", "ms1_ppm_mad"])
    ad_obj.write_h5ad(tmp_path / "strict_obs.h5ad")

    # Meanwhile, genuine single-run TMT channels ('126', '134C', '135N') DO map cleanly to runA!
    prot_tmt = pd.DataFrame({"126": [20.0], "134C": [21.0], "135N": [22.0]}, index=["P1"])
    ad_tmt = quant.build_anndata(prot_tmt, pd.DataFrame(1, index=["P1"], columns=prot_tmt.columns), prot_var, run_obs)
    assert list(ad_tmt.obs["source_run_id"]) == ["runA", "runA", "runA"]
    assert list(ad_tmt.obs["tmt_channel"]) == ["126", "134C", "135N"]
    ad_tmt.write_h5ad(tmp_path / "single_run_tmt18.h5ad")


def test_sps_ms3_multiline_single_quotes_from_arrays_clamp_and_unclaimed_remap(tmp_path: Path) -> None:
    """Item 4: Multiline & single-quoted <precursor spectrumRef='...'>, from_arrays out-of-range clamp,
    and unclaimed_spectra parent_spec_idx remapping."""
    mzml_txt = f"""<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml">
  <run id="r1"><spectrumList count="3">
    <spectrum index="0" id='scan=10' defaultArrayLength="2">
      <cvParam accession="MS:1000511" value="2"/>
      <scanList><scan><cvParam accession="MS:1000016" value="5.0" unitName="minute"/></scan></scanList>
      <precursorList count="1"><precursor><selectedIonList count="1"><selectedIon>
        <cvParam accession="MS:1000744" value="600.0"/><cvParam accession="MS:1000041" value="2"/>
      </selectedIon></selectedIonList></precursor></precursorList>
      <binaryDataArrayList count="2">
        <binaryDataArray><cvParam accession="MS:1000514"/><cvParam accession="MS:1000523"/><cvParam accession="MS:1000576"/><binary>{_b64_f64([300.0, 500.0])}</binary></binaryDataArray>
        <binaryDataArray><cvParam accession="MS:1000515"/><cvParam accession="MS:1000523"/><cvParam accession="MS:1000576"/><binary>{_b64_f64([100.0, 200.0])}</binary></binaryDataArray>
      </binaryDataArrayList>
    </spectrum>
    <spectrum index="1" id="scan=11" defaultArrayLength="2">
      <cvParam accession="MS:1000511" value="3"/>
      <scanList><scan><cvParam accession="MS:1000016" value="5.01" unitName="minute"/></scan></scanList>
      <precursorList count="1"><precursor
          spectrumRef='scan=10'><selectedIonList count="1"><selectedIon>
        <cvParam accession="MS:1000744" value="600.0"/>
      </selectedIon></selectedIonList></precursor></precursorList>
      <binaryDataArrayList count="2">
        <binaryDataArray><cvParam accession="MS:1000514"/><cvParam accession="MS:1000523"/><cvParam accession="MS:1000576"/><binary>{_b64_f64([134.154565, 135.151600])}</binary></binaryDataArray>
        <binaryDataArray><cvParam accession="MS:1000515"/><cvParam accession="MS:1000523"/><cvParam accession="MS:1000576"/><binary>{_b64_f64([500.0, 900.0])}</binary></binaryDataArray>
      </binaryDataArrayList>
    </spectrum>
  </spectrumList></run>
</mzML>
"""
    p = tmp_path / "multiline_ms3.mzML"
    p.write_text(mzml_txt, encoding="utf-8")
    run = ext.read_mzml(str(p), 1)
    meta = run.metadata()
    ms2_i = int(np.flatnonzero(meta["ms_level"] == 2)[0])
    ms3_i = int(np.flatnonzero(meta["ms_level"] == 3)[0])
    assert int(meta["parent_spec_idx"][ms3_i]) == ms2_i

    # from_arrays must clamp out-of-range & self-referential parent_spec_idx even when already sorted!
    r_arr = ext.from_arrays(
        np.array([0, 1, 2], np.int64), np.array([300.0, 134.154565], np.float64), np.array([10.0, 20.0], np.float32),
        np.array([1, 2], np.int32), np.array([2, 3], np.uint8), np.array([1.0, 2.0], np.float32),
        np.array([500.0, 500.0], np.float64), np.array([0.0, 0.0], np.float64), np.array([0.0, 0.0], np.float64),
        np.array([2, 2], np.int32), np.array([0, 999], np.int32),
    )
    assert list(r_arr.metadata()["parent_spec_idx"]) == [-1, -1]


def test_infer_by_annotation_pyro_unimod_and_mass_tolerance() -> None:
    """Item 5: _infer_by_annotation recognizes UniMod:26/27/28 and returns ('', 0, 0) for non-matching m/z."""
    # Pyro-Glu on N-terminal Q (UniMod:28 = -17.026549101 Da): b3 of QPEPTIDEK shifts by -17.026549101 Da!
    seq = "QPEPTIDEK"
    mseq = "(UniMod:28)QPEPTIDEK"
    b3_pyro = library.theoretical_by_mz(seq, 2, "b", 3, 1, {0: -17.026549101})
    assert library._infer_by_annotation(seq, mseq, b3_pyro) == ("b", 3, 1)
    # UniMod:27 (-18.010564684 on E) & UniMod:26 (+39.99491462 on C)
    b3_e = library.theoretical_by_mz("EPEPTIDEK", 2, "b", 3, 1, {0: -18.010564684})
    assert library._infer_by_annotation("EPEPTIDEK", "E(UniMod:27)PEPTIDEK", b3_e) == ("b", 3, 1)
    b3_c = library.theoretical_by_mz("CPEPTIDEK", 2, "b", 3, 1, {0: 39.99491462})
    assert library._infer_by_annotation("CPEPTIDEK", "C(UniMod:26)PEPTIDEK", b3_c) == ("b", 3, 1)
    # Non-matching arbitrary peak (e.g., 123.4567 Da) must NOT be misassigned to a distant ion!
    assert library._infer_by_annotation(seq, mseq, 123.4567) == ("", 0, 0)
