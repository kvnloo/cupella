"""Unified zero-tuning proteomics engine (DDA, DIA, PTM localization, MaxLFQ quant)."""

from __future__ import annotations
import math
import re

import hashlib
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression

from . import _cupella_ext as ext
from .calibration import (
    MassCalibration,
    calibrate_dda_mass,
    detect_acquisition_mode,
    detect_ms2_resolution,
    MonotoneRTModel,
    OofRtModel,
    fit_monotone_rt,
    fit_rt_model,
    robust_mad,
)
from .fdr import (
    _decoy_share,
    _enough_to_calibrate,
    PROTEIN_COLUMNS,
    assign_group_folds,
    collapse_and_fdr,
    marginal_subgroup_mk_qvalues,
    stratified_collapse_and_fdr,
    stratified_mk_qvalues,
    subgroup_calibrated_collapse_and_fdr,
    group_cv_rescore,
    infer_protein_groups,
    match_error,
    multi_knockoff_qvalues,
    sequence_cv_group_ids,
    spectrum_level_mk_qvalues as _spectrum_level_mk_qvalues,
)
from .prior import MatchOdds, SearchSpace
from .mixture import (
    AGREEMENT_COLUMNS,
    confident_matches,
    drop_repeats,
    evidence_matrix,
    fit_models,
    fit_spectrum_models,
    match_table,
    mod_kind,
    model_folds,
)
from .library import SpectralLibrary, build_insilico_library, load_tsv_library, read_fasta, write_tsv_library
from .isobaric import neighbour_matrices, quantify_labels, read_impurities, read_signals
from .mobility import Cells, MobilityModel, at_home, mobility_index, one_list_per_entry, sliced, whole_pairs
from .tims import is_tims, read_tims
from .own_library import already_met, calibrate_direct, complete_groups, elution_width, form_keys, form_signatures, join_libraries, look_again_at_modified, mixture_calibration, no_matches, own_ion_columns, peptidoform_strata, predicted_library, signature_strata
from .ptm import (
    PHOSPHATE,
    elution_groups,
    finalize_phospho_localization,
    has_phospho_mod,
    learn_sites,
    parse_mod_seq_phospho,
    peptide_forms,
    place_phosphates,
    sulfate_share,
)
from .quant import (
    build_anndata,
    delayed_normalize_runs,
    interference_weighted_precursor_quant,
    maxlfq_rollup,
)

# Fixed dimensionless knockoff multiplicity m=3 (1 target vs 3 paired decoys; see METHOD.md constant audit)
_N_DECOYS_PER_TARGET = 3
_MASS_PROTON = 1.007276466621
_QUERY_BLOCK = 65_536
# Evidence of the rescoring model that is not reported
_WORKING_COLUMNS = ("unclaimed_share", *AGREEMENT_COLUMNS[1:])


@dataclass
class CupellaResult:
    mode: str
    psms: pd.DataFrame
    peptides: pd.DataFrame
    proteins: pd.DataFrame
    ptm_sites: pd.DataFrame
    protein_matrix: pd.DataFrame
    precursor_counts: pd.DataFrame
    run_metadata: pd.DataFrame
    diagnostics: dict[str, Any] = field(default_factory=dict)
    own_library: SpectralLibrary | None = field(default=None, repr=False)
    protein_errors: pd.DataFrame | None = None      # standard errors of `protein_matrix` (isobaric labels)

    def export_own_library(self, tsv_path: str | Path) -> Path:
        """Export the self-trained library-free DIA SpectralLibrary to a reusable TSV file."""
        if self.own_library is None:
            raise ValueError("No self-trained DIA library is attached to this CupellaResult")
        return write_tsv_library(self.own_library, tsv_path)

    def to_anndata(self) -> Any:
        if self.proteins.empty or "is_target" not in self.proteins.columns:
            prot_var = pd.DataFrame(index=pd.Index([], name="protein_group"))
        else:
            prot_var = self.proteins[self.proteins["is_target"]].drop_duplicates("protein_group").set_index("protein_group")
        adata = build_anndata(self.protein_matrix, self.precursor_counts, prot_var, self.run_metadata)
        if self.protein_errors is not None:
            adata.layers["log2_error"] = self.protein_errors.T.to_numpy(dtype=np.float32)
        return adata

    def write(
        self,
        output_dir: str | Path,
        write_h5ad: bool = False,
        *,
        max_q: float | None = None,
        write_all: bool = False,
    ) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        if write_all or (max_q is not None and float(max_q) >= 1.0):
            eff_max_q = 1.0
            psms_out = self.psms
            peps_out = self.peptides
        else:
            fdr_tgt = float(self.diagnostics.get("fdr_target", 0.01))
            eff_max_q = float(max_q) if max_q is not None else max(fdr_tgt, 0.05)
            q_col = "precursor_q" if (self.mode == "dia" and "precursor_q" in self.psms.columns) else "spectrum_q"
            if not self.psms.empty and q_col in self.psms.columns:
                qv = pd.to_numeric(self.psms[q_col], errors="coerce")
                keep_m = qv <= eff_max_q
                if self.mode == "dia" and "run_precursor_q" in self.psms.columns:
                    rqv = pd.to_numeric(self.psms["run_precursor_q"], errors="coerce")
                    keep_m = keep_m | (rqv <= eff_max_q)
                psms_out = self.psms[keep_m]
            else:
                psms_out = self.psms
            if not self.peptides.empty and "peptide_q" in self.peptides.columns:
                pqv = pd.to_numeric(self.peptides["peptide_q"], errors="coerce")
                peps_out = self.peptides[pqv <= eff_max_q]
            else:
                peps_out = self.peptides
        self.diagnostics["output_max_q"] = float(eff_max_q)
        self.diagnostics["n_psms_total"] = int(len(self.psms))
        self.diagnostics["n_psms_written"] = int(len(psms_out))
        self.diagnostics["n_peptides_total"] = int(len(self.peptides))
        self.diagnostics["n_peptides_written"] = int(len(peps_out))
        for name, df in (
            ("psms.tsv", psms_out),
            ("peptides.tsv", peps_out),
            ("proteins.tsv", self.proteins),
            ("ptm_sites.tsv", self.ptm_sites),
            ("protein_matrix.tsv", self.protein_matrix.reset_index()),
            *([] if self.protein_errors is None else [("protein_errors.tsv", self.protein_errors.reset_index())]),
            ("run_metadata.tsv", self.run_metadata.reset_index()),
        ):
            _atomic_write_tsv(out / name, df)
        if write_h5ad:
            _atomic_write_h5ad(out / "protein_matrix.h5ad", self.to_anndata())


def _atomic_write_h5ad(path: Path, adata: Any) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        adata.write_h5ad(tmp_name)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _single_print_boundary() -> float:
    """Read the float32 scientific-notation switch from the installed NumPy.

    Legacy printers can change the digits too. In those modes let NumPy
    render each page exactly as it would render the complete column.
    """
    if not ext.tsv_single or np.get_printoptions().get("legacy"):
        return 0.
    single = np.finfo(np.float32)
    edge = np.array([1.e-4, 1.e-3], dtype=np.float32).astype(str)
    if edge.tolist() != ["1e-04", "0.001"]:
        return 0.
    powers = 10. ** np.arange(int(np.log10(float(single.max))) + 1)
    printed = powers.astype(np.float32).astype(str)
    return next((float(x) for x, text in zip(powers, printed) if "e" in text), 0.)


def _tsv_columns(df: pd.DataFrame, *, single: bool = False) -> list[Any] | None:
    """Columns of `df` as the compiled writer takes them, or None if a column needs the general writer."""
    out: list[Any] = []
    for _, c in df.items():
        if isinstance(c.dtype, np.dtype) and (c.dtype.kind in "iub" or c.dtype == np.float64 or (single and c.dtype == np.float32)):
            out.append(c.to_numpy())
        elif isinstance(c.dtype, np.dtype) and c.dtype.kind == "f":
            v = c.to_numpy()
            out.append(np.where(np.isnan(v), "", v.astype(str)).tolist())
        elif pd.api.types.is_string_dtype(c.dtype) or c.dtype == object:
            v = c.tolist()
            if not all(type(x) is str for x in v):
                return None
            out.append(v)
        else:
            return None
    return out


def _atomic_write_tsv(path: Path, df: pd.DataFrame, n_threads: int = 0) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            names = [str(c) for c in df.columns]
            page = ext.tsv_page_rows(n_threads)
            upper = _single_print_boundary() if any(isinstance(t, np.dtype) and t == np.float32 for t in df.dtypes) else 0.
            # Limit both the Python conversions and the native scratch to
            # one page. No header or raw pointer is retained between pages.
            formatted = len(df) > 0
            for first in range(0, len(df), page):
                block = df if len(df) <= page else df.iloc[first:first + page]
                columns = _tsv_columns(block, single=bool(upper))
                if columns is None or not ext.write_tsv(f.fileno(), names, columns, len(block), n_threads, first == 0, upper):
                    formatted = False
                    break
                del columns
            if not formatted:
                # A late page can need CSV quoting. Restart on the same
                # private file; never publish a prefix of a mixed format.
                f.seek(0)
                f.truncate()
                df.to_csv(f, sep="\t", index=False, lineterminator="\n")
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _load_run(path: Path, n_threads: int) -> Any:
    if is_tims(path):
        return read_tims(ext, path, n_threads)
    if not path.is_file():
        raise FileNotFoundError(f"Spectra file not found: {path}")
    low = path.name.lower()
    if low.endswith(".mzml"):
        return ext.read_mzml(str(path), n_threads)
    if low.endswith(".mgf"):
        return ext.read_mgf(str(path))
    raise ValueError(f"Unsupported spectra format (expected .mzML, .mgf or a timsTOF .d folder): {path.name}")


def _run_content_fingerprint(run: Any, meta: dict[str, Any]) -> tuple[tuple[Any, ...], int]:
    """Compute a deterministic, filename-independent fingerprint of a loaded MS run."""
    n_spec = int(run.n_spectra)
    n_peaks = int(meta["n_peaks"])
    ms_level = np.asarray(meta["ms_level"])
    n_ms1 = int((ms_level == 1).sum())
    ms2_idx = np.flatnonzero(ms_level == 2)
    n_ms2 = int(ms2_idx.size)
    rts = np.asarray(meta["rt_min"], dtype=np.float64)
    pmz = np.asarray(meta["precursor_mz"], dtype=np.float64)
    isol = np.asarray(meta["iso_lower"], dtype=np.float64)
    sum_rt = round(float(np.sum(rts[np.isfinite(rts)])), 6)
    sum_pmz = round(float(np.sum(pmz[np.isfinite(pmz)])), 6)
    sum_isol = round(float(np.sum(isol[np.isfinite(isol)])), 6)
    sample_stats: list[tuple[int, float, float]] = []
    if ms2_idx.size > 0:
        picks = [int(ms2_idx[0])]
        if ms2_idx.size > 2:
            picks.append(int(ms2_idx[ms2_idx.size // 2]))
        if ms2_idx.size > 1:
            picks.append(int(ms2_idx[-1]))
        for si in picks:
            smz, sint = run.spectrum_peaks(si)
            sample_stats.append((
                int(smz.size),
                round(float(np.sum(smz, dtype=np.float64)), 6),
                round(float(np.sum(sint, dtype=np.float64)), 6),
            ))
    elif n_spec > 0:
        smz, sint = run.spectrum_peaks(0)
        sample_stats.append((
            int(smz.size),
            round(float(np.sum(smz, dtype=np.float64)), 6),
            round(float(np.sum(sint, dtype=np.float64)), 6),
        ))
    fp: tuple[Any, ...] = (n_spec, n_peaks, n_ms1, n_ms2, sum_rt, sum_pmz, sum_isol, tuple(sample_stats))
    h64 = int.from_bytes(hashlib.blake2b(repr(fp).encode("utf-8"), digest_size=8).digest(), "little")
    return fp, h64


def _splitmix64_u64(x: np.ndarray) -> np.ndarray:
    """Vectorized 64-bit SplitMix64 mixing function (exact wrap-around unsigned arithmetic)."""
    with np.errstate(over="ignore"):
        z = x.astype(np.uint64, copy=False) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def _hash_subsample(
    indices: np.ndarray,
    pair_id: np.ndarray,
    decoy_rank: np.ndarray,
    run_idx: np.ndarray,
    run_fp_hashes: np.ndarray,
    cap: int,
    salt: int,
) -> np.ndarray:
    """Deterministic, order-independent SplitMix64-hashed thinning keyed on (pair_id, decoy_rank, run_fp)."""
    n = indices.size
    if n <= cap:
        return indices
    with np.errstate(over="ignore"):
        key = (
            pair_id[indices].astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
            ^ (decoy_rank[indices].astype(np.uint64) * np.uint64(0xBF58476D1CE4E5B9))
            ^ run_fp_hashes[run_idx[indices]]
            ^ np.uint64(salt)
        )
    h = _splitmix64_u64(key)
    thr = np.uint64(min((1 << 64) - 1, int((float(cap) / float(n)) * float(1 << 64))))
    sel = indices[h < thr]
    if sel.size < min(128, cap):
        return indices[np.sort(np.argsort(h, kind="mergesort")[:cap])]
    return sel


def _dia_isomer_groups(library: SpectralLibrary) -> np.ndarray:
    """Lexicographic rank of the target's (sequence, charge, rounded mass) for each library row."""
    n = library.n_prec
    if not n:
        return np.empty(0, dtype=np.int32)
    # A pair is represented by its last target. With a targetless pair each row retains
    # its own key. Factorize the keys only for representatives, not all their decoys.
    pair, labels = pd.factorize(library.pair_id)
    target = np.full(labels.size, -1, dtype=np.int64)
    t = np.flatnonzero(library.decoy_rank == 0)
    np.maximum.at(target, pair[t], t)
    rep = target[pair]
    del pair, target, labels, t
    missing = np.flatnonzero(rep < 0)
    rep[missing] = missing
    use = np.flatnonzero(rep == np.arange(n))
    letters = np.asarray(library.pep_seq, dtype=object)[use]
    seq = pd.factorize(letters, sort=True)[0]
    charge = library.charge[use]
    mz = np.rint(np.asarray(library.precursor_mz[use], dtype=np.float64) * 100.0)
    if not np.all(np.isfinite(mz)):
        raise ValueError("nonfinite isomer mass")
    order = np.lexsort((mz, charge, seq))
    left, right = order[:-1], order[1:]
    change = (seq[right] != seq[left]) | (charge[right] != charge[left]) | (mz[right] != mz[left])
    out = np.empty(n, dtype=np.int32)
    out[use[order]] = np.cumsum(np.r_[False, change], dtype=np.int32)
    return out[rep]


def _compete_dia_fragments(
    scores: np.ndarray,
    prec_idx: np.ndarray,
    pair_id: np.ndarray,
    decoy_rank: np.ndarray,
    run_idx: np.ndarray,
    rt_apex: np.ndarray,
    frag_areas: np.ndarray,
    library: SpectralLibrary,
    run_ms2_tol_ppm: list[float],
    run_rt_tol_min: list[float],
    run_strip_lo: list[np.ndarray],
    n_threads: int = 1,
    strip: np.ndarray | None = None,
    mobility: np.ndarray | None = None,
    run_mobility_tol: list[float] | None = None,
) -> np.ndarray:
    """Strictly T/D-blind greedy fragment-level peak competition per (run, isolation strip).

    Visits candidate peaks descending by score (down to median + 1.5 * MAD) inside each
    independent (run, strip) bucket and claims each unclaimed observed fragment
    (m/z +/- ms2_tol_ppm, RT +/- rt_tol_min) for surviving peaks from distinct pair_ids.
    Each peak's excess score above the null median scales continuously by
    1 - (1 - u)^2 = u * (2 - u), where u in [0, 1] is the unclaimed share of its
    library spectral-cosine inner product sum_k sqrt(area_k * p_lib,k), eliminating
    the discrete min_unclaimed cutoff.
    """
    n = scores.size
    if n < 2:
        return scores
    # Estimate null location & scale strictly from decoy winners (falling back to all winners only if no decoys exist)
    # so narrow-window enriched libraries where most winners are real peptides never disable fragment competition.
    dec_sc = scores[decoy_rank > 0]
    ref_sc = dec_sc if dec_sc.size > 0 else scores
    med = float(np.median(ref_sc))
    mad = max(1e-3, 1.4826 * float(np.median(np.abs(ref_sc - med))))
    sc_cut = med + 1.5 * mad if ref_sc.size >= 50 else -np.inf
    if not np.any(scores >= sc_cut):
        return scores
    floor_sc = float(np.min(scores))
    max_sc = float(np.max(scores))
    strip_of = np.full(n, -1, dtype=np.int32)
    pmz_lib = library.precursor_mz
    for ri, s_lo in enumerate(run_strip_lo):
        if s_lo.size == 0:
            continue
        mr = (run_idx == ri) if len(run_strip_lo) > 1 else slice(None)
        p_sub = prec_idx[mr]
        if p_sub.size > 0:
            strip_of[mr] = (np.searchsorted(s_lo, pmz_lib[p_sub], side="right") - 1).astype(np.int32)
    if strip is not None:
        strip_of = np.where(strip >= 0, strip, strip_of).astype(np.int32)
    # Infer whether bare 'C' in library.mod_seq carries implicit fixed Carbamidomethyl (+57.0215 Da) directly
    # from the first unmodified C-containing entry's precursor m/z (zero hardcoded library assumptions).
    _default_carbam_c = False
    _aa_m = {
        "G": 57.021463735, "A": 71.037113805, "S": 87.032028435, "P": 97.052763875,
        "V": 99.068413945, "T": 101.047678505, "C": 103.009184505, "I": 113.084064015,
        "L": 113.084064015, "N": 114.042927470, "D": 115.026943065, "Q": 128.058577540,
        "K": 128.094963050, "E": 129.042593135, "M": 131.040484645, "H": 137.058911875,
        "F": 147.068413945, "R": 156.101111050, "Y": 163.063328575, "W": 186.079312980,
    }
    for _li, _ms in enumerate(library.mod_seq):
        if "C" in _ms and "(" not in _ms and "[" not in _ms and not _ms.startswith("DECOY_"):
            if all(ch in _aa_m for ch in _ms):
                _z = int(library.charge[_li])
                if _z >= 1:
                    _bare_mz = (sum(_aa_m[ch] for ch in _ms) + 18.010564684 + _z * 1.007276466621) / _z
                    _cb_mz = _bare_mz + (_ms.count("C") * 57.021463735) / _z
                    _obs_mz = float(pmz_lib[_li])
                    _default_carbam_c = abs(_obs_mz - _cb_mz) < abs(_obs_mz - _bare_mz)
                    break
    # Positional PTM isomers share identical exact (unmodified sequence, charge, precursor m/z)
    # with Delta_m == 0 and are resolved downstream at PTM site localization. Do NOT collapse I/L:
    # I<->L variants are distinct genetic sequences (e.g. foreign orthologs) and must still compete!
    # Targets and paired decoys inherit their target's exact sorted key (row-order invariant, T/D-exchangeable).
    _comp_gid = getattr(library, "_comp_isomer_gid", None)
    if _comp_gid is None:
        _comp_gid = _dia_isomer_groups(library)
        library._comp_isomer_gid = _comp_gid
    comp_group_id = _comp_gid[prec_idx]
    return np.asarray(
        ext.compete_dia_fragments(
            np.ascontiguousarray(scores, dtype=np.float64),
            np.ascontiguousarray(prec_idx, dtype=np.int32),
            np.ascontiguousarray(comp_group_id, dtype=np.int32),
            np.ascontiguousarray(decoy_rank, dtype=np.int32),
            np.ascontiguousarray(run_idx, dtype=np.int32),
            strip_of,
            np.ascontiguousarray(rt_apex, dtype=np.float32),
            np.ascontiguousarray(frag_areas, dtype=np.float32 if frag_areas.dtype == np.float32 else np.float64),
            np.ascontiguousarray(library.frag_offsets, dtype=np.int64),
            np.ascontiguousarray(library.frag_mz, dtype=np.float64),
            np.asarray(run_ms2_tol_ppm, dtype=np.float64),
            np.asarray(run_rt_tol_min, dtype=np.float64),
            float(sc_cut), float(floor_sc), float(max_sc), 0, int(max(1, n_threads)), float(med),
            np.ascontiguousarray(library.frag_int),
            library.mod_seq,
            np.ascontiguousarray(library.charge, dtype=np.int32),
            bool(_default_carbam_c),
            *((None, None) if mobility is None or run_mobility_tol is None else (np.ascontiguousarray(mobility, dtype=np.float32), np.asarray(run_mobility_tol, dtype=np.float64))),
        ),
        dtype=np.float64,
    )


def _tail_align_multirun_scores(
    scores: np.ndarray,
    is_target: np.ndarray,
    pair_id: np.ndarray,
    run_idx: np.ndarray,
    n_runs: int,
) -> np.ndarray:
    """Align per-run decoy right tails via 3-fold pair_id-cross-fit empirical decoy survival.

    When n_runs <= 1, returns scores unchanged. Across multiple runs, per-run nonlinear scores
    can exhibit different right-tail decoy scales (e.g. a sparser run having heavier extreme
    decoys), allowing one run to dominate global max_r(score_r). Mapping each run to
    -log((1 + #{D_r >= s}) / (1 + N_{D,r})) fitted strictly out-of-fold across K = 3
    pair_id-disjoint folds aligns all runs on a common tail-probability scale while preserving
    finite-sample null-pair exchangeability.
    """
    if n_runs <= 1 or scores.size == 0:
        return scores
    out = np.empty(scores.size, dtype=np.float64)
    folds = (((pair_id.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)) % np.uint64(3)).astype(np.int32)
    for ri in range(n_runs):
        idx_r = np.flatnonzero(run_idx == ri)
        if idx_r.size == 0:
            continue
        sc_r = scores[idx_r]
        dec_r = ~is_target[idx_r]
        f_r = folds[idx_r]
        n_dec_r = int(dec_r.sum())
        if n_dec_r == 0:
            out[idx_r] = 0.0
            continue
        if n_dec_r < 30:
            pid_r = pair_id[idx_r]
            ds_s = np.sort(sc_r[dec_r])
            n_ge_all = ds_s.size - np.searchsorted(ds_s, sc_r, side="left")
            n_dec_own = np.zeros(idx_r.size, dtype=np.int64)
            n_ge_own = np.zeros(idx_r.size, dtype=np.int64)
            for _dp, _dv in zip(pid_r[dec_r], sc_r[dec_r]):
                _sp = pid_r == _dp
                n_dec_own += _sp
                n_ge_own += _sp & (_dv >= sc_r)
            n_dec_oth = ds_s.size - n_dec_own
            n_ge_oth = n_ge_all - n_ge_own
            out[idx_r] = np.where(
                n_dec_oth > 0,
                -np.log((n_ge_oth.astype(np.float64) + 1.0) / (n_dec_oth.astype(np.float64) + 1.0)),
                0.0,
            )
            continue
        mapped = np.empty(idx_r.size, dtype=np.float64)
        for fld in range(3):
            vm = f_r == fld
            if not vm.any():
                continue
            ds = np.sort(sc_r[(~vm) & dec_r])
            if ds.size == 0:
                mapped[vm] = sc_r[vm]
                continue
            ge = ds.size - np.searchsorted(ds, sc_r[vm], side="left")
            nl = -np.log((1.0 + ge.astype(np.float64)) / float(1 + ds.size))
            s_max_d = float(ds[-1])
            mapped[vm] = nl + 1e-4 * np.maximum(0.0, sc_r[vm] - s_max_d)
        out[idx_r] = mapped
    return out

def _label_free_dda_rerank_order(
    p2: dict[str, np.ndarray],
    seq_hashes: np.ndarray,
    hit_seqs: Sequence[str],
    sc_rk: np.ndarray,
) -> np.ndarray:
    """Sort DDA top-K candidates per spectrum descending by sc_rk with a strictly label-free tie-break."""
    with np.errstate(over="ignore"):
        def _sm64(x: np.ndarray) -> np.ndarray:
            z = (x + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
            z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)).astype(np.uint64)
            z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)).astype(np.uint64)
            return (z ^ (z >> np.uint64(31))).astype(np.uint64)

        pid_u = np.asarray(p2["pair_id"], dtype=np.int64).astype(np.uint32).astype(np.uint64)
        meta = (
            np.asarray(p2["charge"], dtype=np.int16).astype(np.uint8).astype(np.uint64)
            | (np.asarray(p2["isotope_err"], dtype=np.int16).astype(np.uint8).astype(np.uint64) << np.uint64(8))
            | (np.asarray(p2["n_mods"], dtype=np.uint8).astype(np.uint64) << np.uint64(16))
            | (np.asarray(p2["mod_type0"], dtype=np.uint8).astype(np.uint64) << np.uint64(24))
            | (np.asarray(p2["mod_pos0"], dtype=np.int16).astype(np.uint8).astype(np.uint64) << np.uint64(32))
            | (np.asarray(p2["mod_type1"], dtype=np.uint8).astype(np.uint64) << np.uint64(40))
            | (np.asarray(p2["mod_pos1"], dtype=np.int16).astype(np.uint8).astype(np.uint64) << np.uint64(48))
        )
        tie_h = _sm64(np.asarray(seq_hashes, dtype=np.uint64) ^ _sm64(pid_u) ^ _sm64(meta))
    return np.lexsort((
        p2["pair_id"],
        p2["calc_mass"],
        p2["mod_pos1"],
        p2["mod_type1"],
        p2["mod_pos0"],
        p2["mod_type0"],
        p2["n_mods"],
        p2["isotope_err"],
        p2["charge"],
        np.asarray(hit_seqs, dtype=object),
        tie_h,
        -sc_rk,
        p2["spec_idx"],
    ))


_TMT_KITS = {
    "tmt10": (
        229.162932,
        [
            ("126", 126.127726), ("127N", 127.124761), ("127C", 127.131081),
            ("128N", 128.128116), ("128C", 128.134436), ("129N", 129.131471),
            ("129C", 129.137790), ("130N", 130.134825), ("130C", 130.141145),
            ("131", 131.138180),
        ],
    ),
    "tmt11": (
        229.162932,
        [
            ("126", 126.127726), ("127N", 127.124761), ("127C", 127.131081),
            ("128N", 128.128116), ("128C", 128.134436), ("129N", 129.131471),
            ("129C", 129.137790), ("130N", 130.134825), ("130C", 130.141145),
            ("131N", 131.138180), ("131C", 131.144499),
        ],
    ),
    "tmtpro": (
        304.207146,
        [
            ("126", 126.127726), ("127N", 127.124761), ("127C", 127.131081),
            ("128N", 128.128116), ("128C", 128.134436), ("129N", 129.131471),
            ("129C", 129.137790), ("130N", 130.134825), ("130C", 130.141145),
            ("131N", 131.138180), ("131C", 131.144499), ("132N", 132.141535),
            ("132C", 132.147855), ("133N", 133.144890), ("133C", 133.151210),
            ("134N", 134.148245),
        ],
    ),
}
_TMT_KITS["tmt18"] = (
    304.207146,
    list(_TMT_KITS["tmtpro"][1]) + [("134C", 134.154565), ("135N", 135.151600)],
)
_TMT_KITS["tmt16"] = _TMT_KITS["tmtpro"]
_TMT_KITS["tmtpro18"] = _TMT_KITS["tmt18"]

_BUILTIN_VAR_MODS: dict[str, tuple[int, str, float]] = {
    "acetyl@n-term": (1, "", 42.010565),
    "acetylation@n-term": (1, "", 42.010565),
    "acetyl@k": (0, "K", 42.010565),
    "deamidation@nq": (0, "NQ", 0.984016),
    "deamidated@nq": (0, "NQ", 0.984016),
    "deamidation@n": (0, "N", 0.984016),
    "deamidation@q": (0, "Q", 0.984016),
    "carbamyl@n-term": (1, "", 43.005814),
    "carbamylation@n-term": (1, "", 43.005814),
    "glygly@k": (0, "K", 114.042927),
    "ubiquitin@k": (0, "K", 114.042927),
    "methyl@kr": (0, "KR", 14.015650),
    "methyl@k": (0, "K", 14.015650),
    "dimethyl@kr": (0, "KR", 28.031300),
    "dimethyl@k": (0, "K", 28.031300),
    "pyroglu@q": (1, "Q", -17.026549),
    "pyroglu@e": (1, "E", -18.010565),
}
_VALID_AA_CHARS = set("ACDEFGHIKLMNPQRSTVWY")


def _parse_modifications_ext(
    modifications: Sequence[str] | None,
) -> tuple[bool, bool, bool, bool, list[tuple[int, str, float]], list[tuple[str, float]], str | None]:
    """Parse biological modification list into built-in flags, custom variable/static specs, and optional TMT kit."""
    if modifications is None:
        return True, False, False, True, [], [], None
    ox_m = False
    phos = False
    pala = False
    carbam = True
    cvar: list[tuple[int, str, float]] = []
    cstat: list[tuple[str, float]] = []
    tmt_kit: str | None = None
    for m in modifications:
        raw = str(m).strip()
        tok = raw.lower()
        if tok in ("oxidation@m", "ox@m", "oxidation"):
            ox_m = True
        elif tok in ("phospho@sty", "phospho", "phosphorylation"):
            phos = True
        elif tok in ("phospho@a", "pala", "phospho_ala_decoy"):
            pala = True
        elif tok in ("no_carbamidomethyl", "noc"):
            carbam = False
        elif tok in ("carbamidomethyl@c", "carbamidomethyl"):
            carbam = True
        elif tok in _TMT_KITS:
            if tmt_kit is not None:
                raise ValueError(f"Duplicate or conflicting TMT kit specified: {tmt_kit} vs {m}")
            tmt_kit = "tmtpro" if tok == "tmt16" else ("tmt18" if tok == "tmtpro18" else tok)
            mass_tag = _TMT_KITS[tmt_kit][0]
            cstat.append(("K", mass_tag))
            cstat.append(("N-term", mass_tag))
        elif tok in _BUILTIN_VAR_MODS:
            cvar.append(_BUILTIN_VAR_MODS[tok])
        elif "@" in raw and ":" in raw.split("@", 1)[1]:
            is_static = tok.startswith("static:")
            body = raw[7:].strip() if is_static else raw
            _, rhs = body.split("@", 1)
            tgt_raw, mass_s = rhs.rsplit(":", 1)
            tgt_raw = tgt_raw.strip()
            try:
                mass_v = float(mass_s.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid modification mass in specification: {m}") from exc
            if not math.isfinite(mass_v) or abs(mass_v) > 2000.0 or mass_v == 0.0:
                raise ValueError(f"Out-of-range modification mass in specification: {m}")
            tl = tgt_raw.lower()
            if is_static:
                if tl in ("n-term", "nterm"):
                    cstat.append(("N-term", mass_v))
                elif tl in ("c-term", "cterm"):
                    cstat.append(("C-term", mass_v))
                else:
                    res = tgt_raw.upper()
                    if not res or not set(res).issubset(_VALID_AA_CHARS):
                        raise ValueError(f"Invalid static modification residues in specification: {m}")
                    cstat.append((res, mass_v))
            else:
                if tl in ("n-term", "nterm"):
                    cvar.append((1, "", mass_v))
                elif tl in ("c-term", "cterm"):
                    cvar.append((2, "", mass_v))
                elif tl.startswith("n-term:"):
                    res = tgt_raw.split(":", 1)[1].strip().upper()
                    if not res or not set(res).issubset(_VALID_AA_CHARS):
                        raise ValueError(f"Invalid N-term modification residues in specification: {m}")
                    cvar.append((1, res, mass_v))
                elif tl.startswith("c-term:"):
                    res = tgt_raw.split(":", 1)[1].strip().upper()
                    if not res or not set(res).issubset(_VALID_AA_CHARS):
                        raise ValueError(f"Invalid C-term modification residues in specification: {m}")
                    cvar.append((2, res, mass_v))
                else:
                    res = tgt_raw.upper()
                    if not res or not set(res).issubset(_VALID_AA_CHARS):
                        raise ValueError(f"Invalid variable modification residues in specification: {m}")
                    cvar.append((0, res, mass_v))
        else:
            raise ValueError(f"Unknown modification specification: {m}")
    _seen_cvar: set[tuple[int, str, int]] = set()
    for _site, _res, _mv in cvar:
        _k = (int(_site), ''.join(sorted(set(str(_res)))), int(round(float(_mv) * 1e4)))
        if _k in _seen_cvar:
            raise ValueError(f'Duplicate variable modification specification: site={_site} res={_res} mass={_mv}')
        _seen_cvar.add(_k)
    return ox_m, phos, pala, carbam, cvar, cstat, tmt_kit



_ENZYME_TABLE: dict[str, tuple[str, int, int, int, int]] = {
    "trypsin": ("trypsin", 0, 7, 35, 2),
    "semi-tryptic": ("semi-tryptic", 1, 7, 35, 2),
    "semitryptic": ("semi-tryptic", 1, 7, 35, 2),
    "lysc": ("lysc", 2, 7, 35, 2),
    "lys-c": ("lysc", 2, 7, 35, 2),
    "chymotrypsin": ("chymotrypsin", 3, 7, 35, 2),
    "gluc": ("gluc", 4, 7, 35, 2),
    "glu-c": ("gluc", 4, 7, 35, 2),
    "nonspecific": ("nonspecific", 5, 8, 15, 0),
    "non-specific": ("nonspecific", 5, 8, 15, 0),
    "hla": ("nonspecific", 5, 8, 15, 0),
    "hla-i": ("nonspecific", 5, 8, 15, 0),
    "aspn": ("aspn", 6, 7, 35, 2),
    "asp-n": ("aspn", 6, 7, 35, 2),
    "asp_n": ("aspn", 6, 7, 35, 2),
    "argc": ("argc", 7, 7, 35, 2),
    "arg-c": ("argc", 7, 7, 35, 2),
    "arg_c": ("argc", 7, 7, 35, 2),
}


def _parse_enzyme(enzyme: str | None) -> tuple[str, int, int, int, int]:
    """Parse protease/digestion assay into (canonical_name, code, min_len, max_len, max_missed)."""
    if enzyme is None:
        return _ENZYME_TABLE["trypsin"]
    tok = str(enzyme).strip().lower()
    if tok not in _ENZYME_TABLE:
        raise ValueError(
            f"Unknown enzyme specification: {enzyme!r}. "
            "Supported: trypsin, semi-tryptic, lysc, chymotrypsin, gluc, aspn, argc, nonspecific (hla)."
        )
    return _ENZYME_TABLE[tok]


def _phospho_mod_codes(cvar: Sequence[tuple[int, str, float]]) -> np.ndarray:
    """Return all uint8 mod_type codes corresponding to phosphorylation (built-in 2/3 + matching custom mods)."""
    codes = [2, 3]
    for i, (site, res, mass) in enumerate(cvar):
        if site == 0 and abs(float(mass) - 79.966331) <= 0.002 and any(c in "STYA" for c in res):
            codes.append(4 + i)
    return np.asarray(codes, dtype=np.int32)


def _parse_modifications(modifications: Sequence[str] | None) -> tuple[bool, bool, bool, bool]:
    """Backward-compatible 4-tuple wrapper around _parse_modifications_ext."""
    ox_m, phos, pala, carbam, _, _, _ = _parse_modifications_ext(modifications)
    return ox_m, phos, pala, carbam


_DDA_SHARD_OCC_THRESHOLD = 12_000_000
_DDA_SHARD_TARGET_OCC = 8_000_000.0


def _merge_dda_p2_top5(chunks: list[dict[str, Any]], top_k: int = 5) -> dict[str, Any]:
    """Merge shard-local shortlists. Only tied scores need a label-free tie key."""
    parts = [c for c in chunks if len(c["spec_idx"])]
    if len(parts) < 2:
        return (parts or chunks)[0] if chunks else {"spec_idx": np.empty(0, dtype=np.int32)}
    keys = [k for k in parts[0] if isinstance(parts[0][k], np.ndarray)]
    cat = {k: np.concatenate([c[k] for c in parts]) for k in keys}
    sp = cat.get("query_idx", cat["spec_idx"])
    sc = cat["comb_score"]
    seq = [s for c in parts for s in c["_hit_seq"]]
    il = [s for c in parts for s in c["_target_il"]]
    order = np.lexsort((-sc, sp))
    q = sp[order]
    score = sc[order]
    adjacent = (q[1:] == q[:-1]) & ((score[1:] == score[:-1]) | (np.isnan(score[1:]) & np.isnan(score[:-1])))
    if adjacent.any():
        tied = np.flatnonzero(np.r_[adjacent, False] | np.r_[False, adjacent])
        rows = order[tied]
        def tie(i: int) -> int:
            text = (f"{seq[i]}|{int(cat['charge'][i])}|{int(cat['isotope_err'][i])}|{int(cat['n_mods'][i])}|"
                    f"{int(cat['mod_type0'][i])}:{int(cat['mod_pos0'][i])}|{int(cat['mod_type1'][i])}:{int(cat['mod_pos1'][i])}|"
                    f"{round(float(cat['calc_mass'][i]) * 1e4)}")
            return int.from_bytes(hashlib.blake2b(text.encode("ascii", errors="replace"), digest_size=8).digest(), "little")
        h = np.fromiter(map(tie, rows.tolist()), dtype=np.uint64, count=rows.size)
        order[tied] = rows[np.lexsort((h, -sc[rows], sp[rows]))]

    # Query and raw sequence identify a candidate, across all modifications and charges.
    # Both the winner and the runner-up are needed for deltas even if only one is returned.
    selected = ~pd.DataFrame({"q": q, "s": np.asarray(seq, dtype=object)[order]}).duplicated().to_numpy()
    order = order[selected]
    q = q[selected]
    start = np.r_[0, np.flatnonzero(q[1:] != q[:-1]) + 1]
    lengths = np.diff(np.r_[start, q.size])
    first = np.repeat(start, lengths)
    rank = np.arange(order.size) - first
    keep = rank < top_k
    ki = order[keep]
    rival = order[first]
    match = lengths > 1
    rival[start[match]] = order[start[match] + 1]
    rival[start[~match]] = -1
    rival = rival[keep]
    alone = rival < 0
    out: dict[str, Any] = {k: cat[k][ki] for k in keys}
    out["rank"] = rank[keep].astype(np.int32)
    for k, delta in (("comb_score", "delta_next"), ("xcorr", "delta_xcorr"), ("poisson_ll", "delta_poisson")):
        if k not in cat or (k != "comb_score" and delta not in cat):
            continue
        curr = cat[k][ki].astype(np.float64, copy=False)
        ref = cat[k][rival].astype(np.float64, copy=False)
        ref[alone] = 0.0
        diff = curr - ref
        if k == "xcorr":
            diff /= np.fmax(0.5, np.abs(curr))
        out[delta] = diff
    out["_hit_seq"] = [seq[i] for i in ki.tolist()]
    out["_target_il"] = [il[i] for i in ki.tolist()]
    return out


class _ShardNumbers:
    """Stable global numbers in registration order, indexed by sorted local ids."""

    def __init__(self) -> None:
        self.parts: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.count = 0

    def inverse(self) -> tuple[np.ndarray, np.ndarray]:
        """Project global pair numbers back to their shard and local identity for DIA."""
        shard = np.empty(self.count, dtype=np.int32)
        local = np.empty(self.count, dtype=np.int64)
        for s, (key, number) in self.parts.items():
            shard[number] = s
            local[number] = key
        return shard, local

    def register(self, shard: int, unique: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # The keys are unique in this call. Old registrations (including losing
        # matches of earlier passes) must not be renumbered by a later traversal.
        out = np.empty(unique.size, dtype=np.int32)
        known = self.parts.get(shard)
        if known is None:
            missing = np.arange(unique.size)
        else:
            key, number = known
            pos = np.minimum(np.searchsorted(key, unique), key.size - 1)
            out[:] = number[pos]
            missing = np.flatnonzero(key[pos] != unique)
        if missing.size:
            end = self.count + missing.size
            if end > np.iinfo(np.int32).max:
                raise OverflowError("too many distinct reported peptides")
            out[missing] = np.arange(self.count, end, dtype=np.int32)
            self.count = end
            k, v = unique[missing], out[missing]
            if known is not None:
                k, v = np.concatenate([known[0], k]), np.concatenate([known[1], v])
            by_id = np.argsort(k)
            self.parts[shard] = k[by_id], v[by_id]
        return out, missing


class _DdaDatabase:
    """Digest of one FASTA file: a single database, or disjoint I/L-hash shards built on demand.

    Large digests share a reusable index over all passes. I/L peptide deduplication
    and mass calibration are global, while spec_z and log_cand_cnt belong to each shard."""

    def __init__(
        self, names: list[str], seqs: list[str], enzyme: tuple[str, int, int, int, int], ox_m: bool, phos: bool, pala: bool,
        carbam: bool, cvar: list[tuple[int, str, float]], cstat: list[tuple[str, float]], n_threads: int, displaced_decoys: bool = False,
        decoy_seed: int = 0,
    ) -> None:
        _, enz_code, min_len, max_len, max_missed = enzyme
        self.displaced_decoys = displaced_decoys
        self.decoy_seed = int(decoy_seed) & 0xFFFFFFFFFFFFFFFF
        max_var = 2 if (ox_m or phos or pala or cvar) else 0
        self._args = (
            names, seqs, min_len, max_len, max_missed, _N_DECOYS_PER_TARGET,
            ox_m, phos, pala, max_var, carbam, enz_code == 0, n_threads, cvar, cstat, enz_code,
        )
        self.phospho, self._carbam, self._n_threads = phos, carbam, n_threads
        tot_aa = sum(len(s) for s in seqs)
        est_raw_occ = 0
        mod_mult = (2 if (ox_m or cvar) else 1) * (4 if phos else 1)
        if enz_code == 5:
            est_raw_occ = tot_aa * max(1, max_len - min_len + 1) * mod_mult
        elif enz_code == 1:
            _re_tryp = re.compile(r"[KR](?!P)")
            _s_occ = 0
            for _seq in seqs:
                _n = len(_seq)
                if _n < min_len:
                    continue
                _cuts = [0]
                _cuts.extend(m.end() for m in _re_tryp.finditer(_seq, 0, _n - 1))
                _cuts.append(_n)
                _nc = len(_cuts) - 1
                for _ci in range(_nc):
                    _st = _cuts[_ci]
                    _cj_end = min(_nc, _ci + max_missed + 1)
                    for _cj in range(_ci, _cj_end):
                        _L = _cuts[_cj + 1] - _st
                        if _L < min_len:
                            continue
                        _s_occ += (2 * (_L - min_len) + 1) if _L <= max_len else (2 * (max_len - min_len + 1))
            est_raw_occ = _s_occ
        self.n_shards = 1
        if est_raw_occ > _DDA_SHARD_OCC_THRESHOLD:
            self.n_shards = min(32, max(2, int(math.ceil(est_raw_occ / _DDA_SHARD_TARGET_OCC))))
        self._partitions = ext._DigestPartitions() if self.n_shards > 1 else None
        self.db: Any | None = None
        self.protein_names = list(names)
        self.pep_offsets = np.zeros(1, dtype=np.int64)
        self.pep_proteins = np.zeros(0, dtype=np.int32)
        self._searched = np.zeros(len(names), dtype=np.int64)       # peptides of every protein
        self._n_searched = 0
        self.n_pairs = 0
        self.n_peptidoforms = 0
        self.residue_masses: Any = None
        self.mod_masses = np.zeros(256, dtype=np.float64)
        self._counted: set[int] = set()
        self._peptide_ids = _ShardNumbers()
        self._pair_ids = _ShardNumbers()
        self._target_text: dict[int, str] = {}
        self._op_sizes: list[np.ndarray] = []
        self._op_proteins: list[np.ndarray] = []
        if self.n_shards == 1:
            self.db = ext.build_digest_db(*self._args, 0, 1, displaced_decoys=displaced_decoys, decoy_seed=self.decoy_seed)
            self.pep_offsets, self.pep_proteins = self.db.pep_prot_csr()
            self._count(self.db, 0)

    def target_il_map(self, peptides: np.ndarray) -> dict[int, str]:
        """I/L-normalised sequence by observed peptide id for protein inference."""
        if self.db is not None:
            ids = np.unique(peptides).tolist()
            return dict(zip(ids, self.db.get_target_peps_il(ids)))
        return self._target_text

    def search_space(self) -> SearchSpace:
        return SearchSpace(self.pep_offsets, self.pep_proteins, self._searched, self._n_searched)

    def open_shard(self, shard: int) -> Any:
        if self.db is not None:
            return self.db
        db = ext.build_digest_db(*self._args, shard, self.n_shards, displaced_decoys=self.displaced_decoys, _partitions=self._partitions, decoy_seed=self.decoy_seed)
        self._count(db, shard)
        return db

    def _count(self, db: Any, shard: int) -> None:
        if shard in self._counted:
            return
        self._counted.add(shard)
        offset, protein = (self.pep_offsets, self.pep_proteins) if self.db is not None else db.pep_prot_csr()
        self._searched += np.bincount(protein, minlength=self._searched.size)
        self._n_searched += offset.size - 1
        self.n_pairs += int(db.n_pairs)
        self.n_peptidoforms += int(db.n_peptidoforms())
        if shard == 0:
            self.protein_names = db.protein_names
            self.residue_masses = db.residue_masses()
            self.mod_masses = np.asarray(db.variable_mod_masses())

    def _on_every_part(self, search: Callable[[Any], dict[str, Any]]) -> dict[str, Any]:
        """Top five distinct sequences per query over the whole database, folding shard by shard."""
        if self.db is not None:
            return search(self.db)
        best: dict[str, Any] | None = None
        for shard in range(self.n_shards):
            db = self.open_shard(shard)
            cur = self._globalize(search(db), db, shard)
            del db
            best = cur if best is None else _merge_dda_p2_top5([best, cur], top_k=5)
            del cur
        if self._op_sizes:
            self.pep_offsets = np.r_[np.int64(0), np.cumsum(np.concatenate(self._op_sizes))]
            self.pep_proteins = np.concatenate(self._op_proteins)
        return best if best is not None else {"spec_idx": np.empty(0, dtype=np.int32)}

    def search(self, run: Any, is_hr: bool, spacing: float) -> tuple[dict[str, Any], MassCalibration]:
        """Calibrate the mass errors on part of the spectra across the full database, then search the instrument's precursors."""
        wide_ppm = 40.0 if is_hr else 0.0
        wide_da = 0.002 if is_hr else 0.55
        wide = self._on_every_part(
            lambda db: ext.search_dda(
                run, db, 35.0, 0.0, wide_ppm, wide_da,
                0.0, 0.0, -1, 2, 2, 4, 1, self._carbam, self.phospho, self._n_threads,
                0.0, 0.0, 0.0, (0.0, 0.0, 0.0, 0.0), 2500, False,
            )
        )
        # Global hits already carry their strings. Only the one-part form needs a lookup.
        cal = mixture_calibration(
            run, self.db, self.residue_masses, self.mod_masses, wide,
            calibrate_dda_mass(wide, is_hr, spacing, wide_precursor=35.0),
            35.0, wide_ppm, wide_da,
        )
        del wide
        hits = self._on_every_part(
            lambda db: ext.search_dda(
                run, db, cal.pre_tol_ppm, cal.pre_shift_ppm,
                cal.frag_tol_ppm, cal.frag_tol_da,
                cal.frag_shift_ppm, cal.frag_shift_da,
                -1, 2, 2, 4, 5, self._carbam, self.phospho, self._n_threads,
                cal.pre_sigma_ppm, cal.frag_sigma_ppm, cal.frag_sigma_da,
                cal.iso_log_prior, 0, False,
            )
        )
        return hits, cal

    def search_further(self, run: Any, cal: MassCalibration, unmixed: Any) -> Iterator[dict[str, Any]]:
        """Search the further precursors of every spectrum against the peaks that are left.

        Every candidate gets a rough score; queries that score below the typical decoy go no further. The hits come in
        blocks, so that their memory does not grow with the run; a sharded database gives them all at once."""
        settings = ext.SearchSettings(
            cal.pre_tol_ppm, cal.pre_shift_ppm, cal.frag_tol_ppm, cal.frag_tol_da, cal.frag_shift_ppm, cal.frag_shift_da,
            -1, 2, 2, 4, self.phospho, cal.pre_sigma_ppm, cal.frag_sigma_ppm, cal.frag_sigma_da, cal.iso_log_prior,
        )
        n = len(unmixed)

        def in_blocks(db: Any, block: int) -> Iterator[dict[str, Any]]:
            rough = ext.rough_search(run, db, settings, unmixed, self._n_threads)
            rough.drop_below_typical_decoy(db)
            for first in range(0, n, block):
                yield ext.full_search(run, db, settings, unmixed, rough, first, min(first + block, n), 5, self._n_threads)

        if self.db is not None:
            yield from in_blocks(self.db, _QUERY_BLOCK)
        elif n > 0:
            yield self._on_every_part(lambda db: next(in_blocks(db, n)))

    def _globalize(self, hits: dict[str, Any], db: Any, shard: int) -> dict[str, Any]:
        """Attach sequences and replace shard-local peptide and pair numbers by global ones."""
        n = len(hits["spec_idx"])
        if n == 0:
            hits["_hit_seq"] = []
            hits["_target_il"] = []
            return hits
        u_sids, s_inv = np.unique(hits["seq_idx"], return_inverse=True)
        u_sqs = db.get_sequences(u_sids.tolist())
        hits["_hit_seq"] = [u_sqs[k] for k in s_inv.tolist()]
        u_ops, o_inv = np.unique(hits["orig_pep_id"], return_inverse=True)
        u_tils = db.get_target_peps_il(u_ops.tolist())
        hits["_target_il"] = [u_tils[k] for k in o_inv.tolist()]
        # The partition hash assigns each normalized peptide to exactly one shard.
        # Peptide numbers follow sorted local id; pair numbers follow hit order.
        g_ops, new = self._peptide_ids.register(shard, u_ops)
        if new.size:
            off, ids = db.pep_prot_csr()
            local = u_ops[new]
            sizes = off[local + 1] - off[local]
            start = np.cumsum(sizes) - sizes
            take = np.repeat(off[local] - start, sizes) + np.arange(sizes.sum())
            self._op_sizes.append(sizes)
            self._op_proteins.append(ids[take])
        hits["orig_pep_id"] = g_ops[o_inv]
        p_inv, pairs = pd.factorize(hits["pair_id"], sort=False)
        g_pairs, _ = self._pair_ids.register(shard, pairs)
        hits["pair_id"] = g_pairs[p_inv]
        return hits

    def sequences(self, hits: dict[str, Any]) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Unique hit sequences, the index of every hit into them, and the cross-validation family of every hit."""
        if self.db is not None:
            uniq_sids, inv = np.unique(hits["seq_idx"], return_inverse=True)
            uniq_op, op_inv = np.unique(hits["orig_pep_id"], return_inverse=True)
            # Order-independent family IDs from the I/L target sequence (shared by a target and its decoys)
            family = sequence_cv_group_ids(self.db.get_target_peps_il(uniq_op.tolist()))[op_inv]
            return self.db.get_sequences(uniq_sids.tolist()), inv, family
        number: dict[str, int] = {}
        inv = np.asarray([number.setdefault(s, len(number)) for s in hits.pop("_hit_seq")], dtype=np.int64)
        # Protein inference sees the shortlists after the whole-database merge,
        # not the much larger union of shard-local contenders.
        target = hits.pop("_target_il")
        self._target_text.update(zip(hits["orig_pep_id"].tolist(), target))
        return list(number), inv, sequence_cv_group_ids(target)

    def protein_label(self, orig_pep_id: int, decoy_rank: int) -> str:
        lo, hi = int(self.pep_offsets[orig_pep_id]), int(self.pep_offsets[orig_pep_id + 1])
        label = ";".join(self.protein_names[x] for x in self.pep_proteins[lo:hi].tolist())
        return label if decoy_rank == 0 else f"DECOY_{decoy_rank}|{label}"


def _dda_match_frame(
    hits: dict[str, Any], database: _DdaDatabase, run: Any, run_id: str, r_i: int, rt: OofRtModel | tuple[float, float],
    cal: MassCalibration, cvar: list[tuple[int, str, float]], n_threads: int,
) -> tuple[pd.DataFrame, np.ndarray, OofRtModel]:
    """Best candidate of every query with its full evidence.

    `rt` is the retention-time model of the run or, for the first search, the time range over which to fit one out
    of fold on these matches. Returns the matches, their cross-validation families, and the model."""
    n_h = len(hits["spec_idx"])
    uniq_seqs, sid_inv, cv_gid_all = database.sequences(hits)
    hit_seqs = [uniq_seqs[i] for i in sid_inv.tolist()]
    irts = ext.analytical_irts(uniq_seqs)[sid_inv]
    rts = hits["rt_min"].astype(np.float64)
    comb_all = hits["comb_score"]
    is_t_all = hits["decoy_rank"] == 0
    rt_folds = assign_group_folds(cv_gid_all, n_folds=3)
    _kind0, _kind1 = mod_kind(hits["mod_type0"]), mod_kind(hits["mod_type1"])
    n_ox_m = (_kind0 == 1).astype(np.int32) + (_kind1 == 1).astype(np.int32)
    _ph_rt_codes = _phospho_mod_codes(cvar)
    n_phos_m = np.isin(_kind0, _ph_rt_codes).astype(np.int32) + np.isin(_kind1, _ph_rt_codes).astype(np.int32)
    charge = hits["charge"].astype(np.int32)
    if run.has_mobility:
        # The mobility of a precursor as the survey scan shows it, else that of the middle of its fragment spectrum.
        meta_mob, spec = run.metadata(), hits["spec_idx"]
        mono = (hits["calc_mass"].astype(np.float64) / charge + _MASS_PROTON) * (1.0 + 1e-6 * cal.pre_shift_ppm)
        seen_mob = np.asarray(ext.survey_mobility(run, spec, mono, cal.pre_tol_ppm), dtype=np.float64)
        seen_mob = np.where(np.isfinite(seen_mob), seen_mob, 0.5 * (np.asarray(meta_mob["mobility_lo"])[spec] + np.asarray(meta_mob["mobility_hi"])[spec]))
        surface = mobility_index(hits["calc_mass"], charge)
    # Where decoys test the modification, every kind of form has its own error rate.
    form_group = peptidoform_strata(np.zeros(n_h, dtype=np.uint8), np.column_stack([_kind0, _kind1])) if database.displaced_decoys else np.zeros(n_h, dtype=np.int32)
    if isinstance(rt, tuple):
        # Fit strictly out-of-fold ridge RT model on rank-0 target anchors selected strictly inside each training fold!
        r0_idx = np.flatnonzero(hits["rank"] == 0)
        per_fold_anch = []
        for _f in range(3):
            tr_all = r0_idx[rt_folds[r0_idx] != _f]
            am_f = np.zeros(n_h, dtype=bool)
            for g in np.unique(form_group[tr_all]).tolist():
                tr_r0 = tr_all[form_group[tr_all] == g]
                if tr_r0.size < 10:
                    continue
                qf, wf = multi_knockoff_qvalues(
                    comb_all[tr_r0] + 0.5 * hits["delta_next"][tr_r0],
                    is_t_all[tr_r0], hits["pair_id"][tr_r0], _N_DECOYS_PER_TARGET,
                )
                sel = tr_r0[wf & is_t_all[tr_r0] & (qf <= 0.01)]
                am_f[sel] = True
            per_fold_anch.append(am_f)
        rt_pred, rt_model = fit_rt_model(uniq_seqs, sid_inv, rts, irts, n_ox_m, n_phos_m, charge, rt_folds, per_fold_anch, rt[0], rt[1], n_threads)
        if run.has_mobility:
            ends = 1e3 * float(np.min(meta_mob["mobility_lo"])), 1e3 * float(np.max(meta_mob["mobility_hi"]))
            mob_pred, rt_model.mobility = fit_rt_model(uniq_seqs, sid_inv, 1e3 * seen_mob, surface, n_ox_m, n_phos_m, charge, rt_folds, per_fold_anch, *ends, n_threads)
    else:
        rt_model = rt
        rt_pred = rt_model.predict(
            ext.featurize_peptides_rt(uniq_seqs, n_threads), ext.terminal_hydrophobicity(uniq_seqs), sid_inv, irts, n_ox_m, n_phos_m, charge, rt_folds, n_threads,
            sequences=uniq_seqs,
        )
        if rt_model.mobility is not None:
            mob_pred = rt_model.mobility.predict(
                ext.featurize_peptides_rt(uniq_seqs, n_threads), ext.terminal_hydrophobicity(uniq_seqs), sid_inv, surface, n_ox_m, n_phos_m, charge, rt_folds, n_threads,
                sequences=uniq_seqs,
            )
    if rt_model.valid:
        rt_z_all = np.abs(rts - rt_pred) / rt_model.sigma
        if database.displaced_decoys and isinstance(rt, tuple):
            # No match shows where a modification moves a peptide: it may elute at any time, and that is what `z` says then.
            unknown = ~np.isin(form_group, np.unique(form_group[np.any(per_fold_anch, axis=0)]))
            anywhere = (rt[1] - rt[0]) / (math.sqrt(2.0 * math.pi) * rt_model.sigma)
            rt_z_all[unknown] = 2.0 * math.sqrt(max(0.0, math.sqrt(max(1.0, anywhere)) - 1.0))
        # Smooth heavy-tailed RT log-likelihood penalty (-2.0 * log(1 + (z/2)^2)) for top-1 selection among top-5 candidates
        ll_rt = -2.0 * np.log1p(0.25 * rt_z_all * rt_z_all)
    else:
        rt_z_all = np.zeros(n_h, dtype=np.float64)
        ll_rt = np.zeros(n_h, dtype=np.float64)
    mob_z = np.zeros(n_h, dtype=np.float64)
    if rt_model.mobility is not None and rt_model.mobility.valid:
        mob_z = np.abs(1e3 * seen_mob - mob_pred) / rt_model.mobility.sigma
        ll_rt = ll_rt - 2.0 * np.log1p(0.25 * mob_z * mob_z)

    # Select single best candidate per query using comb + ll_rt and recompute delta_next within kept top-5
    sc_rk = comb_all + ll_rt
    sp_all = hits["query_idx"]
    ord_rk = np.lexsort((-sc_rk, sp_all))
    sp_ord = sp_all[ord_rk]
    sc_ord = sc_rk[ord_rk]
    if ord_rk.size > 1:
        tie_adj = (sp_ord[1:] == sp_ord[:-1]) & (sc_ord[1:] == sc_ord[:-1])
        if bool(tie_adj.any()):
            tie_specs = np.unique(sp_ord[:-1][tie_adj])
            tie_mask = np.isin(sp_ord, tie_specs)
            tie_pos = np.flatnonzero(tie_mask)
            sub_idx = ord_rk[tie_pos]
            u_ts, inv_ts = np.unique(sid_inv[sub_idx], return_inverse=True)
            u_tseq = [uniq_seqs[i] for i in u_ts.tolist()]
            u_tsh = ext.blake2b_64(u_tseq)
            sub_seqs = [u_tseq[i] for i in inv_ts.tolist()]
            tie_keys = ("pair_id", "charge", "isotope_err", "n_mods",
                        "mod_type0", "mod_pos0", "mod_type1", "mod_pos1", "calc_mass")
            p2_sub = {k: hits[k][sub_idx] for k in tie_keys}
            p2_sub["spec_idx"] = sp_all[sub_idx]
            ord_sub = _label_free_dda_rerank_order(p2_sub, u_tsh[inv_ts], sub_seqs, sc_rk[sub_idx])
            ord_rk[tie_pos] = sub_idx[ord_sub]
            sp_ord = sp_all[ord_rk]
    is_first = np.concatenate(([True], sp_ord[1:] != sp_ord[:-1]))
    first_pos = np.flatnonzero(is_first)
    pick = ord_rk[first_pos]
    # Compute runner-up RT-adjusted comb (distinct sequence already guaranteed in top-5)
    nxt_pos = np.minimum(first_pos + 1, ord_rk.size - 1)
    has_nxt = (first_pos + 1 < ord_rk.size) & (sp_ord[nxt_pos] == sp_ord[first_pos])
    dn_new = np.where(has_nxt, sc_rk[pick] - sc_rk[ord_rk[nxt_pos]], hits["delta_next"][pick])
    p2 = {k: v[pick] for k, v in hits.items()}
    p2["delta_next"] = dn_new
    ms1_cos, ms1_ppm, ms1_log_i, ms1_dt = ext.compute_dda_ms1_xic(
        run, p2["spec_idx"], p2["calc_mass"], p2["charge"],
        cal.pre_shift_ppm, cal.pre_tol_ppm, n_threads,
    )
    hit_seqs = [hit_seqs[i] for i in pick.tolist()]
    comb_s = sc_rk[pick]
    base_s = comb_s + 0.5 * dn_new
    n_h = len(pick)

    # Build dimensionless feature matrix for rescoring
    abs_pre_z = np.abs(p2["pre_ppm"]) / max(0.5, cal.pre_sigma_ppm)
    spread = np.asarray(p2["spec_score_std"], dtype=np.float64)
    spec_z = np.divide(p2["comb_score"] - p2["spec_score_mean"], spread, out=np.zeros(n_h, dtype=np.float64), where=spread > 1e-6)
    frac_matched = (p2["n_b"] + p2["n_y"] + p2["n_b2"] + p2["n_y2"]) / np.maximum(1.0, p2["n_theo"])
    frame = pd.DataFrame({
        "run_idx": np.full(n_h, r_i, dtype=np.int32),
        "run_id": run_id,
        "spec_idx": p2["spec_idx"],
        "scan_num": p2["scan_num"],
        "pair_id": p2["pair_id"],
        "decoy_rank": p2["decoy_rank"],
        "orig_pep_id": p2["orig_pep_id"],
        "is_target": p2["decoy_rank"] == 0,
        "sequence": hit_seqs,
        "proteins": [database.protein_label(op, dr) for op, dr in zip(p2["orig_pep_id"].tolist(), p2["decoy_rank"].tolist())],
        "charge": p2["charge"].astype(np.int32),
        "isotope_err": p2["isotope_err"].astype(np.int32),
        "missed": p2["missed"].astype(np.int32),
        "semi": p2["semi"].astype(np.int32),
        "n_mods": p2["n_mods"].astype(np.int32),
        "mod_pos0": p2["mod_pos0"].astype(np.int32),
        "mod_type0": p2["mod_type0"].astype(np.int32),
        "mod_pos1": p2["mod_pos1"].astype(np.int32),
        "mod_type1": p2["mod_type1"].astype(np.int32),
        "rt_min": p2["rt_min"].astype(np.float64),
        "exp_mz": p2["exp_mz"],
        "calc_mass": p2["calc_mass"],
        "pre_ppm": p2["pre_ppm"],
        "hyperscore": p2["hyperscore"],
        "poisson_ll": p2["poisson_ll"],
        "xcorr": p2["xcorr"],
        "xcorr_z": p2["xcorr_z"],
        "delta_xcorr": p2["delta_xcorr"],
        "nl_xcorr": p2["nl_xcorr"],
        "comb_score": comb_s,
        "delta_next": p2["delta_next"],
        "delta_poisson": p2["delta_poisson"],
        "matched_int_frac": p2["matched_int_frac"],
        "sqrt_cosine": p2["sqrt_cosine"],
        "series_cont": p2["series_cont"],
        "max_run": p2["max_run"],
        "n_b2": p2["n_b2"],
        "n_y2": p2["n_y2"],
        "frac_matched": frac_matched,
        "frag_rms_err": p2["frag_rms_err"],
        "frag_mass_ll": p2["frag_mass_ll"],
        "abs_pre_z": abs_pre_z,
        "ms1_iso_cos": ms1_cos,
        "ms1_log_int": ms1_log_i,
        "ms1_apex_dt": ms1_dt,
        "rt_z": rt_z_all[pick],
        "spec_z": spec_z,
        "log_cand_cnt": np.log1p(p2["spec_cand_count"]),
        "pep_len": np.array([len(s) for s in hit_seqs], dtype=np.float64),
        "base_score": base_s,
        "score": base_s,
    })
    if run.has_mobility:
        frame["ion_mobility"], frame["mobility_z"] = seen_mob[pick], mob_z[pick]
    return frame, cv_gid_all[pick], rt_model


def _unmix_run(
    run: Any, df: pd.DataFrame, cv_gid: np.ndarray, rt_model: OofRtModel, database: _DdaDatabase, cal: MassCalibration,
    cvar: list[tuple[int, str, float]], n_threads: int,
) -> tuple[pd.DataFrame, np.ndarray, Any | None, dict[str, Any], tuple[Any, np.ndarray, np.ndarray]]:
    """Add the further peptides of every spectrum and the agreement of all matches with the run's own spectrum model.

    Returns all matches (the first of every spectrum come first), their cross-validation families, the claimed peaks,
    diagnostics, and what the first matches taught: the spectrum models, which matches are confident, and how likely each is wrong."""
    score, hit, confident = confident_matches(df, cv_gid, _N_DECOYS_PER_TARGET, n_threads)
    tol = ext.FragmentTolerance(cal.frag_tol_ppm, cal.frag_tol_da, cal.frag_shift_ppm, cal.frag_shift_da)
    masses, mod_mass = database.residue_masses, database.mod_masses
    wrong = match_error(score, df["is_target"].to_numpy(dtype=bool), _N_DECOYS_PER_TARGET)
    train_hit = hit if hit.any() else (df["is_target"].to_numpy(dtype=bool) & (wrong < 0.5))
    models, fold = fit_spectrum_models(run, df, score, train_hit, cv_gid, mod_mass, masses, tol, n_threads)
    df[list(AGREEMENT_COLUMNS)] = models.agreement(run, match_table(df, mod_mass), fold, None, n_threads)
    df["co_isolated"] = False
    df["unclaimed_share"] = 1.0
    diag: dict[str, Any] = {"n_confident": int(hit.sum()), "n_queries": 0, "n_further_matches": 0, "spectrum_models": models.info()}
    unmixed = None
    found: list[tuple[pd.DataFrame, np.ndarray]] = []
    if confident.any():
        unmixed = ext.unmix_spectra(
            run, match_table(df[confident], mod_mass), masses, tol, cal.pre_shift_ppm, cal.pre_tol_ppm, database.phospho, n_threads,
        )
        diag["n_queries"] = len(unmixed)
        for hits in database.search_further(run, cal, unmixed):
            if len(hits["spec_idx"]) > 0:
                found.append(_dda_match_frame(hits, database, run, str(df["run_id"].iloc[0]), int(df["run_idx"].iloc[0]), rt_model, cal, cvar, n_threads)[:2])
        if found:
            more, more_gid = pd.concat([f for f, _ in found], ignore_index=True), np.concatenate([g for _, g in found])
            keep = drop_repeats(more, df)
            more, more_gid = more.iloc[keep].reset_index(drop=True), more_gid[keep]
            more[list(AGREEMENT_COLUMNS)] = models.agreement(run, match_table(more, mod_mass), model_folds(more_gid), unmixed, n_threads)
            more["co_isolated"] = True
            more["unclaimed_share"] = unmixed.left()[more["spec_idx"].to_numpy()].astype(np.float64)
            diag["n_further_matches"] = len(more)
            df, cv_gid = pd.concat([df, more], ignore_index=True), np.concatenate([cv_gid, more_gid])
    charge = df["charge"].to_numpy(dtype=np.int32)
    mono_mz = (df["calc_mass"].to_numpy(dtype=np.float64) / charge + _MASS_PROTON) * (1.0 + cal.pre_shift_ppm * 1e-6)
    df["precursor_share"] = ext.precursor_share(run, df["spec_idx"].to_numpy(dtype=np.int32), mono_mz, charge, cal.pre_tol_ppm, n_threads).astype(np.float64)
    return df, cv_gid, unmixed, diag, (models, hit, wrong)


def _place_dda_phosphates(
    run: Any, df: pd.DataFrame, cv_gid: np.ndarray, learned: tuple[Any, np.ndarray, np.ndarray], unmixed: Any | None, cal: MassCalibration, database: _DdaDatabase,
    ph_codes: np.ndarray, alanine: bool, requests: list[dict[str, Any]], n_threads: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Where the phosphates of the matches of one run sit. `requests` has one row per phospho-bearing match of `df`, in its order."""
    models, confident, wrong = learned
    code = df[["mod_type0", "mod_type1"]].to_numpy(dtype=np.int64)
    phospho = np.isin(code, ph_codes)
    rows = np.flatnonzero(phospho.any(axis=1))
    part, code, phospho, family = df.iloc[rows], code[rows], phospho[rows], cv_gid[rows]
    first = rows < confident.size           # a further peptide of a spectrum is placed on the peaks that the first one has not claimed
    sure, error = np.zeros(rows.size, dtype=bool), np.ones(rows.size)
    sure[first], error[first] = confident[rows[first]], wrong[rows[first]]
    pos = np.where((code > 0) & ~phospho, part[["mod_pos0", "mod_pos1"]].to_numpy(dtype=np.int64), -1).astype(np.int16)
    mass = database.mod_masses[np.where(phospho, 0, code)]
    k, fold = phospho.sum(axis=1).astype(np.int32), model_folds(family)
    sulfate = sulfate_share(part["pre_ppm"].to_numpy(dtype=np.float64), part["calc_mass"].to_numpy(dtype=np.float64), sure, cal.pre_tol_ppm)
    for row, s in zip(requests, sulfate.tolist()):
        row["sulfate_prob"] = s
    spec, sequence, charge = part["spec_idx"].to_numpy(), part["sequence"].to_numpy(dtype=object), part["charge"].to_numpy()

    def table(of: np.ndarray) -> Any:
        return ext.MatchTable(spec[of].tolist(), sequence[of].tolist(), charge[of].tolist(), pos[of], mass[of])

    own, further = np.flatnonzero(first), np.flatnonzero(~first)
    right = np.where(part["is_target"].to_numpy(dtype=bool), (1.0 - error) * (1.0 - sulfate), 0.0)
    survey, begin, end = ext.elution_peaks(run, spec, part["calc_mass"].to_numpy(dtype=np.float64), charge, cal.pre_shift_ppm, cal.pre_tol_ppm, n_threads)
    peak = elution_groups(peptide_forms(requests), survey, begin, end)
    site_model = learn_sites(run, models, table(own), k[own], fold[own], family[own], peak[own], right[own], n_threads)
    order = np.concatenate([own, further])
    parts = [(table(of), k[of], fold[of], claimed) for of, claimed in ((own, None), (further, unmixed)) if of.size]
    return place_phosphates(run, models, parts, peak[order], right[order], site_model, alanine, [requests[i] for i in order.tolist()], n_threads), site_model.info()


def _phospho_requests(
    df: pd.DataFrame, run_id: str, ph_codes: np.ndarray, cvar: list[tuple[int, str, float]], cstat: list[tuple[str, float]],
) -> list[dict[str, Any]]:
    """One localisation request per row of `df` (phospho-bearing matches only)."""
    ph_set = set(ph_codes.tolist())
    reqs = []
    for row in df.itertuples(index=False):
        fpos, fmass = [], []
        for mp, mt in ((row.mod_pos0, row.mod_type0), (row.mod_pos1, row.mod_type1)):
            if mt == 1:
                fpos.append(int(mp)); fmass.append(15.99491461957)
            elif mt >= 4 and int(mt) not in ph_set and (int(mt) - 4) < len(cvar):
                fpos.append(int(mp)); fmass.append(float(cvar[int(mt) - 4][2]))
        if row.sequence:
            for st_tgt, st_dm in cstat:
                low_st = st_tgt.lower()
                if low_st in ("n-term", "nterm", "^"):
                    fpos.append(0); fmass.append(float(st_dm))
                elif low_st in ("c-term", "cterm", "$"):
                    fpos.append(len(row.sequence) - 1); fmass.append(float(st_dm))
                else:
                    for ri_s, ch_s in enumerate(row.sequence):
                        if ch_s in st_tgt:
                            fpos.append(ri_s); fmass.append(float(st_dm))
        reqs.append({
            "run_id": run_id,
            "spec_idx": int(row.spec_idx),
            "scan_num": int(row.scan_num),
            "sequence": row.sequence,
            "proteins": row.proteins,
            "is_target": bool(row.is_target),
            "pair_id": int(row.pair_id),
            "decoy_rank": int(row.decoy_rank),
            "charge": int(row.charge),
            "k_phospho": int(int(row.mod_type0) in ph_set) + int(int(row.mod_type1) in ph_set),
            "fixed_var_pos": fpos,
            "fixed_var_mass": fmass,
            "base_score": float(row.base_score),
        })
    return reqs


def _dda_spectrum_and_peptide_q(psms: pd.DataFrame, n_decoys: int = _N_DECOYS_PER_TARGET) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute DDA spectrum-level and peptide-level Multi-Knockoff+ q-values with marginal semi and co_isolated stratification."""
    _dda_semi = psms["semi"].to_numpy(dtype=np.uint8) if "semi" in psms.columns else np.zeros(len(psms), dtype=np.uint8)
    _sc_dda = psms["score"].to_numpy(dtype=np.float64)
    _it_dda = psms["is_target"].to_numpy(dtype=bool)
    _sq_dda = _spectrum_level_mk_qvalues(_sc_dda, _it_dda, n_decoys)
    if np.unique(_dda_semi).size > 1:
        for _sv in np.unique(_dda_semi).tolist():
            _ms = _dda_semi == _sv
            _sq_dda[_ms] = np.maximum(_sq_dda[_ms], _spectrum_level_mk_qvalues(_sc_dda[_ms], _it_dda[_ms], n_decoys))
    if "co_isolated" in psms.columns:
        _dda_coiso = psms["co_isolated"].to_numpy(dtype=bool)
        if bool(_dda_coiso.any()) and not bool(_dda_coiso.all()):
            for _cv in (False, True):
                _mc = _dda_coiso == _cv
                _sq_dda[_mc] = np.maximum(_sq_dda[_mc], _spectrum_level_mk_qvalues(_sc_dda[_mc], _it_dda[_mc], n_decoys))

    pep_entity = psms["pair_id"].to_numpy(dtype=np.int64) * (n_decoys + 1) + psms["decoy_rank"].to_numpy(dtype=np.int64)
    pep_q, pep_best_m = collapse_and_fdr(
        _sc_dda,
        _it_dda,
        psms["pair_id"].to_numpy(dtype=np.int64),
        pep_entity,
        n_decoys,
    )
    if np.unique(_dda_semi).size > 1:
        _pq_semi, _ = stratified_collapse_and_fdr(
            _sc_dda, _it_dda, psms["pair_id"].to_numpy(dtype=np.int64), pep_entity, n_decoys, _dda_semi
        )
        pep_q = np.maximum(pep_q, _pq_semi)
    if "co_isolated" in psms.columns and pep_best_m.any():
        _b_idx = np.flatnonzero(pep_best_m)
        _b_co = psms["co_isolated"].to_numpy(dtype=bool)[_b_idx]
        if bool(_b_co.any()) and not bool(_b_co.all()):
            _b_pid = psms["pair_id"].to_numpy(dtype=np.int64)[_b_idx]
            _b_sc = _sc_dda[_b_idx]
            _b_ist = _it_dda[_b_idx]
            _ord_p = np.lexsort((-_b_sc, _b_pid))
            _p_s = _b_pid[_ord_p]
            _first_p = np.concatenate(([True], _p_s[1:] != _p_s[:-1]))
            _u_pid = _p_s[_first_p]
            _u_co = _b_co[_ord_p[_first_p]].astype(np.int8)
            _pair_co = _u_co[np.searchsorted(_u_pid, _b_pid)]
            if np.unique(_pair_co).size > 1:
                _pq_co_b, _ = stratified_mk_qvalues(_b_sc, _b_ist, _b_pid, n_decoys, _pair_co)
                _b_ent = pep_entity[_b_idx]
                _e_ord = np.argsort(_b_ent)
                _e_s = _b_ent[_e_ord]
                _pq_co_all = _pq_co_b[_e_ord][np.searchsorted(_e_s, pep_entity)]
                pep_q = np.maximum(pep_q, _pq_co_all)
    return _sq_dda, pep_q, pep_best_m, pep_entity


def _search_dda_pipeline(
    paths: list[Path],
    fasta_path: Path,
    ox_m: bool,
    phos: bool,
    pala: bool,
    carbam: bool,
    fdr: float,
    flr: float,
    n_threads: int,
    design: pd.DataFrame | None,
    first_run: Any | None = None,
    custom_var_mods: list[tuple[int, str, float]] | None = None,
    custom_static_mods: list[tuple[str, float]] | None = None,
    tmt_kit: str | None = None,
    enzyme: str = "trypsin",
    impurities: dict[str, dict[tuple[int, int], float]] | None = None,
    decoy_seed: int = 0,
) -> CupellaResult:
    t0 = time.perf_counter()
    names, seqs = read_fasta(fasta_path)
    # Single uniform digestion rule: tryptic digest (7..35 aa, <=2 missed cleavages) plus intact
    # admission of any FASTA entry <= 35 aa (deduplicated per shard in chemistry.hpp).
    cvar = list(custom_var_mods or ())
    cstat = list(custom_static_mods or ())
    enz = _parse_enzyme(enzyme)
    enz_name, enz_code = enz[0], enz[1]
    database = _DdaDatabase(names, seqs, enz, ox_m, phos, pala, carbam, cvar, cstat, n_threads, decoy_seed=decoy_seed)
    t_db = time.perf_counter() - t0

    dda_runs: list[dict[str, Any]] = []
    _ph_codes = _phospho_mod_codes(cvar)
    localize = phos or len(set(_ph_codes.tolist())) > 2

    for r_i, p in enumerate(paths):
        run_id = p.stem
        tr0 = time.perf_counter()
        if r_i == 0 and first_run is not None:
            run = first_run
            first_run = None
        else:
            run = _load_run(p, n_threads)
        meta = run.metadata()
        run_fp, _ = _run_content_fingerprint(run, meta)
        is_hr, p5_sp = detect_ms2_resolution(run, meta)
        if run.has_mobility:
            run = sliced(ext, run, False, n_threads)
            meta = run.metadata()
        # Wide exploratory calibration on up to 2500 evenly spaced MS2 spectra, then the calibrated narrow search
        # with full isotope error [-1, 2] and the top five distinct sequences for out-of-fold RT re-ranking.
        p2, cal = database.search(run, is_hr, p5_sp)
        elapsed_r = time.perf_counter() - tr0
        cal_entry = {
            "is_high_res_ms2": cal.is_high_res_ms2,
            "ms2_p5_spacing_da": round(cal.ms2_p5_spacing_da, 5),
            "pre_shift_ppm": round(cal.pre_shift_ppm, 3),
            "pre_sigma_ppm": round(cal.pre_sigma_ppm, 3),
            "pre_tol_ppm": round(cal.pre_tol_ppm, 3),
            "frag_tol_ppm": round(cal.frag_tol_ppm, 3),
            "frag_tol_da": round(cal.frag_tol_da, 5),
            "frag_sigma_da": round(cal.frag_sigma_da, 5),
            "iso_log_prior": [round(float(v), 3) for v in cal.iso_log_prior],
            "n_anchors": int(cal.n_anchors),
            "n_spectra": int(run.n_spectra),
            "n_ms2": int((meta["ms_level"] == 2).sum()),
            "wall_s": round(elapsed_r, 3),
        }
        meta_entry = {
            "run_id": run_id,
            "file": p.name,
            "mode": "dda",
            "n_spectra": int(run.n_spectra),
            "ms1_ppm_mad": float(cal.pre_sigma_ppm),
            "ms2_ppm_mad": float(cal.frag_sigma_ppm if cal.is_high_res_ms2 else cal.frag_sigma_da * 1000.0),
            "is_high_res_ms2": bool(cal.is_high_res_ms2),
            "n_linked_ms3_scans": int(np.sum(np.asarray(meta["parent_spec_idx"]) >= 0)),
        }

        if len(p2["spec_idx"]) == 0:
            dda_runs.append({
                "fp": run_fp, "name": p.name, "path_str": str(p), "run_id": run_id,
                "df": None, "cv_gid": None, "meta": meta_entry, "cal": cal_entry, "ptm": [],
            })
            continue
        rt_range = (float(np.min(meta["rt_min"])), float(np.max(meta["rt_min"]))) if meta["rt_min"].size else (0.0, 1.0)
        df_r, cv_gid_r, rt_model = _dda_match_frame(p2, database, run, run_id, r_i, rt_range, cal, cvar, n_threads)
        del p2
        cal_entry["rt_sigma_min"] = round(float(rt_model.sigma), 4)
        cal_entry["rt_model_valid"] = rt_model.valid
        df_r, cv_gid_r, unmixed, cal_entry["unmixing"], learned = _unmix_run(run, df_r, cv_gid_r, rt_model, database, cal, cvar, n_threads)
        further = df_r["co_isolated"].to_numpy(dtype=bool) if "co_isolated" in df_r else np.zeros(len(df_r), dtype=bool)

        labels = None
        if tmt_kit is not None:
            _tag_mass, _tmt_chs = _TMT_KITS[tmt_kit]
            _shift_tmt = float(cal.frag_shift_ppm) if cal.is_high_res_ms2 else 0.0
            _tmt_mzs = np.asarray([mz_c * (1.0 + _shift_tmt * 1e-6) for _, mz_c in _tmt_chs], dtype=np.float64)
            _rep_tol = min(20.0, float(cal.frag_tol_ppm)) if cal.is_high_res_ms2 else 20.0
            _rep_mat = np.asarray(
                ext.extract_tmt_reporters_cpp(run, df_r["spec_idx"].to_numpy(dtype=np.int32), _tmt_mzs, _rep_tol, 0.0025, n_threads),
                dtype=np.float64,
            )
            # The reporter ions of a spectrum are counted once, for the peptide the instrument selected.
            _rep_mat[further] = 0.0
            labels = read_signals(run, meta, df_r, _rep_mat, _tmt_chs, _tag_mass, cal, n_threads)

        raw_r: list[dict[str, Any]] = []
        if localize:
            m_phos = np.isin(df_r["mod_type0"].to_numpy(), _ph_codes) | np.isin(df_r["mod_type1"].to_numpy(), _ph_codes)
            reqs = _phospho_requests(df_r.iloc[np.flatnonzero(m_phos)], run_id, _ph_codes, cvar, cstat)
            if reqs:
                raw_r, cal_entry["sites"] = _place_dda_phosphates(run, df_r, cv_gid_r, learned, unmixed, cal, database, _ph_codes, pala, reqs, n_threads)
        dda_runs.append({
            "fp": run_fp, "name": p.name, "path_str": str(p), "run_id": run_id,
            "df": df_r, "cv_gid": cv_gid_r, "meta": meta_entry, "cal": cal_entry, "ptm": raw_r, "labels": labels,
        })

    # No later stage opens a digest. Keep only hit-to-protein membership.
    database._partitions = None
    database._pair_ids.parts.clear()
    database._peptide_ids.parts.clear()
    database._op_sizes.clear()
    database._op_proteins.clear()

    # Order runs strictly by spectrum-content fingerprint (filename only breaks byte-identical ties)
    dda_runs.sort(key=lambda r: (r["fp"], r["name"], r["path_str"]))
    all_hits_frames: list[pd.DataFrame] = []
    cv_gid_parts: list[np.ndarray] = []
    run_meta_rows: list[dict[str, Any]] = []
    ptm_rows_all: list[dict[str, Any]] = []
    cal_diags: dict[str, Any] = {}
    run_ids: list[str] = []
    for canon_ri, rec_r in enumerate(dda_runs):
        rid = rec_r["run_id"]
        run_ids.append(rid)
        run_meta_rows.append(rec_r["meta"])
        cal_diags[rid] = rec_r["cal"]
        df_r = rec_r["df"]
        if df_r is not None:
            df_r["run_idx"] = np.int32(canon_ri)
            all_hits_frames.append(df_r)
            cv_gid_parts.append(rec_r["cv_gid"])
        if rec_r["ptm"]:
            canon_tag = f"{canon_ri:08d}"
            for pr in rec_r["ptm"]:
                pr["row"]["_orig_run_id"] = rid
                pr["row"]["_canon_ri"] = canon_ri
                pr["row"]["run_id"] = canon_tag
            ptm_rows_all.extend(rec_r["ptm"])

    if not all_hits_frames:
        return _empty_result("dda", run_meta_rows, {"calibration": cal_diags, "db_build_s": round(t_db, 3)}, design=design)

    psms = pd.concat(all_hits_frames, ignore_index=True)
    X_feat = evidence_matrix(psms)
    psms = psms.drop(columns=[c for c in _WORKING_COLUMNS if c in psms])
    # Group ID for CV: canonical I/L target sequence hash (target & all paired decoys share the same fold as RT!)
    cv_gid_cat = np.concatenate(cv_gid_parts) if len(cv_gid_parts) > 1 else cv_gid_parts[0]
    rescored, res_diag = group_cv_rescore(
        X_feat,
        psms["base_score"].to_numpy(dtype=np.float64),
        psms["is_target"].to_numpy(dtype=bool),
        psms["pair_id"].to_numpy(dtype=np.int64),
        _N_DECOYS_PER_TARGET,
        n_folds=3,
        n_iters=3,
        cv_group_ids=cv_gid_cat,
        n_threads=n_threads,
    )
    own_score, _pep_of_row = np.asarray(rescored, dtype=np.float64), psms["orig_pep_id"].to_numpy(dtype=np.int64)
    odds = MatchOdds(own_score, psms["is_target"].to_numpy(dtype=bool), _pep_of_row, database.search_space(), _N_DECOYS_PER_TARGET, False, n_threads)
    res_diag["protein_prior"] = {"experiment": odds.info}
    psms["own_score"], psms["score"] = own_score, odds(own_score, _pep_of_row)

    _it_dda = psms["is_target"].to_numpy(dtype=bool)
    _sq_dda, pep_q, pep_best_m, pep_entity = _dda_spectrum_and_peptide_q(psms, _N_DECOYS_PER_TARGET)
    psms["spectrum_q"] = _sq_dda
    psms["peptide_q"] = pep_q
    peptides = psms[pep_best_m].sort_values(["peptide_q", "score"], ascending=[True, False])
    best_match = peptides.index.to_numpy()
    peptides = peptides.reset_index(drop=True)

    # Protein-group level picked Multi-Knockoff+ FDR, on what the peptides show by themselves: their prior came from the proteins.
    alone = np.flatnonzero(collapse_and_fdr(own_score, _it_dda, psms["pair_id"].to_numpy(dtype=np.int64), pep_entity, _N_DECOYS_PER_TARGET)[1])
    groups = infer_protein_groups(
        own_score[alone], psms["decoy_rank"].to_numpy(dtype=np.int32)[alone], _pep_of_row[alone].astype(np.int32),
        database.pep_offsets, database.pep_proteins, database.protein_names, _N_DECOYS_PER_TARGET, n_threads, pep_il_seqs=database.target_il_map(_pep_of_row[alone]),
    )
    proteins = groups.table
    member = psms["orig_pep_id"].to_numpy(dtype=np.int64), psms["decoy_rank"].to_numpy(dtype=np.int64)
    psms["protein_group"] = groups.name_of(*member, psms["proteins"])
    psms["protein_q"] = groups.q_of(*member)
    psms["run_protein_q"] = _dda_run_protein_q(psms, len(run_ids), database, n_threads, cohort_groups=groups) if len(run_ids) > 1 else psms["protein_q"]

    # MaxLFQ protein quantification from MS1 precursor log-intensity across runs. A protein group needs the experiment
    # and the run itself behind it: a value in a run rests on evidence of that run.
    label_diag: dict[str, Any] = {}
    label_errors: pd.DataFrame | None = None
    if tmt_kit is not None:
        signals = {ri: rec["labels"] for ri, rec in enumerate(dda_runs) if rec["df"] is not None}
        prot_mat, cnt_mat, label_errors, label_diag = _quantify_labels(psms, signals, run_ids, fdr, tmt_kit, impurities)
        for column in [c for c in psms if c.startswith("tmt_")]:
            peptides[column] = psms[column].to_numpy()[best_match]
        norm_shifts = {rid: 0.0 for rid in run_ids}
    else:
        conf = psms[(psms["is_target"]) & (psms["spectrum_q"] <= fdr) & (psms["protein_q"] <= fdr) & (psms["run_protein_q"] <= fdr) & (psms["ms1_log_int"] > 0.0)].copy()
        prot_mat, cnt_mat, norm_shifts = _quantify_dda_proteins(conf, run_ids)

    run_obs = pd.DataFrame(run_meta_rows).set_index("run_id")
    run_obs["norm_shift_log2"] = run_obs.index.map(lambda r: norm_shifts.get(r, 0.0))
    _attach_design(run_obs, design)

    # Finalize PTM localization strictly post-FDR using canonical run tags for rename-invariant tie-breaking
    if ptm_rows_all:
        # Fu & Qian (2014) subgroup Multi-Knockoff+ FDR on phospho-bearing PSMs so large
        # unmodified pools cannot subsidize false phospho calls into 1% FLR.
        _ph_codes_all = _phospho_mod_codes(cvar)
        _ph_m = np.isin(psms["mod_type0"].to_numpy(), _ph_codes_all) | np.isin(psms["mod_type1"].to_numpy(), _ph_codes_all)
        _ph_df = psms[_ph_m]
        _q_sub = _spectrum_level_mk_qvalues(
            _ph_df["score"].to_numpy(dtype=np.float64),
            _ph_df["is_target"].to_numpy(dtype=bool),
            _N_DECOYS_PER_TARGET,
        )
        _q_eff = np.maximum(_ph_df["spectrum_q"].to_numpy(dtype=np.float64), _q_sub)
        _wrong = np.maximum(
            match_error(psms["score"].to_numpy(dtype=np.float64), psms["is_target"].to_numpy(dtype=bool), _N_DECOYS_PER_TARGET)[_ph_m],
            match_error(_ph_df["score"].to_numpy(dtype=np.float64), _ph_df["is_target"].to_numpy(dtype=bool), _N_DECOYS_PER_TARGET),
        )
        key_q = dict(zip(
            zip(_ph_df["run_idx"].tolist(), _ph_df["spec_idx"].tolist(), _ph_df["pair_id"].tolist()),
            zip(_q_eff.tolist(), _ph_df["score"].tolist(), _wrong.tolist()),
        ))
        for rec in ptm_rows_all:
            row = rec["row"]
            row["spectrum_q"], row["score"], row["match_error"] = key_q.get((row["_canon_ri"], row["spec_idx"], row["pair_id"]), (1.0, 0.0, 1.0))
        loc_rows = finalize_phospho_localization(ptm_rows_all, fdr=fdr, flr=flr)
        for lr_row in loc_rows:
            orig_rid = lr_row.pop("_orig_run_id", None)
            lr_row.pop("_canon_ri", None)
            if orig_rid is not None:
                lr_row["run_id"] = orig_rid
        ptm_df = pd.DataFrame(loc_rows)
    else:
        ptm_df = pd.DataFrame(columns=_EMPTY_PTM_COLS)

    nan_cnt = int(np.isnan(psms["score"].to_numpy()).sum() + np.isnan(psms["spectrum_q"].to_numpy()).sum())
    diag = {
        "mode": "dda",
        "enzyme": enz_name,
        "tryptic_digest": bool(enz_code == 0),
        "n_decoys_per_target": _N_DECOYS_PER_TARGET,
        "n_target_pairs": int(database.n_pairs),
        "n_peptidoforms": int(database.n_peptidoforms),
        "db_build_s": round(t_db, 3),
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "calibration": cal_diags,
        "rescoring": res_diag,
        "converged": bool(res_diag.get("converged", True)),
        "nan_count": nan_cnt,
        "inf_count": int(np.isinf(psms["score"].to_numpy()).sum() + np.isinf(psms["spectrum_q"].to_numpy()).sum()),
        "cap_hit": not bool(res_diag.get("converged", True)),
        "hgb_cap_hit": bool(res_diag.get("hgb_cap_hit", False)),
        "fdr_target": float(fdr),
        "flr_target": float(flr),
    }
    if tmt_kit is not None:
        diag["labels"] = label_diag
    return CupellaResult(
        mode="dda", psms=psms, peptides=peptides, proteins=proteins,
        ptm_sites=ptm_df, protein_matrix=prot_mat, precursor_counts=cnt_mat,
        run_metadata=run_obs, diagnostics=diag, protein_errors=label_errors,
    )


def _dda_run_protein_q(
    psms: pd.DataFrame, n_runs: int, database: _DdaDatabase, n_threads: int, cohort_groups: Any | None = None
) -> np.ndarray:
    """Protein-group q-value of every match from the evidence of its own run alone (one competition per run)."""
    m = _N_DECOYS_PER_TARGET
    run = psms["run_idx"].to_numpy(dtype=np.int64)
    score, is_t = psms["own_score"].to_numpy(dtype=np.float64), psms["is_target"].to_numpy(dtype=bool)
    pair, rank = psms["pair_id"].to_numpy(dtype=np.int64), psms["decoy_rank"].to_numpy(dtype=np.int32)
    peptide = psms["orig_pep_id"].to_numpy(dtype=np.int32)
    out = np.ones(len(psms), dtype=np.float64)
    for r in range(n_runs):
        k = np.flatnonzero(run == r)
        if k.size == 0:
            continue
        _, best = collapse_and_fdr(score[k], is_t[k], pair[k], pair[k] * (m + 1) + rank[k], m)
        b = k[best]
        groups = infer_protein_groups(score[b], rank[b], peptide[b], database.pep_offsets, database.pep_proteins, database.protein_names, m, n_threads, pep_il_seqs=database.target_il_map(peptide[b]))
        out[k] = groups.attested_q_of(peptide[k], rank[k], cohort_groups) if cohort_groups is not None else groups.q_of(peptide[k], rank[k])
    return out


def _quantify_labels(
    psms: pd.DataFrame, signals: dict[int, Any], run_ids: list[str], fdr: float, kit: str, impurities: dict[str, dict[tuple[int, int], float]] | None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Proteins x channels of every run: log2 amounts, matches with a reporter ion there, and standard errors of the log2 amounts.

    `psms` gets the reporter signals freed of neighbouring channels, and the share of them that co-isolated peptides gave."""
    tag_mass, channels = _TMT_KITS[kit]
    names = [name for name, _ in channels]
    confident = (psms["is_target"] & (psms["spectrum_q"] <= fdr) & (psms["protein_q"] <= fdr) & (psms["run_protein_q"] <= fdr)).to_numpy(dtype=bool)
    group, group_names = pd.factorize(psms["protein_group"].astype(str))
    precursor = psms.groupby(["orig_pep_id", "charge", "mod_type0", "mod_pos0", "mod_type1", "mod_pos1"], sort=False).ngroup().to_numpy(dtype=np.int64)
    run = psms["run_idx"].to_numpy(dtype=np.int64)
    reporter, foreign = np.zeros((len(psms), len(names))), np.full(len(psms), np.nan)
    tables: list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = []
    diag: dict[str, Any] = {}
    for ri, rid in enumerate(run_ids):
        columns = names if len(run_ids) == 1 else [f"{rid}__{name}" for name in names]
        rows = np.flatnonzero(run == ri)
        empty = pd.DataFrame(index=pd.Index([], dtype=object), columns=columns, dtype=np.float64)
        if rows.size == 0:
            tables.append((empty, empty, empty))
            continue
        found = quantify_labels(signals[ri], confident[rows], group[rows], precursor[rows], channels, tag_mass, impurities)
        reporter[rows], foreign[rows] = found.reporter, found.foreign
        diag[rid] = found.info
        some = rows[confident[rows]]
        seen = np.zeros((group_names.size, len(names)))
        np.add.at(seen, group[some], signals[ri].reporter[confident[rows]] > 0.0)
        seen = seen[found.protein]
        with np.errstate(divide="ignore", invalid="ignore"):
            level = np.where((seen > 0) & (found.amount > 0.0), np.log2(found.amount), np.nan)
            error = np.where(np.isfinite(level), found.error, np.nan)
        index = pd.Index(group_names[found.protein], dtype=object)
        tables.append(tuple(pd.DataFrame(x, index=index, columns=columns) for x in (level, seen.astype(np.int64), error)))      # type: ignore[arg-type]
    for i, name in enumerate(names):
        psms[f"tmt_{name}"] = reporter[:, i]
    psms["tmt_foreign_share"] = foreign
    all_groups = pd.Index(np.unique(group_names[group[confident]].astype(str)) if confident.any() else [], dtype=object)
    amounts, counts, errors = (pd.concat(t, axis=1).reindex(all_groups) for t in zip(*tables))
    counts = counts.fillna(0).astype(np.int64)
    for t in (amounts, counts, errors):
        t.index.name = "protein_group"
    if len(amounts) > 0:
        amounts, shifts = delayed_normalize_runs(amounts)
        for ri, rid in enumerate(run_ids):
            if rid in diag:
                diag[rid]["channel_shift_log2"] = {name: round(float(shifts.get(name if len(run_ids) == 1 else f"{rid}__{name}", 0.0)), 4) for name in names}
    return amounts, counts, errors, diag


def _quantify_dda_proteins(conf: pd.DataFrame, run_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    if conf.empty:
        return pd.DataFrame(index=pd.Index([], name="protein_group"), columns=run_ids), pd.DataFrame(index=pd.Index([], name="protein_group"), columns=run_ids), {r: 0.0 for r in run_ids}
    conf = conf.copy()
    conf["prec_key"] = conf["sequence"].astype(str) + "_" + conf["charge"].astype(str) + "_" + conf["n_mods"].astype(str)
    conf["raw_i"] = np.expm1(np.clip(conf["ms1_log_int"].to_numpy(dtype=np.float64), 0.0, 40.0))
    # Best MS1 intensity per (protein_group, prec_key, run_id)
    agg = conf.groupby(["protein_group", "prec_key", "run_id"], as_index=False)["raw_i"].max()
    agg["log2_i"] = np.log2(np.maximum(1.0, agg["raw_i"]))
    run_pos = {r: i for i, r in enumerate(run_ids)}
    n_runs = len(run_ids)

    agg_s = agg.sort_values(["protein_group", "prec_key", "run_id"], kind="mergesort")
    pg_arr = agg_s["protein_group"].to_numpy()
    pk_arr = agg_s["prec_key"].to_numpy()
    ri_arr = agg_s["run_id"].map(run_pos).to_numpy(dtype=np.int32)
    lv_arr = agg_s["log2_i"].to_numpy(dtype=np.float64)
    n_agg = pg_arr.size
    cuts = np.flatnonzero(pg_arr[1:] != pg_arr[:-1]) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [n_agg]))
    prot_vals = {}
    prot_cnts = {}
    for s0, s1 in zip(starts.tolist(), ends.tolist()):
        pg = pg_arr[s0]
        if n_runs == 1:
            M = lv_arr[s0:s1, None]
            prot_vals[pg] = maxlfq_rollup(M)
            prot_cnts[pg] = np.array([int(np.isfinite(lv_arr[s0:s1]).sum())], dtype=np.int32)
        else:
            pks = pk_arr[s0:s1]
            p_pos: dict[str, int] = {}
            for pr in pks.tolist():
                if pr not in p_pos:
                    p_pos[pr] = len(p_pos)
            M = np.full((len(p_pos), n_runs), np.nan, dtype=np.float64)
            for k in range(s0, s1):
                M[p_pos[pk_arr[k]], ri_arr[k]] = lv_arr[k]
            prot_vals[pg] = maxlfq_rollup(M)
            prot_cnts[pg] = np.sum(np.isfinite(M), axis=0).astype(np.int32)

    df_mat = pd.DataFrame.from_dict(prot_vals, orient="index", columns=run_ids)
    df_mat.index.name = "protein_group"
    df_cnt = pd.DataFrame.from_dict(prot_cnts, orient="index", columns=run_ids)
    df_cnt.index.name = "protein_group"
    df_norm, shifts = delayed_normalize_runs(df_mat)
    return df_norm, df_cnt, shifts


def _fit_smooth_monotone_curve(xa: np.ndarray, ya: np.ndarray, rt_min: float, rt_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Huber-reweighted, Gaussian-kernel-smoothed monotone curve with nonnegative tail extrapolation."""
    ux, inv = np.unique(xa, return_inverse=True)
    if ux.size < 6:
        mv = float(np.median(ya))
        return np.array([float(xa[0]), float(xa[-1])]), np.array([mv, mv])
    cnt = np.bincount(inv).astype(np.float64)
    uy = np.bincount(inv, weights=ya) / np.maximum(1.0, cnt)
    res = isotonic_regression(uy, weights=cnt, increasing=True)
    resid = ya - np.interp(xa, ux, res.x)
    sig0 = max(0.2, 1.4826 * float(np.median(np.abs(resid))))
    w = np.minimum(1.0, 1.5 * sig0 / np.maximum(np.abs(resid), 1e-6))
    uw = np.bincount(inv, weights=w)
    uy2 = np.bincount(inv, weights=ya * w) / np.maximum(1e-12, uw)
    res2 = isotonic_regression(uy2, weights=uw, increasing=True)
    xlo, xhi = float(ux[0]), float(ux[-1])
    xspan = max(1e-6, xhi - xlo)
    n_grid = 256
    gx = np.linspace(xlo, xhi, n_grid)
    gy = np.interp(gx, ux, res2.x)
    bw = max(0.015 * xspan, 0.5 * xspan / np.sqrt(max(16.0, float(xa.size))))
    dx = xspan / (n_grid - 1)
    kr = max(1, min(64, int(np.ceil(3.0 * bw / dx))))
    kd = np.arange(-kr, kr + 1, dtype=np.float64) * dx
    kern = np.exp(-0.5 * (kd / bw) ** 2)
    kern /= kern.sum()
    gy_sm = np.convolve(np.pad(gy, kr, mode="edge"), kern, mode="valid")
    k_edge = max(4, n_grid // 12)
    s_lo = max(0.0, float((gy_sm[k_edge] - gy_sm[0]) / max(1e-6, gx[k_edge] - gx[0])))
    s_hi = max(0.0, float((gy_sm[-1] - gy_sm[-1 - k_edge]) / max(1e-6, gx[-1] - gx[-1 - k_edge])))
    pad_x = 0.5 * xspan
    xk = np.concatenate(([xlo - pad_x], gx, [xhi + pad_x]))
    yk = np.concatenate(([max(rt_min, gy_sm[0] - s_lo * pad_x)], gy_sm, [min(rt_max, gy_sm[-1] + s_hi * pad_x)]))
    yk = np.maximum.accumulate(yk)
    return xk, yk


def _mobility_arguments(model: MobilityModel | None, window: tuple[np.ndarray, np.ndarray] | None, n: int) -> tuple[Any, Any, float, float]:
    """Mobility windows of all library entries for the C++ core; everything, as long as the model knows nothing."""
    if model is None:
        return None, None, 0.0, 0.0
    lo, hi = window if window is not None else (np.zeros(n, dtype=np.float32), np.full(n, np.inf, dtype=np.float32))
    return lo, hi, model.scatter, model.slice


def _side_by_side(*parts: np.ndarray | None) -> np.ndarray | None:
    there = [p for p in parts if p is not None]
    return None if not there else np.hstack(there)


@dataclass
class _DiaRTModel:
    """Monotone iRT alignment plus optional permutation-invariant Huber-Ridge AA-composition residual."""
    base: MonotoneRTModel
    mu_s: np.ndarray | None = None
    inv_sd_s: np.ndarray | None = None
    beta: np.ndarray | None = None
    bias: float = 0.0
    sigma_rt: float = 10.0
    valid: bool = False
    tail_half_min: float = 0.0

    def predict_pairs(
        self, pair_irt: np.ndarray, pair_feats: np.ndarray | ext.DiaRtRows | None = None,
        n_threads: int = 1, indices: np.ndarray | None = None,
    ) -> np.ndarray:
        if indices is not None and isinstance(pair_feats, np.ndarray):
            pair_feats = pair_feats[indices]
            indices = None
        if self.base.valid and self.base.x_knots.size >= 2 and pair_irt.size >= 8192:
            return np.asarray(ext.predict_dia_rt(
                pair_irt, self.base.x_knots, self.base.y_knots,
                pair_feats, self.mu_s, self.inv_sd_s, self.beta,
                float(self.bias), float(self.base.rt_min), float(self.base.rt_max),
                int(max(1, n_threads)), indices,
            ), dtype=np.float64)
        pred = self.base.predict(pair_irt)
        if self.beta is not None and pair_feats is not None and self.mu_s is not None and self.inv_sd_s is not None:
            if isinstance(pair_feats, ext.DiaRtRows):
                pair_feats = pair_feats[indices if indices is not None else np.arange(pair_irt.size)]
            z = np.clip((pair_feats - self.mu_s) * self.inv_sd_s, -8.0, 8.0)
            pred = pred + np.asarray(ext.det_matvec_f64(np.ascontiguousarray(z, dtype=np.float64), np.ascontiguousarray(self.beta, dtype=np.float64), float(self.bias), int(max(1, n_threads))), dtype=np.float64)
        return np.clip(pred, self.base.rt_min, self.base.rt_max)

    def window_pairs(self, pair_irt: np.ndarray, pair_feats: np.ndarray | ext.DiaRtRows | None = None, n_sigma: float = 5.0, n_threads: int = 1, peak: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Where to look for peaks: `n_sigma` standard deviations of the predicted time around it, or of an elution peak (`peak`, minutes) where that is wider."""
        if not self.valid:
            return (
                np.full(pair_irt.shape, self.base.rt_min, dtype=np.float32),
                np.full(pair_irt.shape, self.base.rt_max, dtype=np.float32),
            )
        pred = self.predict_pairs(pair_irt, pair_feats, n_threads=n_threads)
        half = max(n_sigma * peak, n_sigma * self.sigma_rt, self.tail_half_min)
        lo = np.clip(pred - half, self.base.rt_min, self.base.rt_max).astype(np.float32)
        hi = np.clip(pred + half, self.base.rt_min, self.base.rt_max).astype(np.float32)
        return lo, hi


def _fit_huber_ridge(Zt: np.ndarray, r: np.ndarray, lam: float, sig: float) -> tuple[np.ndarray, float]:
    b_arr, b0 = ext.det_fit_huber_ridge(
        np.ascontiguousarray(Zt, dtype=np.float64),
        np.ascontiguousarray(r, dtype=np.float64),
        float(lam),
        float(max(1e-6, sig)),
    )
    return np.asarray(b_arr, dtype=np.float64), float(b0)


def _fit_dia_rt_model(
    irt: np.ndarray,
    rt_obs: np.ndarray,
    rt_min: float,
    rt_max: float,
    seq_feats: np.ndarray | None = None,
    finest: float = 1e-3,
) -> _DiaRTModel:
    """Fit smooth monotone RT + inner-CV permutation-invariant Huber-Ridge residual (OOF MAD scale). No time is known better than `finest`, the time from
    one spectrum of an isolation window to the next."""
    irt = np.asarray(irt, dtype=np.float64)
    rt_obs = np.asarray(rt_obs, dtype=np.float64)
    ok = np.isfinite(irt) & np.isfinite(rt_obs)
    if int(ok.sum()) < 20 or float(np.std(irt[ok])) < 1e-6:
        bm = MonotoneRTModel(np.array([0.0, 1.0]), np.array([rt_min, rt_max]), max(1.0, 0.5 * (rt_max - rt_min)), rt_min, rt_max, False)
        return _DiaRTModel(bm, sigma_rt=bm.sigma_rt, valid=False)

    x = irt[ok]
    y = rt_obs[ok]
    S = seq_feats[ok] if seq_feats is not None else None
    ord_i = np.argsort(x, kind="mergesort")
    x, y = x[ord_i], y[ord_i]
    if S is not None:
        S = S[ord_i]

    xk, yk = _fit_smooth_monotone_curve(x, y, rt_min, rt_max)
    # 5-fold rank-stratified OOF residuals for base monotone curve
    n = x.size
    if n >= 40:
        oof_base = np.empty(n, dtype=np.float64)
        fid = np.arange(n) % 5
        for k in range(5):
            vm = fid == k
            fx, fy = _fit_smooth_monotone_curve(x[~vm], y[~vm], rt_min, rt_max)
            oof_base[vm] = np.interp(x[vm], fx, fy)
        sig_base = max(finest, 1.4826 * float(np.median(np.abs(y - oof_base))))
    else:
        oof_base = np.interp(x, xk, yk)
        sig_base = max(finest, 1.4826 * float(np.median(np.abs(y - oof_base))))

    span = max(1e-6, rt_max - rt_min)
    valid_base = bool(sig_base < 0.45 * span)
    bm = MonotoneRTModel(xk, yk, sig_base, rt_min, rt_max, valid_base)
    if not valid_base or S is None or n < 120:
        _th0 = min(float(np.percentile(np.abs(y - oof_base), 99.5)), 16.0 * sig_base) if (valid_base and n >= 200) else 0.0
        return _DiaRTModel(bm, sigma_rt=sig_base, valid=valid_base, tail_half_min=_th0)

    # Select Huber-Ridge penalty strictly via 3-fold OOF MAD; keep Ridge ONLY if it genuinely beats base!
    mu_s = np.mean(S, axis=0)
    sd_s = np.std(S, axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        inv_sd_s = np.where(sd_s > 1e-6, 1.0 / sd_s, 0.0)
    Z_all = np.clip((S - mu_s) * inv_sd_s, -8.0, 8.0)
    r_oof = y - oof_base
    fid3 = np.arange(n) % 3
    best_lam: float | None = None
    best_sig = sig_base
    for lam in (10.0, 40.0, 150.0, 600.0, 2500.0):
        pred_r = np.empty(n, dtype=np.float64)
        for k in range(3):
            vm = fid3 == k
            bk, b0 = _fit_huber_ridge(Z_all[~vm], r_oof[~vm], lam, sig_base)
            pred_r[vm] = np.asarray(ext.det_matvec_f64(np.ascontiguousarray(Z_all[vm], dtype=np.float64), bk, float(b0), 1), dtype=np.float64)
        sig_c = max(finest, 1.4826 * float(np.median(np.abs(r_oof - pred_r))))
        if sig_c < best_sig * 0.99:
            best_sig = sig_c
            best_lam = lam

    if best_lam is None:
        _th = min(float(np.percentile(np.abs(r_oof), 99.5)), 16.0 * sig_base) if n >= 200 else 0.0
        return _DiaRTModel(bm, sigma_rt=sig_base, valid=True, tail_half_min=_th)
    beta, bias = _fit_huber_ridge(Z_all, r_oof, best_lam, sig_base)
    _zb_all = np.asarray(ext.det_matvec_f64(np.ascontiguousarray(Z_all, dtype=np.float64), beta, float(bias), 1), dtype=np.float64)
    _th2 = min(float(np.percentile(np.abs(r_oof - _zb_all), 99.5)), 16.0 * best_sig) if n >= 200 else 0.0
    return _DiaRTModel(bm, mu_s=mu_s, inv_sd_s=inv_sd_s, beta=beta, bias=bias, sigma_rt=best_sig, valid=True, tail_half_min=_th2)


def _best_peak_indices(
    indices: np.ndarray,
    scores: np.ndarray,
    peak_rank: np.ndarray,
    entity_key: np.ndarray,
    contiguous: bool = False,
) -> np.ndarray:
    """Deterministically select single best peak per entity_key (tie-break: smallest peak_rank)."""
    n = indices.size
    if n <= 1:
        return indices
    if contiguous:
        return np.asarray(ext.best_peak_contiguous(
            np.ascontiguousarray(indices, dtype=np.int32),
            np.ascontiguousarray(scores, dtype=np.float64),
            np.ascontiguousarray(peak_rank, dtype=np.int32),
            np.ascontiguousarray(entity_key, dtype=np.int64),
        ), dtype=indices.dtype)
    ek = entity_key[indices]
    sc = scores[indices]
    pr = peak_rank[indices]
    ord_i = np.lexsort((pr, -sc, ek))
    ek_s = ek[ord_i]
    first = np.concatenate(([True], ek_s[1:] != ek_s[:-1]))
    return indices[ord_i[first]]


def _delta_rank_peak_contiguous(
    scores: np.ndarray,
    entity_key: np.ndarray,
) -> np.ndarray:
    """Compute score gap vs best rival peak of the same precursor in O(N) for contiguous entities."""
    return ext.peak_gaps(scores, entity_key)


def _fast_mk_qvalues(
    scores: np.ndarray,
    is_target: np.ndarray,
    pair_ids: np.ndarray,
    m: int,
    n_pairs_u: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    if scores.size >= 10000 and n_pairs_u > 0:
        return ext.multi_knockoff_paired_dense(
            np.ascontiguousarray(scores, dtype=np.float64),
            np.ascontiguousarray(is_target, dtype=np.uint8),
            np.ascontiguousarray(pair_ids, dtype=np.int64),
            int(n_pairs_u), int(m),
        )
    return multi_knockoff_qvalues(scores, is_target, pair_ids, m)


def _fast_collapse_and_fdr(
    scores: np.ndarray,
    is_target: np.ndarray,
    pair_ids: np.ndarray,
    entity_keys: np.ndarray,
    m: int,
    n_entities: int = 0,
    n_pairs_u: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    if scores.size >= 10000 and n_entities > 0 and n_pairs_u > 0:
        return ext.collapse_and_mk_q_dense(
            np.ascontiguousarray(scores, dtype=np.float64),
            np.ascontiguousarray(is_target, dtype=np.uint8),
            np.ascontiguousarray(pair_ids, dtype=np.int64),
            np.ascontiguousarray(entity_keys, dtype=np.int64),
            int(n_entities), int(n_pairs_u), int(m),
        )
    return collapse_and_fdr(scores, is_target, pair_ids, entity_keys, m)


def _uniform_subsample(arr: np.ndarray, cap: int) -> np.ndarray:
    """Deterministic golden-ratio Weyl stratified subsample: strictly increasing (0 duplicates for all n > cap), avoiding systematic integer-period aliasing."""
    n = int(arr.size)
    if cap <= 0 or n <= cap:
        return arr
    k = np.arange(cap, dtype=np.int64)
    lo = (k * n) // cap
    hi = ((k + 1) * n) // cap
    u = (k.astype(np.float64) * 0.6180339887498949) % 1.0
    idx = lo + np.floor(u * (hi - lo).astype(np.float64)).astype(np.int64)
    return arr[idx]


def _hgb_unique_base_cols(X_f32: np.ndarray) -> np.ndarray | None:
    """Return sorted column indices keeping col 0 and removing exact-constant or exact-bitwise-duplicate
    earlier columns across all rows of float32 X_f32 (returns None if all columns are retained).
    Keeping col 0 preserves the root histogram sum; bitwise uint32 comparison keeps +/-0.0 distinct."""
    n, d = X_f32.shape
    if n < 2 or d < 2 or not X_f32.flags.c_contiguous or X_f32.dtype != np.float32:
        return None
    u = X_f32.view(np.uint32)
    step = max(1, n // 4096)
    us = u[::step]
    s_hash: dict[bytes, list[int]] = {us[:, 0].tobytes(): [0]}
    keep = [0]
    for j in range(1, d):
        sj = us[:, j]
        if bool(np.all(sj == sj[0])) and bool(np.all(u[:, j] == u[0, j])):
            continue
        key = sj.tobytes()
        is_dup = False
        for i in s_hash.get(key, ()):
            if np.array_equal(u[:, i], u[:, j]):
                is_dup = True
                break
        if not is_dup:
            s_hash.setdefault(key, []).append(j)
            keep.append(j)
    if len(keep) == d:
        return None
    return np.asarray(keep, dtype=np.intp)


def _score_hgb_indexed(
    clf: Any,
    trees: tuple[Any, ...] | None,
    X_f32: np.ndarray,
    X_dyn: np.ndarray,
    idx: np.ndarray,
    n_threads: int,
    keep_base: np.ndarray | None = None,
) -> np.ndarray:
    del clf, keep_base
    if trees is None:
        raise ValueError("_score_hgb_indexed requires compiled C++20 HistGBDT trees")
    return np.asarray(ext.score_hgb_trees_indexed(
        X_f32, X_dyn, np.ascontiguousarray(idx, dtype=np.int32), *trees, int(n_threads),
    ), dtype=np.float64)


def _build_pa_large_str(items: Sequence[str]) -> Any:
    try:
        import pyarrow as pa  # type: ignore
        return pa.array(items, type=pa.large_string())
    except ImportError:
        return np.asarray(items, dtype=object)


def _take_str_series(arr: Any, idx: np.ndarray) -> Any:
    if isinstance(arr, np.ndarray):
        return arr[idx]
    return pd.arrays.ArrowExtensionArray(arr.take(idx))


_DIA_STAG_COLS = frozenset((
    "stag_area_ratio", "stag_med_ratio", "stag_spec_cos",
    "stag_log_ratio_mad", "stag_trace_corr", "stag_demux_frac",
))

_DIA_ABS_PPM_COLS = frozenset((
    "frag_rms_err", "frag_w_abs_ppm", "frag_abs_med_ppm",
    "abs_ms1_z", "all_w_abs_ppm", "sec_w_abs_ppm", "xby_ppm_rms",
    "frag_mass_ll", "all_frag_mass_ll", "frag_tight_frac",
))



def _sanov_mk_mask(
    scores: np.ndarray,
    is_t: np.ndarray,
    pid: np.ndarray,
    win: np.ndarray,
    q: np.ndarray,
    m: int,
    alpha: float = 0.01,
) -> np.ndarray:
    """Target pair-winner indices passing Sanov-KL pure-null FWER (<= alpha^2) and variance-matched MK+ q <= sqrt(alpha^2 + 1/(m^2*k))."""
    w_all = np.flatnonzero(win)
    if w_all.size == 0:
        return w_all
    w_ord = w_all[np.lexsort((pid[w_all], is_t[w_all].astype(np.int8), -scores[w_all]))]
    t_flag = is_t[w_ord]
    if not t_flag.any():
        return np.empty(0, dtype=np.int64)
    k_cum = np.cumsum(t_flag, dtype=np.float64)
    d_cum = np.cumsum(~t_flag, dtype=np.float64)
    tw = w_ord[t_flag]
    k_arr = k_cum[t_flag]
    d_arr = d_cum[t_flag]
    n_tot = k_arr + d_arr
    p0 = 1.0 / (float(m) + 1.0)
    phat = np.clip(k_arr / n_tot, 1e-12, 1.0 - 1e-12)
    kl = np.where(
        phat > p0,
        n_tot * (phat * np.log(phat / p0) + (1.0 - phat) * np.log((1.0 - phat) / (1.0 - p0))),
        0.0,
    )
    kl_thr = -2.0 * math.log(max(1e-12, alpha))
    eb_thr = np.sqrt(alpha * alpha + 1.0 / (float(m * m) * k_arr))
    ok = np.flatnonzero((kl >= kl_thr) & (q[tw] <= eb_thr))
    return tw[: int(ok[-1]) + 1] if ok.size > 0 else np.empty(0, dtype=np.int64)


def _mk_eb_positives(
    scores: np.ndarray,
    is_t: np.ndarray,
    pid: np.ndarray,
    m: int,
    n_pairs_dense: int,
    alpha: float = 0.01,
) -> np.ndarray:
    """Continuous finite-sample Multi-Knockoff+ positive discovery indices at target FDP alpha."""
    q, win = _fast_mk_qvalues(scores, is_t, pid, m, n_pairs_dense)
    return _sanov_mk_mask(scores, is_t, pid, win, q, m, alpha=alpha)


def _mk_eb_collapsed_mask(
    scores: np.ndarray,
    is_t: np.ndarray,
    pid: np.ndarray,
    entity_key: np.ndarray,
    m: int,
    n_entities: int,
    n_pairs_dense: int,
    alpha: float = 0.01,
) -> np.ndarray:
    """Entity-collapsed finite-sample Multi-Knockoff+ boolean discovery mask at target FDP alpha."""
    q, bm = _fast_collapse_and_fdr(scores, is_t, pid, entity_key, m, n_entities, n_pairs_dense)
    out = np.zeros(scores.size, dtype=bool)
    b_idx = np.flatnonzero(bm)
    if b_idx.size == 0:
        return out
    # Among entity-collapsed best rows, pair winners are rows whose q < 1.0 (or decoy winners reconstructed via _fast_mk_qvalues)
    q_b, win_b = _fast_mk_qvalues(scores[b_idx], is_t[b_idx], pid[b_idx], m, n_pairs_dense)
    sel = _sanov_mk_mask(scores[b_idx], is_t[b_idx], pid[b_idx], win_b, q_b, m, alpha=alpha)
    out[b_idx[sel]] = True
    return out


def _fast_pass1_oof_anchors(
    h1: dict[str, Any],
    feat_names: list[str],
    is_t1: np.ndarray,
    pid1: np.ndarray,
    pidx1: np.ndarray,
    m: int,
    n_threads: int,
    rt_z1: np.ndarray | None = None,
    shift_invariant: bool = False,
    seed_log: dict | None = None,
) -> np.ndarray:
    """Strictly out-of-fold Empirical-Bayes Multi-Knockoff+ Pass-1 anchor selection (zero count/RT-weight thresholds)."""
    n = pidx1.size
    if n < 2:
        return np.zeros(n, dtype=bool)
    _np_u = int(pid1.max()) + 1
    _ne_u = int(pidx1.max()) + 1
    folds = (((pid1.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)) & np.uint64(1)).astype(np.int32)

    raw_r = h1["rank_score"].astype(np.float64)
    X_f32 = h1["X_base"]
    d_b = X_f32.shape[1]
    fidx_p1 = {nm: i for i, nm in enumerate(feat_names)}
    i_cos_coel = fidx_p1.get("lib_cos_coel", -1)
    i_coel_p = fidx_p1.get("coel_p_wmean", -1)
    raw_c: np.ndarray | None = None
    if i_cos_coel >= 0 and i_coel_p >= 0:
        raw_c = X_f32[:, i_cos_coel].astype(np.float64) * X_f32[:, i_coel_p].astype(np.float64)

    if rt_z1 is not None:
        rt_nll = 1.5 * np.log1p(0.5 * rt_z1 * rt_z1)
        sc0 = raw_r - rt_nll
        sc_coel = (
            raw_c - (robust_mad(raw_c, floor=1e-4) / robust_mad(raw_r, floor=0.1)) * rt_nll
            if raw_c is not None
            else None
        )
        X_dyn = np.column_stack([
            (rt_z1 / (1.0 + rt_z1)).astype(np.float32),
            np.log1p(rt_z1).astype(np.float32),
        ])
    else:
        sc0 = raw_r
        sc_coel = raw_c
        X_dyn = np.empty((n, 0), dtype=np.float32)

    anch = _mk_eb_collapsed_mask(sc0, is_t1, pid1, pidx1, m, _ne_u, _np_u)
    if sc_coel is not None:
        anch_c = _mk_eb_collapsed_mask(sc_coel, is_t1, pid1, pidx1, m, _ne_u, _np_u)
        _nr, _nc = int(anch.sum()), int(anch_c.sum())
        if _nc > _nr:
            anch = anch_c
        if seed_log is not None:
            seed_log.update({"rank_n": _nr, "coel_n": _nc, "winner": "coel" if _nc > _nr else "rank"})

    d_d = X_dyn.shape[1]
    mask_cols = np.array([c in _DIA_ABS_PPM_COLS for c in feat_names], dtype=bool) if shift_invariant else None
    oof = np.zeros(n, dtype=np.float64)
    pr1 = h1["peak_rank"]
    all_ok = True
    for f in (0, 1):
        tr_idx = np.flatnonzero(folds != f).astype(np.int32)
        va_idx = np.flatnonzero(folds == f).astype(np.int32)
        if tr_idx.size < 2 or va_idx.size == 0:
            all_ok = False
            break
        tr_best = _best_peak_indices(tr_idx, sc0, pr1, pidx1, contiguous=True)
        pos = tr_best[_mk_eb_positives(sc0[tr_best], is_t1[tr_best], pid1[tr_best], m, _np_u)]
        if sc_coel is not None:
            tr_best_c = _best_peak_indices(tr_idx, sc_coel, pr1, pidx1, contiguous=True)
            pos_c = tr_best_c[_mk_eb_positives(sc_coel[tr_best_c], is_t1[tr_best_c], pid1[tr_best_c], m, _np_u)]
            if seed_log is not None:
                seed_log.setdefault("folds", []).append({"fold": int(f), "rank_n": int(pos.size), "coel_n": int(pos_c.size), "winner": "coel" if pos_c.size > pos.size else "rank"})
            if pos_c.size > pos.size:
                tr_best, pos = tr_best_c, pos_c

        neg = tr_best[~is_t1[tr_best]]
        if pos.size == 0 or neg.size == 0:
            all_ok = False
            break
        neg_fit = _uniform_subsample(neg, 120000)
        nw = float(neg.size) / float(neg_fit.size)
        fit_idx = np.concatenate((pos, neg_fit)).astype(np.int32)
        y_fit = np.empty(fit_idx.size, dtype=np.float32)
        y_fit[: pos.size] = 1.0
        y_fit[pos.size :] = 0.0
        st = _uniform_subsample(tr_best, 60000)
        mu_b = np.mean(X_f32[st], axis=0, dtype=np.float64)
        sd_b = np.std(X_f32[st], axis=0, dtype=np.float64)
        if d_d > 0:
            mu_d = np.mean(X_dyn[st], axis=0, dtype=np.float64)
            sd_d = np.std(X_dyn[st], axis=0, dtype=np.float64)
            mu = np.ascontiguousarray(np.concatenate((mu_b, mu_d)), dtype=np.float64)
            sd = np.concatenate((sd_b, sd_d))
        else:
            mu = np.ascontiguousarray(mu_b, dtype=np.float64)
            sd = sd_b
        with np.errstate(divide='ignore', invalid='ignore'):
            inv_sd = np.ascontiguousarray(np.where(sd > 1e-8, 1.0 / sd, 0.0), dtype=np.float64)
        if mask_cols is not None:
            inv_sd[:d_b][mask_cols] = 0.0
        th0 = np.zeros(d_b + d_d + 1, dtype=np.float64)
        th, _, _ = ext.fit_l2_logistic_irls_indexed(X_f32, X_dyn, fit_idx, y_fit, mu, inv_sd, 50.0, th0, 14, n_threads, nw)
        rv = ext.score_linear_indexed(X_f32, X_dyn, va_idx, mu, inv_sd, th, n_threads)
        rd = ext.score_linear_indexed(X_f32, X_dyn, _uniform_subsample(neg_fit, 40000), mu, inv_sd, th, n_threads)
        dm = float(np.median(rd))
        dd = max(1e-3, 1.4826 * float(np.median(np.abs(rd - dm))))
        oof[va_idx] = (rv - dm) / dd

    if not all_ok:
        return anch
    anch_o = _mk_eb_collapsed_mask(oof, is_t1, pid1, pidx1, m, _ne_u, _np_u)
    return anch_o if int(anch_o.sum()) > int(anch.sum()) else anch


def _dia_group_cv_rescore_and_pick(
    X_base: np.ndarray,
    delta_rank_peak: np.ndarray,
    feat_names: list[str],
    is_staggered: np.ndarray,
    base_score: np.ndarray,
    is_target: np.ndarray,
    pair_id: np.ndarray,
    entity_key: np.ndarray,
    peak_rank: np.ndarray,
    run_idx: np.ndarray,
    rt_apex: np.ndarray,
    fwhm_scans: np.ndarray,
    pair_irt: np.ndarray,
    pair_rt_feats: np.ndarray | ext.DiaRtRows,
    rt_bounds: list[tuple[float, float]],
    init_rt_mods: list[_DiaRTModel],
    init_fwhm_med: list[float],
    n_decoys_per_target: int,
    n_threads: int,
    n_folds: int = 3,
    n_iters: int = 3,
    cv_group_id: np.ndarray | None = None,
    rt_key: np.ndarray | None = None,
    decoy_rank: np.ndarray | None = None,
    run_fp_hashes: np.ndarray | None = None,
    contiguous_entities: bool = False,
    max_fit_neg: int = 0,
    alt_base_score: np.ndarray | None = None,
    alt_delta_rank_peak: np.ndarray | None = None,
    more: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Leak-free iterative group-CV deterministic C++ Newton-IRLS rescoring with peak re-picking & OOF RT refit."""
    n_rows, d_base = X_base.shape
    d_own = 6 if alt_delta_rank_peak is not None else 5
    d_dyn = d_own + (0 if more is None else more.shape[1])
    diag: dict[str, Any] = {
        "n_rows_peaks": int(n_rows),
        "n_features_raw": int(d_base + d_dyn),
        "n_features_active": 0,
        "used_rescoring": False,
        "rescorer_backend": "base",
        "converged": True,
        "hgb_cap_hit": False,
        "selected_lambdas": [],
        "n_iters": int(n_iters),
        "fold_pos_counts": [],
        "oof_rt_sigma_min": [],
    }
    all_idx = np.arange(n_rows, dtype=np.int32)
    rt_idx_src = pair_id if rt_key is None else rt_key

    def _fallback() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        diag["used_rescoring"] = False
        diag["rescorer_backend"] = "base"
        b_idx = _best_peak_indices(all_idx, base_score, peak_rank, entity_key, contiguous=contiguous_entities)
        rt_z = np.zeros(b_idx.size, dtype=np.float64)
        for ri, rm in enumerate(init_rt_mods):
            if rm.valid:
                m_r = (run_idx[b_idx] == ri) if len(init_rt_mods) > 1 else slice(None)
                pp = rt_idx_src[b_idx[m_r]]
                if pp.size > 0:
                    rt_z[m_r] = np.abs(rt_apex[b_idx[m_r]] - rm.predict_pairs(pair_irt[pp], pair_rt_feats, indices=pp)) / rm.sigma_rt
        return b_idx, base_score[b_idx].astype(np.float64), rt_z, diag

    if n_rows < 50 or d_base == 0:
        return _fallback()

    X_f32 = X_base if (X_base.dtype == np.float32 and X_base.flags.c_contiguous) else np.ascontiguousarray(X_base, dtype=np.float32)
    X_dyn = np.empty((n_rows, d_dyn), dtype=np.float32)
    X_dyn[:, 4] = delta_rank_peak.astype(np.float32, copy=False)
    if alt_delta_rank_peak is not None:
        X_dyn[:, 5] = alt_delta_rank_peak.astype(np.float32, copy=False)
    if more is not None:
        X_dyn[:, d_own:] = more
    stag_col_idx = np.array([i for i, c in enumerate(feat_names) if c in _DIA_STAG_COLS], dtype=np.int32)
    ns_rows_all = np.flatnonzero(~is_staggered).astype(np.int32)
    has_stag_global = bool(is_staggered.any())
    has_nonstag_global = ns_rows_all.size > 0
    ns_orig = X_f32[ns_rows_all[:, None], stag_col_idx[None, :]] if (stag_col_idx.size > 0 and has_stag_global and has_nonstag_global) else None
    if ns_orig is None:
        ns_rows_all = np.empty(0, dtype=np.int32)

    gid_src = pair_id if cv_group_id is None else cv_group_id
    with np.errstate(over="ignore"):
        h = (gid_src.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)
    folds = (h % np.uint64(n_folds)).astype(np.int32)
    del h
    lam_grid = (500.0, 100.0, 20.0, 5.0, 1.0)
    n_runs = len(rt_bounds)
    dr_src = (~is_target).astype(np.int32) if decoy_rank is None else decoy_rank
    fp_src = np.arange(max(1, n_runs), dtype=np.uint64) if run_fp_hashes is None else run_fp_hashes
    # Pre-list unique active RT keys via dense boolean mask (avoids O(N log N) np.unique on 10M+ peaks)
    n_pairs_dense = int(pair_id.max()) + 1
    n_rt_keys = int(pair_irt.size)
    rt_idx_i64 = np.ascontiguousarray(rt_idx_src, dtype=np.int64)
    rt_apex_f64 = np.ascontiguousarray(rt_apex, dtype=np.float64)
    fwhm_f64 = np.ascontiguousarray(fwhm_scans, dtype=np.float64)
    seen_rt = np.zeros(n_rt_keys, dtype=bool)
    seen_rt[rt_idx_i64] = True
    obs_pairs = np.flatnonzero(seen_rt)
    del seen_rt
    obs_p_irt = pair_irt[obs_pairs]
    pred_full_buf = np.zeros(n_rt_keys, dtype=np.float64)

    def _fill_dyn(
        rt_mods: list[_DiaRTModel],
        fwhm_meds: list[float],
        target_idx: np.ndarray | None = None,
        rt_z_buf: np.ndarray | None = None,
        repredict: bool = True,
    ) -> np.ndarray | None:
        if n_runs == 1:
            rm = rt_mods[0]
            if repredict and rm.valid:
                pred_full_buf[obs_pairs] = rm.predict_pairs(obs_p_irt, pair_rt_feats, n_threads=n_threads, indices=obs_pairs)
            idx_u = all_idx if target_idx is None else target_idx
            ext.fill_dia_dyn_1run(
                idx_u, rt_apex_f64, fwhm_f64, rt_idx_i64, pred_full_buf,
                float(rm.sigma_rt), bool(rm.valid), 1.0 / max(1.0, fwhm_meds[0]),
                X_dyn, rt_z_buf, int(n_threads),
            )
            return rt_z_buf
        rt_z = np.zeros(n_rows, dtype=np.float64) if rt_z_buf is None else rt_z_buf
        for ri in range(n_runs):
            m_r = run_idx == ri
            rm = rt_mods[ri]
            if rm.valid:
                pred_full_buf[obs_pairs] = rm.predict_pairs(obs_p_irt, pair_rt_feats, indices=obs_pairs)
                rt_z[m_r] = np.abs(rt_apex_f64[m_r] - pred_full_buf[rt_idx_i64[m_r]]) / rm.sigma_rt
            mf = max(1.0, fwhm_meds[ri])
            lr = np.log(np.maximum(0.5, fwhm_f64[m_r]) / mf)
            X_dyn[m_r, 0] = (rt_z[m_r] / (1.0 + rt_z[m_r])).astype(np.float32)
            X_dyn[m_r, 1] = np.log1p(rt_z[m_r]).astype(np.float32)
            X_dyn[m_r, 2] = np.abs(lr).astype(np.float32)
            X_dyn[m_r, 3] = lr.astype(np.float32)
        return rt_z

    chosen_parts: list[np.ndarray] = []
    score_parts: list[np.ndarray] = []
    rtz_parts: list[np.ndarray] = []
    all_conv = True

    try:
        # A fold owns its training arrays. Release the previous held-out scores and
        # inner models before the next regression, including on an early exit.
        def fit_fold(f: int) -> bool:
            nonlocal all_conv
            val_idx = np.flatnonzero(folds == f).astype(np.int32)
            tr_idx = np.flatnonzero(folds != f).astype(np.int32)
            if val_idx.size == 0:
                return True
            tr_best = _best_peak_indices(tr_idx, base_score, peak_rank, entity_key, contiguous=contiguous_entities)
            if int(is_target[tr_best].sum()) < 25 or int((~is_target[tr_best]).sum()) < 25:
                return False
            def _union_ent(_pri: np.ndarray, _sec: np.ndarray) -> np.ndarray:
                if _pri.size == 0:
                    return _sec
                if _sec.size == 0:
                    return _pri
                return np.concatenate((_pri, _sec[~np.isin(entity_key[_sec], entity_key[_pri])]))

            pos_idx = tr_best[_mk_eb_positives(
                base_score[tr_best], is_target[tr_best], pair_id[tr_best], n_decoys_per_target, n_pairs_dense
            )]
            if alt_base_score is not None:
                tr_best_a = _best_peak_indices(tr_idx, alt_base_score, peak_rank, entity_key, contiguous=contiguous_entities)
                pos_a = tr_best_a[_mk_eb_positives(
                    alt_base_score[tr_best_a], is_target[tr_best_a], pair_id[tr_best_a], n_decoys_per_target, n_pairs_dense
                )]
                if pos_a.size > pos_idx.size:
                    pos_idx = _union_ent(pos_a, pos_idx)
                    tr_best = tr_best_a
                else:
                    pos_idx = _union_ent(pos_idx, pos_a)
                del pos_a, tr_best_a
            if more is not None and more.shape[1] >= 1:
                # Exact zero-constant Fisher independent decoy-tail combination: -ln(p_base) - ln(p_direct).
                # 100% invariant to any monotone / positive rescaling (0.5x, 1x, 2x, 100x) of either score channel,
                # and assigns -ln(1) == 0 to unobserved Stage-1 precursors tied at the minimum floor.
                _dm_tr = ~is_target[tr_best]
                _nd_tr = int(_dm_tr.sum())
                if _nd_tr >= 4:
                    _bs_t = base_score[tr_best]
                    _de_t = more[tr_best, 0].astype(np.float64)
                    _bs_ds = np.sort(-_bs_t[_dm_tr])
                    _p1 = (1.0 + np.searchsorted(_bs_ds, -_bs_t, side="right")) / float(1 + _nd_tr)
                    _de_floor = float(np.min(_de_t))
                    _de_obs_d = _de_t[_dm_tr & (_de_t > _de_floor)]
                    if _de_obs_d.size >= 4:
                        _de_ds = np.sort(-_de_obs_d)
                        _p2 = np.where(
                            _de_t > _de_floor,
                            (1.0 + np.searchsorted(_de_ds, -_de_t, side="right")) / float(1 + _de_obs_d.size),
                            1.0,
                        )
                    else:
                        _p2 = np.ones_like(_p1)
                    _fisher_de = -np.log(_p1) - np.log(_p2)
                else:
                    _fisher_de = more[tr_best, 0].astype(np.float64)
                pos_de = tr_best[_mk_eb_positives(
                    _fisher_de, is_target[tr_best], pair_id[tr_best], n_decoys_per_target, n_pairs_dense
                )]
                pos_idx = _union_ent(pos_idx, pos_de)

            if pos_idx.size == 0:
                return False

            if ns_orig is not None:
                tr_st = tr_best[is_staggered[tr_best]]
                if tr_st.size > 0:
                    st_sub = _uniform_subsample(tr_st, 80000)
                    stag_med = np.median(X_f32[st_sub[:, None], stag_col_idx[None, :]], axis=0).astype(np.float32)
                    X_f32[ns_rows_all[:, None], stag_col_idx[None, :]] = stag_med
                else:
                    X_f32[ns_rows_all[:, None], stag_col_idx[None, :]] = ns_orig

            cur_rt_mods = list(init_rt_mods)
            cur_fwhm_meds = list(init_fwhm_med)
            theta_final: np.ndarray | None = None
            mu_final = inv_sd_final = np.array([])
            rt_z_final = np.zeros(n_rows, dtype=np.float64)
            d_med_final, d_mad_final, irls_prior_final = 0.0, 1.0, 0.0
            best_lam_final = 10.0
            warm_th = np.zeros(d_base + d_dyn + 1, dtype=np.float64)
            tmp_scores = np.zeros(n_rows, dtype=np.float64)

            for it in range(n_iters):
                if it > 0 or pos_idx.size >= 40:
                    new_mods, new_fw = [], []
                    pr_pos = run_idx[pos_idx] if n_runs > 1 else None
                    for ri in range(n_runs):
                        rr = pos_idx[pr_pos == ri] if pr_pos is not None else pos_idx
                        if rr.size >= 30:
                            pp = rt_idx_src[rr]
                            rm = _fit_dia_rt_model(pair_irt[pp], rt_apex[rr], *rt_bounds[ri][:2], pair_rt_feats[pp], *rt_bounds[ri][2:])
                            new_mods.append(rm if rm.valid else cur_rt_mods[ri])
                            new_fw.append(max(1.0, float(np.median(fwhm_scans[rr]))))
                        else:
                            new_mods.append(cur_rt_mods[ri])
                            new_fw.append(cur_fwhm_meds[ri])
                    cur_rt_mods = new_mods
                    cur_fwhm_meds = new_fw

                _fill_dyn(cur_rt_mods, cur_fwhm_meds, target_idx=tr_idx if n_runs == 1 else None, rt_z_buf=None if n_runs == 1 else rt_z_final)
                neg_idx = tr_best[~is_target[tr_best]]
                if max_fit_neg > 0 and neg_idx.size > max_fit_neg:
                    neg_fit = _uniform_subsample(neg_idx, max_fit_neg)
                    neg_w = float(neg_idx.size) / float(neg_fit.size)
                else:
                    neg_fit = neg_idx
                    neg_w = 1.0
                fit_idx = np.concatenate((pos_idx, neg_fit)).astype(np.int32)
                y_fit = np.empty(fit_idx.size, dtype=np.float32)
                y_fit[: pos_idx.size] = 1.0
                y_fit[pos_idx.size :] = 0.0

                # Compute standardization mean/std on order-invariant SplitMix64-hashed training subsample (max 120k rows)
                st_sub = _hash_subsample(tr_best, pair_id, dr_src, run_idx, fp_src, 120000, 0x1111111111111111)
                mu_b = np.mean(X_f32[st_sub], axis=0, dtype=np.float64)
                sd_b = np.std(X_f32[st_sub], axis=0, dtype=np.float64)
                mu_d = np.mean(X_dyn[st_sub], axis=0, dtype=np.float64)
                sd_d = np.std(X_dyn[st_sub], axis=0, dtype=np.float64)
                mu = np.ascontiguousarray(np.concatenate((mu_b, mu_d)), dtype=np.float64)
                sd = np.concatenate((sd_b, sd_d))
                with np.errstate(divide='ignore', invalid='ignore'):
                    inv_sd = np.ascontiguousarray(np.where(sd > 1e-8, 1.0 / sd, 0.0), dtype=np.float64)
                n_act = int((inv_sd > 0.0).sum())
                if n_act == 0:
                    break
                diag["n_features_active"] = n_act

                # Inner 2-fold group-CV lambda selection once on iter 0 (order-invariant 60k decoy cap)
                if it == 0:
                    neg_cv = _hash_subsample(neg_idx, pair_id, dr_src, run_idx, fp_src, 60000, 0x2222222222222222)
                    cv_nw = float(neg_idx.size) / float(max(1, neg_cv.size))
                    cv_idx = np.concatenate((pos_idx, neg_cv)).astype(np.int32)
                    cv_y = np.empty(cv_idx.size, dtype=np.float32)
                    cv_y[: pos_idx.size] = 1.0
                    cv_y[pos_idx.size :] = 0.0
                    g_cv = pair_id[cv_idx].astype(np.uint64)
                    ih = ((g_cv * np.uint64(0xBF58476D1CE4E5B9)) >> np.uint64(33)) & np.uint64(1)
                    best_lam = 20.0
                    best_ll = np.inf
                    w_in = [np.zeros(d_base + d_dyn + 1, dtype=np.float64), np.zeros(d_base + d_dyn + 1, dtype=np.float64)]
                    for lam in lam_grid:
                        ll_sum = 0.0
                        for infold in (0, 1):
                            im_v = ih == infold
                            im_t = ~im_v
                            if int(cv_y[im_t].sum()) < 5 or int((1.0 - cv_y[im_t]).sum()) < 5:
                                continue
                            if int(cv_y[im_v].sum()) < 2 or int((1.0 - cv_y[im_v]).sum()) < 2:
                                continue
                            th_i, _, _ = ext.fit_l2_logistic_irls_indexed(
                                X_f32, X_dyn, cv_idx[im_t], cv_y[im_t], mu, inv_sd, lam, w_in[infold], 15, n_threads, cv_nw
                            )
                            w_in[infold] = th_i
                            zv = ext.score_linear_indexed(X_f32, X_dyn, cv_idx[im_v], mu, inv_sd, th_i, n_threads)
                            yv = cv_y[im_v]
                            ll_sum += 0.5 * (
                                float(np.mean(np.logaddexp(0.0, -zv[yv > 0.5])))
                                + float(np.mean(np.logaddexp(0.0, zv[yv <= 0.5])))
                            )
                        if ll_sum < best_ll:
                            best_ll = ll_sum
                            best_lam = lam
                    best_lam_final = best_lam

                theta, conv, _ = ext.fit_l2_logistic_irls_indexed(
                    X_f32, X_dyn, fit_idx, y_fit, mu, inv_sd, best_lam_final, warm_th, 50, n_threads, neg_w
                )
                all_conv = all_conv and bool(conv)
                warm_th = theta
                theta_final = theta
                mu_final = mu
                inv_sd_final = inv_sd
                irls_prior_final = math.log(max(1, pos_idx.size) / max(1.0, float(neg_w) * neg_fit.size))

                if it + 1 < n_iters:
                    sc_tr = ext.score_linear_indexed(X_f32, X_dyn, tr_idx, mu, inv_sd, theta, n_threads)
                    tmp_scores[tr_idx] = sc_tr
                    del sc_tr
                    tr_best_new = _best_peak_indices(tr_idx, tmp_scores, peak_rank, entity_key, contiguous=contiguous_entities)
                    pos_new = tr_best_new[_mk_eb_positives(
                        tmp_scores[tr_best_new], is_target[tr_best_new], pair_id[tr_best_new], n_decoys_per_target, n_pairs_dense
                    )]
                    if pos_new.size > 0:
                        tr_best = tr_best_new
                        pos_idx = pos_new
                    else:
                        break
                else:
                    neg_stat = _uniform_subsample(neg_idx, 400000)
                    rd = ext.score_linear_indexed(X_f32, X_dyn, neg_stat, mu, inv_sd, theta, n_threads)
                    d_med_final = float(np.median(rd))
                    d_mad_final = max(1e-3, 1.4826 * float(np.median(np.abs(rd - d_med_final))))

            if theta_final is None:
                return False
            if n_runs == 1:
                _fill_dyn(cur_rt_mods, cur_fwhm_meds, target_idx=val_idx, rt_z_buf=rt_z_final, repredict=False)

            diag["selected_lambdas"].append(float(best_lam_final))
            diag["fold_pos_counts"].append(int(pos_idx.size))
            diag["oof_rt_sigma_min"].append([round(float(rm.sigma_rt), 4) for rm in cur_rt_mods])

            # Deterministic nonlinear second-stage rescorer (strictly inside outer I/L-grouped fold,
            # scores all held-out peaks for nonlinear peak re-picking). Uses built-in standalone
            # C++20 HistGBDT (hgb_core.hpp; zero scikit-learn runtime dependency, 1t == Nt exact).
            use_nl = (pos_idx.size >= 40 and neg_idx.size >= 100)
            sc_val = None
            if use_nl:

                _kb = _hgb_unique_base_cols(X_f32)
                _cmap = np.ascontiguousarray(
                    np.concatenate((_kb.astype(np.int32), np.arange(d_base, d_base + d_dyn, dtype=np.int32)))
                    if _kb is not None
                    else np.arange(d_base + d_dyn, dtype=np.int32),
                    dtype=np.int32,
                )
                # Strictly inner 2-fold I/L-family-grouped OOF peak re-picking and RT refit inside tr_idx:
                # val_idx never enters tr_idx, and every target + paired decoys stay in the same inner half.
                _pos_cur = pos_idx
                _tb_cur = tr_best
                _prev_pos_set = None
                _salt_f = np.uint64(0x9E3779B97F4A7C15 ^ (0x517CC1B727220A95 + int(f)))
                _tr_h_map = ((gid_src[tr_idx].astype(np.uint64) * _salt_f) >> np.uint64(33)) & np.uint64(1)
                _tr_oof_sc = np.full(tr_idx.size, -1e9, dtype=np.float64)
                _in_iters = 600 // 4
                _oof_rounds_done = 0
                for _hit in range(1, 5):
                    _in_ok = True
                    for _inf in (0, 1):
                        _inf_va_loc = np.flatnonzero(_tr_h_map == _inf).astype(np.int32)
                        if _inf_va_loc.size == 0:
                            continue
                        _inf_tr_p_m = (((gid_src[_pos_cur].astype(np.uint64) * _salt_f) >> np.uint64(33)) & np.uint64(1)) != _inf
                        _inf_tr_n_m = (((gid_src[_tb_cur].astype(np.uint64) * _salt_f) >> np.uint64(33)) & np.uint64(1)) != _inf
                        _p_in = _pos_cur[_inf_tr_p_m]
                        _neg_c = _tb_cur[_inf_tr_n_m & (~is_target[_tb_cur])]
                        if _p_in.size < 20 or _neg_c.size < 50:
                            _in_ok = False
                            break
                        _n_in = _uniform_subsample(_neg_c, max_fit_neg)
                        _all_in = np.ascontiguousarray(np.concatenate((_p_in, _n_in)), dtype=np.int32)
                        _y_in = np.empty(_all_in.size, dtype=np.float32)
                        _y_in[: _p_in.size] = 1.0
                        _y_in[_p_in.size :] = 0.0
                        _t_in = ext.fit_hgb_indexed_cpp(
                            X_f32, X_dyn, _all_in, _y_in, _cmap,
                            int(_in_iters), 0.20, 10.0, 5, 31, 40,
                            int(42 + f + 100 * _hit + 10 * _inf), int(n_threads),
                        )
                        _tr_oof_sc[_inf_va_loc] = _score_hgb_indexed(None, _t_in, X_f32, X_dyn, tr_idx[_inf_va_loc], n_threads, keep_base=_kb)
                    if not _in_ok:
                        break
                    _tb_new_loc = _best_peak_indices(
                        np.arange(tr_idx.size, dtype=np.int32),
                        _tr_oof_sc,
                        peak_rank[tr_idx],
                        entity_key[tr_idx],
                        contiguous=contiguous_entities,
                    )
                    _tb_new = tr_idx[_tb_new_loc]
                    _q_new, _w_new = _fast_mk_qvalues(
                        _tr_oof_sc[_tb_new_loc], is_target[_tb_new], pair_id[_tb_new], n_decoys_per_target, n_pairs_dense
                    )
                    _pos_new = _tb_new[_w_new & is_target[_tb_new] & (_q_new <= 0.01)]
                    if _pos_new.size < 40:
                        break
                    _oof_rounds_done += 1
                    _tb_cur = _tb_new
                    _pos_cur = _pos_new
                    if n_runs == 1 and _pos_cur.size >= 40:
                        _pp2 = rt_idx_src[_pos_cur]
                        _rm2 = _fit_dia_rt_model(pair_irt[_pp2], rt_apex[_pos_cur], *rt_bounds[0][:2], pair_rt_feats[_pp2], *rt_bounds[0][2:])
                        if _rm2.valid:
                            cur_rt_mods = [_rm2]
                            cur_fwhm_meds = [max(1.0, float(np.median(fwhm_scans[_pos_cur])))]
                            _fill_dyn(cur_rt_mods, cur_fwhm_meds, target_idx=tr_idx, rt_z_buf=None, repredict=True)
                    if _prev_pos_set is not None:
                        _rel_g = (_pos_new.size - _prev_pos_set.size) / max(1, _prev_pos_set.size)
                        if _rel_g < 0.005:
                            break
                    _prev_pos_set = _pos_new
                diag.setdefault("hgb_oof_rounds", []).append(int(_oof_rounds_done))
                _neg_c = _tb_cur[~is_target[_tb_cur]]
                _neg_fin = _uniform_subsample(_neg_c, max_fit_neg)
                # Select outer HGB tree count via single early-stopping check on the FINAL outer training distribution
                # (_pos_cur, _neg_fin) rather than the much smaller initial Pass-1 seed!
                _es_idx = np.concatenate((_pos_cur, _uniform_subsample(_neg_fin, 80000))).astype(np.int32)
                _mg_h = gid_src[_es_idx].astype(np.uint64)
                _iv_h = (((_mg_h * np.uint64(0x94D049BB133111EB)) >> np.uint64(32)) % np.uint64(5)) == np.uint64(0)
                _it_h = ~_iv_h
                _y_es = np.empty(_es_idx.size, dtype=np.float32)
                _y_es[: _pos_cur.size] = 1.0
                _y_es[_pos_cur.size :] = 0.0
                _best_it = 200
                if (
                    int(_y_es[_iv_h].sum()) >= 20
                    and int((1.0 - _y_es[_iv_h]).sum()) >= 50
                    and int(_y_es[_it_h].sum()) >= 50
                ):
                    _best_it = int(ext.fit_hgb_early_stop_indexed_cpp(
                        X_f32, X_dyn,
                        np.ascontiguousarray(_es_idx[_it_h], dtype=np.int32),
                        np.ascontiguousarray(_y_es[_it_h], dtype=np.float32),
                        np.ascontiguousarray(_es_idx[_iv_h], dtype=np.int32),
                        np.ascontiguousarray(_y_es[_iv_h], dtype=np.float32),
                        _cmap, 50, 600, 0.05, 10.0, 5, 31, 40, int(42 + f), int(n_threads),
                    ))
                diag.setdefault("hgb_selected_iters", []).append(int(_best_it))
                if _best_it >= 600:
                    diag["hgb_cap_hit"] = True
                _all_fin = np.ascontiguousarray(np.concatenate((_pos_cur, _neg_fin)), dtype=np.int32)
                _y_fin = np.empty(_all_fin.size, dtype=np.float32)
                _y_fin[: _pos_cur.size] = 1.0
                _y_fin[_pos_cur.size :] = 0.0
                hgb_trees = ext.fit_hgb_indexed_cpp(
                    X_f32, X_dyn, _all_fin, _y_fin, _cmap,
                    int(_best_it), 0.05, 10.0, 5, 31, 40, int(42 + f), int(n_threads),
                )
                neg_stat_m = _uniform_subsample(_neg_c, 200000)
                if n_runs == 1:
                    _fill_dyn(cur_rt_mods, cur_fwhm_meds, target_idx=val_idx, rt_z_buf=rt_z_final, repredict=False)
                rv_m = _score_hgb_indexed(None, hgb_trees, X_f32, X_dyn, val_idx, n_threads, keep_base=_kb)
                rd_m = _score_hgb_indexed(None, hgb_trees, X_f32, X_dyn, neg_stat_m, n_threads, keep_base=_kb)
                dm_m = float(np.median(rd_m))
                dd_m = max(1e-3, 1.4826 * float(np.median(np.abs(rd_m - dm_m))))
                raw_lin = ext.score_linear_indexed(X_f32, X_dyn, val_idx, mu_final, inv_sd_final, theta_final, n_threads)
                sc_lin = (raw_lin - d_med_final) / d_mad_final
                # Blend HGB (nonlinear interactions) with IRLS (smooth tail extrapolation) on sample-prior-free log-Bayes-factor scale
                hgb_prior = math.log(max(1, _pos_cur.size) / max(1, _neg_fin.size))
                sc_val = (np.asarray(rv_m, dtype=np.float64) - hgb_prior) + 0.25 * dd_m * sc_lin
                diag["nonlinear_backend"] = "hgb+irls"
                diag["hgb_backend"] = "cpp20_flat"
                diag["rescorer_backend"] = "hgb+lin"
            if sc_val is None:
                raw_val = ext.score_linear_indexed(X_f32, X_dyn, val_idx, mu_final, inv_sd_final, theta_final, n_threads)
                sc_val = np.asarray(raw_val, dtype=np.float64) - irls_prior_final
                if diag.get("rescorer_backend") == "base":
                    diag["rescorer_backend"] = "lin"
            tmp_scores[val_idx] = sc_val
            vb_idx = _best_peak_indices(val_idx, tmp_scores, peak_rank, entity_key, contiguous=contiguous_entities)
            v_pos = np.searchsorted(val_idx, vb_idx)
            chosen_parts.append(vb_idx)
            score_parts.append(sc_val[v_pos])
            rtz_parts.append(rt_z_final[vb_idx])
            return True

        for f in range(n_folds):
            if not fit_fold(f):
                return _fallback()
    finally:
        if ns_orig is not None:
            X_f32[ns_rows_all[:, None], stag_col_idx[None, :]] = ns_orig

    chosen = np.concatenate(chosen_parts)
    out_sc = np.concatenate(score_parts)
    out_rtz = np.concatenate(rtz_parts)
    ord_c = np.argsort(chosen, kind="mergesort")
    diag["used_rescoring"] = True
    diag["converged"] = bool(all_conv)
    return chosen[ord_c], out_sc[ord_c], out_rtz[ord_c], diag


def _is_standard_carbam_modseq(ms: str) -> bool:
    if "[" not in ms and "(" not in ms:
        s = ms.replace("_", "")
        return s.isalpha() and s.isascii()
    s = ms.replace("_", "").replace("[Carbamidomethyl]", "").replace("(Carbamidomethyl)", "").replace("(UniMod:4)", "").replace("[+57.021464]", "")
    return s.isalpha() and s.isascii()



def _run_dia_symmetric_mbr(
    dia_runs: list[dict[str, Any]],
    pidx_c: np.ndarray,
    ridx_c: np.ndarray,
    pid_c: np.ndarray,
    ist_c: np.ndarray,
    rescored: np.ndarray,
    global_scores: np.ndarray,
    rt_apex_c: np.ndarray,
    rt_z_c: np.ndarray,
    library: SpectralLibrary,
    pair_cv_gid: np.ndarray,
    seq_buf_all: bytes,
    seq_off_all: np.ndarray,
    use_xby_all: np.ndarray,
    n_pairs_u: int,
    m: int,
    n_threads: int,
    q_run: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray] | None, dict[str, Any]]:
    """Strictly T/D-symmetric, O(1)-run-RAM cross-run MBR (narrow aligned-RT Pass-3 + joint CV rescoring).

    - Runs are already sorted strictly by spectrum-content fingerprint -> 100% rename & CLI-order invariant.
    - Fits pairwise smooth monotone RT alignment on confident shared detections (q_run <= 0.01, fallback 0.05).
    - Selects candidate precursors strictly symmetrically across targets and all m decoys (min_r q_run <= 0.15).
    - Computes leave-one-run-out inverse-variance-weighted aligned RT predictions and reloads each run once to
      extract narrow-window Pass-3 features & fragment areas on ONLY the candidate set.
    - Accumulates fixed-width (R-independent) cross-run summary statistics and scores with strictly
      I/L-peptide-grouped 3-fold CV HGB (evaluated via deterministic C++20 HistGBDT kernel).
    """
    t_mbr = time.perf_counter()
    n_runs = len(dia_runs)
    n_prec = int(library.n_prec)
    diag: dict[str, Any] = {"enabled": False, "n_runs": n_runs}
    if n_runs < 2 or n_prec == 0 or pidx_c.size == 0:
        return global_scores, None, diag

    # 1. Per-run Multi-Knockoff+ q-values (dense C++) & compact candidate selection (min_r q_run <= 0.15)
    alpha_cand = 0.15
    if q_run is None:
        q_run = np.ones(pidx_c.size, dtype=np.float64)
        for r in range(n_runs):
            mr = ridx_c == r
            if int(mr.sum()) == 0:
                continue
            qr, _ = _fast_mk_qvalues(rescored[mr], ist_c[mr], pid_c[mr], m, n_pairs_u)
            q_run[mr] = qr

    seed_row = q_run <= alpha_cand
    if not seed_row.any():
        return global_scores, None, diag
    seen_cand = np.zeros(n_prec, dtype=bool)
    seen_cand[pidx_c[seed_row]] = True
    cand_p = np.flatnonzero(seen_cand).astype(np.int32)
    n_cand = int(cand_p.size)
    ist_p = (library.decoy_rank[cand_p] == 0)
    if n_cand < 100 or int(ist_p.sum()) < 30 or int((~ist_p).sum()) < 50:
        diag["reason"] = "insufficient_candidates"
        return global_scores, None, diag

    # Build compact (n_cand, n_runs) Pass-2 tables (only ~200k rows instead of 5M!)
    p_to_ci = np.full(n_prec, -1, dtype=np.int32)
    p_to_ci[cand_p] = np.arange(n_cand, dtype=np.int32)
    ci_row = p_to_ci[pidx_c]
    in_c = ci_row >= 0
    ci_v = ci_row[in_c]
    ri_v = ridx_c[in_c]

    rt_c = np.full((n_cand, n_runs), np.nan, dtype=np.float32)
    sc_c = np.full((n_cand, n_runs), -10.0, dtype=np.float32)
    gsc_c = np.zeros((n_cand, n_runs), dtype=np.float32)
    qr_c = np.ones((n_cand, n_runs), dtype=np.float32)
    rtz_c = np.ones((n_cand, n_runs), dtype=np.float32)
    rt_c[ci_v, ri_v] = rt_apex_c[in_c]
    sc_c[ci_v, ri_v] = rescored[in_c].astype(np.float32)
    gsc_c[ci_v, ri_v] = global_scores[in_c].astype(np.float32)
    qr_c[ci_v, ri_v] = q_run[in_c].astype(np.float32)
    _rz_pos = np.maximum(0.0, rt_z_c[in_c])
    rtz_c[ci_v, ri_v] = (_rz_pos / (1.0 + _rz_pos)).astype(np.float32)

    # 2. Pairwise smooth monotone cross-run RT alignment (all pairs for R <= 16, top-8 anchor neighbors for R > 16)
    anch01 = (qr_c <= 0.01) & np.isfinite(rt_c)
    anch05 = (qr_c <= 0.05) & np.isfinite(rt_c)
    sig_pair = np.full((n_runs, n_runs), np.inf, dtype=np.float64)
    curves: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    rt_bounds = [(rec["cal_params"][7], rec["cal_params"][8]) for rec in dia_runs]
    max_nbr = 8 if n_runs > 16 else (n_runs - 1)
    for r in range(n_runs):
        ar01 = anch01[:, r]
        ar05 = anch05[:, r]
        nbr_cands = []
        for s in range(n_runs):
            if s == r:
                continue
            c01 = int(np.count_nonzero(ar01 & anch01[:, s]))
            c05 = int(np.count_nonzero(ar05 & anch05[:, s])) if c01 < 40 else c01
            if c05 >= 20:
                nbr_cands.append((-c01, -c05, s))
        nbr_cands.sort()
        for _, _, s in nbr_cands[:max_nbr]:
            both = ar01 & anch01[:, s]
            if int(both.sum()) < 40:
                both = ar05 & anch05[:, s]
            if int(both.sum()) < 20:
                continue
            xs = rt_c[both, s].astype(np.float64)
            yr = rt_c[both, r].astype(np.float64)
            if float(np.std(xs)) < 1e-4:
                continue
            xk, yk = _fit_smooth_monotone_curve(xs, yr, rt_bounds[r][0], rt_bounds[r][1])
            mad = max(0.02, 1.4826 * float(np.median(np.abs(yr - np.interp(xs, xk, yk)))))
            sig_pair[s, r] = mad
            curves[(s, r)] = (xk, yk)

    if not curves:
        diag["reason"] = "no_aligned_pairs"
        return global_scores, None, diag

    # 3. Leave-one-run-out inverse-variance-weighted aligned RT prediction
    is_seed = qr_c <= alpha_cand
    rt_hat = np.full((n_cand, n_runs), np.nan, dtype=np.float32)
    sig_hat = np.full((n_cand, n_runs), np.nan, dtype=np.float32)
    n_don = np.zeros((n_cand, n_runs), dtype=np.int16)
    for r in range(n_runs):
        num = np.zeros(n_cand, dtype=np.float64)
        den = np.zeros(n_cand, dtype=np.float64)
        min_s = np.full(n_cand, np.inf, dtype=np.float64)
        nd = np.zeros(n_cand, dtype=np.int16)
        for s in range(n_runs):
            cv = curves.get((s, r))
            if cv is None:
                continue
            ok = is_seed[:, s] & np.isfinite(rt_c[:, s])
            if not ok.any():
                continue
            pr = np.interp(rt_c[ok, s].astype(np.float64), cv[0], cv[1])
            w = (1.0 / (sig_pair[s, r] ** 2)) * np.maximum(0.05, 1.0 - qr_c[ok, s])
            num[ok] += w * pr
            den[ok] += w
            if sig_pair[s, r] < np.inf:
                min_s[ok] = np.minimum(min_s[ok], sig_pair[s, r])
            nd[ok] += 1
        has = den > 0.0
        rt_hat[has, r] = (num[has] / den[has]).astype(np.float32)
        sig_hat[has, r] = np.maximum(0.03, min_s[has]).astype(np.float32)
        n_don[:, r] = nd

    # 4. Streaming narrow-window Pass-3 re-extraction across runs (O(1) run RAM, O(n_cand * 101) feature RAM!)
    ord_g = np.argsort(-gsc_c, axis=1, kind="mergesort")
    best_r_arr = ord_g[:, 0]
    n_feat = len(ext.dia_packed_feature_names())
    X_best = np.zeros((n_cand, n_feat), dtype=np.float32)
    X_sum = np.zeros((n_cand, n_feat), dtype=np.float64)
    X_max = np.full((n_cand, n_feat), -np.inf, dtype=np.float32)
    X_min = np.full((n_cand, n_feat), np.inf, dtype=np.float32)
    X_cnt = np.zeros(n_cand, dtype=np.int32)
    p3_has = np.zeros((n_cand, n_runs), dtype=bool)
    p3_rt = np.full((n_cand, n_runs), np.nan, dtype=np.float32)
    p3_fa6 = np.zeros((n_cand, n_runs, 6), dtype=np.float32)
    p3_l1_sum = np.zeros((n_cand, 12), dtype=np.float64)
    p3_l1_all = np.zeros((n_cand, n_runs, 12), dtype=np.float32) if n_runs <= 32 else None

    lib_pmz_c = np.ascontiguousarray(library.precursor_mz, dtype=np.float64)
    lib_z_c = np.ascontiguousarray(library.charge, dtype=np.int32)
    lib_foff_c = np.ascontiguousarray(library.frag_offsets, dtype=np.int64)
    lib_fmz_c = np.ascontiguousarray(library.frag_mz, dtype=np.float64)
    lib_fint_c = np.ascontiguousarray(library.frag_int, dtype=np.float32)
    lib_pid_c = np.ascontiguousarray(library.pair_id, dtype=np.int32)
    pmz_cand = lib_pmz_c[cand_p]
    rlo_buf = np.empty(n_prec, dtype=np.float32)
    rhi_buf = np.empty(n_prec, dtype=np.float32)
    ctr_buf = np.empty(n_prec, dtype=np.float32)
    sigu_buf = np.empty(n_prec, dtype=np.float32)

    for r in range(n_runs):
        rec = dia_runs[r]
        strips_r = rec.get("strips")
        ms1_s = rec.get("ms1_scans")
        if not strips_r or ms1_s is None:
            continue
        ms2_tol, ms2_sh, ms1_tol, ms1_sh, sig_sc, ms1_sig, ms2_sig, rt_min_v, rt_max_v = rec["cal_params"]
        dm = n_don[:, r] >= 1
        sm0 = (~dm) & is_seed[:, r] & np.isfinite(rt_c[:, r])
        if not dm.any() and not sm0.any():
            continue
        rlo_buf.fill(rt_max_v + 1.0)
        rhi_buf.fill(rt_min_v - 1.0)
        ctr_buf.fill(0.0)
        sigu_buf.fill(1.0)
        if dm.any():
            p_dm = cand_p[dm]
            hw = np.maximum(0.35, 5.0 * sig_hat[dm, r])
            rlo_buf[p_dm] = np.clip(rt_hat[dm, r] - hw, rt_min_v, rt_max_v)
            rhi_buf[p_dm] = np.clip(rt_hat[dm, r] + hw, rt_min_v, rt_max_v)
            ctr_buf[p_dm] = rt_hat[dm, r]
            sigu_buf[p_dm] = sig_hat[dm, r]
        if sm0.any():
            p_sm = cand_p[sm0]
            rlo_buf[p_sm] = np.clip(rt_c[sm0, r] - 0.35, rt_min_v, rt_max_v)
            rhi_buf[p_sm] = np.clip(rt_c[sm0, r] + 0.35, rt_min_v, rt_max_v)
            ctr_buf[p_sm] = rt_c[sm0, r]
            sigu_buf[p_sm] = 0.25

        mob_r, window = rec["mobility"], None
        if mob_r is not None:
            window, wanted = mob_r.window(), cand_p[dm | sm0]
            sp_off, at_w = rec["cells"].assign(lib_pmz_c[wanted], mob_r.window(wanted))
            vp = wanted[at_w]
        else:
            s_lo_a = np.array([s[0] for s in strips_r], dtype=np.float64)
            s_hi_a = np.array([s[1] for s in strips_r], dtype=np.float64)
            sp_c = np.searchsorted(s_lo_a, pmz_cand, side="right") - 1
            vm = (sp_c >= 0) & (pmz_cand < s_hi_a[np.maximum(0, sp_c)]) & (dm | sm0)
            vp = cand_p[vm]
            sv = sp_c[vm]
            ov = np.lexsort((vp, sv))
            sv = sv[ov]
            vp = vp[ov]
            cnt_s = np.bincount(sv, minlength=len(strips_r)).astype(np.int64)
            sp_off = np.empty(len(strips_r) + 1, dtype=np.int64)
            sp_off[0] = 0
            np.cumsum(cnt_s, out=sp_off[1:])
        if vp.size == 0:
            continue

        run_obj = _load_run(rec["path"], n_threads)
        ridx_cpp = ext.build_dia_run_index(
            run_obj, ms1_s, [s[2] for s in strips_r], [s[3] for s in strips_r], n_threads
        )
        del run_obj
        med_sig = float(np.median(sig_hat[dm, r])) if dm.any() else 0.25
        h3 = ext.score_dia_all_strips_packed(
            ridx_cpp, sp_off, vp, lib_pmz_c, lib_z_c, rlo_buf, rhi_buf,
            lib_foff_c, lib_fmz_c, lib_fint_c,
            ms2_tol, ms2_sh, ms1_tol, ms1_sh, sig_sc, 3, n_threads, 0.25,
            lib_pid_c, seq_buf_all, seq_off_all, use_xby_all, True,
            ctr_buf, med_sig, 2, ms1_sig, ms2_sig, *_mobility_arguments(mob_r, window, n_prec),
        )
        del ridx_cpp
        if mob_r is not None and window is None and h3["prec_idx"].size > 0:
            h3 = one_list_per_entry(h3, 3)
        if h3["prec_idx"].size > 0:
            hp = h3["prec_idx"]
            dz = np.abs(h3["rt_apex"] - ctr_buf[hp]) / sigu_buf[hp]
            bsc = h3["rank_score"] - 1.027660372822083 * dz
            bi = np.asarray(ext.best_peak_contiguous(
                np.arange(hp.size, dtype=np.int32),
                np.ascontiguousarray(bsc, dtype=np.float64),
                h3["peak_rank"],
                hp.astype(np.int64),
            ), dtype=np.int64)
            ci_h = p_to_ci[hp[bi]]
            xh = h3["X_base"][bi]
            fah = h3["frag_areas"][bi]
            p3_has[ci_h, r] = True
            p3_rt[ci_h, r] = h3["rt_apex"][bi]
            p3_fa6[ci_h, r, :] = fah[:, :6]
            X_sum[ci_h] += xh
            X_max[ci_h] = np.maximum(X_max[ci_h], xh)
            X_min[ci_h] = np.minimum(X_min[ci_h], xh)
            X_cnt[ci_h] += 1
            is_br = best_r_arr[ci_h] == r
            if is_br.any():
                X_best[ci_h[is_br]] = xh[is_br]
            fa_pos = np.maximum(0.0, fah)
            fa_s = np.sum(fa_pos, axis=1, keepdims=True)
            l1 = np.where(fa_s > 0.0, fa_pos / np.maximum(fa_s, 1e-12), 0.0)
            p3_l1_sum[ci_h] += l1
            if p3_l1_all is not None:
                p3_l1_all[ci_h, r, :] = l1.astype(np.float32)
        del h3

    # 5. Assemble fixed-width (R-independent, run-order-invariant) 432-column joint feature matrix
    has_any_p3 = X_cnt > 0
    X_mean = np.zeros((n_cand, n_feat), dtype=np.float32)
    if has_any_p3.any():
        X_mean[has_any_p3] = (X_sum[has_any_p3] / X_cnt[has_any_p3, None]).astype(np.float32)
    X_max = np.where(has_any_p3[:, None], X_max, 0.0).astype(np.float32)
    X_min = np.where(has_any_p3[:, None], X_min, 0.0).astype(np.float32)
    del X_sum

    G_s = np.take_along_axis(gsc_c, ord_g[:, :2], axis=1)
    S_s = np.take_along_axis(sc_c, ord_g[:, :2], axis=1)
    RZ_s = np.take_along_axis(rtz_c, ord_g[:, :2], axis=1)
    has_don = n_don >= 1
    drt_m = np.where(p3_has & has_don & np.isfinite(rt_hat), np.abs(p3_rt - rt_hat), 10.0)
    dz_m = np.where(p3_has & has_don & np.isfinite(rt_hat), np.minimum(15.0, drt_m / np.maximum(0.03, np.nan_to_num(sig_hat, nan=1.0))), 15.0)
    DZ_s = np.sort(dz_m, axis=1)[:, :2]
    DRT_s = np.sort(drt_m, axis=1)[:, :2]

    # LORO empirical fragment-profile sqrt-cosine summary (max, mean, min across detected runs)
    pc_max = np.zeros(n_cand, dtype=np.float32)
    pc_mean = np.zeros(n_cand, dtype=np.float32)
    pc_min = np.ones(n_cand, dtype=np.float32)
    if p3_l1_all is not None:
        pc_cnt = np.zeros(n_cand, dtype=np.int32)
        pc_acc = np.zeros(n_cand, dtype=np.float64)
        for r in range(n_runs):
            ok = p3_has[:, r] & (X_cnt >= 2)
            if not ok.any():
                continue
            v_r = p3_l1_all[ok, r, :].astype(np.float64)
            v_ref = np.maximum(0.0, p3_l1_sum[ok] - v_r)
            sr = np.sqrt(np.maximum(0.0, v_r))
            sf = np.sqrt(v_ref)
            den = np.linalg.norm(sr, axis=1) * np.linalg.norm(sf, axis=1)
            cs = np.where(den > 1e-12, np.sum(sr * sf, axis=1) / np.maximum(den, 1e-12), 0.0)
            pc_max[ok] = np.maximum(pc_max[ok], cs)
            pc_min[ok] = np.minimum(pc_min[ok], cs)
            pc_acc[ok] += cs
            pc_cnt[ok] += 1
        hm = pc_cnt > 0
        pc_mean[hm] = (pc_acc[hm] / pc_cnt[hm]).astype(np.float32)
        pc_min = np.where(hm, pc_min, 0.0).astype(np.float32)
        del p3_l1_all
    else:
        pc_min.fill(0.0)

    areas = np.sum(np.maximum(0.0, p3_fa6), axis=2)
    la_pos = areas > 0.0
    la_cnt = np.sum(la_pos, axis=1)
    la_val = np.zeros_like(areas, dtype=np.float64)
    la_val[la_pos] = np.log2(np.maximum(1.0, areas[la_pos]))
    la_std = np.zeros(n_cand, dtype=np.float32)
    la_rng = np.zeros(n_cand, dtype=np.float32)
    m2 = la_cnt >= 2
    if m2.any():
        lm = np.sum(la_val[m2], axis=1, keepdims=True) / la_cnt[m2, None]
        lv = np.sum(np.where(la_pos[m2], (la_val[m2] - lm) ** 2, 0.0), axis=1) / la_cnt[m2]
        la_std[m2] = np.sqrt(np.maximum(0.0, lv)).astype(np.float32)
        l_hi = np.max(np.where(la_pos[m2], la_val[m2], -np.inf), axis=1)
        l_lo = np.min(np.where(la_pos[m2], la_val[m2], np.inf), axis=1)
        la_rng[m2] = (l_hi - l_lo).astype(np.float32)

    n_det01 = (qr_c <= 0.01).sum(axis=1).astype(np.float32)
    n_det05 = (qr_c <= 0.05).sum(axis=1).astype(np.float32)
    n_det10 = (qr_c <= 0.10).sum(axis=1).astype(np.float32)
    n_p3 = X_cnt.astype(np.float32)
    n_don_tot = has_don.sum(axis=1).astype(np.float32)
    inv_r = 1.0 / float(n_runs)
    X_sum_feats = np.column_stack([
        G_s[:, 0], G_s[:, 1], G_s[:, 0] - G_s[:, 1], np.mean(gsc_c, axis=1), np.std(gsc_c, axis=1),
        S_s[:, 0], S_s[:, 1], S_s[:, 0] - S_s[:, 1],
        RZ_s[:, 0], RZ_s[:, 1], np.min(rtz_c, axis=1),
        DZ_s[:, 0], DZ_s[:, 1], DRT_s[:, 0], DRT_s[:, 1],
        pc_max, pc_mean, pc_min, la_std, la_rng,
        n_det01 * inv_r, n_det05 * inv_r, n_det10 * inv_r, n_p3 * inv_r, n_don_tot * inv_r,
        n_det01, n_det05, n_p3,
    ]).astype(np.float32)
    X_joint = np.ascontiguousarray(np.hstack([X_best, X_mean, X_max, X_min, X_sum_feats]), dtype=np.float32)
    del X_best, X_mean, X_max, X_min, X_sum_feats

    # 6. Strictly I/L-peptide-grouped 3-fold CV rescoring against hard candidates
    pid_cand = library.pair_id[cand_p].astype(np.int64)
    folds = (((pair_cv_gid[pid_cand] * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)) % np.uint64(3)).astype(np.int32)
    gmax = G_s[:, 0].astype(np.float64)
    oof = np.zeros(n_cand, dtype=np.float64)
    empty_dyn = np.empty((n_cand, 0), dtype=np.float32)
    ok_cv = True
    for f in range(3):
        vi = np.flatnonzero(folds == f).astype(np.int32)
        ti = np.flatnonzero(folds != f).astype(np.int32)
        if vi.size == 0 or ti.size < 100:
            ok_cv = False
            break
        qt, wt = _fast_mk_qvalues(gmax[ti], ist_p[ti], pid_cand[ti], m, n_pairs_u)
        pos = ti[wt & ist_p[ti] & (qt <= 0.01)]
        neg = ti[~ist_p[ti]]
        if pos.size < 100 or neg.size < 200:
            ok_cv = False
            break
        fit_i = np.concatenate((pos, neg)).astype(np.int32)
        y_f = np.empty(fit_i.size, dtype=np.float32)
        y_f[: pos.size] = 1.0
        y_f[pos.size :] = 0.0
        _j_cmap = np.arange(X_joint.shape[1], dtype=np.int32)
        trees = ext.fit_hgb_indexed_cpp(
            X_joint, empty_dyn, fit_i, y_f, _j_cmap,
            250, 0.05, 20.0, 5, 31, 40, int(42 + f), int(n_threads),
        )
        rv = _score_hgb_indexed(None, trees, X_joint, empty_dyn, vi, n_threads)
        hgb_prior_m = math.log(max(1, pos.size) / max(1, neg.size))
        oof[vi] = np.asarray(rv, dtype=np.float64) - hgb_prior_m

    if not ok_cv or not np.all(np.isfinite(oof)):
        diag["reason"] = "insufficient_fold_anchors"
        return global_scores, None, diag

    # Map rescored global_scores back to all win_d rows, keeping non-candidates strictly below min(oof) - 1
    out_gsc = np.empty(global_scores.shape, dtype=np.float64)
    out_gsc[in_c] = oof[ci_v]
    not_c = ~in_c
    if not_c.any():
        shift = float(np.min(oof)) - 1.0 - float(np.max(global_scores[not_c]))
        out_gsc[not_c] = global_scores[not_c] + shift

    # Pass narrow aligned-RT fragment areas for quantification when a donor-guided Pass-3 peak was extracted
    # and differs from the wide Pass-2 peak (or was missing in Pass-2)
    p2_same_pk = np.isfinite(rt_c) & (np.abs(p3_rt - rt_c) <= np.maximum(0.25, 3.0 * np.nan_to_num(sig_hat, nan=1.0)))
    fa_ov_mask = has_don & p3_has & (~p2_same_pk) & (np.sum(np.maximum(0.0, p3_fa6), axis=2) > 0.0)
    fa_override = (cand_p, p3_fa6, fa_ov_mask)

    valid_sigs = [sig_pair[s, r] for (s, r) in curves]
    diag.update({
        "enabled": True,
        "n_candidates": n_cand,
        "n_aligned_pairs": len(curves),
        "median_rt_sigma_min": round(float(np.median(valid_sigs)), 4),
        "min_rt_sigma_min": round(float(np.min(valid_sigs)), 4),
        "wall_s": round(time.perf_counter() - t_mbr, 3),
    })
    return out_gsc, fa_override, diag



def _join_dia_winners(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Consume private winner arrays in run order; never retain two complete matrices."""
    if len(parts) == 1:
        return parts[0]
    n = sum(len(part["prec_idx"]) for part in parts)
    out: dict[str, np.ndarray] = {}
    for name in tuple(parts[0]):
        dtype = np.result_type(*(part[name].dtype for part in parts))
        column = np.empty((n, *parts[0][name].shape[1:]), dtype=dtype)
        offset = 0
        for part in parts:
            rows = part.pop(name)
            end = offset + len(rows)
            column[offset:end] = rows
            offset = end
            del rows
        out[name] = column
    return out


@dataclass
class _DirectSearch:
    """What the direct search of one DIA run found: the winner of every isotope envelope, and a fragment spectrum for every
    peptide found at 1% error."""
    fingerprint: tuple[Any, ...]
    key: np.ndarray             # form and charge of every winner (own_library.form_keys)
    member: np.ndarray          # pair * (m + 1) + decoy rank
    form: np.ndarray            # pair * 4 + number of modifications
    minute: np.ndarray
    score: np.ndarray
    found: pd.DataFrame         # the peptides at 1% error; row i belongs to spectrum i of `spectra`
    spectra: Any | None         # their b and y ions with the amplitudes that follow the elution
    span: tuple[float, float]   # first and last minute
    windows: np.ndarray         # isolation windows: rows of lower and upper end
    info: dict[str, Any]


def _search_directly(run: Any, database: _DdaDatabase, cvar: list[tuple[int, str, float]], n_threads: int) -> _DirectSearch:
    """Search every isotope envelope inside the isolation windows of a DIA run against its whole fragment spectrum."""
    laps: dict[str, float] = {}
    last = [time.perf_counter()]

    def lap(name: str) -> None:
        now = time.perf_counter()
        laps[name], last[0] = round(now - last[0], 1), now

    m, meta = _N_DECOYS_PER_TARGET, run.metadata()
    is_hr, spacing = detect_ms2_resolution(run, meta)
    fingerprint = _run_content_fingerprint(run, meta)[0]
    if run.has_mobility:
        run = sliced(ext, run, True, n_threads)
        meta = run.metadata()
        lap("mobility slices")
    fragment_spectra = np.flatnonzero(meta["ms_level"] == 2)
    windows = np.column_stack([meta["iso_lower"][fragment_spectra], meta["iso_upper"][fragment_spectra]]).astype(np.float64)
    windows = np.unique(np.round(windows[(windows[:, 0] > 0) & (windows[:, 1] > windows[:, 0])], 1), axis=0)
    if windows.size == 0:
        windows = np.array([[380.0, 1000.0]])
    span = (float(np.min(meta["rt_min"])), float(np.max(meta["rt_min"])))
    cal = calibrate_direct(run, database, is_hr, spacing, fragment_spectra, n_threads)
    lap("calibration")
    masses, mod_mass = database.residue_masses, database.mod_masses
    tol = ext.FragmentTolerance(cal.frag_tol_ppm, cal.frag_tol_da, cal.frag_shift_ppm, cal.frag_shift_da)
    envelopes = ext.unmix_spectra(run, no_matches(), masses, tol, cal.pre_shift_ppm, cal.pre_tol_ppm, database.phospho, n_threads)
    if run.has_mobility:
        envelopes = at_home(ext, run, envelopes, cal.pre_tol_ppm)
    lap("envelopes")
    blocks = [h for h in database.search_further(run, cal, envelopes) if len(h["spec_idx"]) > 0]
    lap("search")
    info: dict[str, Any] = {
        "n_queries": len(envelopes), "n_matches": 0, "n_peptides_first": 0, "n_peptides": 0, "seconds": laps, "n_anchors": cal.n_anchors,
        "mass_errors_ppm": [round(v, 2) for v in (cal.pre_shift_ppm, cal.pre_sigma_ppm, cal.pre_tol_ppm, cal.frag_shift_ppm, cal.frag_sigma_ppm, cal.frag_tol_ppm)],
    }
    nothing = np.zeros(0, dtype=np.int64)
    result = _DirectSearch(fingerprint, nothing, nothing, nothing, np.zeros(0), np.zeros(0), pd.DataFrame(), None, span, windows, info)
    if not blocks:
        return result
    hits = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    del blocks
    df, gid, _ = _dda_match_frame(hits, database, run, "", 0, span, cal, cvar, n_threads)
    del hits
    is_t, pair = df["is_target"].to_numpy(dtype=bool), df["pair_id"].to_numpy(dtype=np.int64)
    result.member = pair * (m + 1) + df["decoy_rank"].to_numpy(dtype=np.int64)
    result.form = form_signatures(pair, df[["mod_type0", "mod_type1"]].to_numpy())
    result.key = form_keys(pair, df["decoy_rank"].to_numpy(), df[["mod_pos0", "mod_pos1"]].to_numpy(), df[["mod_type0", "mod_type1"]].to_numpy(), df["charge"].to_numpy(), m + 1)
    result.minute = df["rt_min"].to_numpy(dtype=np.float64)

    # Every kind of form competes with its own decoys only.
    kinds = mod_kind(df[["mod_type0", "mod_type1"]].to_numpy())
    group = peptidoform_strata(df["semi"].to_numpy() if "semi" in df.columns else np.zeros(len(df), dtype=np.uint8), kinds)
    peptide = np.where((df[["mod_type0", "mod_type1"]].to_numpy() > 63).any(axis=1), 0, df["decoy_rank"].to_numpy())
    kind = np.unique(group, return_inverse=True)[1].astype(np.int64)
    n_kinds = int(kind.max()) + 1

    def rescored(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s, _ = group_cv_rescore(x, df["base_score"].to_numpy(dtype=np.float64), is_t, pair, m, n_folds=3, n_iters=3, cv_group_ids=gid, n_threads=n_threads)
        s = look_again_at_modified(
            s, is_t, group, gid, peptide, result.minute, df["rt_z"].to_numpy(), df["charge"].to_numpy(), df["pep_len"].to_numpy(),
            df[["ms1_iso_cos", "ms1_log_int", "abs_pre_z"]].to_numpy(), n_threads,
        )
        # The models learn from what is found at 1% error, with no kind of form above 5%.
        q, best = collapse_and_fdr(s, is_t, pair * n_kinds + kind, result.member * n_kinds + kind, m)
        return s, best & is_t & (q <= 0.01) & (stratified_collapse_and_fdr(s, is_t, pair, result.member, m, group)[0] <= 0.05)

    score, hit = rescored(evidence_matrix(df))
    info |= {"n_matches": len(df), "n_peptides_first": int(hit.sum())}
    lap("evidence")
    if hit.any():
        models, fold = fit_spectrum_models(run, df, score, hit, gid, mod_mass, masses, tol, n_threads)
        df[list(AGREEMENT_COLUMNS)] = models.agreement(run, match_table(df, mod_mass), fold, None, n_threads)
        score, hit = rescored(np.hstack([evidence_matrix(df), df[list(AGREEMENT_COLUMNS)].to_numpy(dtype=np.float64)]))
    result.score = score
    rows = np.flatnonzero(hit)
    info["n_peptides"] = int(rows.size)
    lap("second round")
    if rows.size:
        best = rows[np.argsort(-score[rows], kind="stable")[:2000]]
        _, _, profile = ext.elution_spectra(run, match_table(df.iloc[best], mod_mass), masses, tol, 200.0, 1800.0, 12, 2.0, n_threads)
        sigma = elution_width(profile)
        found = df.iloc[rows].reset_index(drop=True)
        result.spectra, along, _ = ext.elution_spectra(run, match_table(found, mod_mass), masses, tol, 200.0, 1800.0, int(np.ceil(3.0 * sigma)), sigma, n_threads)
        at, z = found["spec_idx"].to_numpy(dtype=np.int32), found["charge"].to_numpy(dtype=np.float64)
        found = found[["sequence", "charge", "mod_pos0", "mod_type0", "mod_pos1", "mod_type1", "rt_min", "calc_mass"]].copy()
        mz = (found["calc_mass"].to_numpy(dtype=np.float64) / z + _MASS_PROTON) * (1.0 + 1e-6 * cal.pre_shift_ppm)
        found["mobility"] = np.asarray(ext.survey_mobility(run, at, mz, cal.pre_tol_ppm), dtype=np.float64) if run.has_mobility else np.nan
        found["family"], found["score"], found["key"] = gid[rows], score[rows], result.key[rows]
        result.found = found
        info |= {"elution_sigma_spectra": round(sigma, 2), "coelution": round(float(np.median(along)), 3)}
        lap("elution spectra")
    return result


def _common_times(searches: list[_DirectSearch]) -> list[np.ndarray]:
    """Minutes of the found peptides on the scale of the run with the most of them. Runs that share fewer than 20 peptide
    forms with it get NaN."""
    reference = max(range(len(searches)), key=lambda k: (len(searches[k].found), -k))
    base = searches[reference].found.groupby("key")["rt_min"].median() if len(searches[reference].found) else None
    out = []
    for k, s in enumerate(searches):
        minute = s.found["rt_min"].to_numpy(dtype=np.float64) if len(s.found) else np.zeros(0)
        if k != reference and minute.size:
            own = s.found.groupby("key")["rt_min"].median()
            shared = own.index.intersection(base.index) if base is not None else []
            curve = fit_monotone_rt(own.loc[shared].to_numpy(), base.loc[shared].to_numpy(), *searches[reference].span) if len(shared) >= 20 else None
            minute = curve.predict(minute) if curve is not None and curve.valid else np.full(minute.size, np.nan)
        out.append(minute)
    return out


def _common_mobilities(searches: list[_DirectSearch]) -> list[np.ndarray]:
    """Mobilities of the found peptides on the scale of the run with the most of them, from which others may be off by a constant."""
    reference = max(range(len(searches)), key=lambda k: (len(searches[k].found), -k))
    base = searches[reference].found.groupby("key")["mobility"].median() if len(searches[reference].found) else None
    out = []
    for k, s in enumerate(searches):
        mobility = s.found["mobility"].to_numpy(dtype=np.float64) if len(s.found) else np.zeros(0)
        if k != reference and np.isfinite(mobility).any() and base is not None:
            off = (s.found.groupby("key")["mobility"].median() - base).dropna()
            mobility = mobility - (float(off.median()) if off.size else 0.0)
        out.append(mobility)
    return out


def _library_of_runs(
    searches: list[_DirectSearch], database: _DdaDatabase, fasta_path: Path,
    enz: tuple[str, int, int, int, int], cvar: list[tuple[int, str, float]], n_threads: int,
) -> tuple[SpectralLibrary, dict[str, Any]]:
    """The spectral library that DIA runs make for themselves from what their direct searches found."""
    t0 = time.perf_counter()
    m = _N_DECOYS_PER_TARGET
    _, enz_code, min_len, max_len, _ = enz
    ph_codes = _phospho_mod_codes(cvar)
    searches = sorted(searches, key=lambda s: s.fingerprint)
    windows = np.unique(np.concatenate([s.windows for s in searches]), axis=0)
    window = (float(windows[:, 0].min()), float(windows[:, 1].max()))
    info: dict[str, Any] = dict(searches[0].info) if len(searches) == 1 else {"runs": [s.info for s in searches], "n_peptides": sum(s.info["n_peptides"] for s in searches)}
    parts = [s for s in searches if len(s.found)]
    if not parts:
        info["library_source"] = "own_fallback_insilico"
        if enz_code in (1, 5):
            info["fallback_max_precursors"] = 200_000
        return build_insilico_library(
            ext, fasta_path, mz_min=window[0], mz_max=window[1], n_decoys_per_target=m,
            max_precursors=200_000 if enz_code in (1, 5) else None,
            enzyme_code=enz_code, min_len=min_len, max_len=max_len,
            n_shards=max(16, database.n_shards) if enz_code in (1, 5) else database.n_shards,
        ), info
    masses, mod_mass = database.residue_masses, database.mod_masses
    found = pd.concat([s.found for s in parts], ignore_index=True)
    found["spec_idx"] = np.arange(len(found), dtype=np.int32)
    gid = found["family"].to_numpy(dtype=np.uint64)
    spectra = parts[0].spectra if len(parts) == 1 else ext.join_runs([s.spectra for s in parts])
    models, fold = fit_spectrum_models(spectra, found, found["score"].to_numpy(dtype=np.float64), np.ones(len(found), dtype=bool), gid, mod_mass, masses, ext.FragmentTolerance(0.5, 0.0, 0.0, 0.0), n_threads)
    angle = models.agreement(spectra, match_table(found, mod_mass), fold, None, n_threads)[:, 0]
    minute = np.concatenate(_common_times(parts))
    unique, inverse = np.unique(found["sequence"].to_numpy(dtype=object).astype(str), return_inverse=True)
    kinds = found[["mod_type0", "mod_type1"]].to_numpy()
    span = max(parts, key=lambda s: len(s.found)).span
    _, retention = fit_rt_model(
        unique.tolist(), inverse, minute, np.asarray(ext.analytical_irts(unique.tolist()))[inverse], (kinds == 1).sum(axis=1).astype(np.int32), np.isin(kinds, ph_codes).sum(axis=1).astype(np.int32),
        found["charge"].to_numpy(dtype=np.int32), assign_group_folds(gid), [np.isfinite(minute)] * 3, *span, n_threads,
    )
    mobility = None
    seen_at = np.concatenate(_common_mobilities(parts))
    if np.isfinite(seen_at).any():
        z = found["charge"].to_numpy(dtype=np.int32)
        _, mobility = fit_rt_model(
            unique.tolist(), inverse, 1e3 * seen_at, mobility_index(found["calc_mass"].to_numpy(dtype=np.float64), z), (kinds == 1).sum(axis=1).astype(np.int32), np.isin(kinds, ph_codes).sum(axis=1).astype(np.int32),
            z, assign_group_folds(gid), [np.isfinite(seen_at)] * 3, 1e3 * float(np.nanmin(seen_at)), 1e3 * float(np.nanmax(seen_at)), n_threads,
        )
        mobility = mobility if mobility.valid else None
    # Every peptide without missed cleavage that a specific protease makes enters at charges 2 and 3, unmodified and with one methionine
    # oxidized, and so does every modified form of a peptide that was found. Beyond them enters every form and charge that won an
    # envelope in the direct search with at least the median score of decoys, be it as target or as decoy. The library holds only the
    # kinds of forms that were found: of others nobody knows when they elute.
    touched = np.unique(np.concatenate([s.form for s in searches]))
    won_dict = {s.fingerprint: (s.key, s.minute, s.score) for s in searches}
    frag_win = (max(200.0, models.mz_lo), min(1800.0, models.mz_hi))
    won_at = np.concatenate([(s.form << 3) | (s.key & 7) for s in searches])
    above = np.concatenate([
        s.score >= np.median(s.score[s.member % (m + 1) > 0]) if (s.member % (m + 1) > 0).any() else np.ones(s.score.size, dtype=bool)
        for s in searches
    ])
    shown = np.unique(np.append(peptidoform_strata(np.zeros(len(found), dtype=np.uint8), mod_kind(kinds)), 0))
    wins = np.unique(won_at[above])
    wins = wins[np.isin(signature_strata(wins >> 3), shown)]
    whole = np.unique(found["key"].to_numpy(dtype=np.int64)[(kinds == 0).all(axis=1)] >> 33) // (m + 1)
    every_plain = database.n_shards == 1 and enz_code not in (1, 5)
    lib_chunks: list[SpectralLibrary] = []
    n_plain, n_groups = 0, 0
    of_part, number = database._pair_ids.inverse() if database.n_shards > 1 else (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64))
    for shard in range(database.n_shards):
        won, known = wins, whole
        if database.n_shards > 1:           # pairs are numbered within their part of the database
            won, known = wins[of_part[wins >> 19] == shard], number[whole[of_part[whole] == shard]]
            won = (number[won >> 19] << 19) | (won & 0x7FFFF)
            if won.size == 0:
                continue
        part = database.open_shard(shard)
        pairs = np.arange(int(part.n_pairs), dtype=np.int64)
        if database.n_shards > 1:
            pairs = np.full(int(part.n_pairs), -1, dtype=np.int64)
            pairs[number[of_part == shard]] = np.flatnonzero(of_part == shard)
        form, missed = part.target_forms()
        mods = form & 0xFFFF                # 0: none, 1: one methionine oxidized
        always = np.unique(form[(every_plain & (missed == 0) & (mods <= 1)) | ((mods > 0) & np.isin(form >> 16, known))])
        always = always[np.isin(signature_strata(always), shown)]
        n_plain += int(((always & 0xFFFF) == 0).sum())
        # What is known decides what is in question. Of a peptide that nobody has seen, all is: its decoys are other sequences. A
        # modified form may be wrong in the modification only if its peptide was met in another form, and a further charge in the
        # charge only: these get decoys for that, too.
        for groups in complete_groups(part, m, np.union1d(always, won >> 3), n_threads):
            _, pair, *_, kind = part.peptidoforms_at(groups[:, 0])
            of = form_signatures(pair, kind)
            at_charge, in_other_form = already_met(won, of)
            allowed = at_charge.copy()
            allowed[:, 2:4] |= np.isin(of, always)[:, None]
            at_other = at_charge.sum(axis=1, keepdims=True) > at_charge
            for rows, size in ((in_other_form, groups.shape[1]), (~in_other_form, m + 1)):
                for test, where in ((False, None), (True, windows)):
                    lib_chunks.append(predicted_library(
                        part, m, groups[rows, :size], (allowed & (at_other == test))[rows], models, masses, mod_mass, retention, window, frag_win, n_threads, pairs, ph_codes, where, mobility,
                    ))
            n_groups += int(groups.shape[0])
        del part
    library = join_libraries(lib_chunks, m, won_dict)
    info["n_wins"] = int(wins.size)
    info |= {
        "library_source": "own_learned", "n_touched": int(touched.size), "n_plain": n_plain, "n_groups": n_groups, "n_entries": library.n_prec,
        "spectral_angle": [round(float(v), 3) for v in np.quantile(angle, (0.1, 0.25, 0.5, 0.75, 0.9))], "models": models.info(),
        "mobility_sigma": None if mobility is None else round(1e-3 * float(mobility.sigma), 5),
        "rt_sigma": round(float(retention.sigma), 3), "rt_valid": retention.valid, "rt_trees": [p.trees.n_trees if p.trees is not None else None for p in retention.parts.values()],
        "rt_conv": [[p.conv.epochs_trained, round(p.conv_alpha, 3)] if p.conv is not None else None for p in retention.parts.values()],
        "fragment_range": [round(models.mz_lo, 1), round(models.mz_hi, 1)], "library_seconds": round(time.perf_counter() - t0, 1),
    }
    return library, info


def _place_dia_phosphates(
    spectra: Any, requests: list[dict[str, Any]], score: np.ndarray, confident: np.ndarray, wrong: np.ndarray, family: np.ndarray, ms1_ppm: np.ndarray, ms1_tol: float,
    apex: np.ndarray, width: np.ndarray, masses: Any, tol: Any, alanine: bool, n_threads: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Where the phosphates of the peptides of one DIA run sit. Spectrum i of `spectra` holds what elutes with request i, around `apex` and with
    `width` at half height, both in cycles."""
    n = len(requests)
    sequence, charge = [str(r["sequence"]) for r in requests], np.array([r["charge"] for r in requests], dtype=np.int64)
    k = np.array([r["k_phospho"] for r in requests], dtype=np.int32)
    phosphates = [parse_mod_seq_phospho(r["mod_sequence"])[1] for r in requests]

    def table(with_phosphates: bool) -> Any:
        at = [list(zip(r["fixed_var_pos"], r["fixed_var_mass"])) + ([(p, PHOSPHATE) for p in ps] if with_phosphates else []) for r, ps in zip(requests, phosphates)]
        width = max(1, max(map(len, at)))
        pos, mass = np.full((n, width), -1, dtype=np.int16), np.zeros((n, width))
        for i, mods in enumerate(at):
            for j, (p, x) in enumerate(mods):
                pos[i, j], mass[i, j] = p, x
        return ext.MatchTable(list(range(n)), sequence, charge.tolist(), pos, mass)

    train_hit = confident if confident.any() else (wrong < 0.5)
    models, fold = fit_models(spectra, table(True), charge, score, train_hit, family, masses, tol, n_threads, open_sites=True)
    mass = np.array([r["prec_mz"] for r in requests]) * charge - _MASS_PROTON * charge
    sulfate = sulfate_share(ms1_ppm, mass, confident, ms1_tol)
    for row, s in zip(requests, sulfate.tolist()):
        row["sulfate_prob"] = s
    bare, right = table(False), (1.0 - wrong) * (1.0 - sulfate)
    peak = elution_groups(peptide_forms(requests), apex, apex - 0.5 * width, apex + 0.5 * width)
    site_model = learn_sites(spectra, models, bare, k, fold, family, peak, right, n_threads)
    return place_phosphates(spectra, models, [(bare, k, fold, None)], peak, right, site_model, alanine, requests, n_threads), site_model.info()


def _search_dia_pipeline(
    paths: list[Path],
    fasta_path: Path | None,
    library: SpectralLibrary,
    fdr: float,
    flr: float,
    n_threads: int,
    design: pd.DataFrame | None,
    first_run: Any | None = None,
    pala_req: bool = False,
    carbam_req: bool = True,
) -> CupellaResult:
    t0 = time.perf_counter()
    m = library.n_decoys_per_target
    dia_runs: list[dict[str, Any]] = []
    feat_names: list[str] = list(ext.dia_packed_feature_names())

    # Precompute target precursor m/z, library index, permutation-invariant RT features,
    # canonical I/L-peptide CV group hash & xby mask by pair_id (shared identically across runs!)
    n_pairs_u = int(library.pair_id.max()) + 1 if library.n_prec > 0 else 0
    t_pmz_arr = np.zeros(n_pairs_u, dtype=np.float64)
    t_lib_idx = np.full(n_pairs_u, -1, dtype=np.int32)
    pair_irt = np.zeros(n_pairs_u, dtype=np.float64)
    pair_charge = np.zeros(n_pairs_u, dtype=np.int32)
    pair_seqs = [""] * n_pairs_u
    pair_il = [""] * n_pairs_u
    pair_use_xby = np.zeros(n_pairs_u, dtype=np.uint8)
    pair_cv_gid = np.zeros(n_pairs_u, dtype=np.uint64)
    pair_phos_info: dict[int, tuple[int, list[int], list[float], bool]] = {}
    if library.n_prec > 0:
        t_pos = np.flatnonzero(library.decoy_rank == 0)
        t_pids = library.pair_id[t_pos]
        t_pmz_arr[t_pids] = library.precursor_mz[t_pos]
        t_lib_idx[t_pids] = t_pos.astype(np.int32)
        pair_irt[t_pids] = library.irt[t_pos]
        pair_charge[t_pids] = library.charge[t_pos]
        pseq_lib = library.pep_seq
        mseq_lib = library.mod_seq
        for pid_v, ti in zip(t_pids.tolist(), t_pos.tolist()):
            sq = pseq_lib[ti]
            pair_seqs[pid_v] = sq
            pair_il[pid_v] = sq.replace("I", "L")
            ms_v = mseq_lib[ti]
            if _is_standard_carbam_modseq(ms_v):
                pair_use_xby[pid_v] = 1
            elif has_phospho_mod(ms_v):
                _, pp_l, fp_l, fm_l, hc_v = parse_mod_seq_phospho(ms_v)
                if pp_l:
                    pair_phos_info[pid_v] = (len(pp_l), fp_l, fm_l, hc_v)
        pair_cv_gid = sequence_cv_group_ids(pair_il)
        del t_pids, t_pos
    pair_rt_feats = ext.DiaRtRows(pair_seqs, pair_charge, pair_irt)
    has_distinct_decoy_irt = bool(library.n_prec > 0 and np.any(library.irt != pair_irt[library.pair_id]))
    prec_rt_feats = ext.DiaRtRows(library.pep_seq, library.charge, library.irt) if has_distinct_decoy_irt else None
    use_xby_all = pair_use_xby[library.pair_id] if library.n_prec > 0 else np.empty(0, dtype=np.uint8)
    del pair_charge, pair_il, pair_use_xby, t_pmz_arr
    if library.n_prec > 0:
        seq_buf_all = "".join(library.pep_seq).encode("ascii", errors="replace")
        seq_lens = np.fromiter((len(s) for s in library.pep_seq), dtype=np.int32, count=library.n_prec)
        seq_off_all = np.empty(library.n_prec + 1, dtype=np.int32)
        seq_off_all[0] = 0
        np.cumsum(seq_lens, out=seq_off_all[1:])
        del seq_lens
    else:
        seq_buf_all = b""
        seq_off_all = np.zeros(1, dtype=np.int32)
    empty_bytes = b""
    empty_i32 = np.empty(0, dtype=np.int32)
    empty_f32 = np.empty(0, dtype=np.float32)

    for r_i, p in enumerate(paths):
        run_id = p.stem
        tr0 = time.perf_counter()
        if r_i == 0 and first_run is not None:
            run = first_run
            first_run = None
        else:
            run = _load_run(p, n_threads)
        meta = run.metadata()
        run_fp, run_fp_h = _run_content_fingerprint(run, meta)
        ms_level = np.asarray(meta["ms_level"])
        rts = np.asarray(meta["rt_min"], dtype=np.float32)
        ms1_scans = np.flatnonzero(ms_level == 1).astype(np.int32)
        if ms1_scans.size > 1:
            ms1_rts_v = rts[ms1_scans]
            if bool(np.any(ms1_rts_v[1:] < ms1_rts_v[:-1]) or np.any(np.isnan(ms1_rts_v[:-1]) & ~np.isnan(ms1_rts_v[1:]))):
                ms1_scans = ms1_scans[np.argsort(ms1_rts_v, kind="mergesort")]
        ms2_scans = np.flatnonzero(ms_level == 2).astype(np.int32)
        rt_min_v = float(rts.min()) if rts.size else 0.0
        rt_max_v = float(rts.max()) if rts.size else 1.0
        offs_a = np.asarray(meta["offsets"])
        med_ms2_peaks = float(np.median(offs_a[ms2_scans + 1] - offs_a[ms2_scans])) if ms2_scans.size else 100.0
        # Exact Student-t(df=4) peak density p_t4(0) = 3/8 vs empirical Poisson MS2 peak density lambda_ppm:
        # f_t4(tau; sig) = (3/(8*sig)) * (1 + (tau/(2*sig))^2)^(-5/2) = lambda_ppm
        #   => tau* / sig = 2 * sqrt((3 / (8 * sig * lambda_ppm))^(2/5) - 1)
        _samp_mzs = []
        sampled_mobility: list[np.ndarray] = []
        if ms2_scans.size:
            for _si in _uniform_subsample(ms2_scans, 256):
                _smz, _ = run.spectrum_peaks(int(_si))
                if _smz.size:
                    _samp_mzs.append(_smz)
                    sampled_mobility.append(np.asarray(run.spectrum_mobility(int(_si))))
        if _samp_mzs:
            _all_smz = np.concatenate(_samp_mzs)
            _mz_lo, _mz_hi = float(np.percentile(_all_smz, 1)), float(np.percentile(_all_smz, 99))
            _mz_span_ppm = 1e6 * math.log(max(_mz_hi, _mz_lo + 1.0) / max(_mz_lo, 50.0))
        else:
            _mz_span_ppm = 1e6 * math.log(1800.0 / 150.0)
        ms2_lambda_ppm = (0.98 * max(1.0, med_ms2_peaks)) / max(1e5, _mz_span_ppm)

        # Group MS2 scans into deterministic isolation windows (0.1 Da key)
        lo_a = np.asarray(meta["iso_lower"])[ms2_scans]
        hi_a = np.asarray(meta["iso_upper"])[ms2_scans]
        win_keys = np.round(lo_a * 10.0).astype(np.int64) * 100000 + np.round(hi_a * 10.0).astype(np.int64)
        uniq_keys = np.unique(win_keys)
        raw_windows: list[tuple[float, float, np.ndarray]] = []
        for wk in uniq_keys:
            idx = ms2_scans[win_keys == wk]
            if idx.size < 3:
                continue
            idx = idx[np.argsort(rts[idx], kind="mergesort")]
            w_lo = float(np.median(meta["iso_lower"][idx]))
            w_hi = float(np.median(meta["iso_upper"][idx]))
            if w_hi <= w_lo:
                continue
            raw_windows.append((w_lo, w_hi, idx.astype(np.int32)))
        raw_windows.sort(key=lambda w: (w[0], w[1]))

        # Build disjoint m/z strips: only treat an overlap as staggered when it covers >= 25%
        # of the narrower enclosing window; narrow guard overlaps (e.g. 1 Da on 30 Da windows)
        # are split at their midpoint so precursors stay in the single window farthest from the edge.
        edges = sorted({round(v, 3) for w_lo, w_hi, _ in raw_windows for v in (w_lo, w_hi)})
        raw_pieces: list[tuple[float, float, tuple[int, ...]]] = []
        for s_lo, s_hi in zip(edges[:-1], edges[1:]):
            if s_hi - s_lo < 0.05:
                continue
            mid = 0.5 * (s_lo + s_hi)
            enc_ids = [wi for wi, (w_lo, w_hi, _) in enumerate(raw_windows) if w_lo <= mid < w_hi]
            if not enc_ids:
                continue
            if len(enc_ids) == 2:
                min_w = min(raw_windows[enc_ids[0]][1] - raw_windows[enc_ids[0]][0],
                            raw_windows[enc_ids[1]][1] - raw_windows[enc_ids[1]][0])
                if (s_hi - s_lo) < 0.25 * min_w:
                    raw_pieces.append((s_lo, mid, (enc_ids[0],)))
                    raw_pieces.append((mid, s_hi, (enc_ids[1],)))
                    continue
            raw_pieces.append((s_lo, s_hi, tuple(enc_ids)))
        # Coalesce adjacent pieces belonging to the exact same single enclosing window
        merged_pieces: list[tuple[float, float, tuple[int, ...]]] = []
        for s_lo, s_hi, eids in raw_pieces:
            if merged_pieces and len(eids) == 1 and merged_pieces[-1][2] == eids and abs(merged_pieces[-1][1] - s_lo) < 1e-4:
                merged_pieces[-1] = (merged_pieces[-1][0], s_hi, eids)
            else:
                merged_pieces.append((s_lo, s_hi, eids))
        strips: list[tuple[float, float, np.ndarray, np.ndarray]] = []
        for s_lo, s_hi, eids in merged_pieces:
            if len(eids) == 1:
                merged = raw_windows[eids[0]][2]
                par = np.zeros(merged.size, dtype=np.int8)
            else:
                enc = [raw_windows[wi][2] for wi in eids]
                merged = np.concatenate(enc)
                par = np.concatenate([np.full(e.size, ei & 1, dtype=np.int8) for ei, e in enumerate(enc)])
                ord_m = np.lexsort((merged, rts[merged]))
                merged = merged[ord_m]
                par = par[ord_m]
                if merged.size > 1:
                    keep_u = np.concatenate(([True], merged[1:] != merged[:-1]))
                    merged = merged[keep_u]
                    par = par[keep_u]
            if merged.size >= 3:
                strips.append((s_lo, s_hi, merged.astype(np.int32), par))
        mob, cells = None, None
        if run.has_mobility:
            mob = MobilityModel(library, pair_seqs, pair_cv_gid, float(run.mobility_peak))
            cells = Cells(lo_a, hi_a, np.asarray(meta["mobility_lo"])[ms2_scans], np.asarray(meta["mobility_hi"])[ms2_scans], ms2_scans, rts[ms2_scans])
            strips = [(lo, hi, sc, np.zeros(sc.size, dtype=np.int8)) for lo, hi, sc in zip(cells.lower.tolist(), cells.upper.tolist(), cells.scans)]

        # Assign each precursor to its OWN exact precursor_mz strip; retain a pair_id iff all its members fit.
        own_mz_all = library.precursor_mz
        win_precs: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in strips]
        s_lo_arr = np.array([s[0] for s in strips], dtype=np.float64) if strips else np.empty(0, dtype=np.float64)
        s_hi_arr = np.array([s[1] for s in strips], dtype=np.float64) if strips else np.empty(0, dtype=np.float64)
        if strips and own_mz_all.size > 0 and n_pairs_u > 0 and cells is None:
            sidx_p = np.searchsorted(s_lo_arr, own_mz_all, side="right") - 1
            valid_mask = (sidx_p >= 0) & (own_mz_all < s_hi_arr[np.maximum(0, sidx_p)])
            pair_cnt = np.bincount(library.pair_id[valid_mask], minlength=n_pairs_u)
            valid_mask = valid_mask & (pair_cnt[library.pair_id] == np.bincount(library.pair_id, minlength=n_pairs_u)[library.pair_id])
            valid_p = np.flatnonzero(valid_mask).astype(np.int32)
            if valid_p.size > 0:
                sv = sidx_p[valid_p]
                ord_v = np.lexsort((valid_p, sv))
                sv_s = sv[ord_v]
                vp_s = valid_p[ord_v]
                u_w, st_w, cnt_w = np.unique(sv_s, return_index=True, return_counts=True)
                for wi, st, cnt in zip(u_w.tolist(), st_w.tolist(), cnt_w.tolist()):
                    win_precs[wi] = vp_s[st : st + cnt]
                del sv, ord_v, sv_s, vp_s
            del valid_mask, valid_p, pair_cnt, sidx_p

        run_idx_cpp = ext.build_dia_run_index(
            run, ms1_scans, [s[2] for s in strips], [s[3] for s in strips], n_threads
        )
        # The strip index owns its spectra. Only phosphosite localization still uses the raw run.
        n_spec_run = int(run.n_spectra)
        if not pair_phos_info:
            run = None
        sp_lens = np.fromiter((wp.size for wp in win_precs), dtype=np.int64, count=len(win_precs))
        strip_prec_off = np.empty(len(win_precs) + 1, dtype=np.int64)
        strip_prec_off[0] = 0
        np.cumsum(sp_lens, out=strip_prec_off[1:])
        strip_prec_ids = np.concatenate(win_precs) if int(strip_prec_off[-1]) > 0 else np.empty(0, dtype=np.int32)
        del win_precs
        lib_pmz_c = np.ascontiguousarray(library.precursor_mz, dtype=np.float64)
        lib_z_c = np.ascontiguousarray(library.charge, dtype=np.int32)
        lib_foff_c = np.ascontiguousarray(library.frag_offsets, dtype=np.int64)
        lib_fmz_c = np.ascontiguousarray(library.frag_mz, dtype=np.float64)
        lib_fint_c = np.ascontiguousarray(library.frag_int, dtype=np.float32)
        lib_pid_c = np.ascontiguousarray(library.pair_id, dtype=np.int32)

        def _run_pass(
            ms2_tol_p: float, ms2_shift_p: float, ms1_tol_p: float, ms1_shift_p: float,
            sigma_sc_p: float, rt_lo_all: np.ndarray, rt_hi_all: np.ndarray, top_p: int,
            raw_pick_mix: float = 0.25, do_xby: bool = True, run_nnls: bool = False,
            pred_rt_all: np.ndarray | None = None, rt_sigma_p: float = 0.0,
            min_frag_hits: int = 3, ms1_sig_p: float = 5.0, ms2_sig_p: float = 2.0,
        ) -> dict[str, np.ndarray]:
            off_use, ids_use, window = strip_prec_off, strip_prec_ids, None
            if cells is not None and mob is not None:
                window = mob.window()
                off_use, ids_use = whole_pairs(*cells.assign(own_mz_all, window), library.pair_id, n_pairs_u)
            if ids_use.size == 0 or not strips:
                return {}
            sb_use = seq_buf_all if do_xby else empty_bytes
            so_use = seq_off_all if do_xby else empty_i32
            ux_use = use_xby_all if do_xby else np.empty(0, dtype=np.uint8)
            prt_use = np.ascontiguousarray(pred_rt_all, dtype=np.float32) if pred_rt_all is not None else empty_f32
            fi_use = lib_fint_c
            h = ext.score_dia_all_strips_packed(
                run_idx_cpp, off_use, ids_use,
                lib_pmz_c, lib_z_c,
                np.ascontiguousarray(rt_lo_all, dtype=np.float32),
                np.ascontiguousarray(rt_hi_all, dtype=np.float32),
                lib_foff_c, lib_fmz_c, fi_use,
                ms2_tol_p, ms2_shift_p, ms1_tol_p, ms1_shift_p,
                sigma_sc_p, top_p, n_threads, raw_pick_mix,
                lib_pid_c, sb_use, so_use, ux_use, run_nnls,
                prt_use, rt_sigma_p, min_frag_hits, ms1_sig_p, ms2_sig_p,
                *(_mobility_arguments(mob, window, library.n_prec)),
            )
            if cells is not None and window is None and h["prec_idx"].size > 0:
                h = one_list_per_entry(h, top_p)
            return h if h["prec_idx"].size > 0 else {}

        # Progressive multi-round Pass-1 calibration (30k -> 70k -> 110k pair-symmetric subsets,
        # fast 2-fold OOF IRLS anchor selection, shift-invariant Round 0, iterative tolerance tightening)
        n_pairs_lib = max(1, n_pairs_u)
        ms2_shift, ms2_sig, ms2_sig_wide, ms2_tol = 0.0, 2.5, 0.0, 20.0
        ms1_shift, ms1_sig, ms1_tol = 0.0, 5.0, 15.0
        sigma_sc = 1.8
        cycle = float(np.median([np.median(np.diff(rts[w_sc])) for _, _, w_sc, _ in strips if w_sc.size > 1] or [0.05]))
        rt_mod = _fit_dia_rt_model(np.array([]), np.array([]), rt_min_v, rt_max_v, finest=cycle)
        n_anch = 0
        cal_rounds_info: list[int] = []
        cal_seed_info: list[dict] = []
        pass2_seed_info: dict = {}

        def _update_cal(h_c: dict[str, np.ndarray], anch_c: np.ndarray, sig_used: float, prev_ms2_shift: float, prev_ms1_shift: float, tol_used: float) -> None:
            nonlocal ms2_shift, ms2_sig, ms2_sig_wide, ms2_tol, ms1_shift, ms1_sig, ms1_tol, sigma_sc, rt_mod
            fp = h_c["frag_med_ppm"][anch_c].astype(np.float64)
            fp = fp[np.isfinite(fp)]
            if fp.size >= 15:
                d_shift = float(np.median(fp))
                ms2_shift = float(np.clip(prev_ms2_shift + d_shift, -50.0, 50.0))
                fm_ind = h_c["frag_mad_ppm"][anch_c].astype(np.float64)
                fm_ind = fm_ind[np.isfinite(fm_ind) & (fm_ind > 0.0)]
                sig_ind = float(np.median(fm_ind)) if fm_ind.size >= 15 else robust_mad(fp - d_shift, floor=2.0)
                if tol_used >= 20.0 and fp.size >= 40:
                    ms2_sig_wide = max(ms2_sig_wide, sig_ind)
                ms2_sig = max(1.8, sig_ind, ms2_sig_wide)
                crowd = ms2_lambda_ppm if mob is None else ms2_lambda_ppm * mob.share_seen(sampled_mobility)
                _tau_s = 2.0 * math.sqrt(max(0.0, (0.375 / max(1e-12, ms2_sig * crowd)) ** 0.4 - 1.0))
                ms2_tol = float(np.clip(_tau_s * ms2_sig, 8.5, 35.0))
            mp = h_c["ms1_ppm"][anch_c].astype(np.float64)
            mp = mp[np.isfinite(mp) & (h_c["ms1_area"][anch_c] > 0.0)]
            if mp.size >= 15:
                d_m1 = float(np.median(mp))
                ms1_shift = float(np.clip(prev_ms1_shift + d_m1, -50.0, 50.0))
                ms1_sig = robust_mad(mp - d_m1, floor=0.8)
                ms1_tol = float(np.clip(5.0 * ms1_sig, 5.0, 25.0))
            fw = h_c["fwhm_scans"][anch_c].astype(np.float64)
            fw = fw[np.isfinite(fw) & (fw > 0.0)]
            if fw.size >= 15:
                # Deconvolve sqrt-intensity matched-filter broadening (sig_sq = sqrt(2) * sig_lin)
                sig_sm_sq = float(np.median(fw)) / 2.35482
                sig_true_sq = float(np.sqrt(max(1.0, sig_sm_sq * sig_sm_sq - 1.6 * sig_used * sig_used)))
                sigma_sc = float(np.clip(sig_true_sq / 1.4142135623730951, 1.0, 12.0))
            apids = library.pair_id[h_c["prec_idx"][anch_c]]
            rt_new = _fit_dia_rt_model(pair_irt[apids], h_c["rt_apex"][anch_c].astype(np.float64), rt_min_v, rt_max_v, pair_rt_feats[apids], cycle)
            if rt_new.valid:
                rt_mod = rt_new

        cal_schedule = (
            (30000, 30.0, 25.0, 1.5, 0.0, True),
            (70000, 30.0, 25.0, 1.5, 7.0, False),
            (110000, 16.0, 10.0, 1.8, 5.5, False),
        )
        # What the direct search found, target or decoy, calibrates best; without one, evenly spaced pairs do.
        _direct_r = None if library.direct is None else library.direct.get(run_fp)
        cal_rank = _direct_r.pair_rank(library.pair_id, n_pairs_u) if _direct_r is not None else None
        for c_rd, (n_cal_tgt, def_ms2, def_ms1, def_sig, n_sig_rt, sh_inv) in enumerate(cal_schedule):
            if c_rd == 2 and n_anch >= 1000:
                break
            if n_pairs_u == 0:
                break
            cal_stride = max(1, n_pairs_lib // n_cal_tgt)
            cal_mask = (library.pair_id % cal_stride) == 0 if cal_rank is None else cal_rank[library.pair_id] < n_cal_tgt
            use_rt_win = (n_sig_rt > 0.0 and rt_mod.valid)
            if use_rt_win:
                if has_distinct_decoy_irt:
                    rlo_all_c, rhi_all_c = rt_mod.window_pairs(library.irt, prec_rt_feats, n_sigma=n_sig_rt, peak=math.sqrt(2.0) * sigma_sc * cycle)
                    rlo_c = np.where(cal_mask, rlo_all_c, rt_max_v + 1.0).astype(np.float32)
                    rhi_c = np.where(cal_mask, rhi_all_c, rt_min_v - 1.0).astype(np.float32)
                    del rlo_all_c, rhi_all_c
                else:
                    p_rlo_c, p_rhi_c = rt_mod.window_pairs(pair_irt, pair_rt_feats, n_sigma=n_sig_rt, peak=math.sqrt(2.0) * sigma_sc * cycle)
                    rlo_c = np.where(cal_mask, p_rlo_c[library.pair_id], rt_max_v + 1.0).astype(np.float32)
                    rhi_c = np.where(cal_mask, p_rhi_c[library.pair_id], rt_min_v - 1.0).astype(np.float32)
                    del p_rlo_c, p_rhi_c
            else:
                rlo_c = np.where(cal_mask, rt_min_v, rt_max_v + 1.0).astype(np.float32)
                rhi_c = np.where(cal_mask, rt_max_v, rt_min_v - 1.0).astype(np.float32)
            if c_rd == 0:
                t_m2, s_m2, t_m1, s_m1, sig_u, ms1_su = def_ms2, 0.0, def_ms1, 0.0, def_sig, 5.0
            elif n_anch >= 20:
                t_m2 = float(np.clip(ms2_tol, 8.5, 35.0))
                s_m2 = ms2_shift
                t_m1 = float(np.clip(ms1_tol * (1.15 if c_rd == 1 else 1.0), 5.0, 25.0))
                s_m1 = ms1_shift
                sig_u = sigma_sc
                ms1_su = ms1_sig
            else:
                t_m2, s_m2, t_m1, s_m1, sig_u, ms1_su = def_ms2, 0.0, def_ms1, 0.0, def_sig, 5.0
            hc = _run_pass(t_m2, s_m2, t_m1, s_m1, sig_u, rlo_c, rhi_c, 3,
                           raw_pick_mix=0.25, do_xby=False, run_nnls=False, ms1_sig_p=ms1_su)
            del cal_mask, rlo_c, rhi_c
            if not hc:
                cal_rounds_info.append(0)
                continue
            pidx_c1 = hc["prec_idx"].astype(np.int64)
            ist_c1 = library.decoy_rank[pidx_c1] == 0
            pid_c1 = library.pair_id[pidx_c1].astype(np.int64)
            rt_z_c1 = None
            if rt_mod.valid:
                if has_distinct_decoy_irt:
                    up_c, inv_c = np.unique(pidx_c1, return_inverse=True)
                    pr_c = rt_mod.predict_pairs(library.irt[up_c], prec_rt_feats, indices=up_c)
                else:
                    up_c, inv_c = np.unique(pid_c1, return_inverse=True)
                    pr_c = rt_mod.predict_pairs(pair_irt[up_c], pair_rt_feats, indices=up_c)
                rt_z_c1 = np.abs(hc["rt_apex"].astype(np.float64) - pr_c[inv_c]) / rt_mod.sigma_rt
                del pr_c, inv_c, up_c
            _slog: dict = {}
            anch_c = _fast_pass1_oof_anchors(hc, feat_names, ist_c1, pid_c1, pidx_c1, m, n_threads,
                                             rt_z1=rt_z_c1, shift_invariant=(sh_inv or n_anch < 20), seed_log=_slog)
            cal_seed_info.append(_slog)
            na_c = int(anch_c.sum())
            cal_rounds_info.append(na_c)
            if na_c >= 20:
                n_anch = na_c
                if mob is not None:
                    mob.learn(pidx_c1[anch_c], hc["mobility"][anch_c])
                _update_cal(hc, anch_c, sig_u, s_m2, s_m1, t_m2)
            del hc
            del anch_c, pidx_c1, pid_c1, ist_c1, rt_z_c1

        # Pass 2: calibrated RT window, complementary b/y scoring, & RT-adjusted chimeric NNLS + competition (top 3 peaks)
        if n_pairs_u > 0:
            if has_distinct_decoy_irt:
                rt_lo_2, rt_hi_2 = rt_mod.window_pairs(library.irt, prec_rt_feats, n_sigma=5.0, n_threads=n_threads, peak=math.sqrt(2.0) * sigma_sc * cycle)
                if rt_mod.valid:
                    pred_rt_2 = rt_mod.predict_pairs(library.irt, prec_rt_feats, n_threads=n_threads).astype(np.float32)
                    rt_sig_2 = float(rt_mod.sigma_rt)
                else:
                    pred_rt_2 = None
                    rt_sig_2 = 0.0
            else:
                p_rlo, p_rhi = rt_mod.window_pairs(pair_irt, pair_rt_feats, n_sigma=5.0, peak=math.sqrt(2.0) * sigma_sc * cycle)
                rt_lo_2 = p_rlo[library.pair_id]
                rt_hi_2 = p_rhi[library.pair_id]
                del p_rlo, p_rhi
                if rt_mod.valid:
                    p_pred = rt_mod.predict_pairs(pair_irt, pair_rt_feats).astype(np.float32)
                    pred_rt_2 = p_pred[library.pair_id]
                    del p_pred
                    rt_sig_2 = float(rt_mod.sigma_rt)
                else:
                    pred_rt_2 = None
                    rt_sig_2 = 0.0
        else:
            rt_lo_2 = empty_f32
            rt_hi_2 = empty_f32
            pred_rt_2 = None
            rt_sig_2 = 0.0

        t_p2 = time.perf_counter()
        h2 = _run_pass(ms2_tol, ms2_shift, ms1_tol, ms1_shift, sigma_sc, rt_lo_2, rt_hi_2, 3,
                       raw_pick_mix=0.25, do_xby=True, run_nnls=True,
                       pred_rt_all=pred_rt_2, rt_sigma_p=rt_sig_2, ms1_sig_p=ms1_sig, ms2_sig_p=ms2_sig)
        t_extract = time.perf_counter() - t_p2
        del rt_lo_2, rt_hi_2, run_idx_cpp, strip_prec_ids

        n_peaks_r = int(h2["prec_idx"].size) if h2 else 0
        win_part_r: dict[str, np.ndarray] | None = None
        rdiag_r: dict[str, Any] | None = None
        if h2 and n_peaks_r > 0:
            pidx2 = h2["prec_idx"]
            pid2 = library.pair_id[pidx2].astype(np.int64)
            dr2 = library.decoy_rank[pidx2]
            ist2 = dr2 == 0
            rt2 = h2["rt_apex"].astype(np.float64)
            fw2 = h2["fwhm_scans"].astype(np.float64)
            cv_gid2 = pair_cv_gid[pid2]
            _raw_r2 = h2["rank_score"].astype(np.float64, copy=False)
            if pred_rt_2 is not None and n_peaks_r > 0:
                _rt_nll2 = np.abs(rt2 - pred_rt_2[pidx2].astype(np.float64)) / rt_sig_2
                _rt_nll2 *= 1.027660372822083
                base_s2 = _raw_r2 - _rt_nll2
            else:
                _rt_nll2 = None
                base_s2 = _raw_r2
            del pred_rt_2
            ek2 = pidx2.astype(np.int64)
            _fidx2 = {nm: i for i, nm in enumerate(feat_names)}
            _icc2 = _fidx2.get("lib_cos_coel", -1)
            _icp2 = _fidx2.get("coel_p_wmean", -1)
            _sc_coel2 = None
            _drp_coel2 = None
            if _icc2 >= 0 and _icp2 >= 0 and n_peaks_r > 0:
                _sc_c2_raw = (
                    h2["X_base"][:, _icc2].astype(np.float64)
                    * h2["X_base"][:, _icp2].astype(np.float64)
                )
                _sc_coel2 = (
                    _sc_c2_raw - (robust_mad(_sc_c2_raw, floor=1e-4) / robust_mad(_raw_r2, floor=0.1)) * _rt_nll2
                    if _rt_nll2 is not None
                    else _sc_c2_raw
                )
                del _sc_c2_raw
                _drp_coel2 = _delta_rank_peak_contiguous(_sc_coel2, ek2)
            del _rt_nll2, _raw_r2
            pass2_seed_info = {"mode": "dual_union_infold"}
            drp2 = _delta_rank_peak_contiguous(base_s2, ek2)
            ridx2 = np.zeros(n_peaks_r, dtype=np.int32)
            chosen_r, sc_r, rtz_r, rdiag_r = _dia_group_cv_rescore_and_pick(
                h2["X_base"], drp2, feat_names, h2["is_staggered"].astype(bool),
                base_s2, ist2, pid2, ek2, h2["peak_rank"], ridx2, rt2, fw2,
                library.irt if has_distinct_decoy_irt else pair_irt,
                prec_rt_feats if has_distinct_decoy_irt and prec_rt_feats is not None else pair_rt_feats,
                [(rt_min_v, rt_max_v, cycle)], [rt_mod],
                [float(sigma_sc * 1.4142135623730951 * 2.35482)], m, n_threads,
                cv_group_id=cv_gid2,
                rt_key=ek2 if has_distinct_decoy_irt else None,
                decoy_rank=dr2,
                run_fp_hashes=np.asarray([run_fp_h], dtype=np.uint64),
                contiguous_entities=True, max_fit_neg=0,
                alt_base_score=_sc_coel2, alt_delta_rank_peak=_drp_coel2,
                more=_side_by_side(None if _direct_r is None else _direct_r.columns(pidx2, rt2, fw2 * cycle), None if mob is None else mob.evidence(pidx2, h2["mobility"])),
            )
            if library.displaced is not None and library.stratum is not None and _direct_r is not None:
                won = pidx2[chosen_r]
                sc_r = look_again_at_modified(
                    sc_r, ist2[chosen_r], library.stratum[won], pair_cv_gid[library.pair_id[won]], np.where(library.displaced[won], 0, dr2[chosen_r]), rt2[chosen_r], rtz_r,
                    library.charge[won], seq_off_all[won + 1] - seq_off_all[won],
                    np.column_stack([
                        own_ion_columns(library, won, h2["frag_areas"][chosen_r]), _direct_r.columns(won, rt2[chosen_r], fw2[chosen_r] * cycle),
                        h2["X_base"][np.ix_(chosen_r, [j for j, c in enumerate(feat_names) if "ms1" in c])],
                    ]), n_threads,
                )
            del cv_gid2, pid2, dr2, ek2, ist2, rt2, fw2, ridx2, _sc_coel2, _drp_coel2
            # Keep only the single winning peak per precursor for this run (frees rejected peaks immediately!)
            win_part_r = {
                "prec_idx": pidx2[chosen_r],
                "peak_rank": h2["peak_rank"][chosen_r],
                "apex_scan_idx": h2["apex_scan_idx"][chosen_r],
                "rt_apex": h2["rt_apex"][chosen_r],
                "fwhm_scans": h2["fwhm_scans"][chosen_r],
                "run_idx": np.full(chosen_r.size, r_i, dtype=np.int32),
                "rt_z": rtz_r,
                "frag_med_ppm": h2["frag_med_ppm"][chosen_r],
                "frag_mad_ppm": h2["frag_mad_ppm"][chosen_r],
                "ms1_ppm": h2["ms1_ppm"][chosen_r],
                "ms1_area": h2["ms1_area"][chosen_r],
                "xic_area": h2["xic_area"][chosen_r],
                "rank_score": h2["rank_score"][chosen_r],
                "base_score": base_s2[chosen_r],
                "score": sc_r,
                "delta_rank_peak": drp2[chosen_r],
                "X_base": h2["X_base"][chosen_r],
                "frag_areas": h2["frag_areas"][chosen_r],
                "mobility": h2["mobility"][chosen_r, 0] if mob is not None else np.zeros(chosen_r.size, dtype=np.float32),
                "strip": h2["strip"][chosen_r] if mob is not None else np.full(chosen_r.size, -1, dtype=np.int32),
            }
            del h2, base_s2, drp2
            del chosen_r, pidx2, sc_r, rtz_r

        elapsed_r = time.perf_counter() - tr0
        strip_dts = [float(np.median(np.diff(rts[w_sc]))) for _, _, w_sc, _ in strips if w_sc.size > 1]
        strip_dts = [d for d in strip_dts if d > 0.0]
        med_dt_r = float(np.median(strip_dts)) if strip_dts else 0.05
        rt_tol_comp_r = max(0.05, 1.5 * max(0.02, sigma_sc * med_dt_r))
        cal_entry = {
            "n_windows": len(strips),
            "n_anchors": n_anch,
            "cal_round_anchors": cal_rounds_info,
            "pass1_seed_selection": cal_seed_info,
            "pass2_seed_selection": pass2_seed_info,
            "ms2_shift_ppm": round(ms2_shift, 3),
            "ms2_sigma_ppm": round(ms2_sig, 3),
            "ms2_tol_ppm": round(ms2_tol, 3),
            "ms1_shift_ppm": round(ms1_shift, 3),
            "ms1_tol_ppm": round(ms1_tol, 3),
            "sigma_scans": round(sigma_sc, 3),
            "mobility": None if mob is None else mob.info(),
            "rt_sigma_min": round(float(rt_mod.sigma_rt), 4),
            "rt_ridge_used": bool(rt_mod.beta is not None),
            "rt_model_valid": bool(rt_mod.valid),
            "n_peaks_pass2": n_peaks_r,
            "pass2_extract_s": round(t_extract, 3),
            "wall_s": round(elapsed_r, 3),
        }
        meta_entry = {
            "run_id": run_id,
            "file": p.name,
            "mode": "dia",
            "n_spectra": n_spec_run,
            "ms1_ppm_mad": float(ms1_sig),
            "ms2_ppm_mad": float(ms2_sig),
            "rt_fwhm_scans": float(sigma_sc * 2.35482),
        }
        raw_ptm_r: list[dict[str, Any]] = []
        if pair_phos_info and win_part_r is not None:
            wp_pidx = win_part_r["prec_idx"]
            wp_pid = library.pair_id[wp_pidx].astype(np.int64)
            wp_dr = library.decoy_rank[wp_pidx]
            wp_ist = wp_dr == 0
            wp_sc = win_part_r["score"]
            wp_ap = win_part_r["apex_scan_idx"]
            _st_r = library.stratum[wp_pidx] if library.stratum is not None else None
            sq_init_r, _, _ = subgroup_calibrated_collapse_and_fdr(wp_sc, wp_ist, wp_pid, wp_pidx.astype(np.int64), m, _st_r)
            wrong_r = match_error(wp_sc, wp_ist, m)
            ms1_ppm_r = np.where(win_part_r["ms1_area"] > 0.0, win_part_r["ms1_ppm"].astype(np.float64), np.nan)
            scan_nums_r = np.asarray(meta["scan_num"])
            n_spec_r = int(run.n_spectra)
            best_by_key: dict[tuple[Any, ...], tuple[float, str, dict[str, Any], int]] = {}
            for j in np.flatnonzero(wp_ist).tolist():
                pi_v = int(wp_pidx[j])
                pid_v = int(wp_pid[j])
                pinfo = pair_phos_info.get(pid_v)
                if pinfo is None:
                    continue
                s_ap = int(wp_ap[j])
                if s_ap < 0 or s_ap >= n_spec_r:
                    continue
                kp, fp_l, fm_l, _ = pinfo
                seq_v = library.pep_seq[pi_v]
                z_v = int(library.charge[pi_v])
                ms_v = library.mod_seq[pi_v]
                sc_v = float(wp_sc[j])
                dkey = (s_ap, seq_v, z_v, kp, tuple(fp_l), tuple(round(x, 4) for x in fm_l))
                prev = best_by_key.get(dkey)
                if prev is not None and (prev[0] > sc_v or (prev[0] == sc_v and prev[1] <= ms_v)):
                    continue
                req_j = {
                    "run_id": run_id,
                    "prec_idx": pi_v,
                    "prec_mz": float(library.precursor_mz[pi_v]),
                    "spec_idx": s_ap,
                    "scan_num": int(scan_nums_r[s_ap]),
                    "sequence": seq_v,
                    "mod_sequence": ms_v,
                    "proteins": library.proteins[pi_v],
                    "is_target": True,
                    "pair_id": pid_v,
                    "decoy_rank": 0,
                    "charge": z_v,
                    "rt_apex": float(win_part_r["rt_apex"][j]),
                    "k_phospho": kp,
                    "fixed_var_pos": fp_l,
                    "fixed_var_mass": fm_l,
                    "base_score": float(win_part_r["base_score"][j]),
                }
                best_by_key[dkey] = (sc_v, ms_v, req_j, j)
            if best_by_key:
                items_p = sorted(best_by_key.values(), key=lambda x: (x[2]["spec_idx"], x[2]["sequence"], x[2]["charge"], x[1]))
                reqs_d = [it[2] for it in items_p]
                at_d = np.array([it[3] for it in items_p], dtype=np.int64)
                # Chromatographic XIC co-elution weighting across calibrated apex window (isomer-blind!)
                _hw_ptm = max(2, min(5, int(math.ceil(2.0 * max(1.0, float(sigma_sc))))))
                _win_sc_l = [w_sc.astype(np.int32).tolist() for _, _, w_sc, _ in strips]
                _win_sc_sets = [set(ws) for ws in _win_sc_l]
                _req_widx: list[int] = []
                for _rq in reqs_d:
                    _pmz_q = float(_rq["prec_mz"])
                    _sp_q = int(_rq["spec_idx"])
                    _w_best = -1
                    _best_mid = 1e18
                    for _wi_q, (_wlo_q, _whi_q, _, _) in enumerate(strips):
                        if float(_wlo_q) <= _pmz_q <= float(_whi_q) and _sp_q in _win_sc_sets[_wi_q]:
                            _d_mid = abs(_pmz_q - 0.5 * (float(_wlo_q) + float(_whi_q)))
                            if _d_mid < _best_mid:
                                _best_mid = _d_mid
                                _w_best = _wi_q
                    _req_widx.append(_w_best)
                _xic_run = ext.build_xic_filtered_dia_ptm_run(
                    run,
                    [int(r["spec_idx"]) for r in reqs_d],
                    [str(r["sequence"]) for r in reqs_d],
                    [int(r["charge"]) for r in reqs_d],
                    [int(r["k_phospho"]) for r in reqs_d],
                    [[int(x) for x in r["fixed_var_pos"]] for r in reqs_d],
                    [[float(x) for x in r["fixed_var_mass"]] for r in reqs_d],
                    _req_widx,
                    _win_sc_l,
                    float(ms2_tol), float(ms2_shift), int(_hw_ptm),
                    bool(pala_req), bool(carbam_req), int(n_threads),
                )
                raw_ptm_r, cal_entry["sites"] = _place_dia_phosphates(
                    _xic_run, reqs_d, wp_sc[at_d].astype(np.float64), sq_init_r[at_d] <= 0.01, wrong_r[at_d], pair_cv_gid[wp_pid[at_d]], ms1_ppm_r[at_d], float(ms1_tol),
                    win_part_r["rt_apex"][at_d] / cycle, win_part_r["fwhm_scans"][at_d], ext.ResidueMasses(carbam_req), ext.FragmentTolerance(float(ms2_tol), 0.0015, float(ms2_shift), 0.0), pala_req, n_threads,
                )
        if mob is not None:
            mob.finish()
        dia_runs.append({
            "fp": run_fp, "name": p.name, "path_str": str(p), "path": p, "fp_h": run_fp_h, "run_id": run_id,
            "win": win_part_r, "rdiag": rdiag_r, "meta": meta_entry, "cal": cal_entry, "ptm": raw_ptm_r,
            "ms2_tol": float(ms2_tol), "rt_tol_comp": rt_tol_comp_r, "s_lo": s_lo_arr,
            "strips": strips if len(paths) >= 2 else None,
            "ms1_scans": ms1_scans if len(paths) >= 2 else None,
            "mobility": mob, "cells": cells if len(paths) >= 2 else None,
            "cal_params": (
                float(ms2_tol), float(ms2_shift), float(ms1_tol), float(ms1_shift),
                float(sigma_sc), float(ms1_sig), float(ms2_sig), float(rt_min_v), float(rt_max_v),
            ),
        })
        del run

    del pair_rt_feats, prec_rt_feats, pair_irt

    # Order runs strictly by spectrum-content fingerprint (filename only breaks byte-identical ties)
    dia_runs.sort(key=lambda r: (r["fp"], r["name"], r["path_str"]))
    run_meta_rows = []
    cal_diags: dict[str, Any] = {}
    res_diags_all: list[dict[str, Any]] = []
    win_parts: list[dict[str, np.ndarray]] = []
    ptm_rows_dia: list[dict[str, Any]] = []
    run_ids: list[str] = []
    run_ms2_tol: list[float] = []
    run_rt_tol_comp: list[float] = []
    run_strip_lo: list[np.ndarray] = []
    for canon_ri, rec_r in enumerate(dia_runs):
        rid = rec_r["run_id"]
        run_ids.append(rid)
        run_meta_rows.append(rec_r["meta"])
        cal_diags[rid] = rec_r["cal"]
        run_ms2_tol.append(rec_r["ms2_tol"])
        run_rt_tol_comp.append(rec_r["rt_tol_comp"])
        run_strip_lo.append(rec_r["s_lo"])
        if rec_r["rdiag"] is not None:
            res_diags_all.append(rec_r["rdiag"])
        wp_r = rec_r.pop("win")
        if wp_r is not None:
            wp_r["run_idx"].fill(np.int32(canon_ri))
            win_parts.append(wp_r)
        if rec_r.get("ptm"):
            canon_tag = f"{canon_ri:08d}"
            for pr in rec_r["ptm"]:
                pr["row"]["_orig_run_id"] = rid
                pr["row"]["_canon_ri"] = canon_ri
                pr["row"]["run_id"] = canon_tag
            ptm_rows_dia.extend(rec_r["ptm"])

    if not win_parts:
        return _empty_result("dia", run_meta_rows, {"calibration": cal_diags}, design=design)

    win_d = _join_dia_winners(win_parts)
    del win_parts
    pidx_c = win_d["prec_idx"]
    ridx_c = win_d["run_idx"]
    pid_c = library.pair_id[pidx_c].astype(np.int32)
    dr_c = library.decoy_rank[pidx_c]
    ist_c = dr_c == 0
    own_score = _compete_dia_fragments(
        win_d["score"], pidx_c, pid_c, dr_c, ridx_c,
        win_d["rt_apex"], win_d["frag_areas"],
        library, run_ms2_tol, run_rt_tol_comp, run_strip_lo,
        n_threads=n_threads, strip=win_d["strip"], mobility=win_d["mobility"],
        run_mobility_tol=[np.inf if rec_r["mobility"] is None else 3.0 * math.sqrt(2.0) * rec_r["mobility"].scatter for rec_r in dia_runs],
    )
    own_score = np.asarray(own_score, dtype=np.float64)
    # Peptides and proteins of the whole library: one that was searched and not seen counts as well.
    known = t_lib_idx >= 0
    known[pid_c] = True
    uniq_pids = np.flatnonzero(known).astype(np.int32)
    prot_lib = library.proteins
    uniq_il_for_pid, all_prots, off_p, ids_p_arr = ext.build_dia_il_prot_csr(uniq_pids, t_lib_idx, pair_seqs, prot_lib)
    n_il = int(off_p.size) - 1
    pid_to_il = np.empty(n_pairs_u, dtype=np.int32)
    pid_to_il[uniq_pids] = uniq_il_for_pid
    orig_ids = pid_to_il[pid_c]
    pep_of_row, pid_i64, pidx_i64 = orig_ids.astype(np.int64), pid_c.astype(np.int64), pidx_c.astype(np.int64)
    space = SearchSpace.complete(off_p, ids_p_arr, len(all_prots))
    not_disp_c = None if library.displaced is None else ~library.displaced[pidx_c]
    own_global = _tail_align_multirun_scores(own_score, ist_c, pid_c, ridx_c, len(run_ids))
    prior_diag: dict[str, Any] = {}
    run_prec_q: np.ndarray | None = None
    mbr_fa_ov = None
    mbr_diag: dict[str, Any] = {"enabled": False, "n_runs": len(run_ids)}
    if len(run_ids) >= 2:
        def q_in_run(score: np.ndarray, rows: np.ndarray) -> np.ndarray:
            stratum = library.stratum[pidx_c[rows]] if library.stratum is not None else None
            if stratum is None or np.unique(stratum).size <= 1:
                return _fast_mk_qvalues(score, ist_c[rows], pid_i64[rows], m, n_pairs_u)[0]
            if library.displaced is not None:
                return stratified_mk_qvalues(score, ist_c[rows], pid_i64[rows], m, stratum)[0]
            return marginal_subgroup_mk_qvalues(score, ist_c[rows], pid_i64[rows], m, stratum)

        rescored = own_score.copy()
        run_prec_q, own_q = np.ones(pidx_c.size, dtype=np.float64), np.ones(pidx_c.size, dtype=np.float64)
        for r in range(len(run_ids)):
            mr = np.flatnonzero(ridx_c == r)
            if mr.size == 0:
                continue
            fit_mr = mr if not_disp_c is None else mr[not_disp_c[mr]]
            odds = MatchOdds(own_score[fit_mr], ist_c[fit_mr], pep_of_row[fit_mr], space, m, True, n_threads)
            rescored[mr], prior_diag[run_ids[r]] = odds(own_score[mr], pep_of_row[mr]), odds.info
            run_prec_q[mr], own_q[mr] = q_in_run(rescored[mr], mr), q_in_run(own_score[mr], mr)
        own_global, mbr_fa_ov, mbr_diag = _run_dia_symmetric_mbr(
            dia_runs, pidx_c, ridx_c, pid_i64, ist_c,
            own_score, own_global, win_d["rt_apex"], win_d["rt_z"],
            library, pair_cv_gid, seq_buf_all, seq_off_all, use_xby_all,
            n_pairs_u, m, n_threads, q_run=own_q,
        )
        del own_q, mr
    # What the other peptides of its proteins say joins the evidence that a precursor has from all runs.
    once = np.flatnonzero(_fast_collapse_and_fdr(own_global, ist_c, pid_i64, pidx_i64, m, library.n_prec, n_pairs_u)[1])
    once_fit = once if not_disp_c is None else once[not_disp_c[once]]
    odds = MatchOdds(own_global[once_fit], ist_c[once_fit], pep_of_row[once_fit], space, m, True, n_threads)
    global_scores = odds(own_global, pep_of_row)
    prior_diag["experiment"] = odds.info
    if len(run_ids) == 1:
        rescored = global_scores
    for rec_r in dia_runs:
        rec_r["strips"] = rec_r["ms1_scans"] = rec_r["cells"] = rec_r["mobility"] = None
    run_id_arr = np.array(run_ids, dtype=object)

    precs_dict: dict[str, Any] = {
        "prec_idx": pidx_c,
        "peak_rank": win_d["peak_rank"],
        "apex_scan_idx": win_d["apex_scan_idx"],
        "rt_apex": win_d["rt_apex"],
        "fwhm_scans": win_d["fwhm_scans"],
        "run_idx": ridx_c,
        "run_id": run_id_arr[ridx_c],
        "pair_id": pid_c,
        "decoy_rank": dr_c,
        "is_target": ist_c,
        "charge": library.charge[pidx_c],
        "irt": library.irt[pidx_c],
        "rt_z": win_d["rt_z"],
        "frag_med_ppm": win_d["frag_med_ppm"],
        "frag_mad_ppm": win_d["frag_mad_ppm"],
        "ms1_ppm": win_d["ms1_ppm"],
        "ms1_area": win_d["ms1_area"],
        "xic_area": win_d["xic_area"],
        "rank_score": win_d["rank_score"],
        "base_score": win_d["base_score"],
        "own_score": own_score,
        "score": rescored,
        "delta_rank_peak": win_d["delta_rank_peak"],
    }
    if bool((win_d["mobility"] > 0.0).any()):
        precs_dict["ion_mobility"] = win_d["mobility"]          # 1/K0 of the fragments, in V s / cm^2
    X_win = win_d["X_base"]
    for j, c in enumerate(feat_names):
        if c not in precs_dict:
            precs_dict[c] = X_win[:, j]
    fa_c = win_d["frag_areas"]
    for fi in range(12):
        precs_dict[f"fa_{fi}"] = fa_c[:, fi]
    del win_d
    res_diag: dict[str, Any] = dict(res_diags_all[0]) if len(res_diags_all) == 1 else {
        "per_run": res_diags_all,
        "n_rows_peaks": int(sum(d["n_rows_peaks"] for d in res_diags_all)),
        "used_rescoring": any(d["used_rescoring"] for d in res_diags_all),
        "converged": all(d["converged"] for d in res_diags_all),
        "hgb_cap_hit": any(d.get("hgb_cap_hit", False) for d in res_diags_all),
    }

    res_diag["protein_prior"] = prior_diag

    # Precursor-level Multi-Knockoff+ q-values (global across runs: best score per prec_idx, compete within pair_id)
    _st_all = library.stratum[pidx_c] if library.stratum is not None else None
    _semi_all = (_st_all >> 24) if _st_all is not None else None
    if _st_all is None or np.unique(_st_all).size <= 1:
        prec_q, _ = _fast_collapse_and_fdr(
            global_scores, ist_c, pid_i64, pidx_i64, m, library.n_prec, n_pairs_u
        )
    else:
        by_group = stratified_collapse_and_fdr if library.displaced is not None else subgroup_calibrated_collapse_and_fdr
        prec_q = by_group(global_scores, ist_c, pid_i64, pidx_i64, m, _st_all)[0]
    if run_prec_q is None:
        run_prec_q = prec_q
    precs_dict["precursor_q"] = prec_q
    precs_dict["run_precursor_q"] = run_prec_q
    precs_dict["spectrum_q"] = prec_q

    # Peptide-level & picked protein-group FDR
    pep_entity = pep_of_row * (m + 1) + dr_c.astype(np.int64)
    # Decoys that keep the peptide of their target test its modification or its charge; about peptides and proteins they say nothing.
    of_pep = np.arange(pidx_c.size) if library.displaced is None else np.flatnonzero(~library.displaced[pidx_c])
    pep_q = np.ones(pidx_c.size, dtype=np.float64)
    pep_q[of_pep], pep_best_m = _fast_collapse_and_fdr(
        global_scores[of_pep], ist_c[of_pep], pep_of_row[of_pep], pep_entity[of_pep], m, n_il * (m + 1), n_il
    )
    if _semi_all is not None and np.unique(_semi_all).size > 1:
        _pepq_semi, _ = stratified_collapse_and_fdr(
            global_scores[of_pep], ist_c[of_pep], pep_of_row[of_pep], pep_entity[of_pep], m, _semi_all[of_pep]
        )
        pep_q[of_pep] = np.maximum(pep_q[of_pep], _pepq_semi)
    precs_dict["orig_pep_id"] = orig_ids
    precs_dict["peptide_q"] = pep_q

    pb_idx = of_pep[np.flatnonzero(pep_best_m)]
    # Proteins rest on what the peptides show by themselves: their prior came from the proteins.
    alone = of_pep[np.flatnonzero(_fast_collapse_and_fdr(own_global[of_pep], ist_c[of_pep], pep_of_row[of_pep], pep_entity[of_pep], m, n_il * (m + 1), n_il)[1])]
    del pep_best_m
    groups = infer_protein_groups(own_global[alone], dr_c[alone].astype(np.int32), orig_ids[alone], off_p, ids_p_arr, all_prots, m, n_threads)
    proteins = groups.table

    # Materialize sequence/protein/protein_group strings via dense Arrow/object take (avoids 17.7M Python loops).
    # A peptide without a group (the library names no protein for it) keeps the library's protein text.
    every = np.repeat(np.arange(n_il, dtype=np.int64), m + 1), np.tile(np.arange(m + 1, dtype=np.int64), n_il)
    pg_q_table = groups.q_of(*every)
    own_text = [""] * n_il
    for op_k, ti_k in zip(uniq_il_for_pid.tolist(), t_lib_idx[uniq_pids].tolist()):
        own_text[op_k] = own_text[op_k] or prot_lib[ti_k]
    pg_table = groups.name_of(*every, [t if r == 0 else f"DECOY_{r}|{t}" for t in own_text for r in range(m + 1)])
    del every, own_text

    pa_pseq = _build_pa_large_str(library.pep_seq)
    pa_mseq = _build_pa_large_str(library.mod_seq)
    pa_prot = _build_pa_large_str(prot_lib)
    pa_pg = _build_pa_large_str(pg_table)
    del pg_table
    precs_dict["sequence"] = _take_str_series(pa_pseq, pidx_c)
    precs_dict["mod_sequence"] = _take_str_series(pa_mseq, pidx_c)
    precs_dict["proteins"] = _take_str_series(pa_prot, pidx_c)
    precs_dict["protein_group"] = _take_str_series(pa_pg, pep_entity)
    precs_dict["protein_q"] = pg_q_table[pep_entity]
    if len(run_ids) >= 2:
        run_prot_q = np.ones(pidx_c.size, dtype=np.float64)
        for _ri in range(len(run_ids)):
            _mr = of_pep[ridx_c[of_pep] == _ri]
            if _mr.size == 0:
                continue
            _, _pbm_r = _fast_collapse_and_fdr(
                own_score[_mr], ist_c[_mr], pep_of_row[_mr], pep_entity[_mr], m, n_il * (m + 1), n_il
            )
            _pbi_r = _mr[np.flatnonzero(_pbm_r)]
            _groups_r = infer_protein_groups(
                own_score[_pbi_r], dr_c[_pbi_r].astype(np.int32), orig_ids[_pbi_r], off_p, ids_p_arr, all_prots, m, n_threads
            )
            run_prot_q[_mr] = _groups_r.attested_q_of(orig_ids[_mr], dr_c[_mr], groups)
        precs_dict["run_protein_q"] = run_prot_q
        del run_prot_q
    else:
        precs_dict["run_protein_q"] = precs_dict["protein_q"]
    del pg_q_table

    precs = pd.DataFrame(precs_dict, copy=False)
    pb_ord = pb_idx[np.lexsort((-rescored[pb_idx], pep_q[pb_idx]))]
    # Build peptides table via contiguous 2D slice of X_win & fa_c (avoids 112 strided-view iloc gathers)
    X_pb = X_win[pb_ord]
    fa_pb = fa_c[pb_ord]
    del X_win
    pep_dict: dict[str, Any] = {}
    feat_set = set(feat_names)
    fa_set = {f"fa_{fi}" for fi in range(12)}
    pidx_pb = pidx_c[pb_ord]
    ent_pb = pep_entity[pb_ord]
    for col, val in precs_dict.items():
        if col in feat_set or col in fa_set or col in ("sequence", "mod_sequence", "proteins", "protein_group"):
            continue
        pep_dict[col] = val[pb_ord]
    for j, c in enumerate(feat_names):
        if c not in pep_dict:
            pep_dict[c] = X_pb[:, j]
    for fi in range(12):
        pep_dict[f"fa_{fi}"] = fa_pb[:, fi]
    pep_dict["sequence"] = _take_str_series(pa_pseq, pidx_pb)
    pep_dict["mod_sequence"] = _take_str_series(pa_mseq, pidx_pb)
    pep_dict["proteins"] = _take_str_series(pa_prot, pidx_pb)
    pep_dict["protein_group"] = _take_str_series(pa_pg, ent_pb)
    peptides = pd.DataFrame(pep_dict, copy=False)
    del pa_pseq, pa_mseq, pa_prot, pa_pg

    # Vectorized interference-weighted cross-run precursor quant -> MaxLFQ protein roll-up
    prot_mat, cnt_mat, norm_shifts = _quantify_dia_proteins(precs, run_ids, fdr, n_threads=n_threads, mbr_fa_override=mbr_fa_ov)

    run_obs = pd.DataFrame(run_meta_rows).set_index("run_id")
    run_obs["norm_shift_log2"] = run_obs.index.map(lambda r: norm_shifts.get(r, 0.0))
    _attach_design(run_obs, design)

    if ptm_rows_dia:
        # Fu & Qian (2014) subgroup Multi-Knockoff+ FDR on phospho-bearing DIA precursors
        _ph_pids = np.fromiter(pair_phos_info.keys(), dtype=np.int64, count=len(pair_phos_info))
        _pid_d = np.asarray(precs_dict["pair_id"], dtype=np.int64)
        _ph_m_d = np.isin(_pid_d, _ph_pids)
        if bool(np.any(_ph_m_d)):
            _q_ph_d, _ = collapse_and_fdr(
                global_scores[_ph_m_d], ist_c[_ph_m_d], _pid_d[_ph_m_d], pidx_c[_ph_m_d].astype(np.int64), m
            )
            _q_eff_d = np.maximum(prec_q[_ph_m_d], _q_ph_d)
            _wrong_d = np.maximum(match_error(global_scores, ist_c, m)[_ph_m_d], match_error(global_scores[_ph_m_d], ist_c[_ph_m_d], m))
            key_q_d = dict(zip(zip(ridx_c[_ph_m_d].tolist(), pidx_c[_ph_m_d].tolist()), zip(_q_eff_d.tolist(), global_scores[_ph_m_d].tolist(), _wrong_d.tolist())))
        else:
            key_q_d = {}
        for rec in ptm_rows_dia:
            row = rec["row"]
            row["spectrum_q"], row["score"], row["match_error"] = key_q_d.get((row["_canon_ri"], row["prec_idx"]), (1.0, 0.0, 1.0))
            row["precursor_q"] = row["spectrum_q"]
        loc_rows_d = finalize_phospho_localization(ptm_rows_dia, fdr=fdr, flr=flr)
        for lr_row in loc_rows_d:
            orig_rid = lr_row.pop("_orig_run_id", None)
            lr_row.pop("_canon_ri", None)
            if orig_rid is not None:
                lr_row["run_id"] = orig_rid
        ptm_df_d = pd.DataFrame(loc_rows_d)
    else:
        ptm_df_d = pd.DataFrame(columns=_EMPTY_PTM_COLS)

    diag = {
        "mode": "dia",
        "n_library_precursors_total": int(library.n_prec),
        "n_decoys_per_target": m,
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "calibration": cal_diags,
        "rescoring": res_diag,
        "mbr": mbr_diag,
        "converged": bool(res_diag.get("converged", True)),
        "nan_count": int(np.isnan(rescored).sum() + np.isnan(global_scores).sum() + np.isnan(prec_q).sum()),
        "inf_count": int(np.isinf(rescored).sum() + np.isinf(global_scores).sum() + np.isinf(prec_q).sum()),
        "cap_hit": not bool(res_diag.get("converged", True)),
        "hgb_cap_hit": bool(res_diag.get("hgb_cap_hit", False)),
        "fdr_target": float(fdr),
        "flr_target": float(flr),
    }
    return CupellaResult(
        mode="dia", psms=precs, peptides=peptides, proteins=proteins,
        ptm_sites=ptm_df_d, protein_matrix=prot_mat, precursor_counts=cnt_mat,
        run_metadata=run_obs, diagnostics=diag,
    )


def _quantify_dia_proteins(
    precs: pd.DataFrame,
    run_ids: list[str],
    fdr: float,
    n_threads: int = 1,
    mbr_fa_override: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    conf_m = (
        precs["is_target"].to_numpy(dtype=bool)
        & (precs["precursor_q"].to_numpy(dtype=np.float64) <= fdr)
        & (precs["protein_q"].to_numpy(dtype=np.float64) <= fdr)
    )
    if "run_precursor_q" in precs.columns:
        conf_m &= precs["run_precursor_q"].to_numpy(dtype=np.float64) <= fdr
    if "run_protein_q" in precs.columns:
        conf_m &= precs["run_protein_q"].to_numpy(dtype=np.float64) <= fdr
    if not conf_m.any():
        return pd.DataFrame(index=pd.Index([], name="protein_group"), columns=run_ids), pd.DataFrame(index=pd.Index([], name="protein_group"), columns=run_ids), {r: 0.0 for r in run_ids}
    n_runs = len(run_ids)
    conf_idx = np.flatnonzero(conf_m)
    n_fa = 6
    fa_mat = np.column_stack([precs[f"fa_{i}"].to_numpy(dtype=np.float64)[conf_idx] for i in range(n_fa)])
    has_ms1_col = "ms1_area" in precs.columns
    ms1_vec = precs["ms1_area"].to_numpy(dtype=np.float64)[conf_idx] if has_ms1_col else None
    pidx = precs["prec_idx"].to_numpy(dtype=np.int64)[conf_idx]
    if "run_idx" in precs.columns:
        ridx = precs["run_idx"].to_numpy(dtype=np.int64)[conf_idx]
    else:
        run_pos = {r: i for i, r in enumerate(run_ids)}
        ridx = np.fromiter((run_pos[r] for r in precs["run_id"].iloc[conf_idx]), dtype=np.int64, count=conf_idx.size)
    pg_codes, pg_uniques = pd.factorize(precs["protein_group"].iloc[conf_idx], sort=True)
    n_pg = len(pg_uniques)

    # Sort once by (pg_code, prec_idx, run_idx)
    ord_q = np.lexsort((ridx, pidx, pg_codes))
    pg_s = pg_codes[ord_q]
    pi_s = pidx[ord_q]
    ri_s = ridx[ord_q]
    fa_s = fa_mat[ord_q]
    ms1_s = ms1_vec[ord_q] if ms1_vec is not None else None

    prot_arr = np.full((n_pg, n_runs), np.nan, dtype=np.float64)
    cnt_arr = np.zeros((n_pg, n_runs), dtype=np.int32)

    if n_runs == 1:
        sums = np.sum(np.maximum(0.0, fa_s), axis=1)
        pos = sums > 0.0
        if pos.any():
            pg_p = pg_s[pos]
            tot_pg = np.bincount(pg_p, weights=sums[pos], minlength=n_pg)
            cnt_pg = np.bincount(pg_p, minlength=n_pg).astype(np.int32)
            ok = tot_pg > 0.0
            prot_arr[ok, 0] = np.log2(tot_pg[ok])
            cnt_arr[:, 0] = cnt_pg
    else:
        # Pack all unique (pg_code, prec_idx) into one contiguous (n_up, n_runs, n_fa) tensor for C++ batch quant
        new_up = np.empty(pg_s.size, dtype=bool)
        new_up[0] = True
        new_up[1:] = (pi_s[1:] != pi_s[:-1]) | (pg_s[1:] != pg_s[:-1])
        up_starts = np.flatnonzero(new_up)
        n_up = int(up_starts.size)
        up_id = np.cumsum(new_up) - 1
        present_mask = np.zeros((n_up, n_runs), dtype=bool)
        present_mask[up_id, ri_s] = True
        F_batch = np.zeros((n_up, n_runs, n_fa), dtype=np.float64)
        F_batch[up_id, ri_s, :] = fa_s
        M1_batch: np.ndarray | None = None
        if ms1_s is not None:
            M1_batch = np.zeros((n_up, n_runs), dtype=np.float64)
            M1_batch[up_id, ri_s] = np.where(np.isfinite(ms1_s) & (ms1_s > 0.0), ms1_s, 0.0)
        if mbr_fa_override is not None:
            # mbr_fa_override = (cand_p (M,), p3_fa (M, R, 6), replace_mask (M, R))
            cp_ov, fa_ov, rm_ov = mbr_fa_override
            up_pidx = pi_s[up_starts]
            max_p = int(max(up_pidx.max(), cp_ov.max())) + 1 if cp_ov.size > 0 else 0
            if max_p > 0:
                p_to_ci = np.full(max_p, -1, dtype=np.int32)
                p_to_ci[cp_ov] = np.arange(cp_ov.size, dtype=np.int32)
                ci_u = p_to_ci[up_pidx]
                has_u = ci_u >= 0
                if has_u.any():
                    ui_sel = np.flatnonzero(has_u)
                    ci_sel = ci_u[has_u]
                    rm_sub = rm_ov[ci_sel] & present_mask[ui_sel]
                    F_batch[ui_sel[:, None], np.arange(n_runs)[None, :], :] = np.where(
                        rm_sub[:, :, None],
                        fa_ov[ci_sel, :, :n_fa].astype(np.float64),
                        F_batch[ui_sel[:, None], np.arange(n_runs)[None, :], :],
                    )
        has_ms2 = np.any(np.isfinite(F_batch) & (F_batch > 0.0), axis=2)
        if M1_batch is not None:
            M1_batch = np.where(has_ms2, M1_batch, 0.0)
        up_pg = pg_s[up_starts]
        pg_starts = np.flatnonzero(np.concatenate(([True], up_pg[1:] != up_pg[:-1]))).astype(np.int64)
        pg_ends = np.concatenate((pg_starts[1:], [n_up])).astype(np.int64)
        pg_ids = up_pg[pg_starts]
        prot_out = np.asarray(
            ext.transition_maxlfq_batch(F_batch, M1_batch, pg_starts, pg_ends, int(max(1, n_threads))),
            dtype=np.float64,
        )
        prot_arr[pg_ids, :] = prot_out
        for idx_g, (s_i, e_i) in enumerate(zip(pg_starts.tolist(), pg_ends.tolist())):
            cnt_arr[int(pg_ids[idx_g]), :] = np.sum(has_ms2[s_i:e_i], axis=0).astype(np.int32)

    pg_names = pg_uniques.tolist()
    df_mat = pd.DataFrame(prot_arr, index=pg_names, columns=run_ids)
    df_mat.index.name = "protein_group"
    df_cnt = pd.DataFrame(cnt_arr, index=pg_names, columns=run_ids)
    df_cnt.index.name = "protein_group"
    df_norm, shifts = delayed_normalize_runs(df_mat)
    return df_norm, df_cnt, shifts


_EMPTY_PSM_COLS = ["run_id", "scan_num", "sequence", "charge", "own_score", "score", "spectrum_q", "peptide_q", "protein_q", "run_protein_q", "is_target", "decoy_rank", "proteins"]
_EMPTY_DIA_PSM_COLS = ["run_id", "run_idx", "prec_idx", "pair_id", "sequence", "mod_sequence", "charge", "rt_apex", "own_score", "score", "precursor_q", "run_precursor_q", "spectrum_q", "peptide_q", "protein_q", "run_protein_q", "is_target", "decoy_rank", "proteins", "protein_group"]
_EMPTY_PEP_COLS = ["run_id", "sequence", "own_score", "score", "peptide_q", "protein_q", "run_protein_q", "is_target", "decoy_rank", "proteins"]
_EMPTY_PTM_COLS = ["run_id", "scan_num", "sequence", "localized_sites_1based", "localized_residues", "site_prob", "n_isomers", "is_target", "is_pala_decoy", "spectrum_q", "lflr", "global_flr", "passes_flr"]
_EMPTY_META_COLS = ["run_id", "file", "mode", "n_spectra"]


def _normalize_design(design: pd.DataFrame | str | Path | None) -> pd.DataFrame | None:
    if design is None:
        return None
    if isinstance(design, (str, Path)):
        df = pd.read_csv(design, sep="\t", dtype={"run_id": str})
        if "run_id" in df.columns:
            raw_rid = pd.read_csv(design, sep="\t", usecols=["run_id"], dtype={"run_id": str}, keep_default_na=False)["run_id"]
            df["run_id"] = raw_rid.mask(raw_rid == "", np.nan)
    else:
        df = design.copy()
    if "run_id" not in df.columns:
        raise ValueError("Design table must contain a required 'run_id' column")
    rcol = df["run_id"]
    if rcol.isna().any():
        raise ValueError("Design table contains missing values in 'run_id'")
    check_col = rcol.cat.categories if isinstance(rcol.dtype, pd.CategoricalDtype) else rcol
    if (
        pd.api.types.is_bool_dtype(check_col)
        or pd.api.types.is_float_dtype(check_col)
        or pd.api.types.is_complex_dtype(check_col)
        or pd.api.types.is_datetime64_any_dtype(check_col)
        or pd.api.types.is_timedelta64_dtype(check_col)
        or (check_col.dtype == object and any(isinstance(v, (bool, np.bool_, float, np.floating, complex, np.complexfloating, pd.Timestamp, pd.Timedelta)) for v in check_col))
    ):
        raise ValueError("Design table 'run_id' must be string or integer dtype, not float or bool (or complex, datetime, timedelta)")
    df["run_id"] = rcol.astype(str)
    if (df["run_id"].str.strip() == "").any():
        raise ValueError("Design table contains empty or whitespace-only 'run_id' entries")
    if df["run_id"].duplicated().any():
        dups = sorted(df.loc[df["run_id"].duplicated(), "run_id"].unique().tolist())
        raise ValueError(f"Design table contains duplicate run_id entries: {dups[:5]}")
    return df


def _attach_design(run_obs: pd.DataFrame, design: pd.DataFrame | None) -> None:
    if design is None:
        return
    dd = design.set_index("run_id") if "run_id" in design.columns else design.copy()
    dd.index = dd.index.astype(str)
    if len(dd) > 0 and len(run_obs) > 0 and not (dd.index.get_indexer(run_obs.index) >= 0).any():
        raise ValueError(f"Design table contains no 'run_id' matching search runs: {list(run_obs.index)[:5]}")
    for col in dd.columns:
        run_obs[col] = dd[col].reindex(run_obs.index)


def _empty_result(
    mode: str,
    run_meta_rows: list[dict[str, Any]],
    diag: dict[str, Any],
    design: pd.DataFrame | None = None,
) -> CupellaResult:
    diag = {"converged": True, "nan_count": 0, "inf_count": 0, "cap_hit": False, "hgb_cap_hit": False, **diag}
    if run_meta_rows:
        obs = pd.DataFrame(run_meta_rows).set_index("run_id")
        _attach_design(obs, design)
    else:
        obs = pd.DataFrame(columns=_EMPTY_META_COLS).set_index("run_id")
    rids = list(obs.index)
    pg_idx = pd.Index([], name="protein_group")
    return CupellaResult(
        mode=mode,
        psms=pd.DataFrame(columns=_EMPTY_DIA_PSM_COLS if mode == "dia" else _EMPTY_PSM_COLS),
        peptides=pd.DataFrame(columns=_EMPTY_PEP_COLS),
        proteins=pd.DataFrame(columns=list(PROTEIN_COLUMNS)),
        ptm_sites=pd.DataFrame(columns=_EMPTY_PTM_COLS),
        protein_matrix=pd.DataFrame(index=pg_idx, columns=rids),
        precursor_counts=pd.DataFrame(index=pg_idx, columns=rids),
        run_metadata=obs,
        diagnostics=diag,
    )


def search(
    spectra: str | Path | Sequence[str | Path],
    fasta: str | Path | None = None,
    *,
    library: str | Path | SpectralLibrary | None = None,
    modifications: Sequence[str] | None = None,
    enzyme: str = "trypsin",
    design: pd.DataFrame | str | Path | None = None,
    fdr: float = 0.01,
    flr: float = 0.01,
    threads: int | None = None,
    label_impurities: str | Path | pd.DataFrame | None = None,
    decoy_seed: int = 0,
) -> CupellaResult:
    """Run zero-tuning, entrapment-audited DDA or DIA proteomics search and quantification.

    Acquisition mode (DDA vs DIA), MS2 resolution (FTMS vs ITMS), mass shift/tolerance,
    retention-time alignment, and chromatographic peak width are all self-calibrated directly
    from the input spectra. `label_impurities` is the isotope table on the certificate of a TMT lot; without it, isotopic
    impurities are computed from the atoms of the labels.
    """
    if not (0.0 < fdr < 1.0) or not (0.0 < flr < 1.0):
        raise ValueError("fdr and flr must lie strictly in (0, 1)")
    if isinstance(spectra, (str, Path)):
        paths = [Path(spectra)]
    else:
        paths = [Path(s) for s in spectra]
    if not paths:
        raise ValueError("At least one spectra file (.mzML, .mgf or a timsTOF .d folder) is required")
    for p in paths:
        if not p.is_file() and not is_tims(p):
            raise FileNotFoundError(f"Spectra file not found: {p}")
    paths = sorted(paths, key=lambda p: (p.name, str(p)))
    fasta_path = Path(fasta) if fasta is not None else None
    if fasta_path is None and library is None:
        raise ValueError("Provide a FASTA database, a spectral library, or both")
    if fasta_path is not None and not fasta_path.is_file():
        raise FileNotFoundError(f"FASTA file not found: {fasta_path}")

    n_threads = int(threads) if threads is not None and threads > 0 else max(1, min(16, os.cpu_count() or 1))
    design_df = _normalize_design(design)

    # Detect acquisition mode from the first run (unless library explicitly given)
    first_run = None
    if library is not None:
        mode = "dia"
    else:
        first_run = _load_run(paths[0], n_threads)
        m0 = first_run.metadata()
        mode = detect_acquisition_mode(m0)

    enz_parsed = _parse_enzyme(enzyme)
    enz_name, enz_code, _, _, _ = enz_parsed
    ox_m, phos, pala, carbam, cvar_mods, cstat_mods, tmt_kit = _parse_modifications_ext(modifications)
    if label_impurities is not None and tmt_kit is None:
        raise ValueError("label_impurities needs a TMT kit among the modifications")
    impurities = None if label_impurities is None else read_impurities(label_impurities)
    if impurities is not None and tmt_kit is not None:
        neighbour_matrices([name for name, _ in _TMT_KITS[tmt_kit][1]], "tmtpro", impurities)      # refuses a table without all channels before the search
    if mode == "dia":
        if tmt_kit is not None or cstat_mods or (library is not None and (enz_code != 0 or cvar_mods)):
            raise ValueError(
                f"With a pre-built DIA library (or TMT/static mods), enzyme={enz_name!r} and custom mods are supported only in DDA mode."
            )
        if any(site != 0 for site, _, _ in cvar_mods):
            raise ValueError("Terminal custom variable modifications in DIA mode are supported only in DDA mode; use residue variable modifications.")
        if isinstance(library, SpectralLibrary):
            if int(library.n_decoys_per_target) != _N_DECOYS_PER_TARGET:
                raise ValueError(f"SpectralLibrary must have n_decoys_per_target={_N_DECOYS_PER_TARGET}, got {library.n_decoys_per_target}")
            lib_obj = library
        elif library is not None:
            lib_obj = load_tsv_library(library, n_decoys_per_target=_N_DECOYS_PER_TARGET, n_threads=n_threads, decoy_seed=decoy_seed)
        else:
            assert fasta_path is not None and first_run is not None
            names, seqs = read_fasta(fasta_path)
            # Wide windows hold a modified peptide and its unmodified form together: decoys of modified forms keep the peptide.
            database = _DdaDatabase(names, seqs, enz_parsed, ox_m, phos, False, carbam, cvar_mods, [], n_threads, displaced_decoys=True, decoy_seed=decoy_seed)
            searches = [_search_directly(first_run, database, cvar_mods, n_threads)]
            if len(paths) > 1:
                first_run = None            # one run in memory at a time; the library search reads them again
                searches += [_search_directly(_load_run(p, n_threads), database, cvar_mods, n_threads) for p in paths[1:]]
            lib_obj, own = _library_of_runs(searches, database, fasta_path, enz_parsed, cvar_mods, n_threads)
            del database, searches
        result = _search_dia_pipeline(
            paths, fasta_path, lib_obj, fdr, flr, n_threads, design_df,
            first_run=first_run, pala_req=pala, carbam_req=carbam,
        )
        if library is None:
            result.own_library = lib_obj
            result.diagnostics["own_library"] = own
            result.diagnostics["library_source"] = own.get("library_source", "own_learned")
        else:
            result.own_library = lib_obj
            result.diagnostics["library_source"] = "external"
        return result

    assert fasta_path is not None
    return _search_dda_pipeline(
        paths, fasta_path, ox_m, phos, pala, carbam, fdr, flr, n_threads, design_df,
        first_run=first_run, custom_var_mods=cvar_mods, custom_static_mods=cstat_mods, tmt_kit=tmt_kit, enzyme=enzyme, impurities=impurities,
        decoy_seed=decoy_seed,
    )


def export_own_library(source: CupellaResult | SpectralLibrary, tsv_path: str | Path) -> Path:
    """Export a self-trained DIA SpectralLibrary (or CupellaResult.own_library) to reusable TSV."""
    if isinstance(source, CupellaResult):
        return source.export_own_library(tsv_path)
    if isinstance(source, SpectralLibrary):
        return write_tsv_library(source, tsv_path)
    raise TypeError(f"Expected CupellaResult or SpectralLibrary, got {type(source).__name__}")
