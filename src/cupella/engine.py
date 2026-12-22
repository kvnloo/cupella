"""Unified zero-tuning proteomics engine (DDA, DIA, PTM localization, MaxLFQ quant)."""

from __future__ import annotations
import math

import hashlib
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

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
    fit_monotone_rt,
    fit_oof_ridge_rt,
    robust_mad,
)
from .fdr import (
    assign_group_folds,
    collapse_and_fdr,
    group_cv_rescore,
    multi_knockoff_qvalues,
    picked_protein_group_fdr,
    sequence_cv_group_ids,
)
from .library import SpectralLibrary, build_insilico_library, load_tsv_library, read_fasta
from .ptm import (
    finalize_phospho_localization,
    has_phospho_mod,
    parse_mod_seq_phospho,
    score_phospho_psms_raw,
)
from .quant import (
    build_anndata,
    delayed_normalize_runs,
    interference_weighted_precursor_quant,
    maxlfq_rollup,
)

# Fixed dimensionless knockoff multiplicity m=3 (1 target vs 3 paired decoys; see METHOD.md constant audit)
_N_DECOYS_PER_TARGET = 3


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

    def to_anndata(self) -> Any:
        if self.proteins.empty or "is_target" not in self.proteins.columns:
            prot_var = pd.DataFrame(index=pd.Index([], name="protein_group"))
        else:
            prot_var = self.proteins[self.proteins["is_target"]].drop_duplicates("protein_group").set_index("protein_group")
        return build_anndata(self.protein_matrix, self.precursor_counts, prot_var, self.run_metadata)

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


def _atomic_write_tsv(path: Path, df: pd.DataFrame) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            df.to_csv(f, sep="\t", index=False)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _load_run(path: Path, n_threads: int) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Spectra file not found: {path}")
    low = path.name.lower()
    if low.endswith(".mzml"):
        return ext.read_mzml(str(path), n_threads)
    if low.endswith(".mgf"):
        return ext.read_mgf(str(path))
    raise ValueError(f"Unsupported spectra format (expected .mzML or .mgf): {path.name}")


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
) -> np.ndarray:
    """Strictly T/D-blind greedy fragment-level peak competition per (run, isolation strip).

    Visits candidate peaks descending by score (down to median + 1.5 * MAD) inside each
    independent (run, strip) bucket and claims each observed fragment (m/z +/- ms2_tol_ppm,
    RT +/- rt_tol_min) for the highest-scoring peak from a distinct pair_id. A peak with
    observed fragments retaining fewer than 2 unclaimed fragments is demoted below the
    minimum score so chimeric/isobaric shadows do not double-count shared peaks.
    """
    n = scores.size
    if n < 2:
        return scores
    med = float(np.median(scores))
    mad = max(1e-3, 1.4826 * float(np.median(np.abs(scores - med))))
    sc_cut = med + 1.5 * mad if n >= 50 else -np.inf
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
    return np.asarray(
        ext.compete_dia_fragments(
            np.ascontiguousarray(scores, dtype=np.float64),
            np.ascontiguousarray(prec_idx, dtype=np.int32),
            np.ascontiguousarray(pair_id, dtype=np.int32),
            np.ascontiguousarray(decoy_rank, dtype=np.int32),
            np.ascontiguousarray(run_idx, dtype=np.int32),
            strip_of,
            np.ascontiguousarray(rt_apex, dtype=np.float32),
            np.ascontiguousarray(frag_areas, dtype=np.float32 if frag_areas.dtype == np.float32 else np.float64),
            np.ascontiguousarray(library.frag_offsets, dtype=np.int64),
            np.ascontiguousarray(library.frag_mz, dtype=np.float64),
            np.asarray(run_ms2_tol_ppm, dtype=np.float64),
            np.asarray(run_rt_tol_min, dtype=np.float64),
            float(sc_cut), float(floor_sc), float(max_sc), 2, int(max(1, n_threads)),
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
_TMT_KITS["tmt16"] = _TMT_KITS["tmtpro"]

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
            tmt_kit = "tmtpro" if tok == "tmt16" else tok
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
    """Merge top-K DDA hits per spectrum across disjoint I/L-hash shards with strictly label-free tie-breaking."""
    non_empty = [c for c in chunks if len(c["spec_idx"]) > 0]
    if not non_empty:
        return chunks[0] if chunks else {"spec_idx": np.empty(0, dtype=np.int32)}
    if len(non_empty) == 1:
        return non_empty[0]
    arr_keys = [k for k in non_empty[0].keys() if isinstance(non_empty[0][k], np.ndarray)]
    cat: dict[str, Any] = {k: np.concatenate([c[k] for c in non_empty]) for k in arr_keys}
    cat["_hit_seq"] = [s for c in non_empty for s in c["_hit_seq"]]
    cat["_target_il"] = [s for c in non_empty for s in c["_target_il"]]

    sp = cat["spec_idx"]
    sc = cat["comb_score"]
    seq_all = cat["_hit_seq"]
    n_tot = int(sp.size)
    # Strictly label-free candidate tie-break hash (never uses decoy_rank or pair_id!)
    chg_a = cat["charge"]
    iso_a = cat["isotope_err"]
    nm_a = cat["n_mods"]
    mt0_a = cat["mod_type0"]
    mp0_a = cat["mod_pos0"]
    mt1_a = cat["mod_type1"]
    mp1_a = cat["mod_pos1"]
    cm_a = cat["calc_mass"]
    lf_hash = np.fromiter(
        (
            int.from_bytes(
                hashlib.blake2b(
                    f"{seq_all[idx]}|{int(chg_a[idx])}|{int(iso_a[idx])}|{int(nm_a[idx])}|"
                    f"{int(mt0_a[idx])}:{int(mp0_a[idx])}|{int(mt1_a[idx])}:{int(mp1_a[idx])}|"
                    f"{round(float(cm_a[idx]) * 1e4)}".encode("ascii", errors="replace"),
                    digest_size=8,
                ).digest(),
                "little",
            )
            for idx in range(n_tot)
        ),
        dtype=np.uint64,
        count=n_tot,
    )
    ord_i = np.lexsort((lf_hash, -sc, sp))
    sp_s = sp[ord_i]
    sc_s = sc[ord_i]
    xc_all = cat.get("xcorr")
    ps_all = cat.get("poisson_ll")
    keep_idx: list[int] = []
    new_rank: list[int] = []
    new_dn: list[float] = []
    new_dxc: list[float] = []
    new_dps: list[float] = []
    i = 0
    while i < n_tot:
        s0 = sp_s[i]
        j = i + 1
        while j < n_tot and sp_s[j] == s0:
            j += 1
        seen_seq: set[str] = set()
        picked: list[tuple[int, float]] = []
        for pos in range(i, j):
            orig_pos = int(ord_i[pos])
            sq = seq_all[orig_pos]
            if sq in seen_seq:
                continue
            seen_seq.add(sq)
            picked.append((orig_pos, float(sc_s[pos])))
            if len(picked) >= top_k + 1:
                break
        n_keep = min(top_k, len(picked))
        for rk in range(n_keep):
            oi = picked[rk][0]
            keep_idx.append(oi)
            new_rank.append(rk)
            # Match dda_core.hpp:1777-1815 exactly: rank 0 compares to rank 1; ranks >= 1 compare to rank 0 (no clamp).
            ref_pos = 1 if (rk == 0 and len(picked) > 1) else (0 if rk > 0 else -1)
            ref_sc = picked[ref_pos][1] if ref_pos >= 0 else 0.0
            new_dn.append(picked[rk][1] - ref_sc)
            if xc_all is not None:
                xc_i = float(xc_all[oi])
                ref_xc = float(xc_all[picked[ref_pos][0]]) if ref_pos >= 0 else 0.0
                new_dxc.append((xc_i - ref_xc) / max(0.5, abs(xc_i)))
            if ps_all is not None:
                ref_ps = float(ps_all[picked[ref_pos][0]]) if ref_pos >= 0 else 0.0
                new_dps.append(float(ps_all[oi]) - ref_ps)
        i = j
    ki = np.asarray(keep_idx, dtype=np.int64)
    out: dict[str, Any] = {k: cat[k][ki] for k in arr_keys}
    out["rank"] = np.asarray(new_rank, dtype=np.int32)
    out["delta_next"] = np.asarray(new_dn, dtype=np.float64)
    if xc_all is not None and "delta_xcorr" in out:
        out["delta_xcorr"] = np.asarray(new_dxc, dtype=np.float64)
    if ps_all is not None and "delta_poisson" in out:
        out["delta_poisson"] = np.asarray(new_dps, dtype=np.float64)
    out["_hit_seq"] = [seq_all[idx] for idx in keep_idx]
    til_all = cat["_target_il"]
    out["_target_il"] = [til_all[idx] for idx in keep_idx]
    return out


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
) -> CupellaResult:
    t0 = time.perf_counter()
    names, seqs = read_fasta(fasta_path)
    # Single uniform digestion rule: tryptic digest (7..35 aa, <=2 missed cleavages) plus intact
    # admission of any FASTA entry <= 35 aa (deduplicated per shard in chemistry.hpp).
    cvar = list(custom_var_mods or ())
    cstat = list(custom_static_mods or ())
    max_var = 2 if (ox_m or phos or pala or cvar) else 0
    enz_name, enz_code, min_len, max_len, max_missed = _parse_enzyme(enzyme)
    # Streaming I/L-hash sharding for large nonspecific/semi-tryptic proteomes keeps peak RSS <= 10-16 GiB
    # with exact global I/L peptide deduplication (shard-0 Pass-1 calibration; per-shard spec_z/log_cand_cnt).
    tot_aa = sum(len(s) for s in seqs)
    est_raw_occ = 0
    if enz_code == 5:
        est_raw_occ = tot_aa * max(1, max_len - min_len + 1)
    elif enz_code == 1:
        est_raw_occ = tot_aa * 2
    n_ext_shards = 1
    if est_raw_occ > _DDA_SHARD_OCC_THRESHOLD:
        n_ext_shards = min(32, max(2, int(math.ceil(est_raw_occ / _DDA_SHARD_TARGET_OCC))))

    if n_ext_shards == 1:
        db = ext.build_digest_db(
            names, seqs, min_len, max_len, max_missed, _N_DECOYS_PER_TARGET,
            ox_m, phos, pala, max_var, carbam, enz_code == 0, n_threads, cvar, cstat, enz_code,
            0, 1,
        )
        off_p, ids_p = db.pep_prot_csr()
        pnames = db.protein_names
        n_pairs_db = int(db.n_pairs)
        n_pf_db = int(db.n_peptidoforms())
    else:
        db = None
        pnames = list(names)
        off_p = np.zeros(1, dtype=np.int64)
        ids_p = np.zeros(0, dtype=np.int32)
        n_pairs_db = 0
        n_pf_db = 0
    t_db = time.perf_counter() - t0

    dda_runs: list[dict[str, Any]] = []
    ptm_beta = 1.0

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
        if n_ext_shards == 1:
            p1 = ext.search_dda(
                run, db, 35.0, 0.0,
                40.0 if is_hr else 0.0,
                0.002 if is_hr else 0.55,
                0.0, 0.0, -1, 2, 2, 4, 1, carbam, phos, n_threads,
                0.0, 0.0, 0.0, (0.0, 0.0, 0.0, 0.0), 2500, False,
            )
            cal = calibrate_dda_mass(p1, is_hr, p5_sp)
            p2 = ext.search_dda(
                run, db, cal.pre_tol_ppm, cal.pre_shift_ppm,
                cal.frag_tol_ppm, cal.frag_tol_da,
                cal.frag_shift_ppm, cal.frag_shift_da,
                -1, 2, 2, 4, 5, carbam, phos, n_threads,
                cal.pre_sigma_ppm, cal.frag_sigma_ppm, cal.frag_sigma_da,
                cal.iso_log_prior, 0, False,
            )
        else:
            if r_i == 0:
                _sharded_op_map: dict[str, int] = {}
                _sharded_op_prots: list[np.ndarray] = []
                _sharded_pair_map: dict[tuple[int, int], int] = {}
            shard_p2_list: list[dict[str, Any]] = []
            cal = None
            for _sh_i in range(n_ext_shards):
                db_s = ext.build_digest_db(
                    names, seqs, min_len, max_len, max_missed, _N_DECOYS_PER_TARGET,
                    ox_m, phos, pala, max_var, carbam, enz_code == 0, n_threads, cvar, cstat, enz_code,
                    _sh_i, n_ext_shards,
                )
                if r_i == 0:
                    if _sh_i == 0:
                        pnames = db_s.protein_names
                    n_pairs_db += int(db_s.n_pairs)
                    n_pf_db += int(db_s.n_peptidoforms())
                if _sh_i == 0:
                    p1 = ext.search_dda(
                        run, db_s, 35.0, 0.0,
                        40.0 if is_hr else 0.0,
                        0.002 if is_hr else 0.55,
                        0.0, 0.0, -1, 2, 2, 4, 1, carbam, phos, n_threads,
                        0.0, 0.0, 0.0, (0.0, 0.0, 0.0, 0.0), 2500, False,
                    )
                    cal = calibrate_dda_mass(p1, is_hr, p5_sp)
                p2_s = ext.search_dda(
                    run, db_s, cal.pre_tol_ppm, cal.pre_shift_ppm,
                    cal.frag_tol_ppm, cal.frag_tol_da,
                    cal.frag_shift_ppm, cal.frag_shift_da,
                    -1, 2, 2, 4, 5, carbam, phos, n_threads,
                    cal.pre_sigma_ppm, cal.frag_sigma_ppm, cal.frag_sigma_da,
                    cal.iso_log_prior, 0, False,
                )
                n_hs = len(p2_s["spec_idx"])
                if n_hs > 0:
                    u_sids, s_inv = np.unique(p2_s["seq_idx"], return_inverse=True)
                    u_sqs = db_s.get_sequences(u_sids.tolist())
                    p2_s["_hit_seq"] = [u_sqs[k] for k in s_inv.tolist()]
                    u_ops, o_inv = np.unique(p2_s["orig_pep_id"], return_inverse=True)
                    u_tils = db_s.get_target_peps_il(u_ops.tolist())
                    p2_s["_target_il"] = [u_tils[k] for k in o_inv.tolist()]
                    off_s, ids_s = db_s.pep_prot_csr()
                    g_ops = np.empty(u_ops.size, dtype=np.int32)
                    for k_u, (op_l, til_s) in enumerate(zip(u_ops.tolist(), u_tils)):
                        gid_o = _sharded_op_map.get(til_s)
                        if gid_o is None:
                            gid_o = len(_sharded_op_prots)
                            _sharded_op_map[til_s] = gid_o
                            _sharded_op_prots.append(ids_s[int(off_s[op_l]) : int(off_s[op_l + 1])].copy())
                        g_ops[k_u] = gid_o
                    p2_s["orig_pep_id"] = g_ops[o_inv]
                    g_pids = np.empty(n_hs, dtype=np.int32)
                    for k_p, pl in enumerate(p2_s["pair_id"].tolist()):
                        pk = (_sh_i, int(pl))
                        gp = _sharded_pair_map.get(pk)
                        if gp is None:
                            gp = len(_sharded_pair_map)
                            _sharded_pair_map[pk] = gp
                        g_pids[k_p] = gp
                    p2_s["pair_id"] = g_pids
                else:
                    p2_s["_hit_seq"] = []
                    p2_s["_target_il"] = []
                shard_p2_list.append(p2_s)
                del db_s
            p2 = _merge_dda_p2_top5(shard_p2_list, top_k=5)
            _lens = [int(a.size) for a in _sharded_op_prots]
            off_p = np.zeros(len(_lens) + 1, dtype=np.int64)
            if _lens:
                np.cumsum(_lens, out=off_p[1:])
                ids_p = np.concatenate(_sharded_op_prots).astype(np.int32, copy=False)
            else:
                ids_p = np.zeros(0, dtype=np.int32)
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
        }

        n_h = len(p2["spec_idx"])
        if n_h == 0:
            dda_runs.append({
                "fp": run_fp, "name": p.name, "path_str": str(p), "run_id": run_id,
                "df": None, "cv_gid": None, "meta": meta_entry, "cal": cal_entry, "ptm": [],
            })
            continue
        if n_ext_shards == 1:
            s_ids_arr = p2["seq_idx"]
            uniq_sids, sid_inv = np.unique(s_ids_arr, return_inverse=True)
            uniq_seqs = db.get_sequences(uniq_sids.tolist())
            hit_seqs = [uniq_seqs[i] for i in sid_inv.tolist()]
            uniq_op_cv, op_inv_cv = np.unique(p2["orig_pep_id"], return_inverse=True)
            uniq_cv_gid = sequence_cv_group_ids(db.get_target_peps_il(uniq_op_cv.tolist()))
            cv_gid_all = uniq_cv_gid[op_inv_cv]
        else:
            hit_seqs = p2.pop("_hit_seq")
            _smap: dict[str, int] = {}
            uniq_seqs = []
            _sinv_l = []
            for _sq in hit_seqs:
                _si = _smap.get(_sq)
                if _si is None:
                    _si = len(uniq_seqs); _smap[_sq] = _si; uniq_seqs.append(_sq)
                _sinv_l.append(_si)
            sid_inv = np.asarray(_sinv_l, dtype=np.int64)
            s_ids_arr = sid_inv
            uniq_sids = np.arange(len(uniq_seqs), dtype=np.int64)
            cv_gid_all = sequence_cv_group_ids(p2.pop("_target_il"))
        uniq_irts = np.array([ext.analytical_irt(s) for s in uniq_seqs], dtype=np.float64)
        irts = uniq_irts[sid_inv]
        rts = p2["rt_min"].astype(np.float64)
        comb_all = p2["comb_score"]
        is_t_all = p2["decoy_rank"] == 0
        # Fit strictly out-of-fold ridge RT model on rank-0 target anchors selected strictly inside each training fold!
        rt_folds = assign_group_folds(cv_gid_all, n_folds=3)
        r0_idx = np.flatnonzero(p2["rank"] == 0)
        bs0 = comb_all[r0_idx] + 0.5 * p2["delta_next"][r0_idx]
        per_fold_anch = []
        rt_anch = np.zeros(n_h, dtype=bool)
        for _f in range(3):
            tr_r0 = r0_idx[rt_folds[r0_idx] != _f]
            am_f = np.zeros(n_h, dtype=bool)
            if tr_r0.size >= 10:
                qf, wf = multi_knockoff_qvalues(
                    comb_all[tr_r0] + 0.5 * p2["delta_next"][tr_r0],
                    is_t_all[tr_r0], p2["pair_id"][tr_r0], _N_DECOYS_PER_TARGET,
                )
                sel = tr_r0[wf & is_t_all[tr_r0] & (qf <= 0.01)]
                am_f[sel] = True
                rt_anch[sel] = True
            per_fold_anch.append(am_f)
        if not rt_anch.any() and r0_idx.size > 0:
            q_init, w_init = multi_knockoff_qvalues(bs0, is_t_all[r0_idx], p2["pair_id"][r0_idx], _N_DECOYS_PER_TARGET)
            rt_anch[r0_idx[w_init & is_t_all[r0_idx] & (q_init <= 0.01)]] = True
        rt_min_v = float(np.min(meta["rt_min"])) if meta["rt_min"].size else 0.0
        rt_max_v = float(np.max(meta["rt_min"])) if meta["rt_min"].size else 1.0
        n_ox_m = ((p2["mod_type0"] == 1).astype(np.int32) + (p2["mod_type1"] == 1).astype(np.int32))
        _ph_rt_codes = _phospho_mod_codes(cvar)
        n_phos_m = (np.isin(p2["mod_type0"], _ph_rt_codes).astype(np.int32) + np.isin(p2["mod_type1"], _ph_rt_codes).astype(np.int32))
        uniq_rt_feat = ext.featurize_peptides_rt(uniq_seqs, n_threads) if int(rt_anch.sum()) >= 180 else None
        rt_pred, rt_sig, rt_valid = fit_oof_ridge_rt(
            hit_seqs, rts, irts, n_ox_m, n_phos_m, p2["charge"].astype(np.int32),
            rt_folds, rt_anch, rt_min_v, rt_max_v, n_folds=3,
            seq_features=uniq_rt_feat, per_fold_anchors=per_fold_anch, seq_inv=sid_inv,
        )
        if rt_valid:
            rt_z_all = np.abs(rts - rt_pred) / max(0.1, rt_sig)
            # Smooth heavy-tailed RT log-likelihood penalty (-2.0 * log(1 + (z/2)^2)) for top-1 selection among top-5 candidates
            ll_rt = -2.0 * np.log1p(0.25 * rt_z_all * rt_z_all)
        else:
            rt_z_all = np.zeros(n_h, dtype=np.float64)
            ll_rt = np.zeros(n_h, dtype=np.float64)
        cal_entry["rt_sigma_min"] = round(float(rt_sig), 4)
        cal_entry["rt_model_valid"] = bool(rt_valid)

        # Select single best candidate per spectrum using comb + ll_rt and recompute delta_next within kept top-5
        sc_rk = comb_all + ll_rt
        sp_all = p2["spec_idx"]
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
                sub_sids = s_ids_arr[sub_idx]
                u_ts, inv_ts = np.unique(sub_sids, return_inverse=True)
                u_tseq = [uniq_seqs[i] for i in np.searchsorted(uniq_sids, u_ts).tolist()]
                u_tsh = np.fromiter(
                    (int.from_bytes(hashlib.blake2b(s.encode("ascii", errors="replace"), digest_size=8).digest(), "little") for s in u_tseq),
                    dtype=np.uint64,
                    count=len(u_tseq),
                )
                sub_seqs = [u_tseq[i] for i in inv_ts.tolist()]
                tie_keys = ("spec_idx", "pair_id", "charge", "isotope_err", "n_mods",
                            "mod_type0", "mod_pos0", "mod_type1", "mod_pos1", "calc_mass")
                p2_sub = {k: p2[k][sub_idx] for k in tie_keys}
                ord_sub = _label_free_dda_rerank_order(p2_sub, u_tsh[inv_ts], sub_seqs, sc_rk[sub_idx])
                ord_rk[tie_pos] = sub_idx[ord_sub]
                sp_ord = sp_all[ord_rk]
        is_first = np.concatenate(([True], sp_ord[1:] != sp_ord[:-1]))
        first_pos = np.flatnonzero(is_first)
        pick = ord_rk[first_pos]
        # Compute runner-up RT-adjusted comb (distinct sequence already guaranteed in top-5)
        nxt_pos = np.minimum(first_pos + 1, ord_rk.size - 1)
        has_nxt = (first_pos + 1 < ord_rk.size) & (sp_ord[nxt_pos] == sp_ord[first_pos])
        dn_new = np.where(has_nxt, sc_rk[pick] - sc_rk[ord_rk[nxt_pos]], p2["delta_next"][pick])
        cv_gid_pick = cv_gid_all[pick]
        p2 = {k: v[pick] for k, v in p2.items()}
        p2["delta_next"] = dn_new
        ms1_cos, ms1_ppm, ms1_log_i, ms1_dt = ext.compute_dda_ms1_xic(
            run, p2["spec_idx"], p2["calc_mass"], p2["charge"],
            cal.pre_shift_ppm, cal.pre_tol_ppm, n_threads,
        )
        p2["ms1_iso_cos"] = ms1_cos
        p2["ms1_ppm"] = ms1_ppm
        p2["ms1_log_int"] = ms1_log_i
        p2["ms1_apex_dt"] = ms1_dt
        hit_seqs = [hit_seqs[i] for i in pick.tolist()]
        rt_z = rt_z_all[pick]
        comb_s = sc_rk[pick]
        base_s = comb_s + 0.5 * dn_new
        is_t = p2["decoy_rank"] == 0
        n_h = len(pick)

        # Build canonical protein strings for each hit (from orig_pep_id CSR)
        prot_strs = []
        for op, dr in zip(p2["orig_pep_id"].tolist(), p2["decoy_rank"].tolist()):
            lo, hi = int(off_p[op]), int(off_p[op + 1])
            ps = ";".join(pnames[x] for x in ids_p[lo:hi].tolist())
            prot_strs.append(ps if dr == 0 else f"DECOY_{dr}|{ps}")

        # Build dimensionless feature matrix for rescoring
        abs_pre_z = np.abs(p2["pre_ppm"]) / max(0.5, cal.pre_sigma_ppm)
        spec_z = np.where(p2["spec_score_std"] > 1e-6, (p2["comb_score"] - p2["spec_score_mean"]) / p2["spec_score_std"], 0.0)
        frac_matched = (p2["n_b"] + p2["n_y"] + p2["n_b2"] + p2["n_y2"]) / np.maximum(1.0, p2["n_theo"])
        df_r = pd.DataFrame({
            "run_idx": np.full(n_h, r_i, dtype=np.int32),
            "run_id": run_id,
            "spec_idx": p2["spec_idx"],
            "scan_num": p2["scan_num"],
            "pair_id": p2["pair_id"],
            "decoy_rank": p2["decoy_rank"],
            "orig_pep_id": p2["orig_pep_id"],
            "is_target": is_t,
            "sequence": hit_seqs,
            "proteins": prot_strs,
            "charge": p2["charge"].astype(np.int32),
            "isotope_err": p2["isotope_err"].astype(np.int32),
            "missed": p2["missed"].astype(np.int32),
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
            "ms1_iso_cos": p2["ms1_iso_cos"],
            "ms1_log_int": p2["ms1_log_int"],
            "ms1_apex_dt": p2["ms1_apex_dt"],
            "rt_z": rt_z,
            "spec_z": spec_z,
            "log_cand_cnt": np.log1p(p2["spec_cand_count"]),
            "pep_len": np.array([len(s) for s in hit_seqs], dtype=np.float64),
            "base_score": base_s,
            "score": base_s,
        })
        raw_r: list[dict[str, Any]] = []
        # Keep run reference only when PTM localization is requested (localize per run below)
        if tmt_kit is not None and n_h > 0:
            _tmt_chs = _TMT_KITS[tmt_kit][1]
            _shift_tmt = float(cal.frag_shift_ppm) if cal.is_high_res_ms2 else 0.0
            _tmt_mzs = np.asarray([mz_c * (1.0 + _shift_tmt * 1e-6) for _, mz_c in _tmt_chs], dtype=np.float64)
            _rep_tol = min(20.0, float(cal.frag_tol_ppm)) if cal.is_high_res_ms2 else 20.0
            _rep_mat = np.asarray(
                ext.extract_tmt_reporters_cpp(run, p2["spec_idx"], _tmt_mzs, _rep_tol, 0.0025, n_threads),
                dtype=np.float64,
            )
            for _ci, (_cnm, _) in enumerate(_tmt_chs):
                df_r[f"tmt_{_cnm}"] = _rep_mat[:, _ci]

        _ph_codes = _phospho_mod_codes(cvar)
        _ph_code_set = set(_ph_codes.tolist())
        if phos or len(_ph_code_set) > 2:
            # Store compact pending PTM requests for rank-0 phospho-bearing hits
            _mt0, _mt1 = p2["mod_type0"], p2["mod_type1"]
            m_phos = np.isin(_mt0, _ph_codes) | np.isin(_mt1, _ph_codes)
            idx_p = np.flatnonzero(m_phos)
            reqs = []
            for j in idx_p.tolist():
                k_ph = int(int(_mt0[j]) in _ph_code_set) + int(int(_mt1[j]) in _ph_code_set)
                fpos, fmass = [], []
                seq_j = hit_seqs[j]
                for mp, mt in ((p2["mod_pos0"][j], _mt0[j]), (p2["mod_pos1"][j], _mt1[j])):
                    if mt == 1:
                        fpos.append(int(mp)); fmass.append(15.99491461957)
                    elif mt >= 4 and int(mt) not in _ph_code_set and (int(mt) - 4) < len(cvar):
                        fpos.append(int(mp)); fmass.append(float(cvar[int(mt) - 4][2]))
                if cstat and seq_j:
                    for st_tgt, st_dm in cstat:
                        low_st = st_tgt.lower()
                        if low_st in ("n-term", "nterm", "^"):
                            fpos.append(0); fmass.append(float(st_dm))
                        elif low_st in ("c-term", "cterm", "$"):
                            fpos.append(len(seq_j) - 1); fmass.append(float(st_dm))
                        else:
                            for ri_s, ch_s in enumerate(seq_j):
                                if ch_s in st_tgt:
                                    fpos.append(ri_s); fmass.append(float(st_dm))
                reqs.append({
                    "run_id": run_id,
                    "spec_idx": int(p2["spec_idx"][j]),
                    "scan_num": int(p2["scan_num"][j]),
                    "sequence": hit_seqs[j],
                    "proteins": prot_strs[j],
                    "is_target": bool(is_t[j]),
                    "pair_id": int(p2["pair_id"][j]),
                    "decoy_rank": int(p2["decoy_rank"][j]),
                    "charge": int(p2["charge"][j]),
                    "k_phospho": k_ph,
                    "fixed_var_pos": fpos,
                    "fixed_var_mass": fmass,
                    "base_score": float(base_s[j]),
                })
            if reqs:
                sq_init = _spectrum_level_mk_qvalues(base_s, is_t, _N_DECOYS_PER_TARGET)
                q_anch = max(1e-6, float(fdr))
                m_reqs = [reqs[k_i] for k_i, j in enumerate(idx_p.tolist()) if bool(is_t[j]) and float(sq_init[j]) <= q_anch]
                if len(m_reqs) < 20:
                    m_reqs = [reqs[k_i] for k_i, j in enumerate(idx_p.tolist()) if bool(is_t[j]) and float(sq_init[j]) <= max(q_anch, 0.05)]
                raw_r = score_phospho_psms_raw(
                    ext, run, reqs, cal.frag_tol_ppm, cal.frag_tol_da,
                    cal.frag_shift_ppm, cal.frag_shift_da,
                    include_pala_decoy=pala, static_carbam_c=carbam,
                    model_psms=m_reqs,
                )
        dda_runs.append({
            "fp": run_fp, "name": p.name, "path_str": str(p), "run_id": run_id,
            "df": df_r, "cv_gid": cv_gid_pick, "meta": meta_entry, "cal": cal_entry, "ptm": raw_r,
        })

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
    feat_cols = [
        "hyperscore", "poisson_ll", "xcorr", "xcorr_z", "delta_xcorr", "nl_xcorr",
        "delta_next", "delta_poisson",
        "matched_int_frac", "sqrt_cosine", "series_cont", "max_run",
        "n_b2", "n_y2", "frac_matched",
        "frag_rms_err", "frag_mass_ll", "ms1_iso_cos",
        "spec_z", "log_cand_cnt", "missed", "n_mods",
        "isotope_err", "pep_len",
    ]
    X_feat = psms[feat_cols].to_numpy(dtype=np.float64)
    iso_raw = psms["isotope_err"].to_numpy(dtype=np.float64)
    X_feat[:, feat_cols.index("isotope_err")] = np.abs(iso_raw)
    extra_cols = np.column_stack([
        (iso_raw == 0).astype(np.float64),
        np.log1p(np.maximum(0.0, psms["rt_z"].to_numpy(dtype=np.float64))),
        np.log1p(np.maximum(0.0, psms["abs_pre_z"].to_numpy(dtype=np.float64))),
        (psms["charge"].to_numpy(dtype=np.int32) == 2).astype(np.float64),
        (psms["charge"].to_numpy(dtype=np.int32) == 3).astype(np.float64),
    ])
    X_feat = np.hstack([X_feat, extra_cols])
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
    psms["score"] = rescored

    # PSM-level Multi-Knockoff+ q-values (competing spectra directly: each spectrum already selected its single best rank-0 candidate!)
    # Wait: at spectrum level, each spectrum has 1 winner (target with prob 1/(m+1), decoy with prob m/(m+1) under null!)
    psms["spectrum_q"] = _spectrum_level_mk_qvalues(
        psms["score"].to_numpy(dtype=np.float64),
        psms["is_target"].to_numpy(dtype=bool),
        _N_DECOYS_PER_TARGET,
    )

    # Peptide-level paired Multi-Knockoff+ q-values (collapse to best score per (pair_id, decoy_rank), then compete!)
    pep_entity = psms["pair_id"].to_numpy(dtype=np.int64) * (_N_DECOYS_PER_TARGET + 1) + psms["decoy_rank"].to_numpy(dtype=np.int64)
    pep_q, pep_best_m = collapse_and_fdr(
        psms["score"].to_numpy(dtype=np.float64),
        psms["is_target"].to_numpy(dtype=bool),
        psms["pair_id"].to_numpy(dtype=np.int64),
        pep_entity,
        _N_DECOYS_PER_TARGET,
    )
    psms["peptide_q"] = pep_q
    peptides = psms[pep_best_m].sort_values(["peptide_q", "score"], ascending=[True, False]).reset_index(drop=True)

    # Protein-group level picked Multi-Knockoff+ FDR
    prot_rows, pep_to_pg = picked_protein_group_fdr(
        peptides["score"].to_numpy(dtype=np.float64),
        peptides["is_target"].to_numpy(dtype=bool),
        peptides["decoy_rank"].to_numpy(dtype=np.int32),
        peptides["orig_pep_id"].to_numpy(dtype=np.int32),
        off_p, ids_p, pnames, _N_DECOYS_PER_TARGET,
    )
    proteins = pd.DataFrame(prot_rows) if prot_rows else pd.DataFrame(columns=_EMPTY_PROT_COLS)
    pg_q_map = dict(zip(proteins["protein_group"], proteins["protein_q"])) if not proteins.empty else {}
    psms["protein_group"] = [pep_to_pg.get((int(op), int(dr)), pr) for op, dr, pr in zip(psms["orig_pep_id"], psms["decoy_rank"], psms["proteins"])]
    psms["protein_q"] = psms["protein_group"].map(lambda g: pg_q_map.get(g, 1.0))

    # MaxLFQ protein quantification from MS1 precursor log-intensity across runs (using peptide_q <= fdr & protein_q <= fdr)
    if tmt_kit is not None:
        _tmt_chs = _TMT_KITS[tmt_kit][1]
        _tmt_cols = [f"tmt_{cnm}" for cnm, _ in _tmt_chs]
        conf_t = psms[(psms["is_target"]) & (psms["spectrum_q"] <= fdr) & (psms["protein_q"] <= fdr)]
        _pvals: dict[str, list[float]] = {}
        _pcnts: dict[str, list[int]] = {}
        _out_cols = [cnm for cnm, _ in _tmt_chs] if len(run_ids) == 1 else [f"{rid}__{cnm}" for rid in run_ids for cnm, _ in _tmt_chs]
        if len(conf_t) > 0 and all(c in conf_t.columns for c in _tmt_cols):
            for pg, grp in conf_t.groupby("protein_group", sort=True):
                row_v: list[float] = []
                row_c: list[int] = []
                for ri in range(len(run_ids)):
                    sub = grp[grp["run_idx"] == ri] if len(run_ids) > 1 else grp
                    arr = sub[_tmt_cols].to_numpy(dtype=np.float64) if len(sub) > 0 else np.zeros((0, len(_tmt_cols)))
                    for ci in range(len(_tmt_cols)):
                        col_v = arr[:, ci]
                        pos = col_v[col_v > 0.0]
                        row_c.append(int(pos.size))
                        row_v.append(float(np.log2(np.sum(pos))) if pos.size > 0 else float("nan"))
                _pvals[str(pg)] = row_v
                _pcnts[str(pg)] = row_c
        prot_mat = pd.DataFrame.from_dict(_pvals, orient="index", columns=_out_cols)
        prot_mat.index.name = "protein_group"
        cnt_mat = pd.DataFrame.from_dict(_pcnts, orient="index", columns=_out_cols)
        cnt_mat.index.name = "protein_group"
        if len(prot_mat) > 0:
            prot_mat, _tmt_sh = delayed_normalize_runs(prot_mat)
        norm_shifts = {rid: 0.0 for rid in run_ids}
    else:
        conf = psms[(psms["is_target"]) & (psms["spectrum_q"] <= fdr) & (psms["protein_q"] <= fdr) & (psms["ms1_log_int"] > 0.0)].copy()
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
        key_q = dict(zip(zip(_ph_df["run_idx"].tolist(), _ph_df["spec_idx"].tolist()), zip(_q_eff.tolist(), _ph_df["score"].tolist())))
        for rec in ptm_rows_all:
            sq_v, sc_v = key_q.get((rec["row"]["_canon_ri"], rec["row"]["spec_idx"]), (1.0, 0.0))
            rec["row"]["spectrum_q"] = float(sq_v)
            rec["row"]["score"] = float(sc_v)
        loc_rows, ptm_beta = finalize_phospho_localization(ptm_rows_all, fdr=fdr, flr=flr)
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
        "n_target_pairs": int(n_pairs_db),
        "n_peptidoforms": int(n_pf_db),
        "db_build_s": round(t_db, 3),
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "calibration": cal_diags,
        "rescoring": res_diag,
        "ptm_beta": float(ptm_beta),
        "converged": bool(res_diag.get("converged", True)),
        "nan_count": nan_cnt,
        "inf_count": int(np.isinf(psms["score"].to_numpy()).sum() + np.isinf(psms["spectrum_q"].to_numpy()).sum()),
        "cap_hit": not bool(res_diag.get("converged", True)),
        "hgb_cap_hit": bool(res_diag.get("hgb_cap_hit", False)),
        "fdr_target": float(fdr),
        "flr_target": float(flr),
    }
    return CupellaResult(
        mode="dda", psms=psms, peptides=peptides, proteins=proteins,
        ptm_sites=ptm_df, protein_matrix=prot_mat, precursor_counts=cnt_mat,
        run_metadata=run_obs, diagnostics=diag,
    )


def _spectrum_level_mk_qvalues(scores: np.ndarray, is_target: np.ndarray, m: int) -> np.ndarray:
    """Exact Multi-Knockoff+ q-values when each spectrum already outputs 1 competing rank-0 winner."""
    n = scores.size
    if n == 0:
        return np.array([], dtype=np.float64)
    # Sort descending by score; conservative tie-break puts decoys before targets
    ord_idx = np.lexsort((is_target.astype(np.int8), -scores))
    t_cum = np.cumsum(is_target[ord_idx], dtype=np.float64)
    d_cum = np.cumsum(~is_target[ord_idx], dtype=np.float64)
    fdr = (1.0 + d_cum) / (float(m) * np.maximum(1.0, t_cum))
    fdr = np.where(t_cum >= 1.0, fdr, 1.0)
    q_ord = np.minimum(1.0, np.minimum.accumulate(fdr[::-1])[::-1])
    out = np.empty(n, dtype=np.float64)
    out[ord_idx] = q_ord
    return out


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

    def predict_pairs(self, pair_irt: np.ndarray, pair_feats: np.ndarray | None = None, n_threads: int = 1) -> np.ndarray:
        if self.base.valid and self.base.x_knots.size >= 2 and pair_irt.size >= 8192:
            return np.asarray(ext.predict_dia_rt(
                pair_irt, self.base.x_knots, self.base.y_knots,
                pair_feats, self.mu_s, self.inv_sd_s, self.beta,
                float(self.bias), float(self.base.rt_min), float(self.base.rt_max),
                int(max(1, n_threads)),
            ), dtype=np.float64)
        pred = self.base.predict(pair_irt)
        if self.beta is not None and pair_feats is not None and self.mu_s is not None and self.inv_sd_s is not None:
            z = np.clip((pair_feats - self.mu_s) * self.inv_sd_s, -8.0, 8.0)
            pred = pred + z @ self.beta + self.bias
        return np.clip(pred, self.base.rt_min, self.base.rt_max)

    def window_pairs(self, pair_irt: np.ndarray, pair_feats: np.ndarray | None = None, n_sigma: float = 5.0, n_threads: int = 1) -> tuple[np.ndarray, np.ndarray]:
        if not self.valid:
            return (
                np.full(pair_irt.shape, self.base.rt_min, dtype=np.float32),
                np.full(pair_irt.shape, self.base.rt_max, dtype=np.float32),
            )
        pred = self.predict_pairs(pair_irt, pair_feats, n_threads=n_threads)
        half = max(0.75, n_sigma * self.sigma_rt, self.tail_half_min)
        lo = np.clip(pred - half, self.base.rt_min, self.base.rt_max).astype(np.float32)
        hi = np.clip(pred + half, self.base.rt_min, self.base.rt_max).astype(np.float32)
        return lo, hi


def _fit_huber_ridge(Zt: np.ndarray, r: np.ndarray, lam: float, sig: float) -> tuple[np.ndarray, float]:
    n, d = Zt.shape
    w = np.minimum(1.0, 1.5 * sig / np.maximum(np.abs(r), 1e-6))
    eye = lam * np.eye(d, dtype=np.float64)
    beta = np.zeros(d, dtype=np.float64)
    bias = 0.0
    for _ in range(3):
        ws = max(1e-12, float(w.sum()))
        bias = float(np.dot(w, r - Zt @ beta) / ws)
        rc = r - bias
        A = (Zt.T * w) @ Zt + eye
        beta = np.linalg.solve(A, Zt.T @ (w * rc))
        res = rc - Zt @ beta
        w = np.minimum(1.0, 1.5 * sig / np.maximum(np.abs(res), 1e-6))
    return beta, bias


def _fit_dia_rt_model(
    irt: np.ndarray,
    rt_obs: np.ndarray,
    rt_min: float,
    rt_max: float,
    seq_feats: np.ndarray | None = None,
) -> _DiaRTModel:
    """Fit smooth monotone RT + inner-CV permutation-invariant Huber-Ridge residual (OOF MAD scale)."""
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
        sig_base = max(0.1, 1.4826 * float(np.median(np.abs(y - oof_base))))
    else:
        oof_base = np.interp(x, xk, yk)
        sig_base = max(0.1, 1.4826 * float(np.median(np.abs(y - oof_base))))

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
            pred_r[vm] = Z_all[vm] @ bk + b0
        sig_c = max(0.1, 1.4826 * float(np.median(np.abs(r_oof - pred_r))))
        if sig_c < best_sig * 0.99:
            best_sig = sig_c
            best_lam = lam

    if best_lam is None:
        _th = min(float(np.percentile(np.abs(r_oof), 99.5)), 16.0 * sig_base) if n >= 200 else 0.0
        return _DiaRTModel(bm, sigma_rt=sig_base, valid=True, tail_half_min=_th)
    beta, bias = _fit_huber_ridge(Z_all, r_oof, best_lam, sig_base)
    _th2 = min(float(np.percentile(np.abs(r_oof - (Z_all @ beta + bias)), 99.5)), 16.0 * best_sig) if n >= 200 else 0.0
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
    n = scores.size
    if n == 0:
        return np.empty(0, dtype=np.float32)
    chg = np.flatnonzero(entity_key[1:] != entity_key[:-1]) + 1
    starts = np.empty(chg.size + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = chg
    ends = np.empty_like(starts)
    ends[:-1] = chg
    ends[-1] = n
    top1 = scores[starts].copy()
    top2 = np.full_like(top1, -1e30)
    idx1 = starts.copy()
    max_len = int((ends - starts).max())
    for off in range(1, max_len):
        cand = starts + off
        alive = cand < ends
        if not alive.any():
            break
        ia = np.flatnonzero(alive)
        ca = cand[ia]
        sa = scores[ca]
        gt1 = sa > top1[ia]
        if gt1.any():
            ig = ia[gt1]
            top2[ig] = top1[ig]
            top1[ig] = sa[gt1]
            idx1[ig] = ca[gt1]
        gt2 = (~gt1) & (sa > top2[ia])
        if gt2.any():
            top2[ia[gt2]] = sa[gt2]
    has2 = (ends - starts) >= 2
    gap1 = np.where(has2, top1 - top2, 5.0)
    lens = ends - starts
    top1_exp = np.repeat(top1, lens)
    out = (scores - top1_exp).astype(np.float32)
    out[idx1] = gap1.astype(np.float32)
    return out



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
    """Strictly out-of-fold Multi-Knockoff+ Pass-1 anchor selection with fast 2-fold IRLS bootstrap."""
    n = pidx1.size
    if n < 60:
        return np.zeros(n, dtype=bool)
    sc0 = h1["rank_score"].astype(np.float64)
    if rt_z1 is not None:
        sc0 = sc0 - 1.5 * np.minimum(rt_z1, 12.0)
    _np_u = int(pid1.max()) + 1
    _ne_u = int(pidx1.max()) + 1
    X_f32 = h1["X_base"]
    d_b = X_f32.shape[1]
    fidx_p1 = {nm: i for i, nm in enumerate(feat_names)}
    i_cos_coel = fidx_p1.get("lib_cos_coel", -1)
    i_coel_p = fidx_p1.get("coel_p_wmean", -1)
    sc_coel: np.ndarray | None = None
    if i_cos_coel >= 0 and i_coel_p >= 0:
        sc_coel = (
            X_f32[:, i_cos_coel].astype(np.float64)
            * X_f32[:, i_coel_p].astype(np.float64)
        )
        if rt_z1 is not None and sc_coel.size > 0:
            _mad_c = robust_mad(sc_coel, floor=1e-4)
            _mad_r = robust_mad(h1["rank_score"].astype(np.float64), floor=0.1)
            _rt_w_c = 1.5 * (_mad_c / _mad_r)
            sc_coel = sc_coel - _rt_w_c * np.minimum(rt_z1, 12.0)

    q0, bm0 = _fast_collapse_and_fdr(sc0, is_t1, pid1, pidx1, m, _ne_u, _np_u)
    a0_01 = bm0 & is_t1 & (q0 <= 0.01)
    a0_05 = bm0 & is_t1 & (q0 <= 0.05)
    if sc_coel is not None:
        qc, bmc = _fast_collapse_and_fdr(sc_coel, is_t1, pid1, pidx1, m, _ne_u, _np_u)
        ac_01 = bmc & is_t1 & (qc <= 0.01)
        ac_05 = bmc & is_t1 & (qc <= 0.05)
        _r01, _r05 = int(a0_01.sum()), int(a0_05.sum())
        _c01, _c05 = int(ac_01.sum()), int(ac_05.sum())
        _win_c = (_c01, _c05) > (_r01, _r05)
        if _win_c:
            a0_01, a0_05 = ac_01, ac_05
        if seed_log is not None:
            seed_log.update({"rank_n01": _r01, "rank_n05": _r05, "coel_n01": _c01, "coel_n05": _c05, "winner": "coel" if _win_c else "rank"})
    anch = a0_01 if int(a0_01.sum()) >= 40 else a0_05

    if rt_z1 is not None:
        X_dyn = np.column_stack([
            np.minimum(rt_z1, 12.0).astype(np.float32),
            np.log1p(rt_z1).astype(np.float32),
        ])
    else:
        X_dyn = np.empty((n, 0), dtype=np.float32)
    d_d = X_dyn.shape[1]
    mask_cols = np.array([c in _DIA_ABS_PPM_COLS for c in feat_names], dtype=bool) if shift_invariant else None

    folds = (((pid1.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)) & np.uint64(1)).astype(np.int32)
    oof = np.zeros(n, dtype=np.float64)
    pr1 = h1["peak_rank"]
    all_ok = True
    for f in (0, 1):
        tr_idx = np.flatnonzero(folds != f).astype(np.int32)
        va_idx = np.flatnonzero(folds == f).astype(np.int32)
        if tr_idx.size < 40 or va_idx.size == 0:
            all_ok = False
            break
        tr_best = _best_peak_indices(tr_idx, sc0, pr1, pidx1, contiguous=True)
        qtr, wtr = _fast_mk_qvalues(sc0[tr_best], is_t1[tr_best], pid1[tr_best], m, _np_u)
        p0_01 = tr_best[wtr & is_t1[tr_best] & (qtr <= 0.01)]
        p0_05 = tr_best[wtr & is_t1[tr_best] & (qtr <= 0.05)]
        if sc_coel is not None:
            tr_best_c = _best_peak_indices(tr_idx, sc_coel, pr1, pidx1, contiguous=True)
            qtr_c, wtr_c = _fast_mk_qvalues(sc_coel[tr_best_c], is_t1[tr_best_c], pid1[tr_best_c], m, _np_u)
            pc_01 = tr_best_c[wtr_c & is_t1[tr_best_c] & (qtr_c <= 0.01)]
            pc_05 = tr_best_c[wtr_c & is_t1[tr_best_c] & (qtr_c <= 0.05)]
            _fw = (pc_01.size, pc_05.size) > (p0_01.size, p0_05.size)
            if seed_log is not None:
                seed_log.setdefault("folds", []).append({"fold": int(f), "rank_n01": int(p0_01.size), "rank_n05": int(p0_05.size), "coel_n01": int(pc_01.size), "coel_n05": int(pc_05.size), "winner": "coel" if _fw else "rank"})
            if _fw:
                tr_best, p0_01, p0_05 = tr_best_c, pc_01, pc_05
        pos = p0_01 if p0_01.size >= 30 else p0_05
        
        neg = tr_best[~is_t1[tr_best]]
        if pos.size < 15 or neg.size < 50:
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
    qo, bmo = _fast_collapse_and_fdr(oof, is_t1, pid1, pidx1, m, _ne_u, _np_u)
    anch_o = bmo & is_t1 & (qo <= 0.01)
    if int(anch_o.sum()) < 30:
        anch_o = bmo & is_t1 & (qo <= 0.05)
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
    pair_rt_feats: np.ndarray,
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Leak-free iterative group-CV deterministic C++ Newton-IRLS rescoring with peak re-picking & OOF RT refit."""
    n_rows, d_base = X_base.shape
    d_dyn = 6 if alt_delta_rank_peak is not None else 5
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
                    rt_z[m_r] = np.abs(rt_apex[b_idx[m_r]] - rm.predict_pairs(pair_irt[pp], pair_rt_feats[pp])) / max(0.1, rm.sigma_rt)
        return b_idx, base_score[b_idx].astype(np.float64), rt_z, diag

    if n_rows < 50 or d_base == 0:
        return _fallback()

    X_f32 = X_base if (X_base.dtype == np.float32 and X_base.flags.c_contiguous) else np.ascontiguousarray(X_base, dtype=np.float32)
    X_dyn = np.empty((n_rows, d_dyn), dtype=np.float32)
    X_dyn[:, 4] = delta_rank_peak.astype(np.float32, copy=False)
    if alt_delta_rank_peak is not None:
        X_dyn[:, 5] = alt_delta_rank_peak.astype(np.float32, copy=False)
    stag_col_idx = np.array([i for i, c in enumerate(feat_names) if c in _DIA_STAG_COLS], dtype=np.int32)
    ns_rows_all = np.flatnonzero(~is_staggered).astype(np.int32)
    has_stag_global = bool(is_staggered.any())
    has_nonstag_global = ns_rows_all.size > 0
    ns_orig = X_f32[ns_rows_all[:, None], stag_col_idx[None, :]].copy() if (stag_col_idx.size > 0 and has_stag_global and has_nonstag_global) else None

    gid_src = pair_id if cv_group_id is None else cv_group_id
    with np.errstate(over="ignore"):
        h = (gid_src.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)
    folds = (h % np.uint64(n_folds)).astype(np.int32)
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
    obs_p_irt = pair_irt[obs_pairs]
    obs_p_feats = pair_rt_feats[obs_pairs]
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
                pred_full_buf[obs_pairs] = rm.predict_pairs(obs_p_irt, obs_p_feats, n_threads=n_threads)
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
                pred_full_buf[obs_pairs] = rm.predict_pairs(obs_p_irt, obs_p_feats)
                rt_z[m_r] = np.abs(rt_apex_f64[m_r] - pred_full_buf[rt_idx_i64[m_r]]) / max(0.1, rm.sigma_rt)
            mf = max(1.0, fwhm_meds[ri])
            lr = np.log(np.maximum(0.5, fwhm_f64[m_r]) / mf)
            X_dyn[m_r, 0] = np.minimum(rt_z[m_r], 12.0).astype(np.float32)
            X_dyn[m_r, 1] = np.log1p(rt_z[m_r]).astype(np.float32)
            X_dyn[m_r, 2] = np.abs(lr).astype(np.float32)
            X_dyn[m_r, 3] = lr.astype(np.float32)
        return rt_z

    chosen_parts: list[np.ndarray] = []
    score_parts: list[np.ndarray] = []
    rtz_parts: list[np.ndarray] = []
    all_conv = True

    try:
        for f in range(n_folds):
            val_idx = np.flatnonzero(folds == f).astype(np.int32)
            tr_idx = np.flatnonzero(folds != f).astype(np.int32)
            if val_idx.size == 0:
                continue
            tr_best = _best_peak_indices(tr_idx, base_score, peak_rank, entity_key, contiguous=contiguous_entities)
            if int(is_target[tr_best].sum()) < 25 or int((~is_target[tr_best]).sum()) < 25:
                return _fallback()
            q_tr, win_tr = _fast_mk_qvalues(
                base_score[tr_best], is_target[tr_best], pair_id[tr_best], n_decoys_per_target, n_pairs_dense
            )
            p_r01 = tr_best[win_tr & is_target[tr_best] & (q_tr <= 0.01)]
            p_r05 = tr_best[win_tr & is_target[tr_best] & (q_tr <= 0.05)]
            if alt_base_score is not None:
                tr_best_a = _best_peak_indices(tr_idx, alt_base_score, peak_rank, entity_key, contiguous=contiguous_entities)
                q_ta, win_ta = _fast_mk_qvalues(
                    alt_base_score[tr_best_a], is_target[tr_best_a], pair_id[tr_best_a], n_decoys_per_target, n_pairs_dense
                )
                p_a01 = tr_best_a[win_ta & is_target[tr_best_a] & (q_ta <= 0.01)]
                p_a05 = tr_best_a[win_ta & is_target[tr_best_a] & (q_ta <= 0.05)]
                _a_wins = (p_a01.size, p_a05.size) > (p_r01.size, p_r05.size)
                def _union_by_entity(_pr: np.ndarray, _pa: np.ndarray) -> np.ndarray:
                    _pri, _sec = (_pa, _pr) if _a_wins else (_pr, _pa)
                    if _pri.size == 0:
                        return _sec
                    if _sec.size == 0:
                        return _pri
                    _keep = ~np.isin(entity_key[_sec], entity_key[_pri])
                    return np.concatenate((_pri, _sec[_keep]))
                p_u01 = _union_by_entity(p_r01, p_a01)
                p_u05 = _union_by_entity(p_r05, p_a05)
                pos_idx = p_u01 if p_u01.size >= 30 else p_u05
                if _a_wins:
                    tr_best = tr_best_a
            else:
                pos_idx = p_r01 if p_r01.size >= 30 else p_r05
            if pos_idx.size < 30:
                return _fallback()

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
            d_med_final, d_mad_final = 0.0, 1.0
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
                            rm = _fit_dia_rt_model(pair_irt[pp], rt_apex[rr], rt_bounds[ri][0], rt_bounds[ri][1], pair_rt_feats[pp])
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

                if it + 1 < n_iters:
                    sc_tr = ext.score_linear_indexed(X_f32, X_dyn, tr_idx, mu, inv_sd, theta, n_threads)
                    tmp_scores[tr_idx] = sc_tr
                    tr_best_new = _best_peak_indices(tr_idx, tmp_scores, peak_rank, entity_key, contiguous=contiguous_entities)
                    q_new, win_new = _fast_mk_qvalues(
                        tmp_scores[tr_best_new], is_target[tr_best_new], pair_id[tr_best_new], n_decoys_per_target, n_pairs_dense
                    )
                    pos_new = tr_best_new[win_new & is_target[tr_best_new] & (q_new <= 0.01)]
                    if pos_new.size < 30:
                        pos_new = tr_best_new[win_new & is_target[tr_best_new] & (q_new <= 0.05)]
                    if pos_new.size >= 30:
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
                return _fallback()
            if n_runs == 1:
                _fill_dyn(cur_rt_mods, cur_fwhm_meds, target_idx=val_idx, rt_z_buf=rt_z_final, repredict=False)

            diag["selected_lambdas"].append(float(best_lam_final))
            diag["fold_pos_counts"].append(int(pos_idx.size))
            diag["oof_rt_sigma_min"].append([round(float(rm.sigma_rt), 4) for rm in cur_rt_mods])

            # Deterministic nonlinear second-stage rescorer (strictly inside outer I/L-grouped fold,
            # scores all held-out peaks for nonlinear peak re-picking). Uses built-in standalone
            # C++20 HistGBDT (hgb_core.hpp; zero scikit-learn runtime dependency, 1t == Nt exact).
            use_nl = (pos_idx.size >= 200 and neg_idx.size >= 500)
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
                _salt_f = np.uint64(0x9E3779B97F4A7C15 ^ (0x517CC1B727220A95 + np.uint64(f)))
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
                        if _p_in.size < 100 or _neg_c.size < 250:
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
                    if _pos_new.size < 200:
                        break
                    _oof_rounds_done += 1
                    _tb_cur = _tb_new
                    _pos_cur = _pos_new
                    if n_runs == 1 and _pos_cur.size >= 40:
                        _pp2 = rt_idx_src[_pos_cur]
                        _rm2 = _fit_dia_rt_model(pair_irt[_pp2], rt_apex[_pos_cur], rt_bounds[0][0], rt_bounds[0][1], pair_rt_feats[_pp2])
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
                sc_hgb = (rv_m - dm_m) / dd_m
                raw_lin = ext.score_linear_indexed(X_f32, X_dyn, val_idx, mu_final, inv_sd_final, theta_final, n_threads)
                sc_lin = (raw_lin - d_med_final) / d_mad_final
                # Blend HGB (nonlinear interactions) with IRLS (smooth tail extrapolation)
                sc_val = 0.8 * sc_hgb + 0.2 * sc_lin
                diag["nonlinear_backend"] = "hgb+irls"
                diag["hgb_backend"] = "cpp20_flat"
                diag["rescorer_backend"] = "hgb+lin"
            if sc_val is None:
                raw_val = ext.score_linear_indexed(X_f32, X_dyn, val_idx, mu_final, inv_sd_final, theta_final, n_threads)
                sc_val = (raw_val - d_med_final) / d_mad_final
                if diag.get("rescorer_backend") == "base":
                    diag["rescorer_backend"] = "lin"
            tmp_scores[val_idx] = sc_val
            vb_idx = _best_peak_indices(val_idx, tmp_scores, peak_rank, entity_key, contiguous=contiguous_entities)
            v_pos = np.searchsorted(val_idx, vb_idx)
            chosen_parts.append(vb_idx)
            score_parts.append(sc_val[v_pos])
            rtz_parts.append(rt_z_final[vb_idx])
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
    rtz_c = np.full((n_cand, n_runs), 12.0, dtype=np.float32)
    rt_c[ci_v, ri_v] = rt_apex_c[in_c]
    sc_c[ci_v, ri_v] = rescored[in_c].astype(np.float32)
    gsc_c[ci_v, ri_v] = global_scores[in_c].astype(np.float32)
    qr_c[ci_v, ri_v] = q_run[in_c].astype(np.float32)
    rtz_c[ci_v, ri_v] = np.clip(rt_z_c[in_c], 0.0, 12.0).astype(np.float32)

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

        s_lo_a = np.array([s[0] for s in strips_r], dtype=np.float64)
        s_hi_a = np.array([s[1] for s in strips_r], dtype=np.float64)
        sp_c = np.searchsorted(s_lo_a, pmz_cand, side="right") - 1
        vm = (sp_c >= 0) & (pmz_cand < s_hi_a[np.maximum(0, sp_c)]) & (dm | sm0)
        if not vm.any():
            continue
        vp = cand_p[vm]
        sv = sp_c[vm]
        ov = np.lexsort((vp, sv))
        sv = sv[ov]
        vp = vp[ov]
        cnt_s = np.bincount(sv, minlength=len(strips_r)).astype(np.int64)
        sp_off = np.empty(len(strips_r) + 1, dtype=np.int64)
        sp_off[0] = 0
        np.cumsum(cnt_s, out=sp_off[1:])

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
            ctr_buf, med_sig, 2, ms1_sig, ms2_sig,
        )
        del ridx_cpp
        if h3["prec_idx"].size > 0:
            hp = h3["prec_idx"]
            dz = np.abs(h3["rt_apex"] - ctr_buf[hp]) / sigu_buf[hp]
            bsc = h3["rank_score"] - 1.5 * np.minimum(dz, 12.0)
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
        rd = _score_hgb_indexed(None, trees, X_joint, empty_dyn, neg, n_threads)
        dm_v = float(np.median(rd))
        dd_v = max(1e-3, 1.4826 * float(np.median(np.abs(rd - dm_v))))
        oof[vi] = (rv - dm_v) / dd_v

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
                _, kp, fp_l, fm_l, hc_v = parse_mod_seq_phospho(ms_v)
                if kp > 0:
                    pair_phos_info[pid_v] = (kp, fp_l, fm_l, hc_v)
        pair_cv_gid = sequence_cv_group_ids(pair_il)
        del t_pids, t_pos
    pair_rt_feats = ext.compute_pair_rt_features(pair_seqs, pair_charge, pair_irt) if n_pairs_u > 0 else np.zeros((0, 26), dtype=np.float64)
    has_distinct_decoy_irt = bool(library.n_prec > 0 and np.any(library.irt != pair_irt[library.pair_id]))
    prec_rt_feats = ext.compute_pair_rt_features(library.pep_seq, library.charge, library.irt) if has_distinct_decoy_irt else None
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
        if ms2_scans.size:
            for _si in _uniform_subsample(ms2_scans, 256):
                _smz, _ = run.spectrum_peaks(int(_si))
                if _smz.size:
                    _samp_mzs.append(_smz)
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

        # Assign each precursor to its OWN exact precursor_mz strip; retain a pair_id iff all (1+m) fit.
        own_mz_all = library.precursor_mz
        win_precs: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in strips]
        s_lo_arr = np.array([s[0] for s in strips], dtype=np.float64) if strips else np.empty(0, dtype=np.float64)
        s_hi_arr = np.array([s[1] for s in strips], dtype=np.float64) if strips else np.empty(0, dtype=np.float64)
        if strips and own_mz_all.size > 0 and n_pairs_u > 0:
            sidx_p = np.searchsorted(s_lo_arr, own_mz_all, side="right") - 1
            valid_mask = (sidx_p >= 0) & (own_mz_all < s_hi_arr[np.maximum(0, sidx_p)])
            pair_cnt = np.bincount(library.pair_id[valid_mask], minlength=n_pairs_u)
            valid_mask = valid_mask & (pair_cnt[library.pair_id] == (m + 1))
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
            frag_int_override: np.ndarray | None = None,
        ) -> dict[str, np.ndarray]:
            if strip_prec_ids.size == 0 or not strips:
                return {}
            sb_use = seq_buf_all if do_xby else empty_bytes
            so_use = seq_off_all if do_xby else empty_i32
            ux_use = use_xby_all if do_xby else np.empty(0, dtype=np.uint8)
            prt_use = np.ascontiguousarray(pred_rt_all, dtype=np.float32) if pred_rt_all is not None else empty_f32
            fi_use = lib_fint_c if frag_int_override is None else np.ascontiguousarray(frag_int_override, dtype=np.float32)
            h = ext.score_dia_all_strips_packed(
                run_idx_cpp, strip_prec_off, strip_prec_ids,
                lib_pmz_c, lib_z_c,
                np.ascontiguousarray(rt_lo_all, dtype=np.float32),
                np.ascontiguousarray(rt_hi_all, dtype=np.float32),
                lib_foff_c, lib_fmz_c, fi_use,
                ms2_tol_p, ms2_shift_p, ms1_tol_p, ms1_shift_p,
                sigma_sc_p, top_p, n_threads, raw_pick_mix,
                lib_pid_c, sb_use, so_use, ux_use, run_nnls,
                prt_use, rt_sigma_p, min_frag_hits, ms1_sig_p, ms2_sig_p,
            )
            return h if h["prec_idx"].size > 0 else {}

        # Progressive multi-round Pass-1 calibration (30k -> 70k -> 110k pair-symmetric subsets,
        # fast 2-fold OOF IRLS anchor selection, shift-invariant Round 0, iterative tolerance tightening)
        n_pairs_lib = max(1, n_pairs_u)
        ms2_shift, ms2_sig, ms2_sig_wide, ms2_tol = 0.0, 2.5, 0.0, 20.0
        ms1_shift, ms1_sig, ms1_tol = 0.0, 5.0, 15.0
        sigma_sc = 1.8
        rt_mod = _fit_dia_rt_model(np.array([]), np.array([]), rt_min_v, rt_max_v)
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
                # Anchor dispersion against the wide (untruncated) extraction to avoid truncation bias
                if tol_used >= 20.0 and fp.size >= 40:
                    ms2_sig_wide = max(ms2_sig_wide, sig_ind)
                ms2_sig = max(1.8, sig_ind, ms2_sig_wide)
                _tau_s = 2.0 * math.sqrt(max(0.0, (0.375 / max(1e-12, ms2_sig * ms2_lambda_ppm)) ** 0.4 - 1.0))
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
            rt_new = _fit_dia_rt_model(pair_irt[apids], h_c["rt_apex"][anch_c].astype(np.float64), rt_min_v, rt_max_v, pair_rt_feats[apids])
            if rt_new.valid:
                rt_mod = rt_new

        cal_schedule = (
            (30000, 30.0, 25.0, 1.5, 0.0, True),
            (70000, 30.0, 25.0, 1.5, 7.0, False),
            (110000, 16.0, 10.0, 1.8, 5.5, False),
        )
        for c_rd, (n_cal_tgt, def_ms2, def_ms1, def_sig, n_sig_rt, sh_inv) in enumerate(cal_schedule):
            if c_rd == 2 and n_anch >= 1000:
                break
            if n_pairs_u == 0:
                break
            cal_stride = max(1, n_pairs_lib // n_cal_tgt)
            cal_mask = (library.pair_id % cal_stride) == 0
            use_rt_win = (n_sig_rt > 0.0 and rt_mod.valid)
            if use_rt_win:
                if has_distinct_decoy_irt:
                    rlo_all_c, rhi_all_c = rt_mod.window_pairs(library.irt, prec_rt_feats, n_sigma=n_sig_rt)
                    rlo_c = np.where(cal_mask, rlo_all_c, rt_max_v + 1.0).astype(np.float32)
                    rhi_c = np.where(cal_mask, rhi_all_c, rt_min_v - 1.0).astype(np.float32)
                    del rlo_all_c, rhi_all_c
                else:
                    p_rlo_c, p_rhi_c = rt_mod.window_pairs(pair_irt, pair_rt_feats, n_sigma=n_sig_rt)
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
                    pr_c = rt_mod.predict_pairs(library.irt[up_c], None if prec_rt_feats is None else prec_rt_feats[up_c])
                else:
                    up_c, inv_c = np.unique(pid_c1, return_inverse=True)
                    pr_c = rt_mod.predict_pairs(pair_irt[up_c], pair_rt_feats[up_c])
                rt_z_c1 = np.abs(hc["rt_apex"].astype(np.float64) - pr_c[inv_c]) / max(0.1, rt_mod.sigma_rt)
                del pr_c, inv_c, up_c
            _slog: dict = {}
            anch_c = _fast_pass1_oof_anchors(hc, feat_names, ist_c1, pid_c1, pidx_c1, m, n_threads,
                                             rt_z1=rt_z_c1, shift_invariant=(sh_inv or n_anch < 20), seed_log=_slog)
            cal_seed_info.append(_slog)
            na_c = int(anch_c.sum())
            cal_rounds_info.append(na_c)
            if na_c >= 20:
                n_anch = na_c
                _update_cal(hc, anch_c, sig_u, s_m2, s_m1, t_m2)
            del hc
            del anch_c, pidx_c1, pid_c1, ist_c1, rt_z_c1

        # Pass 2: calibrated RT window, complementary b/y scoring, & RT-adjusted chimeric NNLS + competition (top 3 peaks)
        if n_pairs_u > 0:
            if has_distinct_decoy_irt:
                rt_lo_2, rt_hi_2 = rt_mod.window_pairs(library.irt, prec_rt_feats, n_sigma=5.0, n_threads=n_threads)
                if rt_mod.valid:
                    pred_rt_2 = rt_mod.predict_pairs(library.irt, prec_rt_feats, n_threads=n_threads).astype(np.float32)
                    rt_sig_2 = float(rt_mod.sigma_rt)
                else:
                    pred_rt_2 = None
                    rt_sig_2 = 0.0
            else:
                p_rlo, p_rhi = rt_mod.window_pairs(pair_irt, pair_rt_feats, n_sigma=5.0)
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
        del rt_lo_2, rt_hi_2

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
            if pred_rt_2 is not None:
                rt_z2 = np.abs(rt2 - pred_rt_2[pidx2].astype(np.float64)) / max(0.1, rt_sig_2)
            else:
                rt_z2 = np.zeros(n_peaks_r, dtype=np.float64)
            base_s2 = h2["rank_score"] - 1.5 * np.minimum(rt_z2, 12.0)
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
                _rt_w_c2 = 1.5 * (
                    robust_mad(_sc_c2_raw, floor=1e-4)
                    / robust_mad(h2["rank_score"].astype(np.float64), floor=0.1)
                )
                _sc_coel2 = _sc_c2_raw - _rt_w_c2 * np.minimum(rt_z2, 12.0)
                _drp_coel2 = _delta_rank_peak_contiguous(_sc_coel2, ek2)
            pass2_seed_info = {"mode": "dual_union_infold"}
            drp2 = _delta_rank_peak_contiguous(base_s2, ek2)
            ridx2 = np.zeros(n_peaks_r, dtype=np.int32)
            cv_gid2 = pair_cv_gid[pid2]
            chosen_r, sc_r, rtz_r, rdiag_r = _dia_group_cv_rescore_and_pick(
                h2["X_base"], drp2, feat_names, h2["is_staggered"].astype(bool),
                base_s2, ist2, pid2, ek2, h2["peak_rank"], ridx2, rt2, fw2,
                library.irt if has_distinct_decoy_irt else pair_irt,
                prec_rt_feats if has_distinct_decoy_irt and prec_rt_feats is not None else pair_rt_feats,
                [(rt_min_v, rt_max_v)], [rt_mod],
                [float(sigma_sc * 1.4142135623730951 * 2.35482)], m, n_threads,
                cv_group_id=cv_gid2,
                rt_key=pidx2.astype(np.int64) if has_distinct_decoy_irt else None,
                decoy_rank=dr2,
                run_fp_hashes=np.asarray([run_fp_h], dtype=np.uint64),
                contiguous_entities=True, max_fit_neg=0,
                alt_base_score=_sc_coel2, alt_delta_rank_peak=_drp_coel2,
            )
            del cv_gid2, pid2, dr2, ek2, ist2, rt2, fw2, rt_z2, ridx2, _sc_coel2, _drp_coel2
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
            "n_spectra": int(run.n_spectra),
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
            sq_init_r, _ = collapse_and_fdr(wp_sc, wp_ist, wp_pid, wp_pidx.astype(np.int64), m)
            scan_nums_r = np.asarray(meta["scan_num"])
            n_spec_r = int(run.n_spectra)
            best_by_key: dict[tuple[Any, ...], tuple[float, str, dict[str, Any], float]] = {}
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
                best_by_key[dkey] = (sc_v, ms_v, req_j, float(sq_init_r[j]))
            if best_by_key:
                items_p = sorted(best_by_key.values(), key=lambda x: (x[2]["spec_idx"], x[2]["sequence"], x[2]["charge"], x[1]))
                reqs_d = [it[2] for it in items_p]
                q_anch_d = max(1e-6, float(fdr))
                m_reqs_d = [it[2] for it in items_p if it[3] <= q_anch_d]
                if len(m_reqs_d) < 20:
                    m_reqs_d = [it[2] for it in items_p if it[3] <= max(q_anch_d, 0.05)]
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
                _reqs_xic = [dict(r, spec_idx=i) for i, r in enumerate(reqs_d)]
                _m_set = {id(r) for r in m_reqs_d}
                _m_reqs_xic = [_reqs_xic[i] for i, r in enumerate(reqs_d) if id(r) in _m_set]
                raw_ptm_r = score_phospho_psms_raw(
                    ext, _xic_run, _reqs_xic, float(ms2_tol), 0.0015,
                    float(ms2_shift), 0.0,
                    include_pala_decoy=pala_req, static_carbam_c=carbam_req,
                    model_psms=_m_reqs_xic,
                )
                for _pr_item in raw_ptm_r:
                    _req_pos = int(_pr_item["row"]["spec_idx"])
                    _pr_item["row"]["spec_idx"] = int(reqs_d[_req_pos]["spec_idx"])
        dia_runs.append({
            "fp": run_fp, "name": p.name, "path_str": str(p), "path": p, "fp_h": run_fp_h, "run_id": run_id,
            "win": win_part_r, "rdiag": rdiag_r, "meta": meta_entry, "cal": cal_entry, "ptm": raw_ptm_r,
            "ms2_tol": float(ms2_tol), "rt_tol_comp": rt_tol_comp_r, "s_lo": s_lo_arr,
            "strips": strips if len(paths) >= 2 else None,
            "ms1_scans": ms1_scans if len(paths) >= 2 else None,
            "cal_params": (
                float(ms2_tol), float(ms2_shift), float(ms1_tol), float(ms1_shift),
                float(sigma_sc), float(ms1_sig), float(ms2_sig), float(rt_min_v), float(rt_max_v),
            ),
        })
        del run, run_idx_cpp
        del strip_prec_ids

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
    rescored = _compete_dia_fragments(
        win_d["score"], pidx_c, pid_c, dr_c, ridx_c,
        win_d["rt_apex"], win_d["frag_areas"],
        library, run_ms2_tol, run_rt_tol_comp, run_strip_lo,
        n_threads=n_threads,
    )
    global_scores = _tail_align_multirun_scores(rescored, ist_c, pid_c, ridx_c, len(run_ids))
    run_prec_q: np.ndarray | None = None
    mbr_fa_ov = None
    mbr_diag: dict[str, Any] = {"enabled": False, "n_runs": len(run_ids)}
    if len(run_ids) >= 2:
        pid_i64 = pid_c.astype(np.int64)
        run_prec_q = np.ones(pidx_c.size, dtype=np.float64)
        for r in range(len(run_ids)):
            mr = ridx_c == r
            if int(mr.sum()) == 0:
                continue
            qr, _ = _fast_mk_qvalues(rescored[mr], ist_c[mr], pid_i64[mr], m, n_pairs_u)
            run_prec_q[mr] = qr
        global_scores, mbr_fa_ov, mbr_diag = _run_dia_symmetric_mbr(
            dia_runs, pidx_c, ridx_c, pid_i64, ist_c,
            rescored, global_scores, win_d["rt_apex"], win_d["rt_z"],
            library, pair_cv_gid, seq_buf_all, seq_off_all, use_xby_all,
            n_pairs_u, m, n_threads, q_run=run_prec_q,
        )
        del pid_i64, mr
    for rec_r in dia_runs:
        rec_r["strips"] = None
        rec_r["ms1_scans"] = None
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
        "score": rescored,
        "delta_rank_peak": win_d["delta_rank_peak"],
    }
    X_win = win_d["X_base"]
    for j, c in enumerate(feat_names):
        if c not in precs_dict:
            precs_dict[c] = X_win[:, j]
    fa_c = win_d["frag_areas"]
    for fi in range(12):
        precs_dict[f"fa_{fi}"] = fa_c[:, fi]
    del win_d
    res_diag: dict[str, Any] = res_diags_all[0] if len(res_diags_all) == 1 else {
        "per_run": res_diags_all,
        "n_rows_peaks": int(sum(d["n_rows_peaks"] for d in res_diags_all)),
        "used_rescoring": any(d["used_rescoring"] for d in res_diags_all),
        "converged": all(d["converged"] for d in res_diags_all),
        "hgb_cap_hit": any(d.get("hgb_cap_hit", False) for d in res_diags_all),
    }

    # Precursor-level Multi-Knockoff+ q-values (global across runs: best score per prec_idx, compete within pair_id)
    prec_q, _ = _fast_collapse_and_fdr(
        global_scores, ist_c, pid_c.astype(np.int64), pidx_c.astype(np.int64), m, library.n_prec, n_pairs_u
    )
    if run_prec_q is None:
        run_prec_q = prec_q
    precs_dict["precursor_q"] = prec_q
    precs_dict["run_precursor_q"] = run_prec_q
    precs_dict["spectrum_q"] = prec_q

    # Peptide-level & picked protein-group FDR: map ONLY pair_ids present in winning hits (dense C++ CSR)
    seen_pid = np.zeros(n_pairs_u, dtype=bool)
    seen_pid[pid_c] = True
    uniq_pids = np.flatnonzero(seen_pid).astype(np.int32)
    prot_lib = library.proteins
    uniq_il_for_pid, all_prots, off_p, ids_p_arr = ext.build_dia_il_prot_csr(
        uniq_pids, t_lib_idx, pair_seqs, prot_lib
    )
    n_il = int(off_p.size) - 1
    pid_to_il = np.empty(n_pairs_u, dtype=np.int32)
    pid_to_il[uniq_pids] = uniq_il_for_pid
    orig_ids = pid_to_il[pid_c]
    pep_entity = orig_ids.astype(np.int64) * (m + 1) + dr_c.astype(np.int64)
    pep_q, pep_best_m = _fast_collapse_and_fdr(
        global_scores, ist_c, orig_ids.astype(np.int64), pep_entity, m, n_il * (m + 1), n_il
    )
    precs_dict["orig_pep_id"] = orig_ids
    precs_dict["peptide_q"] = pep_q

    pb_idx = np.flatnonzero(pep_best_m)
    del pep_best_m
    prot_rows, pep_to_pg = picked_protein_group_fdr(
        global_scores[pb_idx],
        ist_c[pb_idx],
        dr_c[pb_idx].astype(np.int32),
        orig_ids[pb_idx],
        off_p,
        ids_p_arr,
        all_prots,
        m,
    )
    proteins = pd.DataFrame(prot_rows) if prot_rows else pd.DataFrame(columns=_EMPTY_PROT_COLS)
    pg_q_map = dict(zip(proteins["protein_group"], proteins["protein_q"])) if not proteins.empty else {}

    # Materialize sequence/protein/protein_group strings via dense Arrow/object take (avoids 17.7M Python loops)
    n_ent_pep = n_il * (m + 1)
    pg_table = [""] * n_ent_pep
    pg_q_table = np.ones(n_ent_pep, dtype=np.float64)
    for (op_k, dr_k), pg_name in pep_to_pg.items():
        ek_k = int(op_k) * (m + 1) + int(dr_k)
        pg_table[ek_k] = pg_name
        pg_q_table[ek_k] = pg_q_map.get(pg_name, 1.0)
    # Fallback for any (op, dr) absent from pep_to_pg (e.g. peptides with empty protein list)
    if len(pep_to_pg) < n_ent_pep:
        for ui_k in range(uniq_pids.size):
            op_k = int(uniq_il_for_pid[ui_k])
            ti_k = int(t_lib_idx[int(uniq_pids[ui_k])])
            for dr_k in range(m + 1):
                ek_k = op_k * (m + 1) + dr_k
                if not pg_table[ek_k]:
                    pr_s = prot_lib[ti_k]
                    pg_name = pr_s if dr_k == 0 else f"DECOY_{dr_k}|{pr_s}"
                    pg_table[ek_k] = pg_name
                    pg_q_table[ek_k] = pg_q_map.get(pg_name, 1.0)

    pa_pseq = _build_pa_large_str(library.pep_seq)
    pa_mseq = _build_pa_large_str(library.mod_seq)
    pa_prot = _build_pa_large_str(prot_lib)
    pa_pg = _build_pa_large_str(pg_table)
    del pep_to_pg, pg_table
    precs_dict["sequence"] = _take_str_series(pa_pseq, pidx_c)
    precs_dict["mod_sequence"] = _take_str_series(pa_mseq, pidx_c)
    precs_dict["proteins"] = _take_str_series(pa_prot, pidx_c)
    precs_dict["protein_group"] = _take_str_series(pa_pg, pep_entity)
    precs_dict["protein_q"] = pg_q_table[pep_entity]
    if len(run_ids) >= 2:
        run_prot_q = np.ones(pidx_c.size, dtype=np.float64)
        for _ri in range(len(run_ids)):
            _mr = np.flatnonzero(ridx_c == _ri)
            if _mr.size == 0:
                continue
            _, _pbm_r = _fast_collapse_and_fdr(
                rescored[_mr], ist_c[_mr], orig_ids[_mr].astype(np.int64), pep_entity[_mr], m, n_il * (m + 1), n_il
            )
            _pbi_r = _mr[np.flatnonzero(_pbm_r)]
            _pr_r, _p2g_r = picked_protein_group_fdr(
                rescored[_pbi_r], ist_c[_pbi_r], dr_c[_pbi_r].astype(np.int32), orig_ids[_pbi_r], off_p, ids_p_arr, all_prots, m
            )
            _qm_r = {row["protein_group"]: row["protein_q"] for row in _pr_r}
            _qt_r = np.ones(n_il * (m + 1), dtype=np.float64)
            for (_opk, _drk), _pgn in _p2g_r.items():
                _qt_r[int(_opk) * (m + 1) + int(_drk)] = _qm_r.get(_pgn, 1.0)
            run_prot_q[_mr] = _qt_r[pep_entity[_mr]]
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

    ptm_beta = 1.0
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
            key_q_d = dict(zip(zip(ridx_c[_ph_m_d].tolist(), pidx_c[_ph_m_d].tolist()), zip(_q_eff_d.tolist(), global_scores[_ph_m_d].tolist())))
        else:
            key_q_d = {}
        for rec in ptm_rows_dia:
            sq_v, sc_v = key_q_d.get((rec["row"]["_canon_ri"], rec["row"]["prec_idx"]), (1.0, 0.0))
            rec["row"]["spectrum_q"] = float(sq_v)
            rec["row"]["precursor_q"] = float(sq_v)
            rec["row"]["score"] = float(sc_v)
        loc_rows_d, ptm_beta = finalize_phospho_localization(ptm_rows_dia, fdr=fdr, flr=flr)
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
        "ptm_beta": float(ptm_beta),
        "converged": bool(res_diag.get("converged", True)),
        "nan_count": int(np.isnan(rescored).sum()),
        "inf_count": int(np.isinf(rescored).sum()),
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
    if not conf_m.any():
        return pd.DataFrame(index=pd.Index([], name="protein_group"), columns=run_ids), pd.DataFrame(index=pd.Index([], name="protein_group"), columns=run_ids), {r: 0.0 for r in run_ids}
    n_runs = len(run_ids)
    conf_idx = np.flatnonzero(conf_m)
    n_fa = 6
    fa_mat = np.column_stack([precs[f"fa_{i}"].to_numpy(dtype=np.float64)[conf_idx] for i in range(n_fa)])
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
        p_int_batch = np.asarray(
            ext.interference_weighted_precursor_quant_batch(F_batch, int(max(1, n_threads))),
            dtype=np.float64,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            log2_batch = np.where(np.isfinite(p_int_batch) & (p_int_batch > 0.0), np.log2(p_int_batch), np.nan)
        up_pg = pg_s[up_starts]
        pg_starts = np.flatnonzero(np.concatenate(([True], up_pg[1:] != up_pg[:-1])))
        pg_ends = np.concatenate((pg_starts[1:], [n_up]))
        for s_i, e_i in zip(pg_starts.tolist(), pg_ends.tolist()):
            g_id = int(up_pg[s_i])
            M = log2_batch[s_i:e_i]
            prot_arr[g_id, :] = maxlfq_rollup(M)
            cnt_arr[g_id, :] = np.sum(np.isfinite(M), axis=0).astype(np.int32)

    pg_names = pg_uniques.tolist()
    df_mat = pd.DataFrame(prot_arr, index=pg_names, columns=run_ids)
    df_mat.index.name = "protein_group"
    df_cnt = pd.DataFrame(cnt_arr, index=pg_names, columns=run_ids)
    df_cnt.index.name = "protein_group"
    df_norm, shifts = delayed_normalize_runs(df_mat)
    return df_norm, df_cnt, shifts


_EMPTY_PSM_COLS = ["run_id", "scan_num", "sequence", "charge", "score", "spectrum_q", "peptide_q", "protein_q", "is_target", "decoy_rank", "proteins"]
_EMPTY_DIA_PSM_COLS = ["run_id", "run_idx", "prec_idx", "pair_id", "sequence", "mod_sequence", "charge", "rt_apex", "score", "precursor_q", "run_precursor_q", "spectrum_q", "peptide_q", "protein_q", "run_protein_q", "is_target", "decoy_rank", "proteins", "protein_group"]
_EMPTY_PEP_COLS = ["run_id", "sequence", "score", "peptide_q", "protein_q", "run_protein_q", "is_target", "decoy_rank", "proteins"]
_EMPTY_PROT_COLS = ["group_id", "protein_group", "leading_protein", "is_target", "decoy_rank", "score", "protein_q", "is_picked_winner", "n_peptides", "n_razor_peptides"]
_EMPTY_PTM_COLS = ["run_id", "scan_num", "sequence", "localized_sites_1based", "localized_residues", "site_prob", "n_isomers", "is_target", "is_pala_decoy", "spectrum_q", "lflr", "global_flr", "passes_flr", "beta"]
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
        proteins=pd.DataFrame(columns=_EMPTY_PROT_COLS),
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
) -> CupellaResult:
    """Run zero-tuning, entrapment-audited DDA or DIA proteomics search and quantification.

    Acquisition mode (DDA vs DIA), MS2 resolution (FTMS vs ITMS), mass shift/tolerance,
    retention-time alignment, and chromatographic peak width are all self-calibrated directly
    from the input spectra.
    """
    if not (0.0 < fdr < 1.0) or not (0.0 < flr < 1.0):
        raise ValueError("fdr and flr must lie strictly in (0, 1)")
    if isinstance(spectra, (str, Path)):
        paths = [Path(spectra)]
    else:
        paths = [Path(s) for s in spectra]
    if not paths:
        raise ValueError("At least one spectra file (.mzML or .mgf) is required")
    for p in paths:
        if not p.is_file():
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

    enz_name, enz_code, _, _, _ = _parse_enzyme(enzyme)
    ox_m, phos, pala, carbam, cvar_mods, cstat_mods, tmt_kit = _parse_modifications_ext(modifications)
    if mode == "dia":
        if enz_code != 0:
            raise ValueError(
                f"enzyme={enz_name!r} is supported only in DDA mode; DIA spectral libraries carry pre-digested precursors."
            )
        if cvar_mods or cstat_mods or tmt_kit is not None:
            raise ValueError(
                "Custom modifications and TMT kits are supported only in DDA mode; pass modified precursors in the DIA spectral library."
            )
        if isinstance(library, SpectralLibrary):
            if int(library.n_decoys_per_target) != _N_DECOYS_PER_TARGET:
                raise ValueError(f"SpectralLibrary must have n_decoys_per_target={_N_DECOYS_PER_TARGET}, got {library.n_decoys_per_target}")
            lib_obj = library
        elif library is not None:
            lib_obj = load_tsv_library(library, n_decoys_per_target=_N_DECOYS_PER_TARGET, n_threads=n_threads)
        else:
            assert fasta_path is not None and first_run is not None
            m0 = first_run.metadata()
            ms2_m = m0["ms_level"] == 2
            lo_all = m0["iso_lower"][ms2_m]
            hi_all = m0["iso_upper"][ms2_m]
            mz_min = float(np.min(lo_all[lo_all > 0])) if np.any(lo_all > 0) else 380.0
            mz_max = float(np.max(hi_all[hi_all > 0])) if np.any(hi_all > 0) else 1000.0
            lib_obj = build_insilico_library(ext, fasta_path, mz_min=mz_min, mz_max=mz_max,
                                             n_decoys_per_target=_N_DECOYS_PER_TARGET)
        return _search_dia_pipeline(
            paths, fasta_path, lib_obj, fdr, flr, n_threads, design_df,
            first_run=first_run, pala_req=pala, carbam_req=carbam,
        )

    assert fasta_path is not None
    return _search_dda_pipeline(
        paths, fasta_path, ox_m, phos, pala, carbam, fdr, flr, n_threads, design_df,
        first_run=first_run, custom_var_mods=cvar_mods, custom_static_mods=cstat_mods, tmt_kit=tmt_kit, enzyme=enzyme,
    )
