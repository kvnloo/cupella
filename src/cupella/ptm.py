"""Probabilistic PTM site localization and temperature-calibrated global FLR."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

# Physical monoisotopic residue masses (Da) for non-site-determining backbone cut redundancy estimation.
_AA_MONO_MASS: dict[str, float] = {
    "A": 71.037113805, "R": 156.101111050, "N": 114.042927470, "D": 115.026943065,
    "C": 103.009184505, "E": 129.042593135, "Q": 128.058577540, "G": 57.021463735,
    "H": 137.058911875, "I": 113.084064015, "L": 113.084064015, "K": 128.094963050,
    "M": 131.040484645, "F": 147.068413945, "P": 97.052763875, "S": 87.032028435,
    "T": 101.047678505, "W": 186.079312980, "Y": 163.063328575, "V": 99.068413945,
}
_MASS_H2O = 18.010564684
_MASS_PROTON = 1.007276466621
_MASS_PHOSPHO = 79.96633089
_MASS_CARBAM = 57.02146372057
# Fallback prior parameters used only when fewer than 10 anchor PSMs carry non-site-determining cuts.
_BETA_FALLBACK_CENTER = 0.5
_BETA_FALLBACK_LOG_SD = 0.6


def _extract_non_site_det_cuts(
    run: Any,
    row: dict[str, Any],
    frag_tol_ppm: float,
    frag_tol_da: float,
    frag_shift_ppm: float,
    frag_shift_da: float,
    static_carbam_c: bool,
) -> tuple[list[list[tuple[int, float]]], float] | None:
    """Extract active non-site-determining cut hit vectors and median background occupancy for one PSM."""
    seq = str(row["sequence"])
    k = int(row.get("k_phospho", 1))
    if k <= 0 or len(seq) < 3:
        return None
    sty = [i for i, c in enumerate(seq) if c in ("S", "T", "Y")]
    if len(sty) < k:
        return None
    min_s, max_s = sty[0], sty[-1]
    mz, _ = run.spectrum_peaks(int(row["spec_idx"]))
    if mz.size < 10:
        return None
    mz_lo, mz_hi = float(mz[0]), float(mz[-1])
    span = max(10.0, mz_hi - mz_lo)
    extra: dict[int, float] = {}
    for fp, fm in zip(row.get("fixed_var_pos", []), row.get("fixed_var_mass", [])):
        extra[int(fp)] = extra.get(int(fp), 0.0) + float(fm)
    pref: list[float] = []
    acc = 0.0
    for i, c in enumerate(seq):
        acc += _AA_MONO_MASS.get(c, 0.0) + (_MASS_CARBAM if (static_carbam_c and c == "C") else 0.0) + extra.get(i, 0.0)
        pref.append(acc)
    tot = acc
    max_fz = 2 if int(row.get("charge", 2)) >= 3 else 1
    cuts: list[list[tuple[int, float]]] = []
    pbgs: list[float] = []
    for cut in range(1, len(seq) - 1):
        if min_s <= cut < max_s:
            continue
        b_unmod = cut < min_s
        bm = pref[cut]
        ym = (tot - bm) + _MASS_H2O
        um = bm if b_unmod else ym
        mm = ym if b_unmod else bm
        cut_ch: list[tuple[int, float]] = []
        for fz in range(1, max_fz + 1):
            inv_fz = 1.0 / float(fz)
            zp = float(fz) * _MASS_PROTON
            base = (fz - 1) * 5
            probes = (
                (um + zp) * inv_fz,
                (um - _MASS_H2O + zp) * inv_fz,
                (mm + k * _MASS_PHOSPHO + zp) * inv_fz,
                (mm + (k - 1) * _MASS_PHOSPHO - _MASS_H2O + zp) * inv_fz,
                (mm + (k - 1) * _MASS_PHOSPHO + zp) * inv_fz,
            )
            for ci, tmz in enumerate(probes):
                if tmz < mz_lo + 0.5 or tmz > mz_hi - 0.5:
                    continue
                sh = tmz * (1.0 + frag_shift_ppm * 1e-6) + frag_shift_da
                tol = max(frag_tol_da, sh * frag_tol_ppm * 1e-6)
                pbgs.append(min(0.5, max(1e-5, float(mz.size) * 2.0 * tol / span)))
                j = int(np.searchsorted(mz, sh))
                hit = (j < mz.size and abs(float(mz[j]) - sh) <= tol) or (
                    j > 0 and abs(float(mz[j - 1]) - sh) <= tol
                )
                cut_ch.append((base + ci, 1.0 if hit else 0.0))
        # Include all in-range cuts (conditioning on any_hit creates truncated-Bernoulli negative correlation).
        if len(cut_ch) >= 2:
            cuts.append(cut_ch)
    if not cuts:
        return None
    return cuts, (float(np.median(pbgs)) if pbgs else 0.01)


def estimate_godambe_beta_prior(
    isomer_records: list[dict[str, Any]],
) -> tuple[float, float]:
    """Derive empirical-Bayes (beta_0, log_sd) via Godambe composite-likelihood sandwich on all in-range non-site-det cuts."""
    psm_cuts = [r["_godambe_cuts"] for r in isomer_records if "_godambe_cuts" in r]
    pbgs = [float(r["_godambe_pbg"]) for r in isomer_records if "_godambe_pbg" in r]
    if len(psm_cuts) < 10 or not pbgs:
        return _BETA_FALLBACK_CENTER, _BETA_FALLBACK_LOG_SD
    pbg = float(np.median(pbgs))
    ch_sum = np.zeros(10, dtype=np.float64)
    ch_cnt = np.zeros(10, dtype=np.float64)
    for cuts in psm_cuts:
        for cut_ch in cuts:
            for cid, v in cut_ch:
                ch_sum[cid] += v
                ch_cnt[cid] += 1.0
    p_c = (ch_sum + 0.5) / (ch_cnt + 1.0)
    w_c = np.maximum(0.0, np.log((p_c * (1.0 - pbg)) / np.maximum(1e-12, (1.0 - p_c) * pbg)))
    indep_v: list[float] = []
    joint_v: list[float] = []
    for cuts in psm_cuts:
        a = 0.0
        b = 0.0
        for cut_ch in cuts:
            s_diff = 0.0
            for cid, v in cut_ch:
                d = w_c[cid] * (v - p_c[cid])
                a += d * d
                s_diff += d
            b += s_diff * s_diff
        if a > 1e-12 and b > 1e-12:
            indep_v.append(a)
            joint_v.append(b)
    if len(indep_v) < 10:
        return _BETA_FALLBACK_CENTER, _BETA_FALLBACK_LOG_SD
    a_arr = np.asarray(indep_v, dtype=np.float64)
    b_arr = np.asarray(joint_v, dtype=np.float64)
    beta_0 = float(np.clip(np.sum(a_arr) / np.sum(b_arr), 0.1, 1.0))
    log_sd = max(0.15, float(np.std(np.log(np.clip(a_arr / b_arr, 0.05, 2.0)))))
    return beta_0, log_sd


def isomer_posteriors(
    ll_scores: np.ndarray,
    isomer_sites: list[list[int]],
    beta: float = 1.0,
) -> tuple[np.ndarray, dict[int, float]]:
    """Compute overflow-safe isomer posterior P(c | X) and per-site marginal localization probability."""
    ll = np.asarray(ll_scores, dtype=np.float64)
    if ll.size == 0:
        return np.array([], dtype=np.float64), {}
    scaled = beta * ll
    log_z = float(logsumexp(scaled))
    post = np.exp(scaled - log_z)
    site_prob: dict[int, float] = {}
    for p, sites in zip(post.tolist(), isomer_sites):
        for s in sites:
            site_prob[int(s)] = site_prob.get(int(s), 0.0) + float(p)
    return post, site_prob


def calibrate_inverse_temperature_from_pala(
    isomer_records: list[dict[str, Any]],
) -> float:
    """Calibrate scalar inverse-temperature beta > 0 strictly from impossible pAla decoy sites.

    Minimizes the regularized tie-invariant marginal negative log-likelihood of placing the true modification
    on a chemically valid S/T/Y isomer rather than a decoy pAla isomer:
        L(beta) = -sum_i [logsumexp_{c not in A_i}(beta * ll_ic) - logsumexp_c(beta * ll_ic)]
                  + (log(beta) - log(beta_0))^2 / (2 * tau^2)
    Strictly invariant to exact score ties (constant in beta on tied isomers) and smoothly bounded
    by a weak log-normal prior when few or zero pAla wins occur in a small run.
    """
    if not isomer_records:
        return _BETA_FALLBACK_CENTER
    beta_0, log_sd = estimate_godambe_beta_prior(isomer_records)
    valid: list[tuple[np.ndarray, np.ndarray]] = []
    for r in isomer_records:
        am = np.asarray(r.get("is_ala_isomer", []), dtype=bool)
        if am.size >= 2 and bool(am.any()) and bool((~am).any()):
            ll = np.asarray(r["ll"], dtype=np.float64)
            if ll.size == am.size and np.all(np.isfinite(ll)):
                valid.append((ll, am))
    if not valid:
        return beta_0

    log_b0 = math.log(beta_0)
    inv_2tau2 = 0.5 / (log_sd * log_sd)

    def calib_loss(log_beta: float) -> float:
        beta = math.exp(log_beta)
        nll = 0.0
        for ll, am in valid:
            sc = beta * ll
            nll -= float(logsumexp(sc[~am]) - logsumexp(sc))
        diff = log_beta - log_b0
        return float(nll + inv_2tau2 * diff * diff)

    res = minimize_scalar(calib_loss, bounds=(math.log(0.02), math.log(1.0)), method="bounded")
    return float(math.exp(res.x)) if res.success else beta_0


def compute_global_flr(site_probs: np.ndarray) -> np.ndarray:
    """Cumulative mean local FLR = (1/k) * sum_{i<=k} (1 - p_i) sorted descending by p_i."""
    p = np.clip(np.asarray(site_probs, dtype=np.float64), 0.0, 1.0)
    n = p.size
    if n == 0:
        return np.array([], dtype=np.float64)
    ord_idx = np.argsort(-p, kind="mergesort")
    lflr = 1.0 - p[ord_idx]
    gflr_ord = np.cumsum(lflr) / np.arange(1, n + 1, dtype=np.float64)
    gflr_ord = np.minimum(1.0, np.minimum.accumulate(gflr_ord[::-1])[::-1])
    out = np.empty(n, dtype=np.float64)
    out[ord_idx] = gflr_ord
    return out


def fit_phospho_frag_model(
    ext: Any,
    run: Any,
    anchors: list[dict[str, Any]],
    frag_tol_ppm: float,
    frag_tol_da: float,
    frag_shift_ppm: float,
    frag_shift_da: float,
    static_carbam_c: bool = True,
) -> Any:
    """Conditional-on-active-slot fragmentation model of one run, fitted strictly from non-site-determining
    fragments of confident target anchors (sorted deterministically for exact thread and database-order invariance)."""
    if not anchors:
        return ext.PtmFragModel()
    anchors_sorted = sorted(
        anchors,
        key=lambda r: (str(r.get("run_id", "")), int(r["spec_idx"]), str(r["sequence"])),
    )
    return ext.estimate_ptm_frag_model(
        run,
        [int(r["spec_idx"]) for r in anchors_sorted],
        [str(r["sequence"]) for r in anchors_sorted],
        [int(r.get("charge", 2)) for r in anchors_sorted],
        [int(r.get("k_phospho", 1)) for r in anchors_sorted],
        [[int(x) for x in r.get("fixed_var_pos", [])] for r in anchors_sorted],
        [[float(x) for x in r.get("fixed_var_mass", [])] for r in anchors_sorted],
        79.96633089,
        float(frag_tol_ppm),
        float(frag_tol_da),
        float(frag_shift_ppm),
        float(frag_shift_da),
        bool(static_carbam_c),
    )


def score_phospho_psms_raw(
    ext: Any,
    run: Any,
    psms: list[dict[str, Any]],
    frag_tol_ppm: float,
    frag_tol_da: float,
    frag_shift_ppm: float,
    frag_shift_da: float,
    include_pala_decoy: bool = False,
    static_carbam_c: bool = True,
    model_psms: list[dict[str, Any]] | None = None,
    frag_model: Any | None = None,
) -> list[dict[str, Any]]:
    """Score positional isomer log-Bayes-factors for one run without retaining spectrum arrays.

    Uses `frag_model` when given, otherwise fits one from `model_psms` (default: all targets of `psms`)."""
    if not psms:
        return []
    if frag_model is None:
        frag_model = fit_phospho_frag_model(
            ext, run, model_psms if model_psms is not None else [r for r in psms if r.get("is_target", True)],
            frag_tol_ppm, frag_tol_da, frag_shift_ppm, frag_shift_da, static_carbam_c,
        )

    raw_records: list[dict[str, Any]] = []
    for row in psms:
        seq = str(row["sequence"])
        k = int(row.get("k_phospho", 1))
        if k <= 0:
            continue
        sites = [i for i, c in enumerate(seq) if c in ("S", "T", "Y") or (include_pala_decoy and c == "A")]
        if len(sites) < k:
            continue
        scores = ext.score_ptm_isomers_bayes(
            run,
            int(row["spec_idx"]),
            seq,
            sites,
            k,
            79.96633089,
            True,
            int(row.get("charge", 2)),
            float(frag_tol_ppm),
            float(frag_tol_da),
            float(frag_shift_ppm),
            float(frag_shift_da),
            bool(static_carbam_c),
            [int(x) for x in row.get("fixed_var_pos", [])],
            [float(x) for x in row.get("fixed_var_mass", [])],
            frag_model,
        )
        if not scores:
            continue
        ll = np.array([float(s["ll_site_det"]) for s in scores], dtype=np.float64)
        isomer_sites = [[int(x) for x in s["sites"]] for s in scores]
        is_ala = [any(seq[x] == "A" for x in st) for st in isomer_sites]
        rec: dict[str, Any] = {
            "row": dict(row),
            "scores": scores,
            "ll": ll,
            "isomer_sites": isomer_sites,
            "is_ala_isomer": is_ala,
        }
        if bool(row.get("is_target", True)):
            g_obs = _extract_non_site_det_cuts(
                run, row, float(frag_tol_ppm), float(frag_tol_da),
                float(frag_shift_ppm), float(frag_shift_da), bool(static_carbam_c),
            )
            if g_obs is not None:
                rec["_godambe_cuts"] = g_obs[0]
                rec["_godambe_pbg"] = g_obs[1]
        raw_records.append(rec)
    return raw_records


def finalize_phospho_localization(
    raw_records: list[dict[str, Any]],
    fdr: float = 0.01,
    flr: float = 0.01,
) -> tuple[list[dict[str, Any]], float]:
    """Calibrate beta strictly on confident target PSMs and compute non-diluted global FLR."""
    if not raw_records:
        return [], 1.0

    # Deterministic order guarantees identical floating-point summation across threads and DB orders
    ordered = sorted(
        raw_records,
        key=lambda rec: (
            str(rec["row"].get("run_id", "")),
            int(rec["row"].get("spec_idx", 0)),
            str(rec["row"].get("sequence", "")),
            int(rec["row"].get("decoy_rank", 0)),
        ),
    )

    q_cal = max(1e-6, float(fdr))
    cal_pool = [
        r for r in ordered
        if bool(r["row"].get("is_target", True)) and float(r["row"].get("spectrum_q", 0.0)) <= q_cal
    ]
    if len(cal_pool) < 20:
        cal_pool = [
            r for r in ordered
            if bool(r["row"].get("is_target", True)) and float(r["row"].get("spectrum_q", 0.0)) <= max(q_cal, 0.05)
        ]
    if len(cal_pool) < 10:
        cal_pool = [r for r in ordered if bool(r["row"].get("is_target", True))]

    beta = calibrate_inverse_temperature_from_pala(cal_pool)
    out: list[dict[str, Any]] = []
    q_eval = max(q_cal, 0.05)
    ambig_idx: list[int] = []
    ambig_probs: list[float] = []

    for rec in ordered:
        post, site_prob = isomer_posteriors(rec["ll"], rec["isomer_sites"], beta=beta)
        best_i = int(np.argmax(post))
        best_sites_0 = rec["isomer_sites"][best_i]
        best_sites_1 = [s + 1 for s in best_sites_0]
        seq = str(rec["row"]["sequence"])
        best_p = float(post[best_i])
        second_p = float(np.sort(post)[-2]) if post.size >= 2 else 0.0
        ll_s = np.sort(rec["ll"])
        delta_ll = float(ll_s[-1] - ll_s[-2]) if ll_s.size >= 2 else float(ll_s[-1])
        is_pala = any(seq[s] == "A" for s in best_sites_0)
        is_tgt = bool(rec["row"].get("is_target", True))
        spec_q = float(rec["row"].get("spectrum_q", 0.0))
        entry = dict(rec["row"])
        entry.update({
            "localized_sites_1based": best_sites_1,
            "localized_residues": "".join(seq[s] for s in best_sites_0),
            "site_prob": best_p,
            "min_residue_prob": float(min(site_prob[s] for s in best_sites_0)),
            "delta_ll": delta_ll,
            "delta_prob": best_p - second_p,
            "n_isomers": int(post.size),
            "n_det_matched": int(rec["scores"][best_i]["n_det_matched"]),
            "n_det_total": int(rec["scores"][best_i]["n_det_total"]),
            "is_pala_decoy": bool(is_pala),
            "lflr": 1.0 - best_p,
            "beta": float(beta),
            "global_flr": 1.0,
            "passes_flr": False,
        })
        if is_tgt and (not is_pala) and spec_q <= q_eval:
            if post.size == 1:
                entry["global_flr"] = float(spec_q)
            else:
                ambig_idx.append(len(out))
                ambig_probs.append(best_p)
        out.append(entry)

    if ambig_idx:
        gflr = compute_global_flr(np.asarray(ambig_probs, dtype=np.float64))
        for idx, g in zip(ambig_idx, gflr.tolist()):
            # Floor: a localized site cannot have lower error than its parent PSM q-value
            out[idx]["global_flr"] = float(max(g, float(out[idx].get("spectrum_q", 0.0))))
    for row in out:
        row["passes_flr"] = bool(row.get("is_target", False) and (not row.get("is_pala_decoy", False)) and float(row["global_flr"]) <= flr)
    return out, float(beta)


def has_phospho_mod(mod_seq: str) -> bool:
    """Fast check for phosphorylation annotations in a modified peptide string."""
    if "[" not in mod_seq and "(" not in mod_seq:
        return False
    low = mod_seq.lower()
    return ("phospho" in low) or ("unimod:21" in low) or ("79.96" in low) or ("79.97" in low)


def parse_mod_seq_phospho(mod_seq: str) -> tuple[str, int, list[int], list[float], bool]:
    """Parse a bracket/parenthesis-annotated peptide into (seq, k_phospho, fixed_pos, fixed_mass, has_carbam)."""
    s = mod_seq.strip().replace("_", "")
    chars: list[str] = []
    k_phos = 0
    fpos: list[int] = []
    fmass: list[float] = []
    has_carbam = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in ("[", "("):
            close = "]" if ch == "[" else ")"
            j = s.find(close, i + 1)
            if j < 0:
                break
            tok = s[i + 1 : j].strip()
            low = tok.lower()
            pos = max(0, len(chars) - 1)
            if "phospho" in low or low == "unimod:21":
                k_phos += 1
            elif "carbamidomethyl" in low or low == "unimod:4":
                has_carbam = True
            elif "oxidation" in low or low == "unimod:35":
                fpos.append(pos)
                fmass.append(15.99491461957)
            elif "acetyl" in low or low == "unimod:1":
                fpos.append(pos)
                fmass.append(42.0105646837)
            elif "deamidated" in low or low == "unimod:7":
                fpos.append(pos)
                fmass.append(0.98401558)
            else:
                try:
                    mv = float(tok)
                except ValueError:
                    mv = 0.0
                if abs(mv - 79.96633089) <= 0.02:
                    k_phos += 1
                elif abs(mv - 57.02146372057) <= 0.02 and chars and chars[-1] == "C":
                    has_carbam = True
                elif math.isfinite(mv) and mv != 0.0:
                    fpos.append(pos)
                    fmass.append(mv)
            i = j + 1
        elif ch.isalpha():
            chars.append(ch.upper())
            i += 1
        else:
            i += 1
    return "".join(chars), k_phos, fpos, fmass, has_carbam
