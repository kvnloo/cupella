"""Self-calibrating mass-spectrometry run geometry (zero tuning knobs)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import isotonic_regression


def robust_mad(x: np.ndarray, floor: float = 1e-6) -> float:
    """Normal-consistent MAD (1.4826 * median(|x - median(x)|))."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return floor
    med = float(np.median(x))
    mad = 1.4826 * float(np.median(np.abs(x - med)))
    return max(floor, mad)


def detect_acquisition_mode(meta: dict[str, Any]) -> str:
    """Detect DIA vs DDA purely from repeated isolation-window tiling in MS2 scans."""
    ms_level = np.asarray(meta["ms_level"])
    ms2 = ms_level == 2
    n_ms2 = int(ms2.sum())
    if n_ms2 < 6:
        return "dda"
    lo = np.asarray(meta["iso_lower"])[ms2]
    hi = np.asarray(meta["iso_upper"])[ms2]
    widths = hi - lo
    valid = (lo > 0.0) & (widths > 0.0)
    if int(valid.sum()) < max(4, int(0.5 * n_ms2)):
        return "dda"
    med_w = float(np.median(widths[valid]))
    # Quantize window (lo, hi) to 0.1 Da bins and inspect reuse factor
    keys = np.round(lo[valid] * 10.0).astype(np.int64) * 100000 + np.round(hi[valid] * 10.0).astype(np.int64)
    uniq, counts = np.unique(keys, return_counts=True)
    reuse = float(np.median(counts)) if counts.size > 0 else 1.0
    # DIA repeats a finite grid of isolation windows (typically width >= 4 Da, or narrow-window reuse >= 5)
    if (med_w >= 4.0 and reuse >= 3.0 and uniq.size <= max(200, n_ms2 // 3)) or (reuse >= 10.0 and uniq.size <= 150):
        return "dia"
    return "dda"


def detect_ms2_resolution(run: Any, meta: dict[str, Any]) -> tuple[bool, float]:
    """Detect high-resolution (FTMS/TOF) vs low-resolution (ion-trap) MS2 from empirical peak spacing.

    Returns (is_high_res, median_nearest_spacing_da).
    """
    ms_level = np.asarray(meta["ms_level"])
    ms2_idx = np.flatnonzero(ms_level == 2)
    if ms2_idx.size == 0:
        return True, 0.01
    # Sample up to 64 evenly spaced MS2 scans deterministically
    _k64 = min(64, int(ms2_idx.size))
    if ms2_idx.size <= _k64:
        chosen = ms2_idx
    else:
        _kk = np.arange(_k64, dtype=np.int64)
        _lo = (_kk * int(ms2_idx.size)) // _k64
        _hi = ((_kk + 1) * int(ms2_idx.size)) // _k64
        _uu = (_kk.astype(np.float64) * 0.6180339887498949) % 1.0
        chosen = ms2_idx[_lo + np.floor(_uu * (_hi - _lo).astype(np.float64)).astype(np.int64)]
    small_diffs = []
    min_diffs = []
    for sidx in chosen:
        mz, _ = run.spectrum_peaks(int(sidx))
        if mz.size < 20:
            continue
        d = np.diff(mz)
        d = d[d > 0.0]
        if d.size == 0:
            continue
        # 10th percentile of inter-peak spacing: ITMS centroid spacing is >= ~0.25 Da, FTMS/TOF is <= ~0.05 Da
        min_diffs.append(float(np.percentile(d, 5)))
        frac_sub = float(np.mean(d < 0.15))
        small_diffs.append(frac_sub)
    if not min_diffs:
        return True, 0.01
    med_p5 = float(np.median(min_diffs))
    med_sub = float(np.median(small_diffs))
    # Ion-trap centroided spectra rarely resolve peaks closer than 0.15 Da (< 2%) and p5 > 0.25 Da
    is_high_res = (med_p5 < 0.20) or (med_sub >= 0.02)
    return is_high_res, med_p5


@dataclass(frozen=True)
class MassCalibration:
    is_high_res_ms2: bool
    ms2_p5_spacing_da: float
    pre_shift_ppm: float
    pre_sigma_ppm: float
    pre_tol_ppm: float
    frag_shift_ppm: float
    frag_sigma_ppm: float
    frag_tol_ppm: float
    frag_shift_da: float
    frag_sigma_da: float
    frag_tol_da: float
    n_anchors: int
    iso_log_prior: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


def calibrate_dda_mass(
    pass1_hits: dict[str, np.ndarray],
    is_high_res_ms2: bool,
    ms2_p5_spacing_da: float,
) -> MassCalibration:
    """Fit robust systematic shift and MAD scale from confident Pass-1 target excess anchors."""
    rank0 = pass1_hits["rank"] == 0
    if int(rank0.sum()) < 20:
        return _default_mass_cal(is_high_res_ms2, ms2_p5_spacing_da)

    is_tgt = pass1_hits["decoy_rank"][rank0] == 0
    scores = pass1_hits["comb_score"][rank0] if "comb_score" in pass1_hits else (pass1_hits["hyperscore"][rank0] + 0.5 * pass1_hits["poisson_ll"][rank0])
    dec_scores = scores[~is_tgt]
    if dec_scores.size >= 10:
        # Take targets above the 99th percentile of decoy scores (strictly empirical, zero tuned cutoff)
        thr = float(np.percentile(dec_scores, 99.0))
        anch_mask = is_tgt & (scores >= thr)
        if int(anch_mask.sum()) < 30:
            thr = float(np.percentile(dec_scores, 95.0))
            anch_mask = is_tgt & (scores >= thr)
    else:
        anch_mask = is_tgt

    n_anch = int(anch_mask.sum())
    if n_anch < 15:
        return _default_mass_cal(is_high_res_ms2, ms2_p5_spacing_da)

    pre_ppm = pass1_hits["pre_ppm"][rank0][anch_mask]
    iso0 = pass1_hits["isotope_err"][rank0][anch_mask] == 0
    if int(iso0.sum()) >= 15:
        pre_ppm = pre_ppm[iso0]
    pre_shift = float(np.median(pre_ppm))
    pre_sig = robust_mad(pre_ppm - pre_shift, floor=0.5)
    pre_tol = float(np.clip(6.0 * pre_sig, 4.0, 40.0))
    # Empirical Laplace-smoothed isotope-error log-prior for iso in {-1, 0, +1, +2} relative to iso=0
    iso_anch = pass1_hits["isotope_err"][rank0][anch_mask]
    iso_cnts = np.array([float(np.sum(iso_anch == k)) for k in (-1, 0, 1, 2)], dtype=np.float64)
    p0 = (iso_cnts[1] + 0.5) / (float(n_anch) + 2.0)
    iso_lp = tuple(
        float(np.clip(np.log(((iso_cnts[i] + 0.5) / (float(n_anch) + 2.0)) / max(1e-9, p0)), -6.0, 2.0))
        for i in range(4)
    )

    if is_high_res_ms2:
        f_ppm = pass1_hits["frag_med_ppm"][rank0][anch_mask]
        f_ppm = f_ppm[np.isfinite(f_ppm) & (f_ppm != 0.0)]
        if f_ppm.size >= 15:
            f_shift_ppm = float(np.median(f_ppm))
            f_indiv = pass1_hits.get('frag_mad_ppm', np.array([]))
            if len(f_indiv) > 0:
                fi = f_indiv[rank0][anch_mask]
                fi = fi[np.isfinite(fi) & (fi > 0.0)]
                f_sig_ppm = max(1.5, float(np.median(fi))) if fi.size >= 15 else robust_mad(f_ppm - f_shift_ppm, floor=1.5)
            else:
                f_sig_ppm = robust_mad(f_ppm - f_shift_ppm, floor=1.5)
            f_tol_ppm = float(np.clip(4.5 * f_sig_ppm, 10.0, 45.0))
        else:
            f_shift_ppm, f_sig_ppm, f_tol_ppm = 0.0, 5.0, 20.0
        return MassCalibration(
            is_high_res_ms2=True,
            ms2_p5_spacing_da=ms2_p5_spacing_da,
            pre_shift_ppm=pre_shift,
            pre_sigma_ppm=pre_sig,
            pre_tol_ppm=pre_tol,
            frag_shift_ppm=f_shift_ppm,
            frag_sigma_ppm=f_sig_ppm,
            frag_tol_ppm=f_tol_ppm,
            frag_shift_da=0.0,
            frag_sigma_da=0.0,
            frag_tol_da=0.0015,
            n_anchors=n_anch,
            iso_log_prior=iso_lp,
        )
    else:
        f_da = pass1_hits["frag_med_da"][rank0][anch_mask]
        f_da = f_da[np.isfinite(f_da) & (f_da != 0.0)]
        if f_da.size >= 15:
            f_shift_da = float(np.median(f_da))
            f_indiv = pass1_hits.get('frag_mad_da', np.array([]))
            if len(f_indiv) > 0:
                fi = f_indiv[rank0][anch_mask]
                fi = fi[np.isfinite(fi) & (fi > 0.0)]
                f_sig_da = max(0.08, float(np.median(fi))) if fi.size >= 15 else robust_mad(f_da - f_shift_da, floor=0.08)
            else:
                f_sig_da = robust_mad(f_da - f_shift_da, floor=0.08)
            f_tol_da = float(np.clip(3.5 * f_sig_da, 0.30, 0.65))
        else:
            f_shift_da, f_sig_da, f_tol_da = 0.0, 0.12, 0.50
        return MassCalibration(
            is_high_res_ms2=False,
            ms2_p5_spacing_da=ms2_p5_spacing_da,
            pre_shift_ppm=pre_shift,
            pre_sigma_ppm=pre_sig,
            pre_tol_ppm=pre_tol,
            frag_shift_ppm=0.0,
            frag_sigma_ppm=0.0,
            frag_tol_ppm=0.0,
            frag_shift_da=f_shift_da,
            frag_sigma_da=f_sig_da,
            frag_tol_da=f_tol_da,
            n_anchors=n_anch,
            iso_log_prior=iso_lp,
        )


def _default_mass_cal(is_high_res_ms2: bool, spacing: float) -> MassCalibration:
    if is_high_res_ms2:
        return MassCalibration(True, spacing, 0.0, 5.0, 20.0, 0.0, 5.0, 20.0, 0.0, 0.0, 0.0015, 0)
    return MassCalibration(False, spacing, 0.0, 5.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.12, 0.50, 0)


@dataclass
class MonotoneRTModel:
    """Monotone isotonic RT alignment mapping library/predicted iRT -> observed RT (min)."""
    x_knots: np.ndarray
    y_knots: np.ndarray
    sigma_rt: float
    rt_min: float
    rt_max: float
    valid: bool

    def predict(self, irt: np.ndarray) -> np.ndarray:
        irt = np.asarray(irt, dtype=np.float64)
        if not self.valid or self.x_knots.size < 2:
            return np.full_like(irt, 0.5 * (self.rt_min + self.rt_max), dtype=np.float64)
        return np.interp(irt, self.x_knots, self.y_knots)


def fit_monotone_rt(
    irt: np.ndarray,
    rt_obs: np.ndarray,
    rt_min: float,
    rt_max: float,
    weights: np.ndarray | None = None,
) -> MonotoneRTModel:
    """Fit a robust monotone (PAVA) mapping from iRT -> observed RT with Huber-like 1-step outlier trim."""
    irt = np.asarray(irt, dtype=np.float64)
    rt_obs = np.asarray(rt_obs, dtype=np.float64)
    ok = np.isfinite(irt) & np.isfinite(rt_obs)
    if int(ok.sum()) < 20 or float(np.std(irt[ok])) < 1e-6:
        return MonotoneRTModel(np.array([0.0, 1.0]), np.array([rt_min, rt_max]), max(1.0, 0.5 * (rt_max - rt_min)), rt_min, rt_max, False)

    x = irt[ok]
    y = rt_obs[ok]
    w = np.ones_like(x) if weights is None else np.asarray(weights, dtype=np.float64)[ok]
    ord_idx = np.argsort(x, kind="mergesort")
    x, y, w = x[ord_idx], y[ord_idx], w[ord_idx]

    # Collapse duplicate x values deterministically
    ux, inv = np.unique(x, return_inverse=True)
    if ux.size < 10:
        return MonotoneRTModel(np.array([0.0, 1.0]), np.array([rt_min, rt_max]), max(1.0, 0.5 * (rt_max - rt_min)), rt_min, rt_max, False)
    uy = np.bincount(inv, weights=y * w) / np.maximum(1e-12, np.bincount(inv, weights=w))
    uw = np.bincount(inv, weights=w)

    res = isotonic_regression(uy, weights=uw, increasing=True)
    y_hat = np.interp(x, ux, res.x)
    resid = y - y_hat
    sig = robust_mad(resid, floor=0.1)

    # Check Spearman-like monotone correlation (must be genuinely informative)
    span = max(1e-6, rt_max - rt_min)
    if sig >= 0.45 * span:
        return MonotoneRTModel(ux, res.x, sig, rt_min, rt_max, False)
    return MonotoneRTModel(ux, res.x, sig, rt_min, rt_max, True)


_AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
_AA_LUT = np.full(128, -1, dtype=np.int8)
for _idx, _ch in enumerate(_AA_ORDER):
    _AA_LUT[ord(_ch)] = _idx
# Krokhin-like RP-C18 hydrophobicity scale aligned to _AA_ORDER
_RC_VEC = np.array(
    [0.8, -0.8, -0.5, 0.0, 10.5, -0.9, -1.3, 8.4, -1.9, 9.6,
     5.8, -1.2, 0.2, -0.9, -1.3, -0.8, 0.4, 5.0, 11.0, 4.0],
    dtype=np.float64,
)
_KD_VEC = np.array(
    [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
     1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3],
    dtype=np.float64,
)


_HYDRO_CLASS = np.zeros(20, dtype=np.int8)
for _i, _c in enumerate(_AA_ORDER):
    if _c in "VLIM":
        _HYDRO_CLASS[_i] = 0
    elif _c in "FWY":
        _HYDRO_CLASS[_i] = 1
    elif _c in "AGPST":
        _HYDRO_CLASS[_i] = 2
    elif _c in "NQC":
        _HYDRO_CLASS[_i] = 3
    elif _c in "DE":
        _HYDRO_CLASS[_i] = 4
    else:
        _HYDRO_CLASS[_i] = 5


def _featurize_peptides_rt(
    sequences: list[str],
    n_ox_m: np.ndarray,
    n_phospho: np.ndarray,
    charge: np.ndarray,
    irts: np.ndarray,
) -> np.ndarray:
    """Build sequence-composition, length-scaled, terminal, and amphipathic RT features."""
    n = len(sequences)
    # 20 cnt + 20 cnt/sqrt(L) + 20 cnt/log(L+2) + 20 frac + 20*6 terminal + 5 pos_rc + 36 class-dipep + 20 global = 261
    X = np.zeros((n, 261), dtype=np.float64)
    for i, s in enumerate(sequences):
        L = len(s)
        if L == 0:
            continue
        arr = _AA_LUT[np.frombuffer(s.encode("ascii", errors="ignore"), dtype=np.uint8)]
        arr = arr[arr >= 0]
        m = arr.size
        if m == 0:
            continue
        cnt = np.bincount(arr, minlength=20).astype(np.float64)
        inv_L = 1.0 / m
        inv_sq = 1.0 / np.sqrt(m)
        inv_lg = 1.0 / np.log(m + 2.0)
        X[i, 0:20] = cnt
        X[i, 20:40] = cnt * inv_sq
        X[i, 40:60] = cnt * inv_lg
        X[i, 60:80] = cnt * inv_L
        X[i, 80 + int(arr[0])] = 1.0
        X[i, 100 + int(arr[min(1, m - 1)])] = 1.0
        X[i, 120 + int(arr[min(2, m - 1)])] = 1.0
        X[i, 140 + int(arr[max(0, m - 3)])] = 1.0
        X[i, 160 + int(arr[max(0, m - 2)])] = 1.0
        X[i, 180 + int(arr[-1])] = 1.0
        rc = _RC_VEC[arr]
        kd = _KD_VEC[arr]
        for b in range(5):
            j0 = (b * m) // 5
            j1 = max(j0 + 1, ((b + 1) * m) // 5)
            X[i, 200 + b] = float(np.sum(rc[j0:j1]))
        if m >= 2:
            ca = _HYDRO_CLASS[arr]
            dp = ca[:-1].astype(np.int32) * 6 + ca[1:].astype(np.int32)
            X[i, 205:241] = np.bincount(dp, minlength=36).astype(np.float64)
            adj_rc = float(np.dot(rc[:-1], rc[1:]))
        else:
            adj_rc = 0.0
        ang = np.arange(m, dtype=np.float64) * (100.0 * np.pi / 180.0)
        hm_a = float(np.hypot(np.dot(rc, np.cos(ang)), np.dot(rc, np.sin(ang))))
        hm_b = float(abs(np.dot(rc, np.where((np.arange(m) & 1) == 0, 1.0, -1.0))))
        s_rc = float(np.sum(rc))
        X[i, 241] = float(m)
        X[i, 242] = float(np.log(m))
        X[i, 243] = float(np.sqrt(m))
        X[i, 244] = inv_L
        X[i, 245] = s_rc
        X[i, 246] = float(np.sum(kd))
        X[i, 247] = s_rc * inv_sq
        X[i, 248] = s_rc * inv_lg
        X[i, 249] = float(np.log1p(max(0.0, s_rc)))
        X[i, 250] = float(np.sum(rc[rc > 0.0]))
        X[i, 251] = float(np.sum(rc[rc < 0.0]))
        X[i, 252] = hm_a
        X[i, 253] = hm_a * inv_sq
        X[i, 254] = hm_b
        X[i, 255] = adj_rc
        X[i, 256] = adj_rc * inv_L
    X[:, 257] = irts
    X[:, 258] = n_ox_m.astype(np.float64)
    X[:, 259] = n_phospho.astype(np.float64)
    X[:, 260] = charge.astype(np.float64)
    return X


def _fit_ridge_gcv(Z: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Closed-form GCV-selected ridge regression on standardized Z and centered y."""
    n, _ = Z.shape
    if weights is not None:
        sw = np.sqrt(np.maximum(0.0, weights))
        Zw = Z * sw[:, None]
        yw = y * sw
    else:
        Zw = Z
        yw = y
    # Fast closed-form GCV via p x p symmetric eigendecomposition (p << n)
    G = Zw.T @ Zw
    evals, evecs = np.linalg.eigh(G)
    s2 = np.maximum(0.0, evals)
    Vty = evecs.T @ (Zw.T @ yw)
    y_norm2 = float(np.dot(yw, yw))
    # ||U^T y||^2 = sum (V^T Z^T y)^2 / s^2 over positive eigenvalues
    pos = s2 > 1e-12
    proj2 = np.zeros_like(s2)
    proj2[pos] = (Vty[pos] ** 2) / s2[pos]
    u_norm2 = float(np.sum(proj2))
    best_lam = 100.0
    best_gcv = np.inf
    n_eff = float(np.sum(weights)) if weights is not None else float(n)
    for lam in (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0):
        shrink = lam / (s2 + lam)
        rss = max(0.0, y_norm2 - u_norm2) + float(np.sum((shrink * shrink) * proj2))
        df = float(np.sum(s2 / (s2 + lam)))
        denom = max(1e-3, 1.0 - df / max(1.0, n_eff))
        gcv = rss / (denom * denom)
        if gcv < best_gcv:
            best_gcv = gcv
            best_lam = lam
    return evecs @ (Vty / (s2 + best_lam))


def fit_oof_ridge_rt(
    sequences: list[str],
    rts: np.ndarray,
    irts: np.ndarray,
    n_ox_m: np.ndarray,
    n_phospho: np.ndarray,
    charge: np.ndarray,
    folds: np.ndarray,
    anchor_mask: np.ndarray,
    rt_min: float,
    rt_max: float,
    n_folds: int = 3,
    seq_features: np.ndarray | None = None,
    per_fold_anchors: list[np.ndarray] | None = None,
    seq_inv: np.ndarray | None = None,
) -> tuple[np.ndarray, float, bool]:
    """Strictly out-of-fold ridge RT predictor with GCV regularization, Huber weights, and PAVA gradient curve.

    Every row in fold `f` (both target and all m paired decoys sharing `pair_id`) is evaluated using
    the model trained strictly on anchors from folds != `f`. Falls back cleanly to out-of-fold
    monotone isotonic iRT alignment when a fold has fewer than 180 unique anchors.
    Returns (rt_pred, median_oof_sigma_min, valid).
    """
    n = len(sequences)
    rts = np.asarray(rts, dtype=np.float64)
    irts = np.asarray(irts, dtype=np.float64)
    rt_pred = np.full(n, 0.5 * (rt_min + rt_max), dtype=np.float64)
    span = max(1e-6, rt_max - rt_min)
    if n == 0 or int(anchor_mask.sum()) < 20:
        return rt_pred, max(1.0, 0.5 * span), False

    X_all = None
    oof_sigmas = []
    valid_any = False

    for f in range(n_folds):
        val_m = folds == f
        if not val_m.any():
            continue
        am_f = per_fold_anchors[f] if per_fold_anchors is not None else anchor_mask
        tr_anch = np.flatnonzero(am_f & (~val_m) & np.isfinite(rts))
        if tr_anch.size < 15:
            mod = fit_monotone_rt(irts[anchor_mask], rts[anchor_mask], rt_min, rt_max)
            rt_pred[val_m] = mod.predict(irts[val_m])
            oof_sigmas.append(mod.sigma_rt)
            valid_any = valid_any or mod.valid
            continue

        # Deduplicate training anchors by (sequence, n_ox_m, n_phospho, charge) using median RT
        groups: dict[tuple[str, int, int, int], list[int]] = {}
        ox_l = n_ox_m
        ph_l = n_phospho
        ch_l = charge
        for idx in tr_anch.tolist():
            key = (sequences[idx], int(ox_l[idx]), int(ph_l[idx]), int(ch_l[idx]))
            groups.setdefault(key, []).append(idx)
        n_uniq = len(groups)

        def _fast_group_medians() -> tuple[np.ndarray, np.ndarray]:
            ri_a = np.empty(n_uniq, dtype=np.int64)
            rr_a = np.empty(n_uniq, dtype=np.float64)
            for gi, vs in enumerate(groups.values()):
                ri_a[gi] = vs[0]
                lv = len(vs)
                if lv == 1:
                    rr_a[gi] = rts[vs[0]]
                elif lv == 2:
                    rr_a[gi] = 0.5 * (rts[vs[0]] + rts[vs[1]])
                else:
                    rr_a[gi] = float(np.median(rts[vs]))
            return ri_a, rr_a

        if n_uniq < 180:
            rep_idx, rep_rt = _fast_group_medians()
            mod = fit_monotone_rt(irts[rep_idx], rep_rt, rt_min, rt_max)
            rt_pred[val_m] = mod.predict(irts[val_m])
            oof_sigmas.append(mod.sigma_rt)
            valid_any = valid_any or mod.valid
            continue

        rep_idx, rep_rt = _fast_group_medians()
        if seq_features is not None:
            d_seq = int(seq_features.shape[1])
            X_tr = np.empty((n_uniq, d_seq + 4), dtype=np.float64)
            X_tr[:, :d_seq] = seq_features[seq_inv[rep_idx]] if seq_inv is not None else seq_features[rep_idx]
            X_tr[:, d_seq] = irts[rep_idx]
            X_tr[:, d_seq + 1] = n_ox_m[rep_idx]
            X_tr[:, d_seq + 2] = n_phospho[rep_idx]
            X_tr[:, d_seq + 3] = charge[rep_idx]
        else:
            if X_all is None:
                X_all = _featurize_peptides_rt(sequences, n_ox_m, n_phospho, charge, irts)
            X_tr = X_all[rep_idx]

        mu = np.mean(X_tr, axis=0)
        sd = np.std(X_tr, axis=0)
        active = sd > 1e-8
        if not active.any():
            continue
        Z_tr = (X_tr[:, active] - mu[active]) / sd[active]
        y_mu = float(np.median(rep_rt))
        yc = rep_rt - y_mu

        # Pass 1 ridge + 1-step Huber IRLS reweighting to resist false-positive anchors
        w1 = _fit_ridge_gcv(Z_tr, yc)
        res1 = yc - (Z_tr @ w1)
        sig1 = robust_mad(res1, floor=0.25)
        delta = 2.5 * sig1
        huber_w = np.where(np.abs(res1) <= delta, 1.0, delta / np.maximum(1e-9, np.abs(res1)))
        w2 = _fit_ridge_gcv(Z_tr, yc, weights=huber_w)

        yt_hat = y_mu + (Z_tr @ w2)
        # Fold standardization into w_full/bias_eff to score validation rows with zero full-matrix copy
        w_full = np.zeros(X_tr.shape[1], dtype=np.float64)
        w_full[active] = w2 / sd[active]
        bias_eff = y_mu - float(np.dot(mu[active], w_full[active]))
        if seq_features is not None:
            d_seq = int(seq_features.shape[1])
            seq_scores_all = seq_features @ w_full[:d_seq]
            seq_val = seq_scores_all[seq_inv[val_m]] if seq_inv is not None else seq_scores_all[val_m]
            yv_hat = (
                bias_eff
                + seq_val
                + irts[val_m] * w_full[d_seq]
                + n_ox_m[val_m] * w_full[d_seq + 1]
                + n_phospho[val_m] * w_full[d_seq + 2]
                + charge[val_m] * w_full[d_seq + 3]
            )
        else:
            yv_hat = bias_eff + (X_all[val_m] @ w_full)
        # Monotone isotonic post-calibration captures nonlinear LC gradient ramps strictly inside training fold
        pava = fit_monotone_rt(yt_hat, rep_rt, rt_min, rt_max, weights=huber_w)
        if pava.valid:
            rt_pred[val_m] = pava.predict(yv_hat)
        else:
            rt_pred[val_m] = yv_hat
        oof_sigmas.append(pava.sigma_rt)
        valid_any = True

    if not valid_any or not oof_sigmas:
        return rt_pred, max(1.0, 0.5 * span), False
    anch_res = rts[anchor_mask] - rt_pred[anchor_mask]
    sig_oof = robust_mad(anch_res, floor=0.1) if anch_res.size >= 20 else float(np.median(oof_sigmas))
    if sig_oof >= 0.45 * span:
        return rt_pred, sig_oof, False
    return rt_pred, sig_oof, True
