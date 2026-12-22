"""Entrapment-audited, group-CV rescoring and Multi-Knockoff+ hierarchical FDR."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import heapq
from typing import Any, Sequence

import numpy as np
from scipy.optimize import isotonic_regression, minimize
from scipy.special import expit, roots_jacobi


def multi_knockoff_qvalues(
    scores: np.ndarray,
    is_target: np.ndarray,
    pair_ids: np.ndarray,
    n_decoys_per_target: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact paired Multi-Knockoff+ competition (Barber-Candes / Gimenez-Zou).

    For each target-decoy group `pair_id` (1 target + m decoys), select the single highest-scoring
    member (dropping exact ties between target and top decoy to preserve strict exchangeability).
    Then compute the step-up finite-sample FDR-controlling q-values:
        FDR_hat(t) = (1 + D(t)) / (m * max(1, T(t)))
    Returns (q_values_for_all_rows, is_winner_mask). Non-winners receive q = 1.0.
    """
    n = len(scores)
    q_all = np.ones(n, dtype=np.float64)
    winner = np.zeros(n, dtype=bool)
    if n == 0 or n_decoys_per_target <= 0:
        return q_all, winner

    scores = np.asarray(scores, dtype=np.float64)
    is_target = np.asarray(is_target, dtype=bool)
    pair_ids = np.asarray(pair_ids, dtype=np.int64)

    # Fully vectorized best-target and best-decoy per pair_id (O(n log n), zero Python group loop!)
    upids, inv = np.unique(pair_ids, return_inverse=True)
    G = upids.size
    best_t_sc = np.full(G, -np.inf, dtype=np.float64)
    best_t_ix = np.full(G, -1, dtype=np.int64)
    best_d_sc = np.full(G, -np.inf, dtype=np.float64)
    best_d_ix = np.full(G, -1, dtype=np.int64)

    t_idx = np.flatnonzero(is_target)
    if t_idx.size > 0:
        # Sort by (inv, -score, index) so first occurrence per group is max score
        ot = t_idx[np.lexsort((t_idx, -scores[t_idx], inv[t_idx]))]
        gi = inv[ot]
        ft = np.concatenate(([True], gi[1:] != gi[:-1]))
        best_t_ix[gi[ft]] = ot[ft]
        best_t_sc[gi[ft]] = scores[ot[ft]]

    d_idx = np.flatnonzero(~is_target)
    if d_idx.size > 0:
        od = d_idx[np.lexsort((d_idx, -scores[d_idx], inv[d_idx]))]
        gi = inv[od]
        fd = np.concatenate(([True], gi[1:] != gi[:-1]))
        best_d_ix[gi[fd]] = od[fd]
        best_d_sc[gi[fd]] = scores[od[fd]]

    t_wins = best_t_sc > best_d_sc
    d_wins = best_d_sc > best_t_sc
    keep = t_wins | d_wins
    if not keep.any():
        return q_all, winner

    win_idx_a = np.where(t_wins[keep], best_t_ix[keep], best_d_ix[keep])
    win_score_a = np.where(t_wins[keep], best_t_sc[keep], best_d_sc[keep])
    win_is_t_a = t_wins[keep]
    win_pid_a = upids[keep]

    # Sort descending by winning score; tie-break decoys BEFORE targets (conservative!)
    ord_w = np.lexsort((win_pid_a, win_is_t_a.astype(np.int8), -win_score_a))
    t_cum = np.cumsum(win_is_t_a[ord_w], dtype=np.float64)
    d_cum = np.cumsum(~win_is_t_a[ord_w], dtype=np.float64)
    m = float(n_decoys_per_target)
    fdr = (1.0 + d_cum) / (m * np.maximum(1.0, t_cum))
    fdr = np.where(t_cum >= 1.0, fdr, 1.0)
    # Monotone step-up envelope from bottom to top
    q_ord = np.minimum(1.0, np.minimum.accumulate(fdr[::-1])[::-1])

    q_all[win_idx_a[ord_w]] = q_ord
    winner[win_idx_a] = True
    return q_all, winner


def _fit_l2_logistic(X: np.ndarray, y: np.ndarray, lam: float, w_init: np.ndarray | None = None) -> tuple[np.ndarray, float, bool]:
    """L2-regularized logistic regression (intercept unpenalized) via damped Newton-IRLS with L-BFGS-B fallback."""
    n, d = X.shape
    theta = np.zeros(d + 1, dtype=np.float64) if w_init is None else np.asarray(w_init, dtype=np.float64).copy()
    inv_n = 1.0 / max(1, n)
    reg = lam * inv_n

    if d <= 128 and n > 0:
        z = X @ theta[:d] + theta[d]
        cur_loss = float(np.mean(np.logaddexp(0.0, z) - y * z)) + 0.5 * reg * float(np.dot(theta[:d], theta[:d]))
        diag_d = np.arange(d)
        for _ in range(25):
            p = expit(z)
            diff = (p - y) * inv_n
            g = np.empty(d + 1, dtype=np.float64)
            g[:d] = X.T @ diff + reg * theta[:d]
            g[d] = float(np.sum(diff))
            if float(np.max(np.abs(g))) < 1e-9:
                return theta[:d], float(theta[d]), True
            wt = np.maximum(p * (1.0 - p), 1e-12) * inv_n
            Xw = X * np.sqrt(wt)[:, None]
            H = np.empty((d + 1, d + 1), dtype=np.float64)
            H[:d, :d] = Xw.T @ Xw
            H[diag_d, diag_d] += reg + 1e-12
            hb = X.T @ wt
            H[:d, d] = hb
            H[d, :d] = hb
            H[d, d] = float(np.sum(wt)) + 1e-12
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            if float(np.max(np.abs(step))) < 1e-11:
                return theta[:d], float(theta[d]), True
            slope = float(np.dot(g, step))
            if not np.isfinite(slope) or slope <= 0.0:
                break
            alpha = 1.0
            accepted = False
            for _ls in range(20):
                cand = theta - alpha * step
                cz = X @ cand[:d] + cand[d]
                cl = float(np.mean(np.logaddexp(0.0, cz) - y * cz)) + 0.5 * reg * float(np.dot(cand[:d], cand[:d]))
                if cl <= cur_loss - 1e-4 * alpha * slope:
                    theta, cur_loss, z = cand, cl, cz
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break

    def obj_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        w = th[:d]
        b = th[d]
        z_l = X @ w + b
        loss = np.mean(np.logaddexp(0.0, z_l) - y * z_l) + 0.5 * reg * float(np.dot(w, w))
        p_l = expit(z_l)
        diff_l = (p_l - y) * inv_n
        gw = X.T @ diff_l + reg * w
        gb = float(np.sum(diff_l))
        return float(loss), np.concatenate([gw, [gb]])

    res = minimize(obj_grad, theta, jac=True, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-9})
    return res.x[:d], float(res.x[d]), bool(res.success)


def sequence_cv_group_ids(sequences_il: Sequence[str]) -> np.ndarray:
    """Return order-independent uint64 BLAKE2b+SplitMix64 CV group IDs from canonical I/L sequences."""
    n = len(sequences_il)
    if n == 0:
        return np.empty(0, dtype=np.uint64)
    _b2 = hashlib.blake2b
    _ifb = int.from_bytes
    uniq_idx: dict[str, int] = {}
    uniq_raw: list[int] = []
    inv = np.empty(n, dtype=np.int64)
    for i, s in enumerate(sequences_il):
        idx = uniq_idx.get(s)
        if idx is None:
            idx = len(uniq_raw)
            uniq_idx[s] = idx
            uniq_raw.append(_ifb(_b2(s.encode("utf-8"), digest_size=8).digest(), "little"))
        inv[i] = idx
    u = np.array(uniq_raw, dtype=np.uint64)
    with np.errstate(over="ignore"):
        x = u + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return x[inv]


def assign_group_folds(group_ids: np.ndarray, n_folds: int = 3) -> np.ndarray:
    """Deterministic SplitMix-like fold assignment keeping target and all paired decoys in one fold."""
    g = np.asarray(group_ids)
    gu = g if g.dtype == np.uint64 else g.astype(np.int64).astype(np.uint64)
    with np.errstate(over="ignore"):
        h = (gu * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(32)
    return (h % np.uint64(n_folds)).astype(np.int32)


def group_cv_rescore(
    features: np.ndarray,
    base_score: np.ndarray,
    is_target: np.ndarray,
    group_ids: np.ndarray,
    n_decoys_per_target: int,
    n_folds: int = 3,
    n_iters: int = 1,
    cv_group_ids: np.ndarray | None = None,
    n_threads: int = 1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Semi-supervised group-CV L2-logistic rescoring with zero label/group leakage.

    - Splits strictly by `group_ids` (deterministic modular hash so target & paired decoys stay in the same fold!).
    - Chooses L2 penalty lambda via inner nested out-of-fold log-loss (NOT by maximizing target IDs at 1% FDR!).
    - Drops zero-variance features automatically so DDA and DIA share the exact same unified model.
    - When confident target excess is insufficient (< 30 positive anchors per fold), smoothly falls back to
      standardized `base_score` so tiny/null runs never overfit decoys!
    """
    n, d = features.shape
    diag: dict[str, Any] = {
        "n_rows": int(n),
        "n_features_raw": int(d),
        "n_features_active": 0,
        "used_rescoring": False,
        "converged": True,
        "selected_lambdas": [],
    }
    if n < 50 or d == 0:
        return base_score.astype(np.float64).copy(), diag

    X = np.asarray(features, dtype=np.float64)
    X = np.where(np.isfinite(X), X, 0.0)
    is_target = np.asarray(is_target, dtype=bool)
    base_score = np.asarray(base_score, dtype=np.float64)
    group_ids = np.asarray(group_ids, dtype=np.int64)
    cv_raw = np.asarray(group_ids if cv_group_ids is None else cv_group_ids)
    cv_gu = cv_raw if cv_raw.dtype == np.uint64 else cv_raw.astype(np.int64).astype(np.uint64)

    # Deterministic group fold assignment (target & all m paired decoys share one fold!)
    folds = assign_group_folds(cv_gu, n_folds=n_folds)

    out_scores = np.zeros(n, dtype=np.float64)
    lam_grid = (1.0, 10.0, 50.0, 200.0, 1000.0, 5000.0)
    all_conv = True
    ext_irls = None
    X_f32_all: np.ndarray | None = None
    if n >= 2000 and d <= 128:
        try:
            from . import _cupella_ext as ext_irls  # type: ignore
            X_f32_all = np.ascontiguousarray(X, dtype=np.float32)
        except Exception:
            ext_irls = None
    _empty_dyn = np.empty((0, 0), dtype=np.float32)

    def _fit_fast_idx(
        row_idx: np.ndarray,
        y_f: np.ndarray,
        mu_f: np.ndarray,
        inv_sd_f: np.ndarray,
        active_m: np.ndarray,
        lam_v: float,
        w_i: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, bool]:
        df = int(active_m.sum())
        if ext_irls is not None and X_f32_all is not None and row_idx.size >= 1000:
            th0 = np.empty(0, dtype=np.float64)
            if w_i is not None and w_i.size == df + 1:
                th0 = np.zeros(d + 1, dtype=np.float64)
                th0[:d][active_m] = w_i[:df]
                th0[d] = w_i[df]
            th, ok, _ = ext_irls.fit_l2_logistic_irls_indexed(
                X_f32_all, _empty_dyn,
                np.ascontiguousarray(row_idx, dtype=np.int32),
                np.ascontiguousarray(y_f, dtype=np.float32),
                mu_f, inv_sd_f, float(lam_v), th0, 25, int(max(1, n_threads)), 1.0,
            )
            if ok:
                th_a = np.asarray(th, dtype=np.float64)
                return th_a[:d][active_m].copy(), float(th_a[d]), True
        Z_f = np.clip((X[row_idx][:, active_m] - mu_f[active_m]) * inv_sd_f[active_m], -10.0, 10.0)
        return _fit_l2_logistic(Z_f, y_f, lam_v, w_init=w_i)

    for f in range(n_folds):
        val_m = folds == f
        tr_m = ~val_m
        if int(val_m.sum()) == 0:
            continue
        tr_t = tr_m & is_target
        tr_d = tr_m & (~is_target)
        if int(tr_t.sum()) < 25 or int(tr_d.sum()) < 25:
            return base_score.astype(np.float64).copy(), diag

        # Select confident positive training anchors using ONLY training-fold Multi-Knockoff+ q <= 0.01 (fallback 0.05)
        tr_idx = np.flatnonzero(tr_m)
        q_tr, win_tr = multi_knockoff_qvalues(base_score[tr_idx], is_target[tr_idx], group_ids[tr_idx], n_decoys_per_target)
        pos_idx = tr_idx[win_tr & is_target[tr_idx] & (q_tr <= 0.01)]
        if pos_idx.size < 30:
            pos_idx = tr_idx[win_tr & is_target[tr_idx] & (q_tr <= 0.05)]
        if pos_idx.size < 30:
            return base_score.astype(np.float64).copy(), diag

        neg_idx = np.flatnonzero(tr_d)
        # Standardize using ONLY training fold
        mu = np.mean(X[tr_idx], axis=0)
        sd = np.std(X[tr_idx], axis=0)
        active = sd > 1e-8
        if int(active.sum()) == 0:
            return base_score.astype(np.float64).copy(), diag
        diag["n_features_active"] = int(active.sum())
        inv_sd_full = np.where(active, 1.0 / np.where(active, sd, 1.0), 0.0)
        fit_idx = np.concatenate([pos_idx, neg_idx])
        Z_tr_neg = np.clip((X[neg_idx][:, active] - mu[active]) / sd[active], -10.0, 10.0)
        y_fit = np.concatenate([np.ones(pos_idx.size), np.zeros(neg_idx.size)])
        g_fit = np.concatenate([cv_gu[pos_idx], cv_gu[neg_idx]])

        # Inner 2-fold group split for choosing lambda by held-out balanced log-loss
        with np.errstate(over="ignore"):
            ih = ((g_fit * np.uint64(0xBF58476D1CE4E5B9)) >> np.uint64(33)) & np.uint64(1)
        best_lam = 100.0
        best_ll = np.inf
        warm_in: list[np.ndarray | None] = [None, None]
        for lam in reversed(lam_grid):
            ll_sum = 0.0
            for infold in (0, 1):
                im_v = ih == infold
                im_t = ~im_v
                if int(y_fit[im_t].sum()) < 5 or int((1 - y_fit[im_t]).sum()) < 5:
                    continue
                if int(y_fit[im_v].sum()) < 2 or int((1 - y_fit[im_v]).sum()) < 2:
                    continue
                wi, bi, _ = _fit_fast_idx(fit_idx[im_t], y_fit[im_t], mu, inv_sd_full, active, lam, w_i=warm_in[infold])
                warm_in[infold] = np.concatenate([wi, [bi]])
                if ext_irls is not None and X_f32_all is not None and fit_idx[im_v].size >= 1000:
                    th_v = np.zeros(d + 1, dtype=np.float64); th_v[:d][active] = wi; th_v[d] = bi
                    zv = np.asarray(ext_irls.score_linear_indexed(
                        X_f32_all, _empty_dyn, np.ascontiguousarray(fit_idx[im_v], dtype=np.int32),
                        mu, inv_sd_full, th_v, int(max(1, n_threads)),
                    ), dtype=np.float64)
                else:
                    zv = np.clip((X[fit_idx[im_v]][:, active] - mu[active]) / sd[active], -10.0, 10.0) @ wi + bi
                yv = y_fit[im_v]
                pos_ll = np.mean(np.logaddexp(0.0, -zv[yv > 0.5]))
                neg_ll = np.mean(np.logaddexp(0.0, zv[yv <= 0.5]))
                ll_sum += 0.5 * (pos_ll + neg_ll)
            if ll_sum <= best_ll:
                best_ll = ll_sum
                best_lam = lam

        w, b, conv = _fit_fast_idx(fit_idx, y_fit, mu, inv_sd_full, active, best_lam)
        # Optional strictly within-training-fold inner-OOF positive-anchor refinement (never touches val_m!)
        with np.errstate(over="ignore"):
            ih_tr = ((cv_gu[tr_idx] * np.uint64(0xBF58476D1CE4E5B9)) >> np.uint64(33)) & np.uint64(1)
            ih_all_cv = ((cv_gu * np.uint64(0xBF58476D1CE4E5B9)) >> np.uint64(33)) & np.uint64(1)
        for _it in range(1, max(1, int(n_iters))):
            tr_ref_sc = np.zeros(tr_idx.size, dtype=np.float64)
            ok_inner = True
            for infold in (0, 1):
                im_v = ih_tr == infold
                im_t = ~im_v
                sub_p = pos_idx[ih_all_cv[pos_idx] != infold]
                sub_n = neg_idx[ih_all_cv[neg_idx] != infold]
                if sub_p.size < 15 or sub_n.size < 15 or not im_v.any() or not im_t.any():
                    ok_inner = False
                    break
                sub_idx = np.concatenate([sub_p, sub_n])
                ys = np.concatenate([np.ones(sub_p.size), np.zeros(sub_n.size)])
                wi, bi, _ = _fit_fast_idx(sub_idx, ys, mu, inv_sd_full, active, best_lam, w_i=np.concatenate([w, [b]]))
                if ext_irls is not None and X_f32_all is not None and tr_idx[im_v].size >= 1000:
                    th_v = np.zeros(d + 1, dtype=np.float64); th_v[:d][active] = wi; th_v[d] = bi
                    tr_ref_sc[im_v] = np.asarray(ext_irls.score_linear_indexed(
                        X_f32_all, _empty_dyn, np.ascontiguousarray(tr_idx[im_v], dtype=np.int32),
                        mu, inv_sd_full, th_v, int(max(1, n_threads)),
                    ), dtype=np.float64)
                else:
                    Zv_i = np.clip((X[tr_idx[im_v]][:, active] - mu[active]) / sd[active], -10.0, 10.0)
                    tr_ref_sc[im_v] = Zv_i @ wi + bi
            if not ok_inner:
                break
            q_ref, win_ref = multi_knockoff_qvalues(tr_ref_sc, is_target[tr_idx], group_ids[tr_idx], n_decoys_per_target)
            new_pos = tr_idx[win_ref & is_target[tr_idx] & (q_ref <= 0.01)]
            if new_pos.size < 30:
                new_pos = tr_idx[win_ref & is_target[tr_idx] & (q_ref <= 0.05)]
            if new_pos.size <= pos_idx.size:
                break
            pos_idx = new_pos
            fit_idx = np.concatenate([pos_idx, neg_idx])
            y_fit = np.concatenate([np.ones(pos_idx.size), np.zeros(neg_idx.size)])
            w, b, conv = _fit_fast_idx(fit_idx, y_fit, mu, inv_sd_full, active, best_lam)
        all_conv = all_conv and conv
        diag["selected_lambdas"].append(float(best_lam))

        Z_val = np.clip((X[val_m][:, active] - mu[active]) / sd[active], -10.0, 10.0)
        # Log-odds score (linear in Z_val); rescale by decoy-only fold median/MAD so folds align on one scale!
        raw_val = Z_val @ w + b
        raw_tr_d = Z_tr_neg @ w + b
        d_med = float(np.median(raw_tr_d))
        d_mad = max(1e-3, 1.4826 * float(np.median(np.abs(raw_tr_d - d_med))))
        out_scores[val_m] = (raw_val - d_med) / d_mad

    diag["used_rescoring"] = True
    diag["converged"] = bool(all_conv)
    return out_scores, diag


def collapse_and_fdr(
    scores: np.ndarray,
    is_target: np.ndarray,
    pair_ids: np.ndarray,
    entity_keys: np.ndarray,
    n_decoys_per_target: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse to best observation per (entity_key, decoy_rank/is_target) then run Multi-Knockoff+.

    `entity_keys` uniquely identifies each (target_or_decoy) entity (e.g. (pair_id, decoy_rank) for peptides,
    or (pair_id, decoy_rank, charge) for precursors).
    Returns (q_all_rows, best_row_indices_mask).
    """
    n = len(scores)
    q_all = np.ones(n, dtype=np.float64)
    best_mask = np.zeros(n, dtype=bool)
    if n == 0:
        return q_all, best_mask

    scores = np.asarray(scores, dtype=np.float64)
    # Sort by (entity_key, -score)
    order = np.lexsort((-scores, entity_keys))
    sk = entity_keys[order]
    first = np.concatenate(([True], sk[1:] != sk[:-1]))
    rep_idx = order[first]
    best_mask[rep_idx] = True

    q_rep, _ = multi_knockoff_qvalues(scores[rep_idx], is_target[rep_idx], pair_ids[rep_idx], n_decoys_per_target)
    # Vectorized broadcast entity q-value back to all rows sharing the entity_key
    grp_id = np.cumsum(first) - 1
    q_all[order] = q_rep[grp_id]
    return q_all, best_mask


def _splitmix64_str(s: str) -> int:
    """Deterministic, order-independent 64-bit SplitMix64 hash of a canonical UTF-8 string."""
    digest = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
    x = int.from_bytes(digest, "little")
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def picked_protein_group_fdr(
    pep_scores: np.ndarray,
    pep_is_target: np.ndarray,
    pep_decoy_rank: np.ndarray,
    pep_orig_ids: np.ndarray,
    pep_prot_offsets: np.ndarray,
    pep_prot_ids: np.ndarray,
    protein_names: list[str],
    n_decoys_per_target: int,
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], str]]:
    """Picked-protein parsimonious inference with exact Multi-Knockoff+ FDR (Savitski 2015 / The 2022).

    Each protein `p` has 1 target instance (rank 0) and `m` paired decoy instances (ranks 1..m) built
    from the exact paired decoy peptides of `p`'s target peptides (guaranteeing exact length/peptide-count parity!).
    Score of (p, rank) = exact Laplace-Bayes log-Bayes-factor integrated over theta ~ Beta(1, 1)
    via 8-point Gauss-Legendre quadrature using 5-fold protein-group-disjoint cross-fitted monotone isotonic (PAVA) single-peptide PEPs,
    strictly identical for target and every decoy rank (falls back to best-peptide score when
    estimated true peptide count is < 1 or fewer than 20 targets/decoys are observed).
    Returns (protein_groups_list, mapping (orig_pep_id, decoy_rank) -> leading_protein_group).
    """
    n_in = int(pep_scores.size)
    if n_in == 0:
        return [], {}

    # Step 1 (vectorized, bit-exact): Collapse to best score per (orig_pep_id, decoy_rank)
    ops_a = np.asarray(pep_orig_ids, dtype=np.int64)
    drs_a = np.asarray(pep_decoy_rank, dtype=np.int64)
    scs_a = np.asarray(pep_scores, dtype=np.float64)
    dr_span = max(int(n_decoys_per_target) + 2, int(drs_a.max()) + 2 if drs_a.size else 2)
    keys_u = ops_a * dr_span + drs_a
    # Sort ascending by key, descending by score so first entry of each key is exact max score
    ord_k = np.lexsort((-scs_a, keys_u))
    ku_s = keys_u[ord_k]
    first_m = np.empty(n_in, dtype=bool)
    first_m[0] = True
    first_m[1:] = ku_s[1:] != ku_s[:-1]
    keep_k = ord_k[first_m]
    u_op = ops_a[keep_k]
    u_dr = drs_a[keep_k].astype(np.int32)
    u_sc = scs_a[keep_k]

    # Filter to peptides with >= 1 mapped protein (preserving exact sorted (op, dr) order!)
    has_prot_mask = pep_prot_offsets[u_op] < pep_prot_offsets[u_op + 1]
    if not has_prot_mask.any():
        return [], {}
    ak_op = u_op[has_prot_mask]
    ak_dr = u_dr[has_prot_mask]
    ak_sc = u_sc[has_prot_mask]

    # Unique observed orig_pep_ids (already sorted ascending!)
    op_change = np.empty(ak_op.size, dtype=bool)
    op_change[0] = True
    op_change[1:] = ak_op[1:] != ak_op[:-1]
    seen_ops_arr = ak_op[op_change]
    seen_ops = seen_ops_arr.tolist()
    n_ops_tot = int(pep_prot_offsets.size) - 1

    # Precompute SplitMix64 hash & lexicographic rank ONCE per unique protein (O(n_proteins), not O(n_peptides)!)
    n_prots = len(protein_names)
    prot_hashes = [_splitmix64_str(nm) for nm in protein_names]
    prot_lex_ord = sorted(range(n_prots), key=lambda p: protein_names[p])
    prot_lex_rank = np.empty(n_prots, dtype=np.int32)
    for r_i, p_i in enumerate(prot_lex_ord):
        prot_lex_rank[p_i] = r_i
    prot_folds = np.fromiter((h % 5 for h in prot_hashes), dtype=np.int32, count=n_prots)

    # Vectorized min-lex-protein per seen_op -> exact op_fold without Python hashing 250k times!
    op_lo = pep_prot_offsets[seen_ops_arr]
    op_hi = pep_prot_offsets[seen_ops_arr + 1]
    op_len = op_hi - op_lo
    # Fast vectorized lookup for single-protein peptides (~85% of all peptides) + CSR slice for multi-protein
    min_prot_for_seen = np.empty(seen_ops_arr.size, dtype=np.int32)
    single_m = op_len == 1
    if single_m.any():
        min_prot_for_seen[single_m] = pep_prot_ids[op_lo[single_m]]
    multi_idx = np.flatnonzero(~single_m)
    if multi_idx.size > 0:
        for si in multi_idx.tolist():
            ps_sl = pep_prot_ids[int(op_lo[si]) : int(op_hi[si])]
            min_prot_for_seen[si] = int(ps_sl[int(np.argmin(prot_lex_rank[ps_sl]))])

    op_prots: dict[int, Any] = {
        int(op): pep_prot_ids[int(lo) : int(hi)]
        for op, lo, hi in zip(seen_ops, op_lo.tolist(), op_hi.tolist())
    }

    n_folds = 5
    n_bins = 4000
    op_w_arr = np.zeros(n_ops_tot, dtype=np.float64)
    if n_decoys_per_target > 0:
        op_fold_arr = np.empty(n_ops_tot, dtype=np.int32)
        op_fold_arr[seen_ops_arr] = prot_folds[min_prot_for_seen]
        ak_ist = ak_dr == 0
        ak_fold = op_fold_arr[ak_op]
        m_f0 = float(n_decoys_per_target)
        pd_cap0 = m_f0 / (m_f0 + 1.0)
        ak_ptrue = np.zeros(ak_op.size, dtype=np.float64)
        for fld in range(n_folds):
            vm = ak_fold == fld
            if not vm.any():
                continue
            tm = ~vm
            n_dec_tr = int((tm & ~ak_ist).sum())
            n_tgt_tr = int((tm & ak_ist).sum())
            if n_dec_tr < 20 or n_tgt_tr < 20:
                continue
            tr_sc = ak_sc[tm]
            tr_dec = (~ak_ist[tm]).astype(np.float64)
            ux, inv = np.unique(tr_sc, return_inverse=True)
            cnt = np.bincount(inv).astype(np.float64)
            dsum = np.bincount(inv, weights=tr_dec)
            if ux.size > n_bins:
                ccnt = np.cumsum(cnt)
                q_targets = np.linspace(0.0, ccnt[-1], n_bins + 1)[1:-1]
                cuts = np.searchsorted(ccnt, q_targets, side="right")
                edges = np.unique(np.concatenate(([0], cuts, [ux.size])))
                if edges.size < 2:
                    continue
                bw = np.add.reduceat(cnt, edges[:-1])
                bd = np.add.reduceat(dsum, edges[:-1])
                bx = 0.5 * (ux[edges[:-1]] + ux[edges[1:] - 1])
                iso = isotonic_regression(bd / bw, weights=bw, increasing=False)
                px, py_hat = bx, np.clip(iso.x, 0.0, pd_cap0)
            else:
                iso = isotonic_regression(dsum / cnt, weights=cnt, increasing=False)
                px, py_hat = ux, np.clip(iso.x, 0.0, pd_cap0)
            pd_tr_t = np.interp(tr_sc[ak_ist[tm]], px, py_hat)
            pep_tr_t = np.clip((pd_tr_t / np.maximum(1e-12, 1.0 - pd_tr_t)) / m_f0, 0.0, 1.0)
            if float(np.sum(1.0 - pep_tr_t)) < 1.0:
                continue
            pd_val = np.interp(ak_sc[vm], px, py_hat)
            pep_val = np.clip((pd_val / np.maximum(1e-12, 1.0 - pd_val)) / m_f0, 0.0, 1.0)
            ak_ptrue[vm] = 1.0 - pep_val
        np.maximum.at(op_w_arr, ak_op, ak_ptrue)

    # Exact Bayes 0-1 MAP posterior boundary: P(true | s) >= P(null | s) <=> w(op) >= 0.5
    sup_ops_arr = seen_ops_arr[op_w_arr[seen_ops_arr] >= 0.5]
    sup_ops = sup_ops_arr.tolist()
    sup_set: set[int] = set(sup_ops)

    groups: list[tuple[list[int], set[int]]] = []
    pep_to_group: dict[int, int] = {}
    prot_to_gid: dict[int, int] = {}

    def _run_weighted_cover(
        target_ops: list[int],
        exclude_prots: set[int] | None,
        require_pos_weight: bool,
    ) -> None:
        if not target_ops:
            return
        prot_sub: dict[int, list[int]] = defaultdict(list)
        for op in target_ops:
            for p_i in op_prots[op].tolist():
                if exclude_prots is None or p_i not in exclude_prots:
                    prot_sub[p_i].append(op)
        sig_to_prots: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for p, ops in prot_sub.items():
            sig_to_prots[tuple(sorted(ops))].append(p)
        raw_groups = []
        for sig, ps in sig_to_prots.items():
            ps_s = sorted(ps, key=lambda p: prot_lex_rank[p])
            lead_p = ps_s[0]
            mn = protein_names[lead_p]
            h_tie = prot_hashes[lead_p]
            ws = float(sum(op_w_arr[op] for op in sig))
            raw_groups.append((set(sig), ps_s, h_tie, mn, ws))
        wgains = [rg[4] for rg in raw_groups]
        cgains = [len(rg[0]) for rg in raw_groups]
        used = [False] * len(raw_groups)
        pep_to_raw: dict[int, list[int]] = defaultdict(list)
        for ri, (pset, _, _, _, _) in enumerate(raw_groups):
            for op in pset:
                pep_to_raw[op].append(ri)
        heap = [
            (-round(wgains[ri], 6), -cgains[ri], raw_groups[ri][2], raw_groups[ri][3], ri)
            for ri in range(len(raw_groups))
        ]
        heapq.heapify(heap)
        uncovered: set[int] = set(target_ops)
        while heap and uncovered:
            neg_w, neg_c, _, _, ri = heapq.heappop(heap)
            if used[ri]:
                continue
            cw = round(wgains[ri], 6)
            cc = cgains[ri]
            if cc <= 0 or (require_pos_weight and cw <= 0.0):
                continue
            if -neg_w != cw or -neg_c != cc:
                heapq.heappush(heap, (-cw, -cc, raw_groups[ri][2], raw_groups[ri][3], ri))
                continue
            used[ri] = True
            pset, ps_s, _, _, _ = raw_groups[ri]
            gid = len(groups)
            newly = [op for op in pset if op in uncovered]
            groups.append((ps_s, set(newly)))
            if exclude_prots is None:
                for p in ps_s:
                    prot_to_gid[p] = gid
            for op in newly:
                uncovered.remove(op)
                pep_to_group[op] = gid
                wo = float(op_w_arr[op])
                for other in pep_to_raw[op]:
                    if not used[other]:
                        wgains[other] -= wo
                        cgains[other] -= 1

    # Primary parsimonious cover over MAP-supported peptides (groups indistinguishable proteins together)
    _run_weighted_cover(sup_ops, exclude_prots=None, require_pos_weight=True)

    # Assign unsupported peptides belonging to an already-picked primary protein to its highest-evidence group;
    # run secondary parsimonious cover for remaining purely-unsupported proteins so every observed peptide maps cleanly.
    rem_ops: list[int] = []
    for op in seen_ops:
        if op in pep_to_group:
            continue
        best_gid: int | None = None
        for p_i in op_prots[op].tolist():
            g = prot_to_gid.get(p_i)
            if g is not None and (best_gid is None or g < best_gid):
                best_gid = g
        if best_gid is not None:
            pep_to_group[op] = best_gid
            groups[best_gid][1].add(op)
        else:
            rem_ops.append(op)
    _run_weighted_cover(rem_ops, exclude_prots=set(prot_to_gid.keys()), require_pos_weight=False)

    # Step 3: Cross-fit monotone single-peptide local FDR PEP(s) = P(null | s) strictly out-of-fold
    # across K = 5 protein-group-disjoint folds assigned by SplitMix64 hash of the canonical leading
    # protein name (independent of input/FASTA order).
    gid_fold = np.fromiter(
        (prot_folds[ps[0]] for ps, _ in groups),
        dtype=np.int32,
        count=len(groups),
    )
    pep_to_gid_arr = np.full(n_ops_tot, -1, dtype=np.int32)
    for op_k, g_k in pep_to_group.items():
        pep_to_gid_arr[op_k] = g_k
    in_grp_m = pep_to_gid_arr[ak_op] >= 0
    k_op = ak_op[in_grp_m]
    k_dr = ak_dr[in_grp_m]
    k_sc = ak_sc[in_grp_m]
    k_ist = k_dr == 0
    k_fold = gid_fold[pep_to_gid_arr[k_op]]

    use_bayes_llr = (n_decoys_per_target > 0 and len(groups) >= n_folds)
    k_bf = np.ones(k_op.size, dtype=np.float64)
    if use_bayes_llr:
        m_f = float(n_decoys_per_target)
        pd_cap = m_f / (m_f + 1.0)
        for fld in range(n_folds):
            vm = k_fold == fld
            if not vm.any():
                continue
            tm = ~vm
            n_dec_tr = int((tm & ~k_ist).sum())
            n_tgt_tr = int((tm & k_ist).sum())
            if n_dec_tr < 20 or n_tgt_tr < 20:
                use_bayes_llr = False
                break
            tr_sc = k_sc[tm]
            tr_dec = (~k_ist[tm]).astype(np.float64)
            ux, inv = np.unique(tr_sc, return_inverse=True)
            cnt = np.bincount(inv).astype(np.float64)
            dsum = np.bincount(inv, weights=tr_dec)
            if ux.size > n_bins:
                ccnt = np.cumsum(cnt)
                q_targets = np.linspace(0.0, ccnt[-1], n_bins + 1)[1:-1]
                cuts = np.searchsorted(ccnt, q_targets, side="right")
                edges = np.unique(np.concatenate(([0], cuts, [ux.size])))
                if edges.size < 2:
                    use_bayes_llr = False
                    break
                bw = np.add.reduceat(cnt, edges[:-1])
                bd = np.add.reduceat(dsum, edges[:-1])
                bx = 0.5 * (ux[edges[:-1]] + ux[edges[1:] - 1])
                iso = isotonic_regression(bd / bw, weights=bw, increasing=False)
                px = bx
                py_hat = np.clip(iso.x, 0.0, pd_cap)
            else:
                iso = isotonic_regression(dsum / cnt, weights=cnt, increasing=False)
                px = ux
                py_hat = np.clip(iso.x, 0.0, pd_cap)
            pd_floor = 0.5 / float(n_dec_tr)
            pd_tr_t = np.maximum(np.interp(tr_sc[k_ist[tm]], px, py_hat), pd_floor)
            pep_tr_t = np.clip((pd_tr_t / (1.0 - pd_tr_t)) / m_f, 1e-6, 1.0)
            n_true_est = float(np.sum(1.0 - pep_tr_t))
            if n_true_est < 1.0:
                use_bayes_llr = False
                break
            pi1 = float(np.clip(n_true_est / float(n_tgt_tr), 1e-4, 0.99))
            prior_odds_inv = (1.0 - pi1) / pi1
            pd_val = np.maximum(np.interp(k_sc[vm], px, py_hat), pd_floor)
            pep_val = np.clip((pd_val / (1.0 - pd_val)) / m_f, 1e-6, 1.0)
            k_bf[vm] = ((1.0 - pep_val) / pep_val) * prior_odds_inv

    # Build fast lookup maps for Step 4 only on active keys
    best_pep = dict(zip(zip(u_op.tolist(), u_dr.tolist()), u_sc.tolist()))
    bf_map: dict[tuple[int, int], float] = dict(zip(zip(k_op.tolist(), k_dr.tolist()), k_bf.tolist())) if use_bayes_llr else {}

    # 8-point Gauss-Legendre quadrature on (0, 1) for exact Laplace-Bayes Beta(1, 1) marginal likelihood:
    # BF_group = integral_0^1 prod_{i=1}^K [(1 - theta) + theta * BF_i] d_theta
    gl_x, gl_w = roots_jacobi(8, 0.0, 0.0)
    gl_nodes = 0.5 * (1.0 + gl_x)
    gl_log_w = np.log(gl_w / np.sum(gl_w))
    gl_log_1mt = np.log(1.0 - gl_nodes)

    # Score every (gid, decoy_rank) identically using best-peptide + excess-evidence sum (Savitski picked)
    rows_score = []
    rows_ist = []
    rows_pid = []
    rows_meta = []
    for gid, (ps, pset) in enumerate(groups):
        # Use razor peptides assigned to this group (prevents one shared peptide from firing 50 proteins!).
        # When a group has MAP-supported peptides (w(op) >= 0.5, identical across target & all m decoy ranks),
        # integrate Laplace-Bayes over those supported peptides so unthresholded full-proteome noise peaks
        # do not penalize long proteins relative to short proteins.
        razor_ops = [op for op in pset if pep_to_group.get(op) == gid]
        if not razor_ops:
            continue
        eval_ops = [op for op in razor_ops if op in sup_set]
        if not eval_ops:
            eval_ops = razor_ops
        k_eval = len(eval_ops)
        k_razor = len(razor_ops)
        for dr in range(n_decoys_per_target + 1):
            n_obs = 0
            s_max = -np.inf
            bfs = []
            for op in eval_ops:
                v = best_pep.get((op, dr))
                if v is not None:
                    n_obs += 1
                    if v > s_max:
                        s_max = v
                    if use_bayes_llr:
                        bfs.append(bf_map[(op, dr)])
            if n_obs == 0:
                continue
            if use_bayes_llr:
                bfs_a = np.asarray(bfs, dtype=np.float64)
                n_unobs = k_eval - n_obs
                ll = gl_log_w + float(n_unobs) * gl_log_1mt + np.sum(
                    np.log((1.0 - gl_nodes[:, None]) + gl_nodes[:, None] * bfs_a[None, :]),
                    axis=1,
                )
                m_ll = float(np.max(ll))
                # Log-Bayes-factor (exact e-value log-evidence); tiny monotone s_max tie-breaker
                pscore = m_ll + float(np.log(np.sum(np.exp(ll - m_ll)))) + 1e-7 * s_max
            else:
                pscore = s_max
            rows_score.append(pscore)
            rows_ist.append(dr == 0)
            rows_pid.append(gid)
            rows_meta.append((gid, dr, n_obs, k_razor))

    if not rows_score:
        return [], {}

    q_arr, win_arr = multi_knockoff_qvalues(
        np.asarray(rows_score, dtype=np.float64),
        np.asarray(rows_ist, dtype=bool),
        np.asarray(rows_pid, dtype=np.int64),
        n_decoys_per_target,
    )
    g_names = [";".join(protein_names[p] for p in ps) for ps, _ in groups]
    g_dr_names = [[gn if dr == 0 else f"DECOY_{dr}|{gn}" for dr in range(n_decoys_per_target + 1)] for gn in g_names]
    out = []
    for i, (gid, dr, n_obs, n_razor) in enumerate(rows_meta):
        ps, _ = groups[gid]
        out.append({
            "group_id": gid,
            "protein_group": g_dr_names[gid][dr],
            "leading_protein": protein_names[ps[0]],
            "is_target": bool(dr == 0),
            "decoy_rank": int(dr),
            "score": float(rows_score[i]),
            "protein_q": float(q_arr[i]),
            "is_picked_winner": bool(win_arr[i]),
            "n_peptides": int(n_obs),
            "n_razor_peptides": int(n_razor),
        })
    out.sort(key=lambda r: (r["protein_q"], -r["score"], r["group_id"], r["decoy_rank"]))

    pep_map: dict[tuple[int, int], str] = {}
    drs_all = range(n_decoys_per_target + 1)
    for op, gid in pep_to_group.items():
        dnames = g_dr_names[gid]
        for dr in drs_all:
            pep_map[(op, dr)] = dnames[dr]
    return out, pep_map
