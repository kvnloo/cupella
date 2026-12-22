"""Regression tests ensuring inner-OOF HGB does not materialize dead full-training X_nl_tr."""
from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from cupella import _cupella_ext as ext
from cupella import engine


def _make_inputs(
    n_pairs: int = 1200,
    seed: int = 17,
    signal_frac: float = 0.45,
    cv_gid_values: np.ndarray | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    m = 3
    n_prec = n_pairs * (1 + m)
    feat_names = list(ext.dia_packed_feature_names())
    n_feat = len(feat_names)

    pair_id = np.repeat(np.arange(n_pairs, dtype=np.int64), 1 + m)
    decoy_rank = np.tile(np.arange(1 + m, dtype=np.int32), n_pairs)
    is_target = decoy_rank == 0
    entity_key = np.arange(n_prec, dtype=np.int64)
    peak_rank = np.zeros(n_prec, dtype=np.int32)
    run_idx = np.zeros(n_prec, dtype=np.int32)
    is_staggered = np.zeros(n_prec, dtype=bool)

    pair_is_sig = rng.random(n_pairs) < signal_frac
    row_sig = np.zeros(n_prec, dtype=bool)
    row_sig[np.flatnonzero(pair_is_sig) * (1 + m)] = True

    X_base = rng.standard_normal((n_prec, n_feat), dtype=np.float32)
    X_base[row_sig, 0] += 3.2
    X_base[row_sig, 1] += 2.6
    X_base[row_sig, 2] += 2.1
    base_score = rng.standard_normal(n_prec).astype(np.float64)
    base_score[row_sig] += 4.3
    alt_base_score = base_score + rng.normal(0.0, 0.35, size=n_prec)

    pair_irt = rng.uniform(0.0, 100.0, size=n_pairs).astype(np.float64)
    pair_rt_feats = rng.normal(0.0, 1.0, size=(n_pairs, 26)).astype(np.float64)
    rt_true = 10.0 + 0.5 * pair_irt[pair_id]
    rt_apex = np.clip(rt_true + rng.normal(0.0, 3.0, size=n_prec), 0.0, 70.0)
    rt_apex[row_sig] = np.clip(rt_true[row_sig] + rng.normal(0.0, 0.25, size=int(row_sig.sum())), 0.0, 70.0)
    fwhm_scans = np.clip(rng.normal(6.0, 1.0, size=n_prec), 1.5, 20.0)
    fwhm_scans[row_sig] = np.clip(rng.normal(4.5, 0.4, size=int(row_sig.sum())), 1.5, 20.0)
    xk = np.linspace(0.0, 100.0, 20)
    init_rt = engine._DiaRTModel(engine.MonotoneRTModel(xk, 10.0 + 0.5 * xk, 0.8, 0.0, 70.0, True), sigma_rt=0.8, valid=True)

    cv_gid_pair = np.arange(n_pairs, dtype=np.uint64) if cv_gid_values is None else cv_gid_values
    return {
        "X_base": X_base,
        "drp": engine._delta_rank_peak_contiguous(base_score, entity_key),
        "feat_names": feat_names,
        "is_staggered": is_staggered,
        "base_score": base_score,
        "is_target": is_target,
        "pair_id": pair_id,
        "entity_key": entity_key,
        "peak_rank": peak_rank,
        "run_idx": run_idx,
        "rt_apex": rt_apex,
        "fwhm_scans": fwhm_scans,
        "pair_irt": pair_irt,
        "pair_rt_feats": pair_rt_feats,
        "rt_bounds": [(0.0, 70.0)],
        "init_rt_mods": [init_rt],
        "init_fwhm_med": [4.5],
        "m": m,
        "cv_gid": cv_gid_pair[pair_id],
        "decoy_rank": decoy_rank,
        "alt_base_score": alt_base_score,
        "alt_drp": engine._delta_rank_peak_contiguous(alt_base_score, entity_key),
    }


def test_hgb_inner_oof_skips_dead_full_training_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    d = _make_inputs(n_pairs=2500, seed=23, signal_frac=0.14)
    # Implementation-agnostic check via tracemalloc right at the first final outer-fold fit:
    # Unpatched v0.3.1 keeps dead X_nl_tr (~1.0 * _X_fin.nbytes) alive simultaneously with _X_fin,
    # pushing (live - _X_fin.nbytes) well above _X_fin.nbytes. After removing X_nl_tr, only _X_fin
    # and small rescoring work buffers remain live.
    fin_snapshots: list[tuple[int, int, int]] = []
    es_seen = 0
    base_live = 0

    from cupella import _cupella_ext as _ext
    orig_es = _ext.fit_hgb_early_stop_indexed_cpp
    orig_fit = _ext.fit_hgb_indexed_cpp

    def spy_es(*a, **kw):
        nonlocal es_seen
        es_seen += 1
        return orig_es(*a, **kw)

    def spy_fit(Xb, Xd, fit_idx, y_fit, col_map, max_iter, lr, *rest):
        if abs(float(lr) - 0.05) < 1e-9:
            cur, _ = tracemalloc.get_traced_memory()
            fin_snapshots.append((int(fit_idx.size), int(cur - base_live), int(fit_idx.size) * int(col_map.size) * 4))
        return orig_fit(Xb, Xd, fit_idx, y_fit, col_map, max_iter, lr, *rest)

    monkeypatch.setattr(_ext, "fit_hgb_early_stop_indexed_cpp", spy_es)
    monkeypatch.setattr(_ext, "fit_hgb_indexed_cpp", spy_fit)
    tracemalloc.start()
    try:
        base_live, _ = tracemalloc.get_traced_memory()
        ch, sc, rz, dg = engine._dia_group_cv_rescore_and_pick(
            d["X_base"], d["drp"], d["feat_names"], d["is_staggered"],
            d["base_score"], d["is_target"], d["pair_id"], d["entity_key"],
            d["peak_rank"], d["run_idx"], d["rt_apex"], d["fwhm_scans"],
            d["pair_irt"], d["pair_rt_feats"], d["rt_bounds"],
            d["init_rt_mods"], d["init_fwhm_med"], d["m"], 1,
            cv_group_id=d["cv_gid"], decoy_rank=d["decoy_rank"],
            contiguous_entities=True, max_fit_neg=0,
            alt_base_score=d["alt_base_score"], alt_delta_rank_peak=d["alt_drp"],
        )
    finally:
        tracemalloc.stop()

    assert dg.get("nonlinear_backend") == "hgb+irls"
    assert es_seen > 0 and fin_snapshots
    assert np.all(np.isfinite(sc)) and np.all(np.isfinite(rz)) and ch.size == d["X_base"].shape[0]
    first_n, first_live, first_x_bytes = fin_snapshots[0]
    overhead = first_live - first_x_bytes
    assert first_n > 0 and first_x_bytes > 0
    # Measured overhead includes constant-size rescoring buffers (X_dyn, obs_p_feats, rt_z_final,
    # inner-OOF _clf_in tree state: ~3.00 MB / 1.34x x_fin at n_pairs=2500). Unpatched v0.3.1 adds
    # dead X_nl_tr + nl_all + nl_y (~2.27 MB / +1.02x x_fin), pushing overhead to ~5.28 MB (2.36x).
    assert overhead < int(1.80 * first_x_bytes), (
        f"Dead X_nl_tr still live during final outer HGB fit: "
        f"live={first_live}B x_fin={first_x_bytes}B overhead={overhead}B"
    )


def test_hgb_inner_oof_no_es_and_capped_negatives(monkeypatch: pytest.MonkeyPatch) -> None:
    es_calls = 0

    from cupella import _cupella_ext as _ext
    orig_es = _ext.fit_hgb_early_stop_indexed_cpp

    def spy_es(*a, **kw):
        nonlocal es_calls
        es_calls += 1
        return orig_es(*a, **kw)

    # Pick cv_group_id values that never land in the ES inner-validation bucket (% 5 == 0),
    # guaranteeing _use_es is False across every outer fold while outer CV still has 3 populated folds.
    n_pairs = 600
    gids: list[int] = []
    cand = 0
    with np.errstate(over="ignore"):
        while len(gids) < n_pairs:
            u = np.uint64(cand)
            iv_bucket = ((u * np.uint64(0x94D049BB133111EB)) >> np.uint64(32)) % np.uint64(5)
            if iv_bucket != 0:
                gids.append(cand)
            cand += 1
    d = _make_inputs(n_pairs=n_pairs, seed=5, signal_frac=0.65, cv_gid_values=np.array(gids, dtype=np.uint64))

    monkeypatch.setattr(_ext, "fit_hgb_early_stop_indexed_cpp", spy_es)
    ch, sc, rz, dg = engine._dia_group_cv_rescore_and_pick(
        d["X_base"], d["drp"], d["feat_names"], d["is_staggered"],
        d["base_score"], d["is_target"], d["pair_id"], d["entity_key"],
        d["peak_rank"], d["run_idx"], d["rt_apex"], d["fwhm_scans"],
        d["pair_irt"], d["pair_rt_feats"], d["rt_bounds"],
        d["init_rt_mods"], d["init_fwhm_med"], d["m"], 1,
        cv_group_id=d["cv_gid"], decoy_rank=d["decoy_rank"],
        contiguous_entities=True, max_fit_neg=500,
        alt_base_score=d["alt_base_score"], alt_delta_rank_peak=d["alt_drp"],
    )
    assert dg.get("nonlinear_backend") == "hgb+irls"
    assert es_calls == 0
    assert dg.get("hgb_selected_iters") == [200, 200, 200]
    assert np.all(np.isfinite(sc)) and np.all(np.isfinite(rz)) and ch.size == d["X_base"].shape[0]
