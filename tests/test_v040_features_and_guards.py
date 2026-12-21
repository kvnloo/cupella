"""Regression and invariant tests for CUPELLA 0.4.0 features and guards."""
from __future__ import annotations

import numpy as np
import pytest

from cupella import _cupella_ext as ext
from cupella import engine


def test_packed_feature_count_and_names() -> None:
    names = ext.dia_packed_feature_names()
    assert len(names) == 108
    assert names[-7:] == [
        "rdev_max_exc",
        "rdev_min_def",
        "rdev_frac_exc2",
        "rdev_skew",
        "sa_gap",
        "sa_is_dom",
        "sa_log_cnt",
    ]


def test_hgb_unique_base_cols_keeps_col0_and_signed_zeros() -> None:
    rng = np.random.default_rng(7)
    X = rng.standard_normal((256, 8)).astype(np.float32)
    # Col 0 constant -> MUST stay (sklearn root histogram sum parity)
    X[:, 0] = 3.5
    # Col 2 constant -> dropped
    X[:, 2] = 7.0
    # Col 3 exact bitwise copy of col 1 -> dropped
    X[:, 3] = X[:, 1]
    # Col 4 and col 5 both equal to 0 numerically, but -0.0 vs +0.0 -> both constant individually,
    # test non-constant signed-zero difference instead:
    X[:, 4] = np.where(np.arange(256) % 2 == 0, np.float32(0.0), X[:, 1])
    X[:, 5] = np.where(np.arange(256) % 2 == 0, np.float32(-0.0), X[:, 1])
    kb = engine._hgb_unique_base_cols(X)
    assert kb is not None
    assert list(kb) == [0, 1, 4, 5, 6, 7]
    # Non-contiguous input returns None safely
    assert engine._hgb_unique_base_cols(X.T) is None


def test_hgb_unique_base_cols_exact_parity_with_and_without_trees() -> None:
    rng = np.random.default_rng(11)
    n, d = 600, 12
    Xb = rng.standard_normal((n, d)).astype(np.float32)
    Xb[:, 0] = 1.0  # constant col 0
    Xb[:, 4] = 2.0  # constant -> dropped
    Xb[:, 5] = Xb[:, 2]  # exact dup -> dropped
    Xd = rng.standard_normal((n, 3)).astype(np.float32)
    y = ((Xb[:, 1] + Xb[:, 2] + Xd[:, 0]) > 0.5).astype(np.float32)
    idx = np.arange(n, dtype=np.int32)

    from sklearn.ensemble import HistGradientBoostingClassifier

    clf_full = HistGradientBoostingClassifier(max_iter=30, max_depth=4, early_stopping=False, random_state=42)
    clf_full.fit(np.hstack([Xb, Xd]), y)
    t_full = engine._extract_hgb_trees(clf_full)

    kb = engine._hgb_unique_base_cols(Xb)
    assert kb is not None and list(kb) == [0, 1, 2, 3, 6, 7, 8, 9, 10, 11]
    cmap = np.concatenate((kb.astype(np.int32), np.arange(d, d + 3, dtype=np.int32)))
    clf_q = HistGradientBoostingClassifier(max_iter=30, max_depth=4, early_stopping=False, random_state=42)
    clf_q.fit(engine._gather_hgb_xy(Xb, Xd, idx, kb), y)
    t_q = engine._extract_hgb_trees(clf_q, cmap)

    s_full = engine._score_hgb_indexed(clf_full, t_full, Xb, Xd, idx, 2)
    s_q_cpp = engine._score_hgb_indexed(clf_q, t_q, Xb, Xd, idx, 2, keep_base=kb)
    s_q_fb = engine._score_hgb_indexed(clf_q, None, Xb, Xd, idx, 2, keep_base=kb)
    assert np.max(np.abs(s_full - s_q_cpp)) == 0.0
    assert np.max(np.abs(s_full - s_q_fb)) < 1e-12


def test_tail_half_min_caps_gross_outliers() -> None:
    rng = np.random.default_rng(19)
    n = 1000
    x = np.linspace(0.0, 100.0, n)
    y = 0.6 * x + 10.0 + rng.normal(0.0, 0.3, size=n)
    # Inject 1% +40 min gross outliers (previously pushed 99.5th pct from ~0.8 to ~39.4 min)
    y[:10] += 40.0
    rm = engine._fit_dia_rt_model(x, y, 0.0, 120.0, None)
    assert rm.valid
    assert rm.sigma_rt < 0.6
    assert rm.tail_half_min <= 16.0 * rm.sigma_rt + 1e-9
    assert rm.tail_half_min < 10.0


def test_empty_result_emits_hgb_cap_hit_false() -> None:
    res = engine._empty_result("dia", [{"run_id": "r1", "file": "r1.mzML", "mode": "dia", "n_spectra": 0}], {})
    assert res.diagnostics.get("hgb_cap_hit") is False
    assert res.diagnostics.get("cap_hit") is False


def test_dual_seed_union_deduplicates_by_entity_key() -> None:
    # Build a synthetic dataset with 2 peaks per entity where base_score and alt_base_score
    # pick opposite peaks for 40% of true positive entities, and confirm zero duplicate entities enter HGB pos_idx.
    rng = np.random.default_rng(23)
    n_pairs = 600
    m = 3
    n_ent = n_pairs * (1 + m)
    n_rows = n_ent * 2
    ek = np.repeat(np.arange(n_ent, dtype=np.int64), 2)
    pr = np.tile(np.array([0, 1], dtype=np.int32), n_ent)
    pid = (ek // (1 + m)).astype(np.int32)
    dr = (ek % (1 + m)).astype(np.int32)
    ist = dr == 0
    X = rng.standard_normal((n_rows, 16)).astype(np.float32)
    base_s = rng.standard_normal(n_rows)
    alt_s = rng.standard_normal(n_rows)
    pos_ent = (np.arange(n_ent) % (1 + m) == 0) & (np.arange(n_ent) < 350 * (1 + m))
    for e_i in np.flatnonzero(pos_ent):
        base_s[2 * e_i] = 12.0
        base_s[2 * e_i + 1] = 2.0
        if (e_i // (1 + m)) % 5 < 2:  # 40% conflict
            alt_s[2 * e_i] = 2.0
            alt_s[2 * e_i + 1] = 12.0
        else:
            alt_s[2 * e_i] = 12.0
            alt_s[2 * e_i + 1] = 2.0
    X[ist & (pid < 350), :6] += 3.5
    _, _, _, diag = engine._dia_group_cv_rescore_and_pick(
        X, np.zeros(n_rows, np.float32), [f"f{i}" for i in range(16)], np.zeros(n_rows, bool),
        base_s, ist, pid, ek, pr, np.zeros(n_rows, np.int32),
        rng.uniform(5, 60, n_rows), np.full(n_rows, 4.0),
        rng.uniform(0, 50, n_pairs), np.zeros((n_pairs, 1)),
        [(0, 70)], [engine._DiaRTModel(None, 1.0, False)], [4.0], m, 2,
        n_folds=3, n_iters=1, cv_group_id=pid.astype(np.uint64), decoy_rank=dr,
        max_fit_neg=0, alt_base_score=alt_s, alt_delta_rank_peak=np.zeros(n_rows, np.float32),
    )
    # Each training fold has at most 2/3 * 350 ~= 233 unique positive target entities (<= 250 with tiny noise)
    assert max(diag["fold_pos_counts"]) <= 260, diag["fold_pos_counts"]


def test_normalize_design_preserves_literal_na_run_id(tmp_path) -> None:
    p = tmp_path / "design.tsv"
    p.write_text("run_id\tcondition\tdose\nNA\tctrl\t1.0\nrun2\tNA\t2.0\n", encoding="utf-8")
    df = engine._normalize_design(p)
    assert df is not None
    assert df["run_id"].tolist() == ["NA", "run2"]
    assert df["condition"].iloc[0] == "ctrl"
    assert bool(df["condition"].isna().iloc[1])
    p_bad = tmp_path / "bad.tsv"
    p_bad.write_text("run_id\tcondition\n\tctrl\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing values"):
        engine._normalize_design(p_bad)


def test_empty_dia_result_has_run_protein_q_column() -> None:
    res = engine._empty_result("dia", [{"run_id": "r1", "file": "r1.mzML", "mode": "dia", "n_spectra": 0}], {})
    assert "run_protein_q" in res.psms.columns
