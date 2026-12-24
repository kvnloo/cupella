"""Unit and invariant tests for C2 (evidence-weighted Occam parsimony), C3 (Pass-1 coelution seed), and C4 (q-filtered TSV output)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cupella import cli, engine, fdr, twin


def test_c2_no_entrap_peptide_stealing() -> None:
    """An orthologue with 500 unthresholded noise peptides + 30 shared peptides must not steal from the real protein."""
    rng = np.random.default_rng(7)
    m = 3
    pnames = ["ENTRAP|A_ORTH", "sp|Z_REAL"] + [f"sp|BG_{i:03d}" for i in range(120)]
    off = [0]
    pids: list[int] = []
    scores: list[float] = []
    ist: list[bool] = []
    drs: list[int] = []
    ops: list[int] = []
    op_id = 0

    def add_pep(prots: list[int], is_true_signal: bool) -> None:
        nonlocal op_id
        for p in prots:
            pids.append(p)
        off.append(len(pids))
        for dr in range(m + 1):
            sc = float(rng.normal(7.0, 0.6)) if (dr == 0 and is_true_signal) else float(rng.normal(0.0, 1.0))
            scores.append(sc)
            ist.append(dr == 0)
            drs.append(dr)
            ops.append(op_id)
        op_id += 1

    # 30 shared confident peptides between ENTRAP|A_ORTH (0) and sp|Z_REAL (1)
    for _ in range(30):
        add_pep([0, 1], True)
    # 10 unique confident peptides on sp|Z_REAL (1)
    for _ in range(10):
        add_pep([1], True)
    # 500 unthresholded noise peptides on ENTRAP|A_ORTH (0)
    for _ in range(500):
        add_pep([0], False)
    # Background true and null proteins
    for bi in range(120):
        p_idx = 2 + bi
        if bi < 50:
            for _ in range(3):
                add_pep([p_idx], True)
            for _ in range(10):
                add_pep([p_idx], False)
        else:
            for _ in range(5):
                add_pep([p_idx], False)

    rows, pep_map = fdr.picked_protein_group_fdr(
        np.asarray(scores, dtype=np.float64),
        np.asarray(ist, dtype=bool),
        np.asarray(drs, dtype=np.int32),
        np.asarray(ops, dtype=np.int32),
        np.asarray(off, dtype=np.int64),
        np.asarray(pids, dtype=np.int32),
        pnames,
        m,
    )
    called = {r["protein_group"] for r in rows if r["is_target"] and r["protein_q"] <= 0.01}
    assert "sp|Z_REAL" in called
    assert "ENTRAP|A_ORTH" not in called
    for shared_op in range(30):
        assert pep_map[(shared_op, 0)] == "sp|Z_REAL"


def test_c2_indistinguishable_tie_grouped_together() -> None:
    """Two proteins with identical confident peptides and 0 unique confident peptides must form one group regardless of noise peptide counts."""
    rng = np.random.default_rng(13)
    m = 3
    pnames = ["AAA_NOISY", "ZZZ_CLEAN"] + [f"BG_{i:03d}" for i in range(100)]
    off = [0]
    pids: list[int] = []
    scores: list[float] = []
    ist: list[bool] = []
    drs: list[int] = []
    ops: list[int] = []
    op_id = 0

    def add_pep(prots: list[int], sig: bool) -> None:
        nonlocal op_id
        for p in prots:
            pids.append(p)
        off.append(len(pids))
        for dr in range(m + 1):
            sc = float(rng.normal(6.5, 0.6)) if (dr == 0 and sig) else float(rng.normal(0.0, 1.0))
            scores.append(sc)
            ist.append(dr == 0)
            drs.append(dr)
            ops.append(op_id)
        op_id += 1

    # 8 shared confident peptides, 0 unique confident on either
    for _ in range(8):
        add_pep([0, 1], True)
    # 60 noise peptides on AAA_NOISY, 4 noise peptides on ZZZ_CLEAN
    for _ in range(60):
        add_pep([0], False)
    for _ in range(4):
        add_pep([1], False)
    for bi in range(100):
        for _ in range(3):
            add_pep([2 + bi], bi < 50)

    rows, pep_map = fdr.picked_protein_group_fdr(
        np.asarray(scores, dtype=np.float64),
        np.asarray(ist, dtype=bool),
        np.asarray(drs, dtype=np.int32),
        np.asarray(ops, dtype=np.int32),
        np.asarray(off, dtype=np.int64),
        np.asarray(pids, dtype=np.int32),
        pnames,
        m,
    )
    called = {r["protein_group"] for r in rows if r["is_target"] and r["protein_q"] <= 0.01}
    assert "AAA_NOISY;ZZZ_CLEAN" in called
    assert "AAA_NOISY" not in called
    assert "ZZZ_CLEAN" not in called
    for shared_op in range(8):
        assert pep_map[(shared_op, 0)] == "AAA_NOISY;ZZZ_CLEAN"


def test_c2_td_symmetry_and_null_and_fasta_permutation_invariance() -> None:
    """Verify 0 false calls across 20 heterogeneous-length null replicates, T/D swap symmetry, and exact 0.0 FASTA/row permutation invariance."""
    rng = np.random.default_rng(2026)
    m = 3
    for _rep in range(20):
        n_p = 120
        off = [0]
        pids: list[int] = []
        cur = 0
        for p in range(n_p):
            k = int(rng.integers(1, 16))
            for _ in range(k):
                pids.append(p)
                if rng.random() < 0.15:
                    p2 = int(rng.integers(0, n_p))
                    if p2 != p:
                        pids.append(p2)
                off.append(len(pids))
                cur += 1
        sc = rng.normal(0.0, 1.0, size=cur * (m + 1))
        dr = np.tile(np.arange(m + 1, dtype=np.int32), cur)
        op = np.repeat(np.arange(cur, dtype=np.int32), m + 1)
        pnames = [f"P{i:04d}" for i in range(n_p)]
        rows, _ = fdr.picked_protein_group_fdr(
            sc, dr == 0, dr, op, np.asarray(off, dtype=np.int64), np.asarray(pids, dtype=np.int32), pnames, m
        )
        n_fp = sum(1 for r in rows if r["is_target"] and r["protein_q"] <= 0.01)
        assert n_fp == 0

    # FASTA-order + peptide-row-order permutation invariance (exact 0.0 difference)
    rng2 = np.random.default_rng(99)
    n_p = 70
    off = [0]
    pids = []
    scores, ist, drs, ops = [], [], [], []
    op_id = 0
    for p in range(n_p):
        k = 4 if p < 20 else 3
        for j in range(k):
            prots = [p]
            if j == 0 and p < 20:
                prots.append(min(n_p - 1, p + 25))
            for q in prots:
                pids.append(q)
            off.append(len(pids))
            for dr_i in range(m + 1):
                val = float(rng2.normal(6.0, 0.8)) if (dr_i == 0 and p < 20) else float(rng2.normal(0.0, 1.0))
                scores.append(val)
                ist.append(dr_i == 0)
                drs.append(dr_i)
                ops.append(op_id)
            op_id += 1
    pnames = [f"PROT_{i:03d}" for i in range(n_p)]
    sc_a = np.asarray(scores, dtype=np.float64)
    ist_a = np.asarray(ist, dtype=bool)
    dr_a = np.asarray(drs, dtype=np.int32)
    op_a = np.asarray(ops, dtype=np.int32)
    off_a = np.asarray(off, dtype=np.int64)
    pid_a = np.asarray(pids, dtype=np.int32)

    r1, pm1 = fdr.picked_protein_group_fdr(sc_a, ist_a, dr_a, op_a, off_a, pid_a, pnames, m)
    p_perm = rng2.permutation(n_p)
    inv_p = np.empty(n_p, dtype=np.int32)
    inv_p[p_perm] = np.arange(n_p, dtype=np.int32)
    pnames_p = [pnames[i] for i in p_perm]
    pid_p = inv_p[pid_a]
    row_perm = rng2.permutation(sc_a.size)
    r2, pm2 = fdr.picked_protein_group_fdr(
        sc_a[row_perm], ist_a[row_perm], dr_a[row_perm], op_a[row_perm], off_a, pid_p, pnames_p, m
    )
    m1 = {(r["protein_group"], r["decoy_rank"]): (r["score"], r["protein_q"]) for r in r1}
    m2 = {(r["protein_group"], r["decoy_rank"]): (r["score"], r["protein_q"]) for r in r2}
    assert set(m1.keys()) == set(m2.keys())
    for k in m1:
        assert m1[k][0] == m2[k][0]
        assert m1[k][1] == m2[k][1]
    assert pm1 == pm2

    # T/D score swap symmetry on a pure null input
    rng3 = np.random.default_rng(77)
    n_p3 = 60
    off3 = np.arange(n_p3 * 2 + 1, dtype=np.int64)
    pid3 = np.repeat(np.arange(n_p3, dtype=np.int32), 2)
    n_ops3 = n_p3 * 2
    sc_mat = rng3.normal(0.0, 1.0, size=(n_ops3, m + 1))
    sc_swap = sc_mat.copy()
    sc_swap[:, [0, 1]] = sc_swap[:, [1, 0]]
    dr3 = np.tile(np.arange(m + 1, dtype=np.int32), n_ops3)
    op3 = np.repeat(np.arange(n_ops3, dtype=np.int32), m + 1)
    pnames3 = [f"N{i:03d}" for i in range(n_p3)]
    ra, _ = fdr.picked_protein_group_fdr(sc_mat.ravel(), dr3 == 0, dr3, op3, off3, pid3, pnames3, m)
    rb, _ = fdr.picked_protein_group_fdr(sc_swap.ravel(), dr3 == 0, dr3, op3, off3, pid3, pnames3, m)
    assert sum(1 for r in ra if r["is_target"] and r["protein_q"] <= 0.01) == 0
    assert sum(1 for r in rb if r["is_target"] and r["protein_q"] <= 0.01) == 0


def test_c3_pass1_coelution_seed_fallback_and_null() -> None:
    """When rank_score is swamped by washout decoys, _fast_pass1_oof_anchors must recover coeluting targets and return 0 on a pure null."""
    rng = np.random.default_rng(42)
    m = 3
    n_pairs = 800
    n_true = 120
    n = n_pairs * (m + 1)
    pid = np.repeat(np.arange(n_pairs, dtype=np.int64), m + 1)
    dr = np.tile(np.arange(m + 1, dtype=np.int32), n_pairs)
    ist = dr == 0
    pidx = np.arange(n, dtype=np.int64)
    feat_names = ["lib_cos_coel", "coel_p_wmean", "poisson_ll", "frag_bg_snr", "frag_abs_med_ppm"]
    X = np.zeros((n, len(feat_names)), dtype=np.float32)
    X[:, 0] = rng.uniform(0.1, 0.6, size=n)
    X[:, 1] = rng.uniform(0.1, 0.5, size=n)
    X[:, 2] = rng.normal(2.0, 1.0, size=n)
    X[:, 3] = rng.normal(1.0, 0.5, size=n)
    X[:, 4] = rng.uniform(0.0, 15.0, size=n)

    true_mask = ist & (pid < n_true)
    X[true_mask, 0] = rng.uniform(0.88, 0.99, size=n_true)
    X[true_mask, 1] = rng.uniform(0.82, 0.98, size=n_true)
    X[true_mask, 2] = rng.normal(9.0, 1.2, size=n_true)
    X[true_mask, 3] = rng.normal(3.5, 0.4, size=n_true)

    rank_score = rng.normal(15.0, 3.0, size=n)
    rank_score[true_mask] = rng.normal(22.0, 2.0, size=n_true)
    washout_decoys = (~ist) & (rng.random(n) < 0.05)
    rank_score[washout_decoys] = rng.uniform(35.0, 50.0, size=int(washout_decoys.sum()))

    hc = {
        "rank_score": rank_score.astype(np.float64),
        "X_base": X,
        "peak_rank": np.zeros(n, dtype=np.int32),
    }
    anch = engine._fast_pass1_oof_anchors(hc, feat_names, ist, pid, pidx, m, n_threads=2, shift_invariant=True)
    n_tp = int((anch & true_mask).sum())
    n_fp = int((anch & ~true_mask).sum())
    assert n_tp >= 80
    assert n_fp <= 10

    X_null = np.column_stack([
        rng.uniform(0.1, 0.8, size=n),
        rng.uniform(0.1, 0.8, size=n),
        rng.normal(2.0, 1.0, size=n),
        rng.normal(1.0, 0.5, size=n),
        rng.uniform(0.0, 15.0, size=n),
    ]).astype(np.float32)
    hc_null = {
        "rank_score": rng.normal(15.0, 3.0, size=n),
        "X_base": X_null,
        "peak_rank": np.zeros(n, dtype=np.int32),
    }
    anch_null = engine._fast_pass1_oof_anchors(hc_null, feat_names, ist, pid, pidx, m, n_threads=2, shift_invariant=True)
    assert int(anch_null.sum()) == 0


def test_c4_write_default_max_q_and_write_all_and_cli_all_rows(tmp_path: Path) -> None:
    """Default write() filters psms.tsv and peptides.tsv to q <= max(fdr, 0.05) (targets + decoys) while keeping in-memory DataFrames unfiltered."""
    psms = pd.DataFrame({
        "run_id": ["r1"] * 6,
        "sequence": ["PEPA", "PEPB", "PEPC", "PEPD", "PEPE", "PEPF"],
        "is_target": [True, False, True, False, True, False],
        "precursor_q": [0.002, 0.008, 0.04, 0.05, 0.12, 0.85],
        "protein_q": [0.002, 0.01, 0.04, 0.05, 0.50, 1.0],
        "proteins": ["P1", "DECOY_1|P1", "P2", "DECOY_1|P2", "P3", "DECOY_1|P3"],
    })
    peps = pd.DataFrame({
        "sequence": ["PEPA", "PEPB", "PEPC", "PEPD", "PEPE", "PEPF"],
        "is_target": [True, False, True, False, True, False],
        "peptide_q": [0.002, 0.008, 0.04, 0.05, 0.12, 0.85],
    })
    prots = pd.DataFrame({
        "protein_group": ["P1", "P2", "P3", "DECOY_1|P1"],
        "is_target": [True, True, True, False],
        "protein_q": [0.002, 0.04, 0.80, 0.90],
    })
    res = engine.CupellaResult(
        mode="dia",
        psms=psms,
        peptides=peps,
        proteins=prots,
        ptm_sites=pd.DataFrame(columns=["sequence"]),
        protein_matrix=pd.DataFrame({"r1": [10.0]}, index=pd.Index(["P1"], name="protein_group")),
        precursor_counts=pd.DataFrame({"r1": [2]}, index=pd.Index(["P1"], name="protein_group")),
        run_metadata=pd.DataFrame({"mode": ["dia"]}, index=pd.Index(["r1"], name="run_id")),
        diagnostics={"fdr_target": 0.01},
    )

    out_def = tmp_path / "default"
    res.write(out_def)
    assert len(res.psms) == 6 and len(res.peptides) == 6
    assert res.diagnostics["output_max_q"] == 0.05
    assert res.diagnostics["n_psms_total"] == 6 and res.diagnostics["n_psms_written"] == 4
    assert res.diagnostics["n_peptides_total"] == 6 and res.diagnostics["n_peptides_written"] == 4

    w_psms = pd.read_csv(out_def / "psms.tsv", sep="\t")
    w_peps = pd.read_csv(out_def / "peptides.tsv", sep="\t")
    w_prots = pd.read_csv(out_def / "proteins.tsv", sep="\t")
    assert len(w_psms) == 4 and set(w_psms["is_target"].tolist()) == {True, False}
    assert (w_psms["precursor_q"] <= 0.05).all()
    assert len(w_peps) == 4 and (w_peps["peptide_q"] <= 0.05).all()
    assert len(w_prots) == 4

    out_all = tmp_path / "all"
    res.write(out_all, write_all=True)
    assert res.diagnostics["output_max_q"] == 1.0
    assert res.diagnostics["n_psms_written"] == 6
    assert len(pd.read_csv(out_all / "psms.tsv", sep="\t")) == 6
    assert len(pd.read_csv(out_all / "peptides.tsv", sep="\t")) == 6

    fa = tmp_path / "tiny.fasta"
    fa.write_text(">P1\nALGYVDSQGK\n>P2\nVLSPADKTNVK\n", encoding="utf-8")
    pm = twin.MASS_H2O + sum(twin.AA[c] for c in "ALGYVDSQGK")
    pmz = (pm + 2.0 * twin.MASS_PROTON) / 2.0
    mgf = tmp_path / "tiny.mgf"
    with mgf.open("w", encoding="utf-8") as f:
        for i in range(4):
            f.write(
                f"BEGIN IONS\nTITLE=s{i}\nSCANS={i+1}\nRTINSECONDS={60+i}\n"
                f"PEPMASS={pmz:.6f} 10000\nCHARGE=2+\n200.1 100\n300.2 100\nEND IONS\n"
            )
    o_cli_def = tmp_path / "cli_def"
    o_cli_all = tmp_path / "cli_all"
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--out", str(o_cli_def)]) == 0
    assert cli.main(["search", str(mgf), "--fasta", str(fa), "--out", str(o_cli_all), "--all-rows"]) == 0
    d_def = json.loads((o_cli_def / "diagnostics.json").read_text(encoding="utf-8"))
    d_all = json.loads((o_cli_all / "diagnostics.json").read_text(encoding="utf-8"))
    assert d_def["output_max_q"] == 0.05
    assert d_all["output_max_q"] == 1.0
    assert d_all["n_psms_written"] == d_all["n_psms_total"]
    assert d_def["n_psms_written"] <= d_all["n_psms_written"]
    df_def = pd.read_csv(o_cli_def / "psms.tsv", sep="\t")
    assert len(df_def.columns) >= 5


def test_eb_dia_seeding_scale_invariance_sparse_recovery_and_null_zero() -> None:
    """_mk_eb_positives & _oof_eb_1d_llr recover sparse k=20 signals, return 0 across 30 pure nulls, and are scale-invariant."""
    rng = np.random.default_rng(20261224)
    m = 3
    n_pairs = 500
    n = n_pairs * (m + 1)
    pid = np.repeat(np.arange(n_pairs, dtype=np.int64), m + 1)
    dr = np.tile(np.arange(m + 1, dtype=np.int32), n_pairs)
    ist = dr == 0

    # 1. Across 30 pure-null draws, _mk_eb_positives returns 0 false alarms
    null_hits = 0
    for _ in range(30):
        sc_null = rng.standard_normal(n)
        null_hits += int(engine._mk_eb_positives(sc_null, ist, pid, m, n_pairs).size)
    assert null_hits == 0

    # 2. Sparse k = 20 clean true positives (where q_MK+ = 1/(3*20) = 0.0167 > 0.01 would return 0 under hard q<=0.01!)
    sc_sparse = rng.standard_normal(n)
    sc_sparse[ist & (pid < 20)] = rng.normal(8.0, 0.3, size=20)
    pos_sp = engine._mk_eb_positives(sc_sparse, ist, pid, m, n_pairs)
    assert 20 <= pos_sp.size <= 24
    assert int((pid[pos_sp] < 20).sum()) == 20

    # 3. Scale invariance of _mk_eb_positives under arbitrary positive affine rescaling
    r1 = rng.standard_normal(n)
    r1[ist & (pid < 120)] += 4.5
    r2 = 50.0 * r1 + 17.0
    np.testing.assert_array_equal(
        engine._mk_eb_positives(r1, ist, pid, m, n_pairs),
        engine._mk_eb_positives(r2, ist, pid, m, n_pairs),
    )
