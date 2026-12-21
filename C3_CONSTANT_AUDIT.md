# CUPELLA 0.4.0 — Constant-Cliff Audit (`C3`)

CUPELLA exposes zero user-facing tuning knobs, though it is not literally constant-free. Below is the AST/C++ literal inventory and `0.5x / 2x` perturbation sweeps covering 51 key algorithmic constants (out of 1,027 Python and 1,554 C++20 non-trivial inline literals) on `src_sha256 = ae2f43e6a944ec28537953551015a2dedaa881c0bba0501b71f7bd82b3841da2`.

## 1. Literal Inventory Summary

- **Python named constants:** 17
- **Python non-trivial inline literals:** 1,027
- **C++20 `constexpr` constants:** 94
- **C++20 non-trivial inline literals:** 1,554
- **Open constants remaining:** **10** (**4** `CLIFF/HEURISTIC`: `ms2_rho_ref`, `ms2_rho_mult` ceiling, `pre_tol` multiplier, `rt_w_coel`; plus **6** swept hand-set seed-path constants: `rt_w_rank`, `rt_clip`, `n_anch_thr`, `n_pos_thr`, `n_min_pos`, `n_min_neg`).
- **Eliminated in 0.3.1:** `max_fit_neg = 400,000` (now `0`, retaining all outer-fold negatives); Pass-2 full-run binary seed switch (per-fold `tr_best` negative-set selection remains at `engine.py:1635`) (replaced by dual `delta_rank_peak` + in-fold union).
- **Flattened in 0.3.1:** On `HeLa 0.5h` (where Round 0 has 67 anchors), `n_anch_thr = 40` dropped from a `+7.2%` cliff in 0.3.0 to **`-0.81%`** (`HARMLESS_FLAT`), and `n_pos_thr = 30` dropped from `-4.6%` to **`-0.79%`** (`HARMLESS_FLAT`). Both remain listed among the 6 open seed-path constants until replaced by continuous posterior weights.
- **Inner-OOF & RT-tail literals (10 total; 0.3.2 updates `inner_lr = 0.20`, `inner_div = 4` — 0 new cliffs, all `HARMLESS_FLAT` or `INFRA/TILE`):** `inner_lr = 0.20`, `inner_div = 4`, `rel_tol = 0.005`, `qtail_pct = 99.5`, `oof_max = 4` (binding 4-round budget), `rt_tail_min_n = 200`, `inner_min_pos = 100`, `inner_min_neg = 250`, `inner_min_pos_new = 200`, and `inner_iter_floor = 100` (max swing `<= 1.46%` (`HARMLESS_FLAT` threshold: max `0.5x/2x` swing `<= 2.0%`; `CLIFF/HEURISTIC`: `> 2.0%`) across `0.5x / 2x`).

- **New 0.4.0 literals (5 algorithmic + 2 infra; 0 new cliffs):** `rdev_exc2_thr = ln(2)`, `rdev_clip = 10.0`, `sa_bucket_shift = 1` (global scan shift; identical to `0/2/6` since `apex_scan_idx` jumps by ~32–120 scans/cycle), `sa_gap_clip = 20.0`, and `tail_cap_mult = 16.0` (max swing `1.32%` on SWATH `tail_cap_mult`; `HARMLESS_FLAT`). Infrastructure-only: `4096` stride fingerprint (`_hgb_unique_base_cols`, always confirmed by full-column `np.array_equal`, `0.0` math effect) and `262144` chunk size (`_gather_hgb_xy`, `0.0` math effect).

## 2. Master Classification Table (51 Swept Constants; 10 Open)

Reference 1x baselines — `[0.3.1]`: DDA 2 fmol 8,644/38 PSMs, *E. coli* 6-frag 9,861/44 pf precs, Mouse Cortex 69,785/120 pf precs, HeLa 0.5h 33,212/27 pf precs, SWATH Kidney 14,259/21 pf precs; `[0.3.2]`: *E. coli* 6-frag 9,828/45 pf precs, Mouse Cortex 69,880/133 pf precs, SWATH Kidney 14,052/26 pf precs; `[0.4.0]`: *E. coli* 6-frag 9,882/46 pf precs, Mouse Cortex 70,131/109 pf precs, SWATH Kidney 14,846/32 pf precs.

| Constant / Rule | Location | Value | Perturbation sweep (`0.5x / 1x / 2x` or ablation) | Class | Status / Note |
|---|---|---|---|---|---|
| `ms2_rho_ref` | `src/cupella/engine.py:2593` | 2.5e5 | Clip-saturated on *E. coli*; active on HeLa (mult 5.4..6.9) | `CLIFF/HEURISTIC` | **OPEN (1/10)** — needs C++ XIC density |
| `ms2_rho_mult` ceil | `src/cupella/engine.py:2593` | 9.0 | `[0.2.0]` *E. coli* 6f: 4.5 -> 9,367 (-3.5%), 9.0 -> 9,707, 18.0 -> 9,741 | `CLIFF/HEURISTIC` | **OPEN (2/10)** — coupled with `ms2_rho_ref` |
| `pre_tol` mult | `src/cupella/calibration.py:132` | clip(6*sig, 4, 40) | `[0.2.0]` 3.5*sig loses -1,480 PSMs; 8*sig spikes sulfation 12->23 | `CLIFF/HEURISTIC` | **OPEN (3/10)** — Student-t min-tau regressed open DDA |
| `rt_w_coel` | `src/cupella/engine.py:1372` | 0.1 | `[0.3.0]` SWATH: 0.05 10,828/87 · 0.1 10,174/88 · 0.2 11,786/99 (+15.8%) | `CLIFF/HEURISTIC` | **OPEN (4/10)** — Pass-1 coel RT weight |
| `rt_w_rank` | `src/cupella/engine.py:1357` | 1.5 | `[0.3.0]` *E. coli* 6f: 0.75 9,700 · 1.5 9,713 · 3.0 9,690 (±0.24%) | `HARMLESS_FLAT` | **OPEN (5/10)** — seed-path target |
| `rt_clip` | `src/cupella/engine.py:1357` | 12.0 | `[0.3.0]` *E. coli* 6f: 6 9,703 · 12 9,713 · 24 9,713 (±0.10%) | `HARMLESS_FLAT` | **OPEN (6/10)** — seed-path target |
| `n_anch_thr` | `src/cupella/engine.py:1388` | 40 | `[0.3.1]` HeLa 0.5h: 20 33,212 · 40 33,212 · 80 32,942 (-0.81%) | `HARMLESS_FLAT` | **OPEN (7/10)** — flattened from +7.2% |
| `n_pos_thr` | `src/cupella/engine.py:1424` | 30 | `[0.3.1]` HeLa 0.5h: 15 33,212 · 30 33,212 · 60 32,948 (-0.79%) | `HARMLESS_FLAT` | **OPEN (8/10)** — flattened from -4.6% |
| `n_min_pos` | `src/cupella/engine.py:1427` | 15 | `[0.3.0]` HeLa 0.5h & 1h: 8 / 15 / 30 all 0.00% | `INFRA/TILE` | **OPEN (9/10)** — Pass-1 abstention floor |
| `n_min_neg` | `src/cupella/engine.py:1427` | 50 | `[0.3.0]` HeLa 0.5h & 1h: 25 / 50 / 100 all 0.00% | `INFRA/TILE` | **OPEN (10/10)** — Pass-1 abstention floor |
| `inner_lr` | `src/cupella/engine.py:1901` | 0.20 | `[0.3.2]` e6: 0.10 9,760 (-0.69%), 0.40 9,858 (+0.31%); Mouse: 0.10 69,270 (-0.87%), 0.40 70,070 (+0.27%) | `HARMLESS_FLAT` | Iso-budget with `inner_div=4` (`lr*n=30`) |
| `inner_div` | `src/cupella/engine.py:1877` | 4 | `[0.3.2]` e6: 2 9,872 (+0.45%), 8 9,835 (+0.07%); Mouse: 2 70,100 (+0.31%), 8 69,654 (-0.32%) | `HARMLESS_FLAT` | Iso-budget inner tree divisor `_best_it//4` |
| `rel_tol` | `src/cupella/engine.py:1939` | 0.005 | `[0.3.1]` e6: 0.0025 +0.00%, 0.01 +0.21%; Mouse: 0.0025 +0.00%, 0.01 -0.13% | `HARMLESS_FLAT` | Inner-OOF self-stopping relative gain |
| `qtail_pct` | `src/cupella/engine.py:1101` | 99.5 | `[0.3.1]` e6: 99.0 +0.00%, 99.9 +0.01%; Mouse: 99.0 -0.50%, 99.9 -0.02% | `HARMLESS_FLAT` | Anchor-tail OOF RT residual quantile |
| `oof_max` | `src/cupella/engine.py:1879` | 4 rounds (`range(1,5)`) | `[0.3.1]` e6: 2 -0.46%, 7 -0.24%; Mouse: 2 -0.65%, 7 +0.05% | `HARMLESS_FLAT` | **Binding 4-round budget** (55/60 folds hit 4 in 0.4.0; `range(1,8)` runs 4–6) |
| `rt_tail_min_n` | `src/cupella/engine.py:1076` | 200 | `[0.3.1]` SWATH: 100 14,259 (+0.00%), 400 14,051 (-1.46%); HeLa 0.5h: 100/400 33,212 (0.00%) | `HARMLESS_FLAT` | Min anchors for `tail_half_min` (also lines 1101, 1104) |
| `inner_min_pos` | `src/cupella/engine.py:1889` | 100 | `[0.3.1]` e6: 50/200 9,861 (0.00%); SWATH: 200 14,259 (0.00%) | `INFRA/TILE` | Min inner-fold training positives |
| `inner_min_neg` | `src/cupella/engine.py:1889` | 250 | `[0.3.1]` e6: 125/500 9,861 (0.00%) | `INFRA/TILE` | Min inner-fold training negatives |
| `inner_min_pos_new` | `src/cupella/engine.py:1925` | 200 | `[0.3.1]` e6: 100/400 9,861 (0.00%); SWATH: 400 14,259 (0.00%) | `INFRA/TILE` | Min inner-OOF 1% positives to advance |
| `inner_iter_floor` | `src/cupella/engine.py:1877` | 100 | `[0.3.2]` e6: 50 9,854 (+0.26%), 200 9,850 (+0.22%); Mouse: 50 69,880 (0.00%), 200 69,976 (+0.14%) | `HARMLESS_FLAT` | Inner-OOF tree-count floor `max(100, _best_it//4)` |
| `w_thr` Occam | `src/cupella/fdr.py:441` | 0.50 | `[0.3.0-r5]` HeLa 2h: 0.25 6,336 · 0.50 6,318 · 0.75 6,268 | `DERIVED` | Exact Bayes 0–1 MAP boundary |
| `m` decoys | `src/cupella/engine.py` | 3 | Exact Multi-Knockoff+ `1/(1+m)` | `DERIVED` | Structural resolution |
| `K` CV folds | `src/cupella/fdr.py:157` | 3 / 5 | 3-fold rescoring; 5-fold PG-disjoint OOF PAVA | `INFRA/TILE` | Deterministic SplitMix64 partition |
| `IRLS max_iter` | `src/cupella/engine.py:1743` | 50 | Early-stops at Newton tolerance | `INFRA/TILE` | Eliminates IRLS `converged=false` |
| `HGB z_thr` | `src/cupella/engine.py:1848` | 2.0 | `[0.3.0-r7]` *E. coli* 6f: 1.0 9,708 · 2.0 9,664 · 4.0 9,683 | `HARMLESS_FLAT` | Paired balanced-deviance SE stop |
| `HGB cap` | `src/cupella/engine.py:1848` | 600 | `[0.3.0-r7]` HeLa 0.5h 6f: 300 28,581 · 600 28,694 · 1,200 28,775 (0.4%) | `HARMLESS_FLAT` | **Binding runtime ceiling** (`hgb_cap_hit`) |
| `lib_ridge lam` | `src/cupella/_core/lib_core.hpp:282` | max(10.0, 1e-4*n) | Prevents singular 124-param probit Ridge | `INFRA/TILE` | Scales linearly with `n` |
| `lib_prior` | `src/cupella/_core/lib_core.hpp:564` | 20.0 | `[0.3.0-r5]` *E. coli* 12f: 10 9,826 · 20 9,823 · 40 9,785 (±0.39%) | `HARMLESS_FLAT` | Decoy Dirichlet pseudo-count |
| `decoy att` | `src/cupella/_core/lib_core.hpp:692` | 24 / 28 / 40 / 56 | `[0.3.0-r5]` *E. coli* 12f: 12 9,755 · 24 9,823 · 48 9,690 (±1.35%) | `HARMLESS_FLAT` | Collision-free retry ladder |
| `DDA K0` | `src/cupella/_core/dda_core.hpp:1432` | 48 | `[0.3.0]` Cond. A: 24 63,711 · 48 63,717 · 96 63,715 (±0.009%) | `INFRA/TILE` | Initial exact heap warm-up |
| `DDA ub_w` | `src/cupella/_core/dda_core.hpp:1432` | 0.45 / 0.70 / 0.85 | `[0.3.0]` Cond. A: 0.5x 63,629 · 1x 63,717 · 1.5x 63,754 (±0.14%) | `HARMLESS_FLAT` | Upper-bound weights for `spec_z` |
| `MBR alpha_cand` | `src/cupella/engine.py:2045` | 0.15 | `[0.3.0]` 1/25 Gamma: 0.075 2,391 · 0.15 2,390 · 0.30 2,386 | `HARMLESS_FLAT` | T/D-symmetric MBR candidate cutoff |
| `MBR hw_floor` | `src/cupella/engine.py:2045` | 0.35 min | `[0.3.0]` 1/25 Gamma: 0.175 2,382 · 0.35 2,390 · 0.70 2,389 | `HARMLESS_FLAT` | Minimum RT transfer half-window |
| `MBR HGB l2` | `src/cupella/engine.py:2045` | 20.0 | `[0.3.0]` 1/25 Gamma: 10 2,389 · 20 2,390 · 40 2,389 | `HARMLESS_FLAT` | MBR HGB L2 leaf regularization |
| `MBR HGB iter` | `src/cupella/engine.py:2045` | 250 | `[0.3.0]` 1/25 Gamma: 125 2,382 · 250 2,390 · 500 2,390 | `HARMLESS_FLAT` | MBR HGB tree count |
| `MBR anchors` | `src/cupella/engine.py:2045` | 40 / 20 | `[0.3.0]` 1/25 Gamma: 0.5x/1x/2x all 2,390 (0.00%) | `INFRA/TILE` | Minimum alignment anchors |
| `MBR cand_gates` | `src/cupella/engine.py:2045` | 100 / 30 / 50 | `[0.3.0]` 1/25 Gamma: 0.5x/1x/2x all 2,390 (0.00%) | `INFRA/TILE` | Minimum MBR training counts |
| `MBR max_depth` | `src/cupella/engine.py:2045` | 5 | `[0.3.0]` 1/25 Gamma: 3 2,385 · 5 2,390 · 10 2,390 (±0.21%) | `HARMLESS_FLAT` | MBR HGB tree depth |
| `quant delta` | `src/cupella/quant.py:150` | 0.01 | `[0.3.0]` HYE4 & Gamma: ±0.003 medians/IQRs | `HARMLESS_FLAT` | Relative SNR noise-sliver scale |
| `quant c_neg` | `src/cupella/quant.py:150` | 0.50 | `[0.3.0]` HYE4 E IQR: 0.25 0.624 · 0.50 0.601 · 1.00 0.602 | `HARMLESS_FLAT` | Asymmetric Cauchy lower-tail weight |
| `quant cap_mult` | `src/cupella/quant.py:150` | 4.0 | `[0.3.0]` HYE4 E IQR: 2.0 0.612 · 4.0 0.601 · 8.0 0.608 | `HARMLESS_FLAT` | Hyperbolic run-sum saturation cap |
| `quant gamma_miss` | `src/cupella/quant.py:150` | 0.25 | `[0.3.0]` HYE4 E med -1.916/-1.981/-2.044 | `HARMLESS_FLAT` | Missing-fragment EB prior weight |
| `PTM PRIOR_NU` | `src/cupella/_core/ptm_core.hpp:408` | `{0, 20, 20, 20, 20, 20, 20, 10}` | `[0.2.0]` 0.5x 227@0.0088 · 2.0x 223@0.0090 | `HARMLESS_FLAT` | Per-channel Beta pseudo-counts |
| `PTM PRIOR_K0` | `src/cupella/_core/ptm_core.hpp:409` | 10.0 | `[0.2.0]` Weak background channel prior | `HARMLESS_FLAT` | Background channel pseudo-count |
| `DDA comb_xcorr_w` | `src/cupella/engine.py` | 1.0 | `[0.2.0]` 0.5x 8,612 · 2.0x 8,660 | `HARMLESS_FLAT` | Composite initial ranking weight |
| `output_max_q` | `src/cupella/engine.py:73` | max(fdr, 0.05) | Default TSV export filter (OR-filter in DIA, PR #9) | `INFRA/TILE` | Output-only; in-memory untouched |
| `rdev_exc2_thr` | `src/cupella/_core/dia_core.hpp:1935` | 0.6931 (`ln 2`) | `[0.4.0]` e6: 0.347 9,948 (+0.67%), 1.386 9,904 (+0.22%); Mouse: 0.347 70,192 (+0.09%), 1.386 70,250 (+0.17%) | `HARMLESS_FLAT` | 2x fragment-excess threshold |
| `rdev_clip` | `src/cupella/_core/dia_core.hpp:1932` | 10.0 | `[0.4.0]` e6: 5 9,919 (+0.37%), 20 9,874 (-0.08%); Mouse: 5 70,168 (+0.05%), 20 70,197 (+0.09%) | `HARMLESS_FLAT` | Log-ratio excess/deficit/skew clamp |
| `sa_bucket_shift` | `src/cupella/_core/dia_core.hpp:2148` | 1 (`>> 1`) | `[0.4.0]` e6: 0/2/6 all 9,882 (0.00%); Mouse: 0/2 both 70,131 (0.00%) | `INFRA/TILE` | Global scan index; `>> 1` = exact same-cycle scan |
| `sa_gap_clip` | `src/cupella/_core/dia_core.hpp:2188` | 20.0 | `[0.4.0]` e6: 10 9,850 (-0.32%), 40 9,969 (+0.88%); Mouse: 10 70,301 (+0.24%), 40 70,225 (+0.13%) | `HARMLESS_FLAT` | Same-apex score-gap clamp |
| `tail_cap_mult` | `src/cupella/engine.py:1076` | 16.0 | `[0.4.0]` e6: 8/32 9,882 (0.00%); Mouse: 8 70,220 (+0.13%), 32 70,131 (0.00%); SWATH: 8 15,042 (+1.32%), 32 14,846 (0.00%) | `HARMLESS_FLAT` | Caps 1% gross RT outliers (also lines 1101, 1104) |
