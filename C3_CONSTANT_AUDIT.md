# CUPELLA 0.8.1 — Constant-Cliff Audit (`C3`)

CUPELLA exposes zero user-facing tuning knobs, though it is not literally constant-free. Audited on `src_sha256 = 4a6dc4692120011f33875326e27218d8ba2e0789cb4fb2c7a638ca301b94d030` (`HEAD:src = c6e58e66d67b5d4e8b2cb2c03b7acb648a536ea2`, 30 files under `src/`).

## 1. Literal Inventory & 0.8.0 Canonicalization Summary
- **Python uppercase named constants:** 29
- **Python non-trivial inline numeric literals (`!= 0, 1`):** 1,299
- **C++20 `constexpr` declarations:** 169
- **C++20 non-trivial inline numeric literals (`!= 0, 1`):** 2,524
- **Retired in 0.8.0 (8 of 9 formerly open constants):**
  1. `pre_tol` multiplier (`6.0`, formerly `CLIFF/HEURISTIC`) — replaced by Grenander-PAVA tail boundary `det_linalg::grenander_precursor_tol` (`src/cupella/_core/rt_net.hpp:1054`, bound at `src/cupella/_core/bindings.cpp:1715`, called at `src/cupella/calibration.py:148`, clamped to 4–40 ppm with `<20`-match parametric fallback, `0.5x/2x` flat `<= 0.82%`).
  2. `a4_min_unclaimed = 2` (formerly `CLIFF/HEURISTIC`) — replaced by zero-constant continuous `u*(2-u)` unclaimed-cosine weighting (`src/cupella/_core/dia_core.hpp:3187`).
  3. All 6 formerly open DIA seed-path constants (`rt_w_rank = 1.5`, `rt_clip = 12.0`, `n_anch_thr = 40`, `n_pos_thr = 30`, `n_min_pos = 15`, `n_min_neg = 50`) — retired via Sanov-KL / variance-matched Multi-Knockoff+ seeding (`src/cupella/engine.py:2019`) and empirical-Bayes DIA calibration.
- **Open constant cliffs remaining: 1 / 9.**

### Open Constant Cliffs (1)

| # | Name | Location | Value | Class | Sensitivity / Notes |
|---:|---|---|---:|---|---|
| 1 | `ms2_tol` Student-t `df` | `src/cupella/engine.py:3463` | 4 | `CLIFF/HEURISTIC` | SWATH `-8.1%` at `df=2`, `-7.4%` at `df=8`; kept over Grenander fragment tolerance to preserve >20k SWATH library-free precursors without a `-3.75%` 2x cliff. |

### Newly Audited 0.8.x Algorithmic Constants (`HARMLESS_FLAT`, `DERIVED`, `INFRA/GUARD`, & `UNSWEPT`)

| Name | Location | Value | Class | `0.5x / 2x` Sweep / Justification |
|---|---|---:|---|---|
| `rt_slope` (fallback RT scale) | `src/cupella/engine.py` | 1.0277 | `HARMLESS_FLAT` | `-0.3%` on *E. coli* LIB across `0.5x / 2x`. |
| Decoy-only competition cut (`med + 1.5 * MAD`) | `src/cupella/engine.py:299` | 1.5 (guard `n>=50`) | `HARMLESS_FLAT` | `0.0%` diff on *E. coli* LIB at `0.75` and `3.0`; decoy-only prevents enriched-window disablement. |
| Lowered tree-model gates (`outer`, `inner`, `new`) | `src/cupella/engine.py:2562`, `:2593` | 40/100, 20/50, 40 | `HARMLESS_FLAT` | `0.0%` diff on *E. coli* LIB vs. legacy 200/500, 100/250, 200; enables sparse-run rescoring. |
| Exact-mass positional-isomer m/z bin | `src/cupella/engine.py:299` | 0.01 Th (`round(pmz*100)`) | `DERIVED` | Absorbs float32 library rounding while staying 25x–400x below Deamidation / `Ox@M` / `Phospho` mass shifts; exact sequence preserves `I`/`L` ortholog competition. |
| Per-mod subgroup MK+ floor (`m=3`, `q<=0.01`) | `src/cupella/fdr.py` | `T >= 34` | `DERIVED` | Exact arithmetic of Barber-Candès `(1+D)/(3*T) <= 0.01`. |
| DDA unmix & spectrum-model constants (4) | `src/cupella/_core/unmix.hpp`, `spectrum_model.hpp` | `0.7`, etc. | `HARMLESS_FLAT` | All 4 swept `0.5x / 2x` -> `<= 1.03%`. |
| `det_grenander_precursor_tol` clamp & fallback | `src/cupella/calibration.py:148-149` | `4–40 ppm`, `n < 20` | `INFRA/GUARD` | Safety clamp and low-count parametric fallback around Grenander-PAVA tail boundary. |
| Library-free direct fragment-tol multipliers | `src/cupella/own_library.py:67,69` | `4.5` (ppm), `3.5` (Da) | `UNSWEPT` | Inherited sigma multipliers for direct-search calibration (`[10, 45]` ppm / `[0.30, 0.65]` Da); unswept in 0.8.0. |
| `SpecConvModel` min train/val peptides | `src/cupella/_core/spec_net.hpp:500` | `200 / 40` | `UNSWEPT` | Minimum training/validation peptides to fit C++20 intensity network; unswept in 0.8.0. |
| `RtConvModel` min train/val peptides | `src/cupella/_core/rt_net.hpp:567` | `256 / 32` | `UNSWEPT` | Minimum training/validation peptides to fit C++20 RT network; unswept in 0.8.0. |

---

## Historical 0.7.0 53-Constant Audit Table (Retained for Continuity; 8 Retired in 0.8.0 as Noted Above)

## 2. Master Classification Table (53 Swept Constants; 9 Open)

Reference 1x baselines — `[0.3.1]`: DDA 2 fmol 8,644/38 PSMs, *E. coli* 6-frag 9,861/44 pf precs, Mouse Cortex 69,785/120 pf precs, HeLa 0.5h 33,212/27 pf precs, SWATH Kidney 14,259/21 pf precs; `[0.3.2]`: *E. coli* 6-frag 9,828/45 pf precs, Mouse Cortex 69,880/133 pf precs, SWATH Kidney 14,052/26 pf precs; `[0.4.0]`: *E. coli* 6-frag 9,882/46 pf precs, Mouse Cortex 70,131/109 pf precs, SWATH Kidney 14,846/32 pf precs; `[0.5.0]`: *E. coli* 6-frag 10,019/46 pf precs, Mouse Cortex 70,537/120 pf precs, SWATH Kidney 14,979/25 pf precs.

| Constant / Rule | Location | Value | Perturbation sweep (`0.5x / 1x / 2x` or ablation) | Class | Status / Note |
|---|---|---|---|---|---|
| `pre_tol` mult | `src/cupella/calibration.py:139` | clip(6*sig, 4, 40) | `[0.2.0]` 3.5*sig loses -1,480 PSMs; 8*sig spikes sulfation 12->23 | `CLIFF/HEURISTIC` | **OPEN (1/9)** — Student-t min-tau regressed open DDA |
| `rt_w_rank` | `src/cupella/engine.py:1802` | 1.5 | `[0.5.0]` e6: 0.75 10,006 (-0.13%), 3.0 10,053 (+0.34%); SWATH: 0.75 14,786 (-1.29%), 3.0 15,113 (+0.89%) | `HARMLESS_FLAT` | **OPEN (4/9)** — shared by MAD-scaled coel |
| `rt_clip` | `src/cupella/engine.py:1802` | 12.0 | `[0.3.0]` *E. coli* 6f: 6 9,703 · 12 9,713 · 24 9,713 (±0.10%) | `HARMLESS_FLAT` | **OPEN (5/9)** — seed-path target |
| `n_anch_thr` | `src/cupella/engine.py:1836` | 40 | `[0.3.1]` HeLa 0.5h: 20 33,212 · 40 33,212 · 80 32,942 (-0.81%) | `HARMLESS_FLAT` | **OPEN (6/9)** — flattened from +7.2% |
| `n_pos_thr` | `src/cupella/engine.py:1872` | 30 | `[0.3.1]` HeLa 0.5h: 15 33,212 · 30 33,212 · 60 32,948 (-0.79%) | `HARMLESS_FLAT` | **OPEN (7/9)** — flattened from -4.6% |
| `n_min_pos` | `src/cupella/engine.py:1875` | 15 | `[0.3.0]` HeLa 0.5h & 1h: 8 / 15 / 30 all 0.00% | `INFRA/TILE` | **OPEN (8/9)** — Pass-1 abstention floor |
| `n_min_neg` | `src/cupella/engine.py:1875` | 50 | `[0.3.0]` HeLa 0.5h & 1h: 25 / 50 / 100 all 0.00% | `INFRA/TILE` | **OPEN (9/9)** — Pass-1 abstention floor |
| `inner_lr` | `src/cupella/engine.py:2276` | 0.20 | `[0.3.2]` e6: 0.10 9,760 (-0.69%), 0.40 9,858 (+0.31%); Mouse: 0.10 69,270 (-0.87%), 0.40 70,070 (+0.27%) | `HARMLESS_FLAT` | Iso-budget with `inner_div=4` (`lr*n=30`) |
| `inner_div` | `src/cupella/engine.py:2254` | 4 (`600//4=150`) | `[0.7.0]` e6: 100 trees 9,969 (-0.35%), 150 10,004, 300 10,031 (+0.27%) | `HARMLESS_FLAT` | Fixed inner OOF budget (`600 // 4 = 150`); outer early-stop runs after OOF |
| `rel_tol` | `src/cupella/engine.py:2308` | 0.005 | `[0.3.1]` e6: 0.0025 +0.00%, 0.01 +0.21%; Mouse: 0.0025 +0.00%, 0.01 -0.13% | `HARMLESS_FLAT` | Inner-OOF self-stopping relative gain |
| `qtail_pct` | `src/cupella/engine.py:1581` | 99.5 | `[0.3.1]` e6: 99.0 +0.00%, 99.9 +0.01%; Mouse: 99.0 -0.50%, 99.9 -0.02% | `HARMLESS_FLAT` | Anchor-tail OOF RT residual quantile |
| `oof_max` | `src/cupella/engine.py:2256` | 4 rounds (`range(1,5)`) | `[0.3.1]` e6: 2 -0.46%, 7 -0.24%; Mouse: 2 -0.65%, 7 +0.05% | `HARMLESS_FLAT` | **Binding 4-round budget** (59/60 folds hit 4 in 0.6.0; `range(1,8)` runs 4–6) |
| `rt_tail_min_n` | `src/cupella/engine.py:1556` | 200 | `[0.3.1]` SWATH: 100 14,259 (+0.00%), 400 14,051 (-1.46%); HeLa 0.5h: 100/400 33,212 (0.00%) | `HARMLESS_FLAT` | Min anchors for `tail_half_min` (also lines 1581, 1584) |
| `inner_min_pos` | `src/cupella/engine.py:2266` | 100 | `[0.3.1]` e6: 50/200 9,861 (0.00%); SWATH: 200 14,259 (0.00%) | `INFRA/TILE` | Min inner-fold training positives |
| `inner_min_neg` | `src/cupella/engine.py:2266` | 250 | `[0.3.1]` e6: 125/500 9,861 (0.00%) | `INFRA/TILE` | Min inner-fold training negatives |
| `inner_min_pos_new` | `src/cupella/engine.py:2294` | 200 | `[0.3.1]` e6: 100/400 9,861 (0.00%); SWATH: 400 14,259 (0.00%) | `INFRA/TILE` | Min inner-OOF 1% positives to advance |
| `inner_iter_floor` | `src/cupella/engine.py:2254` | removed (150) | `[0.7.0]` Floor `100` removed in 0.7.0; fixed `600 // 4 = 150` (100 trees -0.35% on e6) | `HARMLESS_FLAT` | Eliminated in 0.7.0 (`_in_iters = 600 // 4`) |
| `w_thr` Occam | `src/cupella/fdr.py:441` | 0.50 | `[0.3.0-r5]` HeLa 2h: 0.25 6,336 · 0.50 6,318 · 0.75 6,268 | `DERIVED` | Exact Bayes 0–1 MAP boundary |
| `m` decoys | `src/cupella/engine.py` | 3 | Exact Multi-Knockoff+ `1/(1+m)` | `DERIVED` | Structural resolution |
| `K` CV folds | `src/cupella/fdr.py:157` | 3 / 5 | 3-fold rescoring; 5-fold PG-disjoint OOF PAVA | `INFRA/TILE` | Deterministic SplitMix64 partition |
| `IRLS max_iter` | `src/cupella/engine.py:2194` | 50 | Early-stops at Newton tolerance | `INFRA/TILE` | Eliminates IRLS `converged=false` |
| `HGB z_thr` | `src/cupella/_core/hgb_core.hpp:1002` | 2.0 | `[0.3.0-r7]` *E. coli* 6f: 1.0 9,708 · 2.0 9,664 · 4.0 9,683 | `HARMLESS_FLAT` | Paired balanced-deviance SE stop |
| `HGB cap` | `src/cupella/engine.py:2329` | 600 | `[0.3.0-r7]` HeLa 0.5h 6f: 300 28,581 · 600 28,694 · 1,200 28,775 (0.4%) | `HARMLESS_FLAT` | **Binding runtime ceiling** (`hgb_cap_hit`) |
| `lib_ridge lam` | `src/cupella/_core/lib_core.hpp:282` | max(10.0, 1e-4*n) | Prevents singular 124-param probit Ridge | `INFRA/TILE` | Scales linearly with `n` |
| `lib_prior` | `src/cupella/_core/lib_core.hpp:564` | 20.0 | `[0.3.0-r5]` *E. coli* 12f: 10 9,826 · 20 9,823 · 40 9,785 (±0.39%) | `HARMLESS_FLAT` | Decoy Dirichlet pseudo-count |
| `decoy att` | `src/cupella/_core/lib_core.hpp:692` | 24 / 28 / 40 / 56 | `[0.3.0-r5]` *E. coli* 12f: 12 9,755 · 24 9,823 · 48 9,690 (±1.35%) | `HARMLESS_FLAT` | Collision-free retry ladder |
| `DDA K0` | `src/cupella/_core/dda_core.hpp:1401` | 48 | `[0.3.0]` Cond. A: 24 63,711 · 48 63,717 · 96 63,715 (±0.009%) | `INFRA/TILE` | Initial exact heap warm-up |
| `DDA ub_w` | `src/cupella/_core/dda_core.hpp:1401` | 0.45 / 0.70 / 0.85 | `[0.3.0]` Cond. A: 0.5x 63,629 · 1x 63,717 · 1.5x 63,754 (±0.14%) | `HARMLESS_FLAT` | Upper-bound weights for `spec_z` |
| `MBR alpha_cand` | `src/cupella/engine.py:2396` | 0.15 | `[0.3.0]` 1/25 Gamma: 0.075 2,391 · 0.15 2,390 · 0.30 2,386 | `HARMLESS_FLAT` | T/D-symmetric MBR candidate cutoff |
| `MBR hw_floor` | `src/cupella/engine.py:2396` | 0.35 min | `[0.3.0]` 1/25 Gamma: 0.175 2,382 · 0.35 2,390 · 0.70 2,389 | `HARMLESS_FLAT` | Minimum RT transfer half-window |
| `MBR HGB l2` | `src/cupella/engine.py:2396` | 20.0 | `[0.3.0]` 1/25 Gamma: 10 2,389 · 20 2,390 · 40 2,389 | `HARMLESS_FLAT` | MBR HGB L2 leaf regularization |
| `MBR HGB iter` | `src/cupella/engine.py:2396` | 250 | `[0.3.0]` 1/25 Gamma: 125 2,382 · 250 2,390 · 500 2,390 | `HARMLESS_FLAT` | MBR HGB tree count |
| `MBR anchors` | `src/cupella/engine.py:2396` | 40 / 20 | `[0.3.0]` 1/25 Gamma: 0.5x/1x/2x all 2,390 (0.00%) | `INFRA/TILE` | Minimum alignment anchors |
| `MBR cand_gates` | `src/cupella/engine.py:2396` | 100 / 30 / 50 | `[0.3.0]` 1/25 Gamma: 0.5x/1x/2x all 2,390 (0.00%) | `INFRA/TILE` | Minimum MBR training counts |
| `MBR max_depth` | `src/cupella/engine.py:2396` | 5 | `[0.3.0]` 1/25 Gamma: 3 2,385 · 5 2,390 · 10 2,390 (±0.21%) | `HARMLESS_FLAT` | MBR HGB tree depth |
| `quant delta` | `src/cupella/quant.py:150` | 0.01 | `[0.3.0]` HYE4 & Gamma: ±0.003 medians/IQRs | `HARMLESS_FLAT` | Relative SNR noise-sliver scale |
| `quant c_neg` | `src/cupella/quant.py:150` | 0.50 | `[0.3.0]` HYE4 E IQR: 0.25 0.624 · 0.50 0.601 · 1.00 0.602 | `HARMLESS_FLAT` | Asymmetric Cauchy lower-tail weight |
| `quant cap_mult` | `src/cupella/quant.py:150` | 4.0 | `[0.3.0]` HYE4 E IQR: 2.0 0.612 · 4.0 0.601 · 8.0 0.608 | `HARMLESS_FLAT` | Hyperbolic run-sum saturation cap |
| `quant gamma_miss` | `src/cupella/quant.py:150` | 0.25 | `[0.3.0]` HYE4 E med -1.916/-1.981/-2.044 | `HARMLESS_FLAT` | Missing-fragment EB prior weight |
| `PTM PRIOR_NU` | `src/cupella/_core/ptm_core.hpp:408` | `{0, 20, 20, 20, 20, 20, 20, 10}` | `[0.2.0]` 0.5x 227@0.0088 · 2.0x 223@0.0090 | `HARMLESS_FLAT` | Per-channel Beta pseudo-counts |
| `PTM PRIOR_K0` | `src/cupella/_core/ptm_core.hpp:409` | 10.0 | `[0.2.0]` Weak background channel prior | `HARMLESS_FLAT` | Background channel pseudo-count |
| `DDA comb_xcorr_w` | `src/cupella/engine.py` | 1.0 | `[0.2.0]` 0.5x 8,612 · 2.0x 8,660 | `HARMLESS_FLAT` | Composite initial ranking weight |
| `output_max_q` | `src/cupella/engine.py:74` | max(fdr, 0.05) | Default TSV export filter (OR-filter in DIA, PR #9) | `INFRA/TILE` | Output-only; in-memory untouched |
| `rdev_exc2_thr` | `src/cupella/_core/dia_core.hpp:1934` | 0.6931 (`ln 2`) | `[0.4.0]` e6: 0.347 9,948 (+0.67%), 1.386 9,904 (+0.22%); Mouse: 0.347 70,192 (+0.09%), 1.386 70,250 (+0.17%) | `HARMLESS_FLAT` | 2x fragment-excess threshold |
| `rdev_clip` | `src/cupella/_core/dia_core.hpp:1932` | 10.0 | `[0.4.0]` e6: 5 9,919 (+0.37%), 20 9,874 (-0.08%); Mouse: 5 70,168 (+0.05%), 20 70,197 (+0.09%) | `HARMLESS_FLAT` | Log-ratio excess/deficit/skew clamp |
| `sa_gap_clip` | `src/cupella/_core/dia_core.hpp:2194` | 20.0 | `[0.4.0]` e6: 10 9,850 (-0.32%), 40 9,969 (+0.88%); Mouse: 10 70,301 (+0.24%), 40 70,225 (+0.13%) | `HARMLESS_FLAT` | Same-apex score-gap clamp |
| `tail_cap_mult` | `src/cupella/engine.py:1556` | 16.0 | `[0.4.0]` e6: 8/32 9,882 (0.00%); Mouse: 8 70,220 (+0.13%), 32 70,131 (0.00%); SWATH: 8 15,042 (+1.32%), 32 14,846 (0.00%) | `HARMLESS_FLAT` | Caps 1% gross RT outliers (also lines 1581, 1584) |
| `ms2_tol t4 df` | `src/cupella/engine.py:3089` | 4 (`p0=3/8`) | `[0.5.0]` e6: df=2 9,881 (-1.38%), df=4 10,019, df=8 9,722 (-2.96%), noclip 10,019 (0.00%); SWATH: df=2 13,762 (-8.12%), df=4 14,979, df=8 13,875 (-7.37%), noclip 14,979 (0.00%) | `CLIFF/HEURISTIC` | **OPEN (2/9)** — `df=2/8` exceeds 2%; outer clip non-binding |
| `tmt_tol_da_cap` | `src/cupella/_core/bindings.cpp:1239` | 0.0025 Da | Physical half-gap of 6.32 mDa TMT10/TMTpro N/C doublet (`< 3.16 mDa`) | `DERIVED` | Exact isotopologue separation bound |
| `a4_min_unclaimed` | `src/cupella/engine.py:299` | 2 | `[0.6.0]` e6: 1 -> 10,106 (+0.77%), 2 -> 10,029, 3 -> 9,707 (-3.21%); SWATH: 1 -> 15,126 (+0.15%), 3 -> 15,092 (-0.07%) | `CLIFF/HEURISTIC` | **OPEN (3/9)** — newly swept in 0.6.0 (`minu=3` exceeds 2% on e6) |
| `a4_sc_cut_mad` | `src/cupella/engine.py:271` | 1.5 | `[0.6.0]` e6: 0.75 -> 10,029 (+0.00%), 3.0 -> 10,029 (+0.00%) | `HARMLESS_FLAT` | Closed (`0.00%` across 4x range) |
| `hgb_l2_reg` | `src/cupella/engine.py:2346` | 10.0 | `[0.6.0]` e6: 5 -> 10,015 (-0.14%), 20 -> 9,991 (-0.38%); SWATH: 5 -> 14,997 (-0.70%), 20 -> 15,129 (+0.17%) | `HARMLESS_FLAT` | Closed (<= 0.70% across 4x range) |
| `hgb_min_leaf` | `src/cupella/engine.py:2346` | 40 | `[0.6.0]` e6: 20 -> 10,002 (-0.27%), 80 -> 10,016 (-0.13%) | `HARMLESS_FLAT` | Closed (<= 0.27% across 4x range) |

