# CUPELLA 0.10.0 — Constant-Cliff Audit (`C3`)

CUPELLA exposes zero user-facing tuning knobs, though it is not literally constant-free. Audited on `src_sha256 = 9002156ebb870175b71bfccc6f9d0de68a7078264c47225622adca22c8408023` (`HEAD:src = b71a08a112df031d77de129a3d6c8004805a32ae`, 12 Python + 22 C++20 = 34 files under `src/`).

## 1. Literal Inventory & Canonicalization Summary
- **Python uppercase named constants:** 66 (all-scope constant assignments; 58 module-level uppercase names across `src/cupella/*.py`)
- **Retired in 0.8.0 (8 of 9 formerly open constants):**
  1. `pre_tol` multiplier (`6.0`, formerly `CLIFF/HEURISTIC`) — replaced by Grenander-PAVA tail boundary `det_linalg::grenander_precursor_tol` (`src/cupella/_core/rt_net.hpp:1136`, bound at `src/cupella/_core/bindings.cpp:1978`, called at `src/cupella/calibration.py:148`, clamped to 4–40 ppm with `<20`-match parametric fallback, `0.5x/2x` flat `<= 0.82%`).
  2. `a4_min_unclaimed = 2` (formerly `CLIFF/HEURISTIC`) — replaced by zero-constant continuous `u*(2-u)` unclaimed-cosine weighting (`src/cupella/_core/dia_core.hpp`).
  3. All 6 formerly open DIA seed-path constants (`rt_w_rank = 1.5`, `rt_clip = 12.0`, `n_anch_thr = 40`, `n_pos_thr = 30`, `n_min_pos = 15`, `n_min_neg = 50`) — retired via Sanov-KL / variance-matched Multi-Knockoff+ seeding (`src/cupella/engine.py:2089`) and empirical-Bayes DIA calibration.
- **Open constant cliffs remaining: 1 / 9.** Zero new cliffs introduced in `0.9.0` or `0.10.0`.

### Open Constant Cliffs (1)

| # | Name | Location | Value | Class | Sensitivity / Notes |
|---:|---|---|---:|---|---|
| 1 | `ms2_tol` Student-t `df` | `src/cupella/engine.py:3570` (applied `:3745`) | 4 | `CLIFF/HEURISTIC` | SWATH `-8.1%` at `df=2`, `-7.4%` at `df=8`; kept over Grenander fragment tolerance to preserve >20k SWATH library-free precursors without a `-3.75%` 2x cliff. |

### Audited 0.8.x–0.10.0 Algorithmic Constants (`HARMLESS_FLAT`, `DERIVED`, `DATA_SUFFICIENCY_GUARD`, `INFRA/GUARD`, & `UNSWEPT`)

| Name | Location | Value | Class | `0.5x / 2x` Sweep / Justification |
|---|---|---:|---|---|
| `rt_slope` (fallback RT scale) | `src/cupella/engine.py:3030`, `:3885` | 1.0277 | `HARMLESS_FLAT` | `-0.3%` on *E. coli* LIB across `0.5x / 2x`. |
| Decoy-only competition cut (`med + 1.5 * MAD`) | `src/cupella/engine.py:342` | 1.5 (guard `n >= 50`) | `HARMLESS_FLAT` | `0.0%` diff on *E. coli* LIB at `0.75` and `3.0`; decoy-only prevents enriched-window disablement. |
| Lowered tree-model gates (`outer`, `inner`, `new`) | `src/cupella/engine.py:2628`, `:2659`, `:2687` | 40/100, 20/50, 40 | `HARMLESS_FLAT` | `0.0%` diff on *E. coli* LIB vs. legacy 200/500, 100/250, 200; enables sparse-run rescoring. |
| Exact-mass positional-isomer m/z bin | `src/cupella/engine.py:331` | 0.01 Th (`rint(pmz*100)`) | `DERIVED` | Absorbs float32 library rounding while staying 25x–400x below Deamidation / `Ox@M` / `Phospho` mass shifts; exact sequence preserves `I`/`L` ortholog competition. |
| Per-mod subgroup MK+ floor (`m=3`, `q<=0.01`) | `src/cupella/fdr.py:14` | `T >= 34` | `DERIVED` | Exact arithmetic of Barber-Candès `(1+D)/(3*T) <= 0.01`. |
| DDA unmix & spectrum-model constants (4) | `src/cupella/_core/unmix.hpp:1`, `src/cupella/_core/spectrum_model.hpp:56` | `0.7`, etc. | `HARMLESS_FLAT` | All 4 swept `0.5x / 2x` -> `<= 1.03%`. |
| `det_grenander_precursor_tol` clamp & fallback | `src/cupella/calibration.py:148` | `4–40 ppm`, `n < 20` | `INFRA/GUARD` | Safety clamp and low-count parametric fallback around Grenander-PAVA tail boundary. |
| Site-model starting curves (`_START`, 6 values) | `src/cupella/ptm.py:31` | `(-1.0, 0.6, 0.8, 0.7, 1.15, 0.28)` | `HARMLESS_FLAT` | `0.5x / 2x` across all 6 pools: `916–943` 1% FLR sites (`3.47%–4.03%` true wrong). |
| Site-model prior pseudo-count (`_START_FRAGMENTS`) | `src/cupella/ptm.py:32` | `20.0` | `HARMLESS_FLAT` | `10 / 20 / 40` gives identical DIAphos sites (`0.00%` diff). |
| Site-model weight prior (`fit_weights` mean / sd) | `src/cupella/ptm.py:92` | `0.5 / 1.0` | `HARMLESS_FLAT` | `0.5x / 2x` flat across all 6 pools (`916–943` 1% FLR sites). |
| Site-model training posterior cut (`right > 0.5`) | `src/cupella/ptm.py:345` | `0.5` | `DERIVED` | Exact Bayes MAP boundary (more likely right than wrong). |
| Site-model agreement EM (`join_peaks`) | `src/cupella/ptm.py:237` | `1e-6..1-1e-6`, `tol=1e-9` | `DERIVED` | Exact zero-constant Bayes factor `B_ij = K * sum_k p_i(k) p_j(k)` with numerical convergence guards. |
| Site-model sulfate gate (`n < 20`) | `src/cupella/ptm.py:153` | `20` matches | `DATA_SUFFICIENCY_GUARD` | Below 20 confident phospho matches, sulfate correction abstains cleanly (0 sulfate detected). |
| Site-model peak-density window (`kHalfWindow`) | `src/cupella/_core/site_model.hpp:32` | `50.0 m/z` | `HARMLESS_FLAT` | `25 / 100` gives `2.13% / 2.06%` wrong and `4,653 / 4,650` sites (base `2.02%`, `4,650`). |
| Site-model intensity spread pseudo-peaks (`spread_`) | `src/cupella/_core/site_model.hpp:189` | `5.0` | `HARMLESS_FLAT` | `2.5 / 10` gives `2.02% / 2.02%` wrong and `4,650 / 4,651` sites (base `2.02%`, `4,650`). |
| Site-model training caps (`_TRAINING_MATCHES`, `_MOST_PLACEMENTS`) | `src/cupella/ptm.py:27`, `:29` | `2000 / 512 / 2048` | `INFRA/GUARD` | Memory/runtime bounds on combinatorial phospho isomer enumeration (`ptm.py:27-29`). |
| Library-free direct fragment-tol multipliers | `src/cupella/own_library.py:69`, `:71` | `4.5` (ppm), `3.5` (Da) | `UNSWEPT` | Inherited sigma multipliers for direct-search calibration (`[10, 45]` ppm / `[0.30, 0.65]` Da); unswept. |
| `kDisplacement` / `other_windows` (displaced decoy shifts) | `src/cupella/_core/chemistry.hpp:136`, `src/cupella/own_library.py` | `5, -5, -6` teeth of `1.0005 Da` | `HARMLESS_FLAT` | Comb is averagine spacing; `3, -3, -4` and `10, -10, -11` teeth give *E. coli* precursors `11,905 -> 12,000` and `12,034`, false `Ox@M` in simulated runs unchanged. |
| Second-look fold sufficiency gate | `src/cupella/own_library.py:201` | `100` targets & `100` decoys per fold | `DATA_SUFFICIENCY_GUARD` | `50` and `200`: same calls in simulated runs. |
| `_LOOK_ROWS` (second-look row cap) | `src/cupella/own_library.py:28` | `600,000` | `INFRA/GUARD` | Memory cap on modified matches entering the second look. |
| Per-kind 5% training error guard | `src/cupella/engine.py:3297` | `0.05` (`q <= 0.01` global, `<= 0.05` per kind) | `UNSWEPT` | Data-sufficiency / calibration guard preventing any modified kind above 5% error from entering library-free model training; unswept in 0.10.0. |
| Median-decoy admission bar | `src/cupella/engine.py:3389` | `median(decoy scores)` | `UNSWEPT` | Keeps library-free candidate forms at or above the run's median decoy score; unswept in 0.10.0. |
| `SpecConvModel` min train/val peptides | `src/cupella/_core/spec_net.hpp:565` | `200 / 40` | `UNSWEPT` | Minimum training/validation peptides to fit C++20 intensity network. |
| `RtConvModel` min train/val peptides | `src/cupella/_core/rt_net.hpp:586` | `256 / 32` | `UNSWEPT` | Minimum training/validation peptides to fit C++20 RT network. |
| `DigestPartitions` & `score_dia_window_indexed` | `src/cupella/_core/chemistry.hpp:432`, `src/cupella/_core/dia_core.hpp:2614` | `0` algorithmic constants | `INFRA/TILE` | Bit-exact sharded digest and per-window DIA extraction (0 output change). |

### Isobaric Labels (`isobaric.py`): Every Constant Halved and Doubled over Ten Recordings

Largest change of the median log2 change (true 0.90; three runs of PXD040449) and largest change of a knock-out ratio (five runs of PXD008009 and PXD029458) at the lower / the upper value. Three random starts of the fit give the same shares within 0.001.

| Constant | Value | Class | Lower / upper value: median log2, knock-out ratio |
|---|---:|---|---|
| Reach of the isolation window beyond the stated width | 0.6 Th | `HARMLESS_FLAT` | 0.004, 0.008 / 0.009, 0.010 |
| Step of the window shape | 0.1 Th | `HARMLESS_FLAT` | 0.004, 0.002 / 0.010, 0.011 |
| Weight of the stated window | 0.03 | `HARMLESS_FLAT` | 0.002, 0.005 / 0.024, 0.008 |
| Expected spread of the factors by kind of peptide (log) | 1.0 | `HARMLESS_FLAT` | 0.052, 0.038 / 0.017, 0.018 |
| Expected spread of the exponent (log) | 0.5 | `HARMLESS_FLAT` | 0.002, 0.006 / 0.000, 0.002 |
| Expected spread of the hidden part (log) | 1.0 | `HARMLESS_FLAT` | 0.003, 0.001 / 0.001, 0.001 |
| Bins of the noise of complement ions | 20 | `INFRA/TILE` | 0.001, 0.002 / 0.000, 0.001 |
| Bins of the noise of spectra by total, by share | 10, 5 | `INFRA/TILE` | 0.003, 0.002 / 0.002, 0.001; 0.001, 0.001 / 0.001, 0.001 |
| Tolerance of the fit | 0.01 | `INFRA/TILE` | 0.001, 0.000 / 0.002, 0.000 |
| Bound of the log odds | 7 | `INFRA/GUARD` | 0.001, 0.001 / 0.000, 0.000 |
| Variance scales of precursors | 2^0 to 2^10 | `HARMLESS_FLAT` | 0.001, 0.000 / 0.003, 0.002 (steps of 4) |
| Light isotopes left at labelled positions | 0.0076 | `DERIVED` (five certificates) | 0.007, 0.007 / 0.003, 0.014 |
| Steadying of the scale, length of late steps | 1, 5 / round | `INFRA/GUARD` | 0.000, 0.000 / 0.000, 0.000; 0.002, 0.001 / 0.000, 0.000 |
| Spectra needed for a calibration (`_ENOUGH`, `src/cupella/isobaric.py:38`, fallback `:397`) | 50 | `DATA_SUFFICIENCY_GUARD` | Below 50 spectra with a sibling precursor returns plain sums (`-0.7` to `-1.2` vs. `-1.7` to `-2.5` log2 just above the line on simulated `-2.0` change); `0.000` across `25/100` on the 10 full recordings. |
| Value of an absent protein, in standard errors | 1 / 2 | `DERIVED` (arcsinh) | 0.026, 0.006 / 0.062, 0.014 |

---

## Historical 0.7.0 53-Constant Audit Table (Retained for Continuity; Module Paths, 8 Retired in 0.8.0 as Noted Above)

## 2. Master Classification Table (53 Swept Constants; 9 Open)

Reference 1x baselines — `[0.3.1]`: DDA 2 fmol 8,644/38 PSMs, *E. coli* 6-frag 9,861/44 pf precs, Mouse Cortex 69,785/120 pf precs, HeLa 0.5h 33,212/27 pf precs, SWATH Kidney 14,259/21 pf precs; `[0.3.2]`: *E. coli* 6-frag 9,828/45 pf precs, Mouse Cortex 69,880/133 pf precs, SWATH Kidney 14,052/26 pf precs; `[0.4.0]`: *E. coli* 6-frag 9,882/46 pf precs, Mouse Cortex 70,131/109 pf precs, SWATH Kidney 14,846/32 pf precs; `[0.5.0]`: *E. coli* 6-frag 10,019/46 pf precs, Mouse Cortex 70,537/120 pf precs, SWATH Kidney 14,979/25 pf precs.

| Constant / Rule | Location | Value | Perturbation sweep (`0.5x / 1x / 2x` or ablation) | Class | Status / Note |
|---|---|---|---|---|---|
| `pre_tol` mult | `src/cupella/calibration.py` | clip(6*sig, 4, 40) | `[0.2.0]` 3.5*sig loses -1,480 PSMs; 8*sig spikes sulfation 12->23 | `CLIFF/HEURISTIC` | **OPEN (1/9)** — Student-t min-tau regressed open DDA |
| `rt_w_rank` | `src/cupella/engine.py` | 1.5 | `[0.5.0]` e6: 0.75 10,006 (-0.13%), 3.0 10,053 (+0.34%); SWATH: 0.75 14,786 (-1.29%), 3.0 15,113 (+0.89%) | `HARMLESS_FLAT` | **OPEN (4/9)** — shared by MAD-scaled coel |
| `rt_clip` | `src/cupella/engine.py` | 12.0 | `[0.3.0]` *E. coli* 6f: 6 9,703 · 12 9,713 · 24 9,713 (±0.10%) | `HARMLESS_FLAT` | **OPEN (5/9)** — seed-path target |
| `n_anch_thr` | `src/cupella/engine.py` | 40 | `[0.3.1]` HeLa 0.5h: 20 33,212 · 40 33,212 · 80 32,942 (-0.81%) | `HARMLESS_FLAT` | **OPEN (6/9)** — flattened from +7.2% |
| `n_pos_thr` | `src/cupella/engine.py` | 30 | `[0.3.1]` HeLa 0.5h: 15 33,212 · 30 33,212 · 60 32,948 (-0.79%) | `HARMLESS_FLAT` | **OPEN (7/9)** — flattened from -4.6% |
| `n_min_pos` | `src/cupella/engine.py` | 15 | `[0.3.0]` HeLa 0.5h & 1h: 8 / 15 / 30 all 0.00% | `INFRA/TILE` | **OPEN (8/9)** — Pass-1 abstention floor |
| `n_min_neg` | `src/cupella/engine.py` | 50 | `[0.3.0]` HeLa 0.5h & 1h: 25 / 50 / 100 all 0.00% | `INFRA/TILE` | **OPEN (9/9)** — Pass-1 abstention floor |
| `inner_lr` | `src/cupella/engine.py` | 0.20 | `[0.3.2]` e6: 0.10 9,760 (-0.69%), 0.40 9,858 (+0.31%); Mouse: 0.10 69,270 (-0.87%), 0.40 70,070 (+0.27%) | `HARMLESS_FLAT` | Iso-budget with `inner_div=4` (`lr*n=30`) |
| `inner_div` | `src/cupella/engine.py` | 4 (`600//4=150`) | `[0.7.0]` e6: 100 trees 9,969 (-0.35%), 150 10,004, 300 10,031 (+0.27%) | `HARMLESS_FLAT` | Fixed inner OOF budget (`600 // 4 = 150`); outer early-stop runs after OOF |
| `rel_tol` | `src/cupella/engine.py` | 0.005 | `[0.3.1]` e6: 0.0025 +0.00%, 0.01 +0.21%; Mouse: 0.0025 +0.00%, 0.01 -0.13% | `HARMLESS_FLAT` | Inner-OOF self-stopping relative gain |
| `qtail_pct` | `src/cupella/engine.py` | 99.5 | `[0.3.1]` e6: 99.0 +0.00%, 99.9 +0.01%; Mouse: 99.0 -0.50%, 99.9 -0.02% | `HARMLESS_FLAT` | Anchor-tail OOF RT residual quantile |
| `oof_max` | `src/cupella/engine.py` | 4 rounds (`range(1,5)`) | `[0.3.1]` e6: 2 -0.46%, 7 -0.24%; Mouse: 2 -0.65%, 7 +0.05% | `HARMLESS_FLAT` | **Binding 4-round budget** (59/60 folds hit 4 in 0.6.0; `range(1,8)` runs 4–6) |
| `rt_tail_min_n` | `src/cupella/engine.py` | 200 | `[0.3.1]` SWATH: 100 14,259 (+0.00%), 400 14,051 (-1.46%); HeLa 0.5h: 100/400 33,212 (0.00%) | `HARMLESS_FLAT` | Min anchors for `tail_half_min` (also lines 1581, 1584) |
| `inner_min_pos` | `src/cupella/engine.py` | 100 | `[0.3.1]` e6: 50/200 9,861 (0.00%); SWATH: 200 14,259 (0.00%) | `INFRA/TILE` | Min inner-fold training positives |
| `inner_min_neg` | `src/cupella/engine.py` | 250 | `[0.3.1]` e6: 125/500 9,861 (0.00%) | `INFRA/TILE` | Min inner-fold training negatives |
| `inner_min_pos_new` | `src/cupella/engine.py` | 200 | `[0.3.1]` e6: 100/400 9,861 (0.00%); SWATH: 400 14,259 (0.00%) | `INFRA/TILE` | Min inner-OOF 1% positives to advance |
| `inner_iter_floor` | `src/cupella/engine.py` | removed (150) | `[0.7.0]` Floor `100` removed in 0.7.0; fixed `600 // 4 = 150` (100 trees -0.35% on e6) | `HARMLESS_FLAT` | Eliminated in 0.7.0 (`_in_iters = 600 // 4`) |
| `w_thr` Occam | `src/cupella/fdr.py` | 0.50 | `[0.3.0-r5]` HeLa 2h: 0.25 6,336 · 0.50 6,318 · 0.75 6,268 | `DERIVED` | Exact Bayes 0–1 MAP boundary |
| `m` decoys | `src/cupella/engine.py` | 3 | Exact Multi-Knockoff+ `1/(1+m)` | `DERIVED` | Structural resolution |
| `K` CV folds | `src/cupella/fdr.py` | 3 / 5 | 3-fold rescoring; 5-fold PG-disjoint OOF PAVA | `INFRA/TILE` | Deterministic SplitMix64 partition |
| `IRLS max_iter` | `src/cupella/engine.py` | 50 | Early-stops at Newton tolerance | `INFRA/TILE` | Eliminates IRLS `converged=false` |
| `HGB z_thr` | `src/cupella/_core/hgb_core.hpp` | 2.0 | `[0.3.0-r7]` *E. coli* 6f: 1.0 9,708 · 2.0 9,664 · 4.0 9,683 | `HARMLESS_FLAT` | Paired balanced-deviance SE stop |
| `HGB cap` | `src/cupella/engine.py` | 600 | `[0.3.0-r7]` HeLa 0.5h 6f: 300 28,581 · 600 28,694 · 1,200 28,775 (0.4%) | `HARMLESS_FLAT` | **Binding runtime ceiling** (`hgb_cap_hit`) |
| `lib_ridge lam` | `src/cupella/_core/lib_core.hpp` | max(10.0, 1e-4*n) | Prevents singular 124-param probit Ridge | `INFRA/TILE` | Scales linearly with `n` |
| `lib_prior` | `src/cupella/_core/lib_core.hpp` | 20.0 | `[0.3.0-r5]` *E. coli* 12f: 10 9,826 · 20 9,823 · 40 9,785 (±0.39%) | `HARMLESS_FLAT` | Decoy Dirichlet pseudo-count |
| `decoy att` | `src/cupella/_core/lib_core.hpp` | 24 / 28 / 40 / 56 | `[0.3.0-r5]` *E. coli* 12f: 12 9,755 · 24 9,823 · 48 9,690 (±1.35%) | `HARMLESS_FLAT` | Collision-free retry ladder |
| `DDA K0` | `src/cupella/_core/dda_core.hpp` | 48 | `[0.3.0]` Cond. A: 24 63,711 · 48 63,717 · 96 63,715 (±0.009%) | `INFRA/TILE` | Initial exact heap warm-up |
| `DDA ub_w` | `src/cupella/_core/dda_core.hpp` | 0.45 / 0.70 / 0.85 | `[0.3.0]` Cond. A: 0.5x 63,629 · 1x 63,717 · 1.5x 63,754 (±0.14%) | `HARMLESS_FLAT` | Upper-bound weights for `spec_z` |
| `MBR alpha_cand` | `src/cupella/engine.py` | 0.15 | `[0.3.0]` 1/25 Gamma: 0.075 2,391 · 0.15 2,390 · 0.30 2,386 | `HARMLESS_FLAT` | T/D-symmetric MBR candidate cutoff |
| `MBR hw_floor` | `src/cupella/engine.py` | 0.35 min | `[0.3.0]` 1/25 Gamma: 0.175 2,382 · 0.35 2,390 · 0.70 2,389 | `HARMLESS_FLAT` | Minimum RT transfer half-window |
| `MBR HGB l2` | `src/cupella/engine.py` | 20.0 | `[0.3.0]` 1/25 Gamma: 10 2,389 · 20 2,390 · 40 2,389 | `HARMLESS_FLAT` | MBR HGB L2 leaf regularization |
| `MBR HGB iter` | `src/cupella/engine.py` | 250 | `[0.3.0]` 1/25 Gamma: 125 2,382 · 250 2,390 · 500 2,390 | `HARMLESS_FLAT` | MBR HGB tree count |
| `MBR anchors` | `src/cupella/engine.py` | 40 / 20 | `[0.3.0]` 1/25 Gamma: 0.5x/1x/2x all 2,390 (0.00%) | `INFRA/TILE` | Minimum alignment anchors |
| `MBR cand_gates` | `src/cupella/engine.py` | 100 / 30 / 50 | `[0.3.0]` 1/25 Gamma: 0.5x/1x/2x all 2,390 (0.00%) | `INFRA/TILE` | Minimum MBR training counts |
| `MBR max_depth` | `src/cupella/engine.py` | 5 | `[0.3.0]` 1/25 Gamma: 3 2,385 · 5 2,390 · 10 2,390 (±0.21%) | `HARMLESS_FLAT` | MBR HGB tree depth |
| `quant delta` | `src/cupella/quant.py` | 0.01 | `[0.3.0]` HYE4 & Gamma: ±0.003 medians/IQRs | `HARMLESS_FLAT` | Relative SNR noise-sliver scale |
| `quant c_neg` | `src/cupella/quant.py` | 0.50 | `[0.3.0]` HYE4 E IQR: 0.25 0.624 · 0.50 0.601 · 1.00 0.602 | `HARMLESS_FLAT` | Asymmetric Cauchy lower-tail weight |
| `quant cap_mult` | `src/cupella/quant.py` | 4.0 | `[0.3.0]` HYE4 E IQR: 2.0 0.612 · 4.0 0.601 · 8.0 0.608 | `HARMLESS_FLAT` | Hyperbolic run-sum saturation cap |
| `quant gamma_miss` | `src/cupella/quant.py` | 0.25 | `[0.3.0]` HYE4 E med -1.916/-1.981/-2.044 | `HARMLESS_FLAT` | Missing-fragment EB prior weight |
| `DDA comb_xcorr_w` | `src/cupella/engine.py` | 1.0 | `[0.2.0]` 0.5x 8,612 · 2.0x 8,660 | `HARMLESS_FLAT` | Composite initial ranking weight |
| `output_max_q` | `src/cupella/engine.py` | max(fdr, 0.05) | Default TSV export filter (OR-filter in DIA, PR #9) | `INFRA/TILE` | Output-only; in-memory untouched |
| `rdev_exc2_thr` | `src/cupella/_core/dia_core.hpp` | 0.6931 (`ln 2`) | `[0.4.0]` e6: 0.347 9,948 (+0.67%), 1.386 9,904 (+0.22%); Mouse: 0.347 70,192 (+0.09%), 1.386 70,250 (+0.17%) | `HARMLESS_FLAT` | 2x fragment-excess threshold |
| `rdev_clip` | `src/cupella/_core/dia_core.hpp` | 10.0 | `[0.4.0]` e6: 5 9,919 (+0.37%), 20 9,874 (-0.08%); Mouse: 5 70,168 (+0.05%), 20 70,197 (+0.09%) | `HARMLESS_FLAT` | Log-ratio excess/deficit/skew clamp |
| `sa_gap_clip` | `src/cupella/_core/dia_core.hpp` | 20.0 | `[0.4.0]` e6: 10 9,850 (-0.32%), 40 9,969 (+0.88%); Mouse: 10 70,301 (+0.24%), 40 70,225 (+0.13%) | `HARMLESS_FLAT` | Same-apex score-gap clamp |
| `tail_cap_mult` | `src/cupella/engine.py` | 16.0 | `[0.4.0]` e6: 8/32 9,882 (0.00%); Mouse: 8 70,220 (+0.13%), 32 70,131 (0.00%); SWATH: 8 15,042 (+1.32%), 32 14,846 (0.00%) | `HARMLESS_FLAT` | Caps 1% gross RT outliers (also lines 1581, 1584) |
| `ms2_tol t4 df` | `src/cupella/engine.py:3506` | 4 (`p0=3/8`) | `[0.5.0]` e6: df=2 9,881 (-1.38%), df=4 10,019, df=8 9,722 (-2.96%), noclip 10,019 (0.00%); SWATH: df=2 13,762 (-8.12%), df=4 14,979, df=8 13,875 (-7.37%), noclip 14,979 (0.00%) | `CLIFF/HEURISTIC` | **OPEN (2/9)** — `df=2/8` exceeds 2%; outer clip non-binding |
| `tmt_tol_da_cap` | `src/cupella/_core/bindings.cpp:1525` | 0.0025 Da | Physical half-gap of 6.32 mDa TMT10/TMTpro N/C doublet (`< 3.16 mDa`) | `DERIVED` | Exact isotopologue separation bound |
| `a4_min_unclaimed` | `src/cupella/engine.py` | 2 | `[0.6.0]` e6: 1 -> 10,106 (+0.77%), 2 -> 10,029, 3 -> 9,707 (-3.21%); SWATH: 1 -> 15,126 (+0.15%), 3 -> 15,092 (-0.07%) | `CLIFF/HEURISTIC` | **OPEN (3/9)** — newly swept in 0.6.0 (`minu=3` exceeds 2% on e6) |
| `a4_sc_cut_mad` | `src/cupella/engine.py` | 1.5 | `[0.6.0]` e6: 0.75 -> 10,029 (+0.00%), 3.0 -> 10,029 (+0.00%) | `HARMLESS_FLAT` | Closed (`0.00%` across 4x range) |
| `hgb_l2_reg` | `src/cupella/engine.py` | 10.0 | `[0.6.0]` e6: 5 -> 10,015 (-0.14%), 20 -> 9,991 (-0.38%); SWATH: 5 -> 14,997 (-0.70%), 20 -> 15,129 (+0.17%) | `HARMLESS_FLAT` | Closed (<= 0.70% across 4x range) |
| `hgb_min_leaf` | `src/cupella/engine.py` | 40 | `[0.6.0]` e6: 20 -> 10,002 (-0.27%), 80 -> 10,016 (-0.13%) | `HARMLESS_FLAT` | Closed (<= 0.27% across 4x range) |

### Constants of the Protein Prior (`src/cupella/_core/prior_core.hpp`, `src/cupella/prior.py`)

Each algorithmic constant was halved and doubled on seven searches (three DDA runs and four spectral-library DIA runs, 10,913 to 173,090 calls at 1%); every call count moved by at most 0.17%.

| Name | Value | Class | Largest change / role |
|---|---:|---|---|
| Grid of rates: steps per unit of log odds | 2 | `HARMLESS_FLAT` | -0.11% (HeLa DIA, value 1.0) |
| Law of the rates: stop when less than this share of proteins moves | 0.001 | `HARMLESS_FLAT` | -0.17% (SWATH, value 0.002) |
| Messages of shared peptides: stop when less than this share changes | 0.001 | `HARMLESS_FLAT` | -0.09% (TripleTOF DDA 1, value 0.002) |
| Damping of the messages | 0.5 | `HARMLESS_FLAT` | -0.12% (TripleTOF DDA 1, value 1.0) |
| Prior in the likelihood ratio: steps per unit of log odds | 8 | `HARMLESS_FLAT` | +0.03% (TripleTOF DDA 2, value 4.0) |
| Decoys added to every block of the ratio | 0.5 | `HARMLESS_FLAT` | -0.08% (*E. coli* DIA, value 0.25) |
| True matches a block needs to count | 0.5 | `HARMLESS_FLAT` | -0.01% (human Orbitrap DDA, value 0.25) |
| Rows of a starting PAVA block / max block divisor | 16 / 65536 | `INFRA/TILE` | -0.04% (TripleTOF DDA 1, value 32); caps PAVA block count |
| Coarse grid step & Newton cap/tol in `ScoreRatio::best` | 2.0 / 200 / 1e-12 | `INFRA/GUARD` | Global bracket + convergence guard for bimodal blocks |
| PAVA merge tie tolerance / minimum knot count & span | 1e-9 / 2 / 1e-6 | `INFRA/GUARD` | Numeric tie-merge and non-degenerate chord guard |
| Log-ratio / log-odds clamp & underflow floor | 40.0 / 1e-300 / 1e-15 | `INFRA/GUARD` | 0.00%; prevents IEEE-754 exp/log overflow and bounds bin count `B <= 641` |
| Minimum expected true peptides gate & component CV folds | 1.0 / 3 | `INFRA/GUARD` | Activates prior only when `>= 1` expected true peptide; 3-fold component-disjoint CV |
| Iteration limits: law 1,000; messages 100; diagnostic rate print floor | 1000 / 100 / 1e-3 | `INFRA/GUARD` | 0.00%; convergence ceiling and JSON display filter |

### Additional Constants Audited Since `v0.10.0` (`isobaric.py`, `engine.py`)

| Name | Location | Value | Class | Evidence / status |
|---|---|---:|---|---|
| `_ENOUGH` (TMT co-isolation fit spectrum sufficiency gate) | `src/cupella/isobaric.py` | 50 | `CLIFF/HEURISTIC` (Open) | Disclosed data-sufficiency cliff: 0 change at 25/100 on 4 real runs; switches between 49 and 50 spectra on sparse runs (returns missing errors rather than false positives). Tracked as open canonicalization target alongside `ms2_tol t4 df = 4`. |
| `_LIGHT_N`, `_HEAVY_PER_DA`, `_UNSEEN`, `_DEFAULT_HALF_WIDTH` | `src/cupella/isobaric.py` | 200 / 2e-4 / 0.1 / 0.35 | `HARMLESS_FLAT` / `INFRA/GUARD` | 0.5x/2x sensitivity sweep: `<= 0.010` log2 median shift on real recordings (`<= 0.016` on knock-out ratios); `_UNSEEN` affects only spectra lacking both MS1 survey and complement ions. |
| `_run_dia_symmetric_mbr` fold scaling | `src/cupella/engine.py` | `log(pos/neg)` (retired `1e-3` MAD floor) | `DERIVED` | Replaced `max(1e-3, MAD)` fold scaling with exact sample-prior-free log-Bayes-factor (`rv - log(pos/neg)`), eliminating 100x small-run fold stretch. |

### Constants of the Training of the Two Networks (`src/cupella/_core/one_cycle.hpp`, `rt_net.hpp`, `spec_net.hpp`)

Each was halved and doubled on four data-dependent runs (12,868 to 46,230 matches at 1%).

| Name | Value | Class | Largest change of the matches at 1% | Largest change of the protein groups at 1% |
|---|---:|---|---|---|
| One cycle: share of the steps in which the step size rises | 0.15 | `HARMLESS_FLAT` | +0.74% (TripleTOF 2, 0.075) | -2.03% (TripleTOF 1, 0.075) |
| One cycle: first step over the largest | 0.1 | `HARMLESS_FLAT` | +0.27% (TripleTOF 2, 0.2) | -0.89% (*E. coli* Orbitrap, 0.05) |
| Retention network: channels | 32 | `HARMLESS_FLAT` | -0.48% (TripleTOF 1, 16) | -1.77% (TripleTOF 1, 16) |
| Retention network: peptides of a batch | 128 | `HARMLESS_FLAT` | +0.80% (TripleTOF 2, 256) | -1.26% (TripleTOF 1, 256) |
| Retention network: largest step size | 0.008 | `HARMLESS_FLAT` | +0.54% (TripleTOF 2, 0.004) | -2.09% (TripleTOF 1, 0.016) |
| Retention network: passes over the data | 16 | `HARMLESS_FLAT` | +0.64% (TripleTOF 2, 32) | -2.13% (TripleTOF 1, 8) |
| Spectrum network: channels | 48 | `HARMLESS_FLAT` | +0.54% (TripleTOF 2, 24) | -0.74% (TripleTOF 1, 24) |
| Spectrum network: spectra of a batch | 64 | `HARMLESS_FLAT` | +0.28% (TripleTOF 2, 32) | -0.84% (TripleTOF 1, 128) |
| Spectrum network: largest step size | 0.0064 | `HARMLESS_FLAT` | +0.58% (TripleTOF 2, 0.0128) | -0.71% (TripleTOF 1, 0.0032) |
| Spectrum network: passes over the data | 8 | `HARMLESS_FLAT` | +0.46% (TripleTOF 2, 16) | -0.55% (TripleTOF 1, 4) |
| Trees below the spectrum network | 100 | `HARMLESS_FLAT` | +0.70% (TripleTOF 2, 50) | -0.71% (TripleTOF 1, 200) |

### Constants of 4D Bruker timsTOF Reading, Ion Mobility, and Protein-Prior Fold Guards (`tims.py`, `mobility.py`, `tims_reader.hpp`, `prior.py`)

| Name / Expression | File | Value | Class | Audit Justification |
|---|---|---:|---|---|
| `_FEW`, `_FOLDS`, `_REACH`, `_FAR`, `_SLICE` | `src/cupella/mobility.py` | 50 / 3 / 3.0 / 10.0 / 3.0 | `INFRA/GUARD` / `HARMLESS_FLAT` | Minimum 50 confident anchors for 3-fold OOF mobility regression; `3.0`-SD window/slice width and `10.0`-SD far clamp match Gaussian/Cauchy peak support. |
| `_MAX_GAPS = 50`, `climb = 2.0`, `kPieces = 1024` | `src/cupella/tims.py`, `src/cupella/_core/tims_reader.hpp` | 50 / 2.0 / 1024 | `INFRA/TILE` | Bounded calibration-gap sample, `2*sigma` centroid mode-climbing reach, and 1,024-piece streaming batch size. |
| Giant-component fallback & fold guards (`0.85`, `32`, `16`) | `src/cupella/prior.py` | 0.85 / 32 / 16 | `INFRA/GUARD` | Round-robin fallback when one connected component exceeds 85% of peptides; minimum 32 peptides for `MatchOdds` and 16 training rows per fold. |
