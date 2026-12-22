# CUPELLA

CUPELLA is an Apache-2.0, zero-tuning-knobs, entrapment-audited mass-spectrometry proteomics engine for DIA and DDA identification, PTM site localization, and protein quantification.

It runs strictly on CPU using a C++20/OpenMP core and open formats (centroided `.mzML` or `.mgf`, `.fasta`, and optional `.tsv` spectral libraries), with no proprietary binaries, no `scikit-learn` runtime dependency, and no user-set tolerance switches.

## Key capabilities

- **Self-calibrating DIA and DDA:** Auto-detects high-resolution vs. ion-trap MS2, derives Pass-2 `ms2_tol` from exact `Student-t(df=4)` vs. empirical Poisson MS2 peak density and `rt_w_coel` from empirical MAD ratio (3 cliffs / 9 open constants remain), with an outlier-capped 99.5th-percentile RT window.
- **Fast DDA & streaming sharded nonspecific search:** Searches 137k Orbitrap spectra in 22.44 s on 16 CPUs. Streaming I/L-hash sharding searches the full 20,414-protein human proteome (421.76M nonspecific peptidoforms) in 282.8 s at 9.97 GiB `VmHWM` (28,014/28,014 I/L-verified).
- **Standalone C++20 HistGBDT & bit-exact L1-tiled speedups:** Zero `scikit-learn` runtime dependency (`-ffp-contract=off`, 1t == 4t == 16t exact 0.0), L1-tiled branchless quantile binning, L1D tree-tiled scoring, vectorized picked protein-group FDR, final-distribution HGB early stopping, and duplicate-free golden-ratio Weyl subsampling.
- **Thread-local paged DIA storage & exact shuffle invariance:** Thread-local `page_rows` scratch, immediate chunk release, streaming winner joins, and content-canonical spectrum ordering (1.000000 Jaccard & 0.0 diff under intra-file XML `<spectrum>` permutation on both DDA & DIA).
- **108-feature DIA rescoring & bitwise column quotient:** Uses 4 fragment log-ratio interference asymmetry features and 3 T/D-blind same-apex crowding features, deduplicates dual-seed positives by `entity_key`, and drops exact-constant/duplicate columns before HGB fitting with 0.0 parity.
- **Stationary Sinkhorn DIA decoys & evidence-weighted protein FDR:** Generates 3 collision-free paired decoys per target (`m = 3`) via conditional `p`-stationary Sinkhorn-Knopp transport, a 124-parameter Ridge `iRT` model, and 5-fold out-of-fold evidence-weighted Occam parsimony.
- **Derived `r / r_delta(C)` DIA-PTM & Godambe DDA-PTM:** Mean-centered `r / r_delta(C)` backbone XIC weighting (keeping single-scan apex peaks—both censored site ions and apex-only noise—while suppressing flat/out-of-phase chimeras) lifts real wet-lab DIA human phosphosites (`DIAphos_15min_01`, `PXD014525`) by +20.6% vs. 0.6.0 at 1% FLR (666 to 803 sites, 0.953% PYRFU eFDP, 0 `pAla`) and +17.3% at 5% FLR (1124 to 1319).
- **Custom modifications, TMT10/TMTpro & 8 proteases:** DDA-mode custom static/variable mods (DIA fails closed), `TMT10`/`TMT11`/`TMTpro` reporter quant with calibrated MS2 shift, and 8 proteases (`trypsin`, `semi-tryptic`, `lysc`, `chymotrypsin`, `gluc`, `aspn`, `argc`, `nonspecific`/`hla`).

## Installation

CUPELLA requires Python 3.10+, a C++20 compiler (GCC, Clang, or Apple Clang; OpenMP is detected automatically and optional on macOS), and `zlib` headers.

```bash
pip install .
# Optional extras: AnnData export and faster TSV/arrow string materialization
pip install ".[anndata,fast-io]"
```

## Quick start

```bash
# DDA search (auto-detects ITMS vs. FTMS; zero tolerance flags)
cupella search run.mzML --fasta proteome.fasta --out results_dda/

# Library-based DIA search (with per-run gating and symmetric MBR for >= 2 runs)
cupella search run1.mzML run2.mzML --library lib.tsv --out results_dia/ --h5ad

# Phosphorylation site localization with pAla calibration (DDA or DIA)
cupella search phospho.mzML --fasta proteome.fasta --mod Phospho@STY --mod pAla --out results_ptm/

# TMT-10plex + oxidation/deamidation, Asp-N/Arg-C, or full-proteome nonspecific / HLA-I search
cupella search tmt.mzML --fasta proteome.fasta --mod TMT10 --mod Oxidation@M --mod Deamidation@NQ --out results_tmt/
cupella search aspn.mzML --fasta proteome.fasta --enzyme aspn --out results_aspn/
cupella search hla.mzML --fasta proteome.fasta --enzyme nonspecific --out results_hla/
```

```python
import cupella

res = cupella.search(["run1.mzML", "run2.mzML"], library="lib.tsv")
# res.psms includes decoys (is_target == False, DECOY_1..3|); there is no is_decoy or q_value column.
hits_dda = res.psms[res.psms["is_target"] & (res.psms["spectrum_q"] <= 0.01)]  # DDA
hits_dia = res.psms[res.psms["is_target"] & (res.psms["precursor_q"] <= 0.01) & (res.psms["protein_q"] <= 0.01)]  # DIA
# Optional strict per-run protein FDR (default protein_matrix gates on run_precursor_q <= fdr only):
hits_strict = hits_dia[(hits_dia["run_precursor_q"] <= 0.01) & (hits_dia["run_protein_q"] <= 0.01)]
adata = res.to_anndata()
```

The single public entry point accepts only `(spectra, fasta=None, *, library=None, modifications=None, enzyme="trypsin", design=None, fdr=0.01, flr=0.01, threads=None)` with zero user-facing tuning knobs.

## Benchmarks

![Identification, speed, entrapment FDP, and PTM FLR](figures/fig1_identification_calibration.png)

All 0.7.0 DIA runs use the built-in standalone C++20 HistGBDT (zero `scikit-learn` runtime dependency, `-ffp-contract=off`, 16 CPU threads, 0 GPU).

Compared with live 0.6.0, 0.7.0 trims balanced AB/BA SWATH wall time by 2.8% (-14.7 s mean: AB 539.0 to 510.0 s, BA 524.3 to 523.7 s; flat RSS +21.9 MiB: AB -7.3, BA +51.1 MiB), finishes Exploris 4-run in 1,112.5 s unpaired (8,065 proteins at 2.67% PG eFDP), and runs unmodified full-human nonspecific DDA in 9.97 GiB.

Entrapment FDP uses `eFDP = E * (1 + 1/r) / (T + E)` at nominal 1% `q`-value.

### DDA identification and speed (16 CPU threads, CPU vs. CPU)

Incumbents required manual analyzer tolerances (±0.5 Da ITMS or ±20 ppm FTMS); CUPELLA auto-detected both with no flags. Table 1 reports isolated 16-CPU cloud-container medians for 0.7.0 (median faster on 7/7 paired DDA sets vs. 0.6.0, 1/7 beyond run-to-run range on HYE Cond. B, with bit-exact counts).

Full 20,414-protein unmodified human nonspecific DDA (`pxd028735_dda_human_01`) runs in 282.8 s at 9.97 GiB yielding 45,920 PSMs and 4,104 proteins (28,014/28,014 I/L-verified).

| Dataset & method (split) | Tolerance | Wall (s) | PSM (1% q) | PSM eFDP | Pep (1% q) | Prot (1% q) | Prot eFDP |
|---|---|---:|---:|---:|---:|---:|---:|
| DDA 2 fmol — CUPELLA 0.7.0 (dev, ITMS) | auto | 5.42 | 8,644 | 0.85% | 7,155 | 1,574 | 0.84% |
| DDA 2 fmol — Sage 0.14.6 (dev, ITMS) | ±0.5 Da | 21.00 | 7,179 | 0.79% | 6,111 | 1,526 | 0.62% |
| DDA 2 fmol — Sage 0.14.6 default (dev, ITMS) | ±20 ppm | — | 452 | 2.14% | — | — | — |
| DDA 2 fmol — Comet + Percolator (dev, ITMS) | 1.0005 bin | 11.38 | 7,120 | 1.14% | 6,018 | — | — |
| DDA 3-run — CUPELLA 0.7.0 (dev, ITMS) | auto | 10.54 | 23,194 | 1.24% | 9,182 | 1,616 | 0.81% |
| DDA 3-run — Sage 0.14.6 (dev, ITMS) | ±0.5 Da | 40.22 | 19,151 | 1.05% | 7,998 | 1,573 | 0.96% |
| DDA 25 fmol — CUPELLA 0.7.0 (0.1 holdout) | auto | 4.64 | 6,939 | 1.15% | 5,300 | 1,054 | 1.60% |
| DDA 25 fmol — Sage 0.14.6 (0.1 holdout) | ±0.5 Da | 22.07 | 5,659 | 1.85% | 4,614 | 1,051 | 1.78% |
| DDA 50 fmol r2 — CUPELLA 0.7.0 (0.2 holdout) | auto | 4.77 | 6,353 | 0.92% | 4,809 | 969 | 1.35% |
| DDA 50 fmol r2 — Sage 0.14.6 (0.2 holdout) | ±0.5 Da | 15.80 | 4,939 | 1.22% | 4,032 | 947 | 1.19% |
| HYE Cond. A — CUPELLA 0.7.0 (0.2 holdout, FTMS) | auto (high-res) | 23.55 | 63,717 | 0.89% | 42,013 | 6,117 | 0.95% |
| HYE Cond. A — Sage 0.14.6 (0.2 holdout, FTMS) | ±20 ppm | 46.73 | 58,211 | 0.94% | 39,048 | 5,931 lead (6,677 raw) | 1.13% |
| HYE Cond. B — CUPELLA 0.7.0 (blind, FTMS) | auto (high-res) | 22.44 | 64,891 | 0.98% | 41,983 | 5,956 | 1.13% |
| HYE Cond. B — Sage 0.14.6 (blind, FTMS) | ±20 ppm | 47.28 | 59,019 | 0.89% | 39,231 | 5,881 lead (6,639 raw) | 0.94% |

### DIA identification, calibration, and speed

AlphaDIA 2.8.0 timed out after 1,200 s loading `.mzML` on a single run, so AlphaDIA was timed from pre-converted HDF files on a GPU-equipped host. Because AlphaDIA enforces both `precursor.qval <= 0.01` and `pg.qval <= 0.01`, we also report CUPELLA's matching double-filtered precursor eFDP (`Prot-filt eFDP`).

| Dataset & method (split) | Hardware / Input | Wall (s) | Prec (1% q) | Prec eFDP | Prot-filt eFDP | Prot (1% q) | Prot eFDP |
|---|---|---:|---:|---:|---:|---:|---:|
| *E. coli* 6-frag — CUPELLA 0.7.0 (dev) | CPU 16t / mzML | 48.32 | 10,081 | 1.72% | 0.71% | 1,553 | 4.17% |
| *E. coli* top-12 — CUPELLA 0.7.0 (dev) | CPU 16t / mzML | 80.49 | 10,238 | 1.84% | 0.67% | 1,557 | 4.16% |
| *E. coli* lib-free — CUPELLA 0.7.0 (dev) | CPU 16t / mzML | 69.53 | 7,356 | 1.64% | — | 1,322 | 3.51% |
| *E. coli* top-12 — AlphaDIA 2.8.0 (dev) | CPU+GPU host / HDF | 196.37 | 10,016 | 0.94% | 0.94% | 1,502 | 4.91% |
| HYE 4-run — CUPELLA 0.7.0 (dev) | CPU 16t / mzML | 1368.85 | 75,358 | 1.35% | 0.25% | 9,076 | 1.75% |
| HYE 4-run — AlphaDIA 2.8.0 (dev) | CPU+GPU host / HDF | 870.20 | 73,038 | 1.04% | 1.04% | 9,356 | 2.57% |
| HYE Gamma 2-run — CUPELLA 0.7.0 (0.1 holdout) | CPU 16t / mzML | 789.95 | 74,976 | 1.38% | 0.23% | 8,899 | 1.71% |
| HeLa 0.5h — CUPELLA 0.7.0 (0.1 holdout) | CPU 16t / mzML | 315.39 | 33,995 | 1.26% | 0.23% | 4,438 | 1.66% |
| HeLa 1h — CUPELLA 0.7.0 (0.2 holdout) | CPU 16t / mzML | 402.71 | 51,384 | 1.32% | 0.22% | 5,493 | 1.72% |
| Yeast 1-run — CUPELLA 0.7.0 (0.2 holdout) | CPU 16t / mzML | 320.90 | 43,382 | 1.19% | 0.23% | 3,986 | 2.20% |
| Human 1-run — CUPELLA 0.7.0 (0.3 holdout) | CPU 16t / mzML | 323.16 | 58,585 | 1.30% | 0.27% | 6,022 | 1.98% |

On HYE 4-run, 0.7.0 reports 75,358 global precursors (1.35% eFDP), 74,560 protein-filtered precursors (0.25% eFDP), and 9,076 proteins (1.75% eFDP) in 1,368.9 s (25.50 GiB; Human-centered E. coli median -2.008, bias 0.008).

Multi-run DIA `psms.tsv` emits one row per `(precursor, run)` with `precursor_q`, `run_precursor_q`, and `run_protein_q`. At 1% with `protein_q <= 0.01`, HYE 4-run has 295,074 raw rows, 74,560 unique global, and 78,766 union-of-per-run (mean 57,044.25/run).

HYE Gamma has 148,019 raw rows, 74,081 unique global, and 76,201 union-of-per-run (mean 67,598.0/run). Exploris 4-run has 228,420 raw rows, 57,393 unique global, and 61,034 union-of-per-run (mean 46,678.75/run).

### Null controls, seed spread, and shuffle invariance

Strict never-run *P. furiosus* (`PYRFU`, 34,756) and *A. thaliana* (`ARATH`, 257,470) return 0/0/0 on 0.7.0 (`used_rescoring=False`), as do all 8 proteases (plus sharded nonspecific) and `TMT10` wrong-species nulls, 4 DIA structureless sizes, 2 real-DIA shift/TIC-ramp nulls, Mouse Cortex DIA, and 4 DDA structureless sizes.

| Null control | 1% FDR | 5% FDR | Protein 1% |
|---|---:|---:|---:|
| Yeast DDA vs. *A. thaliana* + *P. furiosus* | 0 | 0 | 0 |
| Yeast DDA vs. *P. furiosus* | 0 | 0 | 0 |
| Yeast DDA vs. *E. coli* | 0 | 0 | 0 |
| *E. coli* DIA vs. *P. furiosus* only (34,756 precs, never run) | 0 | 0 | 0 |
| *E. coli* DIA vs. *A. thaliana* only (257,470 precs, never run) | 0 | 0 | 0 |
| *E. coli* DIA vs. Yeast + *P. furiosus* (see Known issues) | 0 | 8 | 0 |
| Mouse Cortex DIA vs. *E. coli* + *P. furiosus* | 0 | 0 | 0 |
| Held-out 50 fmol r2 DDA vs. *P. furiosus* | 0 | 0 | 0 |
| Synthetic random 500-spectrum MGF | 0 | 0 | — |
| Real yeast MS2, +7.31 Th shift | 0 | 0 | 0 |
| Real yeast MS2, -9.77 Th shift | 0 | 0 | 0 |
| Real yeast MS2, +7.31 Th + 1,000x TIC ramp | 0 | 0 | 0 |
| Structureless DDA (500 / 2,000 / 10,000 / 30,000) | 0 | 0 | 0 |

Intra-file XML `<spectrum>` permutation + index renumbering gives `max|score diff| = 0.0` and protein Jaccard 1.000000 on both DDA and DIA. Two-run DIA rename + reversal (1,927,582 rows), *E. coli* 6-frag (`1t == 4t == 16t`), HGB column-quotient parity (570,253 rows), and Mouse Cortex (4,510,578 rows, `8t` vs. `16t`) all give `max|score diff| = 0.0` and `max|q diff| = 0.0`.

### DDA & DIA phosphorylation site localization FLR

Removing the `any_hit` filter from the Godambe sandwich eliminates `beta_0 = 1.0` upper-bound clamping across all 12 tested DDA runs.

On real wet-lab DIA phosphoproteomics (`DIAphos_15min_01`, `PXD014525`, 329,373-precursor Human + *P. furiosus* library, `r = 0.150`), derived `r / r_delta(C)` weighting lifts sites at 1% FLR from 666 (0.6.0) and 681 (raw apex) to 803 (+20.6% vs. 0.6.0, 0.953% PYRFU eFDP, 1 entrapment site in both arms, 0 `pAla`), and at 5% FLR from 1124 (4.74%) to 1319 (+17.3%, 4.05% eFDP) in 181.5 s (vs. 199.6 s in 0.6.0).

| Split & mode | Ambiguous | Top-1 acc. | Sites (1% FLR) | Emp. FLR (1%) | Sites (5% FLR) | Emp. FLR (5%) |
|---|---:|---:|---:|---:|---:|---:|
| Pools 1–3 single-pool kmatch (dev) | 321 | 90.65% | 220 | 0.91% | 273 | 3.66% |
| Pools 1–3 single-pool raw (dev) | 339 | 85.84% | 225 | 3.11% | 283 | 7.07% |
| Pools 1–3 pooled 3-run kmatch (dev) | 321 | 90.34% | 156 | 0.00% | 230 | 0.00% |
| Pools 4–5 single-pool kmatch (0.1 holdout) | 284 | 85.92% | 132 | 2.27% | 179 | 3.91% |
| Pools 4–5 pooled 2-run kmatch (0.1 holdout) | 284 | 86.62% | 139 | 1.44% | 192 | 2.60% |
| Pools 4–5 single-pool raw (0.1 holdout) | 329 | 74.16% | 145 | 11.03% | 204 | 15.69% |
| Pools 4–5 pooled 2-run raw (0.1 holdout) | 323 | 76.16% | 150 | 8.67% | 215 | 13.02% |

### Quantification and blind generalization

![Quantitative accuracy and blind generalization](figures/fig2_quantification_blind.png)

Multi-run DIA `protein_matrix` is strictly gated per run on `run_precursor_q <= fdr` (0% ungated transfer fill).

| Dataset & species | Expected log2 A/B | CUPELLA n | CUPELLA med | CUPELLA IQR | CUPELLA miss | AlphaDIA med | AlphaDIA IQR | AlphaDIA miss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HYE 4-run Human (dev) | 0.00 | 5,353 | 0.000 | 0.193 | 7.29% | 0.000 | 0.201 | 6.23% |
| HYE 4-run Yeast (dev) | 1.00 | 2,114 | 1.030 | 0.252 | 19.11% | 1.206 | 0.310 | 13.45% |
| HYE 4-run *E. coli* all (dev) | -2.00 | 381 | -2.008 | 0.313 | 28.35% | -2.328 | 0.407 | 22.58% |
| HYE Gamma Human (0.1 holdout) | 0.00 | 5,312 | 0.000 | 0.130 | 2.01% | — | — | — |
| HYE Gamma Yeast (0.1 holdout) | 1.00 | 2,158 | 0.971 | 0.191 | 9.22% | — | — | — |
| HYE Gamma *E. coli* all (0.1 holdout) | -2.00 | 344 | -2.075 | 0.252 | 24.93% | — | — | — |

On the PXD002099 4-run DDA MaxLFQ dilution series (`n = 46` UPS1 proteins, 4-run wall 13.10 s), median log2 fold changes are +2.278 (10/2, expected +2.322), +3.977 (25/2, expected +3.644), and +4.922 (50/2, expected +4.644), with yeast at -0.015, -0.014, and -0.046.

### Open-tier benchmark (0.6.0 vs. 0.7.0)

On the open-tier DIA suite (4 datasets, 16 CPU threads, rev 2 unique precursors), 0.7.0 leads AlphaDIA 2.8.0 on **4/4** by +2.7% to +93.0% for protein-filtered precursors, beats disjoint AlphaDIA `pg.master_protein` on **4/4** and legacy Exploris `pg.matrix` (8,065 vs. 7,970), and finishes Exploris 4-run in 1,112.5 s unpaired (1.83x faster unpaired than AlphaDIA 2,040 s on 8 CPUs + L4 GPU).

Point estimates for all-foreign PG eFDP are lower than AlphaDIA on **4/4** (1.22%, 3.07%, 2.43%, 2.67%; Fig. 2d shows 95% counting intervals), and 0.7.0 beats AlphaDIA on both Yeast and *E. coli* 9-fold bias. Disjoint AlphaDIA `pg.master_protein` counts are 1,531 (SWATH), 6,492 (HeLa 2h), 6,927 (Mouse), and 7,563 (Exploris).

| Open-tier benchmark | CUPELLA 0.6.0 | AlphaDIA 2.8.0 | CUPELLA 0.7.0 |
|---|---:|---:|---:|
| SWATH Kidney (PXD000954) pf precs | 15,103 | 7,750 | 14,960 |
| SWATH Kidney proteins (1% q) | 2,423 | 1,665 | 2,413 |
| SWATH Kidney all-foreign PG eFDP | 1.22% | 2.14% | 1.22% |
| HeLa 2h DIA pf precs | 66,394 | 63,506 | 66,539 |
| HeLa 2h DIA proteins (1% q) | 6,587 | 7,218 | 6,584 |
| HeLa 2h DIA all-foreign PG eFDP | 3.01% | 4.71% | 3.07% |
| HeLa 2h DIA *P. furiosus* PG eFDP | 1.17% | — | 1.17% |
| Mouse Cortex DIA pf precs | 70,501 | 68,510 | 70,373 |
| Mouse Cortex DIA proteins (1% q) | 7,050 | 7,925 | 7,026 |
| Mouse Cortex DIA all-foreign PG eFDP | 2.45% | 2.81% | 2.43% |
| Mouse Cortex DIA *P. furiosus* PG eFDP | 1.34% | — | 1.08% |
| Exploris HYE 4-run unique pf precs | 57,052 | 55,181 | 57,393 |
| Exploris HYE 4-run proteins (1% q) | 7,992 | 7,970 | 8,065 |
| Exploris HYE 4-run all-foreign PG eFDP | 2.86% | 2.94% | 2.67% |
| Exploris HYE 4-run *P. furiosus* PG eFDP | 1.21% | 1.82% | 1.60% |
| Exploris HYE 4-run `psms.tsv` (MiB) | 496.24 | — | 493.52 |
| Exploris HYE 4-run wall (s) | 1,538.65 | 2,040.15 | 1,112.45 |
| Exploris 9-fold HYE Yeast abs bias | 0.091 | 0.385 | 0.076 |
| Exploris 9-fold HYE *E. coli* abs bias | 0.199 | 0.188 | 0.186 |
| DIA MBR null absent Yeast (%) | 3.97% | — | 4.49% |
| DIA MBR null absent *E. coli* (%) | 2.19% | — | 2.44% |
| DIA MBR null absent Entrapment (k) | 49 | — | 59 |

Exploris 4-run `psms.tsv` is 493.52 MiB (517.50 decimal MB; `peptides.tsv` 101.88 MiB). Default Exploris 9-fold quant is 5,215 Human / 486 Yeast / 304 *E. coli* (AlphaDIA: 5,364 / 472 / 288); Yeast IQR tightens to 0.548 (*E. coli* 0.469).

Standalone no-MBR control: searching the Human-only HeLa 2h run alone against the HYE library yields 6,509 Human, 35 Yeast, 12 *E. coli*, and 79 Entrapment at 1% protein q-value, confirming opt-in `run_protein_q <= 0.01` MBR (26 Yeast, 9 *E. coli*, 40 Entrapment) adds zero false transfer above the standalone floor.

## Search space, build flags & internal scaling

- **Hard-wired search space:** Default `trypsin` DDA searches 7–35 aa, up to 2 missed cleavages, up to 2 variable mods, charge 2–4, and 400–6000 Da (non-tryptic `enzyme`, custom mods, and `TMT` are DDA-only; DIA fails closed with `ValueError`). Library-free DIA searches 7–25 aa, 0 missed cleavages, charge 2–3.
- **Additional options & zero `scikit-learn`:** `modifications` accepts `no_carbamidomethyl` (`noc`); `CUPELLA_DISABLE_OPENMP=1` compiles single-threaded. Version 0.7.0 requires only `numpy`, `scipy`, and `pandas` (built-in C++20 HistGBDT, zero `scikit-learn` runtime dependency).
- **Rescoring architecture:** DIA rescoring blends C++20 HistGBDT (`max_depth=5`, `max_leaf_nodes=31`, `min_samples_leaf=40`, `l2=10` outer / 20 joint, `lr=0.05` / 0.20) with L2 IRLS (0.8 / 0.2) above 200 positive and 500 negative anchors, linear IRLS below that, or base score on nulls (`diagnostics["rescoring"]["rescorer_backend"]`).
- **Multi-run & streaming DDA scaling:** Leave-one-run-out profile features run for `n_runs <= 32`; nearest-neighbor RT alignment caps at `max_nbr = 8` above 16 runs; large nonspecific or semi-tryptic DDA proteomes (`> 12M` estimated occurrences) stream across `<= 32` disjoint I/L-hash shards (9.97 GiB on unmodified full-human nonspecific; ~12.3 GiB on full-human semi-tryptic; ~0.6–0.7% PSM delta vs. unsharded).

## Known issues (0.7.0)

Compared with live 0.6.0, 0.7.0 improves 96 metrics and trades 93 minor regressions across 389 tracked metrics (200 tied, including 6 new-in-0.7.0 placeholder-base rows; 0 keys dropped from 0.6.0).

- **Weyl + early-stop redraw, DIA-phospho precursor/RSS & container jitter (17 eFDP, 19 depth, 24 quant, 6 wall/load, 15 RSS, 5 seed, 4 twin-entrapment, 3 MBR):** Duplicate-free golden-ratio Weyl stratification and final-distribution early stopping redraw subsamples symmetrically while keeping all 4 open-tier PG eFDPs below AlphaDIA (1.22%–3.07%) and trimming balanced AB/BA SWATH wall time (-2.8% mean; flat RSS +21.9 MiB).
- **Negative-control, semi-tryptic & cross-species tails:** Yeast + *P. furiosus* DIA vs. *E. coli* gives 0 at 1% and 8 precursors at 5%; unmodified yeast PTM (Phospho@STY-only) gives 0 at 1% and 6 at 5%; *E. coli* DDA vs. human gives 34 PSMs at 1% (0 PGs, 59 at 5%) from 12 exact conserved homologs. Semi-tryptic DDA on 2 fmol yeast gives ~1.35% eFDP at 1% q-value.
- **Open constants (9) & ceilings:** Three open cliffs (`pre_tol`, `ms2_tol t4 df = 4`, `a4_min_unclaimed = 2`) plus 6 flat/infra seed-path constants across 53 swept entries in `C3_CONSTANT_AUDIT.md`. `HGB cap = 600` and `oof_max = 4` bind on large DIA sets; unfiltered `E/(D_E/3)` spans 1.08–1.81.

## Documentation & Audit Artifacts

- `METHOD.md`: architecture and verified `file:line` map (`src_sha256` formula documented).
- `CLAIM.md`: verified guarantees (187 `pytest` tests, zero `scikit-learn` runtime) and non-claims.
- `C3_CONSTANT_AUDIT.md`: constant sensitivity sweeps (53 swept constants; 9 open, 3 cliffs).
- `CHANGELOG.md`: version history from 0.1.0 through 0.7.0.
- `LICENSE`: Apache License 2.0 (`NOTICE` and `CITATION.cff` included).
