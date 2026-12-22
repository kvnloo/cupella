# CUPELLA

CUPELLA is an Apache-2.0, zero-tuning-knobs, entrapment-audited mass-spectrometry proteomics engine for DIA and DDA identification, PTM site localization, and protein quantification.

It runs strictly on CPU using a C++20/OpenMP core and open formats (centroided `.mzML` or `.mgf`, `.fasta`, and optional `.tsv` spectral libraries), with no proprietary binaries and no user-set tolerance switches.

## Key capabilities

- **Self-calibrating DIA and DDA:** Auto-detects high-resolution vs. ion-trap MS2, derives Pass-2 `ms2_tol` from exact `Student-t(df=4)` vs. empirical Poisson MS2 peak density and `rt_w_coel` from empirical MAD ratio (replacing 3 open cliffs; 3 cliffs / 9 open constants remain), with an outlier-capped 99.5th-percentile anchor-tail RT window.
- **Fast rank-0-exact DDA indexing:** Flat contiguous peptide arenas and a 1/128-Da packed `uint16_t` branch-and-bound pre-filter search 137k Orbitrap spectra in 24.18 s isolated end-to-end on a 16-CPU cloud container (paired same-container vs. 0.4.0: 24.31 to 24.18 s).
- **Thread-local paged DIA storage & exact shuffle invariance:** Thread-local `page_rows` scratch (5.6x lower sparse RSS), immediate chunk release, streaming winner joins, and content-canonical spectrum ordering (1.000000 Jaccard & 0.0 diff under intra-file XML `<spectrum>` permutation on both DDA & DIA).
- **108-feature DIA rescoring & bitwise column quotient:** Adds 4 fragment log-ratio interference asymmetry features and 3 T/D-blind same-apex alias crowding features (101 to 108), deduplicates dual-seed positives by `entity_key`, and drops exact-constant/duplicate columns before HGB fitting with 0.0 bit-for-bit parity (plus PR #15 Categorical `run_id` guard).
- **Stationary Sinkhorn DIA decoys:** 3 collision-free paired decoys per target (`m = 3`) via conditional `p`-stationary 20x20 Sinkhorn-Knopp transport, a probit-space 124-parameter terminal-aware Ridge `iRT` model, and an optional `decoy_seed` for multi-seed robustness tests.
- **Evidence-weighted cross-fit protein FDR:** 5-fold out-of-fold, T/D-symmetric evidence-weighted Occam parsimony with unbiased hash tie-breaking, preventing foreign orthologues from stealing shared peptides via noise-peptide counts or alphabetical order.
- **Unbiased Godambe PTM localization & subgroup phospho FDR:** Evaluates positional isomers on a 7-class Bayes-factor universe with Fu & Qian subgroup Multi-Knockoff+ phospho FDR (0 false calls on unmodified *E. coli* at 1% & 5% FLR, +0 loss on 5/5 `PXD007058` pools) and unconditional Godambe empirical-Bayes `pAla` calibration.
- **Custom modifications, TMT10/TMTpro & biological proteases:** DDA-mode custom static/variable mods (DIA fails closed) (`Acetyl@N-term`, `Deamidation@NQ`, `Name@Res:mass`, `static:Name@Res:mass`), `TMT10`/`TMT11`/`TMTpro` (6.32 mDa doublet-resolving reporter quant), and `enzyme` (`trypsin`, `semi-tryptic`, `lysc`, `chymotrypsin`, `gluc`, `nonspecific`/`hla`).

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

# Phosphorylation site localization with pAla calibration
cupella search phospho.mzML --fasta proteome.fasta --mod Phospho@STY --mod pAla --out results_ptm/

# TMT-10plex + oxidation/deamidation or non-specific / HLA-I search
cupella search tmt.mzML --fasta proteome.fasta --mod TMT10 --mod Oxidation@M --mod Deamidation@NQ --out results_tmt/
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

All 0.6.0 DIA runs use the built-in standalone C++20 HistGBDT (zero `scikit-learn` runtime dependency, `-ffp-contract=off`, 16 CPU threads, 0 GPU).

Peak search `VmHWM` drops on every DIA dataset vs. 0.4.0 (zero memory regressions): 24.43 GiB on Exploris 4-run (1,539 s, 463 s faster than 0.4.0 and 501 s faster than AlphaDIA GPU), 20.57 GiB on SWATH (same-container 486.5 s vs. 638.3 s, 1.31x faster and 1,403.5 MiB lower), 18.89 GiB on HeLa 2h, 18.87 GiB on Mouse, and 4.11 GiB on *E. coli* 6-frag.

Entrapment FDP uses `eFDP = E * (1 + 1/r) / (T + E)` at nominal 1% `q`-value.

### DDA identification and speed (16 CPU threads, CPU vs. CPU)

Incumbents required manual analyzer tolerances (±0.5 Da ITMS or ±20 ppm FTMS); CUPELLA auto-detected both with no flags. Table 1 reports fresh isolated 16-CPU cloud-container timings for CUPELLA 0.6.0 (Cond. B 24.18 s, 2.0x vs. Sage 47.28 s on the dedicated reference host; same-container paired 0.4.0 vs. 0.6.0 is 24.31 vs. 24.18 s with identical counts across all 6 DDA sets).

| Dataset & method (split) | Tolerance | Wall (s) | PSM (1% q) | PSM eFDP | Pep (1% q) | Prot (1% q) | Prot eFDP |
|---|---|---:|---:|---:|---:|---:|---:|
| DDA 2 fmol — CUPELLA 0.6.0 (dev, ITMS) | auto | 5.90 | 8,644 | 0.85% | 7,155 | 1,574 | 0.84% |
| DDA 2 fmol — Sage 0.14.6 (dev, ITMS) | ±0.5 Da | 21.00 | 7,179 | 0.79% | 6,111 | 1,526 | 0.62% |
| DDA 2 fmol — Sage 0.14.6 default (dev, ITMS) | ±20 ppm | — | 452 | 2.14% | — | — | — |
| DDA 2 fmol — Comet + Percolator (dev, ITMS) | 1.0005 bin | 11.38 | 7,120 | 1.14% | 6,018 | — | — |
| DDA 3-run — CUPELLA 0.6.0 (dev, ITMS) | auto | 11.12 | 23,194 | 1.24% | 9,182 | 1,616 | 0.81% |
| DDA 3-run — Sage 0.14.6 (dev, ITMS) | ±0.5 Da | 40.22 | 19,151 | 1.05% | 7,998 | 1,573 | 0.96% |
| DDA 25 fmol — CUPELLA 0.6.0 (0.1 holdout) | auto | 5.52 | 6,939 | 1.15% | 5,300 | 1,054 | 1.60% |
| DDA 25 fmol — Sage 0.14.6 (0.1 holdout) | ±0.5 Da | 22.07 | 5,659 | 1.85% | 4,614 | 1,051 | 1.78% |
| DDA 50 fmol r2 — CUPELLA 0.6.0 (0.2 holdout) | auto | 5.36 | 6,353 | 0.92% | 4,809 | 969 | 1.35% |
| DDA 50 fmol r2 — Sage 0.14.6 (0.2 holdout) | ±0.5 Da | 15.80 | 4,939 | 1.22% | 4,032 | 947 | 1.19% |
| HYE Cond. A — CUPELLA 0.6.0 (0.2 holdout, FTMS) | auto (high-res) | 24.10 | 63,717 | 0.89% | 42,013 | 6,117 | 0.95% |
| HYE Cond. A — Sage 0.14.6 (0.2 holdout, FTMS) | ±20 ppm | 46.73 | 58,211 | 0.94% | 39,048 | 5,931 lead (6,677 raw) | 1.13% |
| HYE Cond. B — CUPELLA 0.6.0 (blind, FTMS) | auto (high-res) | 24.18 | 64,891 | 0.98% | 41,983 | 5,956 | 1.13% |
| HYE Cond. B — Sage 0.14.6 (blind, FTMS) | ±20 ppm | 47.28 | 59,019 | 0.89% | 39,231 | 5,881 lead (6,639 raw) | 0.94% |

### DIA identification, calibration, and speed

AlphaDIA 2.8.0 timed out after 1,200 s loading `.mzML` on a single run, so AlphaDIA was timed from pre-converted HDF files on a GPU-equipped host. Because AlphaDIA enforces both `precursor.qval <= 0.01` and `pg.qval <= 0.01`, we also report CUPELLA's matching double-filtered precursor eFDP (`Prot-filt eFDP`).

| Dataset & method (split) | Hardware / Input | Wall (s) | Prec (1% q) | Prec eFDP | Prot-filt eFDP | Prot (1% q) | Prot eFDP |
|---|---|---:|---:|---:|---:|---:|---:|
| *E. coli* 6-frag — CUPELLA 0.6.0 (dev) | CPU 16t / mzML | 58.59 | 10,103 | 1.76% | 0.77% | 1,557 | 4.62% |
| *E. coli* top-12 — CUPELLA 0.6.0 (dev) | CPU 16t / mzML | 98.41 | 10,236 | 1.86% | 0.72% | 1,555 | 4.28% |
| *E. coli* lib-free — CUPELLA 0.6.0 (dev) | CPU 16t / mzML | 64.44 | 7,412 | 1.73% | — | 1,321 | 3.38% |
| *E. coli* top-12 — AlphaDIA 2.8.0 (dev) | CPU+GPU host / HDF | 196.37 | 10,016 | 0.94% | 0.94% | 1,502 | 4.91% |
| HYE 4-run — CUPELLA 0.6.0 (dev) | CPU 16t / mzML | 1497.65 | 75,458 | 1.36% | 0.20% | 9,078 | 1.55% |
| HYE 4-run — AlphaDIA 2.8.0 (dev) | CPU+GPU host / HDF | 870.20 | 73,038 | 1.04% | 1.04% | 9,356 | 2.57% |
| HYE Gamma 2-run — CUPELLA 0.6.0 (0.1 holdout) | CPU 16t / mzML | 819.77 | 74,807 | 1.39% | 0.27% | 8,918 | 2.08% |
| HeLa 0.5h — CUPELLA 0.6.0 (0.1 holdout) | CPU 16t / mzML | 370.41 | 34,108 | 1.17% | 0.15% | 4,470 | 1.29% |
| HeLa 1h — CUPELLA 0.6.0 (0.2 holdout) | CPU 16t / mzML | 520.58 | 51,305 | 1.38% | 0.25% | 5,509 | 1.92% |
| Yeast 1-run — CUPELLA 0.6.0 (0.2 holdout) | CPU 16t / mzML | 373.12 | 43,286 | 1.28% | 0.24% | 3,993 | 2.20% |
| Human 1-run — CUPELLA 0.6.0 (0.3 holdout) | CPU 16t / mzML | 363.05 | 58,724 | 1.32% | 0.27% | 6,027 | 1.91% |

On HYE 4-run, 0.6.0 reports 75,458 global precursors (1.36% eFDP), 74,632 protein-filtered precursors (0.20% eFDP), and 9,078 proteins (1.55% eFDP) in 1,497.7 s (25.49 GiB; Human-centered E. coli median -2.004, bias 0.004).

Multi-run DIA `psms.tsv` emits one row per `(precursor, run)` with `precursor_q`, `run_precursor_q`, and `run_protein_q` (each row's per-run inferred protein-group q-value, so distinct peptides in one global group can differ per run). At 1% with `protein_q <= 0.01`, HYE 4-run has 295,307 raw rows, 74,632 unique global, and 78,646 union-of-per-run (mean 56,961.5/run).

HYE Gamma has 147,694 raw rows, 73,907 unique global, and 76,071 union-of-per-run (mean 67,429.0/run). Exploris 4-run has 227,046 raw rows, 57,052 unique global, and 60,720 union-of-per-run (mean 46,480.5/run).

### Null controls, seed spread, and shuffle invariance

Strict never-run *P. furiosus* (`PYRFU`, 34,756) and *A. thaliana* (`ARATH`, 257,470) return 0/0/0 on 0.6.0 (`used_rescoring=False`), as do 4 DIA structureless sizes (500..30,000), 2 real-DIA depth/TIC-ramp nulls, all 6 enzyme nulls, `TMT10+Acetyl+Deam`, Mouse Cortex DIA, and 4 DDA structureless sizes.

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

Intra-file XML `<spectrum>` permutation + index renumbering gives `max|score diff| = 0.0` and protein Jaccard 1.000000 on both DDA and DIA. Two-run DIA rename + reversal (1,927,968 rows), *E. coli* 6-frag (`1t == 4t == 16t`), HGB column-quotient parity (571,637 rows), and Mouse Cortex (4,510,308 rows, `8t` vs. `16t`) all give `max|score diff| = 0.0` and `max|q diff| = 0.0`.

### DDA phosphorylation site localization FLR (PXD007058)

Removing the `any_hit` filter from the Godambe sandwich eliminates `beta_0 = 1.0` upper-bound clamping across all 12 tested runs (unmodified *E. coli* 1.000 to 0.754; all phospho pools 0.43–0.57) and trims false calls on 5 of 7 internal slices at unchanged top-1 accuracy.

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
| HYE 4-run Human (dev) | 0.00 | 5,354 | -0.000 | 0.193 | 7.27% | 0.000 | 0.201 | 6.23% |
| HYE 4-run Yeast (dev) | 1.00 | 2,127 | 1.034 | 0.261 | 18.83% | 1.206 | 0.310 | 13.45% |
| HYE 4-run *E. coli* all (dev) | -2.00 | 377 | -2.004 | 0.311 | 28.79% | -2.328 | 0.407 | 22.58% |
| HYE Gamma Human (0.1 holdout) | 0.00 | 5,321 | 0.000 | 0.130 | 2.06% | — | — | — |
| HYE Gamma Yeast (0.1 holdout) | 1.00 | 2,162 | 0.971 | 0.189 | 9.05% | — | — | — |
| HYE Gamma *E. coli* all (0.1 holdout) | -2.00 | 348 | -2.073 | 0.285 | 24.60% | — | — | — |

On the PXD002099 4-run DDA MaxLFQ dilution series (`n = 46` UPS1 proteins, unchanged from 0.3.0), median log2 fold changes are +2.278 (10/2, expected +2.322), +3.977 (25/2, expected +3.644), and +4.922 (50/2, expected +4.644), with yeast at -0.015, -0.014, and -0.046.

### Open-tier benchmark (0.4.0 vs. 0.6.0)

On the open-tier DIA suite (4 datasets, 16 CPU threads, rev 2 unique precursors; guided design), 0.6.0 leads AlphaDIA 2.8.0 on **4/4** by +2.9% to +94.9% for protein-filtered precursors and cuts all-foreign PG eFDP below AlphaDIA on 4/4 (1.22%, 3.01%, 2.45%, 2.86%), finishing Exploris 4-run in 1,539 s on 16 CPUs (501 s faster than AlphaDIA 2,040 s on 8 CPUs + L4 GPU).

AlphaDIA `pg.name` counts overlapping shared-peptide subsets separately (198–1,480 duplicated accessions); disjoint `pg.master_protein` counts (0 duplicates, matching CUPELLA Occam) are 1,531 (SWATH), 6,492 (HeLa 2h), 6,927 (Mouse), and 7,563 (Exploris). CUPELLA 0.6.0 leads disjoint `pg.master_protein` on 4/4 and beats legacy Exploris `pg.matrix` (7,992 vs. 7,970).

| Open-tier benchmark | CUPELLA 0.4.0 | AlphaDIA 2.8.0 | CUPELLA 0.6.0 |
|---|---:|---:|---:|
| SWATH Kidney (PXD000954) pf precs | 14,846 | 7,750 | 15,103 |
| SWATH Kidney proteins (1% q) | 2,436 | 1,665 | 2,423 |
| SWATH Kidney all-foreign PG eFDP | 1.90% | 2.14% | 1.22% |
| HeLa 2h DIA pf precs | 66,421 | 63,506 | 66,394 |
| HeLa 2h DIA proteins (1% q) | 6,587 | 7,218 | 6,587 |
| HeLa 2h DIA all-foreign PG eFDP | 3.45% | 4.71% | 3.01% |
| HeLa 2h DIA *P. furiosus* PG eFDP | 1.00% | — | 1.17% |
| Mouse Cortex DIA pf precs | 70,131 | 68,510 | 70,501 |
| Mouse Cortex DIA proteins (1% q) | 6,996 | 7,925 | 7,050 |
| Mouse Cortex DIA all-foreign PG eFDP | 2.34% | 2.81% | 2.45% |
| Mouse Cortex DIA *P. furiosus* PG eFDP | 1.08% | — | 1.34% |
| Exploris HYE 4-run unique pf precs | 57,428 | 55,181 | 57,052 |
| Exploris HYE 4-run proteins (1% q) | 8,082 | 7,970 | 7,992 |
| Exploris HYE 4-run all-foreign PG eFDP | 2.64% | 2.94% | 2.86% |
| Exploris HYE 4-run *P. furiosus* PG eFDP | 1.00% | 1.82% | 1.21% |
| Exploris HYE 4-run `psms.tsv` (MiB) | 494.00 | — | 496.24 |
| Exploris HYE 4-run wall (s) | 2,001.64 | 2,040.15 | 1,538.65 |
| Exploris 9-fold HYE Yeast abs bias | 0.068 | 0.385 | 0.091 |
| Exploris 9-fold HYE *E. coli* abs bias | 0.187 | 0.188 | 0.199 |
| DIA MBR null absent Yeast (%) | 4.36% | — | 3.97% |
| DIA MBR null absent *E. coli* (%) | 2.44% | — | 2.19% |
| DIA MBR null absent Entrapment (k) | 62 | — | 49 |

Exploris 4-run `psms.tsv` is 496.24 MiB (520.35 decimal MB; `peptides.tsv` 102.60 MiB). Default Exploris 9-fold quant is 5,197 Human / 492 Yeast / 306 *E. coli* (AlphaDIA: 5,364 / 472 / 288); IQRs tighten on Yeast (0.572 to 0.563) and *E. coli* (0.470 to 0.457).

## Search space, build flags & internal scaling

- **Hard-wired search space:** Default `trypsin` DDA searches 7–35 aa, up to 2 missed cleavages, up to 2 variable mods, charge 2–4, and 400–6000 Da (non-tryptic `enzyme`, custom mods, and `TMT` are DDA-only; DIA fails closed with `ValueError`). Library-free DIA searches 7–25 aa, 0 missed cleavages, charge 2–3 using a heuristic analytical fragment-intensity model.
- **Additional options & zero `scikit-learn`:** `modifications` accepts `no_carbamidomethyl` (`noc`) to disable static C+57.0215; setting `CUPELLA_DISABLE_OPENMP=1` at build time compiles single-threaded. Version 0.6.0 requires only `numpy`, `scipy`, and `pandas` (built-in C++20 HistGBDT, zero `scikit-learn` runtime dependency).
- **Rescoring architecture:** DIA rescoring blends C++20 HistGBDT (`max_depth=5`, `max_leaf_nodes=31`, `min_samples_leaf=40`, `l2=10` outer / 20 joint, `lr=0.05` / 0.20) with L2 IRLS (0.8 / 0.2) above 200 positive and 500 negative anchors, linear IRLS below that, or base score on nulls (`diagnostics["rescoring"]["rescorer_backend"]`, or `["per_run"][i]` for multi-run).
- **Multi-run scaling:** Leave-one-run-out profile features run for up to 32 runs (`n_runs <= 32`), and nearest-neighbor RT alignment uses up to 8 neighbors above 16 runs (`max_nbr = 8`).

## Known issues (0.6.0)

Compared with live 0.4.0, 0.6.0 improves 113 metrics and trades 76 regressions across 370 tracked metrics (181 tied; 0 keys dropped from 0.4.0; **zero memory regressions** across all 20 tracked benchmark memory metrics).

- **Derived tolerance & C++20 HistGBDT variance (23 eFDP, 15 quant, 9 depth, 6 `pc3a`):** Peak DIA memory drops across every dataset (same-container SWATH 1.31x faster and 1,403.5 MiB lower; DIA wall speedups span 0.96x–1.78x vs. 0.4.0); all 4 open PG eFDPs stay below AlphaDIA (1.22%–3.01%).
- **DDA timings & PTM subgroup FDR (7 DDA/dilution wall on fresh cloud containers, 3 open EThcD PTM, 5 load/wall, 6 seed, 2 TSV):** Same-container DDA timings match 0.4.0 within 0.1–0.7 s (Cond. B faster; paired 3-run DDA RAM 2,369.3 to 2,414.1 MiB). Subgroup phospho FDR gives 0 unmodified *E. coli* calls (5 to 0 / 8 to 0 internal; 27 to 0 / 176 to 0 open-tier).
- **Negative-control & cross-species tails:** Yeast + *P. furiosus* DIA vs. *E. coli* gives 0 at 1% and 8 precursors (8 PGs) at 5%; unmodified yeast PTM gives 0 at 1% and 6 sites at 5%; *E. coli* DDA vs. human gives 34 PSMs at 1% (0 PGs at 1%, 59 PSMs at 5%) from 12 exact conserved sequence homologs.
- **Open constants (9) & ceilings:** Three open cliffs (`pre_tol`, `ms2_tol t4 df = 4`, newly swept `a4_min_unclaimed = 2`) plus 6 flat/infra seed-path constants across 53 swept entries in `C3_CONSTANT_AUDIT.md`. `HGB cap = 600` (13/13) and `oof_max = 4` (59/60) bind; unfiltered `E/(D_E/3)` spans 1.13–1.78.

## Documentation & Audit Artifacts

- `METHOD.md`: architecture and verified `file:line` map (`src_sha256` formula documented).
- `CLAIM.md`: verified guarantees (175 `pytest` tests, zero `scikit-learn` runtime) and non-claims.
- `C3_CONSTANT_AUDIT.md`: constant sensitivity sweeps (53 swept constants; 9 open, 3 cliffs).
- `CHANGELOG.md`: version history from 0.1.0 through 0.6.0.
- `LICENSE`: Apache License 2.0 (`NOTICE` and `CITATION.cff` included).
