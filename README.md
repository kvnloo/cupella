# CUPELLA

CUPELLA is an Apache-2.0, zero-tuning-knobs, entrapment-audited mass-spectrometry proteomics engine for DIA and DDA identification, PTM site localization, and protein quantification.

It runs strictly on CPU using a C++20/OpenMP core and open formats (centroided `.mzML` or `.mgf`, `.fasta`, and optional `.tsv` spectral libraries), with no proprietary binaries and no instrument-specific tolerance switches.

## Key capabilities

- **Self-calibrating DIA and DDA:** Auto-detects high-resolution vs. ion-trap MS2, splits narrow non-staggered guard overlaps, and runs progressive Pass-1 calibration with an outlier-capped 99.5th-percentile anchor-tail RT window for Orbitrap DIA and wide-window TOF SWATH-MS.
- **Fast rank-0-exact DDA indexing:** Flat contiguous peptide arenas and a 1/128-Da packed `uint16_t` branch-and-bound pre-filter search 137k Orbitrap spectra in 18.06 s in-process (25.67 s isolated end-to-end) on 16 CPU threads.
- **Paged DIA storage & lower peak memory:** Explicit outer-page-loop extraction (64 precursors/page), immediate chunk release during packing, streaming winner joins, and omitting the unused full `X_nl_tr` allocation (PR #13) cut `cupella.search()` peak `VmHWM` by 9.2%–31.5% across 5 paired DIA sets (up to 31.5% on Exploris 4-run) with unchanged arithmetic.
- **108-feature DIA rescoring & bitwise column quotient:** Adds 4 fragment log-ratio interference asymmetry features and 3 T/D-blind same-apex alias crowding features (101 to 108), deduplicates dual-seed positives by `entity_key`, and drops exact-constant/duplicate columns before HGB fitting with 0.0 bit-for-bit parity (plus PR #15 Categorical `run_id` guard).
- **Stationary Sinkhorn DIA decoys:** 3 collision-free paired decoys per target (`m = 3`) via conditional `p`-stationary 20x20 Sinkhorn-Knopp transport, a probit-space 124-parameter terminal-aware Ridge `iRT` model, and an optional `decoy_seed` for multi-seed robustness tests.
- **Evidence-weighted cross-fit protein FDR:** 5-fold out-of-fold, T/D-symmetric evidence-weighted Occam parsimony with unbiased hash tie-breaking, preventing foreign orthologues from stealing shared peptides via noise-peptide counts or alphabetical order.
- **Unbiased Godambe PTM localization:** Evaluates positional isomers on a shared active-slot 7-class Bayes-factor channel universe, calibrated post-FDR with an unconditional Godambe empirical-Bayes `pAla` prior (including all-zero in-range cuts to remove truncated-Bernoulli bias).
- **Compact default output & reproducibility:** Filters exported DIA `psms.tsv` to `precursor_q <= max(fdr, 0.05) OR run_precursor_q <= max(fdr, 0.05)` (DDA uses `spectrum_q`, `peptides.tsv` uses `peptide_q`; `--all-rows` exports unfiltered) with overflow-safe `log2`-sum-exp quantification and deterministic shuffle invariance.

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

The single public entry point accepts only `(spectra, fasta=None, *, library=None, modifications=None, design=None, fdr=0.01, flr=0.01, threads=None)` with zero user-facing tuning knobs.

## Benchmarks

![Identification, speed, entrapment FDP, and PTM FLR](figures/fig1_identification_calibration.png)

All 0.4.0 DIA runs executed in fresh isolated 16-CPU cloud containers (0 GPU, 64–80 GiB RAM, `scikit-learn 1.10.0`). DDA and PTM math are unchanged from 0.3.2 (verified live: DDA 2 fmol 8,644/38 PSMs, 1,574/7 proteins, 0/0 wrong-species nulls; PTM EThcD `beta_0` 0.5716).

Peak `VmHWM` (measured right after `cupella.search()`, before sorting) with the 7 added features and per-run `run_protein_q` is 25.02 GiB on Exploris 4-run (vs. 24.19 in 0.3.2 and 35.31 in 0.3.1), 21.82 GiB on SWATH, 20.07 GiB on HeLa 2h, 19.46 GiB on Mouse, and 4.23 GiB on *E. coli* 6-frag.

Entrapment FDP uses `eFDP = E * (1 + 1/r) / (T + E)` at nominal 1% `q`-value.

### DDA identification and speed (16 CPU threads, CPU vs. CPU)

Incumbents required manual analyzer tolerances (±0.5 Da ITMS or ±20 ppm FTMS); CUPELLA auto-detected both with no flags. Table 1 carries forward unchanged DDA runs (in-process time; Cond. B 18.06 s, 2.6x vs. Sage 47.28 s; isolated end-to-end Cond. B is 25.67 s).

| Dataset & method (split) | Tolerance | Wall (s) | PSM (1% q) | PSM eFDP | Pep (1% q) | Prot (1% q) | Prot eFDP |
|---|---|---:|---:|---:|---:|---:|---:|
| DDA 2 fmol — CUPELLA 0.4.0 (dev, ITMS) | auto | 4.30 | 8,644 | 0.85% | 7,155 | 1,574 | 0.84% |
| DDA 2 fmol — Sage 0.14.6 (dev, ITMS) | ±0.5 Da | 21.00 | 7,179 | 0.79% | 6,111 | 1,526 | 0.62% |
| DDA 2 fmol — Sage 0.14.6 default (dev, ITMS) | ±20 ppm | — | 452 | 2.14% | — | — | — |
| DDA 2 fmol — Comet + Percolator (dev, ITMS) | 1.0005 bin | 11.38 | 7,120 | 1.14% | 6,018 | — | — |
| DDA 3-run — CUPELLA 0.4.0 (dev, ITMS) | auto | 7.58 | 23,194 | 1.24% | 9,182 | 1,616 | 0.81% |
| DDA 3-run — Sage 0.14.6 (dev, ITMS) | ±0.5 Da | 40.22 | 19,151 | 1.05% | 7,998 | 1,573 | 0.96% |
| DDA 25 fmol — CUPELLA 0.4.0 (0.1 holdout) | auto | 3.21 | 6,939 | 1.15% | 5,300 | 1,054 | 1.60% |
| DDA 25 fmol — Sage 0.14.6 (0.1 holdout) | ±0.5 Da | 22.07 | 5,659 | 1.85% | 4,614 | 1,051 | 1.78% |
| DDA 50 fmol r2 — CUPELLA 0.4.0 (0.2 holdout) | auto | 3.64 | 6,353 | 0.92% | 4,809 | 969 | 1.35% |
| DDA 50 fmol r2 — Sage 0.14.6 (0.2 holdout) | ±0.5 Da | 15.80 | 4,939 | 1.22% | 4,032 | 947 | 1.19% |
| HYE Cond. A — CUPELLA 0.4.0 (0.2 holdout, FTMS) | auto (high-res) | 17.37 | 63,717 | 0.89% | 42,013 | 6,117 | 0.95% |
| HYE Cond. A — Sage 0.14.6 (0.2 holdout, FTMS) | ±20 ppm | 46.73 | 58,211 | 0.94% | 39,048 | 5,931 lead (6,677 raw) | 1.13% |
| HYE Cond. B — CUPELLA 0.4.0 (blind, FTMS) | auto (high-res) | 18.06 | 64,891 | 0.98% | 41,983 | 5,956 | 1.13% |
| HYE Cond. B — Sage 0.14.6 (blind, FTMS) | ±20 ppm | 47.28 | 59,019 | 0.89% | 39,231 | 5,881 lead (6,639 raw) | 0.94% |

### DIA identification, calibration, and speed

AlphaDIA 2.8.0 timed out after 1,200 s loading `.mzML` on a single run, so AlphaDIA was timed from pre-converted HDF files on a GPU-equipped host. Because AlphaDIA enforces both `precursor.qval <= 0.01` and `pg.qval <= 0.01`, we also report CUPELLA's matching double-filtered precursor eFDP (`Prot-filt eFDP`).

| Dataset & method (split) | Hardware / Input | Wall (s) | Prec (1% q) | Prec eFDP | Prot-filt eFDP | Prot (1% q) | Prot eFDP |
|---|---|---:|---:|---:|---:|---:|---:|
| *E. coli* 6-frag — CUPELLA 0.4.0 (dev) | CPU 16t / mzML | 77.63 | 9,942 | 1.58% | 0.72% | 1,551 | 4.41% |
| *E. coli* top-12 — CUPELLA 0.4.0 (dev) | CPU 16t / mzML | 142.84 | 10,024 | 1.73% | 0.62% | 1,509 | 3.69% |
| *E. coli* lib-free — CUPELLA 0.4.0 (dev) | CPU 16t / mzML | 109.83 | 7,293 | 1.69% | — | 1,283 | 3.33% |
| *E. coli* top-12 — AlphaDIA 2.8.0 (dev) | CPU+GPU host / HDF | 196.37 | 10,016 | 0.94% | 0.94% | 1,502 | 4.91% |
| HYE 4-run — CUPELLA 0.4.0 (dev) | CPU 16t / mzML | 1872.52 | 74,981 | 1.43% | 0.28% | 8,992 | 1.86% |
| HYE 4-run — AlphaDIA 2.8.0 (dev) | CPU+GPU host / HDF | 870.20 | 73,038 | 1.04% | 1.04% | 9,356 | 2.57% |
| HYE Gamma 2-run — CUPELLA 0.4.0 (0.1 holdout) | CPU 16t / mzML | 1131.71 | 74,661 | 1.40% | 0.25% | 8,964 | 1.87% |
| HeLa 0.5h — CUPELLA 0.4.0 (0.1 holdout) | CPU 16t / mzML | 660.35 | 34,000 | 1.37% | 0.18% | 4,476 | 1.24% |
| HeLa 1h — CUPELLA 0.4.0 (0.2 holdout) | CPU 16t / mzML | 499.26 | 51,128 | 1.37% | 0.24% | 5,494 | 1.59% |
| Yeast 1-run — CUPELLA 0.4.0 (0.2 holdout) | CPU 16t / mzML | 452.89 | 43,143 | 1.19% | 0.24% | 3,979 | 2.20% |
| Human 1-run — CUPELLA 0.4.0 (0.3 holdout) | CPU 16t / mzML | 461.10 | 58,671 | 1.29% | 0.26% | 6,031 | 1.94% |

On HYE 4-run, 0.4.0 reports 74,981 unfiltered precursors (1.43% eFDP) and 74,121 protein-filtered precursors (0.28% eFDP, matched filter vs. AlphaDIA 73,038 at 1.04% eFDP), and 8,992 proteins (AlphaDIA master: 8,491). Wall times are single container runs.

Multi-run DIA `psms.tsv` emits one row per `(precursor, run)` with `precursor_q`, `run_precursor_q`, and `run_protein_q` (each row's per-run inferred protein-group q-value, so distinct peptides in one global group can differ per run). At 1% with `protein_q <= 0.01`, HYE 4-run has 293,108 raw rows, 74,121 unique global, and 78,284 union-of-per-run (mean 56,714.8/run).

HYE Gamma has 147,510 raw rows, 73,836 unique global, and 75,959 union-of-per-run (mean 67,359.5/run). Exploris 4-run has 228,417 raw rows, 57,428 unique global, and 61,087 union-of-per-run (mean 46,691.5/run).

### Null controls, seed spread, and shuffle invariance

Strict never-run *P. furiosus* (`PYRFU`, 34,756 precs) and *A. thaliana* (`ARATH` excluding `PYRFU`, 257,470 precs) return 0/0/0 on 0.4.0 (`used_rescoring=False`). Mouse Cortex DIA vs. *E. coli* + *P. furiosus* returns 0/0/0, and all 4 constant-density structureless DDA sizes return 0 at 1% and 5% FDR.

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

Two-run DIA rename + reversal with MBR active (1,812,732 rows) gives `max|diff| = 0.0` for score, `precursor_q`, and `run_precursor_q`. *E. coli* 6-frag (`1t == 4t == 16t`) and HGB column-quotient parity (450,301 rows) both give 0.0; Mouse Cortex (4,508,072 rows, `8t` vs. `16t`) gives `max|score diff| = 1.10e-09` and `max|q diff| = 0.0`.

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
| HYE 4-run Human (dev) | 0.00 | 5,330 | 0.000 | 0.193 | 7.01% | 0.000 | 0.201 | 6.23% |
| HYE 4-run Yeast (dev) | 1.00 | 2,105 | 1.035 | 0.259 | 18.54% | 1.206 | 0.310 | 13.45% |
| HYE 4-run *E. coli* all (dev) | -2.00 | 383 | -2.017 | 0.322 | 27.79% | -2.328 | 0.407 | 22.58% |
| HYE Gamma Human (0.1 holdout) | 0.00 | 5,325 | 0.000 | 0.133 | 2.08% | — | — | — |
| HYE Gamma Yeast (0.1 holdout) | 1.00 | 2,162 | 0.974 | 0.187 | 9.63% | — | — | — |
| HYE Gamma *E. coli* all (0.1 holdout) | -2.00 | 347 | -2.090 | 0.263 | 24.93% | — | — | — |

On the PXD002099 4-run DDA MaxLFQ dilution series (`n = 46` UPS1 proteins, unchanged from 0.3.0), median log2 fold changes are +2.278 (10/2, expected +2.322), +3.977 (25/2, expected +3.644), and +4.922 (50/2, expected +4.644), with yeast at -0.015, -0.014, and -0.046.

### Open-tier benchmark (0.3.2 vs. 0.4.0)

On the open-tier DIA suite (4 datasets, 16 CPU threads, rev 2 unique precursors; guided design; 0.3.2 scored 8W/2T/2L on the unseen sealed tier), 0.4.0 leads AlphaDIA 2.8.0 on **4/4 datasets** by +2.4% to +91.6% for protein-filtered precursors and holds lower all-foreign PG eFDP on 4/4, with Exploris 4-run at 2,002 s (vs. AlphaDIA GPU 2,040 s).

AlphaDIA `pg.name` counts overlapping shared-peptide subsets separately (198–1,480 duplicated accessions); disjoint `pg.master_protein` counts (0 duplicates, matching CUPELLA Occam) are 1,531 (SWATH), 6,492 (HeLa 2h), 6,927 (Mouse), and 7,563 (Exploris). CUPELLA 0.4.0 leads disjoint `pg.master_protein` on 4/4 and beats legacy Exploris `pg.matrix` (8,082 vs. 7,970).

| Open-tier benchmark | CUPELLA 0.3.2 | AlphaDIA 2.8.0 | CUPELLA 0.4.0 |
|---|---:|---:|---:|
| SWATH Kidney (PXD000954) pf precs | 14,052 | 7,750 | 14,846 |
| SWATH Kidney proteins (1% q) | 2,314 | 1,665 | 2,436 |
| SWATH Kidney all-foreign PG eFDP | 1.27% | 2.14% | 1.90% |
| HeLa 2h DIA pf precs | 66,308 | 63,506 | 66,421 |
| HeLa 2h DIA proteins (1% q) | 6,540 | 7,218 | 6,587 |
| HeLa 2h DIA all-foreign PG eFDP | 2.91% | 4.71% | 3.45% |
| HeLa 2h DIA *P. furiosus* PG eFDP | 1.34% | — | 1.00% |
| Mouse Cortex DIA pf precs | 69,880 | 68,510 | 70,131 |
| Mouse Cortex DIA proteins (1% q) | 7,005 | 7,925 | 6,996 |
| Mouse Cortex DIA all-foreign PG eFDP | 2.69% | 2.81% | 2.34% |
| Mouse Cortex DIA *P. furiosus* PG eFDP | 1.35% | — | 1.08% |
| Exploris HYE 4-run unique pf precs | 56,385 | 55,181 | 57,428 |
| Exploris HYE 4-run proteins (1% q) | 7,904 | 7,970 | 8,082 |
| Exploris HYE 4-run all-foreign PG eFDP | 2.83% | 2.94% | 2.64% |
| Exploris HYE 4-run *P. furiosus* PG eFDP | 0.41% | 1.82% | 1.00% |
| Exploris HYE 4-run `psms.tsv` (MiB) | 463.34 | — | 494.00 |
| Exploris HYE 4-run wall (s) | 1,620.96 | 2,040.15 | 2,001.64 |
| Exploris 9-fold HYE Yeast abs bias | 0.057 | 0.385 | 0.068 |
| Exploris 9-fold HYE *E. coli* abs bias | 0.172 | 0.188 | 0.187 |
| DIA MBR null absent Yeast (%) | 4.62% | — | 4.36% |
| DIA MBR null absent *E. coli* (%) | 2.15% | — | 2.44% |
| DIA MBR null absent Entrapment (k) | 70 | — | 62 |

Exploris 4-run `psms.tsv` is 494.00 MiB (518.00 decimal MB, including `run_protein_q`; `peptides.tsv` 101.87 MiB). Default Exploris 9-fold quant is 5,240 Human / 492 Yeast / 308 *E. coli* (AlphaDIA: 5,364 / 472 / 288); IQRs tighten on Yeast (0.594 to 0.572) and *E. coli* (0.481 to 0.470).

## Known issues (0.4.0)

Compared with 0.3.2, 0.4.0 improves 90 metrics and trades 77 regressions across 358 tracked metrics (191 tied; 0 keys dropped from 0.3.2; 12 new paired-entrapment and parity metrics; deterministic metrics carry spread 0):

- **Depth vs. eFDP tradeoff (21 eFDP, 3 PG-count regressions):** Higher precursor depth modestly raises eFDP on some internal sets and HeLa 2h PG (2.91% to 3.45%, still below AlphaDIA 4.71% legacy / 5.22% master). All 4 open sets keep all-foreign PG eFDP below AlphaDIA and `PYRFU` PG eFDP at 0.00%–1.08% (Exploris 0.996%, Mouse 1.08%, HeLa 1.00%, SWATH 0.00%).
- **Memory, runtime & TSV size (14 memory, 10 runtime, 2 TSV-size regressions):** The 7 added features (101 to 108) and `run_protein_q` add +0.01 to +0.85 GiB `VmHWM` on the 5 paired sets (Exploris 24.19 to 25.02 GiB, still 10.3 GiB below 0.3.1), shift Exploris wall time 1,621 to 2,002 s (faster than AlphaDIA GPU 2,040 s), and grow `psms.tsv` 463.34 to 494.00 MiB.
- **Quantification tails (20 regressions):** Adding lower-abundance proteins raises quantified counts on HYE 4-run (5,330 / 2,105 / 383) and Gamma (5,325 / 2,162 / 347) with small IQR/missingness shifts; HYE 4-run *E. coli* bias improves 2.1x (0.036 to 0.017).
- **Absent-species DIA MBR control (1 regression):** Default `protein_matrix` gives 56/1285 (4.36%) Yeast (down from 4.62%), 20/821 (2.44%) *E. coli*, and 62 Entrapment (down from 70). Filtering `run_protein_q <= 0.01` drops Yeast to 2.21% (donor-conditioned 1.67%) and *E. coli* to 1.11% (donor-conditioned 0.87%) at 95.96% Human.
- **Seed spread (6 regressions, 5 seeds on *E. coli* 6-frag):** HGB-only SD improves 8.62 to 4.69 (pairwise 0.61% to 0.72%); fold+HGB pairwise improves 2.27% to 2.26% (SD 22.84 to 33.84); `decoy_seed` gives 3.62% pairwise (SD 44.54 vs. 29.25).
- **Native decoy fairness & binding ceilings:** Unfiltered `E / (D_E / 3)` spans 1.11–1.70 across all 13 logged DIA sets (Gamma 1.28, HYE4 1.39, Exploris 1.67, SWATH 1.70). Both `HGB cap = 600` (12/13 DIA sets) and `oof_max = 4` (55/60 outer folds) remain binding ceilings.
- **Hostile paired-shuffled entrapment (`pc3a`, seed 0):** Same-mass/same-iRT in-parent twins improve on both *E. coli* 6-frag (9,700/51 [1.046%] to 9,759/47 [0.959%]; pf 0.538% to 0.453%) and Mouse Cortex (67,732/448 [1.314%] to 67,787/426 [1.249%]; pf 0.854% to 0.820%, 1.25x faster).
- **Wrong-species *E. coli* DIA (5% FDR) & open constants (10):** 0 at 1%, 8 precs / 8 prots at 5% vs. Yeast + *P. furiosus* (unchanged). Paged storage is claimed strictly for lower peak memory, not crash elimination. 10 open constants remain in `C3_CONSTANT_AUDIT.md` (0 new cliffs).

## Documentation and citation

- `METHOD.md`: Mathematical specification and verified file:line map.
- `C3_CONSTANT_AUDIT.md`: AST/C++ literal inventory, `0.5x / 2x` sweeps (51 constants), and 10 open constants.
- `CLAIM.md`: Verified contracts, trusted base, and explicit non-claims.
- `CHANGELOG.md`: Release history (0.1.0, 0.2.0, 0.3.0, 0.3.1, 0.3.2, and 0.4.0).
- `CITATION.cff`: Machine-readable citation metadata (Apache-2.0, Copyright 2026 Alexander Tarashansky, OpenEvidence).
