# CUPELLA

CUPELLA is an Apache-2.0, zero-tuning-knobs, entrapment-audited mass-spectrometry proteomics engine for DIA and DDA identification, PTM site localization, and protein quantification.

It runs strictly on CPU using a C++20/OpenMP core and open formats (centroided `.mzML` or `.mgf`, `.fasta`, and optional `.tsv` spectral libraries), with no proprietary binaries, no `scikit-learn` runtime dependency, and no user-set tolerance switches.

## Key capabilities

- **Self-trained library-free DIA:** Trains C++20 convolutional intensity (`SpecConvModel`) and retention-time (`RtConvModel`) models from the FASTA and run data with zero external weights, across tryptic, semi-tryptic, nonspecific, and custom-mod searches.
- **Self-calibrating DIA and DDA:** Auto-detects high-res vs. ion-trap MS2, derives DDA precursor tolerance via Grenander-PAVA tail estimation (4–40 ppm bounds, `<20`-match parametric fallback), and derives Pass-2 DIA `ms2_tol` via Student-t(4) vs. Poisson peak density (1 open cliff remains in `C3_CONSTANT_AUDIT.md`).
- **Chimeric DDA unmixing & 1-AA neighbor sharing:** Spectral unmixing, learned fragment modeling, and DDA-only directed 1-AA neighbor sharing lift 1% PSMs by +37% to +141% and protein groups by +6.5% to +40.4% across Orbitrap and TripleTOF benchmarks.
- **Exact standalone C++20 HistGBDT & packed forest scoring:** Zero `scikit-learn` runtime dependency, zero random thinning, L1D flipped-loop binning, bit-exact packed depth-5 scoring, and deterministic C++20 linear algebra (0.0 diff across OpenBLAS thread counts on identical CPU ISAs).
- **Decoy-only continuous fragment competition:** Sets the competition floor from decoy winners, claims theoretical `b`/`y` ions (symmetric on library-free DIA; external TSV decoys strip mod tags in 0.8.0), and keeps exact-sequence positional PTM isomers separate from `I`/`L` orthologs.
- **Asymmetric-Cauchy transition MaxLFQ & strict MBR:** Cuts 9-fold Yeast quantification bias by 79% and *E. coli* bias by 33% on 4-run Exploris HYE while lowering absent-species MBR donor-conditioned transfer 4x–5x below 1% (0.806% Yeast, 0.471% *E. coli*).
- **PTM localization & subgroup FDR:** Derived `r / r_delta(C)` DIA-PTM XIC weighting and Godambe DDA-PTM localization with per-modification subgroup Multi-Knockoff+ FDR.
- **8 proteases, custom mods & TMT:** Supports `trypsin`, `semi-tryptic`, `lysc`, `chymotrypsin`, `gluc`, `aspn`, `argc`, and `nonspecific`/`hla` in DDA and library-free DIA, plus DDA-only `TMT10`/`TMT11`/`TMTpro` reporter quantification.

## Installation

CUPELLA requires Python 3.10+, a C++20 compiler (GCC, Clang, or Apple Clang; OpenMP is detected automatically and optional on macOS), and `zlib` headers.

```bash
pip install .
# Optional extras: AnnData export and faster TSV/arrow string materialization
pip install ".[anndata,fast-io]"
```

## Quick start

```bash
# DDA search against a FASTA database
cupella search sample.mzML --fasta proteome.fasta --out results_dda/

# Library-free DIA search from FASTA alone (self-trained C++20 models)
cupella search dia_run.mzML --fasta proteome.fasta --out results_dia_libfree/

# Library-based DIA search with an optional TSV spectral library
cupella search dia_run1.mzML dia_run2.mzML --library lib.tsv --out results_dia/
```

```python
import cupella

res = cupella.search("sample.mzML", fasta="proteome.fasta", threads=8)
res.psms            # precursor / PSM table with spectrum_q, precursor_q, protein_q
res.peptides        # peptide-level table
res.proteins        # protein-group table
res.protein_matrix  # MaxLFQ log2 protein-group quantities across runs
```

## Benchmarks

All paired 0.7.0 vs. 0.8.0 timings and peak RSS (`VmHWM`) below were measured sequentially inside the same container (`x86_64`, `avx2`/`fma` for heavy DIA; `avx512` for DDA and *E. coli*) with zero `scikit-learn` installed.

![CUPELLA 0.8.0 compared with 0.7.0: DDA identifications, library-free DIA, entrapment error, phosphosites and negative controls](figures/fig1_identification_calibration.png)

### DDA identification & PTM localization (0.7.0 vs. 0.8.0)

| Dataset | 0.7.0 PSMs | 0.8.0 PSMs | 0.7.0 PGs | 0.8.0 PGs | 0.8.0 PG eFDP (%) | 0.7.0 Wall (s) | 0.8.0 Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Yeast UPS1 2 fmol | 8,682 | 12,590 (+45.0%) | 1,574 | 1,825 (+15.9%) | 1.415 | 7.50 | 23.46 |
| Yeast UPS1 50 fmol | 6,382 | 8,742 (+37.0%) | 927 | 1,057 (+14.0%) | 1.316 | 6.02 | 17.16 |
| Orbitrap *E. coli* 01 | 20,624 | 42,381 (+105.5%) | 1,361 | 1,450 (+6.5%) | 4.318 | 9.19 | 35.88 |
| Orbitrap Human 01 | 69,647 | 168,140 (+141.4%) | 4,486 | 5,098 (+13.6%) | 1.560 | 28.56 | 108.53 |
| TripleTOF Guo 002 | 22,077 | 36,935 (+67.3%) | 2,189 | 3,073 (+40.4%) | 1.608 | 19.53 | 86.02 |
| TripleTOF Petrik 005 | 11,188 | 16,742 (+49.6%) | 2,937 | 3,485 (+18.7%) | 1.420 | 19.23 | 68.10 |

Chimeric unmixing and learned fragment models add 2.9x–4.4x DDA runtime in exchange for the +37% to +141% PSM and +6.5% to +40.4% protein-group gains above. Co-isolated secondary DDA matches carry slightly higher entrapment error (2.3%–2.9% vs. 0.5%–0.8% for primary matches), while pooled spectrum entrapment stays near 1% (0.96%–1.42%).

On `PXD007058`, 1% FLR phosphosites rise +89% across the 3 HCD-OT pools (247 to 467) and 29 to 32 on EThcD-OT (unmodified yeast stays 0 at 1% and 5% FLR). Pooled HCD-OT ground-truth wrong-site error moves from 3.77% to 5.26% at 1% FLR and 5.65% to 8.94% at 5% FLR (pool 1: 5.05%->4.02% / 7.21%->7.39%; pool 2: 8.16%->5.08% / 7.23%->7.69%; pool 3: 0.00%->7.19% / 2.80%->11.98%).

On the 2 ion-trap HCD-IT pools, 0.8.0 rescues +79% to +98% more low-SNR PSMs (215 to 426, 221 to 395), lowering the fitted Godambe `pAla` temperature (0.454 to 0.321, 1.000 to 0.372). That trims 1% FLR sites from 51 to 41 on pool 1 (true FLR 4.00%->2.44%, 5% FLR 3.96%->2.50% with 102->121 sites) and 113 to 56 on pool 3 (true FLR 2.70%->5.45%, 5% FLR 7.94%->8.78%).

### DIA identification, library-free search & calibration (0.7.0 vs. 0.8.0)

| Dataset & mode | 0.7.0 Precs | 0.8.0 Precs | 0.8.0 pf eFDP (%) | 0.8.0 PGs | 0.8.0 PG eFDP (%) | 0.7.0 Wall (s) | 0.8.0 Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| *E. coli* 6-frag (LIB) | 10,004 | 10,123 | 0.733 | 1,563 | 4.255 | 59.86 | 68.14 |
| *E. coli* (Library-free) | 7,275 | 12,877 | 0.866 | 1,549 | 4.543 | 78.61 | 172.50 |
| DIAphos 15min (Phospho LIB) | 1,577 seq / 2,493 rows | 1,637 seq / 3,923 rows | 1.171 | 1,119 | 2.731 | 212.71 | 220.76 |
| SWATH Kidney (LIB) | 14,960 | 15,073 | 0.199 | 2,405 | 0.718 | 491.06 | 479.79 |
| SWATH Kidney (Library-free) | — | 20,280 | 0.158 | 2,377 | 1.088 | — | 1233.52 |
| HeLa 2h mHRM (LIB) | 66,539 | 66,094 | 0.302 | 6,568 | 2.830 | 395.40 | 391.93 |
| HeLa 2h mHRM (Library-free) | — | 98,114 | 0.171 | 6,464 | 1.925 | — | 1619.79 |
| Mouse Cortex (LIB) | 70,373 | 69,755 | 0.318 | 7,012 | 2.433 | 428.67 | 436.21 |
| Mouse Cortex (Library-free) | — | 105,413 | 0.171 | 6,989 | 1.786 | — | 1157.24 |
| Exploris 4-run HYE (LIB) | 57,393 | 57,196 | 0.325 | 8,065 | 2.094 | 1329.51 | 1281.43 |

In 5 of 7 library-based DIA benchmarks (SWATH 22 to 15, HeLa 131 to 100, Mouse 122 to 111, Exploris 116 to 93, Null-MBR 158 to 140), 0.8.0 lowers protein-filtered entrapment hits by 9% to 32%, while *E. coli* rises 46 to 48 and DIAphos rises 3 to 6.

On `DIAphos 15min` (`Phospho@STY` + `pAla`), distinct phosphopeptide sequences rise +3.8% (1,577 to 1,637) and protein groups rise +3.1% (1,085 to 1,119).

Co-eluting positional phospho-isomers are listed as separate peptidoform rows (2,493 to 3,923, +57.4%) because precursor FDR does not resolve positional isomers; localized sites are 797 at 1% FLR (vs. 804) and 1,341 at 5% FLR (vs. 1,326).

Library-free *E. coli* gains +77.0% total precursors (7,275 to 12,877, including 2,565 oxidized forms; unmodified precursors rise +41.7% from 7,432 to 10,531) and +227 protein groups at 2.19x wall time (78.6 to 172.5 s).

![CUPELLA 0.8.0 compared with 0.7.0: quantification accuracy, false match-between-runs transfer, run time and repeatability](figures/fig2_quantification_blind.png)

### Quantification accuracy & negative controls

| Benchmark | 0.7.0 | 0.8.0 | Change |
|---|---:|---:|---|
| Exploris HYE Human bias / IQR / n | 0.0073 / 0.2371 / 5,215 | 0.0092 / 0.2111 / 4,997 | Tighter IQR, -4.2% quantified proteins |
| Exploris HYE Yeast bias / IQR / n | 0.0762 / 0.5485 / 486 | 0.0161 / 0.4543 / 411 | 79% lower bias, tighter IQR, -15.4% n |
| Exploris HYE *E. coli* bias / IQR / n | 0.1859 / 0.4694 / 304 | 0.1245 / 0.3974 / 275 | 33% lower bias, tighter IQR, -9.5% n |
| Null-MBR absent Yeast donor-cond. (%) | 3.940 | 0.806 | 4.9x lower (1.527% -> 0.806% strict) |
| Null-MBR absent *E. coli* donor-cond. (%) | 1.848 | 0.471 | 3.9x lower (0.698% -> 0.471% strict) |
| 5-seed real DIA mean p1_T / SD / flip_any (%) | 10,084.2 / 8.23 / 1.271 | 10,182.8 / 6.87 / 1.220 | +99 mean precs at similar spread (seed 0: 10,081 -> 10,189) |
| Clean wrong-species DIA (3 stripped LIB + Kidney library-free) | 0 | 0 | Exact 0/0 at 1% FDR |
| Clean wrong-species DDA (5/5 non-eukaryote pairs) | 0 | 0 | Exact 0/0/0 at 1% FDR |
| Unstripped DIA *E. coli* vs. human lib (p1 / g1) | 0 / 0 | 40 / 44 | HeLa carry-over + chloroplast homologs |
| Unstripped DIA *E. coli* vs. mouse lib (p1 / g1) | 0 / 0 | 0 / 35 | Protein-level homologs / carry-over |
| Entrap-mixed DDA Yeast vs. *E. coli*+ARATH (psm / pep / pg) | 56 / 0 / 0 | 61 / 35 / 0 | 98.4% ARATH entries (96.7% exact yeast seqs) |
| Entrap-mixed DDA *E. coli* vs. human+ARATH (psm / pep / pg) | 75 / 0 / 0 | 176 / 39 / 35 | ARATH orthologs + HeLa carry-over |
| Entrap-mixed DDA Human vs. *E. coli*+ARATH (psm / pep / pg) | 600 / 138 / 76 | 1310 / 154 / 85 | 95.6% ARATH entries (83.4% exact human seqs) |
| Intensity-gradient & 3-size noise nulls | 0 | 0 | Exact 0/0/0 across all sizes |
| FASTA shuffle & OpenBLAS thread parity | 0 diff | 0 diff | Exact 0 symmetric diff |

## Scope & honest limitations

- **FDR guarantees:** Exact finite-sample Multi-Knockoff+ (`m = 3`) holds for independent-family peptide, precursor, and protein-group FDR, excluding modified sibling forms sharing a window with their plain parent; `spectrum_q` assumes spectrum independence, and subgroup FDR needs >=34 targets.
- **Wide-window DIA `Ox@M` siblings:** On 20–40 Th windows in library-free DIA, false `Ox@M` siblings share fragments with their plain parent that decoys cannot model and can exceed 1% per run (44.7% [428/958] zero-MS1 oxidized vs. 4.35% plain in HeLa; 3.3% vs. 3.7% Mouse; 6.5% vs. 5.8% *E. coli*).
- **Cross-species carry-over & eukaryotic homologs:** Clean wrong-species controls give 0/0/0 across 5/5 DDA and 4/4 DIA pairs; unstripped entrapment databases include eukaryotic *Arabidopsis* (`ARATH`) proteins shared with Human/Yeast, and `PXD028735` *E. coli* runs contain HeLa carry-over (both listed above).
- **Semi-tryptic & nonspecific DIA caveats:** Wide windows (40 Th) can retain elevated wrong-truncation calls vs. 10 Th. If a semi-tryptic or nonspecific library-free DIA run yields zero MS1 survey seeds, the unlearned analytical fallback in 0.8.0 covers only shard 0 (unmodified, capped at 200,000 precursors).
- **Determinism:** Deterministic across thread counts and OpenBLAS thread settings on an identical CPU ISA and `libm`, rather than bit-identical across different CPU ISAs (e.g., AVX2 vs. AVX-512).
- **Remaining open constant:** One open constant cliff (`ms2_tol` Student-t `df = 4`) remains in `C3_CONSTANT_AUDIT.md` (8 of 9 formerly open constants retired in 0.8.0).

## Documentation & citation

- Architecture and verified source map: [METHOD.md](METHOD.md)
- Verified guarantees and non-claims: [CLAIM.md](CLAIM.md)
- Full constant sensitivity audit: [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)
- Release history: [CHANGELOG.md](CHANGELOG.md)
- Citation metadata: [CITATION.cff](CITATION.cff)

Licensed under the [Apache License 2.0](LICENSE).
