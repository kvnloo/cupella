# CUPELLA

CUPELLA is an Apache-2.0, zero-tuning-knobs, entrapment-audited mass-spectrometry proteomics engine for DIA and DDA identification, PTM site localization, and protein quantification.

It runs strictly on CPU using a C++20/OpenMP core and open formats (centroided `.mzML` or `.mgf`, `.fasta`, and optional `.tsv` spectral libraries), with no proprietary binaries, no `scikit-learn` runtime dependency, and no user-set tolerance switches.

## Key capabilities

- **Self-trained & exportable library-free DIA:** Trains C++20 convolutional intensity (`SpecConvModel`) and RT (`RtConvModel`) models from FASTA + run data with zero external weights, and exports reusable TSV libraries via `export_own_library()` or `--save-library`.
- **Self-calibrating DIA and DDA:** Auto-detects high-res vs. ion-trap MS2, derives DDA precursor tolerance via Grenander-PAVA tail estimation (4–40 ppm bounds, `<20`-match parametric fallback), and derives Pass-2 DIA `ms2_tol` via Student-t(4) vs. Poisson peak density (1 open cliff remains in `C3_CONSTANT_AUDIT.md`).
- **Chimeric DDA unmixing & 1-AA neighbor sharing:** Spectral unmixing, learned fragment modeling, and DDA-only directed 1-AA neighbor sharing lift 1% PSMs by +37% to +141% and protein groups by +6.5% to +40.4% over 0.7.0 across Orbitrap and TripleTOF benchmarks.
- **Exact standalone C++20 HistGBDT & packed forest scoring:** Zero `scikit-learn` runtime dependency, zero random thinning, L1D flipped-loop binning, bit-exact packed depth-5 scoring, and deterministic C++20 linear algebra (0.0 diff across OpenBLAS thread counts on identical CPU ISAs).
- **Decoy-only continuous fragment competition:** Sets the floor from decoy winners, preserves target mod tags on external TSV decoys (95.9% of human-library decoys fully covered; ~3–4% new-C edge case queued for 0.9.0), and keeps exact-sequence positional PTM isomers separate from `I`/`L` orthologs.
- **Asymmetric-Cauchy transition MaxLFQ & strict MBR:** Cuts 9-fold Yeast quantification bias to 0.0109 and *E. coli* bias to 0.1249 on 4-run Exploris HYE while holding absent-species MBR donor-conditioned transfer below 1% (0.805% Yeast, 0.468% *E. coli*).
- **PTM localization & subgroup FDR:** Derived `r / r_delta(C)` DIA-PTM XIC weighting and Godambe DDA-PTM localization with per-modification subgroup Multi-Knockoff+ FDR.
- **8 proteases, custom mods, TMTpro 18-plex & SPS-MS3:** Supports 8 proteases in DDA and library-free DIA, plus DDA `TMT10`/`TMT11`/`TMTpro`/`TMT18` (`134C` 134.154565, `135N` 135.151600; shared +304.207146 Da peptide tag) with automatic `SPS-MS3` linked-scan quantification and `.h5ad` export.

## Installation

CUPELLA requires Python 3.10+, a C++20 compiler (GCC, Clang, or Apple Clang; OpenMP is detected automatically and optional on macOS), and `zlib` headers.

```bash
pip install .
# Optional extras: AnnData export and faster TSV/arrow string materialization
pip install ".[anndata,fast-io]"
```

## Quick start

```bash
# DDA search against a FASTA database (optional --mod TMT18 with MS2 or SPS-MS3)
cupella search sample.mzML --fasta proteome.fasta --out results_dda/ --h5ad

# Library-free DIA search from FASTA alone, saving the self-trained library
cupella search dia_run.mzML --fasta proteome.fasta --save-library own_lib.tsv --out results_dia_libfree/

# Fast library-based DIA search reusing an exported or external TSV library
cupella search dia_run1.mzML dia_run2.mzML --library own_lib.tsv --out results_dia/
```

```python
import cupella

res = cupella.search("dia_run.mzML", fasta="proteome.fasta", threads=8)
res.export_own_library("own_lib.tsv")  # reuse across large DIA cohorts
res.write("results/", write_h5ad=True) # AnnData (runs or TMT channels x protein_groups)
```

## Benchmarks

All paired 0.8.0 vs. 0.8.1 timings and peak RSS (`VmHWM`) below were measured sequentially inside the same container (`x86_64`, `avx2`/`fma` for heavy DIA; `avx512` for DDA and *E. coli*) with zero `scikit-learn` installed. The two plates below show the 0.7.0 -> 0.8.0 milestone progression that 0.8.1 preserves and extends.

![CUPELLA 0.8.0 compared with 0.7.0: DDA identifications, library-free DIA, entrapment error, phosphosites and negative controls](figures/fig1_identification_calibration.png)

### DDA identification & PTM localization (0.8.0 vs. 0.8.1)

| Dataset | 0.8.0 PSMs | 0.8.1 PSMs | 0.8.1 PSM eFDP (%) | 0.8.1 PGs | 0.8.1 PG eFDP (%) | 0.8.0 Wall (s) | 0.8.1 Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Yeast UPS1 2 fmol | 12,590 | 12,590 | 1.223 | 1,825 | 1.415 | 18.33 | 17.40 |
| Yeast UPS1 50 fmol | 8,742 | 8,742 | 0.984 | 1,057 | 1.316 | 15.98 | 15.24 |
| Orbitrap *E. coli* 01 | 42,381 | 42,381 | 1.878 | 1,450 | 4.318 | 29.54 | 28.20 |
| Orbitrap Human 01 | 168,140 | 168,140 | 1.147 | 5,098 | 1.560 | 85.97 | 85.43 |
| TripleTOF Guo 002 | 36,935 | 36,935 | 1.272 | 3,073 | 1.608 | 68.24 | 68.40 |
| TripleTOF Petrik 005 | 16,742 | 16,742 | 1.578 | 3,485 | 1.420 | 59.15 | 59.76 |

All 6 DDA datasets and all 6 `PXD007058` phospho pools match 0.8.0 identically (0 count change) while unlocking `TMT18` (using the standard shared +304.207146 Da peptide tag mass; `134C` and `135N` are +6.3 mDa heavier by isotope count), automatic `SPS-MS3` linked reporter quantification, and safe multi-run TMT `.h5ad` export.

On 3 of 5 entrapment sets, co-isolated secondary DDA matches carry slightly higher entrapment error (2.3%–2.9% vs. 0.5%–0.8% primary), while pooled spectrum entrapment error ranges from 0.98% to 1.88%.

On `PXD007058`, 1% FLR phosphosites remain 467 across the 3 HCD-OT pools (pooled ground-truth wrong-site error 5.26% at 1% FLR, 8.94% at 5% FLR; pool 3: 7.19% / 11.98%), 32 on EThcD-OT, 41 on HCD-IT pool 1 (2.44% / 2.50% true FLR; 121 at 5% FLR), 56 on HCD-IT pool 3 (5.45% / 8.78%), and 0 on unmodified yeast (1% and 5% FLR).

### DIA identification, library export & calibration (0.8.0 vs. 0.8.1)

| Dataset & mode | 0.8.0 Precs | 0.8.1 Precs | 0.8.1 pf eFDP (%) | 0.8.1 PGs | 0.8.1 PG eFDP (%) | 0.8.0 Wall (s) | 0.8.1 Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| *E. coli* 6-frag (LIB) | 10,123 | 10,123 | 0.733 | 1,563 | 4.255 | 55.97 | 55.85 |
| *E. coli* (Library-free) | 12,877 | 12,877 | 0.866 | 1,549 | 4.543 | 140.95 | 138.85 |
| DIAphos 15min (Phospho LIB) | 1,637 seq / 3,923 rows | 1,637 seq / 3,923 rows | 1.171 | 1,119 | 2.731 | 213.59 | 220.31 |
| SWATH Kidney (LIB) | 15,073 | 15,077 | 0.199 | 2,411 | 0.716 | 488.05 | 460.46 |
| HeLa 2h mHRM (LIB) | 66,094 | 66,097 | 0.302 | 6,571 | 2.829 | 375.86 | 360.97 |
| Mouse Cortex (LIB) | 69,755 | 69,758 | 0.318 | 7,012 | 2.433 | 416.34 | 398.75 |
| Exploris 4-run HYE (LIB) | 57,196 | 57,059 | 0.301 | 8,013 | 1.800 | 1353.59 | 1289.78 |

Preserving target modification tags on external TSV decoys restores full theoretical `b`/`y` coverage on 95.9% of human-library decoys (leaving a ~3–4% edge case where decoy mutation introduces a new C on an untagged-C target, queued for 0.9.0).

On the paired HYE library runs, Exploris `PG_eFDP` moved 2.094% to 1.800% (`pf_E` 93 to 86) while Null-MBR moved 2.749% to 2.873% (`pf_E` 140 to 146; single-run wall time 1,152.8 to 1,435.6 s, +24.5%).

Exporting the self-trained *E. coli* library (311,531 targets) via `export_own_library()` round-trips all 311,531 targets and searches *E. coli* DIA in 84.58 s — 1.64x faster than the same-run 138.85 s library-free pass — yielding 12,308 filtered precursors (`pf_E` 63 vs. 56, 1.02% vs. 0.87%; `p1_E` 164 vs. 129, 2.61%) and 1,567 protein groups (`pg_E` 46 vs. 36, 5.70% vs. 4.54%).

On `DIAphos 15min` (`Phospho@STY` + `pAla`), co-eluting positional phospho-isomers are listed as separate peptidoform rows (3,923 rows across 1,637 distinct sequences, 1,119 PGs) because precursor FDR does not resolve positional isomers; localized sites are 797 at 1% FLR and 1,341 at 5% FLR.

![CUPELLA 0.8.0 compared with 0.7.0: quantification accuracy, false match-between-runs transfer, run time and repeatability](figures/fig2_quantification_blind.png)

### Quantification accuracy & negative controls (0.8.0 vs. 0.8.1)

| Benchmark | 0.8.0 | 0.8.1 | Change |
|---|---:|---:|---|
| Exploris HYE Human bias / IQR / n | 0.0092 / 0.2111 / 4,997 | 0.0091 / 0.2109 / 4,990 | Slightly lower bias & IQR (-0.1% n) |
| Exploris HYE Yeast bias / IQR / n | 0.0161 / 0.4543 / 411 | 0.0109 / 0.4512 / 411 | 32% lower Yeast bias, tighter IQR, same n |
| Exploris HYE *E. coli* bias / IQR / n | 0.1245 / 0.3974 / 275 | 0.1249 / 0.3974 / 275 | Parity (same IQR & n) |
| Null-MBR absent Yeast donor-cond. (%) | 0.806 | 0.805 | Maintained below 1% |
| Null-MBR absent *E. coli* donor-cond. (%) | 0.471 | 0.468 | Maintained below 0.5% |
| 5-seed real DIA mean p1_T / SD / flip_any (%) | 10,182.8 / 6.87 / 1.220 | 10,182.8 / 6.87 / 1.220 | Bit-identical 5-seed stability |
| Clean wrong-species DIA (3 stripped LIB + Kidney library-free) | 0 | 0 | Exact 0/0 at 1% FDR |
| Clean wrong-species DDA (5/5 non-eukaryote pairs) | 0 | 0 | Exact 0/0/0 at 1% FDR |
| Unstripped DIA *E. coli* vs. human lib (p1 / g1) | 40 / 44 | 40 / 44 | Unchanged (HeLa carry-over + chloroplast homologs) |
| Unstripped DIA *E. coli* vs. mouse lib (p1 / g1) | 0 / 35 | 0 / 35 | Unchanged (protein-level homologs / carry-over) |
| Entrap-mixed DDA Yeast vs. *E. coli*+ARATH (psm / pep / pg) | 61 / 35 / 0 | 61 / 35 / 0 | Unchanged (98.4% ARATH entries, 96.7% exact yeast seqs) |
| Entrap-mixed DDA *E. coli* vs. human+ARATH (psm / pep / pg) | 176 / 39 / 35 | 176 / 39 / 35 | Unchanged (ARATH orthologs + HeLa carry-over) |
| Entrap-mixed DDA Human vs. *E. coli*+ARATH (psm / pep / pg) | 1310 / 154 / 85 | 1310 / 154 / 85 | Unchanged (95.6% ARATH entries, 83.4% exact human seqs) |
| Intensity-gradient & 3-size noise nulls | 0 | 0 | Exact 0/0/0 across all sizes |
| FASTA shuffle & OpenBLAS thread parity | 0 diff | 0 diff | Exact 0 symmetric diff |

## Scope & honest limitations

- **FDR guarantees:** Exact finite-sample Multi-Knockoff+ (`m = 3`) holds for independent-family peptide, precursor, and protein-group FDR, excluding modified sibling forms sharing a window with their plain parent; `spectrum_q` assumes spectrum independence, and subgroup FDR needs >=34 targets.
- **Wide-window DIA `Ox@M` siblings:** On 20–40 Th windows in library-free DIA, false `Ox@M` siblings share fragments with their plain parent that decoys cannot model and can exceed 1% per run (44.7% [428/958] zero-MS1 oxidized vs. 4.35% plain in HeLa; 3.3% vs. 3.7% Mouse; 6.5% vs. 5.8% *E. coli*).
- **External TSV decoy C edge case:** In 0.8.1, ~3–4% of decoys in explicit-carbamidomethyl TSV libraries where mutation introduces a new C on a target with no `(UniMod:4)` tag (or numeric `[+57.021464]`) remain untagged; queued for 0.9.0.
- **Cross-species carry-over & eukaryotic homologs:** Clean wrong-species controls give 0/0/0 across 5/5 DDA and 4/4 DIA pairs; unstripped entrapment databases include eukaryotic *Arabidopsis* (`ARATH`) proteins shared with Human/Yeast, and `PXD028735` *E. coli* runs contain real HeLa carry-over (all 5 listed above).
- **Semi-tryptic & nonspecific DIA caveats:** Wide windows (40 Th) can retain elevated wrong-truncation calls vs. 10 Th. If a semi-tryptic or nonspecific library-free DIA run yields zero MS1 survey seeds, the unlearned analytical fallback in 0.8.1 covers only shard 0 (unmodified, capped at 200,000 precursors).
- **Determinism:** Deterministic across thread counts and OpenBLAS thread settings on an identical CPU ISA and `libm`, rather than bit-identical across different CPU ISAs (e.g., AVX2 vs. AVX-512).
- **Remaining open constant:** One open constant cliff (`ms2_tol` Student-t `df = 4`) remains in `C3_CONSTANT_AUDIT.md` (8 of 9 formerly open constants retired).

## Documentation & citation

- Architecture and verified source map: [METHOD.md](METHOD.md)
- Verified guarantees and non-claims: [CLAIM.md](CLAIM.md)
- Full constant sensitivity audit: [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)
- Release history: [CHANGELOG.md](CHANGELOG.md)
- Citation metadata: [CITATION.cff](CITATION.cff)

Licensed under the [Apache License 2.0](LICENSE).
