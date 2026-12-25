# CUPELLA

CUPELLA is an Apache-2.0, zero-tuning-knobs, entrapment-audited mass-spectrometry proteomics engine for DIA and DDA identification, PTM site localization, and protein quantification.

It runs strictly on CPU using a C++20/OpenMP core and open formats (centroided `.mzML` or `.mgf`, `.fasta`, and optional `.tsv` spectral libraries), with no proprietary binaries, no `scikit-learn` runtime dependency, and no user-set tolerance switches.

## Key capabilities

- **Run-calibrated phosphosite localization (`site_model.hpp`):** Fits the run's fragment model (with MS2 `m/z` range and `wrong < 0.5` fallbacks for small runs and singleton peaks when MS1 is absent), pools peaks with Bayesian same-isomer agreement weighting over real retention times, and tests `-9.5 mDa` sulfation (+68.4% DIAphos, +55.9% PXD007058 1% FLR sites).
- **Faster C++20/OpenMP core & streaming DIA memory:** Bit-exact blocked scoring, on-demand RT features (`DiaRtRows`), and a native C++20 analytical library builder (12.3x faster, 62.6% less RAM) speed up all 17 of 17 paired runs (1.09x–12.3x) and cut peak memory in all 19 of 19 processes (16.7%–28.4% less across large DIA).
- **Self-trained & exportable library-free DIA:** Trains C++20 convolutional intensity (`SpecConvModel`) and RT (`RtConvModel`) models from FASTA + run data with zero external weights, and exports reusable TSV libraries via `export_own_library()` or `--save-library`.
- **Self-calibrating DIA and DDA:** Auto-detects high-res vs. ion-trap MS2, derives DDA precursor tolerance via Grenander-PAVA tail estimation (4–40 ppm bounds, `<20`-match fallback), and derives Pass-2 DIA `ms2_tol` via Student-t(4) vs. Poisson peak density (1 open cliff remains in `C3_CONSTANT_AUDIT.md`).
- **Exact standalone C++20 HistGBDT & chimeric DDA unmixing:** Zero `scikit-learn` runtime dependency, deterministic C++20 linear algebra (0.0 diff across OpenBLAS thread counts on identical ISAs), spectral unmixing, and DDA-only directed 1-AA neighbor sharing.
- **Decoy-only continuous fragment competition:** Sets the floor from decoy winners, preserves target and newly mutated carbamidomethyl-C tags on external TSV decoys (99.9%–100% decoy theoretical `b`/`y` coverage), and keeps exact-sequence positional PTM isomers separate from `I`/`L` orthologs.
- **Asymmetric-Cauchy transition MaxLFQ & strict MBR:** Holds 4-run Exploris HYE quantification accurate (0.0030 Yeast bias, 0.1246 *E. coli* bias, within sampling error of 0.8.1) while keeping absent-species MBR donor-conditioned transfer below 1% (0.814% Yeast, 0.472% *E. coli*).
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

All paired 0.8.1 vs. 0.9.0 timings and peak RSS (`VmHWM`, MiB) are single same-container runs (0.8.1 first; 5-seed *E. coli* mean SD ~4%) on uniform `x86_64` `avx2`/`fma` hosts with zero `scikit-learn`. Both plates below render the receipts directly.

![CUPELLA 0.9.0 compared with 0.8.1: phosphosite localization, DIA and DDA identifications, error rates, and negative controls](figures/fig1_identification_calibration.png)

### DDA identification & PTM localization (0.8.1 vs. 0.9.0)

| Dataset | 0.8.1 PSMs | 0.9.0 PSMs | 0.9.0 PSM eFDP (%) | 0.9.0 PGs | 0.9.0 PG eFDP (%) | 0.8.1 Wall (s) | 0.9.0 Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Yeast UPS1 2 fmol | 12,590 | 12,590 | 1.223 | 1,825 | 1.415 | 34.06 | 19.77 |
| Yeast UPS1 50 fmol | 8,742 | 8,742 | 0.984 | 1,057 | 1.316 | 25.01 | 16.80 |
| Orbitrap *E. coli* 01 | 42,381 | 42,381 | 1.878 | 1,450 | 4.318 | 60.16 | 39.35 |
| Orbitrap Human 01 | 168,140 | 168,140 | 1.147 | 5,098 | 1.560 | 166.40 | 126.35 |
| TripleTOF Guo 002 | 36,935 | 36,935 | 1.272 | 3,073 | 1.608 | 125.89 | 97.04 |
| TripleTOF Petrik 005 | 16,742 | 16,742 | 1.578 | 3,485 | 1.420 | 101.55 | 87.07 |

All 6 DDA datasets produce bit-identical PSM, peptide, and protein-group counts while running 1.17x–1.72x faster and cutting peak RSS by 2.3%–17.3% on all 6 sets. On 3 of 5 entrapment sets, co-isolated secondary DDA matches carry slightly higher entrapment error (2.3%–2.9% vs. 0.5%–0.8% primary), while pooled spectrum entrapment error ranges from 0.98% to 1.88%.

On `PXD007058`, run-calibrated localization lifts 6-pool 1% FLR sites from 596 to 929 (+55.9%) and 5% FLR sites from 930 to 1,304 (+40.2%), while cutting pooled wrong-site error from 5.15% to 3.63% at 1% FLR and 7.89% to 7.36% at 5% FLR.

Because the `PXD007058` answer key accepts >1 position for 36 of 127 sequences, measured wrong shares are lower bounds in both versions.

Per pool at 1% FLR: HCD-IT pool 1 rises 41 to 170 (2.37% true FLR), HCD-IT pool 3 rises 56 to 186 (1.10%), HCD-OT pools 1–3 give 191, 194, and 157 (4.76%, 4.32%, 5.19%), and EThcD-OT gives 31 (6.67% vs. 6.45%). Unmodified yeast gives 0 sites at 1% FLR and 4 at 5% FLR (match q = 0.042, vs. 0 in 0.8.1).

### DIA identification, streaming memory & calibration (0.8.1 vs. 0.9.0)

| Dataset & mode | 0.9.0 Precs | 0.9.0 pf eFDP (%) | 0.9.0 PGs | 0.9.0 PG eFDP (%) | 0.8.1 Wall (s) | 0.9.0 Wall (s) | 0.9.0 RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| *E. coli* 6-frag (LIB) | 10,123 | 0.733 | 1,563 | 4.255 | 76.98 | 67.86 | 4932.78 |
| *E. coli* (Library-free) | 12,877 | 0.866 | 1,549 | 4.543 | 220.62 | 175.34 | 4393.04 |
| DIAphos 15min (Phospho LIB) | 1,637 seq / 3,923 rows | 1.171 | 1,119 | 2.731 | 263.25 | 141.99 | 5969.77 |
| SWATH Kidney (LIB) | 15,076 | 0.199 | 2,409 | 0.717 | 477.70 | 418.11 | 16166.03 |
| HeLa 2h mHRM (LIB) | 66,097 | 0.302 | 6,571 | 2.829 | 381.80 | 301.73 | 13770.39 |
| Mouse Cortex (LIB) | 69,760 | 0.315 | 7,014 | 2.404 | 411.39 | 339.45 | 15264.26 |
| Exploris 4-run HYE (LIB) | 57,122 | 0.308 | 8,031 | 1.908 | 1439.25 | 1261.15 | 21100.58 |

All 8 DIA benchmarks run faster (1.12x–1.85x) and cut peak RSS (16.7%–28.4% across large cohorts: HeLa 19,227 to 13,770 MiB, SWATH 21,203 to 16,166 MiB, Null-MBR 27,999 to 21,893 MiB, Exploris 25,325 to 21,101 MiB). Peak RSS drops in all 19 of 19 benchmark processes.

On 3-run Null-MBR, `PG_eFDP` drops 2.873% to 2.553% (`pf_E` 146 to 134), while Exploris gains +63 precursors and +18 PGs (`PG_eFDP` 1.800% to 1.908%).

On `DIAphos 15min` (`Phospho@STY` + `pAla`), 1,637 distinct sequences (before protein filtering, over 4,026 pre-filter / 3,923 post-filter precursor rows and 1,119 PGs) yield 1,342 localized 1% FLR sites (up +68.4% from 797; site eFDP 1.924% to 1.714%) and 1,918 at 5% FLR (1,341 in 0.8.1; eFDP 4.574% to 6.795%) in 1.85x less wall time.

Agreement-weighted peak pooling keeps partly overlapping positional isomers separate instead of merging them across elution peaks.

![CUPELLA 0.9.0 compared with 0.8.1: speed-up, peak memory, quantification accuracy, match-between-runs transfer, and repeatability](figures/fig2_quantification_blind.png)

### Quantification accuracy, localization, builder & negative controls (0.8.1 vs. 0.9.0)

| Benchmark | 0.8.1 | 0.9.0 | Change |
|---|---:|---:|---|
| Human analytical library (800k precs) Wall (s) / RSS (MiB) | 19.35 / 2231.14 | 1.57 / 833.71 | 12.3x faster, 62.6% less RAM (bit-exact) |
| DIAphos 15min localized sites 1% FLR / eFDP (%) / 5% FLR | 797 / 1.924 / 1,341 | 1,342 / 1.714 / 1,918 | +68.4% 1% FLR sites at lower eFDP |
| Exploris HYE Human bias / IQR / n | 0.0091 / 0.2109 / 4,990 | 0.0091 / 0.2116 / 4,996 | Within sampling error (+6 proteins) |
| Exploris HYE Yeast bias / IQR / n | 0.0109 / 0.4512 / 411 | 0.0030 / 0.4574 / 411 | Within sampling error (0.0109 to 0.0030) |
| Exploris HYE *E. coli* bias / IQR / n | 0.1249 / 0.3974 / 275 | 0.1246 / 0.3959 / 274 | Within sampling error (-1 protein) |
| Null-MBR absent Yeast donor-cond. (%) | 0.805 | 0.814 | Below 1% (false_k 18 to 17) |
| Null-MBR absent *E. coli* donor-cond. (%) | 0.468 | 0.472 | Below 0.5% (false_k 8 to 8) |
| 5-seed real DIA mean p1_T / SD / flip_any (%) | 10,182.8 / 6.87 / 1.220 | 10,182.8 / 6.87 / 1.220 | Bit-identical (mean of 5 seeds 1.12x faster) |
| Clean wrong-species DIA (3 stripped LIB + Kidney library-free) | 0 | 0 | Exact 0/0 at 1% FDR |
| Clean wrong-species DDA (5/5 non-eukaryote pairs) | 0 | 0 | Exact 0/0/0 at 1% FDR |
| Unstripped DIA *E. coli* vs. human lib (p1 / g1) | 40 / 44 | 40 / 44 | Unchanged (conserved peptides & possible human-protein carryover, origin unresolved) |
| Unstripped DIA *E. coli* vs. mouse lib (p1 / g1) | 0 / 35 | 0 / 36 | +1 protein group (conserved peptides & possible human-protein carryover, origin unresolved) |
| Entrap-mixed DDA Yeast vs. *E. coli*+ARATH (psm / pep / pg) | 61 / 35 / 0 | 61 / 35 / 0 | Unchanged (98.4% ARATH entries, 96.7% exact yeast seqs) |
| Entrap-mixed DDA *E. coli* vs. human+ARATH (psm / pep / pg) | 176 / 39 / 35 | 176 / 39 / 35 | Unchanged (ARATH orthologs & possible human-protein carryover, origin unresolved) |
| Entrap-mixed DDA Human vs. *E. coli*+ARATH (psm / pep / pg) | 1310 / 154 / 85 | 1310 / 154 / 85 | Unchanged (95.6% ARATH entries, 83.4% exact human seqs) |
| Intensity-gradient & 3-size noise nulls | 0 | 0 | Exact 0/0/0 across all sizes |
| FASTA shuffle & OpenBLAS thread parity | 0 diff | 0 diff | Exact 0 symmetric diff |

## Scope & honest limitations

- **FDR guarantees:** Exact finite-sample Multi-Knockoff+ (`m = 3`) holds for independent-family peptide, precursor, and protein-group FDR, excluding modified sibling forms sharing a window with their plain parent; `spectrum_q` assumes spectrum independence, and subgroup FDR needs >=34 targets.
- **Phosphosite FLR & isomer limits:** Nominal 1%/5% FLR are optimistic on `PXD007058` pools (3.63% / 7.36% lower bounds; multi-site keys on 36/127 sequences), 5% error rises on `DIAphos` (4.57% to 6.80%) and 3/6 pools, unmodified yeast gives 0/4 sites, and isomers closer than ~2 SD are both listed less often than in 0.8.1.
- **Wide-window DIA `Ox@M` siblings:** On 20–40 Th windows in library-free DIA, false `Ox@M` siblings share fragments with their plain parent that decoys cannot model and can exceed 1% per run (44.7% [428/958] zero-MS1 oxidized vs. 4.35% plain in HeLa; 3.3% vs. 3.7% Mouse; 6.5% vs. 5.8% *E. coli*).
- **Cross-species carry-over & eukaryotic homologs:** Clean wrong-species controls give 0/0/0 across 5/5 DDA and 4/4 DIA pairs; unstripped entrapment databases include eukaryotic *Arabidopsis* (`ARATH`) proteins shared with Human/Yeast, and `PXD028735` *E. coli* runs show conserved peptides and possible human-protein carryover (origin unresolved; all 5 listed above).
- **Semi-tryptic, nonspecific & exported-library caveats:** Wide windows (40 Th) can retain elevated wrong-truncation calls vs. 10 Th, zero-MS1-seed analytical fallback covers shard 0 (unmodified, capped at 200k precursors), and unexplained exported fragments emit empty `FragmentType` / 0.
- **Determinism:** Deterministic across thread counts and OpenBLAS thread settings on an identical CPU ISA and `libm`, rather than bit-identical across different CPU ISAs (e.g., AVX2 vs. AVX-512).
- **Remaining open constant & sulfation:** One open constant cliff (`ms2_tol` Student-t `df = 4`) remains in `C3_CONSTANT_AUDIT.md` (8 of 9 retired); `sulfate_share` skips runs with < 20 phospho matches and assumes phosphate is the majority species (< 45% sulfate).

## Documentation & citation

- Architecture and verified source map: [METHOD.md](METHOD.md)
- Verified guarantees and non-claims: [CLAIM.md](CLAIM.md)
- Full constant sensitivity audit: [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)
- Release history: [CHANGELOG.md](CHANGELOG.md)
- Citation metadata: [CITATION.cff](CITATION.cff)

Licensed under the [Apache License 2.0](LICENSE).
