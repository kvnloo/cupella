# CUPELLA

**Zero-tuning computational proteomics for DDA, DIA, PTM localization, and multiplexed TMT.**

CUPELLA is a C++20/Python proteomics engine with zero `scikit-learn` or `pyarrow` runtime dependencies. It combines Multi-Knockoff+ (`m = 3`) finite-sample FDR control, a native C++20 `HistGBDT` rescorer, library-free DIA (`own_library.py`), run-calibrated phosphosite localization (`site_model.hpp` + `ptm.py`), and complement-ion TMT deconvolution (`isobaric.py`).

## What Is New in 0.10.0

- **Zero-standard TMT ratio decompression and FAIMS (`isobaric.py` + `isobaric.hpp`):** Models complement ions and isotopic impurities (`label_impurities=` with exact atomic defaults) per run, returning `protein_errors`. On `PXD040449` (12:6 nominal = 1.00; yeast-spectrum reference = 0.902), medians rise from 0.481/0.420/0.241 to 0.847/0.869/0.871 (85–87% of nominal 1.00).
- **Lumos and Eclipse FAIMS knock-out standards:** MS2 knock-out interference drops from 0.19–0.42 to 0.005–0.073 across all five MS2 TKO runs, outperforming SPS-MS3 in 14 of 15 knock-out comparisons (Eclipse run 2 Pfk2 is 0.014 vs. 0.009). FAIMS voltage separation adds +8.2% to +11.6% 1% PSMs across all four `PXD029458` runs.
- **Two-face modified-form decoys in library-free DIA:** Cuts zero-MS1 `Ox@M` calls from 3–45% to 0–1.2% (HeLa 428 to 3, Mouse 226 to 8) and lifts real Mouse `Ox@M` (6,905 to 9,138), trading 0.9%–6.9% fewer precursors and higher HeLa/Mouse RSS (+2.1%/+6.2%).
- **Compact storage, DIA window indexing, and sharded digest:** Cuts DDA peak RSS 20.9%–31.3% and speeds up 22 of 27 paired workloads up to 2.01x (4 workloads clearly faster 1.24x–2.01x; 3 slower 0.91x–0.93x) with identical counts and entrapment error rates across DDA, library DIA, and phosphosite runs.

## Master Benchmark Plates

The plates below compare CUPELLA 0.10.0 directly against 0.9.0 across TMT quantification, library-free oxidation controls, DDA/DIA speed and memory, and all five null classes, rendered directly from the verified release benchmark JSONs.

![CUPELLA 0.10.0 compared with 0.9.0. Multiplexed (TMT) fold changes read 94–97% of their interference-free size, up from 27–53%, with noisier replicate channels; in single cells, a t-test finds fewer differing proteins, 461 instead of 568. Without a library, oxidized calls lacking a precursor signal fall from 3–45% to 0–1.2%, at the cost of 1–7% fewer precursors. DDA, library-based DIA and phosphosite counts and error rates are unchanged. Random spectra and nine wrong-species searches return nothing.](figures/fig1_identification_calibration.png)

![CUPELLA 0.10.0 compared with 0.9.0. 22 of 27 workloads run faster, up to 2.01 times, and five run slower. Peak memory falls in 21 of 26 processes, by up to 54%, and rises in five, by up to 13%. Three-species quantification and false transfers between runs are unchanged. Thread count and protein order change no call; the random seed changes 1.2%.](figures/fig2_quantification_blind.png)

## Install and Quick Start

```bash
pip install cupella
```

```python
import cupella

# Standard DDA, TMTpro (with automatic ratio decompression), or library-free DIA
res = cupella.search("run.mzML", fasta="proteome.fasta", modifications=["TMTpro", "Oxidation@M"])
adata = res.to_anndata()  # includes protein_matrix and protein_errors
```

```bash
cupella search run.mzML --fasta proteome.fasta --out results/
cupella search dia.mzML --fasta proteome.fasta --save-library own_lib.tsv --out results/
```

## Paired Benchmarks (0.9.0 vs. 0.10.0)

All paired numbers below were measured side by side in the same container (`0.9.0` commit `a2c7760e` vs. `0.10.0` commit `eeaa70d3`) on Linux x86_64 (`avx2`/`fma` for DDA, PTM, TMT, DIAphos, SWATH, HeLa, Mouse, Null-MBR, Sharded, and Controls; `avx512`/`avx2`/`fma` for builder, Exploris, *E. coli* DIA, and unstripped wrong-species).

### DDA identification & PTM localization (0.9.0 vs. 0.10.0)

| Dataset | 0.9.0 PSMs | 0.10.0 PSMs | 0.10.0 PSM eFDP (%) | 0.10.0 PGs | 0.10.0 PG eFDP (%) | 0.9.0 Wall (s) | 0.10.0 Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Yeast UPS1 2 fmol | 12,590 | 12,590 | 1.223 | 1,825 | 1.415 | 15.34 | 14.07 |
| Yeast UPS1 50 fmol | 8,742 | 8,742 | 0.984 | 1,057 | 1.316 | 12.79 | 11.83 |
| Orbitrap *E. coli* 01 | 42,381 | 42,381 | 1.878 | 1,450 | 4.318 | 32.76 | 29.11 |
| Orbitrap Human 01 | 168,140 | 168,140 | 1.147 | 5,098 | 1.560 | 100.41 | 97.80 |
| TripleTOF Guo 002 | 36,935 | 36,935 | 1.272 | 3,073 | 1.608 | 83.06 | 78.27 |
| TripleTOF Petrik 005 | 16,742 | 16,742 | 1.578 | 3,485 | 1.420 | 72.61 | 69.21 |

Every DDA run returns identical counts and entrapment error rates while cutting peak RSS by 20.9%–31.3% (`yeast_2fmol` 1,577.5 to 1,106.6 MiB; `orb_human01` 5,283.8 to 3,765.4 MiB) and running 1.03x–1.13x faster. On `PXD007058`, all 6 synthetic pools remain identical (929 1% sites at 3.63%, 1304 5% sites at 7.36%), while batch RSS falls 53.6%.

### Sharded nonspecific & semi-tryptic DDA (`chemistry.hpp`)

| Workload | 1% PSMs | 1% PGs | 0.9.0 Wall (s) | 0.10.0 Wall (s) | 0.9.0 RSS (MiB) | 0.10.0 RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Yeast nonspecific (`yeast_2fmol`) | 8,565 | 1,557 | 164.94 | 82.06 | 3943.0 | 3102.4 |
| *E. coli* semi-tryptic (`orb_ecoli01`) | 46,990 | 1,413 | 115.21 | 60.76 | 6013.5 | 4175.9 |

### Multiplexed TMT quantification & FAIMS (`isobaric.py`)

| Benchmark | 0.9.0 ratio / metric | 0.10.0 ratio / metric | 0.9.0 MAE / PSMs | 0.10.0 MAE / PSMs | Proteins |
|---|---|---|---|---|---:|
| `PXD040449` 0.4 Th (12/6 med / MAE; ref 0.902, nom 1.00) | 0.481 | 0.847 | 0.445 | 0.292 | 2,429 |
| `PXD040449` 0.7 Th (12/6 med / MAE; ref 0.902, nom 1.00) | 0.420 | 0.869 | 0.480 | 0.262 | 2,706 |
| `PXD040449` 2.0 Th (12/6 med / MAE; ref 0.902, nom 1.00) | 0.241 | 0.871 | 0.628 | 0.333 | 2,777 |
| Lumos TKO MS2 `k9_hr1` (METE / PFKA / PYR1) | 0.352 / 0.328 / 0.408 | 0.035 / 0.007 / 0.008 | 9,000 PSMs | 9,000 PSMs | 1,068 |
| Eclipse FAIMS TKO MS2 `k18_hr1` | 0.302 / 0.244 / 0.248 | 0.030 / 0.007 / 0.051 | 7,385 PSMs | 8,242 PSMs | 1,473 |
| `PXD086824` nPOP 6-run single cells (sep SD / t-test) | 3.69 SD | 3.78 SD | 568 t-test | 461 t-test | 1,885 |

### DIA identification, streaming memory & calibration (0.9.0 vs. 0.10.0)

| Dataset & mode | 0.10.0 Precs | 0.10.0 pf eFDP (%) | 0.10.0 PGs | 0.10.0 PG eFDP (%) | 0.9.0 Wall (s) | 0.10.0 Wall (s) | 0.10.0 RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| *E. coli* 6-frag (LIB) | 10,123 | 0.733 | 1,563 | 4.255 | 50.17 | 51.77 | 3770.58 |
| *E. coli* (Library-free) | 11,983 | 0.748 | 1,546 | 4.180 | 138.60 | 151.38 | 4311.29 |
| DIAphos 15min (Phospho LIB) | 1,637 seq / 3,923 rows | 1.171 | 1,119 | 2.731 | 126.48 | 126.69 | 5974.74 |
| SWATH Kidney (LIB) | 15,076 | 0.199 | 2,409 | 0.717 | 456.81 | 368.88 | 15066.36 |
| HeLa 2h mHRM (LIB) | 66,097 | 0.302 | 6,571 | 2.829 | 340.48 | 292.46 | 13581.95 |
| Mouse Cortex (LIB) | 69,760 | 0.315 | 7,014 | 2.404 | 346.46 | 301.68 | 15044.95 |
| Exploris 4-run HYE (LIB) | 57,122 | 0.308 | 8,031 | 1.908 | 959.76 | 914.88 | 20896.34 |

### Library-free DIA paired tradeoffs (0.9.0 vs. 0.10.0)

Across all four library-free runs, two-face modified-form decoys slash zero-MS1 `Ox@M` calls (3–45% to 0–1.2%) and lower PG eFDP (note overlapping 95% entrapment intervals), trading 0.9%–6.9% fewer precursors and higher HeLa/Mouse RSS (+2.1%/+6.2%). SWATH oxidized calls fall 103 to 0 while total SWATH PGs rise +61.

| Cohort (Library-free) | Precs (0.9.0 -> 0.10.0) | PGs (0.9.0 -> 0.10.0) | PG eFDP (%) | Ox@M (0.9.0 -> 0.10.0) | Zero-MS1 Ox@M | RSS MiB (0.9.0 -> 0.10.0) |
|---|---|---|---|---|---|---|
| HeLa 2h | 98,114 -> 91,767 (-6.5%) | 6,464 -> 6,459 | 1.925 -> 1.465 | 958 -> 887 (MS1: 530 -> 884) | 428 -> 3 | 26084 -> 26645 (+2.1%) |
| Mouse Cortex | 105,413 -> 100,393 (-4.8%) | 6,989 -> 6,989 | 1.786 -> 1.127 | 6,905 -> 9,138 | 226 -> 8 | 26618 -> 28261 (+6.2%) |
| *E. coli* | 12,877 -> 11,983 (-6.9%) | 1,549 -> 1,546 | 4.543 -> 4.180 | 2,565 -> 2,348 | 167 -> 29 | 4336 -> 4311 (-0.6%) |
| SWATH Kidney | 20,280 -> 20,106 (-0.9%) | 2,377 -> 2,438 | 1.088 -> 0.972 | 103 -> 0 | 3 -> 0 | 24749 -> 24576 (-0.7%) |

### Quantification accuracy, localization, builder & negative controls (0.9.0 vs. 0.10.0)

| Benchmark | 0.9.0 | 0.10.0 | Change |
|---|---:|---:|---|
| Human analytical library (800k precs) Wall (s) / RSS (MiB) | 1.55 / 826.01 | 1.44 / 648.35 | 1.08x faster, 21.5% less RAM (identical output) |
| DIAphos 15min localized sites 1% FLR / eFDP (%) / 5% FLR | 1,342 / 1.714 / 1,918 | 1,342 / 1.714 / 1,918 | Identical counts (-2.0% peak RSS) |
| Exploris HYE Human bias / IQR / n | 0.0091 / 0.2116 / 4,996 | 0.0091 / 0.2116 / 4,996 | Identical |
| Exploris HYE Yeast bias / IQR / n | 0.0030 / 0.4574 / 411 | 0.0030 / 0.4574 / 411 | Identical |
| Exploris HYE *E. coli* bias / IQR / n | 0.1246 / 0.3959 / 274 | 0.1246 / 0.3959 / 274 | Identical |
| Null-MBR absent Yeast donor-cond. (%) | 0.814 | 0.814 | Identical (1.12x faster, -2.1% RSS) |
| Null-MBR absent *E. coli* donor-cond. (%) | 0.472 | 0.472 | Identical |
| 5-seed real DIA mean p1_T / SD / flip_any (%) | 10182.8 / 6.87 / 1.220 | 10182.8 / 6.87 / 1.220 | Identical (5-seed range 0.97–1.20x, mean 1.09x, -24.2% RSS) |
| Clean wrong-species DIA (3 stripped LIB + Kidney library-free) | 0 | 0 | Exact 0/0 at 1% FDR |
| Clean wrong-species DDA (5/5 non-eukaryote pairs) | 0 | 0 | Exact 0/0/0 at 1% FDR |
| Unstripped DIA *E. coli* vs. human lib (p1 / g1) | 40 / 44 | 40 / 44 | Unchanged (conserved peptides & possible human-protein carryover, origin unresolved) |
| Unstripped DIA *E. coli* vs. mouse lib (p1 / g1) | 0 / 36 | 0 / 36 | Unchanged (conserved peptides & possible human-protein carryover, origin unresolved) |
| Entrap-mixed DDA Yeast vs. *E. coli*+ARATH (psm / pep / pg) | 61 / 35 / 0 | 61 / 35 / 0 | Unchanged (ARATH orthologs) |
| Entrap-mixed DDA *E. coli* vs. human+ARATH (psm / pep / pg) | 176 / 39 / 35 | 176 / 39 / 35 | Unchanged (ARATH orthologs & possible human-protein carryover, origin unresolved) |
| Entrap-mixed DDA Human vs. *E. coli*+ARATH (psm / pep / pg) | 1310 / 154 / 85 | 1310 / 154 / 85 | Unchanged (ARATH orthologs) |
| Intensity-gradient & 3-size noise nulls | 0 | 0 | Exact 0/0/0 across all sizes |
| FASTA shuffle & OpenBLAS thread parity | 0 diff | 0 diff | Exact 0 symmetric diff in both 0.9.0 and 0.10.0 |

## Verification, Constant Audit, and Honest Limitations

- **Tests and sanitizers:** 378 / 378 Release tests (`pytest -W error`, zero `scikit-learn`/`pyarrow`), 378 / 378 GCC ASan+UBSan tests (0 errors across 6 shards), and 5 / 5 compilers (`GCC +OMP/-OMP`, `Clang +OMP/-OMP/-U__unix__`) under `-Wall -Wextra -Werror` with 0 warnings.
- **Constant audit:** Zero tuning knobs are exposed for datasets; 1 open sensitivity cliff (`ms2_tol` Student-t `df = 4`, `engine.py:3570`) remains tracked in `C3_CONSTANT_AUDIT.md`, alongside 15 TMT constants (max shift 0.062 log2 across 0.5x/2x sweeps).
- **TMT variance tradeoff:** Decompressing co-isolation widens replicate scatter (TKO `k9_hr1` SD 0.0533 to 0.0851 log2) and lowers nPOP single-cell `t`-test DE (568 to 461). `protein_errors` tracks measurement error only; tests between single cells also need between-cell variance.
- **Phosphosite FLR boundaries:** Nominal 1%/5% FLR are optimistic on `PXD007058` pools (3.63% at 1%, 7.36% at 5%, lower bounds due to multi-site keys on 36/127 sequences), `sulfate_share` assumes phosphate is the majority species (<45% sulfate), and isomers closer than ~2 SD are both listed less often than in 0.8.1.
- **Timing note:** Paired timings are single same-container runs (`0.9.0` first) except the 5-seed *E. coli* mean (CV 6.6% in 0.9.0, 3.4% in 0.10.0; range 0.97–1.20x; 4 workloads clearly faster 1.24–2.01x, 3 slower 0.91–0.93x). Full details live in `METHOD.md`, `CLAIM.md`, `C3_CONSTANT_AUDIT.md`, and `CHANGELOG.md`.

## License

Licensed under the Apache License 2.0 — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
