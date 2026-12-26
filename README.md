# CUPELLA

**Zero-tuning computational proteomics for DDA, DIA, timsTOF PASEF, PTM localization, and multiplexed TMT.**

CUPELLA is a C++20/Python proteomics engine with zero `scikit-learn` or `pyarrow` runtime dependencies. It combines Multi-Knockoff+ (m = 3) finite-sample FDR control, pair-symmetric protein-prior cavity belief propagation, native C++20 HistGBDT rescoring, library-free DIA, native 4D Bruker `.d` timsTOF reading, run-calibrated phosphosite localization, and complement-ion TMT deconvolution.

## What Is New in 0.11.0

- **Pair-symmetric protein prior (`prior.py` + `prior_core.hpp`):** Uses label-free winning peptide scores and 3-fold connected-component cross-fitting to share protein evidence symmetrically across targets and decoys. Lifts library DIA precursors by 6.5% to 25.7% and library-free DIA by 6.4% to 18.5% while cutting foreign entrapment calls by 72% to 98%, and lifts all six DDA benchmarks by 1.2% to 9.7% with 1.65x to 6.5x lower entrapment error.
- **Native 4D Bruker `.d` timsTOF support (`tims.py` + `tims_reader.hpp`):** Reads `dda-PASEF` and `dia-PASEF` folders directly in C++20 with zero vendor libraries, calibrating ion mobility per run and filtering single-residue `b1`/`y1` library ions. On open HeLa timsTOF Pro runs (`PXD034128`), CUPELLA calls 58,282 PSMs / 4,496 proteins (0.178% eFDP) on 21-min `dda-PASEF` in 76.7 s and 74,959 precursors / 7,201 proteins across 4-run `dia-PASEF` on CPU.
- **61.8% lower library-load RAM and 13.16x faster TSV export:** Streaming single-pass TSV loading cuts human top-12 library peak RAM from 5,923 to 2,266 MiB (1.48x faster), while the native C++20 paged TSV writer cuts 660k-row export time from 106.0 to 8.05 s (-63.0% peak RSS).
- **Faster DDA & calibrated chimeric matches (`one_cycle.hpp` + `engine.py`):** One-cycle cosine neural training accelerates all six DDA datasets by 1.05x to 1.22x and all 13 TMT/FAIMS/nPOP runs by 1.07x to 1.64x, while subgroup Multi-Knockoff+ calibration cuts secondary chimeric DDA error from 1.27%–2.70% down to 0.22%–1.24% and exposes `--decoy-seed` for DDA and DIA repeatability.

## Master Benchmark Plates

The plates below summarize paired CUPELLA benchmarks across identification, entrapment calibration, quantification, memory, speed, and all five null classes, generated directly from the verified release benchmark JSONs.

![CUPELLA master identification and calibration plate.](figures/fig1_identification_calibration.png)

![CUPELLA master quantification, speed, memory, and null calibration plate.](figures/fig2_quantification_blind.png)

## Install and Quick Start

```bash
pip install cupella
```

```python
import cupella

# DDA, TMTpro, library-free DIA, or native Bruker .d timsTOF PASEF
res = cupella.search("run.mzML", fasta="proteome.fasta")
res_tims = cupella.search("run.d", library="lib.tsv")
adata = res.to_anndata()
```

```bash
cupella search run.mzML --fasta proteome.fasta --out results/
cupella search dia.mzML --fasta proteome.fasta --save-library own_lib.tsv --out results/
cupella search run.d --library lib.tsv --decoy-seed 0 --out results/
```

## Paired Benchmarks (0.10.0 vs. 0.11.0)

All paired numbers below were measured side by side in identical Linux x86_64 containers (`0.10.0` vs. `0.11.0`) using fresh subprocesses with `VmHWM` peak memory accounting.

### DDA identification, chimeric calibration & speed (0.10.0 vs. 0.11.0)

| Dataset | 0.10.0 PSMs | 0.11.0 PSMs | PSM eFDP (0.10.0 -> 0.11.0 %) | Chimeric eFDP (0.10.0 -> 0.11.0 %) | 0.11.0 PGs | 0.10.0 Wall (s) | 0.11.0 Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Yeast UPS1 2 fmol | 12,513 | 12,668 | 1.223 -> 0.189 | 2.316 -> 0.222 | 1,822 | 14.44 | 11.85 |
| Yeast UPS1 50 fmol | 8,699 | 8,994 | 0.984 -> 0.244 | 2.384 -> 0.256 | 1,050 | 11.51 | 10.75 |
| Orbitrap *E. coli* 01 | 41,983 | 46,063 | 1.878 -> 0.347 | 1.688 -> 0.333 | 1,453 | 29.65 | 24.35 |
| Orbitrap Human 01 | 167,249 | 172,580 | 1.147 -> 0.229 | 1.272 -> 0.229 | 5,130 | 92.00 | 83.51 |
| TripleTOF Guo 002 | 36,718 | 37,626 | 1.272 -> 0.316 | 2.642 -> 0.442 | 3,104 | 75.99 | 62.21 |
| TripleTOF Petrik 005 | 16,620 | 16,862 | 1.578 -> 0.959 | 2.703 -> 1.237 | 3,515 | 66.07 | 62.69 |

Sharded non-tryptic DDA also gains sensitivity and speed: semi-tryptic *E. coli* rises from 46,990 to 52,811 1% PSMs (66.76 to 62.62 s) and nonspecific Yeast rises from 8,565 to 8,902 1% PSMs (92.12 to 90.43 s).

### DIA identification & entrapment calibration (0.10.0 vs. 0.11.0)

| Dataset & mode | 0.10.0 Precs | 0.11.0 Precs | Precursor eFDP (0.10.0 -> 0.11.0 %) | 0.11.0 PGs | 0.10.0 Wall (s) | 0.11.0 Wall (s) | 0.11.0 RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| *E. coli* 6-frag (LIB) | 10,189 | 10,880 | 1.748 -> 0.455 | 1,557 | 46.20 | 49.14 | 3,287.6 |
| SWATH Kidney (LIB) | 15,368 | 19,317 | 1.113 -> 0.207 | 2,422 | 355.46 | 356.14 | 15,941.4 |
| HeLa 2h mHRM (LIB) | 66,665 | 70,985 | 1.148 -> 0.130 | 6,562 | 311.20 | 322.69 | 13,251.8 |
| Mouse Cortex (LIB) | 70,294 | 76,055 | 1.188 -> 0.137 | 7,023 | 298.40 | 324.67 | 15,362.9 |
| Exploris 4-run HYE (LIB) | 57,814 | 64,952 | 1.094 -> 0.206 | 8,050 | 1,218.82 | 1,186.59 | 20,445.0 |
| *E. coli* (Library-free) | 12,062 | 12,933 | 1.856 -> 0.417 | 1,547 | 155.06 | 163.35 | 4,283.4 |
| SWATH Kidney (Library-free) | 20,412 | 24,191 | 0.907 -> 0.033 | 2,503 | 1,069.71 | 1,114.84 | 25,054.7 |
| HeLa 2h (Library-free) | 92,421 | 99,942 | 0.976 -> 0.026 | 6,476 | 1,014.55 | 1,036.27 | 26,717.2 |
| Mouse Cortex (Library-free) | 101,080 | 107,551 | 0.892 -> 0.015 | 6,949 | 1,084.01 | 1,012.90 | 27,675.1 |
| DIAphos 15min (Phospho LIB) | 4,019 | 4,229 | 1.333 -> 0.905 | 1,134 | 128.07 | 133.86 | 5,869.5 |

On library-free SWATH Kidney, two-face modified-form decoys keep oxidized artifacts at 0 (down from 103 in 0.9.0) while lifting total precursors to 24,191 and protein groups to 2,503. Saving and reusing the self-trained *E. coli* library runs 1.59x faster (193.3 to 121.6 s, 13,258 precursors, 1,593 PGs) with 0 cross-run calls on wrong-species kidney DIA.

### Native 4D Bruker `.d` timsTOF PASEF, Memory, I/O, PTM & Nulls

| Benchmark | 0.10.0 | 0.11.0 | Summary |
|---|---:|---:|---|
| Human top-12 TSV library load (Wall s / RSS MiB) | 20.07 / 5,923.3 | 13.59 / 2,265.6 | 1.48x faster, 61.8% less RAM |
| Full TSV export (`AIF_Ecoli_01`, 660k rows) | 106.02 s / 8,721.8 MiB | 8.05 s / 3,226.0 MiB | 13.16x faster, 63.0% less RAM |
| timsTOF 21-min `dda-PASEF` (`PXD034128` HeLa) | n/a | 58,282 PSMs / 4,496 PGs | 0.178% PSM eFDP in 76.7 s; 0/0 null |
| timsTOF 4-run 21-min `dia-PASEF` (`PXD034128`) | n/a | 74,959 precs / 7,201 PGs | 66.1k–67.2k per run on CPU; 0/0 null |
| DIAphos localized sites 1% FLR / eFDP / 5% eFDP | 1,342 / 1.714% / 6.795% | 1,390 / 1.103% / 3.157% | +3.6% sites, 1% & 5% FLR calibrated |
| `PXD007058` 6 pools 1% FLR sites / empirical error | 929 / 3.63% (5%: 7.36%) | 914 / 3.46% (5%: 6.82%) | Lower error; 0 sites on unmodified yeast |
| Exploris HYE MaxLFQ IQR (Human / Yeast / *E. coli*) | 0.212 / 0.457 / 0.396 | 0.196 / 0.427 / 0.388 | Tighter IQR on all 3 species |
| Null-MBR absent *E. coli* / Yeast donor-cond. (%) | 0.472 / 0.814 | 0.252 / 0.504 | -47% / -38% lower absent-species transfer |
| `PXD086824` nPOP single cells (sep SD / t-test DE) | 3.78 SD / 461 (80.9 s) | 3.84 SD / 488 (64.5 s) | Stronger separation, 1.26x faster |
| Clean wrong-species nulls (5 DDA + 4 DIA + 3 timsTOF) | 0 | 0 | Exact 0/0 across all 12 searches |
| Intensity-gradient & 3-size noise nulls | 0 | 0 | Exact 0/0/0 across all sizes |
| FASTA shuffle & OpenBLAS thread parity | 0 diff | 0 diff | Exact 0 symmetric diff |

## Verification, Constant Audit, and Honest Limitations

- **Tests and sanitizers:** 439 / 439 Release tests (`pytest -W error`, zero `scikit-learn`/`pyarrow`), 99 / 99 NumPy 1.26.4 / pandas 2.2.3 tests, 439 / 439 Clang ASan+UBSan tests (7 shards, 0 errors), and 5 / 5 compilers (`GCC +OMP/-OMP`, `Clang +OMP/-OMP/-U__unix__`) under `-Wall -Wextra -Werror` with 0 warnings.
- **Constant audit:** Zero dataset tuning knobs are exposed; `ms2_tol` Student-t df = 4 (`engine.py`) and `_ENOUGH = 50` (`isobaric.py`) remain tracked in `C3_CONSTANT_AUDIT.md`, while all protein-prior and one-cycle constants swept flat.
- **TMT measurement error caveat:** `protein_errors` tracks measurement error only; tests between biological replicates or single cells also need between-cell biological variance (weighted calls on `PXD040449` constant human proteins are 30/208 at 0.7 Th and 49/214 at 2.0 Th, vs. 137/307 and 302/494 for 0.9.0 t-test).
- **Phosphosite FLR & cross-species boundaries:** Nominal 1% and 5% FLR remain optimistic on synthetic `PXD007058` pools (3.46% and 6.82%; lower bounds due to multi-site keys on 36/127 sequences), and unstripped cross-species searches surface conserved orthologs or physical carry-over peptides. Full details live in `METHOD.md`, `CLAIM.md`, `C3_CONSTANT_AUDIT.md`, and `CHANGELOG.md`.

## License

Licensed under the Apache License 2.0 — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
