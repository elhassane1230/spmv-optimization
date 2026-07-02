# SpMV Optimization Study

A from-scratch, benchmarked implementation of **sparse matrix–vector
multiplication (SpMV)** in the **CSR** format, in C with **OpenMP** and **AVX2/FMA**
intrinsics. It reconstructs and extends an HPC study comparing optimization
strategies: three kernels, several OpenMP schedules and chunk sizes, and thread
scaling — each measured for throughput (GFlop/s) and checked for correctness.

![C](https://img.shields.io/badge/C-C11-blue)
![Parallel](https://img.shields.io/badge/parallel-OpenMP-orange)
![SIMD](https://img.shields.io/badge/SIMD-AVX2%20%2B%20FMA-red)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

> **Background.** This code accompanies a comparative study of SpMV performance
> across compilers (GCC, Intel ICX, AMD AOCC), optimization flags and OpenMP chunk
> sizes. The original kernel source was lost; this repository rebuilds it from the
> study's description (CSR kernel, 32-byte alignment, ×4 unrolling, AVX2 FMA) and
> adds a clean benchmark harness and extra studies so the results are reproducible.

---

## What is SpMV?

Given a sparse matrix `A` (mostly zeros) and a dense vector `x`, compute
`y = A · x`. Only the non-zeros are stored (CSR: values, column indices, and
per-row start offsets), so the kernel is **memory-bound** and irregular — which is
exactly what makes its optimization interesting.

## Kernels

| Kernel | Description |
|--------|-------------|
| `baseline`  | Sequential scalar CSR — the reference and correctness oracle. |
| `openmp`    | Parallel scalar, `#pragma omp parallel for schedule(runtime)` so the schedule and chunk size are chosen at run time. |
| `optimized` | Parallel, inner loop **unrolled ×4** and **vectorized with AVX2 + FMA** (`_mm256_fmadd_pd`, gathering `x` values by column index), with a scalar remainder. Arrays are **32-byte aligned** (`posix_memalign`). |

## Build

Requires a C11 compiler with OpenMP and an AVX2/FMA-capable CPU.

```bash
make            # gcc -O3 -mavx2 -mfma -fopenmp
make ofast      # adds -ffast-math (produces ./spmv-ofast)
```

To reproduce the compiler comparison from the study, build with each compiler:

```bash
make CC=gcc
make CC=clang
make CC=icx      # Intel oneAPI, if installed
make CC=clang    # AOCC ships a clang driver
```

## Run

```bash
# generate a matrix on the fly, benchmark the optimized kernel
./spmv --size 493039 --nnz-per-row 12 --reps 1000 --kernel optimized

# choose schedule / chunk / threads
./spmv --kernel optimized --schedule dynamic --chunk 1200 --threads 12

# load a matrix from disk instead of generating one
./spmv --load data/sample_200.mtxt --kernel baseline
```

Example output:

```
Correctness check
  Success, correct result. (max abs diff = 1.4e-14)

Configuration
  Kernel            : optimized
  Threads           : 12
  Schedule / chunk  : dynamic / 1200
  Matrix            : 493039 x 493039, 5916468 non-zeros (~12/row)
  Repetitions       : 1000
...
Performance results
  Mean GFlop/s      : ...
  Peak GFlop/s      : ...
```

Every run recomputes the result with the scalar baseline and reports the maximum
absolute difference, so correctness is verified on each invocation.

## Studies

Four scripts sweep one dimension each, write a CSV to `results/`, and can be
plotted together:

```bash
scripts/run_kernel_study.sh       # baseline vs openmp vs optimized
scripts/run_chunk_study.sh        # OpenMP CHUNK_SIZE sweep (the original study)
scripts/run_scheduling_study.sh   # static vs dynamic vs guided
scripts/run_scaling_study.sh      # 1..N threads (speedup & efficiency)
python3 scripts/plot_results.py   # -> results/*.png
```

Matrix size, non-zeros per row and repetitions are configurable via environment
variables, e.g. `SIZE=493039 NNZ=12 REPS=1000 scripts/run_chunk_study.sh`.

Example kernel comparison (single thread; the gap widens with more threads):

![Kernel comparison](docs/kernel_study_example.png)

## Key findings (from the original study)

- **`CHUNK_SIZE = 1200`** offered the best balance of time, stability and memory
  efficiency; larger chunks gave diminishing returns.
- **AOCC** produced the fastest binaries on the AMD test machine, ahead of GCC and
  Intel ICX; `-Ofast` did not always beat `-O3`.
- Applying the profiler's suggestions — **32-byte alignment, ×4 unrolling and AVX2
  vectorization** — cut the kernel time from about **46 s to 38 s**.

## Project structure

```
spmv-optimization/
├── include/            # matrix.h, spmv.h, benchmark.h
├── src/                # matrix.c, spmv.c, benchmark.c, main.c
├── scripts/            # 4 study scripts + plot_results.py
├── data/               # sample matrix (large ones are generated & git-ignored)
├── Makefile
└── docs/
```


## License

Released under the [MIT License](LICENSE).
