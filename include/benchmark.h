/* Timing harness and statistics for SpMV kernels. */
#ifndef SPMV_BENCHMARK_H
#define SPMV_BENCHMARK_H

#include "matrix.h"

typedef struct {
    double total_s;     /* total experiment time                     */
    double min_s;       /* fastest single kernel run                 */
    double max_s;       /* slowest single kernel run                 */
    double mean_s;      /* arithmetic mean kernel time               */
    double median_s;    /* median kernel time                        */
    double gflops_mean; /* 2*nnz / mean_s  (GFlop/s)                 */
    double gflops_max;  /* 2*nnz / min_s   (peak GFlop/s)           */
} BenchStats;

/* A kernel to benchmark: y = A * x. */
typedef void (*SpmvKernel)(const CSRMatrix *, const double *, double *);

/* Run `kernel` `reps` times, timing each call, and return the statistics.
 * `y` must be preallocated with A->nrows elements. */
BenchStats benchmark_run(SpmvKernel kernel, const CSRMatrix *A,
                         const double *x, double *y, int reps);

/* Max absolute difference between two vectors (for correctness checks). */
double vec_max_abs_diff(const double *a, const double *b, int n);

#endif
