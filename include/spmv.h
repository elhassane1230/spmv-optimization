/* Sparse matrix-vector product (SpMV): y = A * x, several implementations. */
#ifndef SPMV_H
#define SPMV_H

#include "matrix.h"

/* OpenMP loop schedule selector for the parallel kernels. */
typedef enum { SCHED_STATIC, SCHED_DYNAMIC, SCHED_GUIDED } ScheduleKind;

/* Sequential scalar reference implementation (also the correctness oracle). */
void spmv_baseline(const CSRMatrix *A, const double *x, double *y);

/* Parallel scalar kernel. The schedule kind and chunk size are applied via
 * the OpenMP runtime, so studies can sweep them without recompiling. */
void spmv_openmp(const CSRMatrix *A, const double *x, double *y,
                 ScheduleKind sched, int chunk);

/* Parallel optimized kernel: inner loop unrolled by 4 and vectorized with
 * AVX2 + FMA (falls back to scalar tail). Requires -mavx2 -mfma. */
void spmv_optimized(const CSRMatrix *A, const double *x, double *y,
                    ScheduleKind sched, int chunk);

const char *schedule_name(ScheduleKind s);

#endif
