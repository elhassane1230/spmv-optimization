#define _POSIX_C_SOURCE 199309L
#include "benchmark.h"

#include <math.h>
#include <stdlib.h>
#include <time.h>

static double now_seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec + (double) t.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *) a, y = *(const double *) b;
    return (x > y) - (x < y);
}

double vec_max_abs_diff(const double *a, const double *b, int n) {
    double d = 0.0;
    for (int i = 0; i < n; ++i) {
        double e = fabs(a[i] - b[i]);
        if (e > d) d = e;
    }
    return d;
}

BenchStats benchmark_run(SpmvKernel kernel, const CSRMatrix *A,
                         const double *x, double *y, int reps) {
    if (reps < 1) reps = 1;
    double *times = (double *) malloc((size_t) reps * sizeof(double));

    double t0 = now_seconds();
    for (int r = 0; r < reps; ++r) {
        double a = now_seconds();
        kernel(A, x, y);
        times[r] = now_seconds() - a;
    }
    double total = now_seconds() - t0;

    qsort(times, reps, sizeof(double), cmp_double);
    double sum = 0.0;
    for (int r = 0; r < reps; ++r) sum += times[r];

    BenchStats s;
    s.total_s   = total;
    s.min_s     = times[0];
    s.max_s     = times[reps - 1];
    s.mean_s    = sum / reps;
    s.median_s  = (reps % 2) ? times[reps / 2]
                             : 0.5 * (times[reps / 2 - 1] + times[reps / 2]);
    double flop = 2.0 * (double) A->nnz;               /* one mul + one add */
    s.gflops_mean = flop / s.mean_s / 1e9;
    s.gflops_max  = flop / s.min_s  / 1e9;

    free(times);
    return s;
}
