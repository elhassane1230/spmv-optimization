#include "spmv.h"

#include <omp.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

const char *schedule_name(ScheduleKind s) {
    switch (s) {
        case SCHED_STATIC:  return "static";
        case SCHED_DYNAMIC: return "dynamic";
        case SCHED_GUIDED:  return "guided";
    }
    return "?";
}

static omp_sched_t to_omp(ScheduleKind s) {
    switch (s) {
        case SCHED_STATIC:  return omp_sched_static;
        case SCHED_DYNAMIC: return omp_sched_dynamic;
        case SCHED_GUIDED:  return omp_sched_guided;
    }
    return omp_sched_dynamic;
}

/* ---------- baseline: sequential scalar CSR ---------- */
void spmv_baseline(const CSRMatrix *A, const double *x, double *y) {
    for (int i = 0; i < A->nrows; ++i) {
        double sum = 0.0;
        for (long nz = A->row_ptr[i]; nz < A->row_ptr[i + 1]; ++nz)
            sum += A->val[nz] * x[A->col[nz]];
        y[i] = sum;
    }
}

/* ---------- parallel scalar, schedule(runtime) ---------- */
void spmv_openmp(const CSRMatrix *A, const double *x, double *y,
                 ScheduleKind sched, int chunk) {
    const double *val = A->val;
    const int    *col = A->col;
    const long   *row = A->row_ptr;
    const int      n  = A->nrows;

    omp_set_schedule(to_omp(sched), chunk);

    #pragma omp parallel for schedule(runtime)
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (long nz = row[i]; nz < row[i + 1]; ++nz)
            sum += val[nz] * x[col[nz]];
        y[i] = sum;
    }
}

#if defined(__AVX2__)
static inline double hsum256(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    lo = _mm_add_pd(lo, hi);
    __m128d h  = _mm_unpackhi_pd(lo, lo);
    return _mm_cvtsd_f64(_mm_add_sd(lo, h));
}
#endif

/* ---------- parallel optimized: unroll x4 + AVX2 FMA ---------- */
void spmv_optimized(const CSRMatrix *A, const double *x, double *y,
                    ScheduleKind sched, int chunk) {
    const double *val = A->val;
    const int    *col = A->col;
    const long   *row = A->row_ptr;
    const int      n  = A->nrows;

    omp_set_schedule(to_omp(sched), chunk);

    #pragma omp parallel for schedule(runtime)
    for (int i = 0; i < n; ++i) {
        long nz  = row[i];
        long end = row[i + 1];
        double sum = 0.0;

#if defined(__AVX2__)
        __m256d acc = _mm256_setzero_pd();
        for (; nz + 4 <= end; nz += 4) {
            __m256d av = _mm256_loadu_pd(&val[nz]);
            /* gather the four x values addressed by the column indices */
            __m256d xv = _mm256_set_pd(x[col[nz + 3]], x[col[nz + 2]],
                                       x[col[nz + 1]], x[col[nz + 0]]);
            acc = _mm256_fmadd_pd(av, xv, acc);
        }
        sum = hsum256(acc);
#endif
        for (; nz < end; ++nz)          /* scalar remainder */
            sum += val[nz] * x[col[nz]];
        y[i] = sum;
    }
}
