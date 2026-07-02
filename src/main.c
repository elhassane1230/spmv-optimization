#define _GNU_SOURCE
/* SpMV benchmark driver.
 *
 * Reconstructs and extends the "Optimizing SpMV" study: it builds (or loads) a
 * CSR matrix, runs a chosen kernel many times, checks correctness against the
 * scalar baseline, and prints a performance report. Kernel, schedule, chunk
 * size and thread count are all selectable, which is what the study scripts
 * sweep over.
 */
#include "matrix.h"
#include "spmv.h"
#include "benchmark.h"

#include <getopt.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Wrappers so kernels share one function-pointer signature. */
static ScheduleKind g_sched = SCHED_DYNAMIC;
static int          g_chunk = 1200;

static void k_baseline (const CSRMatrix *A, const double *x, double *y) { spmv_baseline(A, x, y); }
static void k_openmp   (const CSRMatrix *A, const double *x, double *y) { spmv_openmp(A, x, y, g_sched, g_chunk); }
static void k_optimized(const CSRMatrix *A, const double *x, double *y) { spmv_optimized(A, x, y, g_sched, g_chunk); }

static void usage(const char *prog) {
    printf("Usage: %s [options]\n"
           "  --size N            matrix dimension (default 100000)\n"
           "  --nnz-per-row K     entries per row (default 12)\n"
           "  --reps R            benchmark repetitions (default 200)\n"
           "  --kernel NAME       baseline | openmp | optimized (default optimized)\n"
           "  --schedule NAME     static | dynamic | guided (default dynamic)\n"
           "  --chunk C           OpenMP chunk size (default 1200)\n"
           "  --threads T         number of OpenMP threads (default: all)\n"
           "  --load FILE         load matrix from FILE instead of generating\n"
           "  --save FILE         save the generated matrix to FILE and exit\n"
           "  --seed S            PRNG seed for generation (default 42)\n"
           "  --csv               print one CSV line instead of a report\n"
           "  --help\n", prog);
}

static ScheduleKind parse_sched(const char *s) {
    if (!strcmp(s, "static"))  return SCHED_STATIC;
    if (!strcmp(s, "guided"))  return SCHED_GUIDED;
    return SCHED_DYNAMIC;
}

int main(int argc, char **argv) {
    int   size = 100000, nnz_per_row = 12, reps = 200, threads = 0, csv = 0;
    unsigned seed = 42;
    const char *kernel = "optimized", *load = NULL, *save = NULL;

    static struct option opts[] = {
        {"size",        required_argument, 0, 's'},
        {"nnz-per-row", required_argument, 0, 'k'},
        {"reps",        required_argument, 0, 'r'},
        {"kernel",      required_argument, 0, 'K'},
        {"schedule",    required_argument, 0, 'S'},
        {"chunk",       required_argument, 0, 'c'},
        {"threads",     required_argument, 0, 't'},
        {"load",        required_argument, 0, 'l'},
        {"save",        required_argument, 0, 'w'},
        {"seed",        required_argument, 0, 'd'},
        {"csv",         no_argument,       0, 'v'},
        {"help",        no_argument,       0, 'h'},
        {0, 0, 0, 0}
    };
    int c;
    while ((c = getopt_long(argc, argv, "", opts, NULL)) != -1) {
        switch (c) {
            case 's': size = atoi(optarg); break;
            case 'k': nnz_per_row = atoi(optarg); break;
            case 'r': reps = atoi(optarg); break;
            case 'K': kernel = optarg; break;
            case 'S': g_sched = parse_sched(optarg); break;
            case 'c': g_chunk = atoi(optarg); break;
            case 't': threads = atoi(optarg); break;
            case 'l': load = optarg; break;
            case 'w': save = optarg; break;
            case 'd': seed = (unsigned) atoi(optarg); break;
            case 'v': csv = 1; break;
            case 'h': usage(argv[0]); return 0;
            default:  usage(argv[0]); return 1;
        }
    }
    if (threads > 0) omp_set_num_threads(threads);

    /* Build or load the matrix. */
    CSRMatrix A = load ? csr_load(load) : csr_generate_banded(size, nnz_per_row, seed);
    if (save) { csr_save(&A, save); printf("saved %s (%d rows, %ld nnz)\n", save, A.nrows, A.nnz); csr_free(&A); return 0; }

    double *x = malloc((size_t) A.ncols * sizeof(double));
    double *y = malloc((size_t) A.nrows * sizeof(double));
    double *y_ref = malloc((size_t) A.nrows * sizeof(double));
    for (int i = 0; i < A.ncols; ++i) x[i] = 1.0 + (i % 7) * 0.1;

    /* Correctness oracle. */
    spmv_baseline(&A, x, y_ref);

    SpmvKernel fn = k_optimized;
    if      (!strcmp(kernel, "baseline"))  fn = k_baseline;
    else if (!strcmp(kernel, "openmp"))    fn = k_openmp;
    else if (!strcmp(kernel, "optimized")) fn = k_optimized;

    fn(&A, x, y);
    double err = vec_max_abs_diff(y, y_ref, A.nrows);
    int correct = err < 1e-6;

    BenchStats st = benchmark_run(fn, &A, x, y, reps);
    int nthreads = 1;
    #pragma omp parallel
    { 
        #pragma omp single
        nthreads = omp_get_num_threads();
    }

    if (csv) {
        /* kernel,schedule,chunk,threads,nrows,nnz,reps,total,mean_ms,median_ms,gflops_mean,gflops_max,correct */
        printf("%s,%s,%d,%d,%d,%ld,%d,%.4f,%.6f,%.6f,%.4f,%.4f,%d\n",
               kernel, schedule_name(g_sched), g_chunk, nthreads, A.nrows, A.nnz, reps,
               st.total_s, st.mean_s * 1e3, st.median_s * 1e3,
               st.gflops_mean, st.gflops_max, correct);
    } else {
        printf("Correctness check\n  %s (max abs diff = %.3e)\n\n",
               correct ? "Success, correct result." : "FAILED", err);
        printf("Configuration\n");
        printf("  Kernel            : %s\n", kernel);
        printf("  Threads           : %d\n", nthreads);
        printf("  Schedule / chunk  : %s / %d\n", schedule_name(g_sched), g_chunk);
        printf("  Matrix            : %d x %d, %ld non-zeros (~%ld/row)\n",
               A.nrows, A.ncols, A.nnz, A.nnz / A.nrows);
        printf("  Repetitions       : %d\n\n", reps);
        printf("Time measurements\n");
        printf("  Total experiment  : %.4f s\n", st.total_s);
        printf("  Min kernel time   : %.6f s\n", st.min_s);
        printf("  Max kernel time   : %.6f s\n", st.max_s);
        printf("  Mean kernel time  : %.6f s\n", st.mean_s);
        printf("  Median kernel time: %.6f s\n\n", st.median_s);
        printf("Performance results\n");
        printf("  Mean GFlop/s      : %.4f\n", st.gflops_mean);
        printf("  Peak GFlop/s      : %.4f\n", st.gflops_max);
    }

    free(x); free(y); free(y_ref); csr_free(&A);
    return correct ? 0 : 2;
}
