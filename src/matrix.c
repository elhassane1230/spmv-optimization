#define _POSIX_C_SOURCE 200809L
#include "matrix.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ALIGN 32

static void *xaligned(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, ALIGN, bytes) != 0 || p == NULL) {
        fprintf(stderr, "allocation failed (%zu bytes)\n", bytes);
        exit(EXIT_FAILURE);
    }
    return p;
}

CSRMatrix csr_alloc(int nrows, int ncols, long nnz) {
    CSRMatrix m;
    m.nrows = nrows;
    m.ncols = ncols;
    m.nnz   = nnz;
    m.val     = (double *) xaligned((size_t) nnz * sizeof(double));
    m.col     = (int *)    xaligned((size_t) nnz * sizeof(int));
    m.row_ptr = (long *)   xaligned((size_t)(nrows + 1) * sizeof(long));
    return m;
}

void csr_free(CSRMatrix *m) {
    free(m->val);  free(m->col);  free(m->row_ptr);
    m->val = NULL; m->col = NULL; m->row_ptr = NULL;
}

/* xorshift32: tiny, fast, reproducible PRNG (no libc global state). */
static unsigned rng_next(unsigned *s) {
    unsigned x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return (*s = x);
}
static double rng_unit(unsigned *s) { /* value in [-1, 1] */
    return (double) (rng_next(s) >> 8) / (double) (1u << 23) * 2.0 - 1.0;
}

CSRMatrix csr_generate_banded(int n, int nnz_per_row, unsigned seed) {
    if (nnz_per_row < 1) nnz_per_row = 1;
    if (nnz_per_row > n) nnz_per_row = n;

    long nnz = (long) n * nnz_per_row;
    CSRMatrix m = csr_alloc(n, n, nnz);

    unsigned s = seed ? seed : 1u;
    long k = 0;
    int half = nnz_per_row / 2;

    for (int i = 0; i < n; ++i) {
        m.row_ptr[i] = k;
        /* window of columns centered on the diagonal, clamped to [0, n) */
        int start = i - half;
        if (start < 0) start = 0;
        if (start + nnz_per_row > n) start = n - nnz_per_row;
        for (int j = 0; j < nnz_per_row; ++j) {
            int col = start + j;
            m.col[k] = col;
            /* dominant diagonal keeps the operator well-scaled */
            m.val[k] = (col == i) ? (double) nnz_per_row + 1.0 : rng_unit(&s);
            ++k;
        }
    }
    m.row_ptr[n] = k;
    return m;
}

int csr_save(const CSRMatrix *m, const char *path) {
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    fprintf(f, "%d %d %ld\n", m->nrows, m->ncols, m->nnz);
    for (int i = 0; i < m->nrows; ++i)
        for (long k = m->row_ptr[i]; k < m->row_ptr[i + 1]; ++k)
            fprintf(f, "%d %d %.17g\n", i, m->col[k], m->val[k]);
    fclose(f);
    return 0;
}

CSRMatrix csr_load(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(EXIT_FAILURE); }
    int nrows, ncols; long nnz;
    if (fscanf(f, "%d %d %ld", &nrows, &ncols, &nnz) != 3) {
        fprintf(stderr, "bad header in %s\n", path); exit(EXIT_FAILURE);
    }
    CSRMatrix m = csr_alloc(nrows, ncols, nnz);
    int prev_row = 0; long k = 0;
    m.row_ptr[0] = 0;
    for (long e = 0; e < nnz; ++e) {
        int r, c; double v;
        if (fscanf(f, "%d %d %lf", &r, &c, &v) != 3) {
            fprintf(stderr, "bad entry %ld in %s\n", e, path); exit(EXIT_FAILURE);
        }
        while (prev_row < r) m.row_ptr[++prev_row] = k;
        m.col[k] = c; m.val[k] = v; ++k;
    }
    while (prev_row < nrows) m.row_ptr[++prev_row] = k;
    fclose(f);
    return m;
}
