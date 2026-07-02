/* CSR sparse matrix: storage, generation and I/O. */
#ifndef SPMV_MATRIX_H
#define SPMV_MATRIX_H

#include <stddef.h>

/* Compressed Sparse Row matrix. Arrays are 32-byte aligned for SIMD. */
typedef struct {
    int    nrows;
    int    ncols;
    long   nnz;
    double *val;      /* [nnz]      non-zero values                */
    int    *col;      /* [nnz]      column index of each value     */
    long   *row_ptr;  /* [nrows+1]  start offset of each row       */
} CSRMatrix;

/* Allocate a CSR matrix with 32-byte aligned arrays (posix_memalign). */
CSRMatrix csr_alloc(int nrows, int ncols, long nnz);
void      csr_free(CSRMatrix *m);

/* Generate a reproducible banded sparse matrix: each row has about
 * nnz_per_row entries near the diagonal, values in [-1, 1], plus a
 * dominant diagonal. Deterministic for a given seed. */
CSRMatrix csr_generate_banded(int n, int nnz_per_row, unsigned seed);

/* Simple text format:  "nrows ncols nnz" then nnz lines "row col val". */
int       csr_save(const CSRMatrix *m, const char *path);
CSRMatrix csr_load(const char *path);

#endif
