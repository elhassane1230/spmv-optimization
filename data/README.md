# Data

- `sample_200.mtxt` — a tiny sample matrix (200×200) in the project's text
  format: a header line `nrows ncols nnz`, then one `row col value` line per
  non-zero. Load it with `./spmv --load data/sample_200.mtxt`.

Larger matrices are generated on the fly (and git-ignored). Generate and save
your own with, e.g.:

```bash
./spmv --size 493039 --nnz-per-row 12 --seed 42 --save data/big.mtxt
```
