#!/usr/bin/env bash
# Sweep OpenMP chunk size with the optimized kernel (dynamic schedule, all threads).
set -euo pipefail
cd "$(dirname "$0")/.."
make -s
SIZE=${SIZE:-400000}; NNZ=${NNZ:-14}; REPS=${REPS:-500}
mkdir -p results
echo 'kernel,schedule,chunk,threads,nrows,nnz,reps,total_s,mean_ms,median_ms,gflops_mean,gflops_max,correct' > results/chunk_study.csv
for c in 300 600 1200 2000 4000 8000; do
  ./spmv --size $SIZE --nnz-per-row $NNZ --reps $REPS --kernel optimized \
         --schedule dynamic --chunk $c --csv >> results/chunk_study.csv
done
echo "-> results/chunk_study.csv"
