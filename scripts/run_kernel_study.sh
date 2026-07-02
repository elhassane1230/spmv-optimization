#!/usr/bin/env bash
# Compare baseline (scalar) vs openmp (parallel scalar) vs optimized (AVX2+FMA).
set -euo pipefail
cd "$(dirname "$0")/.."
make -s
SIZE=${SIZE:-400000}; NNZ=${NNZ:-14}; REPS=${REPS:-500}
mkdir -p results
echo 'kernel,schedule,chunk,threads,nrows,nnz,reps,total_s,mean_ms,median_ms,gflops_mean,gflops_max,correct' > results/kernel_study.csv
for k in baseline openmp optimized; do
  ./spmv --size $SIZE --nnz-per-row $NNZ --reps $REPS --kernel $k \
         --schedule dynamic --chunk 1200 --csv >> results/kernel_study.csv
done
echo "-> results/kernel_study.csv"
