#!/usr/bin/env bash
# Thread scaling: 1..N threads with the optimized kernel.
set -euo pipefail
cd "$(dirname "$0")/.."
make -s
SIZE=${SIZE:-400000}; NNZ=${NNZ:-14}; REPS=${REPS:-500}
MAX=${MAX:-$(nproc)}
mkdir -p results
echo 'kernel,schedule,chunk,threads,nrows,nnz,reps,total_s,mean_ms,median_ms,gflops_mean,gflops_max,correct' > results/scaling_study.csv
t=1
while [ $t -le $MAX ]; do
  ./spmv --size $SIZE --nnz-per-row $NNZ --reps $REPS --kernel optimized \
         --schedule dynamic --chunk 1200 --threads $t --csv >> results/scaling_study.csv
  t=$((t*2))
done
echo "-> results/scaling_study.csv"
