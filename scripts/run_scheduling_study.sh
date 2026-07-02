#!/usr/bin/env bash
# Compare OpenMP schedules (static / dynamic / guided) at a fixed chunk.
set -euo pipefail
cd "$(dirname "$0")/.."
make -s
SIZE=${SIZE:-400000}; NNZ=${NNZ:-14}; REPS=${REPS:-500}; CHUNK=${CHUNK:-1200}
mkdir -p results
echo 'kernel,schedule,chunk,threads,nrows,nnz,reps,total_s,mean_ms,median_ms,gflops_mean,gflops_max,correct' > results/scheduling_study.csv
for s in static dynamic guided; do
  ./spmv --size $SIZE --nnz-per-row $NNZ --reps $REPS --kernel optimized \
         --schedule $s --chunk $CHUNK --csv >> results/scheduling_study.csv
done
echo "-> results/scheduling_study.csv"
