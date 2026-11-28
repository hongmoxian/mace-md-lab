# Official-calculator comparisons

Run from the dataset root in the corresponding model environment.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DP_INTRA_OP_PARALLELISM_THREADS=1 DP_INTER_OP_PARALLELISM_THREADS=1
python scripts/benchmark_periodic_official.py --framework sevennet --model "$checkpoint" --structure "$fixture" --steps 8 --repeats 4 --output result.json
```
