# Product tiles

Run from the dataset root in the corresponding model environment.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
common=(--model checkpoints/mace-mp-0-small.model --structure fixtures-interface/au-water.extxyz)
python scripts/benchmark_product_tiles.py "${common[@]}" --output runs/product-tiles-kernel.json
python scripts/benchmark_grouped_md.py "${common[@]}" --variants sched schedpoly --outputs edgeefs \
  --resident-skins 0.25 --warmup 5 --steps 48 --repeats 6 --host-observables \
  --check-candidate-edges --output runs/product-tiles-md.json
```
