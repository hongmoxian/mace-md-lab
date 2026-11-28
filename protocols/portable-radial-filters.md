# Portable radial filters

Run from the dataset root in the corresponding model environment.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python scripts/benchmark_grouped_molecules.py --experiment radial --direct-control --fused-basis \
  --framework schnet --model checkpoints/pyg-u0.pt --structure fixtures-molecules/ethanol8.extxyz \
  --device cuda --warmup 5 --steps 16 --repeats 8 --dt-fs 0.25 --knots 4097 \
  --output runs/radial-gaussian-schnet-ethanol8.json
python scripts/benchmark_grouped_molecules.py --experiment radial --direct-control --fused-basis \
  --framework painn --model checkpoints/painn-ethanol.model --structure fixtures-molecules/ethanol8.extxyz \
  --device cuda --warmup 5 --steps 16 --repeats 8 --dt-fs 0.25 --knots 4097 \
  --output runs/radial-gaussian-painn-ethanol8.json
```
