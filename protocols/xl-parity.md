# Xl parity

Run from the dataset root in the corresponding model environment.

```bash
small=checkpoints/mace-mp-0-small.model
interface=fixtures-interface/au-water.extxyz
compact=runs/compact-small.json
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SYMMETRIX_JIT_CACHE="$(mktemp -d)"

python scripts/benchmark_xl_step.py --symmetrix-json "$compact" --structure "$interface" \
  --skins 0.12 0.30 --steps 16 --warmup 3 --repeats 6 --output runs/xl-16.json
python scripts/benchmark_xl_step.py --symmetrix-json "$compact" --structure "$interface" \
  --builders kokkos --skins 0.30 0.60 1.00 --steps 48 --warmup 5 --repeats 6 --output runs/xl-48.json
python scripts/benchmark_paired_radial.py --model "$small" --structure "$interface" \
  --device cuda --adjoint both --repeats 8 --md-steps 12 --md-warmup 6 --md-repeats 6 \
  --prime-md --output runs/paired-radial.json
python scripts/check_first_layer_grouping.py --model "$small" --structure "$interface" \
  --all-receivers --batch-receivers 8 --output runs/first-layer-grouping.json
```
