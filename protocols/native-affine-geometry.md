# Native affine geometry

Run from the dataset root in the corresponding model environment.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
compact=runs/compact-small.json
mods=runs/xl-compiled
casefile=fixtures-interface/au-water.extxyz
python scripts/benchmark_xl_species_shift.py --compile --symmetrix-json "$compact" \
  --product-dir "$mods" --shift-dir runs/shifted-product --structure "$casefile" \
  --steps 32 --repeats 6 --output runs/algorithm-shift-au17.json
python scripts/benchmark_xl_species_shift.py --study harmonics --symmetrix-json "$compact" \
  --product-dir "$mods" --shift-dir runs/shifted-product --structure "$casefile" \
  --steps 32 --repeats 6 --output runs/algorithm-ylayout-au17.json
```
