# Native radial storage

Run from the dataset root in the corresponding model environment.

```bash
python -m mace_md_lab.xl_spline_alias --compact runs/compact-small.json --artifacts runs/alias
python scripts/benchmark_xl_spline_alias.py --compact runs/compact-small.json \
    --artifacts runs/alias --m1 runs/xl-compiled --model checkpoints/mace-mp-0-small.model \
    --structure fixtures-interface/au-water.extxyz --audit runs/alias-audit.json \
    --output runs/alias-md.json --steps 48 --repeats 6 --warmup 5
```

```bash
python scripts/benchmark_xl_grid_control.py --compact runs/compact-small.json \
    --artifacts runs/xl-compiled --model checkpoints/mace-mp-0-small.model \
    --structure fixtures-interface/au-water.extxyz --output runs/grid-control.json \
    --grids 8192 4096 2048 --steps 48 --repeats 6 --warmup 5
```
