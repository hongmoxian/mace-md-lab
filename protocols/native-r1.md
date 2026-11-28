# Native r1

Run from the dataset root in the corresponding model environment.

```bash
compact=runs/compact-small.json
mods=runs/r1-qualified/artifacts
python -m mace_md_lab.xl_r1_algorithm --compact "$compact" --directory "$mods" \
  --variants upstream edgewarp2 edgewarp4 edgewarp8 edgewarp8forward edgewarp8pairs
python scripts/benchmark_xl_r1_warps.py --compact "$compact" \
  --structure fixtures-interface/au-water.extxyz --r0-directory runs/xl-compiled \
  --r1-directory "$mods" --variants stock upstream edgewarp2 edgewarp4 edgewarp8 edgewarp8forward edgewarp8pairs \
  --steps 32 --repeats 6 --output runs/r1-schedules-qualified.json
```
