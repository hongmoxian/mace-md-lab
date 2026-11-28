# Prepared kernel profile

Run from the dataset root in the corresponding model environment.

```bash
python scripts/profile_prepared_xl.py --structure fixtures-interface/au-water.extxyz \
  --symmetrix-json runs/compact-small.json --module-dir runs/xl-compiled \
  --warmup 5 --steps 20 --trials 3 --output runs/prepared-allkernels-interface.json
```
