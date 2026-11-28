# Periodic transfer memory

Run from the dataset root in the corresponding model environment.

```bash
python scripts/benchmark_periodic_transfer.py --framework sevennet --model "$sevennet_checkpoint" \
  --structure fixtures-interface/au-water-seed109.extxyz --output runs/port-sevennet-au.json
python scripts/benchmark_periodic_transfer.py --framework dpa4 --model "$dpa4_checkpoint" \
  --structure fixtures-interface/au-water-seed109.extxyz --output runs/port-dpa4-au.json
```

```bash
python scripts/benchmark_peak_memory.py --model "$mace_checkpoint" --symmetrix-json "$compact" \
  --product-dir "$compiled" --structure fixtures-interface/au-water-seed109.extxyz \
  --tiles 4 --steps 4 --output runs/gpu-mem-au-4.json
```
