# Liquid-copper production and diffusion

Run from the dataset root in the corresponding model environment.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SYMMETRIX_NEIGHBOR_BACKEND=kokkos
args=(--model "$model" --symmetrix-json "$compact" --product-dir "$mods" --m0-dir "$m0")
for temp in 1520 1420 1620; do
  for replica in 0 1 2; do
    extra=()
    if [[ "$temp" == 1520 && "$replica" == 0 ]]; then extra+=(--pilot); fi
    python scripts/liquid_copper_md.py "${args[@]}" --temperature "$temp" --atoms 108 \
      --seed "$((temp*1000 + 108 + replica))" --ps 100 --out "runs/liquid/T$temp-N108-r$replica" "${extra[@]}"
  done
done
for replica in 0 1 2; do
  python scripts/liquid_copper_md.py "${args[@]}" --temperature 1520 --atoms 256 \
    --seed "$((1520000 + 256 + replica))" --ps 50 --out "runs/liquid/T1520-N256-r$replica"
done
python scripts/liquid_copper_md.py "${args[@]}" --temperature 1520 --atoms 108 \
  --seed 1520111 --ps 1000 --out runs/liquid/continuous/T1520-N108-r3
python scripts/analyze_liquid_copper.py runs/liquid/continuous --out runs/liquid/analysis/continuous --blocks
python scripts/analyze_liquid_copper.py runs/liquid --out runs/liquid/analysis
python scripts/benchmark_liquid_copper_paths.py "${args[@]}" --structure runs/liquid/T1520-N108-r0/start.extxyz \
  --output runs/liquid/analysis/matched-10ps.json
python scripts/plot_liquid_copper.py runs/liquid/analysis runs/liquid/analysis/liquid-copper.pdf
```
