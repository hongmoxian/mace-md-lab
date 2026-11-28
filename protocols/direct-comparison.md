# Direct comparison

Run from the dataset root in the corresponding model environment.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SYMMETRIX_JIT_CACHE="$(mktemp -d)"
model=checkpoints/mace-mp-0-small.model
compact=runs/compact-small.json
mods=runs/xl-compiled
compare() {
    local tag="$1" structure="$2"
    shift 2
    python scripts/benchmark_mace_xl_direct.py --model "$model" --symmetrix-json "$compact" \
      --product-dir "$mods" --structure "$structure" "$@" --output "runs/direct-mace-xl-$tag.json"
    python scripts/benchmark_chgnet_xl_direct.py --symmetrix-json "$compact" \
      --product-dir "$mods" --structure "$structure" "$@" --output "runs/direct-chgnet-xl-$tag.json"
}
compare au109 fixtures-interface/au-water-seed109.extxyz
compare cu108 fixtures108/cu.extxyz --m0-dir "$mods"
```
