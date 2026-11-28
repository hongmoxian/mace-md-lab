# Model and executable preparation

Run from the dataset root in the corresponding model environment.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SYMMETRIX_JIT_CACHE="$(mktemp -d)"
model=checkpoints/mace-mp-0-small.model
compact=runs/compact-small.json
mods=runs/xl-compiled
python -m mace_md_lab.xl_product --symmetrix-json "$compact" --artifact-dir "$mods" --stage m0
python -m mace_md_lab.xl_product --symmetrix-json "$compact" --artifact-dir "$mods" --stage m1
python -m mace_md_lab.xl_product --symmetrix-json "$compact" --artifact-dir "$mods" --stage r0
python examples/make_interface.py --seed 73 --output fixtures-interface/au-water-seed73.extxyz
run_case() {
    python scripts/benchmark_grouped_md.py --model "$model" --symmetrix-json "$compact" \
      --xl-stock-product-dir "$mods" --xl-stock-r0-dir "$mods" --xl-factored-r0-dir "$mods" \
      --xl-launch-policy static --include-prepared-xl --check-candidate-edges --host-observables \
      --resident-skins 0.15 --macro-extension 1.0 --xl-skin 1 --outputs edgeefs \
      --variants schedtangent schedtable --warmup 5 --structure "$1" --steps "$2" --repeats "$3" --output "$4" "${@:5}"
    python scripts/score_acceptance.py "$4" --exact schedtangent_edgeefs \
      --combined xl_prepared_factored_efs --interpolated schedtable_edgeefs
}
run_case fixtures-interface/au-water.extxyz        48 6 runs/locked-r0-au17.json
run_case fixtures-interface/au-water-seed73.extxyz 48 6 runs/locked-r0-au73.json
run_case fixtures108/cu.extxyz                   24 6 runs/locked-m0-cu108.json --xl-stock-m0-dir "$mods"
```
