# XL kernels at fixed driver and export

Run from the dataset root in the corresponding model environment.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SYMMETRIX_JIT_CACHE="$(mktemp -d)"
compact=runs/compact-small.json
model=checkpoints/mace-mp-0-small.model
mods=runs/xl-compiled
python -m mace_md_lab.xl_r0_algorithm --symmetrix-json "$compact" \
  --artifact-dir runs/r0-algorithm --variants tilegrad
python -m mace_md_lab.xl_r1_algorithm --compact "$compact" \
  --directory runs/r1-qualified/artifacts --variants edgewarp8
python examples/make_interface.py --seed 109 --output fixtures-interface/au-water-seed109.extxyz
compare() {
    python scripts/benchmark_xl_algorithms.py --model "$model" --symmetrix-json "$compact" \
      --product-dir "$mods" --routes-json examples/native-xl-locked.json \
      --harmonic-storage y-only-direct-v1 --trace --require-speedup locked \
      --warmup 5 --repeats 8 --structure "$1" --steps "$2" --output "$3" "${@:4}"
}
compare fixtures-interface/au-water-seed109.extxyz 48 runs/native-yonly-au109.json
compare fixtures108/cu.extxyz 24 runs/native-yonly-cu108.json --m0-dir "$mods"
```
