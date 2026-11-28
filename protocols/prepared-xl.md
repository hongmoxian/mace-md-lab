# Prepared xl

Run from the dataset root in the corresponding model environment.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SYMMETRIX_JIT_CACHE="$(mktemp -d)"
common=(--model checkpoints/mace-mp-0-small.model --symmetrix-json runs/compact-small.json)
python scripts/benchmark_xl_fixed_step.py "${common[@]}" \
  --structure fixtures-interface/au-water.extxyz --steps 48 --repeats 6 \
  --output runs/xl-faststep-interface.json
python scripts/benchmark_xl_fixed_step.py "${common[@]}" \
  --structure fixtures108/cu.extxyz --steps 24 --repeats 4 \
  --output runs/xl-faststep-cu108.json
python scripts/benchmark_xl_fixed_step.py "${common[@]}" \
  --structure fixtures-interface/au-water.extxyz --kernel-launch-policy static \
  --steps 48 --repeats 6 --output runs/xl-faststep-static-interface.json

python -m mace_md_lab.xl_product --symmetrix-json runs/compact-small.json \
  --artifact-dir runs/mdlab-product
products=(--kernel-launch-policy static --product-dir runs/mdlab-product
          --routes ase ase_upstream ase_product arrays_prepared arrays_upstream arrays_product)
python scripts/benchmark_xl_fixed_step.py "${common[@]}" "${products[@]}" \
  --structure fixtures-interface/au-water.extxyz --steps 48 --repeats 6 \
  --output runs/xl-faststep-products-interface.json
python scripts/benchmark_xl_fixed_step.py "${common[@]}" "${products[@]}" \
  --structure fixtures108/cu.extxyz --steps 24 --repeats 4 \
  --output runs/xl-faststep-products-cu108.json

python -m mace_md_lab.xl_product --stage r0 --symmetrix-json runs/compact-small.json \
  --artifact-dir runs/mdlab-product
r0=(--kernel-launch-policy static --product-dir runs/mdlab-product --routes
    ase_upstream ase_upstream_r0 ase_factored_r0 arrays_upstream_r0 arrays_factored_r0)
python scripts/benchmark_xl_fixed_step.py "${common[@]}" "${r0[@]}" \
  --structure fixtures-interface/au-water.extxyz --steps 48 --repeats 6 \
  --output runs/xl-prepared-r0-interface.json
python scripts/benchmark_xl_fixed_step.py "${common[@]}" "${r0[@]}" \
  --structure fixtures108/cu.extxyz --steps 24 --repeats 4 \
  --output runs/xl-prepared-r0-cu108.json

python -m mace_md_lab.xl_product --stage m0 --symmetrix-json runs/compact-small.json \
  --artifact-dir runs/mdlab-product
m0=(--stage m0 --kernel-launch-policy static --artifact-dir runs/mdlab-product
    --symmetrix-json runs/compact-small.json)
python scripts/benchmark_xl_product.py "${m0[@]}" \
  --structure fixtures-interface/au-water.extxyz --steps 48 --repeats 6 \
  --output runs/xl-r0-m0-interface.json
python scripts/benchmark_xl_product.py "${m0[@]}" \
  --structure fixtures108/cu.extxyz --steps 24 --repeats 4 \
  --output runs/xl-r0-m0-cu108.json
```
