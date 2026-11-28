# MACE interaction contractions

Run from the dataset root in the corresponding model environment.

```bash
small=checkpoints/mace-mp-0-small.model
interface=fixtures-interface/au-water.extxyz
compact=runs/compact-small.json
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SYMMETRIX_JIT_CACHE="$(mktemp -d)"

python scripts/benchmark_grouped_md.py --model "$small" --symmetrix-json "$compact" \
  --structure "$interface" --variants base bothfolded --outputs efs edgeefs --resident-skins 1.0 \
  --xl-skin 1.0 --warmup 5 --steps 48 --repeats 6 --output runs/final-interface.json
python scripts/benchmark_grouped_md.py --model "$small" --symmetrix-json "$compact" \
  --structure fixtures108/cu.extxyz --variants base bothfolded --outputs efs edgeefs \
  --resident-skins 1.0 --xl-skin 1.0 --warmup 5 --steps 24 --repeats 4 --output runs/final-cu108.json
python scripts/benchmark_grouped_md.py --model "$small" --symmetrix-json "$compact" \
  --structure "$interface" --variants base first folded second both bothfolded \
  --outputs ef efs --warmup 5 --steps 48 --repeats 6 --output runs/grouped-interface.json
python scripts/benchmark_grouped_md.py --model "$small" --symmetrix-json "$compact" \
  --structure fixtures108/cu.extxyz --variants base first folded second both bothfolded \
  --outputs ef efs --warmup 5 --steps 24 --repeats 4 --output runs/grouped-cu108.json
python scripts/profile_moving_interactions.py --model "$small" --structure "$interface" \
  --output runs/profile-interface.json
python scripts/profile_moving_interactions.py --model "$small" --structure "$interface" \
  --variant bothfolded --output runs/profile-interface-grouped.json
python scripts/benchmark_grouped_md.py --model "$small" --symmetrix-json "$compact" \
  --structure "$interface" --variants base bothfolded --outputs efs --resident-skins 0.12 0.6 1.0 \
  --warmup 5 --steps 48 --repeats 6 --output runs/grouped-skins.json
python scripts/profile_xl_cuda.py --symmetrix-json "$compact" --structure "$interface" \
  --output runs/xl-activity.json
python scripts/check_xl_radial_factorization.py --symmetrix-json "$compact" \
  --output runs/xl-r0-gate.json
python scripts/check_interaction_derivatives.py --model "$small" --structure "$interface" \
  --modes first second bothfolded bothfoldededge --output runs/grouped-derivatives.json
python scripts/benchmark_grouped_molecules.py --framework painn --model checkpoints/painn-ethanol.model \
  --structure fixtures-molecules/ethanol8.extxyz --warmup 5 --steps 16 --repeats 6 \
  --dt-fs 0.25 --device cuda --output runs/grouped-painn-ethanol8.json
```
