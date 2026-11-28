# Adjoints

Run from the dataset root in the corresponding model environment.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install -e '.[cuda12]' ase==3.29.0 matscipy==1.2.0 e3nn==0.4.4
mkdir -p runs checkpoints
release=https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0
small=checkpoints/mace-mp-0-small.model
medium=checkpoints/mace-mp-0-medium.model
curl -fL "$release/2023-12-10-mace-128-L0_energy_epoch-249.model" -o "$small"
curl -fL "$release/2023-12-03-mace-128-L1_epoch-199.model" -o "$medium"
sha256sum -c <<'CHECKSUMS'
2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736  checkpoints/mace-mp-0-small.model
01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845  checkpoints/mace-mp-0-medium.model
CHECKSUMS

python examples/make_fixture.py --out fixtures --repeat 2 --frames-only
python examples/make_fixture.py --out fixtures108 --repeat 3 --frames-only
python examples/make_fixture.py --out fixtures-crossing --repeat 2 --lattice-a 3.464101615 --frames-only
python examples/make_interface.py --output fixtures-interface/au-water.extxyz

cu32=fixtures/cu.extxyz
cu108=fixtures108/cu.extxyz
cross=fixtures-crossing/cu.extxyz
interface=fixtures-interface/au-water.extxyz
sha256sum -c <<'CHECKSUMS'
288df73f35c10f79db54d8f8e9ab072f1c1b059c9759d6a2e941695ce67f1f86  fixtures/cu.extxyz
caf53b8fdc45601d1d781b1f91467a58bae78db87be195d4de6bae55124cd7f9  fixtures108/cu.extxyz
4176326e59a1b43f2747e266f69165c147206d7f80fe5e575196e41923abc4c0  fixtures-crossing/cu.extxyz
674186cd63ac40385917aa952cf204c88d263fac13d2af3f5257c01e1d3a24a5  fixtures-interface/au-water.extxyz
CHECKSUMS
```

```bash
run_md() {
  local name="$1" checkpoint="$2" input="$3" steps="$4" replay="$5"
  shift 5
  mace-md-adjoint --model "$checkpoint" --structure "$input" --device cuda \
    --dtype float64 --dt-fs 0.5 --skin 0.12 --certify-edges --warmup 3 \
    --repeats 5 --steps "$steps" --replay "$replay" --output "runs/$name.json" "$@"
}
run_md ab-cu32 "$small" "$cu32" 20 padded
run_md ab-cu108 "$small" "$cu108" 20 padded
run_md ab-cross "$small" "$cross" 12 padded
run_md ab-interface "$small" "$interface" 16 padded
run_md medium-cu32 "$medium" "$cu32" 12 padded
run_md medium-interface "$medium" "$interface" 12 padded
run_md exact-cu32 "$small" "$cu32" 20 exact
run_md eager-interface "$small" "$interface" 16 eager
run_md schedule-cu108 "$small" "$cu108" 20 padded --modes none both both_deferred
run_md schedule-interface "$small" "$interface" 16 padded --modes none both both_deferred

mace-md-force-checks --model "$small" --structure "$interface" --device cuda \
  --dtype float64 --backend padded --adjoint both --certify-edges --skin 0.12 \
  --steps 48 --dt-fs 0.5 --fd-h 0.003 0.001 0.0003 0.0001 --output runs/fd-interface.json
python -m mace_md_lab.interface_scan --model "$small" --structure "$interface" \
  --device cuda --dtype float64 --backend padded --adjoint both --skin 0.12 \
  --fd-h 0.001 --q -0.2 -0.1 0 0.1 0.2 --output runs/interface-scan.json
mace-md-reverse-profile --model "$small" --structure "$cu108" --device cuda \
  --dtype float64 --adjoint both --frames 3 --repeats 3 --output runs/reverse-cu108.json
mace-md-reverse-profile --model "$small" --structure "$interface" --device cuda \
  --dtype float64 --adjoint both --frames 1 --repeats 5 --output runs/reverse-interface.json
```

```bash
python -m pip install symmetrix-xl==0.2.0 symmetrix-xl-cuda12-sm70==0.2.0
symmetrix_extract_mace --model "$small" --chemical-symbols Cu Au O H \
  --num-spline-points 8192 --output runs/compact-small.json
export SYMMETRIX_JIT_CACHE="$(mktemp -d)"
strong() {
  python scripts/benchmark_backend.py --model "$small" --symmetrix-json runs/compact-small.json \
    --symmetrix-selector cuda12-sm70 --structure "$2" --dtype float64 --dt-fs 0.5 \
    --skin 0.12 --warmup 3 --steps 12 --repeats 3 --output "runs/strong-$1.json"
}
strong cu32 "$cu32"
strong cu108 "$cu108"
strong interface "$interface"
```
