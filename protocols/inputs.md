# Benchmark input preparation

Run from the dataset root in the corresponding model environment.

```bash
export MODEL="$PWD/mace-mp-0-small.model"
curl -fL -o "$MODEL" https://github.com/ACEsuit/mace-foundations/releases/download/mace_mp_0/2023-12-10-mace-128-L0_energy_epoch-249.model
echo "2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736  $MODEL" | sha256sum -c -
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install -e .
python examples/make_fixture.py --out fixtures --repeat 2
python examples/make_fixture.py --out fixtures108 --repeat 3 --frames-only
python examples/make_fixture.py --out fixtures-crossing --repeat 2 --lattice-a 3.464101615 --frames-only
mkdir -p runs

bench() {
  mace-md-bench --model "$MODEL" --structure "$1" --output "$2" --steps "$3" \
    --device cuda --dtype float64 --dt-fs 0.5 --skin 0.12 --warmup 3 --repeats 3 \
    --certify-edges --capture-forces --pad-capture
}
bench fixtures/cu.extxyz runs/padded-32.json 20
bench fixtures108/cu.extxyz runs/padded-108.json 20
bench fixtures-crossing/cu.extxyz runs/padded-crossing.json 12
```

```bash
mace-md-profile --model "$MODEL" --structure fixtures/cu.extxyz --device cuda \
  --dtype float64 --frames 3 --output runs/profile-32.json
mace-md-profile --model "$MODEL" --structure fixtures108/cu.extxyz --device cuda \
  --dtype float64 --frames 3 --output runs/profile-108.json
```

```bash
mace-md-committee --models fixtures/member-17.model fixtures/member-29.model fixtures/member-43.model \
  --trajectory fixtures/cu.extxyz --geometry require --limit 8 --device cuda --dtype float64 \
  --certify-edges --warmup 1 --repeats 3 --check-driver-steps 4 --observe-every 2 \
  --output runs/committee.json
```
