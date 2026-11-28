# Portable

Run from the dataset root in the corresponding model environment.

```bash
python -m pip install -e '.[cuda12]' ase==3.29.0 matscipy==1.2.0 e3nn==0.4.4
python -m pip install torch-geometric==2.6.1    # SchNet
python -m pip install schnetpack==2.3.0         # PaiNN
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p checkpoints fixtures-molecules runs
python examples/make_molecule.py --output fixtures-molecules/benzene.extxyz
python examples/make_molecule.py --from-geometry examples/structures/ethanol.xyz \
    --copies 8 --output fixtures-molecules/ethanol8.extxyz
```

```bash
mace_release=https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0
curl -fL "$mace_release/2023-12-10-mace-128-L0_energy_epoch-249.model" \
    -o checkpoints/mace-mp-0-small.model
python -m mace_md_lab.portable.schnet checkpoints/pyg-u0.pt
spk=https://raw.githubusercontent.com/atomistic-machine-learning/schnetpack/69d26f3842a012f1f1e461ad7f1984d353843c8d
curl -fL "$spk/examples/trained_models/rmd17_ethanol/painn_1/best_model" \
    -o checkpoints/painn-ethanol.model
sha256sum -c <<'CHECKSUMS'
2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736  checkpoints/mace-mp-0-small.model
260f262f4021215dc65edec62c2c3128b910b413e3070024db3b21510ef30b29  checkpoints/painn-ethanol.model
CHECKSUMS
```

```bash
mace-md-portable --framework schnet --model checkpoints/pyg-u0.pt \
  --structure fixtures-molecules/benzene.extxyz --device cuda --dtype float64 \
  --dt-fs 0.25 --warmup 3 --steps 12 --repeats 5 --output runs/portable-schnet-benzene.json
```
