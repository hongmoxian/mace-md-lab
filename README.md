# mlip-md-accel

GPU kernels and MD drivers for conservative molecular dynamics with pretrained machine learning interatomic potentials (MLIPs).

Run fixed-cell velocity-Verlet molecular dynamics with a pretrained MACE-MP-0 Small, SevenNet-0 or DPA4-Mini-OMat24 potential. The driver evaluates the energy, Cartesian forces and cell stress at each step. Each model uses its own message contractions and derivatives.

## Installation
Use a Linux CUDA environment with PyTorch configured for the GPU. From the source directory, install the adapter for the selected model.

| Framework | Installation |
|---|---|
| MACE | `python -m pip install -e '.[cuda12]'` |
| SevenNet | `python -m pip install -e '.[sevennet]'` |
| DPA4 | `python -m pip install -e '.[dpa4]'` in an environment with the DeePMD PyTorch CUDA backend |

## A short trajectory
Download the SevenNet-0 checkpoint listed in [Model checkpoints](docs/checkpoints.md) and assign its file path to `checkpoint`. Run these commands from the source directory.

```bash
python examples/make_interface.py --seed 109 --output initial.extxyz
conservative-md --framework sevennet --model "$checkpoint" --structure initial.extxyz --steps 8 --dt-fs 0.5 --output final.extxyz
```

The input is a fully periodic ASE structure with momenta. The final extended XYZ contains positions, momenta, energy in eV, forces in eV/Å and ASE stress in eV/Å³. Select `mace` or `dpa4` with the corresponding checkpoint to use the other adapters.

## Implementations
The independent MACE driver retains the original radial networks. SevenNet uses edge-local tensor-product derivatives and DPA4 uses SO(2) message operators. The optional MACE integration with Symmetrix-XL supplies first-interaction forward and reverse kernels and a second-interaction reverse kernel. Its configuration is in `examples/native-xl-locked.json`.

## Research data

The [benchmark dataset](https://github.com/hongmoxian/mlip-md-accel/tree/data/reproducibility-v1) for *Message Kernels and Neighbor List Reuse for Faster Conservative Molecular Dynamics* contains the protocols, timings and accuracy checks. The [liquid Cu trajectories](https://github.com/hongmoxian/mlip-md-accel/tree/data/liquid-cu-v1) are available separately.

## Tests
Run `python -m unittest discover -s tests -v` in the model environment. The suite exercises periodic geometry, conservative derivatives, replay and model adapters. See [runtime conventions](docs/runtime.md) and the [fixed-weight product contraction](docs/frozen-product.md) for implementation details.
