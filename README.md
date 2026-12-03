# mlip-md-accel

GPU message kernels and MD drivers for pretrained MACE-MP-0 Small, SevenNet-0 and DPA4-Mini-OMat24. The input is a fully periodic ASE structure with positions, cell and momenta. The command writes the last structure with momenta, energy (eV), forces (eV/Å) and ASE-ordered stress (eV/Å³).

## Install and run

Use a Linux CUDA environment and the [upstream checkpoint](docs/checkpoints.md) for your chosen model. The V100 benchmarks used ASE 3.29.0 and one CPU thread. MACE and SevenNet used PyTorch 2.13.0, and DPA4 used PyTorch 2.12.0 with the DeePMD PyTorch CUDA backend. Use a separate environment for each framework to preserve the compatible e3nn and CUDA dependencies.

| Potential | Install from the software checkout |
|---|---|
| MACE | `python -m pip install -e '.[cuda12]'` |
| SevenNet | `python -m pip install -e '.[sevennet]'` |
| DPA4 | `python -m pip install -e '.[dpa4]'` |

Set `checkpoint` to the downloaded model path. Run the example generator once, then use the same starting structure for fixed-cell NVE or fully flexible NPT.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python examples/make_interface.py --seed 109 --output initial.extxyz
conservative-md --framework sevennet --model "$checkpoint" --structure initial.extxyz \
  --ensemble nve --dt-fs 0.5 --steps 8 --output nve.extxyz
conservative-md --framework sevennet --model "$checkpoint" --structure initial.extxyz \
  --ensemble npt --temperature-K 300 --pressure-GPa 0.0001 --dt-fs 0.5 --steps 8 --output npt.extxyz
```

Select `mace` or `dpa4` with its own checkpoint to use the same commands. NVE uses the array-based velocity Verlet driver. Fully flexible NPT uses ASE MTK with damping times of 50 fs for the thermostat and 500 fs for the barostat. SevenNet groups the first projection and its transpose, shares later tensor-product derivatives and evaluates five radial networks and their slopes together. DPA4 uses edge-wise forward projections, a receiver-wise transpose, shared SO(2) derivatives and joint radial evaluation. For the MACE and SevenNet moving-cell evaluators the neighbor list can be reused while it covers the current cutoff. DeepPot updates its list for each geometry.

## MACE with Symmetrix-XL

[Prepare the XL export and compiled kernels](docs/xl.md) for MACE-MP-0 Small on SM70. With the export in `compact.json` and kernels in `xl-kernels/`, run the combined fixed-cell implementation with:

```bash
conservative-md --framework mace --ensemble nve --model compact.json --xl-artifacts xl-kernels \
  --structure initial.extxyz --steps 8 --output xl.extxyz
```

## Reproduce the paper

The [benchmark data and figure/table index](https://github.com/hongmoxian/mlip-md-accel/tree/paper-data-v1) contain the input structures, measured timing windows and matched-geometry comparisons. Use `--frame -1` for the benchmark Cu NVE input and `--frame 0` for Cu NPT. The [liquid Cu archive](https://github.com/hongmoxian/mlip-md-accel/tree/21d7d87b7d253cbd9a2828af800115a7161b72a6) contains the coordinates for the continuous trajectory and twelve replicas. The production protocol, including thermalization, thermostat and sampling commands, is recorded in the [original liquid Cu workflow](https://github.com/hongmoxian/mlip-md-accel/blob/9eb54cb7b78b6d7efdf34bf3108709e4557ef1c3/protocols/liquid-copper.md).

The array driver and numerical checks support single-frame, fully periodic, unconstrained simulations with the published checkpoints. ASE stress components are ordered xx, yy, zz, yz, xz, xy and are positive in tension. Run `python -m pytest tests` in an installed model environment.
