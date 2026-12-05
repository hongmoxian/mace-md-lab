# mlip-md-accel

GPU message kernels and MD drivers for pretrained MACE-MP-0 Small, SevenNet-0 and DPA4-Mini-OMat24. The input is a fully periodic ASE structure with positions, cell and momenta. The command writes the last structure with momenta, energy (eV), forces (eV/Å) and ASE-ordered stress (eV/Å³).

## Reproduce the paper

The [paper-v1.0 release](https://github.com/hongmoxian/mlip-md-accel/releases/tag/paper-v1.0) contains the code, benchmark measurements and all 13 liquid Cu trajectories for *Message Kernels and Neighbor List Reuse for Faster Conservative Molecular Dynamics* by Zhihong Wu and Jin-Cheng Liu. Download **Source code (zip)** on the release page and extract it. Run the commands below from the extracted directory with Python 3.10 or later. Both analyses run on a CPU using the archived measurements and coordinates.

| Result | Command | Output |
|---|---|---|
| Table 1, complete-step timings and speedups | `python paper/analysis/reproduce.py --out results` | `results/Table-1.csv` |
| Table S6, liquid Cu diffusion coefficients from coordinates | `python paper/analysis/reproduce.py --out results --trajectories paper/trajectories` | `results/Table-S6.csv` |
| Figures 2–4 and S3 | After generating Table S6, run `python paper/analysis/plot.py results` | PDFs in `results/` |

Table 1 uses only the Python standard library. For diffusion analysis and figure generation, install the additional dependencies with `python -m pip install numpy matplotlib`. The [benchmark guide](paper/README.md) maps each result to its input files, and the [trajectory guide](paper/trajectories/README.md) describes the liquid Cu runs.

## Native LAMMPS

[Build the native pair style and run the Cu example](lammps/README.md). [Compare the V100 and RTX 5090 measurements](paper/benchmarks/lammps/README.md) or recalculate the speedups with `python paper/benchmarks/lammps/summarize.py`.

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

The array driver and numerical checks support single-frame, fully periodic, unconstrained simulations with the published checkpoints. ASE stress components are ordered xx, yy, zz, yz, xz, xy and are positive in tension. Run `python -m pytest tests` in an installed model environment.
