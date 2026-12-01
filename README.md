# Data for Message Kernels and Neighbor List Reuse for Faster Conservative Molecular Dynamics
This dataset contains single-GPU timings, energy, force and stress comparisons at shared configurations, and liquid-copper trajectories. The source code for the MD driver and model operators is available from the [software repository](https://github.com/hongmoxian/mlip-md-accel).

## Reproduce the reported values
Run the following commands from the dataset root using Python 3.10 or later. These steps read the archived measurements.

```bash
python analysis/extract.py benchmarks/raw
python analysis/paired_windows.py
```

`data/measurements.json` contains the numerical inputs for the performance, accuracy and diffusion results. `data/paired_windows.csv` gives each upstream and modified window, its paired time saving, and the two counts of timed neighbor-list rebuilds. Negative savings represent slower modified windows. A step time is in milliseconds per complete MD step.

| Scientific comparison | Files under benchmarks/raw/ |
|---|---|
| Selected MACE kernels at fixed XL driver and export | native-yonly-au109.json, native-yonly-cu108.json and the separate repeat windows |
| Official MACE/ASE, independent MACE, XL/ASE and the combined XL implementation | official/mace-au-confirm.json, official/mace-cu-confirm.json |
| Independent MACE grouping and radial derivatives | grouped-md-interface.json, packed-timing.json |
| Second-interaction GPU work distribution | xl-r1-schedules-qualified.json |
| Transfer to SevenNet and DPA4 | seven-reverse-md-*.json, dpa-front-confirm-*.json |
| Single-molecule and replicated-molecule controls | grouped-painn-*.json, grouped-schnet-*.json, radial-gaussian-*.json |
| Cu production, time-window comparison and diffusion | liquid-cu/continuous/report.json, liquid-cu/matched-10ps.json, liquid-cu/msd.csv, liquid-cu/report.json |

Read route names and precisions from the individual records. In the fixed-driver XL comparison, both routes return energy, forces and stress to the host at each step. Hardware, package versions, window lengths and integration settings are recorded for each applicable experiment. The Cu common-frame records identify the source model for the recalculated energy, forces and stress.

## Trajectories
`trajectories/liquid-cu-continuous-1ns.tar.gz` contains the 108-atom, 1520 K, fixed-density NVT production trajectory. `trajectories/liquid-cu-independent-replicas.tar.gz` contains the twelve independent temperature and size controls. Each trajectory supplies unwrapped coordinates and the measured run metadata. The 2 ps NVE check is a separate calculation. The four implementation timings use the matched 10 ps window.

## Simulation and analysis commands
Install the matching software package before running a GPU calculation. The source directory of this dataset contains `examples/`, `scripts/` and `protocols/`. Start with [input preparation](protocols/inputs.md), then choose the protocol in [the protocol index](protocols/README.md). The liquid-copper protocol includes the trajectory generation and the NumPy analysis of self-diffusion with a 3–15 ps lag window.
