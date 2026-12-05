# Matched native LAMMPS timings

Recalculate the complete-step speedups from the 80 paired timing windows using Python's standard library. From the repository root, run

```bash
python paper/benchmarks/lammps/summarize.py
```

A uses upstream XL kernels on the native `speed/direct` path. B substitutes the R0 and R1 message kernels. C also refreshes the geometry in parallel over edges. M0, M1, the spline export, integration and neighbor policy are matched within each comparison. The [native setup guide](../../../lammps/) gives the build and run commands.

| System | Atoms | V100 A/B | V100 A/C | RTX 5090 A/B | RTX 5090 A/C |
|---|---:|---:|---:|---:|---:|
| Cu crystal | 108 | 1.20× | 1.28× | — | — |
| Au/water interface | 192 | 1.22× | 1.29× | — | — |
| Liquid water | 648 | 1.21× | 1.24× | 1.38× | 1.37× |
| Liquid water | 5,184 | 1.18× | 1.22× | 1.46× | 1.46× |
| SrTiO₃ | 625 | 1.17× | 1.20× | 1.35× | 1.34× |
| SrTiO₃ | 5,000 | 1.14× | 1.15× | 1.44× | 1.45× |

Each speedup is the ratio of median times for the two routes. On the RTX 5090 the kernel changes account for most of the gain. The 648-atom water and 625-atom SrTiO₃ runs each had a slightly shorter median for B than for C.

## Starting states and timing

The [Cu example](../../../lammps/examples/cu.data) and the [other five inputs](inputs/) contain the exact coordinates, box, type order and velocities used for every route. Cu and Au/water start from the paper's Cu crystal and interface structures. Liquid water starts from 216 molecules in the [GROMACS SPC216 box](https://github.com/gromacs/gromacs/blob/v2024.4/share/top/spc216.gro). The larger box repeats the coordinates twice along each axis, with independently initialized velocities. The SrTiO₃ inputs repeat the five-atom cubic cell (3.905 Å) five or ten times along each axis, following the [upstream benchmark geometry](https://github.com/bonan-group/symmetrix-xl/blob/95b1f33aaa7c8c918723ca475033ddd41939adef/benchmarks/omat0_srtio3_noncompiled_comm_device.in).

All runs used a single GPU, FP64, fixed-cell NVE, a 0.5 fs step and a 1.0 Å neighbor skin. LAMMPS evaluated forces, potential energy and the six configurational virial components each step. Each window restarted from the supplied state. Cu and Au/water used 5 warmup steps followed by 24 and 48 measured steps, respectively. Water and SrTiO₃ used 16 warmup and 64 measured steps. Reported times come from the measured LAMMPS loop.

[windows.csv](windows.csv) contains the execution order, time per complete step (ms) and neighbor rebuild count for A, B and C. Cu and Au/water also interleaved a geometry-only control (D); the order column preserves its position. Every median uses all eight windows, including the 24.442 ms/step A measurement for 625-atom SrTiO₃ on V100. To repeat a measurement, use `--case cu|au-water|water648|water5184|sto625|sto5000` and `--route matched` with the [native runner](../../../lammps/run.py).

## Numerical comparisons

[validation.csv](validation.csv) gives absolute energy differences per atom and maximum component differences in force and stress. The XL comparisons use identical positions and cells. Cu and Au/water report maxima over five snapshots. Water and SrTiO₃ report the initial state and a second, prescribed displacement that exercises the cached edge geometry. Rows marked `MACE_CPU` compare the starting state with the original FP64 MACE calculator for Cu, Au/water, 648-atom water and 625-atom SrTiO₃.
