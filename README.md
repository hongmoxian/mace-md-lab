# Research data for Message Kernels and Neighbor List Reuse for Faster Conservative Molecular Dynamics

This branch contains the benchmark inputs and measurements used in the article and Supporting Information. The [software release](https://github.com/hongmoxian/mlip-md-accel/tree/paper-md-v1) provides the optimized MD implementations. The [liquid Cu trajectory archive](https://github.com/hongmoxian/mlip-md-accel/tree/21d7d87b7d253cbd9a2828af800115a7161b72a6) provides the unwrapped coordinates and original metadata for the continuous trajectory and twelve replicas.

## Recalculate the results

From a checkout of this data branch, run the first command with Python 3.10 or later to generate the timing and numerical-validation tables as CSV files. To also calculate the diffusion coefficients from coordinates, download both tar.gz files from the trajectory archive into one directory and use the second command. Specify the directory containing the archives themselves. The final command draws the numerical figures. The coordinate analysis requires NumPy and plotting requires Matplotlib.

```bash
python analysis/reproduce.py --out results
python analysis/reproduce.py --out results --trajectories ../liquid-cu
python analysis/plot.py results
```

| Article or SI item | Measurement or implementation |
|---|---|
| Table 1, Figure 3, Tables S1/S4/S7, Figure S3 | `benchmarks/nve` and `benchmarks/npt`. The 16-step MACE NVE windows supply Table 1A. Figure 3 also uses the 8-step windows. Table 1B uses fully flexible MTK. |
| Figure 2 and Section S2 | `controls/mace-kernels.csv` gives individual windows for the six plotted series and the additional folded-map result quoted in the text. `controls/mace-operation-count.json` supplies the dimensions and edge count. |
| Table S2 | `controls/first-layer-holdouts.csv` gives six paired windows for each of four Au/water configurations. The code release's interface generator uses seeds 211, 307, 401 and 503, in table order. |
| Table S3A and the same-thread comparison in Section S2.3 | `controls/xl-ase-*.json` and `controls/angular-reuse.csv`. Table S3B uses the 16-step MACE NVE records from Table 1A. |
| Section S3, Section S6 | `controls/mace-derivatives.json` gives finite differences and `controls/neighbor-buffer.csv` gives paired buffer timings and rebuild counts. |
| Figure 4b | `liquid/ten-ps.json` gives measured elapsed seconds for 5,000 steps from the same equilibrated state. |
| Figure 4a, Table S6 and Section S5 | The two trajectory archives supply coordinates, elapsed production times, checks on 78 frames and the separate NVE energy-span record. The experimental series in `liquid/experiment.csv` is from [Meyer, Phys. Rev. B 81, 012102](https://doi.org/10.1103/PhysRevB.81.012102). Diffusion coefficients are in units of 10⁻⁹ m²/s. |
| Figures 1/S2, Table S5, Figure S1 | The message diagrams and Table S5 describe the software operations. The two benchmark structures underlying Figure S1 are in `inputs/`. |

Complete-step speedup is the ratio of the official median step time to the optimized median. Each sample is the average over one window on a Tesla V100. MACE used FP64 and the other models used FP32 network operations. The timing records retain the measured windows for the reported comparisons. A source-record digest identifies each parent record when fields have been selected. The reconstruction reads `O` and `124` for SevenNet and `O` and `24J` for DPA4.

### Initial states

`inputs/au-water.extxyz` is the 192-atom interface for Table 1 in both ensembles. `inputs/cu.extxyz` is the original eight-frame Cu file. Fixed-cell runs start at the last frame, and fully flexible runs at the first. The archived NPT Cu job hash identifies the original single-frame export of that first frame. Both representations have identical species, lattice, positions and momenta. `inputs/au-water-kernels.extxyz` is the separate Au/water configuration for Figure 2. Positions are in Å and momenta use ASE units.
