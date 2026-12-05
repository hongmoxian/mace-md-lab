# Native MACE molecular dynamics with LAMMPS and Symmetrix-XL

Run the same pretrained MACE-MP-0 Small potential with three matched GPU configurations. LAMMPS integrates positions and velocities and builds the neighbor list. XL evaluates radial values and slopes from the same 8,192-knot splines in all three configurations.

| Route | Message kernels | Edge vectors and lengths |
|---|---|---|
| A | Upstream XL R0, R1 and M1, explicitly selected | XL pair style |
| B | Modified R0 forward and reverse (`tilegrad`), modified R1 reverse (`edgewarp8`), upstream M1 | XL pair style |
| C | Same as B | Cache both atom indices for each edge when the topology changes. Between rebuilds, update one edge per GPU work item from the current coordinates. |

The paired timings use one GPU, one rank, FP64 and fully periodic orthogonal cells. The R0/R1 code generators are in [the Python package](../src/mace_md_lab/). The [pair-style patches](patches/) select the generated kernels and implement route C. Ghost indices distinguish periodic images. Native NVE uses `nve/kk`.

## Build the pair style

From the root of this repository on Linux, use a CUDA 12.9 toolkit, a supported host C++ compiler, CMake, BLAS and the upstream build dependencies. The benchmarks used CUDA 12.9.2 on V100 (`sm70`) and 12.9.1 on RTX 5090 (`sm120`). Set `CUDA_HOME` or `OPENBLAS_ROOT` if these libraries are outside the system search path.

```bash
mkdir -p build-native
git clone --branch v0.2.0 --recurse-submodules https://github.com/bonan-group/symmetrix-xl.git build-native/xl
git clone --branch stable_30Sep2026_update1 --depth 1 https://github.com/lammps/lammps.git build-native/lammps
patch_dir="$PWD/lammps/patches"
git -C build-native/xl apply "$patch_dir/paper-speed.patch"
git -C build-native/xl apply "$patch_dir/flat-edge-geometry.patch"
bash lammps/build.sh build-native/xl build-native/lammps build-native/sm70 sm70
```

The build script checks the source revisions and patched files. For RTX 5090, use `build-native/sm120 sm120` as the last two arguments. The patches extend the upstream [GPLv2 pair style](https://github.com/bonan-group/symmetrix-xl/tree/95b1f33aaa7c8c918723ca475033ddd41939adef/pair_symmetrix); its license and notices accompany the upstream checkout.

## Run the 108-atom Cu example

Install the Python package and the XL 0.2.0 exporter in the MACE environment. Set `checkpoint` to the [MACE-MP-0 Small checkpoint](../docs/checkpoints.md). The example reads positions and velocities from [cu.data](examples/cu.data). It reports complete-step time in milliseconds and the neighbor-list rebuild count.

```bash
python -m pip install -e '.[mace]' 'symmetrix-xl==0.2.0'
symmetrix_extract_mace --model "$checkpoint" --chemical-symbols Cu Au O H \
  --num-spline-points 8192 --output build-native/compact.json
python lammps/prepare.py --model build-native/compact.json --out build-native/modules70 --arch 70 --with-m0
python lammps/run.py --lmp build-native/sm70/install/bin/lmp --model build-native/compact.json \
  --modules build-native/modules70 --case cu --route C
```

For RTX 5090 build the modules with `--arch 120` into a separate directory. Cu uses the same generated upstream M0 in all routes. Au/water, liquid water and SrTiO₃ use automatic M0. For SrTiO₃ export `--chemical-symbols Sr Ti O` and prepare its modules in a new directory. Use `--route matched` to run all eight timing windows from the supplied start state; each line of output records the window, route, elapsed time per step and rebuild count.
