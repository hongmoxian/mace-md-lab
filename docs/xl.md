# Run fixed-cell MACE with XL on a V100

Use the MACE CUDA environment described in the README, a CUDA toolkit with SM70 support, and the MACE-MP-0 Small checkpoint. Run the following commands from the software checkout to prepare artifacts for the tested model and GPU. The export contains 8,192 radial spline knots. Set `checkpoint` to the original model file.

```bash
python -m pip install symmetrix-xl==0.2.0 symmetrix-xl-cuda12-sm70==0.2.0
symmetrix_extract_mace --model "$checkpoint" --chemical-symbols Cu Au O H \
  --num-spline-points 8192 --output compact.json
for stage in m0 m1 r0; do
  python -m mace_md_lab.xl_product --symmetrix-json compact.json \
    --artifact-dir xl-kernels --stage "$stage"
done
python -m mace_md_lab.xl_r0_algorithm --symmetrix-json compact.json \
  --artifact-dir xl-kernels --variants tilegrad
python -m mace_md_lab.xl_r1_algorithm --compact compact.json \
  --directory xl-kernels --variants edgewarp8
export SYMMETRIX_JIT_CACHE="$(mktemp -d /tmp/mlip-xl-XXXXXXXX)"
conservative-md --framework mace --model compact.json --xl-artifacts xl-kernels \
  --structure initial.extxyz --ensemble nve --dt-fs 0.5 --steps 8 --output xl.extxyz
```

The driver uses the Kokkos neighbor builder, XL's compact radial representation, and the adapted message kernels. Both compiled kernel families must match the compact export. The benchmark uses the upstream M0 operator explicitly for pure Cu. Table S3A times the kernels with the ASE integrator; Table S3B times the combined fixed-cell driver. The [benchmark dataset](https://github.com/hongmoxian/mlip-md-accel/tree/paper-data-v1) identifies the measurements used for each comparison.
