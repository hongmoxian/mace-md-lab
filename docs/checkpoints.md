# Model checkpoints
| Model | Checkpoint source | Package used in the benchmarks |
|---|---|---|
| MACE-MP-0 Small | [December 2023 L0, 128 channels, epoch 249](https://github.com/ACEsuit/mace-foundations/releases/download/mace_mp_0/2023-12-10-mace-128-L0_energy_epoch-249.model) | mace-torch 0.3.16 |
| SevenNet-0 | [11 July 2024 checkpoint](https://github.com/MDIL-SNU/SevenNet/tree/main/sevenn/pretrained_potentials/SevenNet_0__11Jul2024) | sevenn 0.13.0, e3nn backend |
| DPA4-Mini-OMat24 | [DPA4-OMat24, Mini, v20260805](https://huggingface.co/deepmodelingcommunity/DPA4-OMat24) | deepmd-kit 3.2.0, PyTorch backend |

The independent MACE path evaluates the source networks in FP64. Use the upstream weight files with the corresponding adapter. The file identifiers used by the periodic driver are recorded in `src/mace_md_lab/portable/qualified_models.py`.
