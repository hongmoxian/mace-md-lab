# Candidate replay

Run from the dataset root in the corresponding model environment.

```bash
PYTHONPATH=src python scripts/benchmark_grouped_md.py \
  --model checkpoints/mace-mp-0-small.model \
  --structure fixtures-interface/au-water.extxyz \
  --variants sched schedtangent --outputs edgeefs --resident-skins 0.15 \
  --macro-extension 1.0 --dt-fs 0.5 --temperature 300 --seed 17 \
  --warmup 5 --steps 32 --repeats 5 --host-observables \
  --check-candidate-edges --output runs/compare-exact-radials.json
```

```bash
PYTHONPATH=src python scripts/check_candidate_boundaries.py \
  --model checkpoints/mace-mp-0-small.model \
  --structure fixtures-interface/au-water.extxyz \
  --output runs/candidate-boundaries.json
```

```bash
PYTHONPATH=src python scripts/check_interaction_derivatives.py \
  --model checkpoints/mace-mp-0-small.model \
  --structure fixtures-interface/au-water.extxyz \
  --modes tangentedge --output runs/packed-radial-fd.json
```

```bash
PYTHONPATH=src python scripts/profile_candidate_cuda.py \
  --model checkpoints/mace-mp-0-small.model --structure fixtures-interface/au-water.extxyz \
  --warmup 5 --steps 10 --trials 3 --output runs/candidate-cuda-interface.json
```
