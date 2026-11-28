# Native r0

Run from the dataset root in the corresponding model environment.

```bash
python -m mace_md_lab.xl_r0_algorithm --symmetrix-json runs/compact-small.json \
    --artifact-dir runs/r0-algorithm --variants tilegrad
cat > runs/channel-first.json <<'JSON'
{"tilegrad":{"r0":"upstream","install":[{"module":"mace_md_lab.xl_r0_algorithm","config":{"directory":"runs/r0-algorithm","variant":"tilegrad"}}]}}
JSON
python scripts/benchmark_xl_algorithms.py --model checkpoints/mace-mp-0-small.model \
    --symmetrix-json runs/compact-small.json --product-dir runs/xl-compiled \
    --structure fixtures-interface/au-water.extxyz --routes-json runs/channel-first.json \
    --steps 24 --warmup 5 --repeats 4 --trace --output runs/channel-first-au.json
```

```bash
python -m mace_md_lab.xl_r0_algorithm --symmetrix-json runs/compact-small.json \
    --artifact-dir runs/r0-algorithm --variants staged stagedgrad endpoints
python scripts/benchmark_xl_r0_sensitivity.py --model checkpoints/mace-mp-0-small.model \
    --symmetrix-json runs/compact-small.json --structure fixtures-interface/au-water.extxyz \
    --r0-algorithm-dir runs/r0-algorithm --product-dir runs/xl-compiled --steps 24 --warmup 5 \
    --repeats 4 --kernel-launch-policy static --routes arrays_upstream_r0 arrays_factored_r0 \
    arrays_staged arrays_stagedgrad arrays_endpoints --output runs/r0-staged-development.json
```

```bash
python -m mace_md_lab.xl_r0_algorithm --symmetrix-json runs/compact-small.json \
    --artifact-dir runs/r0-algorithm --variants tilegrad tangentproj ambientwarp lowerproj
python - <<'PY'
import json
from pathlib import Path

routes = {}
for name in ("tilegrad", "tangentproj", "ambientwarp", "lowerproj"):
    config = {"directory": "runs/r0-algorithm", "variant": name}
    routes[name] = {"r0": "upstream", "install": [{"module": "mace_md_lab.xl_r0_algorithm",
                                                   "config": config}]}
Path("runs/r0-proj-dev.json").write_text(json.dumps(routes, indent=2))
PY
python scripts/benchmark_xl_algorithms.py --model checkpoints/mace-mp-0-small.model \
    --symmetrix-json runs/compact-small.json --product-dir runs/xl-compiled \
    --structure fixtures-interface/au-water.extxyz --routes-json runs/r0-proj-dev.json \
    --steps 24 --warmup 5 --repeats 6 --trace --harmonic-storage y-only-direct-v1 \
    --output runs/r0-projection-development.json
```
