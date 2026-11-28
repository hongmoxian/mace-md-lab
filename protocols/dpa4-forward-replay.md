# DPA4 forward and reverse replay

Run from the dataset root in the corresponding model environment.

```bash
python scripts/profile_dpa4_stages.py --model "$checkpoint" --structure "$fixture" --output stages.json
python scripts/benchmark_dpa4_forward.py --model "$checkpoint" --structure "$fixture" --routes stock local front joint stockgraph --repeats 5 --steps 8 --output primary.json
python scripts/benchmark_dpa4_forward.py --model "$checkpoint" --structure "$fixture" --routes stockgraph joint front local stock --repeats 5 --steps 18 --output confirm.json
python scripts/benchmark_dpa4_forward.py --model "$checkpoint" --structure "$fixture" --bucket-policy aligned --routes stock local front joint stockgraph --repeats 5 --steps 8 --output aligned-control.json
```
