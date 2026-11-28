# Dpa4 message reverse

Run from the dataset root in the corresponding model environment.

```bash
python scripts/profile_dpa4_reverse.py --model "$checkpoint" --structure "$fixture" --output profile.json
python scripts/profile_dpa4_reverse.py --model "$checkpoint" --structure "$fixture" --variant local --output profile-local.json
python scripts/benchmark_dpa4_reverse.py --model "$checkpoint" --structure "$fixture" --routes stock transport local --repeats 6 --steps 6 --check-vjp local --output comparison.json
python scripts/benchmark_dpa4_reverse.py --model "$checkpoint" --structure "$fixture" --routes local stock --repeats 8 --steps 8 --check-vjp local --output confirmation.json
python scripts/benchmark_dpa4_reverse.py --model "$checkpoint" --structure "$fixture" --routes stock reverse transport --repeats 6 --steps 6 --check-vjp reverse --output backward-control.json
```
