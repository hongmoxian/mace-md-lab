# SevenNet message derivatives

Run from the dataset root in the corresponding model environment.

```bash
python scripts/profile_sevennet_reverse.py --model "$sevennet_checkpoint" --structure "$fixture" --output profile.json
python scripts/profile_sevennet_reverse.py --model "$sevennet_checkpoint" --structure "$fixture" --adjoint --output profile-optimized.json
python scripts/benchmark_sevennet_reverse.py --model "$sevennet_checkpoint" --structure "$fixture" --output paired.json
```
