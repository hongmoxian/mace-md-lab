"""Time a complete native LAMMPS NVE window on one GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "paper" / "benchmarks" / "lammps" / "inputs"
# Input file, LAMMPS type order, atom count, warmup and measured steps.
CASES = {
    "cu": (ROOT / "examples/cu.data", "Cu", 108, 5, 24),
    "au-water": (DATA / "au-water.data", "Au O H", 192, 5, 48),
    "water648": (DATA / "water648.data", "O H", 648, 16, 64),
    "water5184": (DATA / "water5184.data", "O H", 5184, 16, 64),
    "sto625": (DATA / "sto625.data", "Sr Ti O", 625, 16, 64),
    "sto5000": (DATA / "sto5000.data", "Sr Ti O", 5000, 16, 64),
}


def modules_for(directory, model, route, cu):
    modified = route in "BC"
    modules = {"R0": "r0-tilegrad" if modified else "r0-upstream",
               "R1": "r1-edgewarp8" if modified else "r1-upstream", "M1": "m1-upstream"}
    if cu:
        modules["M0"] = "m0-upstream"
    model_hash = hashlib.sha256(model.read_bytes()).hexdigest()
    paths = {}
    for stage, name in modules.items():
        path = directory / (name + ".cubin")
        meta = json.loads(path.with_suffix(".json").read_text())
        if (meta["compact_sha256"] != model_hash or
                meta["cubin_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
            raise ValueError(f"{name} does not match its manifest and compact export")
        paths[stage] = path
    return paths


def input_text(case, model, paths):
    data, symbols, _, warmup, steps = CASES[case]
    options = [f'jit_device_artifact "{paths["R1"]}" jit_device_blocks_per_compute_unit 8',
               f'jit_r0_device_artifact "{paths["R0"]}" jit_r0_device_blocks_per_compute_unit 4 jit_r0_device_schedule receiver-edge16',
               f'paper_speed_m1 "{paths["M1"]}"']
    if "M0" in paths:
        options.append(f'jit_m0_device_artifact "{paths["M0"]}" jit_m0_device_blocks_per_compute_unit 2 jit_m0_device_schedule chunk32')
    return f"""units metal
atom_style atomic
atom_modify map array
boundary p p p
newton on
read_data "{data}"
pair_style symmetrix/mace/kk no_domain_decomposition streamed_edges direct profile speed {' '.join(options)}
pair_coeff * * "{model}" {symbols}
neighbor 1.0 bin
neigh_modify every 1 delay 0 check yes
timestep 0.0005
fix integrate all nve/kk
compute cfg all pressure NULL pair
thermo_style custom step atoms pe c_cfg[1] c_cfg[2] c_cfg[3] c_cfg[4] c_cfg[5] c_cfg[6]
thermo_modify norm no format float %.17g
variable ep equal pe
fix sample all ave/time 1 1 1 v_ep c_cfg[1] c_cfg[2] c_cfg[3] c_cfg[4] c_cfg[5] c_cfg[6]
thermo 1000000
run {warmup} post no
run {steps} pre no post yes
clear
"""


def measure(lmp, model, directory, case, route):
    _, _, atoms, _, steps = CASES[case]
    flat = route in "CD"
    paths = modules_for(directory, model, route, case == "cu")
    env = dict(os.environ, OMP_NUM_THREADS="1", MLIP_LMP_FLAT_EDGE_REFRESH=str(int(flat)))
    with tempfile.TemporaryDirectory() as work:
        script = Path(work) / "in.md"
        script.write_text(input_text(case, model, paths))
        result = subprocess.run([lmp, "-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos",
                                 "neigh", "half", "newton", "on", "-in", str(script),
                                 "-log", "none"], cwd=work, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = result.stdout
    if result.returncode:
        raise RuntimeError(log[-4000:])
    plan = re.search(r"^MLIP_PAPER_SPEED (.+)$", log, re.M)
    flags = dict(item.split("=", 1) for item in plan[1].split()) if plan else {}
    expected = dict(plan="mh0-direct-speed", R0="generated", R0loader="device_module",
                    harmonic="y-only-direct-v1", R1f="1", R1r="1", M1f="1", M1r="1")
    if any(flags.get(k) != v for k, v in expected.items()) or int(flags.get("R0launch", 0)) < 1:
        raise ValueError("LAMMPS did not activate the requested XL kernels")
    names = re.search(r"^MLIP_PAPER_MODULES (.+)$", log, re.M)
    wanted = " ".join(f"{k}={paths.get(k, '(automatic)')}" for k in ("R0", "R1", "M1", "M0"))
    if not names or names[1].strip() != wanted:
        raise ValueError("loaded modules differ from the requested route")
    refresh = re.findall(r"MLIP flat-edge geometry total: (\d+) builds, (\d+) coordinate refreshes", log)
    if (flat and (not refresh or min(map(int, refresh[-1])) < 1)) or (not flat and refresh):
        raise ValueError("unexpected edge refresh counters")
    loops = re.findall(r"Loop time of ([\deE.+-]+) on (\d+) procs for (\d+) steps with (\d+) atoms", log)
    if not loops or tuple(map(int, loops[-1][1:])) != (1, steps, atoms):
        raise ValueError("timing window does not match the requested system")
    builds = int(re.findall(r"Neighbor list builds\s*=\s*(\d+)", log)[-1])
    return {"ms_per_step": 1000 * float(loops[-1][0]) / steps, "neighbor_rebuilds": builds}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lmp", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--modules", type=Path, required=True)
    p.add_argument("--case", choices=CASES, default="cu")
    p.add_argument("--route", choices=("A", "B", "C", "matched"), default="C")
    args = p.parse_args()
    orders = [args.route]
    if args.route == "matched":
        orders = (["ABCD", "BCDA", "CDAB", "DABC", "DCBA", "ADCB", "BADC", "CBAD"]
                  if args.case in ("cu", "au-water") else
                  ["ABC", "CBA", "BCA", "ACB", "CAB", "BAC", "ABC", "CBA"])
    for window, order in enumerate(orders, start=1):
        for route in order:
            timing = measure(args.lmp.resolve(), args.model.resolve(), args.modules.resolve(), args.case, route)
            print(json.dumps(dict(case=args.case, window=window, route=route, **timing)), flush=True)


if __name__ == "__main__":
    main()
