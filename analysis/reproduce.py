"""Recompute manuscript tables and quantitative plot data from the measured windows."""

import argparse
import csv
import io
import json
import tarfile
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("mace", "sevennet", "dpa4")
SYSTEMS = ("au", "cu")


def read_json(name):
    return json.loads((ROOT / name).read_text())


def read_csv(name):
    with (ROOT / name).open() as stream:
        return list(csv.DictReader(stream))


def group(rows, key):
    return groupby(sorted(rows, key=lambda r: r[key]), key=lambda r: r[key])


def save_csv(output, name, rows):
    with (output / (name + ".csv")).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def errors(values):
    return dict(zip(("energy_eV_atom", "force_eV_A", "stress_eV_A3"), values))


def load_run(model, system, ensemble, steps=16):
    name = f"{model}-{system}"
    if model == "mace" and ensemble == "nve":
        name += f"-{steps}"
    data = read_json(f"benchmarks/{ensemble}/{name}.json")
    if model == "mace":
        baseline, selected = "official", "independent"
        if ensemble == "nve":
            windows = data["trials"]
            error = data["max_abs_efs"][selected]
            frames = data["common_frames"]
        else:
            windows = data["windows"]
            error = list(map(max, zip(*(f["errors"] for f in data["frames"]))))
            frames = len(data["frames"])
    else:
        baseline = "O"
        selected = {"sevennet": "124", "dpa4": "24J"}[model]
        windows = data["windows"]
        if ensemble == "nve":
            error = data["errors"][selected]
            frames = data["common_frames"]
        else:
            check = data["checks"][selected]
            error = list(map(max, zip(*check["frame_abs_efs"])))
            frames = check["common_frames"]
    original = median(w[baseline] for w in windows)
    optimized = median(w[selected] for w in windows)
    ratios = [w[baseline] / w[selected] for w in windows]
    return (
        dict(
            model=model,
            system=system,
            ensemble=ensemble,
            official_ms=original,
            optimized_ms=optimized,
            speedup=original / optimized,
        ),
        dict(frames=frames, **errors(error)),
        (min(ratios), max(ratios)),
        data,
    )


def complete_steps(out):
    times, fixed_checks, flex_checks, fixed_mace, flexible_frames, protocol = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for ensemble in ("nve", "npt"):
        for model in MODELS:
            for system in SYSTEMS:
                timing, check, span, data = load_run(model, system, ensemble)
                times.append(timing)
                ident = dict(model=model, system=system)
                windows = data["trials"] if "trials" in data else data["windows"]
                protocol.append(
                    dict(
                        **ident,
                        ensemble=ensemble,
                        warmup=data["warmup"],
                        windows=len(windows),
                        steps=data["steps"],
                    )
                )
                if ensemble == "nve":
                    fixed_checks.append(dict(**ident, **check))
                else:
                    flex_checks.append(
                        dict(**ident, min_speedup=span[0], max_speedup=span[1], **check)
                    )
                    if model == "mace":
                        for f in data["frames"]:
                            flexible_frames.append(
                                dict(
                                    system=system, step=f["step"], **errors(f["errors"])
                                )
                            )
    for system in SYSTEMS:
        for n in (8, 16):
            timing, check, _, _ = load_run("mace", system, "nve", n)
            fixed_mace.append(dict(steps=n, **timing, **check))
    save_csv(out, "Table-1", times)
    for panel, rows in group(read_csv("controls/mace-kernels.csv"), "panel"):
        rows = list(rows)
        row = rows[0]
        protocol.append(
            dict(
                model=f"MACE Figure {panel}",
                system="au",
                ensemble="nve",
                warmup=int(row["warmup"]),
                windows=len({r["window"] for r in rows}),
                steps=int(row["steps"]),
            )
        )
    liquid = read_json("liquid/ten-ps.json")
    protocol.append(
        dict(
            model="MACE liquid",
            system="cu",
            ensemble="nvt",
            warmup=liquid["warmup"],
            windows=1,
            steps=liquid["steps"],
        )
    )
    save_csv(out, "Table-S1-benchmarks", protocol)
    save_csv(out, "Table-S4", fixed_checks)
    save_csv(out, "Table-S7", flex_checks)
    save_csv(out, "Figure-3", fixed_mace)
    save_csv(out, "Figure-S3-frames", flexible_frames)
    flex_windows = []
    for system in SYSTEMS:
        for i, win in enumerate(
            read_json(f"benchmarks/npt/mace-{system}.json")["windows"], 1
        ):
            flex_windows.append(
                dict(
                    system=system,
                    window=i,
                    official_ms=win["official"],
                    optimized_ms=win["independent"],
                    rebuilds=win["rebuilds"],
                )
            )
    save_csv(out, "Figure-S3-windows", flex_windows)


def controls(out):
    kernels = []
    for k, rows in group(read_csv("controls/mace-kernels.csv"), "variant_key"):
        rows = list(rows)
        kernels.append(
            dict(
                panel=rows[0]["panel"],
                variant=k,
                plotted=rows[0]["plotted"],
                median_ms=median(float(r["ms_per_step"]) for r in rows),
            )
        )
    bases = {
        r["panel"]: r["median_ms"]
        for r in kernels
        if r["variant"] in ("base_efs", "sched_edgeefs_skin0.15")
    }
    for r in kernels:
        r["saved_pct"] = 100 * (1 - r["median_ms"] / bases[r["panel"]])
    save_csv(out, "Figure-2", kernels)
    holdouts = []
    for seed, rows in group(read_csv("controls/first-layer-holdouts.csv"), "seed"):
        t = {
            route: median(float(r["ms_per_step"]) for r in part)
            for route, part in group(rows, "route")
        }
        holdouts.append(
            dict(
                seed=seed,
                edge_ms=t["edge"],
                group_ms=t["group"],
                extra_pct=100 * (t["group"] / t["edge"] - 1),
            )
        )
    save_csv(out, "Table-S2", holdouts)
    xl = []
    for system in SYSTEMS:
        fixed = read_json(f"controls/xl-ase-{system}.json")["rows"]
        base, three = (median(r[k]["ms"] for r in fixed) for k in ("xl", "three"))
        paired = load_run("mace", system, "nve")[3]["trials"]
        orig, tuned, combined = (
            median(r[k] for r in paired) for k in ("official", "xl", "xl_plus")
        )
        xl.append(
            dict(
                system=system,
                ase_xl_ms=base,
                ase_three_ms=three,
                saved_pct=100 * (1 - three / base),
                official_ms=orig,
                tuned_ms=tuned,
                combined_ms=combined,
                vs_official=orig / combined,
                vs_tuned=tuned / combined,
            )
        )
    save_csv(out, "Table-S3", xl)
    counts = read_json("controls/mace-operation-count.json")
    ne, k, c = (
        counts[key] for key in ("directed_edges", "radial_features", "channels")
    )
    groups = counts["atoms"] * len(counts["elements"])
    h, l = sum(counts["angular_widths"]), len(counts["angular_widths"])
    save_csv(
        out,
        "S2-operation-count",
        [
            dict(
                edges=ne,
                allocated_groups=groups,
                edges_per_group=ne / groups,
                crossover=h * c / (l * c - h),
                grouped_MAC=ne * k * h + groups * k * h * c,
                edge_MAC=ne * k * l * c,
            )
        ],
    )
    savings = []
    for seed, rows in group(read_csv("controls/angular-reuse.csv"), "geometry"):
        savings.append(
            dict(
                seed=seed,
                median_paired_saving_pct=median(
                    100 * (1 - float(r["shared_ms"]) / float(r["independent_ms"]))
                    for r in rows
                ),
            )
        )
    save_csv(out, "S2-angular-reuse", savings)
    fd = read_json("controls/mace-derivatives.json")
    save_csv(
        out,
        "S3-finite-differences",
        [
            dict(
                max_force_residual_eV_A=max(
                    d["absolute_error_eV_A"]["0.0001"] for d in fd["force_differences"]
                ),
                max_stress_residual_eV_A3=max(
                    d["1e-05"] for d in fd["strain_difference_errors_eV_A3"].values()
                ),
            )
        ],
    )
    buffer = []
    for skin, rows in group(read_csv("controls/neighbor-buffer.csv"), "buffer_A"):
        rows = list(rows)
        buffer.append(
            dict(
                buffer_A=skin,
                rebuilds=median(int(r["rebuilds"]) for r in rows),
                ms=median(float(r["time_ms_per_step"]) for r in rows),
            )
        )
    save_csv(out, "S6-neighbor-buffer", buffer)
    times = read_json("liquid/ten-ps.json")["routes"]
    save_csv(
        out,
        "Figure-4b",
        [
            dict(
                route=k,
                seconds=v["seconds"],
                speedup=times["official"]["seconds"] / v["seconds"],
            )
            for k, v in times.items()
        ],
    )


def diffusion(out, folder):
    import numpy as np
    from msd import time_origin_msd, fit_diffusion

    runs = []
    checks = []
    for file, count in [
        ("liquid-cu-continuous-1ns.tar.gz", 1),
        ("liquid-cu-independent-replicas.tar.gz", 12),
    ]:
        with tarfile.open(folder / file) as tf:
            samples = [n for n in tf.getnames() if n.endswith("/samples.npz")]
            if len(samples) != count:
                raise ValueError(f"Expected {count} trajectories in {file}")
            for name in sorted(samples):
                meta = json.load(
                    tf.extractfile(name.replace("samples.npz", "result.json"))
                )
                with np.load(io.BytesIO(tf.extractfile(name).read())) as z:
                    msd = time_origin_msd(z["xyz"])
                    t = z["t_ps"]
                    d = [
                        fit_diffusion(t, msd, lo, hi)[0]
                        for lo, hi in [(3, 15), (2, 10), (5, 20)]
                    ]
                runs.append(
                    dict(
                        T_K=meta["T"],
                        atoms=meta["N"],
                        ps=meta["ps"],
                        seed=meta["seed"],
                        D_3_15=d[0],
                        D_2_10=d[1],
                        D_5_20=d[2],
                        seconds=meta["production_s"],
                    )
                )
                check = dict(
                    seed=meta["seed"],
                    frames=meta["tested_frames"],
                    **errors(meta["max_err_EFS"]),
                )
                if meta.get("benchmark"):
                    check["NVE_span_meV_atom"] = meta["benchmark"]["nve_2ps"]["2.0"][
                        "span_meV_atom"
                    ]
                checks.append(check)
    save_csv(
        out,
        "S5-liquid-validation",
        [
            dict(
                frames=sum(r["frames"] for r in checks),
                **{k: max(r[k] for r in checks) for k in errors((0, 0, 0))},
                NVE_span_meV_atom=next(
                    r["NVE_span_meV_atom"] for r in checks if "NVE_span_meV_atom" in r
                ),
            )
        ],
    )
    save_csv(out, "Figure-4a-runs", runs)
    groups = defaultdict(list)
    for r in runs:
        groups[(r["T_K"], r["atoms"], r["ps"])].append(r["D_3_15"])
    experiment = {int(r["T_K"]): r for r in read_csv("liquid/experiment.csv")}
    save_csv(
        out,
        "Table-S6",
        [
            dict(
                T_K=t,
                atoms=n,
                ps=ps,
                replicas=len(d),
                D=mean(d),
                SD=stdev(d) if len(d) > 1 else "",
                experiment=experiment[t]["D"],
                experiment_uncertainty=experiment[t]["uncertainty"],
            )
            for (t, n, ps), d in sorted(groups.items())
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="output directory for CSV tables"
    )
    parser.add_argument(
        "--trajectories",
        type=Path,
        help="directory containing the two liquid Cu archives",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    complete_steps(args.out)
    controls(args.out)
    if args.trajectories:
        diffusion(args.out, args.trajectories)
