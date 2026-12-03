"""Plot the numerical panels from reproduce.py outputs."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main(out):
    plt.rcParams.update(
        {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}
    )
    raw = rows(Path(__file__).resolve().parents[1] / "controls/mace-kernels.csv")
    fig, panels = plt.subplots(
        1, 2, figsize=(7, 3), gridspec_kw={"width_ratios": [2, 1]}
    )
    import statistics

    for axis, panel in zip(panels, ["2a", "2b"]):
        selected = [r for r in raw if r["panel"] == panel and r["plotted"] == "yes"]
        labels = list(dict.fromkeys(r["display"] for r in selected))
        for idx, label in enumerate(labels):
            ms = [float(r["ms_per_step"]) for r in selected if r["display"] == label]
            axis.scatter(
                [idx] * len(ms), ms, s=12, facecolors="none", edgecolors="#356180"
            )
            axis.hlines(statistics.median(ms), idx - 0.2, idx + 0.2, color="black")
        axis.set_xticks(range(len(labels)), labels, rotation=32, ha="right")
        axis.set_ylabel("Complete step (ms)")
    save(fig, out / "Figure-2.pdf")
    checks = rows(out / "Figure-3.csv")
    fig, panels = plt.subplots(1, 3, figsize=(8, 2.8))
    for axis, key, label in zip(
        panels,
        ["speedup", "force_eV_A", "stress_eV_A3"],
        ["Step speedup", "Force error (eV/Å)", "Stress error (eV/Å³)"],
    ):
        for system, name in [("au", "Au/water"), ("cu", "Cu")]:
            subset = [r for r in checks if r["system"] == system]
            axis.plot(
                [int(r["steps"]) for r in subset],
                [float(r[key]) for r in subset],
                "o-",
                label=name,
            )
        axis.set(xlabel="Steps per window", ylabel=label, xticks=[8, 16])
    panels[0].legend()
    save(fig, out / "Figure-3.pdf")
    liquid = rows(out / "Table-S6.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.8, 3))
    for atoms, count, label, marker in [
        (108, 3, "108 atoms", "o"),
        (256, 3, "256 atoms", "D"),
        (108, 1, "1 ns", "+"),
    ]:
        group = [
            r
            for r in liquid
            if int(r["atoms"]) == atoms and int(r["replicas"]) == count
        ]
        left.errorbar(
            [int(r["T_K"]) for r in group],
            [float(r["D"]) for r in group],
            yerr=[float(r["SD"] or 0) for r in group],
            fmt=marker,
            label=label,
        )
    exp = rows(Path(__file__).resolve().parents[1] / "liquid/experiment.csv")
    left.errorbar(
        [int(r["T_K"]) for r in exp],
        [float(r["D"]) for r in exp],
        yerr=[float(r["uncertainty"]) for r in exp],
        fmt="s",
        label="Experiment",
    )
    left.set(xlabel="Temperature (K)", ylabel="D ($10^{-9}$ m²/s)")
    left.legend(fontsize=7)
    paths = rows(out / "Figure-4b.csv")
    right.bar(
        ["Official", "This work", "With XL"],
        [float(r["seconds"]) for r in paths],
        color="#356180",
    )
    right.set_ylabel("10 ps wall time (s)")
    save(fig, out / "Figure-4.pdf")
    frames = rows(out / "Figure-S3-frames.csv")
    windows = rows(out / "Figure-S3-windows.csv")
    fig, panels = plt.subplots(1, 3, figsize=(8, 2.8))
    for system, label, color in [
        ("au", "Au/water", "#356180"),
        ("cu", "Cu", "#944c32"),
    ]:
        for i, w in enumerate(r for r in windows if r["system"] == system):
            panels[0].plot(
                [0, 1],
                [float(w["official_ms"]), float(w["optimized_ms"])],
                color=color,
                alpha=0.7,
                label=label if i == 0 else None,
            )
        for ax, key, ylabel in zip(
            panels[1:],
            ["force_eV_A", "stress_eV_A3"],
            ["Force error (eV/Å)", "Stress error (eV/Å³)"],
        ):
            data = [r for r in frames if r["system"] == system]
            ax.plot(
                [int(r["step"]) for r in data],
                [float(r[key]) for r in data],
                color=color,
            )
            ax.set(xlabel="NPT step", ylabel=ylabel)
    panels[0].set(
        xticks=[0, 1],
        xticklabels=["Official", "This work"],
        ylabel="Complete step (ms)",
    )
    panels[0].legend(fontsize=7)
    save(fig, out / "Figure-S3.pdf")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "directory", type=Path, help="CSV output from reproduce.py --trajectories"
    )
    main(p.parse_args().directory)
