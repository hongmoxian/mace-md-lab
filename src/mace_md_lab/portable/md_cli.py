"""Run complete MD steps and save the last state with its energy, forces and stress."""

import argparse
from pathlib import Path
import math

from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

from .periodic import periodic_md, variable_cell_calculator
from .qualified_models import CHECKPOINTS


def finish_nve(atoms, trajectory, steps):
    trajectory.advance(steps)
    atoms.positions = trajectory.positions
    atoms.set_momenta(trajectory.momenta)
    atoms.calc = SinglePointCalculator(
        atoms,
        energy=trajectory.energy,
        forces=trajectory.forces,
        stress=trajectory.stress,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", choices=tuple(CHECKPOINTS), required=True)
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="original checkpoint, or the compact JSON for --xl-artifacts",
    )
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=0, help="input frame index")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dt-fs", type=float, default=0.5)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--ensemble", choices=("nve", "npt"), default="nve")
    parser.add_argument(
        "--xl-artifacts",
        type=Path,
        help="compiled SM70 artifacts for fixed-cell MACE with XL",
    )
    parser.add_argument("--temperature-K", type=float, default=300.0)
    parser.add_argument("--pressure-GPa", type=float, default=0.0001)
    args = parser.parse_args()
    if args.steps <= 0 or not math.isfinite(args.dt_fs) or args.dt_fs <= 0:
        parser.error("steps and time step must be positive")
    if args.output.resolve() in (args.model.resolve(), args.structure.resolve()):
        parser.error("provide a separate output file")
    if args.xl_artifacts and (args.ensemble != "nve" or args.framework != "mace"):
        parser.error("XL requires MACE in fixed-cell NVE")
    atoms = read(args.structure, index=args.frame)
    if args.xl_artifacts:
        from .xl_md import cli_backend, prepare

        with cli_backend():
            finish_nve(
                atoms,
                prepare(atoms, args.model, args.xl_artifacts, args.dt_fs),
                args.steps,
            )
    elif args.ensemble == "nve":
        with periodic_md(args.framework, args.model, atoms, args.dt_fs) as trajectory:
            finish_nve(atoms, trajectory, args.steps)
    else:
        from ase import units
        from ase.md.nose_hoover_chain import MTKNPT

        if (
            not math.isfinite(args.temperature_K)
            or args.temperature_K <= 0
            or not math.isfinite(args.pressure_GPa)
        ):
            parser.error("NPT requires positive temperature and finite pressure")
        with variable_cell_calculator(args.framework, args.model, atoms) as calc:
            atoms.calc = calc
            dynamics = MTKNPT(
                atoms,
                timestep=args.dt_fs * units.fs,
                temperature_K=args.temperature_K,
                pressure_au=args.pressure_GPa * units.GPa,
                tdamp=50 * units.fs,
                pdamp=500 * units.fs,
            )
            dynamics.run(args.steps)
            atoms.calc = SinglePointCalculator(
                atoms,
                energy=atoms.get_potential_energy(),
                forces=atoms.get_forces(),
                stress=atoms.get_stress(),
            )
    write(args.output, atoms, format="extxyz")


if __name__ == "__main__":
    main()
