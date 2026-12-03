"""MACE-MP-0 Small energy, force and stress evaluator for a fully flexible cell."""

from types import SimpleNamespace

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress
from mace_md_lab.candidate_replay import CandidateRunner, explicit_cutoff
from mace_md_lab.cell_topology import PeriodicCell, VerletTopology
from mace_md_lab.edge_virial import install_edge_virial
from mace_md_lab.exact_packed_radial import install_exact_packed_radials
from mace_md_lab.grouped_first import install_grouped_first
from mace_md_lab.grouped_second import install_second_interaction
from mace_md_lab.transforms import optimized_model


class MovingRunner(CandidateRunner):
    def _action(self, positions):
        return 2 if self.rebuild_now else 0

    def update_geometry(self, atoms):
        cell = PeriodicCell(atoms.cell.array)
        topology = getattr(self, "topology", None)
        self.rebuild_now = topology is None or not topology.covers(
            atoms.positions, cell, self.cutoff, self.micro_skin
        )
        self._cell = cell.matrix
        self._static["cell"].copy_(
            self._state_tensor(cell.matrix).reshape_as(self._static["cell"])
        )
        if self.rebuild_now:
            self.topology = VerletTopology(atoms.positions, cell)
            length = np.linalg.norm(cell.matrix[0])
            multiple = int(np.ceil(2 * (self.cutoff + self.micro_skin) / length)) + 1
            self._padding_unit[0] = multiple
            self._padding_shift.copy_(self._state_tensor(multiple * cell.matrix[0]))

    @torch.no_grad()
    def prepare(self, positions=None):
        batch = super().prepare(positions)
        # Integer images and every padded self-edge follow the instantaneous lattice.
        shifts = batch["unit_shifts"].to(batch["cell"].dtype) @ batch["cell"].reshape(
            3, 3
        )
        batch["shifts"].copy_(shifts)
        return batch


class MovingCalculator(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, atoms, model_calc, layout, stress):
        super().__init__()
        self.runner = MovingRunner(atoms, model_calc, 0.30, layout, True, 0.01)
        self.stress = stress

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.runner.update_geometry(atoms)
        energy, force = self.runner.evaluate(atoms.positions)
        packed = (
            torch.cat(
                (energy.reshape(1), force.reshape(-1), self.stress["tensor"].reshape(9))
            )
            .cpu()
            .numpy()
        )
        self.results = dict(
            energy=float(packed[0]),
            forces=packed[1:-9].reshape(-1, 3).copy(),
            stress=full_3x3_to_voigt_6_stress(packed[-9:].reshape(3, 3)).copy(),
        )


def setup(initial, calc, stack):
    model = calc.models[0]
    model.eval().requires_grad_(False)
    layout, stress = SimpleNamespace(), {}
    stack.enter_context(optimized_model(model, "both", initial.numbers))
    stack.enter_context(install_exact_packed_radials(model, tangent=True))
    stack.enter_context(explicit_cutoff(model, calc.r_max))
    stack.enter_context(
        install_grouped_first(model, initial.numbers, fold_linear=True, layout=layout)
    )
    stack.enter_context(install_second_interaction(model, layout=layout))
    stack.enter_context(install_edge_virial(model, None, stress))
    return MovingCalculator(initial, calc, layout, stress)
