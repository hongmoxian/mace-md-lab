"""ASE bridge for an E/F/stress evaluator that consumes positions and cell together."""

import numpy as np
from ase.calculators.calculator import Calculator, all_changes


class MovingCalculator(Calculator):
    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, initial, evaluate):
        super().__init__()
        self.numbers = initial.numbers.copy()
        self.evaluate = evaluate

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        frame = self.atoms
        if not frame.pbc.all() or not np.array_equal(frame.numbers, self.numbers):
            raise ValueError(
                "the prepared evaluator requires fixed species order and full periodicity"
            )
        energy, forces, stress = self.evaluate(frame.positions, frame.cell.array)
        self.results = dict(
            energy=energy, free_energy=energy, forces=forces, stress=stress
        )
