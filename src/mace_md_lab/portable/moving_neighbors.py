"""Buffered directed periodic edges for a changing, fully periodic cell."""

import numpy as np
from ..cell_topology import PeriodicCell, VerletTopology


class MovingNeighbors:
    def __init__(self, atoms, cutoff, skin, build):
        self.atoms = atoms.copy()
        self.cutoff = cutoff
        self.skin = skin
        self.build = build
        self.topology = None
        self.builds = 0

    def edges(self, positions, matrix):
        cell = PeriodicCell(matrix)
        if self.topology is None or not self.topology.covers(
            positions, cell, self.cutoff, self.skin
        ):
            self.atoms.set_cell(matrix)
            self.atoms.positions[:] = positions
            index, shifts = self.build(self.atoms, self.cutoff + self.skin)
            self.index = np.asarray(index)
            self.shifts = np.asarray(shifts)
            self.topology = VerletTopology(positions, cell)
            self.builds += 1
        displacement = positions[self.index[1]] - positions[self.index[0]]
        displacement += self.shifts @ cell.matrix
        return self.index, displacement, cell.volume
