"""A sufficient Verlet-list coverage test for fully periodic row-vector cells."""

import numpy as np


class PeriodicCell:
    def __init__(self, matrix):
        self.matrix = np.array(matrix, dtype=float, order="C", copy=True)
        if self.matrix.shape != (3, 3) or not np.isfinite(self.matrix).all():
            raise ValueError("expected a finite 3x3 cell")
        self.volume = abs(float(np.linalg.det(self.matrix)))
        if not np.isfinite(self.volume) or self.volume == 0:
            raise ValueError("expected a nonsingular periodic cell")
        self.inverse = np.ascontiguousarray(np.linalg.inv(self.matrix))
        self.half_height = 0.5 / np.linalg.norm(self.inverse, axis=0).max()


class VerletTopology:
    """Reference geometry at the last neighbor search, never at a cell-only update."""

    def __init__(self, positions, cell):
        self.cell = cell
        self.positions = np.array(positions, dtype=float, copy=True)
        self.fractional = self.positions @ cell.inverse

    def covers(self, positions, cell, cutoff, skin):
        same = cell is self.cell or np.array_equal(cell.matrix, self.cell.matrix)
        affine = self.positions if same else self.fractional @ cell.matrix
        delta = positions - affine
        norm2 = np.einsum("ij,ij->i", delta, delta)
        maximum = np.sqrt(norm2.max())
        # A wrap can relabel native edge images. Let the caller rebuild or use
        # its own periodic normalization when Cartesian alignment is ambiguous.
        margin = (
            64
            * np.finfo(float).eps
            * max(1.0, cutoff + skin, np.abs(affine).max(), np.abs(positions).max())
            * max(
                1.0,
                np.linalg.norm(self.cell.inverse) * np.linalg.norm(self.cell.matrix),
            )
        )
        if maximum + margin >= cell.half_height:
            return False
        if same:
            stretch = 1.0
        else:
            change = self.cell.inverse @ (cell.matrix - self.cell.matrix)
            stretch = 1.0 - np.linalg.norm(
                change
            )  # lower bound on sigma_min(I + change)
        outer = cutoff + skin
        if stretch * outer - 2 * maximum > cutoff + margin:
            return True
        # Near the cutoff use the two largest *distinct atom* displacements.
        # A self-image has no nonaffine relative displacement.
        relative = (
            0.0 if len(norm2) == 1 else np.sqrt(np.partition(norm2, -2)[-2:]).sum()
        )
        if not same:
            stretch = np.linalg.svd(self.cell.inverse @ cell.matrix, compute_uv=False)[
                -1
            ]
        return bool(stretch * outer - relative > cutoff + margin)
