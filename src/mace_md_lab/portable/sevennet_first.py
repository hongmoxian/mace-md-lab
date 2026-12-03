"""Frozen scalar-input SevenNet-0 first layer. Use only for coordinate derivatives."""

import numpy as np
import torch
import triton
import triton.language as tl
from e3nn.o3 import wigner_3j


@triton.jit
def _pullback(H, Y, GROUP, DT, DH, DY):
    e = tl.program_id(0)
    g = tl.load(GROUP + e)
    m = tl.arange(0, 16)
    k = tl.arange(0, 64)
    dt = tl.load(DT + (g * 9 + m[:, None]) * 64 + k[None, :], m[:, None] < 9, 0.0)
    y = tl.load(Y + e * 9 + m, m < 9, 0.0)
    h = tl.load(H + e * 64 + k)
    tl.store(DH + e * 64 + k, tl.sum(dt * y[:, None], 0))
    tl.store(DY + e * 9 + m, tl.sum(dt * h[None, :], 1), m < 9)


class FirstLayer:
    def __init__(self, module, numbers):
        self.module = module
        self.n = len(numbers)
        kinds, self.representative, self.types = np.unique(
            numbers, return_index=True, return_inverse=True
        )
        self.z = len(kinds)
        self.last = list(module.weight_nn.children())[-1]
        self.hidden = list(module.weight_nn.children())[:-1]
        assert self.last.act is None and tuple(self.last.weight.shape) == (64, 384)
        tp = module.convolution
        assert len(tp.instructions) == 3 and str(tp.irreps_in1) == "128x0e"
        self.scales = []
        for l, ins in enumerate(tp.instructions):
            assert (ins.i_in1, ins.i_in2, ins.i_out, ins.connection_mode) == (
                0,
                l,
                l,
                "uvu",
            )
            mat = wigner_3j(0, l, l, dtype=torch.float64)[0] * float(ins.path_weight)
            torch.testing.assert_close(
                mat, torch.eye(2 * l + 1, dtype=mat.dtype) * mat[0, 0]
            )
            self.scales.append(float(mat[0, 0]))
        self.projectors = None

    def prime(self, x):
        if self.projectors is not None:
            return
        with torch.no_grad():
            species = x[self.representative.tolist()].detach()
            torch.testing.assert_close(species[self.types.tolist()], x, rtol=0, atol=0)
            w = (
                self.last.weight.detach()
                / (self.last.h_in * self.last.var_in / self.last.var_out) ** 0.5
            )
            self.projectors = [
                (
                    w[:, l * 128 : (l + 1) * 128][None, :, :]
                    * (species * self.scales[l])[:, None, :]
                ).contiguous()
                for l in range(3)
            ]

    def gradients(self, h, y, grad, group):
        adjoints = []
        offset = 0
        for l, w in enumerate(self.projectors):
            m = 2 * l + 1
            g = (
                grad[:, offset : offset + m * 128]
                .reshape(self.n, 128, m)
                .transpose(1, 2)
                .reshape(self.n * m, 128)
            )
            adjoints.append(
                torch.matmul(g, w.transpose(1, 2)).reshape(self.z, self.n, m, 64)
            )
            offset += m * 128
        dt = torch.cat(adjoints, dim=2).contiguous()
        dh = torch.empty_like(h)
        dy = torch.empty_like(y)
        _pullback[(h.shape[0],)](h, y, group, dt, dh, dy)
        return dh, dy
