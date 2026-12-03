from unittest.mock import patch
import torch
import triton
import triton.language as tl
from .radial_slopes import SevenJVP, seven_pack


@triton.jit
def _moments2(H, Y, PTR, ORDER, T, B: tl.constexpr):
    g = tl.program_id(0)
    m = tl.program_id(1)
    k = tl.program_id(2) * 32 + tl.arange(0, 32)
    begin = tl.load(PTR + g)
    end = tl.load(PTR + g + 1)
    acc = tl.full((B, 32), 0.0, tl.float32)
    for start in range(begin, end, B):
        j = start + tl.arange(0, B)
        e = tl.load(ORDER + j, j < end, 0)
        h = tl.load(H + e[:, None] * 64 + k[None, :], (j < end)[:, None], 0.0)
        y = tl.load(Y + e * 9 + m, j < end, 0.0)
        acc += h * y[:, None]
    tl.store(T + (g * 9 + m) * 64 + k, tl.sum(acc, 0))


class First(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, y, x, ij, plan, valid):

        plan.prime(x)
        group = ij[0].int() + plan.kinds[ij[1]] * plan.n
        ctx.plan = plan
        ctx.save_for_backward(h, y, group)
        sorted_g, order = torch.sort(
            torch.where(valid.bool(), group, plan.n * plan.z), stable=True
        )
        ptr = torch.searchsorted(sorted_g, plan.ids, out_int32=True)
        t = h.new_empty((plan.z, plan.n, 9, 64))
        _moments2[(plan.z * plan.n, 9, 2)](h, y, ptr, order, t, 64)
        outputs = []
        for l, w in enumerate(plan.projectors):
            m = 2 * l + 1
            v = t[:, :, l * l : (l + 1) ** 2, :].reshape(plan.z, plan.n * m, 64)
            msg = torch.bmm(v, w).sum(0).reshape(plan.n, m, 128)
            outputs.append(msg.transpose(1, 2).reshape(plan.n, -1))
        return torch.cat(outputs, dim=1)

    @staticmethod
    def backward(ctx, g):
        h, y, group = ctx.saved_tensors
        dh, dy = ctx.plan.gradients(h, y, g, group)
        return dh, dy, None, None, None, None


def seven(atoms, calc, ctx, *, variable_cell=False):
    from sevenn import _keys as K
    from sevenn.nn.convolution import IrrepsConvolution
    from sevenn.nn.edge_embedding import EdgeEmbedding
    from mace_md_lab.portable.sevennet_graph import SevenReplay
    from mace_md_lab.portable.sevennet_reverse import EdgeAdjoint, use_adjoint, _Message
    from .sevennet_first import FirstLayer

    mods = [m for m in calc.model.modules() if isinstance(m, IrrepsConvolution)]
    blocks = [(m, EdgeAdjoint(m)) for m in mods]
    ctx.enter_context(use_adjoint(blocks))
    ev = SevenReplay(atoms, calc, ctx, variable_cell=variable_cell)
    plan = FirstLayer(mods[0], atoms.numbers)
    plan.kinds = torch.tensor(plan.types, device="cuda", dtype=torch.int32)
    plan.ids = torch.arange(plan.n * plan.z + 1, device="cuda", dtype=torch.int32)
    (embed,) = [m for m in ev.layers if isinstance(m, EdgeEmbedding)]
    pack = seven_pack(embed, mods, True)

    def embedding(data):
        vec = data[K.EDGE_VEC]
        r = torch.linalg.norm(vec, dim=-1)
        data[K.EDGE_LENGTH] = r
        data["_pack"] = SevenJVP.apply(r, pack)
        data[K.EDGE_ATTR] = embed.spherical(vec)
        return data

    ctx.enter_context(patch.object(embed, "forward", embedding))
    for i, (mod, adj) in enumerate(blocks):

        def call(data, i=i, m=mod, adj=adj):
            x, y, ij = data[m.key_x], data[m.key_filter], data[m.key_edge_idx]
            h = data["_pack"][i] * ev.valid[:, None]
            if i == 0:
                out = First.apply(h.contiguous(), y.contiguous(), x, ij, plan, ev.valid)
            else:
                out = _Message.apply(x, y, h, ij[1], ij[0], adj)
            data[m.key_x] = out / m.denominator
            return data

        ctx.enter_context(patch.object(mod, "forward", call))
    return ev
