import torch
import triton
import triton.language as tl
from .radial_slopes import both, dot
from unittest.mock import patch


@triton.jit
def _outer_grad(G, H, X, D, DX, DH, C: tl.constexpr, W: tl.constexpr):
    e = tl.program_id(0)
    dst = tl.load(D + e)
    c = tl.arange(0, W)
    a = tl.arange(0, 4)
    g = tl.load(G + (dst * 4 + a[:, None]) * C + c[None, :], c[None, :] < C, 0.0)
    h = tl.load(H + e * C + c, c < C, 0.0)
    x = tl.load(X + e * 4 + a)
    tl.store(DX + e * 4 + a, tl.sum(g * h[None, :], 1))
    tl.store(DH + e * C + c, tl.sum(g * x[:, None], 0), c < C)


class Seed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, x, d, w, n, tag):
        ctx.save_for_backward(h, x, d, w)
        ctx.tag = tag
        z = h if "1" in tag else h @ w
        outer = x[:, :, None] * z[:, None, :]
        agg = z.new_zeros(n, 4, z.shape[-1]).index_add_(0, d, outer)
        return agg @ w if "1" in tag else agg

    @staticmethod
    def backward(ctx, g):
        h, x, d, w = ctx.saved_tensors
        if "2" in ctx.tag:
            g = g @ w.T
        else:
            h = h @ w
        dx = torch.empty_like(x)
        dh = torch.empty_like(h)
        _outer_grad[(len(d),)](
            g.contiguous(),
            h,
            x,
            d.contiguous(),
            dx,
            dh,
            h.shape[1],
            triton.next_power_of_2(h.shape[1]),
        )
        if "2" not in ctx.tag:
            dh = dh @ w.T
        return dh, dx, None, None, None, None


def install_seed(seed, tag, ctx, calls):
    final = seed.g_layer2
    assert not seed.training and seed.coord_dim == 4 and seed.spin_flags is None
    assert (
        final.activate_name in (None, "none", "linear")
        and not final.resnet
        and final.idt is None
    )
    w = final.matrix.detach()
    if final.bias is not None:
        w = torch.cat([w, final.bias.detach()[None]], dim=0)

    def apply(*, edge_cache, atype_flat, n_nodes, spin=None):
        assert spin is None
        for k in "12":
            if k in tag:
                calls[k] += 1
        src, dst = edge_cache.src, edge_cache.dst
        v = edge_cache.edge_vec
        inv = torch.rsqrt((v * v).sum(-1, keepdim=True) + seed.eps_sq_tensor)
        s = edge_cache.edge_env * inv
        geom = torch.cat((s, s * (v * inv)), dim=-1)
        if edge_cache.edge_src_gate is not None:
            geom = geom * edge_cache.edge_src_gate.to(geom.dtype)
        rbf = seed.rbf_proj_layer2(seed.rbf_proj_layer1(edge_cache.edge_rbf))
        ts = seed.env_type_embed(atype_flat.index_select(0, src))
        td = seed.env_type_embed(atype_flat.index_select(0, dst))
        h = seed.g_layer1(torch.cat((rbf, ts, td), dim=-1))
        if final.bias is not None:
            h = torch.cat((h, torch.ones_like(h[:, :1])), dim=-1)
        agg = (
            Seed.apply(h.contiguous(), geom.contiguous(), dst, w, n_nodes, tag)
            * edge_cache.inv_sqrt_deg
        )
        descriptor = torch.bmm(agg.transpose(1, 2), agg[:, :, : seed.axis_dim])
        return seed.output_proj(
            descriptor.reshape(n_nodes, seed.embed_dim * seed.axis_dim)
        )

    ctx.enter_context(patch.object(seed, "forward", apply))


@triton.jit
def _rms_act(
    X, Y, A, N: tl.constexpr, C: tl.constexpr, W: tl.constexpr, E: tl.constexpr
):
    i = tl.program_id(0)
    j = tl.arange(0, W)
    k = i * C + j
    x = tl.load(X + k, j < C, 0.0)
    d = tl.load(X + k + N * C, j < C, 0.0)
    if E > 0:
        a = tl.load(A + j, j < C, 0.0)
        u = tl.rsqrt(tl.sum(x * x, 0) / C + E)
        d = (d - x * (tl.sum(x * d, 0) * u * u / C)) * u * a
        x = x * u * a
    sig = tl.sigmoid(x)
    tl.store(Y + k, x * sig, j < C)
    tl.store(Y + k + N * C, d * sig * (1.0 + x * (1.0 - sig)), j < C)


class DBasis(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, spec):
        a, b = both(r, spec)
        ctx.save_for_backward(b)
        ctx.shape = r.shape
        ctx.mark_non_differentiable(b)
        return a, b

    @staticmethod
    def backward(ctx, g, _):
        return dot(g, ctx.saved_tensors[0]).reshape(ctx.shape), None


class DMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, x, dx, ops):
        # Padded edges have an explicit zero gate that also multiplies the
        # output. Preserve the actual masked input in the primal path.
        z = torch.cat((x, dx.to(x.dtype)), 0)
        for w, a, eps in ops:
            z = z @ w
            if eps is not None:
                n, c = z.size(0) // 2, z.size(1)
                q = torch.empty_like(z)
                _rms_act[(n,)](z, q, a, n, c, triton.next_power_of_2(c), eps)
                z = q
        y, d = z.chunk(2)
        ctx.save_for_backward(d)
        ctx.shape, ctx.dtype = r.shape, r.dtype
        return y

    @staticmethod
    def backward(ctx, g):
        return (
            dot(g, ctx.saved_tensors[0]).reshape(ctx.shape).to(ctx.dtype),
            None,
            None,
            None,
        )


def install(calc, tag, ctx, calls):
    modules = list(calc.dp.deep_eval.dp.modules())
    (desc,) = [
        m
        for m in modules
        if hasattr(m, "radial_basis") and hasattr(m, "radial_embedding")
    ]
    if "1" in tag or "2" in tag:
        install_seed(desc.env_seed_embedding, tag, ctx, calls)
    if "4" not in tag:
        return
    rad, net = desc.radial_basis, desc.radial_embedding
    assert rad.basis_type == "bessel" and net.activation_function == "silu"
    spec = (
        rad.adam_freqs.detach().contiguous(),
        float(rad.rcut),
        tuple(rad.envelope._series_coefficients),
        1,
        1.0,
    )
    layers = list(net.net)
    ops = []
    while layers:
        lin = layers.pop(0)
        assert lin.bias is None and not lin.resnet and lin.idt is None
        w = lin.matrix.detach()
        eps = None
        a = w
        if layers:
            eps = 0.0
            if hasattr(layers[0], "adam_scale"):
                norm = layers.pop(0)
                eps = norm.eps
                a = norm.adam_scale.detach()
            act = layers.pop(0)
        ops.append((w, a, eps))
    state = {}

    def basis(r):
        x, dx = DBasis.apply(r, spec)
        state["x"] = (r, dx)
        return x

    def mlp(x):
        r, dx = state.pop("x")
        calls["4"] += 1
        return DMLP.apply(r, x.detach(), dx, ops)

    ctx.enter_context(patch.object(rad, "forward", basis))
    ctx.enter_context(patch.object(net, "forward", mlp))
    if "J" in tag:
        joint(desc, ctx, calls, state, ops)


class Joint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, x, dx, weights):
        v, w1, w2 = weights
        n = len(x)
        z = torch.cat((x, dx), 0) @ v
        q = torch.empty_like(z)
        _rms_act[(n,)](z, q, v, n, 64, 64, 0.0)
        y, s = (q[:, :32] @ w1).chunk(2)
        a, b = (q[:, 32:] @ w2).chunk(2)
        ctx.save_for_backward(s, b)
        ctx.shape = r.shape
        return y, a

    @staticmethod
    def backward(ctx, g, h):
        s, b = ctx.saved_tensors
        return (dot(g, s) + dot(h, b)).reshape(ctx.shape), None, None, None


def joint(desc, ctx, calls, state, ops):
    net = desc.radial_embedding
    l1, l2 = (
        desc.env_seed_embedding.rbf_proj_layer1,
        desc.env_seed_embedding.rbf_proj_layer2,
    )
    assert not net.radial_norm and len(ops) == 2 and l1.activate_name == "silu"
    assert not l1.resnet and not l2.resnet and l1.bias is None and l2.bias is None
    weights = (
        torch.cat([ops[0][0], l1.matrix.detach()], 1),
        ops[1][0],
        l2.matrix.detach(),
    )

    def embed(x):
        r, dx = state.pop("x")
        y, a = Joint.apply(r, x.detach(), dx, weights)
        state["env"] = a
        calls["4"] += 1
        return y

    def seed_in(x):
        calls["J"] += 1
        return state.pop("env")

    ctx.enter_context(patch.object(net, "forward", embed))
    ctx.enter_context(patch.object(l1, "forward", seed_in))
    ctx.enter_context(patch.object(l2, "forward", lambda x: x))
