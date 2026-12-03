"""Radial values and distance derivatives used in the transfer benchmarks."""

"""Frozen radial expansion and first Cartesian-chain derivative for 7net-0 and DPA4.

One CUDA program evaluates each edge tile. Its reverse contracts feature cotangents
with analytic radial slopes without constructing a feature Jacobian. The DPA4
envelope uses the upstream positive-coefficient polynomial near its cutoff.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _basis(
    R,
    W,
    G,
    OUT,
    N,
    C: tl.constexpr,
    WIDTH: tl.constexpr,
    RC: tl.constexpr,
    COEFFS: tl.constexpr,
    MODE: tl.constexpr,
    SCALE: tl.constexpr,
    REVERSE: tl.constexpr,
    BR: tl.constexpr,
):
    e = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.arange(0, WIDTH)
    r = tl.load(R + e, e < N, 1.0)
    w = tl.load(W + c, c < C, 0.0)
    if MODE == 0:  # SevenNet polynomial (edges already satisfy the physical cutoff)
        x = r / RC
        xpower = tl.full((BR,), 1.0, r.dtype)
        for k in tl.static_range(len(COEFFS) - 1):
            xpower *= x
        p: tl.constexpr = len(COEFFS) - 1
        a: tl.constexpr = (p + 1) * (p + 2) / 2
        b: tl.constexpr = p * (p + 2)
        d: tl.constexpr = p * (p + 1) / 2
        env = 1.0 + xpower * (-a + x * (b - d * x))
        envgrad = -a * p * xpower / tl.where(r != 0.0, r, 1.0) * (1.0 - x) * (1.0 - x)
    elif MODE == 4:  # SevenNet XPLOR envelope between onset and cutoff
        on: tl.constexpr = COEFFS[0]
        a0: tl.constexpr = on * on
        b0: tl.constexpr = RC * RC
        denom: tl.constexpr = (b0 - a0) * (b0 - a0) * (b0 - a0)
        sq = r * r
        gap = b0 - sq
        env = tl.where(r < on, 1.0, gap * gap * (b0 + 2.0 * sq - 3.0 * a0) / denom)
        envgrad = tl.where(r < on, 0.0, -12.0 * r * gap * (sq - a0) / denom)
    else:
        u = tl.minimum(1.0, tl.maximum(0.0, (RC - r) / RC))
        x = 1.0 - u
        series = tl.full((BR,), COEFFS[len(COEFFS) - 1], r.dtype)
        ds = tl.full((BR,), 0.0, r.dtype)
        for j in tl.static_range(len(COEFFS) - 1):
            ds = ds * x + series
            series = COEFFS[len(COEFFS) - 2 - j] + x * series
        env = (u * u) * (u * u) * series
        envgrad = tl.where(
            (r >= 0.0) & (r <= RC), (u * u * u) * (u * ds - 4.0 * series) / RC, 0.0
        )
    if MODE == 2:  # Gaussian DPA4
        delta = r[:, None] - w[None, :]
        val = tl.exp(SCALE * delta * delta)
        dv = 2.0 * SCALE * delta * val
    elif MODE == 3:  # standalone DPA4 message envelope
        val = tl.full((BR, WIDTH), 1.0, r.dtype)
        dv = tl.full((BR, WIDTH), 0.0, r.dtype)
    else:
        z = r[:, None] * w[None, :]
        sn = tl.sin(z)
        div = 1.0 / tl.where(r != 0.0, r, 1.0)
        val = SCALE * sn * div[:, None]
        dv = (SCALE * w[None, :] * tl.cos(z) - val) * div[:, None]
        if MODE == 1:  # stable limit for DPA4 sinc
            small = tl.abs(z) < 0.001
            val = tl.where(
                small,
                SCALE * w[None, :] * (1.0 - z * z / 6.0 + z * z * z * z / 120.0),
                val,
            )
            dv = tl.where(
                small,
                SCALE * w[None, :] * w[None, :] * (-z / 3.0 + z * z * z / 30.0),
                dv,
            )
    ix = e[:, None] * C + c[None, :]
    ok = (e[:, None] < N) & (c[None, :] < C)
    if REVERSE:
        g = tl.load(G + ix, ok, 0.0)
        out = tl.sum(
            tl.where(ok, g * (dv * env[:, None] + val * envgrad[:, None]), 0.0), axis=1
        )
        tl.store(OUT + e, out, e < N)
    else:
        tl.store(OUT + ix, val * env[:, None], ok)
        tl.store(G + ix, dv * env[:, None] + val * envgrad[:, None], ok)


def both(r, spec):
    freq, rc, co, mode, scale = spec
    c = freq.numel()
    n = r.numel()
    y = r.new_empty((n, c))
    dy = torch.empty_like(y)
    _basis[(triton.cdiv(n, 32),)](
        r.contiguous(),
        freq,
        dy,
        y,
        n,
        c,
        triton.next_power_of_2(c),
        rc,
        co,
        mode,
        scale,
        False,
        32,
        enable_fp_fusion=False,
    )
    return y, dy


@triton.jit
def _dot(G, D, T, N: tl.constexpr, W: tl.constexpr, A: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, W)
    g = tl.load(G + i * A + j, j < N, 0.0)
    d = tl.load(D + i * B + j, j < N, 0.0)
    tl.store(T + i, tl.sum(g * d, 0))


def dot(g, d):
    if g.stride(-1) != 1:
        g = g.contiguous()
    n, c = d.shape
    out = d.new_empty(n)
    _dot[(n,)](g, d, out, c, triton.next_power_of_2(c), g.stride(0), d.stride(0))
    return out


@triton.jit
def _act(X, Y, L: tl.constexpr, S: tl.constexpr):
    # (net, 2, edge, channel), each net's value followed by direction
    idx = tl.program_id(0) * 256 + tl.arange(0, 256)
    k = idx + idx // L * L
    x = tl.load(X + k)
    v = tl.load(X + k + L)
    sig = tl.sigmoid(x)
    tl.store(Y + k, S * x * sig)
    tl.store(Y + k + L, S * v * sig * (1.0 + x * (1.0 - sig)))


def silu(z, scale):
    assert z.is_contiguous() and z.numel() % 512 == 0
    out = torch.empty_like(z)
    _act[(z.numel() // 512,)](z, out, z.shape[-1] * z.shape[-2] // 2, scale)
    return out


class SevenJVP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, pack):
        spec, hidden, last = pack
        z = torch.cat(both(r, spec), dim=0).expand(5, -1, -1)
        for weights, scale in hidden:
            z = silu(torch.bmm(z, weights), scale)
        y = []
        slopes = []
        for a, w in zip(z.unbind(0), last):
            b, d = (a @ w if w is not None else a).chunk(2, dim=0)
            y.append(b)
            slopes.append(d)
        ctx.save_for_backward(*slopes)
        return tuple(y)

    @staticmethod
    def backward(ctx, *g):
        return sum(dot(a, b) for a, b in zip(g, ctx.saved_tensors)), None


def seven_pack(embed, mods, group):
    rad = embed.basis_function
    cut = embed.cutoff_function
    if hasattr(cut, "r_on"):
        co, rc, mode = (float(cut.r_on),), float(cut.r_cut), 4
    else:
        co, rc, mode = tuple(range(int(cut.p) + 1)), float(cut.cutoff_length), 0
    spec = (rad.coeffs.detach().contiguous(), rc, co, mode, float(rad.prefactor))
    nets = [list(m.weight_nn.children()) for m in mods]
    assert len(set(map(len, nets))) == 1
    hidden = []
    for layers in list(zip(*nets))[:-1]:
        weights = []
        scales = []
        for l in layers:
            x = torch.linspace(-2, 2, 17, device="cuda")
            scale = l.act.cst * l.var_out**0.5
            torch.testing.assert_close(
                l.act(x) * l.var_out**0.5, torch.nn.functional.silu(x) * scale
            )
            weights.append(l.weight.detach() / (l.h_in * l.var_in) ** 0.5)
            scales.append(scale)
        assert len(set(scales)) == 1
        hidden.append((torch.stack(weights), scales[0]))
    last = [
        l.weight.detach() / (l.h_in * l.var_in / l.var_out) ** 0.5
        for l in [net[-1] for net in nets]
    ]
    if group:
        last[0] = None
    return spec, hidden, last
