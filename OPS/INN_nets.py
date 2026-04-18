import numpy as np
import torch
from torch import nn


# =====================================================
# Utilities
# =====================================================

def _activation(name: str) -> nn.Module:
    act_map = {
        "LR": nn.LeakyReLU(negative_slope=0.1),
        "T": nn.Tanh(),
        "R": nn.ReLU(),
        "S": nn.Sigmoid(),
        "ELU": nn.ELU(),
        "SP": nn.Softplus(),
    }
    if name not in act_map:
        raise ValueError(f"Unsupported activation: {name}")
    return act_map[name]


def _parse_flow_args(nods, a_f, dim):
    nods = list(nods)
    a_f = list(a_f)
    layers = len(nods)
    if len(a_f) == 1:
        a_f = a_f * layers
    elif len(a_f) != layers:
        raise ValueError("len(a_f) must be 1 or equal to len(nods).")
    return nods, a_f, int(dim), layers


def _zeros_logdet(x: torch.Tensor) -> torch.Tensor:
    return torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)


def _split_dims(dim: int):
    x1_dim = dim // 2
    return x1_dim, dim - x1_dim


def _make_ffn(
    in_dim: int,
    hidden_dims,
    out_dim: int,
    act_name: str,
    linear_ctor=nn.Linear,
    zero_last: bool = False,
) -> nn.Sequential:
    dims = [in_dim, *hidden_dims, out_dim]
    layers = []
    for i in range(len(dims) - 2):
        layers.append(linear_ctor(dims[i], dims[i + 1]))
        layers.append(_activation(act_name))
    last = linear_ctor(dims[-2], dims[-1])
    layers.append(last)
    net = nn.Sequential(*layers)
    if zero_last:
        nn.init.zeros_(last.weight)
        if getattr(last, "bias", None) is not None:
            nn.init.zeros_(last.bias)
    return net


# =====================================================
# Base container
# =====================================================

class FlowBlock(nn.Module):
    def forward_J(self, x: torch.Tensor):
        return self.forward(x)


class FlowSequential(nn.Module):
    def __init__(self, blocks, forward_reversed: bool = False):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.forward_reversed = bool(forward_reversed)

    def _forward_iter(self):
        return reversed(self.blocks) if self.forward_reversed else self.blocks

    def _inverse_iter(self):
        return self.blocks if self.forward_reversed else reversed(self.blocks)

    def forward(self, x: torch.Tensor):
        z = x
        for block in self._forward_iter():
            z, _ = block(z)
        return z

    def forward_J(self, x: torch.Tensor):
        z = x
        logdet = _zeros_logdet(x)
        for block in self._forward_iter():
            z, dlogdet = block.forward_J(z)
            logdet = logdet + dlogdet
        return z, logdet

    def inverse(self, z: torch.Tensor):
        x = z
        for block in self._inverse_iter():
            x = block.inverse(x)
        return x


# =====================================================
# Common components
# =====================================================

class ActNorm1d(FlowBlock):
    """Glow-style ActNorm for vector data."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.bias = nn.Parameter(torch.zeros(1, dim))
        self.log_scale = nn.Parameter(torch.zeros(1, dim))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def initialize(self, x: torch.Tensor) -> None:
        mean = x.mean(dim=0, keepdim=True)
        std = torch.clamp(x.std(dim=0, keepdim=True), min=self.eps)
        self.bias.copy_(-mean)
        self.log_scale.copy_(torch.log(1.0 / std))
        self.initialized.fill_(True)

    def forward(self, x: torch.Tensor):
        if not bool(self.initialized.item()):
            self.initialize(x)
        z = (x + self.bias) * torch.exp(self.log_scale)
        logdet = self.log_scale.sum().expand(x.shape[0])
        return z, logdet

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        return z * torch.exp(-self.log_scale) - self.bias


class InvertibleLinear(FlowBlock):
    """Glow-style learned invertible mixing for vector data."""

    def __init__(self, dim: int):
        super().__init__()
        q, _ = np.linalg.qr(np.random.randn(dim, dim))
        self.weight = nn.Parameter(torch.tensor(q, dtype=torch.float32))

    def forward(self, x: torch.Tensor):
        z = x @ self.weight.T
        sign, logabsdet = torch.linalg.slogdet(self.weight)
        if torch.any(sign == 0):
            raise RuntimeError("InvertibleLinear became singular.")
        return z, logabsdet.expand(x.shape[0])

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        return z @ torch.inverse(self.weight).T


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, act_name: str):
        super().__init__()
        self.net = _make_ffn(
            in_dim,
            [hidden_dim, hidden_dim],
            out_dim,
            act_name,
            zero_last=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AffineCoupling(FlowBlock):
    """Glow / RealNVP style affine coupling for vector data."""

    def __init__(self, dim: int, hidden_dim: int, act_name: str, swap: bool = False):
        super().__init__()
        self.x1_dim, self.x2_dim = _split_dims(dim)
        self.swap = bool(swap)
        self.scale_limit = 1.5
        self.t_net = MLP(self.x1_dim, hidden_dim, self.x2_dim, act_name)
        self.s_net = MLP(self.x1_dim, hidden_dim, self.x2_dim, act_name)

    def _maybe_swap(self, x: torch.Tensor) -> torch.Tensor:
        if self.swap:
            return torch.cat((x[:, self.x1_dim :], x[:, : self.x1_dim]), dim=1)
        return x

    def _split(self, x: torch.Tensor):
        x = self._maybe_swap(x)
        return x[:, : self.x1_dim], x[:, self.x1_dim :]

    def _merge(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return self._maybe_swap(torch.cat((x1, x2), dim=1))

    def forward(self, x: torch.Tensor):
        x1, x2 = self._split(x)
        s = torch.tanh(self.s_net(x1)) * self.scale_limit
        t = self.t_net(x1)
        z2 = x2 * torch.exp(s) + t
        return self._merge(x1, z2), torch.sum(s, dim=1)

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        z1, z2 = self._split(z)
        s = torch.tanh(self.s_net(z1)) * self.scale_limit
        t = self.t_net(z1)
        x2 = (z2 - t) * torch.exp(-s)
        return self._merge(z1, x2)


class GlowStep(FlowBlock):
    """One vector-data Glow step: ActNorm -> Invertible Linear -> Coupling."""

    def __init__(self, dim: int, hidden_dim: int, act_name: str, swap: bool = False):
        super().__init__()
        self.actnorm = ActNorm1d(dim)
        self.mix = InvertibleLinear(dim)
        self.coupling = AffineCoupling(dim, hidden_dim, act_name, swap=swap)

    def forward(self, x: torch.Tensor):
        z, logdet = self.actnorm(x)
        z, d = self.mix(z)
        logdet = logdet + d
        z, d = self.coupling(z)
        return z, logdet + d

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        return self.actnorm.inverse(self.mix.inverse(self.coupling.inverse(z)))


class MaskedLinear(nn.Linear):
    """Linear layer with a fixed binary mask on the weights."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__(in_features, out_features, bias=bias)
        self.register_buffer("mask", torch.ones(out_features, in_features))

    def set_mask(self, mask: torch.Tensor):
        self.mask.copy_(mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(x, self.weight * self.mask, self.bias)


class MADE(nn.Module):
    """Small MADE block that outputs shift and log-scale parameters."""

    def __init__(self, dim: int, hidden_dim: int, act_name: str):
        super().__init__()
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.fc1 = MaskedLinear(dim, hidden_dim)
        self.fc2 = MaskedLinear(hidden_dim, hidden_dim)
        self.fc3 = MaskedLinear(hidden_dim, 2 * dim)
        self.act = _activation(act_name)
        self._create_masks()
        nn.init.zeros_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)

    def _create_masks(self):
        dim, h = self.dim, self.hidden_dim
        input_deg = torch.arange(1, dim + 1)
        hidden_deg = (torch.arange(h) % max(dim - 1, 1)) + 1
        hidden_deg = torch.clamp(hidden_deg, max=max(dim - 1, 1))
        output_deg = torch.arange(1, dim + 1).repeat(2)
        self.fc1.set_mask((hidden_deg[:, None] >= input_deg[None, :]).float())
        self.fc2.set_mask((hidden_deg[:, None] >= hidden_deg[None, :]).float())
        self.fc3.set_mask((output_deg[:, None] > hidden_deg[None, :]).float())

    def forward(self, x: torch.Tensor):
        h = self.act(self.fc1(x))
        h = self.act(self.fc2(h))
        mu, log_s = torch.chunk(self.fc3(h), 2, dim=1)
        return mu, 0.5 * torch.tanh(log_s)


class ReversePermutation(nn.Module):
    """Simple fixed permutation used between IAF blocks."""

    def __init__(self, dim: int):
        super().__init__()
        perm = torch.arange(dim - 1, -1, -1)
        self.register_buffer("perm", perm)
        self.register_buffer("inv_perm", torch.argsort(perm))

    def forward(self, x: torch.Tensor):
        return x[:, self.perm]

    def inverse(self, x: torch.Tensor):
        return x[:, self.inv_perm]


class IAFBlock(FlowBlock):
    """Single inverse autoregressive flow block."""

    def __init__(self, dim: int, hidden_dim: int, act_name: str, use_perm: bool):
        super().__init__()
        self.made = MADE(dim, hidden_dim, act_name)
        self.perm = ReversePermutation(dim) if use_perm else None

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        z_work = self.perm(z) if self.perm is not None else z
        mu, log_s = self.made(z_work)
        x_work = z_work * torch.exp(log_s) + mu
        return self.perm.inverse(x_work) if self.perm is not None else x_work

    def forward(self, x: torch.Tensor):
        x_work = self.perm(x) if self.perm is not None else x
        batch, dim = x_work.shape
        parts = []
        logdet = _zeros_logdet(x_work)
        for i in range(dim):
            if parts:
                prefix = torch.cat(parts, dim=1)
                zeros = torch.zeros(batch, dim - prefix.shape[1], device=x.device, dtype=x.dtype)
                z_context = torch.cat((prefix, zeros), dim=1)
            else:
                z_context = torch.zeros_like(x_work)
            mu, log_s = self.made(z_context)
            z_i = (x_work[:, i : i + 1] - mu[:, i : i + 1]) * torch.exp(-log_s[:, i : i + 1])
            parts.append(z_i)
            logdet = logdet - log_s[:, i]
        z_work = torch.cat(parts, dim=1)
        z = self.perm.inverse(z_work) if self.perm is not None else z_work
        return z, logdet


class NICEAdditiveCoupling(FlowBlock):
    """NICE additive coupling."""

    def __init__(self, dim: int, hidden_dim: int, act_name: str, flip: bool = False, residual_scale: float = 1.0):
        super().__init__()
        self.x1_dim, self.x2_dim = _split_dims(dim)
        self.flip = bool(flip)
        self.residual_scale = float(residual_scale)
        if self.flip:
            self.net = MLP(self.x2_dim, hidden_dim, self.x1_dim, act_name)
        else:
            self.net = MLP(self.x1_dim, hidden_dim, self.x2_dim, act_name)

    def forward(self, x: torch.Tensor):
        x1, x2 = x[:, : self.x1_dim], x[:, self.x1_dim :]
        if self.flip:
            y1, y2 = x1 + self.residual_scale * self.net(x2), x2
        else:
            y1, y2 = x1, x2 + self.residual_scale * self.net(x1)
        return torch.cat((y1, y2), dim=1), _zeros_logdet(x)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        y1, y2 = y[:, : self.x1_dim], y[:, self.x1_dim :]
        if self.flip:
            x1, x2 = y1 - self.residual_scale * self.net(y2), y2
        else:
            x1, x2 = y1, y2 - self.residual_scale * self.net(y1)
        return torch.cat((x1, x2), dim=1)


class DiagonalScaling(FlowBlock):
    """Learnable diagonal scaling layer used in NICE."""

    def __init__(self, dim: int):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor):
        return x * torch.exp(self.log_scale), self.log_scale.sum().expand(x.shape[0])

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        return z * torch.exp(-self.log_scale)


class LipschitzLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, coeff: float = 0.9):
        super().__init__()
        if not (0.0 < coeff < 1.0):
            raise ValueError("coeff must satisfy 0 < coeff < 1.")
        self.coeff = float(coeff)
        self.weight = nn.Parameter(torch.empty(out_dim, in_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.weight, gain=0.8)

    def normalized_weight(self) -> torch.Tensor:
        sigma = torch.linalg.matrix_norm(self.weight, ord=2)
        return self.weight / torch.clamp(sigma / self.coeff, min=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.normalized_weight().T + self.bias


class LipschitzMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, act_name: str, coeff: float = 0.9):
        super().__init__()
        ctor = lambda in_d, out_d: LipschitzLinear(in_d, out_d, coeff=coeff)
        self.net = _make_ffn(dim, [hidden_dim, hidden_dim, hidden_dim], dim, act_name, linear_ctor=ctor, zero_last=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OrthogonalMix(FlowBlock):
    def __init__(self, dim: int, seed: int = 0):
        super().__init__()
        gen = torch.Generator()
        gen.manual_seed(seed)
        q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen))
        if torch.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        self.register_buffer("weight", q)

    def forward(self, x: torch.Tensor):
        return x @ self.weight.T, _zeros_logdet(x)

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.weight


class IResBlock(FlowBlock):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        act_name: str,
        coeff: float = 0.9,
        residual_scale: float = 0.9,
        inverse_iters: int = 60,
        inverse_tol: float = 1e-8,
        exact_logdet: bool = True,
    ):
        super().__init__()
        if not (0.0 < residual_scale < 1.0):
            raise ValueError("residual_scale must satisfy 0 < residual_scale < 1.")
        self.dim = int(dim)
        self.residual_scale = float(residual_scale)
        self.inverse_iters = int(inverse_iters)
        self.inverse_tol = float(inverse_tol)
        self.exact_logdet = bool(exact_logdet)
        self.actnorm = ActNorm1d(dim)
        self.g = LipschitzMLP(dim, hidden_dim, act_name, coeff=coeff)

    def residual(self, x: torch.Tensor) -> torch.Tensor:
        return self.residual_scale * self.g(x)

    def _exact_logdet(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        jac_rows = []
        for j in range(self.dim):
            grad_j = torch.autograd.grad(z[:, j].sum(), x, create_graph=True, retain_graph=True)[0]
            jac_rows.append(grad_j)
        jac = torch.stack(jac_rows, dim=1)
        sign, logabsdet = torch.linalg.slogdet(jac)
        if torch.any(sign <= 0):
            raise RuntimeError("Encountered non-positive determinant in IResBlock.")
        return logabsdet

    def forward(self, x: torch.Tensor):
        x, logdet_a = self.actnorm(x)
        if self.exact_logdet:
            x_req = x.requires_grad_(True)
            z = x_req + self.residual(x_req)
            logdet = self._exact_logdet(x_req, z)
        else:
            z = x + self.residual(x)
            logdet = _zeros_logdet(x)
        return z, logdet_a + logdet

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        x = z
        for _ in range(self.inverse_iters):
            x_next = z - self.residual(x)
            if torch.max(torch.abs(x_next - x)).item() < self.inverse_tol:
                x = x_next
                break
            x = x_next
        return self.actnorm.inverse(x)


# =====================================================
# Two-sided blocks used by the legacy wrappers
# =====================================================

class RevBlock(FlowBlock):
    def __init__(self, dim: int, hidden_dim: int, act_name: str):
        super().__init__()
        self.x1_dim, self.x2_dim = _split_dims(dim)
        self.f = _make_ffn(self.x2_dim, [hidden_dim], self.x1_dim, act_name)
        self.g = _make_ffn(self.x1_dim, [hidden_dim], self.x2_dim, act_name)

    def forward(self, x: torch.Tensor):
        x1, x2 = x[:, : self.x1_dim], x[:, self.x1_dim :]
        y1 = x1 + self.f(x2)
        y2 = x2 + self.g(y1)
        return torch.cat((y1, y2), dim=1), _zeros_logdet(x)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        y1, y2 = y[:, : self.x1_dim], y[:, self.x1_dim :]
        x2 = y2 - self.g(y1)
        x1 = y1 - self.f(x2)
        return torch.cat((x1, x2), dim=1)


class TwoSidedAffineCoupling(FlowBlock):
    def __init__(self, dim: int, hidden_dim: int, act_name: str, scale_factor: float = 0.1):
        super().__init__()
        self.x1_dim, self.x2_dim = _split_dims(dim)
        self.scale_factor = float(scale_factor)
        self.t1 = _make_ffn(self.x1_dim, [hidden_dim], self.x2_dim, act_name)
        self.g1 = _make_ffn(self.x1_dim, [hidden_dim], self.x2_dim, act_name)
        self.t2 = _make_ffn(self.x2_dim, [hidden_dim], self.x1_dim, act_name)
        self.g2 = _make_ffn(self.x2_dim, [hidden_dim], self.x1_dim, act_name)

    def forward(self, x: torch.Tensor):
        x1, x2 = x[:, : self.x1_dim], x[:, self.x1_dim :]
        s2 = self.g2(x2) * self.scale_factor
        y1 = x1 * torch.exp(s2) + self.t2(x2)
        s1 = self.g1(y1) * self.scale_factor
        y2 = x2 * torch.exp(s1) + self.t1(y1)
        logdet = torch.sum(s1, dim=1) + torch.sum(s2, dim=1)
        return torch.cat((y1, y2), dim=1), logdet

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        y1, y2 = y[:, : self.x1_dim], y[:, self.x1_dim :]
        x2 = (y2 - self.t1(y1)) * torch.exp(-self.g1(y1) * self.scale_factor)
        x1 = (y1 - self.t2(x2)) * torch.exp(-self.g2(x2) * self.scale_factor)
        return torch.cat((x1, x2), dim=1)


# =====================================================
# Public network wrappers (keep original class names / API)
# =====================================================

class INN_revnet(FlowSequential):
    def __init__(self, *arg):
        nods, a_f, dim, layers = _parse_flow_args(*arg)
        super().__init__([RevBlock(dim, nods[i], a_f[i]) for i in range(layers)])
        self.m = dim
        self.dim = dim
        self.layers = layers
        self.x1_dim, self.x2_dim = _split_dims(dim)


class INN_ac(FlowSequential):
    def __init__(self, *arg, Name=False):
        nods, a_f, dim, layers = _parse_flow_args(*arg)
        super().__init__([TwoSidedAffineCoupling(dim, nods[i], a_f[i]) for i in range(layers)])
        self.m = dim
        self.dim = dim
        self.layers = layers
        self.x1_dim, self.x2_dim = _split_dims(dim)
        self.Name = Name


class INN_realnvp(FlowSequential):
    """RealNVP-style network for vector data.

    This is the vector analogue of the Real NVP affine coupling stack:
        y1 = x1
        y2 = x2 * exp(s(x1)) + t(x1)
    with alternating half-split masks implemented via ``swap``.

    Notes
    -----
    - This implementation intentionally keeps the architecture distinct from
      ``INN_glow``: no invertible linear mixing is inserted.
    - By default it is also kept distinct from the image-oriented Real NVP
      training recipe: no multi-scale squeezing / factor-out logic is used.
    - ``use_actnorm=True`` can be enabled as a lightweight stabilization layer
      for vector data, but it is disabled by default so the model stays closer
      to the canonical coupling-stack formulation.
    """

    def __init__(self, *arg, use_actnorm: bool = False):
        nods, a_f, dim, layers = _parse_flow_args(*arg)
        blocks = []
        for i in range(layers):
            if use_actnorm:
                blocks.append(ActNorm1d(dim))
            blocks.append(
                AffineCoupling(
                    dim=dim,
                    hidden_dim=nods[i],
                    act_name=a_f[i],
                    swap=bool(i % 2),
                )
            )
        super().__init__(blocks)
        self.dim = dim
        self.layers = layers
        self.use_actnorm = bool(use_actnorm)


# Optional alias for users who prefer the paper's capitalization.
INN_realNVP = INN_realnvp


class INN_glow(FlowSequential):
    def __init__(self, *arg):
        nods, a_f, dim, layers = _parse_flow_args(*arg)
        super().__init__([
            GlowStep(dim=dim, hidden_dim=nods[i], act_name=a_f[i], swap=bool(i % 2))
            for i in range(layers)
        ])
        self.dim = dim
        self.layers = layers


class INN_iaf(FlowSequential):
    """IAF-style network with the same API as INN_demo2."""

    def __init__(self, *arg):
        nods, a_f, dim, layers = _parse_flow_args(*arg)
        super().__init__([
            IAFBlock(dim=dim, hidden_dim=nods[i], act_name=a_f[i], use_perm=bool(i % 2))
            for i in range(layers)
        ], forward_reversed=True)
        self.dim = dim
        self.layers = layers


class INN_nice(FlowSequential):
    """NICE-style network with the same API as INN_demo2."""

    def __init__(self, *arg):
        nods, a_f, dim, layers = _parse_flow_args(*arg)
        blocks = [
            NICEAdditiveCoupling(
                dim=dim,
                hidden_dim=nods[i],
                act_name=a_f[i],
                flip=bool(i % 2),
                residual_scale=1.0,
            )
            for i in range(layers)
        ]
        blocks.append(DiagonalScaling(dim))
        super().__init__(blocks)
        self.dim = dim
        self.layers = layers


class INN_iresnet(FlowSequential):
    def __init__(
        self,
        nods,
        a_f,
        dim,
        coeff: float = 0.9,
        residual_scale: float = 0.9,
        inverse_iters: int = 60,
        inverse_tol: float = 1e-8,
        use_mix: bool = False,
        mix_seed: int = 100,
        exact_logdet=None,
    ):
        nods, a_f, dim, layers = _parse_flow_args(nods, a_f, dim)
        if exact_logdet is None:
            exact_logdet = dim <= 2
        blocks = []
        for i in range(layers):
            if use_mix:
                blocks.append(OrthogonalMix(dim, seed=mix_seed + i))
            blocks.append(
                IResBlock(
                    dim=dim,
                    hidden_dim=nods[i],
                    act_name=a_f[i],
                    coeff=coeff,
                    residual_scale=residual_scale,
                    inverse_iters=inverse_iters,
                    inverse_tol=inverse_tol,
                    exact_logdet=exact_logdet,
                )
            )
        super().__init__(blocks)
        self.dim = dim
        self.layers = layers
