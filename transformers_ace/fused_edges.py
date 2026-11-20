"""Fused per-edge feature sums for the TRACE export (inference-speed Tier 4.3a, 2026-11-19).

The v2 model's per-edge features are f_e = assemble(g_{s_e}(r_e), Y(r_hat_e)): the spline radial weights of the sender's
species times the spherical harmonics of the edge direction. Both consumers only ever need weighted sums per receiver,

    out[i, w, c] = sum_{e: recv_e = i} weight[e, w] * f_e[c],

with weight = 1 for the ACE density and weight = the attention coefficients for the attention aggregation. This module
computes that sum without forming the [E, F] feature tensor, and its gradient with respect to the edge vectors and the
weights by hand. Everything here is plain PyTorch, written channel by channel the way the GPU kernel computes it (one
"lane" per output channel c, with the spline channel, harmonic and constant it uses), so the kernel can be tested against
it line by line.

Channel map: output channel c of irrep block (mul_l, 2l+1) at offset o_l, c = o_l + w (2l+1) + m, is
    f_c = scale_c * spline_{g_c}(r) * Y_{y_c}(r_hat),   scale_c = path_weight_l / sqrt(2l+1),
because the Wigner block of 0e x l -> l is the identity times 1/sqrt(2l+1) (checked at construction).
"""
from __future__ import annotations

import math

import torch

SQRT3, SQRT5, SQRT15 = math.sqrt(3.0), math.sqrt(5.0), math.sqrt(15.0)


class EdgeFeatureSpec:
    """The lane map and spline constants of one exported model (a SpeciesFoldedDensity and a RadialSplineTable)."""

    def __init__(self, fold, splines) -> None:
        g_index, y_index, scale = [], [], []
        width = sum(mul * dim for mul, _, dim in fold.output_blocks)
        lane = [None] * width
        offsets, start = [], 0
        for mul, _, dim in fold.output_blocks:
            offsets.append(start)
            start += mul * dim
        for index, (i_in2, i_out, path_weight, g_start, g_stop) in enumerate(fold.paths):
            lo, hi = fold.input2_slices[i_in2]
            dim = hi - lo
            if dim > 5:
                raise ValueError("fused edge features support spherical harmonics up to l = 2")
            wigner = getattr(fold, f"wigner_{index}").double()
            factor = float(wigner[0, 0])
            if float((wigner - factor * torch.eye(dim, dtype=torch.float64)).abs().max()) > 1e-12:
                raise ValueError("fused edge features need the 0e x l -> l Wigner block to be a multiple of the identity")
            for w in range(g_stop - g_start):
                for m in range(dim):
                    c = offsets[i_out] + w * dim + m
                    if lane[c] is not None:
                        raise ValueError("fused edge features need one path per output channel")
                    lane[c] = (g_start + w, lo + m, path_weight * factor)
        if any(entry is None for entry in lane):
            raise ValueError("fused edge features: an output channel has no path")
        self.g_index = torch.tensor([entry[0] for entry in lane], dtype=torch.int64)
        self.y_index = torch.tensor([entry[1] for entry in lane], dtype=torch.int64)
        self.scale = torch.tensor([entry[2] for entry in lane], dtype=torch.float64)
        self.width = width
        self.knots, self.r_min, self.r_max, self.step = splines.knots, splines.r_min, splines.r_max, splines.step
        self.table = splines.table                     # [(S + 1) (K - 1), 4, F_total]

    def to(self, device):
        for name in ("g_index", "y_index", "scale"):
            setattr(self, name, getattr(self, name).to(device))
        return self


def harmonics(u: torch.Tensor):
    """Y_l(u) for l = 0, 1, 2 (e3nn component normalisation, ExportableSphericalHarmonics' order) and dY/du.
    u: [E, 3] unit vectors. Returns Y [E, 9] and dY [E, 9, 3]."""
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    one, zero = torch.ones_like(x), torch.zeros_like(x)
    Y = torch.stack((one, SQRT3 * x, SQRT3 * y, SQRT3 * z,
                     SQRT15 * x * z, SQRT15 * x * y, SQRT5 * (y * y - 0.5 * (x * x + z * z)), SQRT15 * y * z,
                     0.5 * SQRT15 * (z * z - x * x)), dim=-1)
    dY = torch.stack((
        torch.stack((zero, zero, zero), -1),
        torch.stack((SQRT3 * one, zero, zero), -1),
        torch.stack((zero, SQRT3 * one, zero), -1),
        torch.stack((zero, zero, SQRT3 * one), -1),
        torch.stack((SQRT15 * z, zero, SQRT15 * x), -1),
        torch.stack((SQRT15 * y, SQRT15 * x, zero), -1),
        torch.stack((-SQRT5 * x, 2 * SQRT5 * y, -SQRT5 * z), -1),
        torch.stack((zero, SQRT15 * z, SQRT15 * y), -1),
        torch.stack((-SQRT15 * x, zero, SQRT15 * z), -1),
    ), dim=1)
    return Y, dY


def _spline_lanes(spec: EdgeFeatureSpec, species: torch.Tensor, r: torch.Tensor):
    """Per edge and lane: the spline value and its derivative d/dr for channel g_c. Returns [E, C] twice."""
    inside = r < spec.r_max
    u = (torch.clamp(r, max=spec.r_max) - spec.r_min) / spec.step
    k = torch.clamp(torch.floor(u), 0, spec.knots - 2)
    t = (u - k).unsqueeze(-1)
    rows = species * (spec.knots - 1) + k.to(torch.int64)
    c = spec.table.to(r.dtype)[rows][:, :, spec.g_index]                                      # [E, 4, C]
    value = c[:, 0] + t * (c[:, 1] + t * (c[:, 2] + t * c[:, 3]))
    slope = (c[:, 1] + t * (2 * c[:, 2] + 3 * t * c[:, 3])) / spec.step
    return value, slope * inside.unsqueeze(-1).to(r.dtype)


def edge_feature_sum_reference(spec: EdgeFeatureSpec, vec, species, recv, weights, n_rows: int):
    """out[i, w, c] = sum_{e: recv_e = i} weights[e, w] f_e[c]. vec [E, 3], species/recv [E], weights [E, W]."""
    r = torch.linalg.vector_norm(vec, dim=-1)
    u = vec / r.clamp_min(1e-12).unsqueeze(-1)
    Y, _ = harmonics(u)
    value, _ = _spline_lanes(spec, species, r)
    f = spec.scale.to(vec.dtype) * value * Y[:, spec.y_index]                                  # [E, C]
    out = vec.new_zeros((n_rows, weights.shape[1], spec.width))
    out.index_add_(0, recv, weights.unsqueeze(-1) * f.unsqueeze(1))
    return out


def edge_feature_sum_backward_reference(spec: EdgeFeatureSpec, vec, species, recv, weights, grad_out):
    """Hand-written gradient of edge_feature_sum_reference with respect to vec and weights (the kernel's math).

    d f_c / d vec = scale_c [ spline'_c(r) Y_c u + spline_c(r) (dY_c/du - u (u . dY_c/du)) / r ],
    grad_vec_e = sum_c G_ec d f_c / d vec,   G_ec = sum_w grad_out[recv_e, w, c] weights[e, w],
    grad_weights[e, w] = sum_c grad_out[recv_e, w, c] f_c.
    """
    r = torch.linalg.vector_norm(vec, dim=-1)
    rr = r.clamp_min(1e-12).unsqueeze(-1)
    u = vec / rr
    Y, dY = harmonics(u)
    value, slope = _spline_lanes(spec, species, r)
    scale = spec.scale.to(vec.dtype)
    Yc, dYc = Y[:, spec.y_index], dY[:, spec.y_index]                                          # [E, C], [E, C, 3]
    g = grad_out[recv]                                                                          # [E, W, C]
    G = (g * weights.unsqueeze(-1)).sum(dim=1)                                                 # [E, C]
    tangential = dYc - u.unsqueeze(1) * (dYc * u.unsqueeze(1)).sum(-1, keepdim=True)             # [E, C, 3]
    dfdvec = scale.unsqueeze(-1) * (slope.unsqueeze(-1) * Yc.unsqueeze(-1) * u.unsqueeze(1)
                                    + value.unsqueeze(-1) * tangential / rr.unsqueeze(1))
    grad_vec = (G.unsqueeze(-1) * dfdvec).sum(dim=1)
    f = scale * value * Yc
    grad_weights = (g * f.unsqueeze(1)).sum(dim=-1)
    return grad_vec, grad_weights


class EdgeFusion(torch.nn.Module):
    uses_triton = True
    """The fused edge-feature sum as a module of the exported model: buffers for the lane map, the spline table shared
    with the model's RadialSplineTable. On CUDA it runs the Triton kernels (transformers_ace.fused_edges_triton);
    elsewhere the plain-PyTorch reference (differentiated by autograd), which is what the CPU tests exercise."""

    def __init__(self, fold, splines) -> None:
        super().__init__()
        spec = EdgeFeatureSpec(fold, splines)
        self.register_buffer("g_index", spec.g_index)
        self.register_buffer("y_index", spec.y_index)
        self.register_buffer("scale", spec.scale.to(splines.table.dtype))
        self.width = spec.width
        self.knots, self.r_min, self.r_max, self.step = spec.knots, spec.r_min, spec.r_max, spec.step
        object.__setattr__(self, "_splines", splines)          # the table lives on the spline module, not duplicated
        self.blocks = self._block_layout(fold, spec)

    @staticmethod
    def _block_layout(fold, spec):
        """(m0, m1, m2, s0, s1, s2) for the GPU kernel, which assumes the three blocks 0e, 1o, 2e in that order, each
        contiguous in the radial channels and in the outputs; verified lane by lane against the spec."""
        dims = [dim for _, _, dim in fold.output_blocks]
        if dims != [1, 3, 5]:
            raise ValueError(f"fused edge kernels need output blocks of dimension 1, 3, 5 (got {dims})")
        muls = [mul for mul, _, _ in fold.output_blocks]
        g_off, out_off, scales = 0, 0, []
        for l, (mul, dim) in enumerate(zip(muls, dims)):
            lanes = range(out_off, out_off + mul * dim)
            want_g = [g_off + (c - out_off) // dim for c in lanes]
            want_y = [l * l + (c - out_off) % dim for c in lanes]
            if spec.g_index[out_off:out_off + mul * dim].tolist() != want_g or \
                    spec.y_index[out_off:out_off + mul * dim].tolist() != want_y:
                raise ValueError("fused edge kernels need block-contiguous radial channels and outputs")
            block_scale = spec.scale[out_off:out_off + mul * dim]
            if float((block_scale - block_scale[0]).abs().max()) > 0:
                raise ValueError("fused edge kernels need one scale per block")
            scales.append(float(block_scale[0]))
            g_off += mul
            out_off += mul * dim
        return (*muls, *scales)

    def _spec(self) -> EdgeFeatureSpec:
        spec = EdgeFeatureSpec.__new__(EdgeFeatureSpec)
        spec.g_index, spec.y_index, spec.scale = self.g_index, self.y_index, self.scale
        spec.width, spec.knots, spec.r_min, spec.r_max, spec.step = self.width, self.knots, self.r_min, self.r_max, self.step
        spec.table = self._splines.table
        return spec

    def forward(self, vec, species, recv, weights, n_rows: int, skip_row: int = -1):
        """``skip_row``: an output row whose sums are discarded (the local-rows sink); its edges are skipped on CUDA
        (Tier 4.12) and that row is left at zero. -1: none."""
        if vec.is_cuda and getattr(self, "csr", False):
            # Tier 4.8: receiver-major kernel, no atomics. Needs edges sorted by receiver (LAMMPS's order; the pair
            # style refuses packages marked sorted_receivers when its list is not).
            from transformers_ace.fused_edges_triton import edge_feature_sum_csr

            table = self._splines.table.to(vec.dtype)
            m0, m1, m2, s0, s1, s2 = self.blocks
            # Row pointers from per-row counts (exact int64; Inductor's searchsorted lowering refused a view input).
            counts = torch.zeros(int(n_rows), device=recv.device, dtype=torch.int64)
            counts = counts.scatter_add(0, recv.to(torch.int64), torch.ones_like(recv, dtype=torch.int64))
            row_ptr = torch.cat((counts.new_zeros(1), torch.cumsum(counts, 0)))
            return edge_feature_sum_csr(vec.contiguous(), species.contiguous(), recv.contiguous(), row_ptr,
                                        weights.contiguous(), table.contiguous(), int(n_rows), int(self.knots),
                                        float(self.r_min), float(self.step), float(self.r_max), m0, m1, m2, s0, s1, s2)
        if vec.is_cuda:
            from transformers_ace.fused_edges_triton import edge_feature_sum

            table = self._splines.table.to(vec.dtype)
            m0, m1, m2, s0, s1, s2 = self.blocks
            return edge_feature_sum(vec.contiguous(), species.contiguous(), recv.contiguous(), weights.contiguous(),
                                    table.contiguous(), int(n_rows), int(self.knots), float(self.r_min),
                                    float(self.step), float(self.r_max), m0, m1, m2, s0, s1, s2, int(skip_row))
        return edge_feature_sum_reference(self._spec(), vec, species, recv, weights, n_rows)
