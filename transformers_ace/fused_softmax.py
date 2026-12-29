"""Fused cutoff softmax of the strict-local attention (Tier 6 G-2, 2026-11-24); CUDA only.

flashace.model._segment_cutoff_softmax computes, per receiver i, head h and edge e = (j -> i),

    alpha_e = c_e exp(l_e - m_i) / max(S_i, 1e-12),   S_i = exp(-m_i) + sum_{e -> i} c_e exp(l_e - m_i),
    m_i = max(0, max_{e -> i} l_e)                      (the 0 is the unit null channel; the shift is exact)

with torch segment ops: about ten passes over the [E, H] logits in the exported program, forward and backward, about
0.7 ms per MD step for water (tier5_symmetric_cg/README.md, section G). Here three edge kernels do the forward
(segment max; segment sum; normalisation) and two the backward, with the exact derivatives
    G_i = sum_e alpha_e g_e  (only where S_i >= 1e-12; otherwise the clamp makes the denominator a constant),
    dL/dl_e = alpha_e (g_e - G_i),    dL/dc_e = sum_h exp(l_e - m_i) / max(S_i, 1e-12) (g_e - G_i).
The shift m_i drops out of alpha analytically, so no gradient flows through it (autograd's path through the max cancels
to round-off; with the clamp active it does not cancel exactly, a case without attention weight, S_i < 1e-12).
Not the same as the reference in one corner (2026-12-25): flashace.model now centres on the largest c_e exp(l_e) instead
of the largest exp(l_e). The two agree to round-off unless one logit exceeds 0 and all others of its receiver by more
than 27.6 while that bond has c_e below 1e-12, i.e. within about 2e-4 A of the cutoff; the clamp then takes weight from the
receiver's other bonds here and not there. No released model has logits of that size. The kernels keep the old formula
until the new one has been written and tested on a GPU.
Segment reductions: the block's first and last receivers are reduced in the block and written with one atomic each;
any receiver in between uses per-edge atomics. Exact for any edge order. Registered with torch.library.triton_op.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

EPS = 1e-12
BLOCK_SM = 64
# G-2b (2026-11-24): (64 edges, 1 warp) for every kernel. pc38, tools/speed/bench_fused_softmax.py, water size (1.08 M
# edges, 2 heads, 93 per receiver): the five kernels 268 us against 538 us at the default 4 warps (the G-2 package, which
# measured no MD gain). At the CsPbI3 size (19 per receiver) the sweep was bimodal (the same kernel at ~20 or ~65 us,
# clock states); (64, 1) sat at the ~20 us floor for every kernel there.
WARPS_SM = 1


@triton.jit
def _segments(i, em):
    i_first = tl.min(tl.where(em, i, 2147483647), axis=0)
    i_last = tl.max(tl.where(em, i, -1), axis=0)
    is_first = em & (i == i_first)
    is_last = em & (i == i_last) & (i != i_first)
    is_mid = em & (i != i_first) & (i != i_last)
    any_f = tl.max(is_first.to(tl.int32), axis=0) > 0
    any_l = tl.max(is_last.to(tl.int32), axis=0) > 0
    return i_first, i_last, is_first, is_last, is_mid, any_f, any_l


@triton.jit
def _sm_max(logits, recv, mx, n_edges, H: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    em = e < n_edges
    i = tl.load(recv + e, mask=em, other=0)
    i_first, i_last, is_first, is_last, is_mid, any_f, any_l = _segments(i, em)
    for h in tl.static_range(H):
        l = tl.load(logits + e * H + h, mask=em, other=0.0)
        tl.atomic_max(mx + i_first * H + h, tl.max(tl.where(is_first, l, float("-inf")), axis=0), mask=any_f)
        tl.atomic_max(mx + i_last * H + h, tl.max(tl.where(is_last, l, float("-inf")), axis=0), mask=any_l)
        tl.atomic_max(mx + i * H + h, l, mask=is_mid)


@triton.jit
def _sm_sum(logits, cut, recv, mx, ssum, n_edges, H: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    em = e < n_edges
    i = tl.load(recv + e, mask=em, other=0)
    c = tl.load(cut + e, mask=em, other=0.0)
    i_first, i_last, is_first, is_last, is_mid, any_f, any_l = _segments(i, em)
    for h in tl.static_range(H):
        l = tl.load(logits + e * H + h, mask=em, other=0.0)
        u = tl.where(em, c * tl.exp(l - tl.load(mx + i * H + h, mask=em, other=0.0)), 0.0)
        tl.atomic_add(ssum + i_first * H + h, tl.sum(tl.where(is_first, u, 0.0), axis=0), mask=any_f)
        tl.atomic_add(ssum + i_last * H + h, tl.sum(tl.where(is_last, u, 0.0), axis=0), mask=any_l)
        tl.atomic_add(ssum + i * H + h, u, mask=is_mid)


@triton.jit
def _sm_norm(logits, cut, recv, mx, ssum, alpha, n_edges, H: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    em = e < n_edges
    i = tl.load(recv + e, mask=em, other=0)
    c = tl.load(cut + e, mask=em, other=0.0)
    for h in tl.static_range(H):
        l = tl.load(logits + e * H + h, mask=em, other=0.0)
        m = tl.load(mx + i * H + h, mask=em, other=0.0)
        s = tl.maximum(tl.load(ssum + i * H + h, mask=em, other=1.0), 1e-12)
        tl.store(alpha + e * H + h, c * tl.exp(l - m) / s, mask=em)


@triton.jit
def _sm_bwd_g(alpha, g, recv, gsum, n_edges, H: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    em = e < n_edges
    i = tl.load(recv + e, mask=em, other=0)
    i_first, i_last, is_first, is_last, is_mid, any_f, any_l = _segments(i, em)
    for h in tl.static_range(H):
        v = tl.load(alpha + e * H + h, mask=em, other=0.0) * tl.load(g + e * H + h, mask=em, other=0.0)
        tl.atomic_add(gsum + i_first * H + h, tl.sum(tl.where(is_first, v, 0.0), axis=0), mask=any_f)
        tl.atomic_add(gsum + i_last * H + h, tl.sum(tl.where(is_last, v, 0.0), axis=0), mask=any_l)
        tl.atomic_add(gsum + i * H + h, v, mask=is_mid)


@triton.jit
def _sm_bwd_e(logits, cut, recv, mx, ssum, alpha, g, gsum, dl, dc, n_edges, H: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    em = e < n_edges
    i = tl.load(recv + e, mask=em, other=0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for h in tl.static_range(H):
        l = tl.load(logits + e * H + h, mask=em, other=0.0)
        m = tl.load(mx + i * H + h, mask=em, other=0.0)
        s = tl.load(ssum + i * H + h, mask=em, other=1.0)
        cross = tl.where(s >= 1e-12, tl.load(gsum + i * H + h, mask=em, other=0.0), 0.0)
        diff = tl.load(g + e * H + h, mask=em, other=0.0) - cross
        tl.store(dl + e * H + h, tl.load(alpha + e * H + h, mask=em, other=0.0) * diff, mask=em)
        acc += tl.exp(l - m) / tl.maximum(s, 1e-12) * diff
    tl.store(dc + e, tl.where(em, acc, 0.0), mask=em)


def _grid(n):
    return (max(1, triton.cdiv(n, BLOCK_SM)),)


@triton_op("trace_aot::cutoff_softmax", mutates_args={})
def cutoff_softmax(logits: torch.Tensor, recv: torch.Tensor, cut: torch.Tensor,
                   num_nodes: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (alpha [E, H], m [N, H], S [N, H]); m and S are saved for the backward."""
    n_edges, heads = logits.shape
    mx = logits.new_zeros((num_nodes, heads))                    # include_self with zeros: the null channel's logit
    wrap_triton(_sm_max)[_grid(n_edges)](logits, recv, mx, n_edges, H=heads, BLOCK=BLOCK_SM, num_warps=WARPS_SM)
    ssum = torch.exp(-mx)
    wrap_triton(_sm_sum)[_grid(n_edges)](logits, cut, recv, mx, ssum, n_edges, H=heads, BLOCK=BLOCK_SM, num_warps=WARPS_SM)
    alpha = torch.empty_like(logits)
    wrap_triton(_sm_norm)[_grid(n_edges)](logits, cut, recv, mx, ssum, alpha, n_edges, H=heads, BLOCK=BLOCK_SM, num_warps=WARPS_SM)
    return alpha, mx, ssum


@triton_op("trace_aot::cutoff_softmax_backward", mutates_args={})
def cutoff_softmax_backward(logits: torch.Tensor, recv: torch.Tensor, cut: torch.Tensor, mx: torch.Tensor,
                            ssum: torch.Tensor, alpha: torch.Tensor,
                            g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n_edges, heads = logits.shape
    gsum = torch.zeros_like(mx)
    wrap_triton(_sm_bwd_g)[_grid(n_edges)](alpha, g, recv, gsum, n_edges, H=heads, BLOCK=BLOCK_SM, num_warps=WARPS_SM)
    dl = torch.empty_like(logits)
    dc = torch.empty_like(cut)
    wrap_triton(_sm_bwd_e)[_grid(n_edges)](logits, cut, recv, mx, ssum, alpha, g, gsum, dl, dc, n_edges, H=heads,
                                           BLOCK=BLOCK_SM, num_warps=WARPS_SM)
    return dl, dc


def _setup(ctx, inputs, output):
    logits, recv, cut, _ = inputs
    alpha, mx, ssum = output
    ctx.save_for_backward(logits, recv, cut, mx, ssum, alpha)


def _backward(ctx, g_alpha, g_mx, g_ssum):
    logits, recv, cut, mx, ssum, alpha = ctx.saved_tensors
    if g_alpha is None:
        return None, None, None, None
    dl, dc = cutoff_softmax_backward(logits, recv, cut, mx, ssum, alpha, g_alpha.contiguous())
    return dl, None, dc, None


cutoff_softmax.register_autograd(_backward, setup_context=_setup)


def fused_cutoff_softmax(logits: torch.Tensor, recv: torch.Tensor, cut: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Drop-in for flashace.model._segment_cutoff_softmax on CUDA (float32 logits; returns alpha in logits' dtype)."""
    alpha, _, _ = cutoff_softmax(logits.float().contiguous(), recv.contiguous(), cut.float().contiguous(), int(num_nodes))
    return alpha.to(logits.dtype)
