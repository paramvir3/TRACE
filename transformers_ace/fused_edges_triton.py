"""Triton kernels of the fused edge-feature sum (inference-speed Tier 4.3a, v2, 2026-11-19); CUDA only.

Same math as transformers_ace.fused_edges.edge_feature_sum_reference / ..._backward_reference, organised by irrep block:
the radial splines are evaluated once per edge for the 0e, 1o and 2e blocks (M0, M1, M2 channels), and the features are
f_0[w] = s0 g_0[w], f_1[w, m] = s1 g_1[w] Y_1[m], f_2[w, m] = s2 g_2[w] Y_2[m] (s_l = path weight / sqrt(2l + 1)).

The backward contracts the per-receiver gradient G (weighted by the edge weights) to 9 numbers per edge,
H_l[m] = sum_w G_l[w, m] s_l g_l[w] and H'_l[m] = sum_w G_l[w, m] s_l g'_l[w], and returns
grad_vec = A u + (B - u (u . B)) / r with A = sum_lm H'_l[m] Y_l[m] and B = sum_lm H_l[m] dY_l[m]/du.
v1 (one lane per output channel, 9-way harmonic selection) took 3.5 ms per backward call at 10k atoms (measured);
this version is written to avoid that.

Registered with torch.library.triton_op (kept as kernels by make_fx and AOTInductor), backward via register_autograd;
use with torch.autograd.grad, not torch.func transforms.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

S3 = tl.constexpr(1.7320508075688772)
S5 = tl.constexpr(2.23606797749979)
S15 = tl.constexpr(3.872983346207417)
BLOCK_E = 64
# Tier 4.9 (2026-11-19): (edges per program, warps) by kernel and weight columns W, from sweeps on pc10 at the 10k
# CsPbI3 (195,584 edges) and 11.7k water (1,083,392 edges) sizes (tools/speed/bench_fused_kernel.py). The 4.3a default
# (64 edges, 4 warps) cost water 4.23 ms in the W = 2 forward against 2.44 ms here.
LAUNCH_FWD = {1: (16, 2), 2: (16, 2)}
LAUNCH_BWD = {1: (32, 2), 2: (16, 1)}
import os as _os

ENDS_MIN_DEGREE = int(_os.environ.get("TRACE_EDGE_ENDS_MIN_DEGREE", "32"))
# Tier 4.12: skip sink-row edges in the forward only in the plain kernel (the block-end kernel already sums a block's
# padding edges into one atomic; there the skip measured 0.35 ms slower on water). Backward skip: off by default
# (pc38, model call with LAMMPS padding: CsPbI3 10k 3.85 vs 3.84 ms, water 9.91 vs 9.52 ms); TRACE_EDGE_SKIP_BWD=1.
SKIP_BWD = _os.environ.get("TRACE_EDGE_SKIP_BWD", "0") == "1"

# Tier 4.6: one atomic per run of equal receivers via a segmented scan. MEASURED LOSS (pc38, 2026-11-19, ab38 C vs B):
# CsPbI3 10k 4.44 -> 5.06 ms, water 11.7k 15.19 -> 17.05 ms; the in-block scan costs more than the atomics it saves.
# Off by default (the 4.3a kernel, one atomic per edge); TRACE_EDGE_SEGMENTED=1 turns it on.
SEGMENTED = _os.environ.get("TRACE_EDGE_SEGMENTED", "0") == "1"


@triton.jit
def _geometry(vec, species, e, em, knots, r_min, step, r_max):
    x = tl.load(vec + 3 * e + 0, mask=em, other=1.0)
    y = tl.load(vec + 3 * e + 1, mask=em, other=0.0)
    z = tl.load(vec + 3 * e + 2, mask=em, other=0.0)
    r = tl.sqrt(x * x + y * y + z * z)
    rinv = 1.0 / tl.maximum(r, 1e-12)
    u = (tl.minimum(r, r_max) - r_min) / step
    k = tl.minimum(tl.maximum(tl.floor(u), 0.0), knots - 2.0)
    s = tl.load(species + e, mask=em, other=0)
    row = s * (knots - 1) + k.to(tl.int64)
    return x * rinv, y * rinv, z * rinv, r, rinv, u - k, row


@triton.jit
def _spline(table, row, em, t, r, r_max, step, F_TOTAL, OFF: tl.constexpr, M: tl.constexpr, P: tl.constexpr):
    w = tl.arange(0, P)
    m2 = em[:, None] & (w < M)[None, :]
    base = (row[:, None] * 4) * F_TOTAL + OFF + w[None, :]
    c0 = tl.load(table + base, mask=m2, other=0.0)
    c1 = tl.load(table + base + F_TOTAL, mask=m2, other=0.0)
    c2 = tl.load(table + base + 2 * F_TOTAL, mask=m2, other=0.0)
    c3 = tl.load(table + base + 3 * F_TOTAL, mask=m2, other=0.0)
    tt = t[:, None]
    value = c0 + tt * (c1 + tt * (c2 + tt * c3))
    slope = tl.where((r < r_max)[:, None], (c1 + tt * (2.0 * c2 + 3.0 * tt * c3)) / step, 0.0)
    return value, slope, w, m2


@triton.jit
def _harmonics(ux, uy, uz):
    m4 = tl.arange(0, 4)[None, :]
    X, Y, Z = ux[:, None], uy[:, None], uz[:, None]
    y1 = tl.where(m4 == 0, S3 * X, tl.where(m4 == 1, S3 * Y, tl.where(m4 == 2, S3 * Z, 0.0)))
    m8 = tl.arange(0, 8)[None, :]
    y2 = tl.where(m8 == 0, S15 * X * Z, tl.where(m8 == 1, S15 * X * Y, tl.where(
        m8 == 2, S5 * (Y * Y - 0.5 * (X * X + Z * Z)), tl.where(m8 == 3, S15 * Y * Z, tl.where(
            m8 == 4, 0.5 * S15 * (Z * Z - X * X), 0.0)))))
    return y1, y2


@triton.jit
def _seg_combine(va, fa, vb, fb):
    return tl.where(fb, vb, va + vb), fa | fb


@triton.jit
def _segsum(values, start):
    """Inclusive segmented sum along axis 0; segments begin where ``start`` [BLOCK] is true."""
    flags = tl.broadcast_to(start[:, None], values.shape)
    summed, _ = tl.associative_scan((values, flags), 0, _seg_combine)
    return summed


@triton.jit
def _sum_add(out, sel, row, v0, v1, v2, w0, w1, w2, h, W: tl.constexpr, C: tl.constexpr, M0: tl.constexpr,
             M1: tl.constexpr, M2: tl.constexpr):
    """Add the selected edges' features, summed in the block, to output row ``row`` (one atomic per channel)."""
    any_sel = tl.max(sel.to(tl.int32), axis=0) > 0
    s0 = tl.sum(tl.where(sel[:, None], v0, 0.0), axis=0)
    s1 = tl.sum(tl.where(sel[:, None, None], v1, 0.0), axis=0)
    s2 = tl.sum(tl.where(sel[:, None, None], v2, 0.0), axis=0)
    a4 = tl.arange(0, 4)[None, :]
    a8 = tl.arange(0, 8)[None, :]
    ro = (row * W + h) * C
    tl.atomic_add(out + ro + w0, s0, mask=(w0 < M0) & any_sel)
    tl.atomic_add(out + ro + M0 + w1[:, None] * 3 + a4, s1, mask=(w1 < M1)[:, None] & (a4 < 3) & any_sel)
    tl.atomic_add(out + ro + M0 + 3 * M1 + w2[:, None] * 5 + a8, s2, mask=(w2 < M2)[:, None] & (a8 < 5) & any_sel)


@triton.jit
def _fwd(vec, species, recv, weights, table, out, n_edges, skip_row, F_TOTAL, knots, consts,
         M0: tl.constexpr, M1: tl.constexpr, M2: tl.constexpr, P0: tl.constexpr, P1: tl.constexpr,
         P2: tl.constexpr, W: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr, SEGMENTED: tl.constexpr = True,
         ENDS: tl.constexpr = False, SKIP: tl.constexpr = False):
    # The six float constants come as one float32 tensor: AOTInductor types Python float arguments as fp64, which on
    # this GPU runs at ~1/64 of the fp32 rate and promoted the whole kernel (measured 2026-11-19: backward 2.7 ms in
    # the package vs 0.15 ms eager).
    r_min, step, r_max = tl.load(consts + 0), tl.load(consts + 1), tl.load(consts + 2)
    s0, s1, s2 = tl.load(consts + 3), tl.load(consts + 4), tl.load(consts + 5)
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    em = e < n_edges
    # Tier 4.12 (2026-11-20): edges into the discarded sink row (padding, receivers beyond local_rows) are skipped:
    # their sums are never used, and as padding they all target one row, where their atomics serialised.
    if SKIP:
        em = em & (tl.load(recv + e, mask=em, other=0) != skip_row)
    ux, uy, uz, r, rinv, t, row = _geometry(vec, species, e, em, knots, r_min, step, r_max)
    g0, d0, w0, k0 = _spline(table, row, em, t, r, r_max, step, F_TOTAL, 0, M0, P0)
    g1, d1, w1, k1 = _spline(table, row, em, t, r, r_max, step, F_TOTAL, M0, M1, P1)
    g2, d2, w2, k2 = _spline(table, row, em, t, r, r_max, step, F_TOTAL, M0 + M1, M2, P2)
    y1, y2 = _harmonics(ux, uy, uz)
    f0 = s0 * g0
    f1 = s1 * g1[:, :, None] * y1[:, None, :]
    f2 = s2 * g2[:, :, None] * y2[:, None, :]
    m4 = tl.arange(0, 4)[None, None, :]
    m8 = tl.arange(0, 8)[None, None, :]
    k1 = k1[:, :, None] & (m4 < 3)
    k2 = k2[:, :, None] & (m8 < 5)
    i = tl.load(recv + e, mask=em, other=0)
    if SEGMENTED:
        # Tier 4.6 (2026-11-19): sum runs of equal receivers inside the block with a segmented scan, then one atomic
        # per run (at its last edge). Exact for any edge order; with LAMMPS's receiver-grouped edges it removes
        # almost every atomic (water: ~93 edges per receiver).
        nxt = tl.load(recv + e + 1, mask=em & (e + 1 < n_edges), other=-1)
        last = (i != nxt) | (tl.arange(0, BLOCK) == BLOCK - 1)
        prev = tl.load(recv + e - 1, mask=em & (e > 0), other=-1)
        start = (i != prev) | (tl.arange(0, BLOCK) == 0)
        for h in tl.static_range(W):
            wt = tl.load(weights + e * W + h, mask=em, other=0.0)
            row_out = (i * W + h) * C
            v0 = _segsum(wt[:, None] * f0, start)
            v1 = tl.reshape(_segsum(tl.reshape(wt[:, None, None] * f1, (BLOCK, P1 * 4)), start), (BLOCK, P1, 4))
            v2 = tl.reshape(_segsum(tl.reshape(wt[:, None, None] * f2, (BLOCK, P2 * 8)), start), (BLOCK, P2, 8))
            tl.atomic_add(out + row_out[:, None] + w0[None, :], v0, mask=k0 & last[:, None])
            tl.atomic_add(out + row_out[:, None, None] + M0 + w1[None, :, None] * 3 + m4, v1,
                          mask=k1 & last[:, None, None])
            tl.atomic_add(out + row_out[:, None, None] + M0 + 3 * M1 + w2[None, :, None] * 5 + m8, v2,
                          mask=k2 & last[:, None, None])
    elif ENDS:
        # Tier 4.11 (2026-11-20): the edges of the block's first and last receivers are summed in the block (one
        # reduction each) and written with one atomic per channel; edges of any receiver in between keep per-edge
        # atomics. Exact for any edge order; with receiver-grouped edges almost every edge falls in the two sums.
        i_first = tl.min(tl.where(em, i, 2147483647), axis=0)
        i_last = tl.max(tl.where(em, i, -1), axis=0)
        is_first = em & (i == i_first)
        is_last = em & (i == i_last) & (i != i_first)
        is_mid = em & (i != i_first) & (i != i_last)
        for h in tl.static_range(W):
            wt = tl.load(weights + e * W + h, mask=em, other=0.0)
            v0 = wt[:, None] * f0
            v1 = wt[:, None, None] * f1
            v2 = wt[:, None, None] * f2
            _sum_add(out, is_first, i_first, v0, v1, v2, w0, w1, w2, h, W, C, M0, M1, M2)
            _sum_add(out, is_last, i_last, v0, v1, v2, w0, w1, w2, h, W, C, M0, M1, M2)
            row_out = (i * W + h) * C
            tl.atomic_add(out + row_out[:, None] + w0[None, :], v0, mask=k0 & is_mid[:, None])
            tl.atomic_add(out + row_out[:, None, None] + M0 + w1[None, :, None] * 3 + m4, v1,
                          mask=k1 & is_mid[:, None, None])
            tl.atomic_add(out + row_out[:, None, None] + M0 + 3 * M1 + w2[None, :, None] * 5 + m8, v2,
                          mask=k2 & is_mid[:, None, None])
    else:
        for h in tl.static_range(W):
            wt = tl.load(weights + e * W + h, mask=em, other=0.0)
            row_out = (i * W + h) * C
            tl.atomic_add(out + row_out[:, None] + w0[None, :], wt[:, None] * f0, mask=k0)
            tl.atomic_add(out + row_out[:, None, None] + M0 + w1[None, :, None] * 3 + m4, wt[:, None, None] * f1,
                          mask=k1)
            tl.atomic_add(out + row_out[:, None, None] + M0 + 3 * M1 + w2[None, :, None] * 5 + m8,
                          wt[:, None, None] * f2, mask=k2)


@triton.jit
def _fwd_csr(vec, species, row_ptr, weights, table, out, F_TOTAL, knots, consts,
             M0: tl.constexpr, M1: tl.constexpr, M2: tl.constexpr, P0: tl.constexpr, P1: tl.constexpr,
             P2: tl.constexpr, W: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    """Tier 4.8 (2026-11-19): receiver-major forward, no atomics. MEASURED LOSS, opt-in only (--csr-edges): pc10,
    q47: model CsPbI3 10k 4.41 -> 5.35 ms, water 15.07 -> 15.37 ms (this kernel 2.11 / 5.63 ms per two calls vs the
    atomic kernel's 0.91 / 5.31): the atomics were not the cost. Edges sorted by receiver; row i owns edges
    row_ptr[i] .. row_ptr[i + 1]. One program per row loops over its edges in blocks and sums with tl.dot (IEEE fp32)
    of the weights' transpose [16, BLOCK] (W columns, zero-padded to 16) and the features [BLOCK, K]; one store per
    row. Deterministic: the order of additions is fixed."""
    r_min, step, r_max = tl.load(consts + 0), tl.load(consts + 1), tl.load(consts + 2)
    s0, s1, s2 = tl.load(consts + 3), tl.load(consts + 4), tl.load(consts + 5)
    row = tl.program_id(0)
    start = tl.load(row_ptr + row)
    end = tl.load(row_ptr + row + 1)
    hp = tl.arange(0, 16)
    acc0 = tl.zeros((16, P0), dtype=tl.float32)
    acc1 = tl.zeros((16, P1 * 4), dtype=tl.float32)
    acc2 = tl.zeros((16, P2 * 8), dtype=tl.float32)
    for e0 in range(start, end, BLOCK):
        e = e0 + tl.arange(0, BLOCK)
        em = e < end
        ux, uy, uz, r, rinv, t, srow = _geometry(vec, species, e, em, knots, r_min, step, r_max)
        g0, d0, w0, k0 = _spline(table, srow, em, t, r, r_max, step, F_TOTAL, 0, M0, P0)
        g1, d1, w1, k1 = _spline(table, srow, em, t, r, r_max, step, F_TOTAL, M0, M1, P1)
        g2, d2, w2, k2 = _spline(table, srow, em, t, r, r_max, step, F_TOTAL, M0 + M1, M2, P2)
        y1, y2 = _harmonics(ux, uy, uz)
        f0 = tl.where(k0, s0 * g0, 0.0)
        f1 = tl.reshape(s1 * g1[:, :, None] * y1[:, None, :], (BLOCK, P1 * 4))
        f2 = tl.reshape(s2 * g2[:, :, None] * y2[:, None, :], (BLOCK, P2 * 8))
        wt = tl.load(weights + e[None, :] * W + hp[:, None], mask=em[None, :] & (hp < W)[:, None], other=0.0)
        acc0 += tl.dot(wt, f0, input_precision="ieee")
        acc1 += tl.dot(wt, f1, input_precision="ieee")
        acc2 += tl.dot(wt, f2, input_precision="ieee")
    w0 = tl.arange(0, P0)
    w1 = tl.arange(0, P1)
    w2 = tl.arange(0, P2)
    m4 = tl.arange(0, 4)
    m8 = tl.arange(0, 8)
    base = (row * W + hp) * C                                                            # [16]
    hm = hp < W
    tl.store(out + base[:, None] + w0[None, :], acc0, mask=hm[:, None] & (w0 < M0)[None, :])
    a1 = tl.reshape(acc1, (16, P1, 4))
    tl.store(out + base[:, None, None] + M0 + w1[None, :, None] * 3 + m4[None, None, :], a1,
             mask=hm[:, None, None] & (w1 < M1)[None, :, None] & (m4 < 3)[None, None, :])
    a2 = tl.reshape(acc2, (16, P2, 8))
    tl.store(out + base[:, None, None] + M0 + 3 * M1 + w2[None, :, None] * 5 + m8[None, None, :], a2,
             mask=hm[:, None, None] & (w2 < M2)[None, :, None] & (m8 < 5)[None, None, :])


@triton.jit
def _pick(h, m, k):
    return tl.sum(tl.where(m == k, h, 0.0), axis=1)


@triton.jit
def _bwd(vec, species, recv, weights, table, grad_out, grad_vec, grad_w, n_edges, skip_row, F_TOTAL, knots, consts,
         M0: tl.constexpr, M1: tl.constexpr, M2: tl.constexpr, P0: tl.constexpr, P1: tl.constexpr,
         P2: tl.constexpr, W: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr, SKIP: tl.constexpr = False):
    # The six float constants come as one float32 tensor: AOTInductor types Python float arguments as fp64, which on
    # this GPU runs at ~1/64 of the fp32 rate and promoted the whole kernel (measured 2026-11-19: backward 2.7 ms in
    # the package vs 0.15 ms eager).
    r_min, step, r_max = tl.load(consts + 0), tl.load(consts + 1), tl.load(consts + 2)
    s0, s1, s2 = tl.load(consts + 3), tl.load(consts + 4), tl.load(consts + 5)
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = e < n_edges
    # Tier 4.12: sink-row edges get exact zero gradients (the sink row's energy is masked, so its gradient is zero).
    if SKIP:
        em = valid & (tl.load(recv + e, mask=valid, other=0) != skip_row)
    else:
        em = valid
    ux, uy, uz, r, rinv, t, row = _geometry(vec, species, e, em, knots, r_min, step, r_max)
    g0, d0, w0, k0 = _spline(table, row, em, t, r, r_max, step, F_TOTAL, 0, M0, P0)
    g1, d1, w1, k1 = _spline(table, row, em, t, r, r_max, step, F_TOTAL, M0, M1, P1)
    g2, d2, w2, k2 = _spline(table, row, em, t, r, r_max, step, F_TOTAL, M0 + M1, M2, P2)
    y1, y2 = _harmonics(ux, uy, uz)
    m4 = tl.arange(0, 4)[None, None, :]
    m8 = tl.arange(0, 8)[None, None, :]
    k1 = k1[:, :, None] & (m4 < 3)
    k2 = k2[:, :, None] & (m8 < 5)
    f0 = s0 * g0
    f1 = s1 * g1[:, :, None] * y1[:, None, :]
    f2 = s2 * g2[:, :, None] * y2[:, None, :]
    i = tl.load(recv + e, mask=em, other=0)
    G0 = tl.zeros((BLOCK, P0), dtype=tl.float32)
    G1 = tl.zeros((BLOCK, P1, 4), dtype=tl.float32)
    G2 = tl.zeros((BLOCK, P2, 8), dtype=tl.float32)
    for h in tl.static_range(W):
        wt = tl.load(weights + e * W + h, mask=em, other=0.0)
        row_out = (i * W + h) * C
        o0 = tl.load(grad_out + row_out[:, None] + w0[None, :], mask=k0, other=0.0)
        o1 = tl.load(grad_out + row_out[:, None, None] + M0 + w1[None, :, None] * 3 + m4, mask=k1, other=0.0)
        o2 = tl.load(grad_out + row_out[:, None, None] + M0 + 3 * M1 + w2[None, :, None] * 5 + m8, mask=k2, other=0.0)
        G0 += o0 * wt[:, None]
        G1 += o1 * wt[:, None, None]
        G2 += o2 * wt[:, None, None]
        gw = tl.sum(o0 * f0, axis=1) + tl.sum(tl.sum(o1 * f1, axis=2), axis=1) + tl.sum(tl.sum(o2 * f2, axis=2), axis=1)
        tl.store(grad_w + e * W + h, tl.where(em, gw, 0.0), mask=valid)
    # A = sum H'_l[m] Y_l[m] (Y_0 = 1);  H_l[m] for B = sum H_l[m] dY_l/du
    a = tl.sum(G0 * (s0 * d0), axis=1)
    hp1 = tl.sum(G1 * (s1 * d1)[:, :, None], axis=1)                 # [BLOCK, 4]
    hp2 = tl.sum(G2 * (s2 * d2)[:, :, None], axis=1)                 # [BLOCK, 8]
    a += tl.sum(hp1 * y1, axis=1) + tl.sum(hp2 * y2, axis=1)
    h1 = tl.sum(G1 * (s1 * g1)[:, :, None], axis=1)
    h2 = tl.sum(G2 * (s2 * g2)[:, :, None], axis=1)
    n4 = tl.arange(0, 4)[None, :]
    n8 = tl.arange(0, 8)[None, :]
    h10, h11, h12 = _pick(h1, n4, 0), _pick(h1, n4, 1), _pick(h1, n4, 2)
    h20, h21, h22, h23, h24 = _pick(h2, n8, 0), _pick(h2, n8, 1), _pick(h2, n8, 2), _pick(h2, n8, 3), _pick(h2, n8, 4)
    bx = S3 * h10 + S15 * (h20 * uz + h21 * uy) - S5 * h22 * ux - S15 * h24 * ux
    by = S3 * h11 + S15 * h21 * ux + 2.0 * S5 * h22 * uy + S15 * h23 * uz
    bz = S3 * h12 + S15 * h20 * ux - S5 * h22 * uz + S15 * h23 * uy + S15 * h24 * uz
    udotb = ux * bx + uy * by + uz * bz
    tl.store(grad_vec + 3 * e + 0, tl.where(em, a * ux + (bx - ux * udotb) * rinv, 0.0), mask=valid)
    tl.store(grad_vec + 3 * e + 1, tl.where(em, a * uy + (by - uy * udotb) * rinv, 0.0), mask=valid)
    tl.store(grad_vec + 3 * e + 2, tl.where(em, a * uz + (bz - uz * udotb) * rinv, 0.0), mask=valid)


def _params(like, *values):
    return torch.tensor(values, dtype=torch.float32, device=like.device)


def _pads(m0, m1, m2):
    return tuple(triton.next_power_of_2(max(1, m)) for m in (m0, m1, m2))


@triton_op("trace_aot::edge_feature_sum", mutates_args={})
def edge_feature_sum(vec: torch.Tensor, species: torch.Tensor, recv: torch.Tensor, weights: torch.Tensor,
                     table: torch.Tensor, n_rows: int, knots: int, r_min: float, step: float, r_max: float,
                     m0: int, m1: int, m2: int, s0: float, s1: float, s2: float, skip_row: int = -1) -> torch.Tensor:
    n_edges, n_w, n_c = vec.shape[0], weights.shape[1], m0 + 3 * m1 + 5 * m2
    out = vec.new_zeros((n_rows, n_w, n_c))
    p0, p1, p2 = _pads(m0, m1, m2)
    # Tier 4.11: dense neighbourhoods (>= ENDS_MIN_DEGREE edges per output row, fixed when the program is exported)
    # use the first/last-receiver block sums. Swept on pc10 (tools/speed/bench_ends.py): water size (42-93 edges per
    # row) W = 1 1.303 -> 0.872 ms, W = 2 2.425 -> 1.756 ms at (32, 1); CsPbI3 size (19 per row) it loses
    # (0.233 vs 0.240, 0.400 vs 0.415 ms), so there the plain kernel stays.
    ends = (not SEGMENTED) and n_edges >= ENDS_MIN_DEGREE * n_rows
    block, warps = (32, 1) if ends else LAUNCH_FWD.get(n_w, (BLOCK_E, 4))
    wrap_triton(_fwd)[(triton.cdiv(n_edges, block),)](
        vec, species, recv, weights, table, out, n_edges, skip_row, table.shape[-1], knots,
        _params(vec, r_min, step, r_max, s0, s1, s2), M0=m0, M1=m1, M2=m2, P0=p0, P1=p1, P2=p2, W=n_w, C=n_c, BLOCK=block,
        SEGMENTED=SEGMENTED, ENDS=ends, SKIP=(skip_row >= 0 and not ends), num_warps=warps)
    return out


@triton_op("trace_aot::edge_feature_sum_backward", mutates_args={})
def edge_feature_sum_backward(vec: torch.Tensor, species: torch.Tensor, recv: torch.Tensor, weights: torch.Tensor,
                              table: torch.Tensor, grad_out: torch.Tensor, knots: int, r_min: float, step: float,
                              r_max: float, m0: int, m1: int, m2: int, s0: float, s1: float,
                              s2: float, skip_row: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    n_edges, n_w, n_c = vec.shape[0], weights.shape[1], m0 + 3 * m1 + 5 * m2
    grad_vec, grad_w = torch.empty_like(vec), torch.empty_like(weights)
    p0, p1, p2 = _pads(m0, m1, m2)
    block, warps = LAUNCH_BWD.get(n_w, (BLOCK_E, 4))
    wrap_triton(_bwd)[(triton.cdiv(n_edges, block),)](
        vec, species, recv, weights, table, grad_out, grad_vec, grad_w, n_edges, skip_row, table.shape[-1], knots,
        _params(vec, r_min, step, r_max, s0, s1, s2), M0=m0, M1=m1, M2=m2, P0=p0, P1=p1, P2=p2, W=n_w, C=n_c, BLOCK=block,
        SKIP=(skip_row >= 0 and SKIP_BWD), num_warps=warps)
    return grad_vec, grad_w


BLOCK_CSR = 32


@triton_op("trace_aot::edge_feature_sum_csr", mutates_args={})
def edge_feature_sum_csr(vec: torch.Tensor, species: torch.Tensor, recv: torch.Tensor, row_ptr: torch.Tensor,
                         weights: torch.Tensor, table: torch.Tensor, n_rows: int, knots: int, r_min: float, step: float,
                         r_max: float, m0: int, m1: int, m2: int, s0: float, s1: float, s2: float) -> torch.Tensor:
    """As edge_feature_sum, receiver-major (needs edges sorted by receiver; row_ptr = searchsorted(recv, 0..n_rows)).
    Every row is written, so the output needs no zeroing."""
    n_w, n_c = weights.shape[1], m0 + 3 * m1 + 5 * m2
    out = vec.new_empty((n_rows, n_w, n_c))
    p0, p1, p2 = _pads(m0, m1, m2)
    wrap_triton(_fwd_csr)[(n_rows,)](
        vec, species, row_ptr, weights, table, out, table.shape[-1], knots,
        _params(vec, r_min, step, r_max, s0, s1, s2), M0=m0, M1=m1, M2=m2, P0=p0, P1=p1, P2=p2, W=n_w, C=n_c,
        BLOCK=BLOCK_CSR)
    return out


def _setup_csr(ctx, inputs, output):
    vec, species, recv, row_ptr, weights, table = inputs[:6]
    ctx.save_for_backward(vec, species, recv, weights, table)
    ctx.consts = tuple(inputs[7:])                                   # knots, r_min, step, r_max, m0..m2, s0..s2


def _backward_csr(ctx, grad):
    vec, species, recv, weights, table = ctx.saved_tensors
    grad_vec, grad_w = edge_feature_sum_backward(vec, species, recv, weights, table, grad.contiguous(), *ctx.consts)
    return (grad_vec, None, None, None, grad_w) + (None,) * 12


def _setup(ctx, inputs, output):
    vec, species, recv, weights, table = inputs[:5]
    ctx.save_for_backward(vec, species, recv, weights, table)
    ctx.consts = tuple(inputs[6:])                                   # knots, r_min, step, r_max, m0..m2, s0..s2


def _backward(ctx, grad):
    vec, species, recv, weights, table = ctx.saved_tensors
    grad_vec, grad_w = edge_feature_sum_backward(vec, species, recv, weights, table, grad.contiguous(), *ctx.consts)
    return (grad_vec, None, None, grad_w) + (None,) * 13


edge_feature_sum.register_autograd(_backward, setup_context=_setup)
edge_feature_sum_csr.register_autograd(_backward_csr, setup_context=_setup_csr)


# ---------------------------------------------------------------- Tier 4.10 (2026-11-20): spline lookup
@triton.jit
def _spl_fwd(r, species, table, out, n_edges, F_TOTAL, knots, consts, FIRST: tl.constexpr, N: tl.constexpr,
             NP: tl.constexpr, BLOCK: tl.constexpr):
    """out[e, c] = p_c(t) for channels FIRST .. FIRST + N of RadialSplineTable (same arithmetic as its forward)."""
    r_min, step, r_max = tl.load(consts + 0), tl.load(consts + 1), tl.load(consts + 2)
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    em = e < n_edges
    x = tl.load(r + e, mask=em, other=0.0)
    u = (tl.minimum(x, r_max) - r_min) / step
    k = tl.minimum(tl.maximum(tl.floor(u), 0.0), knots - 2.0)
    t = (u - k)[:, None]
    sp = tl.load(species + e, mask=em, other=0)
    base = ((sp * (knots - 1) + k.to(tl.int64)) * 4)[:, None] * F_TOTAL + FIRST + tl.arange(0, NP)[None, :]
    m2 = em[:, None] & (tl.arange(0, NP) < N)[None, :]
    c0 = tl.load(table + base, mask=m2, other=0.0)
    c1 = tl.load(table + base + F_TOTAL, mask=m2, other=0.0)
    c2 = tl.load(table + base + 2 * F_TOTAL, mask=m2, other=0.0)
    c3 = tl.load(table + base + 3 * F_TOTAL, mask=m2, other=0.0)
    value = c0 + t * (c1 + t * (c2 + t * c3))
    tl.store(out + e[:, None] * N + tl.arange(0, NP)[None, :], value, mask=m2)


@triton.jit
def _spl_bwd(r, species, table, grad, grad_r, n_edges, F_TOTAL, knots, consts, FIRST: tl.constexpr, N: tl.constexpr,
             NP: tl.constexpr, BLOCK: tl.constexpr):
    """grad_r[e] = sum_c grad[e, c] p_c'(t) / step where r <= r_max (torch.clamp's gradient), else 0."""
    r_min, step, r_max = tl.load(consts + 0), tl.load(consts + 1), tl.load(consts + 2)
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    em = e < n_edges
    x = tl.load(r + e, mask=em, other=0.0)
    u = (tl.minimum(x, r_max) - r_min) / step
    k = tl.minimum(tl.maximum(tl.floor(u), 0.0), knots - 2.0)
    t = (u - k)[:, None]
    sp = tl.load(species + e, mask=em, other=0)
    base = ((sp * (knots - 1) + k.to(tl.int64)) * 4)[:, None] * F_TOTAL + FIRST + tl.arange(0, NP)[None, :]
    m2 = em[:, None] & (tl.arange(0, NP) < N)[None, :]
    c1 = tl.load(table + base + F_TOTAL, mask=m2, other=0.0)
    c2 = tl.load(table + base + 2 * F_TOTAL, mask=m2, other=0.0)
    c3 = tl.load(table + base + 3 * F_TOTAL, mask=m2, other=0.0)
    g = tl.load(grad + e[:, None] * N + tl.arange(0, NP)[None, :], mask=m2, other=0.0)
    slope = (c1 + t * (2.0 * c2 + 3.0 * t * c3)) / step
    total = tl.sum(g * slope, axis=1)
    tl.store(grad_r + e, tl.where(x <= r_max, total, 0.0), mask=em)


BLOCK_SPL = 64


@triton_op("trace_aot::spline_lookup", mutates_args={})
def spline_lookup(r: torch.Tensor, species: torch.Tensor, table: torch.Tensor, first: int, n: int, knots: int,
                  r_min: float, step: float, r_max: float) -> torch.Tensor:
    n_edges = r.shape[0]
    out = r.new_empty((n_edges, n))
    wrap_triton(_spl_fwd)[(triton.cdiv(n_edges, BLOCK_SPL),)](
        r, species, table, out, n_edges, table.shape[-1], knots, _params(r, r_min, step, r_max), FIRST=first, N=n,
        NP=triton.next_power_of_2(n), BLOCK=BLOCK_SPL)
    return out


@triton_op("trace_aot::spline_lookup_backward", mutates_args={})
def spline_lookup_backward(r: torch.Tensor, species: torch.Tensor, table: torch.Tensor, grad: torch.Tensor, first: int,
                           n: int, knots: int, r_min: float, step: float, r_max: float) -> torch.Tensor:
    n_edges = r.shape[0]
    grad_r = torch.empty_like(r)
    wrap_triton(_spl_bwd)[(triton.cdiv(n_edges, BLOCK_SPL),)](
        r, species, table, grad, grad_r, n_edges, table.shape[-1], knots, _params(r, r_min, step, r_max),
        FIRST=first, N=n, NP=triton.next_power_of_2(n), BLOCK=BLOCK_SPL)
    return grad_r


def _setup_spl(ctx, inputs, output):
    r, species, table = inputs[:3]
    ctx.save_for_backward(r, species, table)
    ctx.consts = tuple(inputs[3:])


def _backward_spl(ctx, grad):
    r, species, table = ctx.saved_tensors
    return (spline_lookup_backward(r, species, table, grad.contiguous(), *ctx.consts),) + (None,) * 8


spline_lookup.register_autograd(_backward_spl, setup_context=_setup_spl)

