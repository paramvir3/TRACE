"""Fused attention logits for the exported TRACE program (option 2, 2026-11-20); CUDA only.

The folded attention (aot._folded_attention_forward) computes, per edge e (sender j -> receiver i) and head h,

    l[e, h] = ( sum_d q~[i, h, d] s_d(r_e) + b_h(r_e) - sigma_h r_e ) / T

with s (the normalised edge keys, NES channels) and b (the radial bias, H channels) from the radial spline table
(RadialSplineTable, the same channels and arithmetic as its forward), q~ the folded queries [N, H, NES], sigma_h =
softplus(distance_log_scale_h) and T the temperature. Tier 4.10 evaluated s and b into an [E, NES + H] tensor and
Inductor then gathered q~ and formed l; here one edge-parallel kernel does all of it and writes only l [E, H].
The cutoff softmax and the weighted edge sum are unchanged (they act on the small [E, H] logits).

Backward (hand-written; recomputes the splines):  dL/dq~[i, h, :] += (dl_eh / T) s(r_e)   (atomic adds),
dL/dr_e = sum_h (dl_eh / T) ( sum_d q~[i, h, d] s_d'(r_e) + b_h'(r_e) - sigma_h ), and dL/dvec_e = dL/dr_e u_e.
The spline slopes are zero beyond r_max (torch.clamp's gradient); sigma and T are frozen (no gradient). Edges into
``skip_row`` (the discarded sink row) get l = 0 and zero gradients. Registered with torch.library.triton_op.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


@triton.jit
def _edge_r(vec, e, em):
    x = tl.load(vec + 3 * e + 0, mask=em, other=1.0)
    y = tl.load(vec + 3 * e + 1, mask=em, other=0.0)
    z = tl.load(vec + 3 * e + 2, mask=em, other=0.0)
    r = tl.sqrt(x * x + y * y + z * z)
    return x, y, z, r


@triton.jit
def _rows(species, e, em, r, knots, r_min, step, r_max):
    u = (tl.minimum(r, r_max) - r_min) / step
    k = tl.minimum(tl.maximum(tl.floor(u), 0.0), knots - 2.0)
    sp = tl.load(species + e, mask=em, other=0)
    return (sp * (knots - 1) + k.to(tl.int64)) * 4, u - k


@triton.jit
def _att_fwd(vec, species, recv, table, fq, sig, logits, n_edges, skip_row, F_TOTAL, knots, consts,
             ES_FIRST: tl.constexpr, NES: tl.constexpr, NESP: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):
    r_min, step, r_max, inv_t = tl.load(consts + 0), tl.load(consts + 1), tl.load(consts + 2), tl.load(consts + 3)
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = e < n_edges
    i = tl.load(recv + e, mask=valid, other=0)
    em = valid & (i != skip_row)
    _, _, _, r = _edge_r(vec, e, em)
    base, t = _rows(species, e, em, r, knots, r_min, step, r_max)
    d = tl.arange(0, NESP)
    m2 = em[:, None] & (d < NES)[None, :]
    addr = base[:, None] * F_TOTAL + ES_FIRST + d[None, :]
    tt = t[:, None]
    s = tl.load(table + addr, mask=m2, other=0.0) + tt * (tl.load(table + addr + F_TOTAL, mask=m2, other=0.0) + tt * (
        tl.load(table + addr + 2 * F_TOTAL, mask=m2, other=0.0) + tt * tl.load(table + addr + 3 * F_TOTAL, mask=m2,
                                                                                other=0.0)))
    for h in tl.static_range(H):
        q = tl.load(fq + (i * H + h)[:, None] * NES + d[None, :], mask=m2, other=0.0)
        ab = base * F_TOTAL + ES_FIRST + NES + h
        b = tl.load(table + ab, mask=em, other=0.0) + t * (tl.load(table + ab + F_TOTAL, mask=em, other=0.0) + t * (
            tl.load(table + ab + 2 * F_TOTAL, mask=em, other=0.0) + t * tl.load(table + ab + 3 * F_TOTAL, mask=em,
                                                                                 other=0.0)))
        lh = (tl.sum(q * s, axis=1) + b - tl.load(sig + h) * r) * inv_t
        tl.store(logits + e * H + h, tl.where(em, lh, 0.0), mask=valid)


@triton.jit
def _att_bwd(vec, species, recv, table, fq, sig, dl, grad_vec, grad_fq, n_edges, skip_row, F_TOTAL, knots, consts,
             ES_FIRST: tl.constexpr, NES: tl.constexpr, NESP: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr,
             ENDS: tl.constexpr):
    r_min, step, r_max, inv_t = tl.load(consts + 0), tl.load(consts + 1), tl.load(consts + 2), tl.load(consts + 3)
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = e < n_edges
    i = tl.load(recv + e, mask=valid, other=0)
    em = valid & (i != skip_row)
    x, y, z, r = _edge_r(vec, e, em)
    base, t = _rows(species, e, em, r, knots, r_min, step, r_max)
    inside = (r <= r_max)
    d = tl.arange(0, NESP)
    m2 = em[:, None] & (d < NES)[None, :]
    addr = base[:, None] * F_TOTAL + ES_FIRST + d[None, :]
    tt = t[:, None]
    c0 = tl.load(table + addr, mask=m2, other=0.0)
    c1 = tl.load(table + addr + F_TOTAL, mask=m2, other=0.0)
    c2 = tl.load(table + addr + 2 * F_TOTAL, mask=m2, other=0.0)
    c3 = tl.load(table + addr + 3 * F_TOTAL, mask=m2, other=0.0)
    s = c0 + tt * (c1 + tt * (c2 + tt * c3))
    ds = tl.where(inside[:, None], (c1 + tt * (2.0 * c2 + 3.0 * tt * c3)) / step, 0.0)
    dr = tl.zeros((BLOCK,), dtype=tl.float32)
    for h in tl.static_range(H):
        g = tl.load(dl + e * H + h, mask=em, other=0.0) * inv_t
        q = tl.load(fq + (i * H + h)[:, None] * NES + d[None, :], mask=m2, other=0.0)
        ab = base * F_TOTAL + ES_FIRST + NES + h
        b1 = tl.load(table + ab + F_TOTAL, mask=em, other=0.0)
        b2 = tl.load(table + ab + 2 * F_TOTAL, mask=em, other=0.0)
        b3 = tl.load(table + ab + 3 * F_TOTAL, mask=em, other=0.0)
        db = tl.where(inside, (b1 + t * (2.0 * b2 + 3.0 * t * b3)) / step, 0.0)
        dr += g * (tl.sum(q * ds, axis=1) + db - tl.load(sig + h))
        v = g[:, None] * s
        if ENDS:
            # Receiver-grouped edges: the block's first and last receivers' contributions are summed in the block and
            # written with one atomic per channel; edges of receivers in between keep per-edge atomics (exact).
            i_first = tl.min(tl.where(em, i, 2147483647), axis=0)
            i_last = tl.max(tl.where(em, i, -1), axis=0)
            is_first = em & (i == i_first)
            is_last = em & (i == i_last) & (i != i_first)
            is_mid = em & (i != i_first) & (i != i_last)
            any_f = tl.max(is_first.to(tl.int32), axis=0) > 0
            any_l = tl.max(is_last.to(tl.int32), axis=0) > 0
            sf = tl.sum(tl.where(is_first[:, None], v, 0.0), axis=0)
            sl = tl.sum(tl.where(is_last[:, None], v, 0.0), axis=0)
            tl.atomic_add(grad_fq + (i_first * H + h) * NES + d, sf, mask=(d < NES) & any_f)
            tl.atomic_add(grad_fq + (i_last * H + h) * NES + d, sl, mask=(d < NES) & any_l)
            tl.atomic_add(grad_fq + (i * H + h)[:, None] * NES + d[None, :], v, mask=m2 & is_mid[:, None])
        else:
            tl.atomic_add(grad_fq + (i * H + h)[:, None] * NES + d[None, :], v, mask=m2)
    rinv = 1.0 / tl.maximum(r, 1e-12)
    dr = tl.where(em, dr, 0.0)
    tl.store(grad_vec + 3 * e + 0, dr * x * rinv, mask=valid)
    tl.store(grad_vec + 3 * e + 1, dr * y * rinv, mask=valid)
    tl.store(grad_vec + 3 * e + 2, dr * z * rinv, mask=valid)


BLOCK_ATT = 64
ENDS_MIN_DEGREE = 32


def _consts(like, r_min, step, r_max, inv_t):
    return torch.tensor((r_min, step, r_max, inv_t), dtype=torch.float32, device=like.device)


@triton_op("trace_aot::attention_logits", mutates_args={})
def attention_logits(vec: torch.Tensor, species: torch.Tensor, recv: torch.Tensor, fq: torch.Tensor,
                     table: torch.Tensor, sig: torch.Tensor, es_first: int, knots: int, r_min: float, step: float,
                     r_max: float, inv_t: float, skip_row: int = -1) -> torch.Tensor:
    n_edges, heads, nes = vec.shape[0], fq.shape[1], fq.shape[2]
    logits = vec.new_empty((n_edges, heads))
    wrap_triton(_att_fwd)[(triton.cdiv(n_edges, BLOCK_ATT),)](
        vec, species, recv, table, fq, sig, logits, n_edges, skip_row, table.shape[-1], knots,
        _consts(vec, r_min, step, r_max, inv_t), ES_FIRST=es_first, NES=nes, NESP=triton.next_power_of_2(nes), H=heads,
        BLOCK=BLOCK_ATT)
    return logits


@triton_op("trace_aot::attention_logits_backward", mutates_args={})
def attention_logits_backward(vec: torch.Tensor, species: torch.Tensor, recv: torch.Tensor, fq: torch.Tensor,
                              table: torch.Tensor, sig: torch.Tensor, dl: torch.Tensor, es_first: int, knots: int,
                              r_min: float, step: float, r_max: float, inv_t: float,
                              skip_row: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    n_edges, heads, nes = vec.shape[0], fq.shape[1], fq.shape[2]
    grad_vec = torch.empty_like(vec)
    grad_fq = torch.zeros_like(fq)
    ends = n_edges >= ENDS_MIN_DEGREE * fq.shape[0]          # dense neighbourhoods (fixed when the program is exported)
    wrap_triton(_att_bwd)[(triton.cdiv(n_edges, BLOCK_ATT),)](
        vec, species, recv, table, fq, sig, dl, grad_vec, grad_fq, n_edges, skip_row, table.shape[-1], knots,
        _consts(vec, r_min, step, r_max, inv_t), ES_FIRST=es_first, NES=nes, NESP=triton.next_power_of_2(nes), H=heads,
        BLOCK=BLOCK_ATT, ENDS=ends)
    return grad_vec, grad_fq


def _setup(ctx, inputs, output):
    vec, species, recv, fq, table, sig = inputs[:6]
    ctx.save_for_backward(vec, species, recv, fq, table, sig)
    ctx.consts = tuple(inputs[6:])                              # es_first, knots, r_min, step, r_max, inv_t, skip_row


def _backward(ctx, dl):
    vec, species, recv, fq, table, sig = ctx.saved_tensors
    grad_vec, grad_fq = attention_logits_backward(vec, species, recv, fq, table, sig, dl.contiguous(), *ctx.consts)
    return (grad_vec, None, None, grad_fq) + (None,) * 9


attention_logits.register_autograd(_backward, setup_context=_setup)
