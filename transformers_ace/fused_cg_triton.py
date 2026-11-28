"""Fused Clebsch-Gordan product for the exported TRACE program (inference-speed Tier 4.4a, 2026-11-19); CUDA only.

out[n, k] = sum_{i, j} a[n, i] b[n, j] T[i, j, k] with the dense bilinear table T of a shared-weight tensor product
(DenseExportableTensorProduct). Tier 4.1 evaluated it as (a outer b) @ T, writing and reading an [N, D1 D2] outer
product (3600 floats per atom; 147 MB per pass at 10k atoms). Here each tile of BLOCK_N atoms keeps a, b and the
accumulator in registers and loops over i:

    forward:   out += a[:, i] * (b @ T_i)                          (T_i = T[i] : [D2, D3])
    backward:  grad_a[:, i] = sum_k (b @ T_i) * g,   grad_b += a[:, i] * (g @ T_i^T)

so nothing per atom beyond the inputs and outputs touches memory. The matrix products use tl.dot with
input_precision IEEE (exact float32 FMA) or "tf32x3" (compensated TF32 on tensor cores), chosen at export.
Registered with torch.library.triton_op; use with torch.autograd.grad, not torch.func transforms.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


@triton.jit
def _cg_fwd(a, b, table, out, n_rows, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr, P2: tl.constexpr,
            P3: tl.constexpr, BLOCK_N: tl.constexpr, PREC: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = rows < n_rows
    j = tl.arange(0, P2)
    k = tl.arange(0, P3)
    b_tile = tl.load(b + rows[:, None] * D2 + j[None, :], mask=rm[:, None] & (j < D2)[None, :], other=0.0)
    acc = tl.zeros((BLOCK_N, P3), dtype=tl.float32)
    for i in range(D1):
        t_i = tl.load(table + i * P2 * P3 + j[:, None] * P3 + k[None, :])                 # zero-padded [P2, P3]
        bt = tl.dot(b_tile, t_i, input_precision=PREC)
        a_i = tl.load(a + rows * D1 + i, mask=rm, other=0.0)
        acc += a_i[:, None] * bt
    tl.store(out + rows[:, None] * D3 + k[None, :], acc, mask=rm[:, None] & (k < D3)[None, :])


@triton.jit
def _cg_bwd(a, b, table, g, grad_a, grad_b, n_rows, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
            P2: tl.constexpr, P3: tl.constexpr, BLOCK_N: tl.constexpr, PREC: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = rows < n_rows
    j = tl.arange(0, P2)
    k = tl.arange(0, P3)
    b_tile = tl.load(b + rows[:, None] * D2 + j[None, :], mask=rm[:, None] & (j < D2)[None, :], other=0.0)
    g_tile = tl.load(g + rows[:, None] * D3 + k[None, :], mask=rm[:, None] & (k < D3)[None, :], other=0.0)
    acc_b = tl.zeros((BLOCK_N, P2), dtype=tl.float32)
    for i in range(D1):
        t_i = tl.load(table + i * P2 * P3 + j[:, None] * P3 + k[None, :])
        bt = tl.dot(b_tile, t_i, input_precision=PREC)                                     # [BLOCK_N, P3]
        tl.store(grad_a + rows * D1 + i, tl.sum(bt * g_tile, axis=1), mask=rm)
        gt = tl.dot(g_tile, tl.trans(t_i), input_precision=PREC)                           # [BLOCK_N, P2]
        a_i = tl.load(a + rows * D1 + i, mask=rm, other=0.0)
        acc_b += a_i[:, None] * gt
    tl.store(grad_b + rows[:, None] * D2 + j[None, :], acc_b, mask=rm[:, None] & (j < D2)[None, :])


BLOCK_N = 64


def _launch_shape(table: torch.Tensor):
    d1, p2, p3 = table.shape
    return d1, p2, p3


@triton_op("trace_aot::fused_cg", mutates_args={})
def fused_cg(a: torch.Tensor, b: torch.Tensor, table: torch.Tensor, d2: int, d3: int, tf32x3: bool) -> torch.Tensor:
    n = a.shape[0]
    d1, p2, p3 = _launch_shape(table)
    out = a.new_empty((n, d3))
    wrap_triton(_cg_fwd)[(triton.cdiv(n, BLOCK_N),)](
        a, b, table, out, n, D1=d1, D2=d2, D3=d3, P2=p2, P3=p3, BLOCK_N=BLOCK_N,
        PREC="tf32x3" if tf32x3 else "ieee")
    return out


@triton_op("trace_aot::fused_cg_backward", mutates_args={})
def fused_cg_backward(a: torch.Tensor, b: torch.Tensor, table: torch.Tensor, g: torch.Tensor, d2: int, d3: int,
                      tf32x3: bool) -> tuple[torch.Tensor, torch.Tensor]:
    n = a.shape[0]
    d1, p2, p3 = _launch_shape(table)
    grad_a, grad_b = torch.empty_like(a), torch.empty_like(b)
    wrap_triton(_cg_bwd)[(triton.cdiv(n, BLOCK_N),)](
        a, b, table, g, grad_a, grad_b, n, D1=d1, D2=d2, D3=d3, P2=p2, P3=p3, BLOCK_N=BLOCK_N,
        PREC="tf32x3" if tf32x3 else "ieee")
    return grad_a, grad_b


def _setup(ctx, inputs, output):
    a, b, table, d2, d3, tf32x3 = inputs
    ctx.save_for_backward(a, b, table)
    ctx.consts = (d2, d3, tf32x3)


def _backward(ctx, grad):
    a, b, table = ctx.saved_tensors
    grad_a, grad_b = fused_cg_backward(a, b, table, grad.contiguous(), *ctx.consts)
    return grad_a, grad_b, None, None, None, None


fused_cg.register_autograd(_backward, setup_context=_setup)
