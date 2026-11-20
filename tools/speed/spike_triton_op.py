"""Feasibility spike for Tier 4.3 (2026-11-19): a user-defined Triton kernel with a hand-written backward, inside the
exact export path TRACE uses: torch.func.grad_and_value -> make_fx -> AOTInductor -> the C++ AOTIModelPackageLoader.

The toy operation is a per-edge scatter, out[i] = sum_{e: recv[e] = i} w(|r_e|) * r_e, with w(r) = r^2, and its
gradient with respect to the edge vectors, written as two Triton kernels registered through torch.library.triton_op.
Pass = the compiled package reproduces the pure-PyTorch reference: energy and gradient within float32 round-off.

    python tools/speed/spike_triton_op.py OUT_DIR
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


@triton.jit
def _scatter_fwd(vec, recv, out, n_edges, BLOCK: tl.constexpr):
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = e < n_edges
    x = tl.load(vec + 3 * e + 0, mask=m, other=0.0)
    y = tl.load(vec + 3 * e + 1, mask=m, other=0.0)
    z = tl.load(vec + 3 * e + 2, mask=m, other=0.0)
    w = x * x + y * y + z * z
    i = tl.load(recv + e, mask=m, other=0)
    tl.atomic_add(out + 3 * i + 0, w * x, mask=m)
    tl.atomic_add(out + 3 * i + 1, w * y, mask=m)
    tl.atomic_add(out + 3 * i + 2, w * z, mask=m)


@triton.jit
def _scatter_bwd(vec, recv, grad_out, grad_vec, n_edges, BLOCK: tl.constexpr):
    # d(w x_a)/d x_b = w delta_ab + 2 x_a x_b, so grad_vec_b = w g_b + 2 x_b (g . x)
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = e < n_edges
    x = tl.load(vec + 3 * e + 0, mask=m, other=0.0)
    y = tl.load(vec + 3 * e + 1, mask=m, other=0.0)
    z = tl.load(vec + 3 * e + 2, mask=m, other=0.0)
    i = tl.load(recv + e, mask=m, other=0)
    gx = tl.load(grad_out + 3 * i + 0, mask=m, other=0.0)
    gy = tl.load(grad_out + 3 * i + 1, mask=m, other=0.0)
    gz = tl.load(grad_out + 3 * i + 2, mask=m, other=0.0)
    w = x * x + y * y + z * z
    gdotx = gx * x + gy * y + gz * z
    tl.store(grad_vec + 3 * e + 0, w * gx + 2 * x * gdotx, mask=m)
    tl.store(grad_vec + 3 * e + 1, w * gy + 2 * y * gdotx, mask=m)
    tl.store(grad_vec + 3 * e + 2, w * gz + 2 * z * gdotx, mask=m)


@triton_op("trace_spike::edge_scatter", mutates_args={})
def edge_scatter(vec: torch.Tensor, recv: torch.Tensor, n_nodes: int) -> torch.Tensor:
    out = vec.new_zeros((n_nodes, 3))
    n = vec.shape[0]
    wrap_triton(_scatter_fwd)[(triton.cdiv(n, 256),)](vec, recv, out, n, BLOCK=256)
    return out


@triton_op("trace_spike::edge_scatter_bwd", mutates_args={})
def edge_scatter_bwd(vec: torch.Tensor, recv: torch.Tensor, grad_out: torch.Tensor) -> torch.Tensor:
    grad_vec = torch.empty_like(vec)
    n = vec.shape[0]
    wrap_triton(_scatter_bwd)[(triton.cdiv(n, 256),)](vec, recv, grad_out, grad_vec, n, BLOCK=256)
    return grad_vec


def _setup(ctx, inputs, output):
    vec, recv, _ = inputs
    ctx.save_for_backward(vec, recv)


def _backward(ctx, grad):
    vec, recv = ctx.saved_tensors
    return edge_scatter_bwd(vec, recv, grad.contiguous()), None, None


edge_scatter.register_autograd(_backward, setup_context=_setup)


def reference(vec, recv, n_nodes):
    w = (vec * vec).sum(-1, keepdim=True)
    return vec.new_zeros((n_nodes, 3)).index_add(0, recv, w * vec)


class Toy(torch.nn.Module):
    def __init__(self, use_triton: bool, functorch: bool = False):
        super().__init__()
        self.use_triton = use_triton
        self.functorch = functorch

    def forward(self, pos, send, recv):
        def energy(p):
            vec = (p[send] - p[recv]).contiguous()
            out = edge_scatter(vec, recv, p.shape[0]) if self.use_triton else reference(vec, recv, p.shape[0])
            return (out * out).sum()
        if self.functorch:
            grad, e = torch.func.grad_and_value(energy)(pos)
            return e, -grad
        p = pos.detach().requires_grad_(True)
        with torch.enable_grad():
            e = energy(p)
            (grad,) = torch.autograd.grad(e, p)
        return e.detach(), -grad


def main() -> None:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    n, ne = 2000, 40000
    pos = torch.randn(n, 3, device="cuda")
    send = torch.randint(0, n, (ne,), device="cuda")
    recv = torch.randint(0, n, (ne,), device="cuda")
    e_ref, f_ref = Toy(False)(pos, send, recv)
    e_eager, f_eager = Toy(True)(pos, send, recv)
    print("eager triton vs reference: dE %.3e (|E| %.3e), max dF %.3e (max |F| %.3e)" % (
        float((e_eager - e_ref).abs()), float(e_ref.abs()), float((f_eager - f_ref).abs().max()), float(f_ref.abs().max())))
    from torch.fx.experimental.proxy_tensor import make_fx
    graph = make_fx(Toy(True))(pos, send, recv)
    ops = sorted({str(nd.target) for nd in graph.graph.nodes if "trace_spike" in str(nd.target)})
    print("custom ops in the traced graph:", ops)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from transformers_ace.aot import compile_aot_force_program, load_aot_force_program
    pkg = compile_aot_force_program(Toy(True), (pos, send, recv), out_dir / "spike.pt2")
    run = load_aot_force_program(pkg, device_index=0)
    e_pkg, f_pkg = run(pos, send, recv)
    print("compiled package vs reference: dE %.3e, max dF %.3e" % (float((e_pkg - e_ref).abs()), float((f_pkg - f_ref).abs().max())))
    ok = float((f_pkg - f_ref).abs().max()) <= 1e-3 * float(f_ref.abs().max()) and float((e_pkg - e_ref).abs()) <= 1e-4 * float(e_ref.abs())
    print("SPIKE", "PASS" if ok and len(ops) == 2 else "FAIL")


if __name__ == "__main__":
    main()
