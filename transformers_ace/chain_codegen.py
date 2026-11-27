"""The ACE node chain as one generated Triton kernel (option 1, step 2; 2026-11-20).

``ACEV2Descriptor._node_output`` needs ``X = [X_0 | X_1 | ... | X_n]`` with ``X_0 = D`` (the density, [N, d]) and
``X_{k+1} = CG_k(X_k, D)`` for the n shared-weight ACE contractions; the order-mix sum is then one product
``X @ [M_0; ...; M_n]`` (FusedNodeChain). This module generates one forward kernel that writes X, and one backward
kernel that returns dL/dD from dL/dX, each a sequence of the factorised bilinear bodies of transformers_ace.cg_codegen
(only the non-zero Clebsch-Gordan entries, then the learned channel maps as tl.dot):

forward:   X_0 = D; for k: X_{k+1} = CG_k(X_k, D)                       (barrier between levels)
backward:  G = dL/dX (a scratch copy), gD = 0;
           for k = n-1 .. 0:  G_k += CG_k^a(G_{k+1}, D);  gD += CG_k^b(X_k, G_{k+1})   (barrier between levels)
           gD += G_0

with CG^a, CG^b the transposed products of cg_codegen._transposed_paths (exact: each CG_k is bilinear). Each program
owns a block of rows and is the only one to read and write them, so the read-modify-write accumulations are race-free;
tl.debug_barrier() orders a level's stores before the next level's loads inside the program. Exact up to summation
order; the matrix products use IEEE fp32 (or compensated TF32, "tf32x3").
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import torch

from transformers_ace.cg_codegen import _MIN_DOT, _blocks, _pow2, _transposed_paths


def _emit_body(emit, a_ref, b_ref, o_ref, blocks_a, blocks_b, blocks_o, paths, w_ptr, w_base, accumulate, pieces):
    """One bilinear product o (+)= sum_p CG_p(a, b) inside a kernel. ``*_ref = (pointer, row stride, column offset)``.
    Appends the packed weights to ``pieces`` (offsets are relative to ``w_base``) and returns the new base."""
    ba, _ = _blocks(blocks_a)
    bb, _ = _blocks(blocks_b)
    bo, _ = _blocks(blocks_o)
    offsets, cursor = [], w_base
    for s in paths:
        if _pow2(s["ma"]) != s["ma"] or _pow2(s["mb"]) != s["mb"] or s["ma"] * s["mb"] < _MIN_DOT:
            raise ValueError("generated chain kernels need power-of-two multiplicities with ma * mb >= 16")
        wp = max(_MIN_DOT, _pow2(s["mo"]))
        w = torch.zeros(s["ma"] * s["mb"], wp, dtype=torch.float64)
        w[:, : s["mo"]] = s["W"].reshape(s["ma"] * s["mb"], s["mo"])
        pieces.append(w.reshape(-1))
        offsets.append((cursor, wp))
        cursor += w.numel()
    widths = {}
    for q, s in enumerate(paths):
        for k in range(s["C"].shape[2]):
            widths.setdefault((s["io"], k), set()).add(offsets[q][1])
    if any(len(v) > 1 for v in widths.values()):
        raise ValueError("generated chain kernels need one padded width per output component")
    remaining = {}
    for s in paths:
        for k in range(s["C"].shape[2]):
            if (s["C"][:, :, k] != 0).any():
                remaining[(s["io"], k)] = remaining.get((s["io"], k), 0) + 1
    for bi, (_, _, dim) in enumerate(bo):
        for k in range(dim):
            if (bi, k) not in remaining:
                raise ValueError("generated chain kernels need every output component reached by a path")
    (pa, sa, ca), (pb, sb, cb), (po, so, co) = a_ref, b_ref, o_ref
    acc = {}
    for q in sorted(range(len(paths)), key=lambda q: (paths[q]["io"], q)):
        s = paths[q]
        off_w, wp = offsets[q]
        ma, mb = s["ma"], s["mb"]
        da, db, do = s["C"].shape
        (oa, mula, dima), (ob, mulb, dimb) = ba[s["ia"]], bb[s["ib"]]
        nz = [(i, j, k) for i in range(da) for j in range(db) for k in range(do) if s["C"][i, j, k] != 0]
        for i in sorted({i for i, _, _ in nz}):
            emit(f"    pa{i} = tl.load({pa} + rows[:, None] * {sa} + {ca + oa} + tl.arange(0, {mula})[None, :] * {dima}"
                 f" + {i}, mask=rm[:, None], other=0.0)")
        for j in sorted({j for _, j, _ in nz}):
            emit(f"    pb{j} = tl.load({pb} + rows[:, None] * {sb} + {cb + ob} + tl.arange(0, {mulb})[None, :] * {dimb}"
                 f" + {j}, mask=rm[:, None], other=0.0)")
        emit(f"    w = tl.load({w_ptr} + {off_w} + tl.arange(0, {ma * mb})[:, None] * {wp} + tl.arange(0, {wp})[None, :])")
        for k in range(do):
            terms = [(i, j, float(s["C"][i, j, k])) for i in range(da) for j in range(db) if s["C"][i, j, k] != 0]
            if not terms:
                continue
            emit("    x = " + " + ".join(f"({c!r}) * (pa{i}[:, :, None] * pb{j}[:, None, :])" for i, j, c in terms))
            name = f"o{s['io']}_{k}"
            dot = f"tl.dot(tl.reshape(x, (BN, {ma * mb})), w, input_precision=PREC)"
            emit(f"    {name} = {name} + {dot}" if (s["io"], k) in acc else f"    {name} = {dot}")
            acc[(s["io"], k)] = name
            remaining[(s["io"], k)] -= 1
            if remaining[(s["io"], k)] == 0:
                off, mul, dim = bo[s["io"]]
                addr = (f"{po} + rows[:, None] * {so} + {co + off} + tl.arange(0, {wp})[None, :] * {dim} + {k}")
                mask = f"rm[:, None] & (tl.arange(0, {wp}) < {mul})[None, :]"
                value = f"tl.load({addr}, mask={mask}, other=0.0) + {name}" if accumulate else name
                emit(f"    tl.store({addr}, {value}, mask={mask})")
    return cursor


def chain_spec(contractions) -> list:
    """The cg_codegen specs of the chain's contractions (DenseExportableTensorProduct.codegen), checked to chain:
    every contraction maps (X_k, D) to X_{k+1} with one and the same irreps layout."""
    specs = [tp.codegen for tp in contractions]
    layout = specs[0]["input1_blocks"]
    for s in specs:
        if not (s["input1_blocks"] == s["input2_blocks"] == s["output_blocks"] == layout):
            raise ValueError("the fused chain needs every contraction to map (X_k, D) -> X_{k+1} in one layout")
    return specs


def generate_chain_source(specs: list, name: str):
    """Triton source of the chain's forward and backward kernels and their packed weights (float64)."""
    layout = specs[0]["input1_blocks"]
    _, d = _blocks(layout)
    n = len(specs)
    dx = d * (n + 1)
    dp = _pow2(d)
    L = []
    emit = L.append
    emit("import triton\nimport triton.language as tl\n\n")
    # ---- forward ----
    pieces_f = []
    emit("@triton.jit")
    emit(f"def {name}_fwd(dens, xout, wf, n_rows, BN: tl.constexpr, PREC: tl.constexpr):")
    emit("    rows = tl.program_id(0) * BN + tl.arange(0, BN)")
    emit("    rm = rows < n_rows")
    emit(f"    cols = tl.arange(0, {dp})")
    emit(f"    m2 = rm[:, None] & (cols < {d})[None, :]")
    emit(f"    tl.store(xout + rows[:, None] * {dx} + cols[None, :], "
         f"tl.load(dens + rows[:, None] * {d} + cols[None, :], mask=m2, other=0.0), mask=m2)")
    emit("    tl.debug_barrier()")
    base = 0
    for k, spec in enumerate(specs):
        fwd, _, _ = _transposed_paths(spec)
        base = _emit_body(emit, ("xout", dx, k * d), ("dens", d, 0), ("xout", dx, (k + 1) * d), layout, layout, layout,
                          fwd, "wf", base, False, pieces_f)
        emit("    tl.debug_barrier()")
    emit("")
    # ---- backward ----
    pieces_a, pieces_b = [], []
    emit("@triton.jit")
    emit(f"def {name}_bwd(dens, xin, gx, gs, gd, wa, wb, n_rows, BN: tl.constexpr, PREC: tl.constexpr):")
    emit("    rows = tl.program_id(0) * BN + tl.arange(0, BN)")
    emit("    rm = rows < n_rows")
    emit(f"    cols = tl.arange(0, {dp})")
    emit(f"    m2 = rm[:, None] & (cols < {d})[None, :]")
    for lvl in range(n + 1):
        emit(f"    tl.store(gs + rows[:, None] * {dx} + {lvl * d} + cols[None, :], "
             f"tl.load(gx + rows[:, None] * {dx} + {lvl * d} + cols[None, :], mask=m2, other=0.0), mask=m2)")
    emit(f"    tl.store(gd + rows[:, None] * {d} + cols[None, :], tl.zeros((BN, {dp}), dtype=tl.float32), mask=m2)")
    emit("    tl.debug_barrier()")
    base_a = base_b = 0
    for k in reversed(range(n)):
        _, ga, gb = _transposed_paths(specs[k])
        base_a = _emit_body(emit, ("gs", dx, (k + 1) * d), ("dens", d, 0), ("gs", dx, k * d), layout, layout, layout,
                            ga, "wa", base_a, True, pieces_a)
        emit("    tl.debug_barrier()")
        base_b = _emit_body(emit, ("xin", dx, k * d), ("gs", dx, (k + 1) * d), ("gd", d, 0), layout, layout, layout,
                            gb, "wb", base_b, True, pieces_b)
        emit("    tl.debug_barrier()")
    emit(f"    tl.store(gd + rows[:, None] * {d} + cols[None, :], "
         f"tl.load(gd + rows[:, None] * {d} + cols[None, :], mask=m2, other=0.0) + "
         f"tl.load(gs + rows[:, None] * {dx} + cols[None, :], mask=m2, other=0.0), mask=m2)")
    weights = [torch.cat(pieces_f), torch.cat(pieces_a), torch.cat(pieces_b)]
    return "\n".join(L) + "\n", weights, {"d": d, "dx": dx, "n": n}


def reference_chain(specs: list, dens: torch.Tensor) -> torch.Tensor:
    """X = [D | CG_0(D, D) | CG_1(X_1, D) | ...] in plain PyTorch (cg_codegen.reference_forward); for tests."""
    from transformers_ace.cg_codegen import reference_forward

    levels = [dens]
    for spec in specs:
        levels.append(reference_forward(spec, levels[-1], dens))
    return torch.cat(levels, dim=-1)


def reference_chain_backward(specs: list, dens: torch.Tensor, grad_x: torch.Tensor) -> torch.Tensor:
    """The backward kernel's algorithm in plain PyTorch (G accumulation from the last level down); for tests."""
    from transformers_ace.cg_codegen import reference_bilinear

    layout = specs[0]["input1_blocks"]
    d = _blocks(layout)[1]
    n = len(specs)
    x = reference_chain(specs, dens)
    g = [grad_x[:, k * d:(k + 1) * d].clone() for k in range(n + 1)]
    gd = torch.zeros_like(dens)
    for k in reversed(range(n)):
        _, ga, gb = _transposed_paths(specs[k])
        g[k] = g[k] + reference_bilinear(layout, layout, layout, ga, g[k + 1], dens)
        gd = gd + reference_bilinear(layout, layout, layout, gb, x[:, k * d:(k + 1) * d], g[k + 1])
    return gd + g[0]


_CHAINS: dict = {}


def chain_name(specs: list) -> str:
    key = repr([(s["input1_blocks"], [(p["i1"], p["i2"], p["io"], p["u"], p["v"], p["w"], p["C"].tolist())
                                       for p in s["paths"]]) for s in specs])
    return "trace_chain_" + hashlib.sha256(key.encode()).hexdigest()[:16]


def op_for_chain(name: str, specs: list):
    """The registered chain op by its precomputed name (no tensor work, so it is safe under make_fx tracing); built on
    first use in a process."""
    if name not in _CHAINS:
        build_chain(specs)
    return _CHAINS[name]


# (rows per program, warps); first guesses from the single-contraction sweep (cg_codegen), to be tuned.
CHAIN_FWD_LAUNCH = (16, 4)
CHAIN_BWD_LAUNCH = (16, 4)
if os.environ.get("TRACE_CHAIN_LAUNCH"):                     # "bn,warps;bn,warps" (forward; backward), for sweeps
    _f, _b = (tuple(int(v) for v in part.split(",")) for part in os.environ["TRACE_CHAIN_LAUNCH"].split(";"))
    CHAIN_FWD_LAUNCH, CHAIN_BWD_LAUNCH = _f, _b


def build_chain(specs: list, cache_dir: str | None = None):
    """Generate, import and register the chain's ops. Returns (op, [wf, wa, wb] float64, meta). The kernels depend only
    on the paths (the digest); the learned weights are passed at run time."""
    import triton
    from torch.library import triton_op, wrap_triton

    name = chain_name(specs)
    code, weights, meta = generate_chain_source(specs, name)
    if name in _CHAINS:
        return _CHAINS[name], weights, meta
    directory = Path(cache_dir or os.environ.get("TRACE_CG_CACHE", os.path.join(
        os.environ.get("TORCHINDUCTOR_CACHE_DIR", os.path.expanduser("~/.cache")), "trace_cg")))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.py"
    from transformers_ace.cg_codegen import publish_source

    publish_source(path, code)
    loader = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(loader)
    sys.modules[name] = module
    loader.loader.exec_module(module)
    kf, kb = getattr(module, f"{name}_fwd"), getattr(module, f"{name}_bwd")
    d, dx = meta["d"], meta["dx"]

    @triton_op(f"trace_aot::{name}", mutates_args={})
    def chain(dens: torch.Tensor, wf: torch.Tensor, wa: torch.Tensor, wb: torch.Tensor, tf32x3: bool) -> torch.Tensor:
        n = dens.shape[0]
        xout = dens.new_empty((n, dx))
        block, warps = CHAIN_FWD_LAUNCH
        wrap_triton(kf)[(triton.cdiv(n, block),)](dens, xout, wf, n, BN=block, PREC="tf32x3" if tf32x3 else "ieee",
                                                  num_warps=warps)
        return xout

    @triton_op(f"trace_aot::{name}_backward", mutates_args={})
    def chain_backward(dens: torch.Tensor, xin: torch.Tensor, gx: torch.Tensor, wa: torch.Tensor, wb: torch.Tensor,
                       tf32x3: bool) -> torch.Tensor:
        n = dens.shape[0]
        gs = dens.new_empty((n, dx))
        gd = dens.new_empty((n, d))
        block, warps = CHAIN_BWD_LAUNCH
        wrap_triton(kb)[(triton.cdiv(n, block),)](dens, xin, gx, gs, gd, wa, wb, n, BN=block,
                                                  PREC="tf32x3" if tf32x3 else "ieee", num_warps=warps)
        return gd

    def setup(ctx, inputs, output):
        dens, wf, wa, wb, tf32x3 = inputs
        ctx.save_for_backward(dens, output, wa, wb)
        ctx.tf32x3 = tf32x3

    def backward(ctx, grad):
        dens, xin, wa, wb = ctx.saved_tensors
        return chain_backward(dens, xin, grad.contiguous(), wa, wb, ctx.tf32x3), None, None, None, None

    chain.register_autograd(backward, setup_context=setup)
    _CHAINS[name] = chain
    return chain, weights, meta
