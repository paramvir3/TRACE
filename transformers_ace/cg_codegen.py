"""Generated, factorised Clebsch-Gordan kernels for the exported TRACE program (inference-speed Tier 4.4b, 2026-11-19).

A shared-weight tensor product is a sum of paths p = (l1, l2 -> l3), each the product of learned channel weights and a
fixed Clebsch-Gordan block: T_p[(u, i), (v, j), (w, k)] = W_p[u, v, w] * C_p[i, j, k] (C_p includes the path weight).
The dense table T (Tier 4.1) ignores that: for the H100 model it is 12.6 % non-zero and costs 216k multiply-adds per atom.
Evaluated in factorised order,

    X_{p,k}[n, u, v] = sum_{(i, j): C_p[i, j, k] != 0} C_p[i, j, k] a[n, u, i] b[n, v, j]        (only the non-zeros)
    out[n, w, k]    += X_{p,k}[n, (u v)] @ W_p[(u v), w]                                          (tensor-core GEMM)

it costs ~22k (estimate). This module generates one straight-line Triton kernel per tensor product (forward and
hand-written backward) with every non-zero C_p entry baked in as a literal, writes it to a file (Triton needs source),
imports it, and registers it as a torch.library.triton_op with its backward. Exact up to summation order; the
matrix products use IEEE fp32 or compensated TF32 ("tf32x3").
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import torch

_MIN_DOT = 16


def _pow2(x: int) -> int:
    p = 1
    while p < x:
        p *= 2
    return p


def codegen_spec(source):
    """Everything the generator needs from an ExportableFullyConnectedTensorProduct, as plain Python data."""
    return {"input1_blocks": tuple(source.input1_blocks), "input2_blocks": tuple(source.input2_blocks),
            "output_blocks": tuple(source.output_blocks), "paths": path_specs(source)}


def path_specs(source):
    """From an ExportableFullyConnectedTensorProduct: per path the blocks, C_p (with the path weight) and W_p."""
    specs = []
    for index, (i1, i2, io, has_weight, path_weight, path_shape) in enumerate(source.instructions):
        if not has_weight:
            raise ValueError("generated CG kernels need weighted paths")
        u, v, w = path_shape
        start, stop = source.weight_slices[index]
        weight = source.weight[start:stop].detach().double().reshape(u, v, w)
        wigner = getattr(source, f"wigner_{index}").detach().double() * path_weight
        specs.append({"i1": i1, "i2": i2, "io": io, "u": u, "v": v, "w": w, "C": wigner.cpu(), "W": weight.cpu()})
    return specs


def merge_self_product(spec: dict, tol: float = 1e-12) -> dict:
    """Tier 5.1 (2026-11-24): the spec of B(A, A) with every mirror path pair merged (exact for equal inputs).

    For identical inputs, path q = (i2, i1 -> io) builds the outer products of path p = (i1, i2 -> io) with the two
    factors exchanged: sum C_q[j,i,k] W_q[v,u,w] A[u,i] A[v,j]... with C_q.permute(1, 0, 2) = r C_p (r is fixed by the
    path weights and the 3j symmetry, (-1)^(l1+l2+l3) up to normalisation). So q is dropped and p's weights become
    W_p + r W_q.permute(1, 0, 2). Paths with i1 == i2 stay. Only valid when the op is called with a is b; the caller
    must enforce that (DenseExportableTensorProduct.mark_self_product)."""
    if tuple(spec["input1_blocks"]) != tuple(spec["input2_blocks"]):
        raise ValueError("merge_self_product needs a product whose two inputs have the same blocks")
    by_key = {(s["i1"], s["i2"], s["io"]): s for s in spec["paths"]}
    merged = []
    for s in spec["paths"]:
        i1, i2, io = s["i1"], s["i2"], s["io"]
        if i1 > i2:
            if (i2, i1, io) not in by_key:
                raise ValueError("merge_self_product: a path has no mirror")
            continue
        if i1 == i2:
            merged.append(dict(s))
            continue
        q = by_key.get((i2, i1, io))
        if q is None:
            raise ValueError("merge_self_product: a path has no mirror")
        cp, cq = s["C"], q["C"].permute(1, 0, 2)
        k = int(cp.abs().argmax())
        r = float(cq.reshape(-1)[k] / cp.reshape(-1)[k])
        if float((cq - r * cp).abs().max()) > tol * float(cp.abs().max()):
            raise ValueError("merge_self_product: mirror Clebsch-Gordan blocks are not proportional")
        out = dict(s)
        out["W"] = s["W"] + r * q["W"].permute(1, 0, 2)
        merged.append(out)
    return {"input1_blocks": tuple(spec["input1_blocks"]), "input2_blocks": tuple(spec["input2_blocks"]),
            "output_blocks": tuple(spec["output_blocks"]), "paths": merged}


def _blocks(blocks):
    out, start = [], 0
    for mul, _, dim in blocks:
        out.append((start, mul, dim))
        start += mul * dim
    return out, start


def _pad16(x: int) -> int:
    return max(_MIN_DOT, _pow2(x))


def _pairs(C):
    """(i, j) pairs with a non-zero C[i, j, :] and, per pair, the (k, c) entries."""
    da, db, do = C.shape
    out = []
    for i in range(da):
        for j in range(db):
            ks = [(k, float(C[i, j, k])) for k in range(do) if C[i, j, k] != 0]
            if ks:
                out.append((i, j, ks))
    return out


def path_costs(paths):
    """Tier 5.2 (2026-11-24): multiply-adds per row of each evaluation order of each path, with tl.dot's padding
    (every dot dimension >= 16, a power of two). x: X_k = sum C a b, then X_k @ W (current); za / zb: W contracted
    with a / b first by one dot per component, then the other input through C elementwise."""
    costs = []
    for s in paths:
        ma, mb, mo = s["ma"], s["mb"], s["mo"]
        da, db, do = s["C"].shape
        nnz = int((s["C"] != 0).sum())
        npairs = len(_pairs(s["C"]))
        c = {"x": nnz * ma * mb + do * _pad16(ma * mb) * _pad16(mo)}
        if _pow2(mo) == mo and mb * mo >= _MIN_DOT:
            c["za"] = da * _pad16(ma) * mb * mo + npairs * mb * mo + nnz * mo
        if _pow2(mo) == mo and ma * mo >= _MIN_DOT:
            c["zb"] = db * _pad16(mb) * ma * mo + npairs * ma * mo + nnz * mo
        costs.append(c)
    return costs


def choose_orders(paths, strategy: str):
    """Order per path: 'x' everywhere (the 4.4b kernel), 'za' / 'zb' where possible, or 'auto' (cheapest; x on ties)."""
    out = []
    for c in path_costs(paths):
        if strategy == "x":
            out.append("x")
        elif strategy in ("za", "zb"):
            out.append(strategy if strategy in c else "x")
        elif strategy == "auto":
            out.append(min(c, key=lambda k: (c[k], k != "x")))
        else:
            raise ValueError(f"unknown CG strategy {strategy!r}")
    return out


def reference_bilinear_strategy(blocks_a, blocks_b, blocks_o, paths, x: torch.Tensor, y: torch.Tensor,
                                strategy: str) -> torch.Tensor:
    """The generated kernel's algorithm for each path's chosen order, in plain PyTorch (for tests)."""
    ba, _ = _blocks(blocks_a)
    bb, _ = _blocks(blocks_b)
    bo, d_o = _blocks(blocks_o)
    n = x.shape[0]
    out = x.new_zeros((n, d_o))
    for s, order in zip(paths, choose_orders(paths, strategy)):
        (oa, ma, na), (ob, mb, nb), (oo, mo, no) = ba[s["ia"]], bb[s["ib"]], bo[s["io"]]
        a = x[:, oa:oa + ma * na].reshape(n, ma, na)
        b = y[:, ob:ob + mb * nb].reshape(n, mb, nb)
        W = s["W"].to(x)
        C = s["C"]
        if order == "x":
            out += reference_bilinear(blocks_a, blocks_b, blocks_o, [s], x, y)
            continue
        acc = x.new_zeros((n, mo, no))
        if order == "za":
            z = {i: (a[:, :, i] @ W.reshape(ma, mb * mo)).reshape(n, mb, mo) for i in range(na)}
            for i, j, ks in _pairs(C):
                t = (z[i] * b[:, :, j, None]).sum(1)
                for k, c in ks:
                    acc[:, :, k] += c * t
        else:
            Wb = W.permute(1, 0, 2).reshape(mb, ma * mo)
            z = {j: (b[:, :, j] @ Wb).reshape(n, ma, mo) for j in range(nb)}
            for i, j, ks in _pairs(C):
                t = (z[j] * a[:, :, i, None]).sum(1)
                for k, c in ks:
                    acc[:, :, k] += c * t
        out[:, oo:oo + mo * no] += acc.reshape(n, mo * no)
    return out


def _emit_bilinear(emit, kname, blocks_a, blocks_b, blocks_o, paths, strategy: str = "x"):
    """One straight-line kernel out[n, (w, k)] = sum_p sum_{i,j: C!=0} C[i,j,k] W[u,v,w] a[n,(u,i)] b[n,(v,j)].

    ``paths``: dicts with ia, ib, io (block indices), ma, mb, mo (multiplicities), C [da, db, do], W [ma, mb, mo].
    Per path the order is chosen by ``choose_orders(paths, strategy)`` (Tier 5.2, 2026-11-24):
      x  (Tier 4.4b): X_k = sum_ij C (a_i outer b_j) [BN, ma mb], then X_k @ W [ma mb, WP], WP = max(16, pow2(mo));
      za: z_i = a_i [BN, ma (padded to 16)] @ W [ma, mb mo]; t_ij = sum_v z_i[:, v, :] b_j[:, v]; out_k += C t_ij;
      zb: z_j = b_j [BN, mb (padded)] @ W [mb, ma mo];       t_ij = sum_u z_j[:, u, :] a_i[:, u]; out_k += C t_ij.
    Returns the packed weights and whether two widths meet in one output column (then the output must be zeroed and
    accumulated atomically)."""
    ba, d_a = _blocks(blocks_a)
    bb, d_b = _blocks(blocks_b)
    bo, d_o = _blocks(blocks_o)
    orders = choose_orders(paths, strategy)
    for s, order in zip(paths, orders):
        if _pow2(s["ma"]) != s["ma"] or _pow2(s["mb"]) != s["mb"]:
            raise ValueError("generated CG kernels need power-of-two multiplicities")
        if order == "x" and s["ma"] * s["mb"] < _MIN_DOT:
            raise ValueError("generated CG kernels need ma * mb >= 16 (tensor-core dot)")
    pieces, offsets, cursor = [], [], 0
    for s, order in zip(paths, orders):
        ma, mb, mo = s["ma"], s["mb"], s["mo"]
        if order == "x":
            wp = _pad16(mo)
            w = torch.zeros(ma * mb, wp, dtype=torch.float64)
            w[:, :mo] = s["W"].reshape(ma * mb, mo)
            width = wp
        elif order == "za":
            w = torch.zeros(_pad16(ma), mb * mo, dtype=torch.float64)
            w[:ma] = s["W"].reshape(ma, mb * mo)
            width = mo
        else:
            w = torch.zeros(_pad16(mb), ma * mo, dtype=torch.float64)
            w[:mb] = s["W"].permute(1, 0, 2).reshape(mb, ma * mo)
            width = mo
        pieces.append(w.reshape(-1))
        offsets.append((cursor, w.shape[1], width))
        cursor += w.numel()
    # Schedule (2026-11-19, after the first tuning sweep measured 436-12,000 register spills in every configuration
    # with all inputs preloaded): paths ordered by output block; each path loads the input columns it uses at its
    # start (re-reads hit L1/L2), and each output component is stored as soon as its last path has contributed, so
    # few values are live at once.
    order_q = sorted(range(len(paths)), key=lambda q: (paths[q]["io"], q))
    remaining = {}
    for s in paths:
        for k in range(s["C"].shape[2]):
            if (s["C"][:, :, k] != 0).any():
                remaining[(s["io"], k)] = remaining.get((s["io"], k), 0) + 1
    widths = {}
    for q, s in enumerate(paths):
        for k in range(s["C"].shape[2]):
            if (s["C"][:, :, k] != 0).any():
                widths.setdefault((s["io"], k), set()).add(offsets[q][2])
    multi = any(len(v) > 1 for v in widths.values())
    for bi, (off, mul, dim) in enumerate(bo):
        for k in range(dim):
            if (bi, k) not in remaining:
                raise ValueError("generated CG kernels need every output component reached by a path")
    emit("@triton.jit")
    emit(f"def {kname}(a, b, wf, out, n_rows, BN: tl.constexpr, PREC: tl.constexpr):")
    emit("    rows = tl.program_id(0) * BN + tl.arange(0, BN)")
    emit("    rm = rows < n_rows")
    acc = {}

    def accumulate(s, k, width, expr):
        key = (s["io"], k, width)
        if key in acc:
            emit(f"    {acc[key]} += {expr}")
        else:
            acc[key] = f"o{s['io']}_{k}_{width}"
            emit(f"    {acc[key]} = {expr}")
        remaining[(s["io"], k)] -= 1
        if remaining[(s["io"], k)] == 0:
            off, mul, dim = bo[s["io"]]
            fn = "tl.atomic_add" if multi else "tl.store"
            for wdt in sorted(widths[(s["io"], k)]):
                emit(f"    {fn}(out + rows[:, None] * {d_o} + {off} + tl.arange(0, {wdt})[None, :] * {dim} + {k}, "
                     f"{acc[(s['io'], k, wdt)]}, mask=rm[:, None] & (tl.arange(0, {wdt}) < {mul})[None, :])")

    for q in order_q:
        s, order = paths[q], orders[q]
        off_w, ncols, width = offsets[q]
        ma, mb, mo = s["ma"], s["mb"], s["mo"]
        da, db, do = s["C"].shape
        (oa, mula, dima), (ob, mulb, dimb) = ba[s["ia"]], bb[s["ib"]]
        pairs = _pairs(s["C"])
        need_a = sorted({i for i, _, _ in pairs})
        need_b = sorted({j for _, j, _ in pairs})
        if order == "x":
            for i in need_a:
                emit(f"    pa{i} = tl.load(a + rows[:, None] * {d_a} + {oa} + tl.arange(0, {mula})[None, :] * {dima} + {i}, "
                     f"mask=rm[:, None], other=0.0)")
            for j in need_b:
                emit(f"    pb{j} = tl.load(b + rows[:, None] * {d_b} + {ob} + tl.arange(0, {mulb})[None, :] * {dimb} + {j}, "
                     f"mask=rm[:, None], other=0.0)")
            emit(f"    w = tl.load(wf + {off_w} + tl.arange(0, {ma * mb})[:, None] * {ncols} + tl.arange(0, {ncols})[None, :])")
            for k in range(do):
                terms = [(i, j, float(s["C"][i, j, k])) for i in range(da) for j in range(db) if s["C"][i, j, k] != 0]
                if not terms:
                    continue
                expr = " + ".join(f"({c!r}) * (pa{i}[:, :, None] * pb{j}[:, None, :])" for i, j, c in terms)
                emit(f"    x = {expr}")
                accumulate(s, k, width, f"tl.dot(tl.reshape(x, (BN, {ma * mb})), w, input_precision=PREC)")
            continue
        # za / zb: one dot per component of the contracted input, then the other input elementwise through C
        first, other = ("a", "b") if order == "za" else ("b", "a")
        mf, mo_other = (ma, mb) if order == "za" else (mb, ma)
        pf = _pad16(mf)
        f_off, f_mul, f_dim, f_width = (oa, mula, dima, d_a) if order == "za" else (ob, mulb, dimb, d_b)
        o_off, o_mul, o_dim, o_width = (ob, mulb, dimb, d_b) if order == "za" else (oa, mula, dima, d_a)
        need_f = need_a if order == "za" else need_b
        need_o = need_b if order == "za" else need_a
        emit(f"    wz = tl.load(wf + {off_w} + tl.arange(0, {pf})[:, None] * {ncols} + tl.arange(0, {ncols})[None, :])")
        for c_ in need_f:
            emit(f"    q{first}{c_} = tl.load({first} + rows[:, None] * {f_width} + {f_off} + tl.arange(0, {pf})[None, :] * {f_dim} + {c_}, "
                 f"mask=rm[:, None] & (tl.arange(0, {pf}) < {f_mul})[None, :], other=0.0)")
            emit(f"    z{c_} = tl.reshape(tl.dot(q{first}{c_}, wz, input_precision=PREC), (BN, {mo_other}, {mo}))")
        for c_ in need_o:
            emit(f"    p{other}{c_} = tl.load({other} + rows[:, None] * {o_width} + {o_off} + tl.arange(0, {o_mul})[None, :] * {o_dim} + {c_}, "
                 f"mask=rm[:, None], other=0.0)")
        per_k = {}
        for i, j, ks in pairs:
            zf, po = (i, j) if order == "za" else (j, i)
            emit(f"    t = tl.sum(z{zf} * p{other}{po}[:, :, None], axis=1)")
            for k, c in ks:
                per_k.setdefault(k, []).append(f"({c!r}) * t")
                emit(f"    t{k} = {' + '.join(per_k[k])}" if len(per_k[k]) == 1 else f"    t{k} += ({c!r}) * t")
        for k in sorted(per_k):
            accumulate(s, k, width, f"t{k}")
    emit("")
    return torch.cat(pieces), multi


def _transposed_paths(spec: dict):
    """The two backward products as forward products (exact: the CG product is bilinear).

    out[n,(w,k)] = sum C[i,j,k] W[u,v,w] a[n,(u,i)] b[n,(v,j)] gives, for the gradient g of out,
      grad_a[n,(u,i)] = sum C[i,j,k] W[u,v,w] g[n,(w,k)] b[n,(v,j)]   (product of g and b: C -> C[k,j,i], W -> W[w,v,u])
      grad_b[n,(v,j)] = sum C[i,j,k] W[u,v,w] a[n,(u,i)] g[n,(w,k)]   (product of a and g: C -> C[i,k,j], W -> W[u,w,v])
    """
    fwd, ga, gb = [], [], []
    for s in spec["paths"]:
        C, W = s["C"], s["W"]
        fwd.append({"ia": s["i1"], "ib": s["i2"], "io": s["io"], "ma": s["u"], "mb": s["v"], "mo": s["w"], "C": C, "W": W})
        ga.append({"ia": s["io"], "ib": s["i2"], "io": s["i1"], "ma": s["w"], "mb": s["v"], "mo": s["u"],
                   "C": C.permute(2, 1, 0).contiguous(), "W": W.permute(2, 1, 0).contiguous()})
        gb.append({"ia": s["i1"], "ib": s["io"], "io": s["i2"], "ma": s["u"], "mb": s["w"], "mo": s["v"],
                   "C": C.permute(0, 2, 1).contiguous(), "W": W.permute(0, 2, 1).contiguous()})
    return fwd, ga, gb


def generate_source(spec: dict, name: str):
    """Triton source of three kernels (forward, grad_a, grad_b; each a generated bilinear product), their packed
    weight buffers (float64; cast at use), and shape metadata."""
    i1, i2, o = spec["input1_blocks"], spec["input2_blocks"], spec["output_blocks"]
    fwd, ga, gb = _transposed_paths(spec)
    strategy = spec.get("strategy", "x")
    L = []
    emit = L.append
    emit("import triton\nimport triton.language as tl\n\n")
    w_f, m_f = _emit_bilinear(emit, f"{name}_fwd", i1, i2, o, fwd, strategy)
    w_a, m_a = _emit_bilinear(emit, f"{name}_ga", o, i2, i1, ga, strategy)
    w_b, m_b = _emit_bilinear(emit, f"{name}_gb", i1, o, i2, gb, strategy)
    meta = {"d_a": _blocks(i1)[1], "d_b": _blocks(i2)[1], "d_o": _blocks(o)[1], "zero": (m_f, m_a, m_b)}
    return "\n".join(L) + "\n", [w_f, w_a, w_b], meta


def legacy_reduction_backward_source(spec: dict, name: str):
    """LEGACY (2026-11-19, superseded the same day by the transposed products in generate_source; kept for the
    record): the first backward, one reduction per non-zero C entry. 1.11 ms per call at 10,241 rows on pc10, 4x its
    forward."""
    b1, d_a = _blocks(spec["input1_blocks"])
    b2, d_b = _blocks(spec["input2_blocks"])
    bo, d_o = _blocks(spec["output_blocks"])
    specs = spec["paths"]
    for s in specs:
        for key in ("u", "v"):
            if _pow2(s[key]) != s[key]:
                raise ValueError("generated CG kernels need power-of-two multiplicities")
        if s["u"] * s["v"] < _MIN_DOT:
            raise ValueError("generated CG kernels need u * v >= 16 (tensor-core dot)")
    # packed weights: forward [u v, WP] and backward [WP, u v] per path, WP = max(16, pow2(w))
    pieces_f, pieces_b, offsets = [], [], []
    cursor = 0
    for s in specs:
        wp = max(_MIN_DOT, _pow2(s["w"]))
        wf = torch.zeros(s["u"] * s["v"], wp, dtype=torch.float64)
        wf[:, : s["w"]] = s["W"].reshape(s["u"] * s["v"], s["w"])
        pieces_f.append(wf.reshape(-1))
        pieces_b.append(wf.t().contiguous().reshape(-1))
        offsets.append((cursor, wp))
        cursor += wf.numel()
    L = []
    emit = L.append
    emit("import triton\nimport triton.language as tl\n\n")
    # ---------------- forward ----------------
    emit("@triton.jit")
    emit(f"def {name}_fwd(a, b, wf, out, n_rows, BN: tl.constexpr, PREC: tl.constexpr):")
    emit("    rows = tl.program_id(0) * BN + tl.arange(0, BN)")
    emit("    rm = rows < n_rows")
    def load_cols(prefix, ptr, blocks, width, used):
        for bi, (off, mul, dim) in enumerate(blocks):
            for i in range(dim):
                if (bi, i) in used:
                    emit(f"    {prefix}{bi}_{i} = tl.load({ptr} + rows[:, None] * {width} + {off} + "
                         f"tl.arange(0, {mul})[None, :] * {dim} + {i}, mask=rm[:, None], other=0.0)")
    used_a = {(s["i1"], i) for s in specs for i in range(s["C"].shape[0])}
    used_b = {(s["i2"], j) for s in specs for j in range(s["C"].shape[1])}
    load_cols("a", "a", b1, d_a, used_a)
    load_cols("b", "b", b2, d_b, used_b)
    acc = {}
    for p, s in enumerate(specs):
        off_w, wp = offsets[p]
        u, v = s["u"], s["v"]
        d1, d2, d3 = s["C"].shape
        emit(f"    w{p} = tl.load(wf + {off_w} + tl.arange(0, {u * v})[:, None] * {wp} + tl.arange(0, {wp})[None, :])")
        for k in range(d3):
            terms = [(i, j, float(s["C"][i, j, k])) for i in range(d1) for j in range(d2) if s["C"][i, j, k] != 0]
            if not terms:
                continue
            expr = " + ".join(f"({c!r}) * (a{s['i1']}_{i}[:, :, None] * b{s['i2']}_{j}[:, None, :])" for i, j, c in terms)
            emit(f"    x = {expr}")
            key = (s["io"], k, wp)
            dot = f"tl.dot(tl.reshape(x, (BN, {u * v})), w{p}, input_precision=PREC)"
            if key in acc:
                emit(f"    {acc[key]} += {dot}")
            else:
                acc[key] = f"o{s['io']}_{k}_{wp}"
                emit(f"    {acc[key]} = {dot}")
    # store (outputs with several WP widths for the same (io, k) are summed into one store)
    stores = {}
    for (io, k, wp), var in acc.items():
        stores.setdefault((io, k), []).append((wp, var))
    for (io, k), items in stores.items():
        off, mul, dim = bo[io]
        for wp, var in items:
            emit(f"    tl.atomic_add(out + rows[:, None] * {d_o} + {off} + tl.arange(0, {wp})[None, :] * {dim} + {k}, {var}, "
                 f"mask=rm[:, None] & (tl.arange(0, {wp}) < {mul})[None, :])" if len(items) > 1 else
                 f"    tl.store(out + rows[:, None] * {d_o} + {off} + tl.arange(0, {wp})[None, :] * {dim} + {k}, {var}, "
                 f"mask=rm[:, None] & (tl.arange(0, {wp}) < {mul})[None, :])")
    emit("")
    # ---------------- backward ----------------
    emit("@triton.jit")
    emit(f"def {name}_bwd(a, b, wb, g, grad_a, grad_b, n_rows, BN: tl.constexpr, PREC: tl.constexpr):")
    emit("    rows = tl.program_id(0) * BN + tl.arange(0, BN)")
    emit("    rm = rows < n_rows")
    load_cols("a", "a", b1, d_a, used_a)
    load_cols("b", "b", b2, d_b, used_b)
    g_needed = sorted({(s["io"], k, offsets[p][1]) for p, s in enumerate(specs) for k in range(s["C"].shape[2])})
    for io, k, wp in g_needed:
        off, mul, dim = bo[io]
        emit(f"    g{io}_{k}_{wp} = tl.load(g + rows[:, None] * {d_o} + {off} + tl.arange(0, {wp})[None, :] * {dim} + {k}, "
             f"mask=rm[:, None] & (tl.arange(0, {wp}) < {mul})[None, :], other=0.0)")
    ga, gb = set(), set()
    for p, s in enumerate(specs):
        off_w, wp = offsets[p]
        u, v = s["u"], s["v"]
        d1, d2, d3 = s["C"].shape
        emit(f"    wt{p} = tl.load(wb + {off_w} + tl.arange(0, {wp})[:, None] * {u * v} + tl.arange(0, {u * v})[None, :])")
        for k in range(d3):
            terms = [(i, j, float(s["C"][i, j, k])) for i in range(d1) for j in range(d2) if s["C"][i, j, k] != 0]
            if not terms:
                continue
            emit(f"    gx = tl.reshape(tl.dot(g{s['io']}_{k}_{wp}, wt{p}, input_precision=PREC), (BN, {u}, {v}))")
            for i, j, c in terms:
                va, vb = f"ga{s['i1']}_{i}", f"gb{s['i2']}_{j}"
                ea = f"({c!r}) * tl.sum(gx * b{s['i2']}_{j}[:, None, :], axis=2)"
                eb = f"({c!r}) * tl.sum(gx * a{s['i1']}_{i}[:, :, None], axis=1)"
                emit(f"    {va} = {va} + {ea}" if va in ga else f"    {va} = {ea}")
                emit(f"    {vb} = {vb} + {eb}" if vb in gb else f"    {vb} = {eb}")
                ga.add(va)
                gb.add(vb)
    for bi, (off, mul, dim) in enumerate(b1):
        for i in range(dim):
            val = f"ga{bi}_{i}" if f"ga{bi}_{i}" in ga else f"tl.zeros((BN, {mul}), dtype=tl.float32)"
            emit(f"    tl.store(grad_a + rows[:, None] * {d_a} + {off} + tl.arange(0, {mul})[None, :] * {dim} + {i}, {val}, mask=rm[:, None])")
    for bi, (off, mul, dim) in enumerate(b2):
        for j in range(dim):
            val = f"gb{bi}_{j}" if f"gb{bi}_{j}" in gb else f"tl.zeros((BN, {mul}), dtype=tl.float32)"
            emit(f"    tl.store(grad_b + rows[:, None] * {d_b} + {off} + tl.arange(0, {mul})[None, :] * {dim} + {j}, {val}, mask=rm[:, None])")
    weights = [torch.cat(pieces_f), torch.cat(pieces_b)]
    meta = {"d_a": d_a, "d_b": d_b, "d_o": d_o, "multi_store": any(len(v) > 1 for v in stores.values())}
    return "\n".join(L) + "\n", weights, meta


def reference_forward(spec: dict, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The generated kernel's algorithm in plain PyTorch (same non-zero terms, same factorised order); for tests."""
    b1, _ = _blocks(spec["input1_blocks"])
    b2, _ = _blocks(spec["input2_blocks"])
    bo, d_o = _blocks(spec["output_blocks"])
    n = a.shape[0]
    out = a.new_zeros((n, d_o))
    for s in spec["paths"]:
        (o1, m1, n1), (o2, m2, n2), (oo, mo, no) = b1[s["i1"]], b2[s["i2"]], bo[s["io"]]
        blk_a = a[:, o1:o1 + m1 * n1].reshape(n, m1, n1)
        blk_b = b[:, o2:o2 + m2 * n2].reshape(n, m2, n2)
        weight = s["W"].to(a).reshape(s["u"] * s["v"], s["w"])
        d1, d2, d3 = s["C"].shape
        for k in range(d3):
            x = a.new_zeros((n, s["u"], s["v"]))
            for i in range(d1):
                for j in range(d2):
                    c = float(s["C"][i, j, k])
                    if c != 0:
                        x = x + c * blk_a[:, :, i, None] * blk_b[:, None, :, j]
            out[:, oo + k: oo + mo * no: no] += x.reshape(n, -1) @ weight
    return out


def reference_bilinear(blocks_a, blocks_b, blocks_o, paths, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """_emit_bilinear's algorithm in plain PyTorch, for any of the three generated products; for tests."""
    return reference_forward({"input1_blocks": blocks_a, "input2_blocks": blocks_b, "output_blocks": blocks_o,
                              "paths": [{"i1": s["ia"], "i2": s["ib"], "io": s["io"], "u": s["ma"], "v": s["mb"],
                                         "w": s["mo"], "C": s["C"], "W": s["W"]} for s in paths]}, x, y)


_REGISTERED: dict = {}


def publish_source(path: Path, code: str) -> None:
    """Write a generated kernel source to the shared cache by one atomic replace (2026-11-27): the cache is shared
    between processes and hosts (pc10 and pc38 share one home), and an export importing the file while another
    rewrites it in place could read a truncated source. A unique temporary file in the same directory, then
    os.replace, so a reader sees the old or the new file, never a partial one."""
    import tempfile

    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(code)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def kernel_name(spec: dict) -> str:
    key = (spec["input1_blocks"], spec["input2_blocks"], spec["output_blocks"],
           [(s["i1"], s["i2"], s["io"], s["u"], s["v"], s["w"], s["C"].tolist()) for s in spec["paths"]])
    if spec.get("strategy", "x") != "x":                  # Tier 5.2: 'x' keeps the 4.4b names (existing caches valid)
        key = key + (spec["strategy"],)
    digest = hashlib.sha256(repr(key).encode()).hexdigest()[:16]
    return f"trace_cg_{digest}"


def op_for(spec: dict):
    """The registered op for this spec (built on first use in this process)."""
    name = spec.get("_name") or kernel_name(spec)
    spec["_name"] = name
    if name not in _REGISTERED:
        build(spec)
    return _REGISTERED[name][0]


def build(spec: dict, cache_dir: str | None = None):
    """Generate, import and register the kernels for one tensor product. Returns (op, [wf, wa, wb] float64, meta).

    The kernel depends only on the blocks and the C_p (the digest); the learned W_p are buffers passed at run time,
    so contractions with the same paths share one kernel."""
    import triton
    from torch.library import triton_op, wrap_triton

    name = kernel_name(spec)
    code, weights, meta = generate_source(spec, name)
    if name in _REGISTERED:
        return _REGISTERED[name][0], weights, meta
    directory = Path(cache_dir or os.environ.get("TRACE_CG_CACHE", os.path.join(
        os.environ.get("TORCHINDUCTOR_CACHE_DIR", os.path.expanduser("~/.cache")), "trace_cg")))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.py"
    publish_source(path, code)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    kf, ka, kb = (getattr(module, f"{name}_{k}") for k in ("fwd", "ga", "gb"))
    # Per-kernel (rows per program, warps), first measured on pc10 at 10,241 rows, 2026-11-19 (profiles/tune_cg2.log).
    # Re-swept on pc38 (GPU idle) 2026-11-20 with tf32x3 alongside: forward 0.142, grad_a 0.144, grad_b 0.142 ms at
    # (16, 4) in IEEE (grad_b was 0.191 ms at (16, 2)); tf32x3's best is 0.138-0.141 ms, no gain, so IEEE stays.
    # TRACE_CG_BLOCK / _WARPS override.
    configs = {kf: (16, 4), ka: (16, 4), kb: (16, 4)}
    if "TRACE_CG_BLOCK" in os.environ:
        configs = {k: (int(os.environ["TRACE_CG_BLOCK"]), int(os.environ.get("TRACE_CG_WARPS", 4))) for k in configs}
    zero_f, zero_a, zero_b = meta["zero"]
    d_a, d_b, d_o = meta["d_a"], meta["d_b"], meta["d_o"]

    def launch(kernel, x, y, w, width, zero, tf32x3):
        n = x.shape[0]
        out = x.new_zeros((n, width)) if zero else x.new_empty((n, width))
        block, warps = configs[kernel]
        wrap_triton(kernel)[(triton.cdiv(n, block),)](x, y, w, out, n, BN=block, PREC="tf32x3" if tf32x3 else "ieee",
                                                      num_warps=warps)
        return out

    @triton_op(f"trace_aot::{name}", mutates_args={})
    def cg(a: torch.Tensor, b: torch.Tensor, wf: torch.Tensor, wa: torch.Tensor, wb: torch.Tensor,
           tf32x3: bool) -> torch.Tensor:
        return launch(kf, a, b, wf, d_o, zero_f, tf32x3)

    @triton_op(f"trace_aot::{name}_backward", mutates_args={})
    def cg_backward(a: torch.Tensor, b: torch.Tensor, wa: torch.Tensor, wb: torch.Tensor, g: torch.Tensor,
                    tf32x3: bool) -> tuple[torch.Tensor, torch.Tensor]:
        return launch(ka, g, b, wa, d_a, zero_a, tf32x3), launch(kb, a, g, wb, d_b, zero_b, tf32x3)

    def setup(ctx, inputs, output):
        a, b, wf, wa, wb, tf32x3 = inputs
        ctx.save_for_backward(a, b, wa, wb)
        ctx.tf32x3 = tf32x3

    def backward(ctx, grad):
        a, b, wa, wb = ctx.saved_tensors
        grad_a, grad_b = cg_backward(a, b, wa, wb, grad.contiguous(), ctx.tf32x3)
        return grad_a, grad_b, None, None, None, None

    cg.register_autograd(backward, setup_context=setup)
    _REGISTERED[name] = (cg, path)
    return cg, weights, meta
