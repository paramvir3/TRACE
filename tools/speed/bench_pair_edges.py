"""Tier 5.4 prototype (2026-11-24): is a pair-symmetric edge-feature forward faster than the current kernel?

Edge e1 = (sender j -> receiver i) with vector v and its mirror e2 = (i -> j) with -v share r, the spline interval and
Y_l(-u) = (-1)^l Y_l(u). The density/attention edge feature of an edge is g_{species of its sender}(r) Y(direction), so
for a mixed-species pair the two spline rows differ and both are read; for a same-species pair one read serves both.

Measured here, on a real LAMMPS edge list (receiver-sorted, local receivers) and the real model's spline table:
  T_cur  = the package's kernel (fused_edges_triton.edge_feature_sum, its own launch choice) on all edges;
  T_pair = the pair kernel on the local-local pairs + the same package kernel on the remaining (ghost-sender) edges.
The prototype's output must equal the current kernel's to float32 round-off before any time is reported.

Pre-registered decision (2026-11-24, before the first run): build 5.4 only if T_pair <= 0.85 T_cur on water for
both W = 1 (density) and W = 2 (attention aggregation). Forward only: the backward shares the same geometry/spline
work and the same scattered second end, so a forward that does not gain is taken as a no for the step.

    python tools/speed/bench_pair_edges.py INPUT.pt EDGEFUSION.pt
"""
import sys

import torch
import triton
import triton.language as tl

import transformers_ace.fused_edges_triton as k


@triton.jit
def _pair_fwd(vec, sp_j, sp_i, rcv_i, rcv_j, w1, w2, table, out, n_pairs, F_TOTAL, knots, consts,
              M0: tl.constexpr, M1: tl.constexpr, M2: tl.constexpr, P0: tl.constexpr, P1: tl.constexpr,
              P2: tl.constexpr, W: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr, ENDS: tl.constexpr,
              JMODE: tl.constexpr = 0):
    r_min, step, r_max = tl.load(consts + 0), tl.load(consts + 1), tl.load(consts + 2)
    s0, s1, s2 = tl.load(consts + 3), tl.load(consts + 4), tl.load(consts + 5)
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    em = p < n_pairs
    x = tl.load(vec + 3 * p + 0, mask=em, other=1.0)
    y = tl.load(vec + 3 * p + 1, mask=em, other=0.0)
    z = tl.load(vec + 3 * p + 2, mask=em, other=0.0)
    r = tl.sqrt(x * x + y * y + z * z)
    rinv = 1.0 / tl.maximum(r, 1e-12)
    u = (tl.minimum(r, r_max) - r_min) / step
    kk = tl.minimum(tl.maximum(tl.floor(u), 0.0), knots - 2.0)
    t = u - kk
    sj = tl.load(sp_j + p, mask=em, other=0)
    si = tl.load(sp_i + p, mask=em, other=0)
    row_j = sj * (knots - 1) + kk.to(tl.int64)
    row_i = si * (knots - 1) + kk.to(tl.int64)
    diff = em & (si != sj)
    # e1 (sender j): spline of species j. e2 (sender i): species i, read only where it differs.
    a0, _, w0, k0 = k._spline(table, row_j, em, t, r, r_max, step, F_TOTAL, 0, M0, P0)
    a1, _, w1i, k1 = k._spline(table, row_j, em, t, r, r_max, step, F_TOTAL, M0, M1, P1)
    a2, _, w2i, k2 = k._spline(table, row_j, em, t, r, r_max, step, F_TOTAL, M0 + M1, M2, P2)
    b0, _, _, _ = k._spline(table, row_i, diff, t, r, r_max, step, F_TOTAL, 0, M0, P0)
    b1, _, _, _ = k._spline(table, row_i, diff, t, r, r_max, step, F_TOTAL, M0, M1, P1)
    b2, _, _, _ = k._spline(table, row_i, diff, t, r, r_max, step, F_TOTAL, M0 + M1, M2, P2)
    b0 = tl.where(diff[:, None], b0, a0)
    b1 = tl.where(diff[:, None], b1, a1)
    b2 = tl.where(diff[:, None], b2, a2)
    y1, y2 = k._harmonics(x * rinv, y * rinv, z * rinv)
    fa0 = s0 * a0
    fa1 = s1 * a1[:, :, None] * y1[:, None, :]
    fa2 = s2 * a2[:, :, None] * y2[:, None, :]
    fb0 = s0 * b0
    fb1 = -(s1 * b1[:, :, None] * y1[:, None, :])           # Y_1(-u) = -Y_1(u)
    fb2 = s2 * b2[:, :, None] * y2[:, None, :]              # Y_2(-u) = Y_2(u)
    m4 = tl.arange(0, 4)[None, None, :]
    m8 = tl.arange(0, 8)[None, None, :]
    k1 = k1[:, :, None] & (m4 < 3)
    k2 = k2[:, :, None] & (m8 < 5)
    i = tl.load(rcv_i + p, mask=em, other=0)
    j = tl.load(rcv_j + p, mask=em, other=0)
    if ENDS:
        i_first = tl.min(tl.where(em, i, 2147483647), axis=0)
        i_last = tl.max(tl.where(em, i, -1), axis=0)
        is_first = em & (i == i_first)
        is_last = em & (i == i_last) & (i != i_first)
        is_mid = em & (i != i_first) & (i != i_last)
    for h in tl.static_range(W):
        wa = tl.load(w1 + p * W + h, mask=em, other=0.0)
        wb = tl.load(w2 + p * W + h, mask=em, other=0.0)
        va0, va1, va2 = wa[:, None] * fa0, wa[:, None, None] * fa1, wa[:, None, None] * fa2
        if ENDS:
            k._sum_add(out, is_first, i_first, va0, va1, va2, w0, w1i, w2i, h, W, C, M0, M1, M2)
            k._sum_add(out, is_last, i_last, va0, va1, va2, w0, w1i, w2i, h, W, C, M0, M1, M2)
            sel = is_mid
        else:
            sel = em
        ro = (i * W + h) * C
        tl.atomic_add(out + ro[:, None] + w0[None, :], va0, mask=k0 & sel[:, None])
        tl.atomic_add(out + ro[:, None, None] + M0 + w1i[None, :, None] * 3 + m4, va1, mask=k1 & sel[:, None, None])
        tl.atomic_add(out + ro[:, None, None] + M0 + 3 * M1 + w2i[None, :, None] * 5 + m8, va2,
                      mask=k2 & sel[:, None, None])
        # JMODE (diagnosis only, wrong physics for 1 and 2): 0 = scatter to row j (correct); 1 = to row i (grouped);
        # 2 = no second end
        rj = (j * W + h) * C if JMODE == 0 else ro
        jm = em if JMODE != 2 else em & False
        k0 = k0 & jm[:, None]
        k1 = k1 & jm[:, None, None]
        k2 = k2 & jm[:, None, None]
        tl.atomic_add(out + rj[:, None] + w0[None, :], wb[:, None] * fb0, mask=k0)
        tl.atomic_add(out + rj[:, None, None] + M0 + w1i[None, :, None] * 3 + m4, wb[:, None, None] * fb1, mask=k1)
        tl.atomic_add(out + rj[:, None, None] + M0 + 3 * M1 + w2i[None, :, None] * 5 + m8, wb[:, None, None] * fb2,
                      mask=k2)


def timed(fn, reps=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    times = []
    for _ in range(5):
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) / reps)
    return sorted(times)[2], times


def main():
    inp, fus = sys.argv[1], sys.argv[2]
    dev = "cuda"
    d = torch.load(inp, weights_only=False)
    f = torch.load(fus, weights_only=False)
    table = f["table"].to(dev).contiguous()
    m0, m1, m2, s0, s1, s2 = f["blocks"]
    knots, r_min, step, r_max = f["knots"], f["r_min"], f["step"], f["r_max"]
    n_local = d["meta"]["n_local"]
    snd, rcv = d["edge_index"].to(dev)
    pos = d["pos"].to(dev)
    vec = (pos[snd] - pos[rcv] + d["edge_shift"].to(dev)).contiguous()
    zs = sorted(set(d["z"].tolist()))
    species = torch.searchsorted(torch.tensor(zs, device=dev), d["z"].to(dev))
    n_rows = n_local + 1
    C = m0 + 3 * m1 + 5 * m2
    local = snd < n_local
    # pairs: local-local edges with sender > receiver; their mirrors must be in the list
    key = rcv * n_local + snd.clamp_max(n_local - 1)
    e1 = torch.nonzero(local & (snd > rcv)).squeeze(1)
    mirror_key = snd[e1] * n_local + rcv[e1]
    order = torch.argsort(key)
    pos_in = torch.searchsorted(key[order], mirror_key)
    e2 = order[pos_in.clamp_max(order.numel() - 1)]
    ok = (key[e2] == mirror_key) & local[e2]
    print(f"edges {snd.numel()}, local-sender {int(local.sum())}, pairs {e1.numel()}, mirrors found {int(ok.sum())}, "
          f"max |v1 + v2| {float((vec[e1] + vec[e2]).abs().max()):.2e}")
    assert bool(ok.all()) and 2 * e1.numel() == int(local.sum())
    single = torch.nonzero(~local).squeeze(1)
    # the pair kernel's vector is e1's (sender j -> receiver i); its mirror uses -v exactly
    pv = vec[e1].contiguous()
    sp_j, sp_i = species[snd[e1]].contiguous(), species[rcv[e1]].contiguous()
    ri, rj = rcv[e1].contiguous(), snd[e1].contiguous()
    consts = k._params(vec, r_min, step, r_max, s0, s1, s2)
    p0, p1, p2 = k._pads(m0, m1, m2)
    print(f"mixed-species pairs {float((sp_i != sp_j).float().mean()):.3f}; single (ghost-sender) edges {single.numel()}")
    # reference full list with exact mirror vectors (so the comparison isolates the kernel, not the rounding of v)
    full_vec = vec.clone()
    full_vec[e2] = -vec[e1]
    for W in (1, 2):
        torch.manual_seed(W)
        wts = torch.ones(snd.numel(), W, device=dev) if W == 1 else torch.rand(snd.numel(), W, device=dev)
        sp_edge = species[snd].contiguous()

        def cur():
            return k.edge_feature_sum(full_vec, sp_edge, rcv, wts, table, n_rows, knots, r_min, step, r_max,
                                      m0, m1, m2, s0, s1, s2, -1)

        sv, ss, sr, sw = full_vec[single].contiguous(), sp_edge[single].contiguous(), rcv[single].contiguous(), wts[single].contiguous()
        wa, wb = wts[e1].contiguous(), wts[e2].contiguous()

        def pair(ends, block, warps):
            def run():
                out = k.edge_feature_sum(sv, ss, sr, sw, table, n_rows, knots, r_min, step, r_max, m0, m1, m2, s0, s1,
                                         s2, -1)
                _pair_fwd[(triton.cdiv(e1.numel(), block),)](pv, sp_j, sp_i, ri, rj, wa, wb, table, out, e1.numel(),
                                                            table.shape[-1], knots, consts, M0=m0, M1=m1, M2=m2,
                                                            P0=p0, P1=p1, P2=p2, W=W, C=C, BLOCK=block, ENDS=ends,
                                                            num_warps=warps)
                return out
            return run

        ref = cur()
        t_cur, all_cur = timed(cur)
        print(f"W={W}  current kernel (package launch): {t_cur:.3f} ms  {['%.3f' % x for x in all_cur]}")
        best = None
        for ends in (False, True):
            for block in (16, 32, 64):
                for warps in (1, 2, 4):
                    run = pair(ends, block, warps)
                    got = run()
                    rel = float((got - ref).abs().max()) / float(ref.abs().max())
                    assert rel <= 1e-5, (ends, block, warps, rel)
                    t, _ = timed(run)
                    print(f"W={W}  pair ENDS={int(ends)} BLOCK={block:2d} warps={warps}: {t:.3f} ms  "
                          f"(ratio {t / t_cur:.3f}, max rel diff {rel:.1e})")
                    best = min(best or (9e9,), (t, ends, block, warps))
        for jmode, name in ((1, "j-end to grouped row i"), (2, "no j-end")):
            def diag():
                out = torch.zeros(n_rows, W, C, device=dev)
                _pair_fwd[(triton.cdiv(e1.numel(), 16),)](pv, sp_j, sp_i, ri, rj, wa, wb, table, out, e1.numel(),
                                                         table.shape[-1], knots, consts, M0=m0, M1=m1, M2=m2,
                                                         P0=p0, P1=p1, P2=p2, W=W, C=C, BLOCK=16, ENDS=False,
                                                         num_warps=4, JMODE=jmode)
            td, _ = timed(diag)
            def diag0():
                out = torch.zeros(n_rows, W, C, device=dev)
                _pair_fwd[(triton.cdiv(e1.numel(), 16),)](pv, sp_j, sp_i, ri, rj, wa, wb, table, out, e1.numel(),
                                                         table.shape[-1], knots, consts, M0=m0, M1=m1, M2=m2,
                                                         P0=p0, P1=p1, P2=p2, W=W, C=C, BLOCK=16, ENDS=False,
                                                         num_warps=4, JMODE=0)
            t0, _ = timed(diag0)
            print(f"W={W}  DIAG pair kernel alone (BLOCK 16, warps 4): correct {t0:.3f} ms, {name} {td:.3f} ms")
        print(f"W={W}  BEST pair {best[0]:.3f} ms (ENDS={int(best[1])}, BLOCK={best[2]}, warps={best[3]}) vs current "
              f"{t_cur:.3f} ms: ratio {best[0] / t_cur:.3f}  (pre-registered: <= 0.85 to build)")


if __name__ == "__main__":
    main()
