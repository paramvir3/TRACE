"""Time the fused edge-feature kernels alone (Tier 4.3a tuning, 2026-11-19), at the size of the 10k CsPbI3 case.

Random edges, the H100 model's block sizes (M0, M1, M2 = 16, 8, 4), one and two weight columns; edge blocks and warp
counts swept. Prints ms per launch for the forward and the backward.

    python tools/speed/bench_fused_kernel.py [n_edges] [n_rows]
"""
import sys

import torch
import triton

import transformers_ace.fused_edges_triton as k


def timed(fn, reps=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


def main():
    n_edges = int(sys.argv[1]) if len(sys.argv) > 1 else 195584
    n_rows = int(sys.argv[2]) if len(sys.argv) > 2 else 10241
    torch.manual_seed(0)
    dev = "cuda"
    m0, m1, m2, knots, f_total = 16, 8, 4, 1024, 64
    s0, s1, s2 = 0.125, 0.2165, 0.2795
    table = torch.randn(4 * (knots - 1), 4, f_total, device=dev) * 0.1
    vec = torch.nn.functional.normalize(torch.randn(n_edges, 3, device=dev), dim=-1) * torch.empty(n_edges, 1, device=dev).uniform_(2.5, 6.0)
    species = torch.randint(0, 4, (n_edges,), device=dev)
    recv = torch.sort(torch.randint(0, n_rows, (n_edges,), device=dev)).values
    C = m0 + 3 * m1 + 5 * m2
    extra = {"SEGMENTED": False}
    for W in (1, 2):
        weights = torch.rand(n_edges, W, device=dev)
        out = torch.zeros(n_rows, W, C, device=dev)
        grad_out = torch.randn(n_rows, W, C, device=dev)
        gv, gw = torch.empty_like(vec), torch.empty_like(weights)
        p0, p1, p2 = k._pads(m0, m1, m2)
        for block in (16, 32, 64, 128):
            for warps in (1, 2, 4, 8):
                grid = (triton.cdiv(n_edges, block),)
                consts = k._params(vec, 0.5, 5.5 / 1023, 6.0, s0, s1, s2)
                fwd = lambda: k._fwd[grid](vec, species, recv, weights, table, out, n_edges, -1, f_total, knots, consts,
                                           M0=m0, M1=m1, M2=m2, P0=p0, P1=p1, P2=p2,
                                           W=W, C=C, BLOCK=block, num_warps=warps, **extra)
                bwd = lambda: k._bwd[grid](vec, species, recv, weights, table, grad_out, gv, gw, n_edges, -1, f_total,
                                           knots, consts, M0=m0, M1=m1, M2=m2, P0=p0,
                                           P1=p1, P2=p2, W=W, C=C, BLOCK=block, num_warps=warps)
                print(f"W={W} BLOCK={block:3d} warps={warps}  fwd {timed(fwd):7.3f} ms  bwd {timed(bwd):7.3f} ms", flush=True)


if __name__ == "__main__":
    main()
