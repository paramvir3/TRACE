"""Tier 6 G-2 (2026-11-24): launch sweep of the fused cutoff-softmax kernels at the water size (receiver-sorted
edges, DEG per receiver, H heads). Median of 5 x 50 launches per kernel and configuration.

    python tools/speed/bench_fused_softmax.py [n_nodes] [deg] [heads]
"""
import statistics
import sys

import torch
import triton

import transformers_ace.fused_softmax as k


def timed(fn, reps=50):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(5):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e) / reps * 1e3)
    return statistics.median(out)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 11665
    deg = int(sys.argv[2]) if len(sys.argv) > 2 else 93
    H = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    torch.manual_seed(0)
    recv = torch.arange(n, device="cuda").repeat_interleave(deg)
    E = recv.numel()
    logits = torch.randn(E, H, device="cuda")
    cut = torch.rand(E, device="cuda")
    mx = torch.zeros(n, H, device="cuda")
    ss = torch.exp(-mx)
    alpha = torch.empty_like(logits)
    g = torch.randn_like(logits)
    gs = torch.zeros_like(mx)
    dl, dc = torch.empty_like(logits), torch.empty_like(cut)
    print(f"E = {E}, H = {H}, {deg} edges per receiver")
    for block in (32, 64, 128, 256, 512):
        for warps in (1, 2, 4, 8):
            grid = (triton.cdiv(E, block),)
            kw = dict(H=H, BLOCK=block, num_warps=warps)
            t = {
                "max": timed(lambda: k._sm_max[grid](logits, recv, mx, E, **kw)),
                "sum": timed(lambda: k._sm_sum[grid](logits, cut, recv, mx, ss, E, **kw)),
                "norm": timed(lambda: k._sm_norm[grid](logits, cut, recv, mx, ss, alpha, E, **kw)),
                "bwd_g": timed(lambda: k._sm_bwd_g[grid](alpha, g, recv, gs, E, **kw)),
                "bwd_e": timed(lambda: k._sm_bwd_e[grid](logits, cut, recv, mx, ss, alpha, g, gs, dl, dc, E, **kw)),
            }
            print(f"BLOCK {block:3d} warps {warps}: " + "  ".join(f"{a} {b:6.1f}" for a, b in t.items())
                  + f"  total {sum(t.values()):6.1f} us", flush=True)


if __name__ == "__main__":
    main()
