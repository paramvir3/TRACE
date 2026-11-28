"""Tier 4.11 sweep (2026-11-20): the fused edge forward with block-end sums (ENDS) against the plain kernel, on random
receiver-sorted edges at the H100 model's block sizes; ms per launch (including zeroing the output) and the relative
difference from the plain kernel.

    python tools/speed/bench_ends.py N_EDGES N_ROWS
"""
import sys
from pathlib import Path

import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transformers_ace.fused_edges_triton as k
from bench_fused_kernel import timed
n_edges, n_rows = int(sys.argv[1]), int(sys.argv[2])
torch.manual_seed(0); dev = "cuda"
m0, m1, m2, knots, f_total = 16, 8, 4, 1024, 46
s0, s1, s2 = 0.125, 0.2165, 0.2795
table = torch.randn(4 * (knots - 1), 4, f_total, device=dev) * 0.1
vec = torch.nn.functional.normalize(torch.randn(n_edges, 3, device=dev), dim=-1) * torch.empty(n_edges, 1, device=dev).uniform_(2.5, 6.0)
species = torch.randint(0, 4, (n_edges,), device=dev)
recv = torch.sort(torch.randint(0, n_rows, (n_edges,), device=dev)).values
C = m0 + 3 * m1 + 5 * m2; p0, p1, p2 = k._pads(m0, m1, m2)
consts = k._params(vec, 0.5, 5.5 / 1023, 6.0, s0, s1, s2)
for W in (1, 2):
    weights = torch.rand(n_edges, W, device=dev)
    def go(block, warps, ends, out):
        k._fwd[(triton.cdiv(n_edges, block),)](vec, species, recv, weights, table, out, n_edges, -1, f_total, knots, consts,
            M0=m0, M1=m1, M2=m2, P0=p0, P1=p1, P2=p2, W=W, C=C, BLOCK=block, SEGMENTED=False, ENDS=ends, num_warps=warps)
    ref = torch.zeros(n_rows, W, C, device=dev); go(16, 2, False, ref)
    print(f"W={W} base 16/2: {timed(lambda: go(16, 2, False, torch.zeros(n_rows, W, C, device=dev))):.3f} ms (incl. zeroing)", flush=True)
    for block in (16, 32, 64, 128):
        for warps in (1, 2, 4, 8):
            out = torch.zeros(n_rows, W, C, device=dev); go(block, warps, True, out)
            err = float((out - ref).abs().max()) / float(ref.abs().max())
            t = timed(lambda: go(block, warps, True, torch.zeros(n_rows, W, C, device=dev)))
            print(f"W={W} ENDS {block:3d}/{warps}: {t:.3f} ms  rel err vs base {err:.1e}", flush=True)
