"""Parameter-space divergence between the 1-GPU reference B_ref and B_rep (same run, other GPU), B_nudge (1 ulp after
step 1) and C (2 GPUs): relative distance ||p - p_ref|| / ||p_ref|| after selected optimiser steps."""
import sys

import torch

d = sys.argv[1]
ref = torch.load(f"{d}/B_ref.pt")
print("steps", ref.shape[0], "parameters", ref.shape[1])
others = {k: torch.load(f"{d}/{k}.pt") for k in ("B_rep", "B_nudge", "C")}
for k, v in others.items():
    assert v.shape == ref.shape, (k, v.shape)
print(f"{'step':>5s} " + " ".join(f"{k:>12s}" for k in others))
for s in (0, 1, 2, 4, 8, 16, 32, 64, 108, 216, 324, ref.shape[0] - 1):
    norm = ref[s].double().norm()
    print(f"{s + 1:5d} " + " ".join(f"{float((v[s].double() - ref[s].double()).norm() / norm):12.3e}" for v in others.values()))
print("B_rep bitwise equal to B_ref at every step:", bool(torch.equal(others['B_rep'], ref)))
