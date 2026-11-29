"""Interleaved 1- vs 2-GPU repeats (bench_repeats/): median step of epoch 2 per run, and the speed-up per repeat pair.

Usage: python analyse_bench2.py bench_repeats
(Recreated after the session's scratch copy was lost; same computation as the one that produced the README's §3.)
"""
import glob
import json
import os
import statistics as st
import sys

d = sys.argv[1]
rows = {}
for f in sorted(glob.glob(f"{d}/*_r*.json")):
    name, rep = os.path.basename(f)[:-5].rsplit("_r", 1)
    t = json.load(open(f))["stamps"]
    dt = [b - a for a, b in zip(t, t[1:])]
    rows.setdefault(name, []).append((int(rep), st.median(dt[len(t) // 2:]), len(t)))
for name, v in sorted(rows.items()):
    v.sort()
    print(f"{name:8s} {v[0][2]:5d}  " + "  ".join(f"r{r}={m * 1e3:6.1f}" for r, m, _ in v))
pairs = []
for one in sorted(k for k in rows if k[1] == "1"):
    two = one[0] + "2" + one[2:]
    m1 = {r: m for r, m, _ in rows[one]}
    m2 = {r: m for r, m, _ in rows[two]}
    sp = [m1[r] / m2[r] for r in sorted(set(m1) & set(m2))]
    pairs += sp
    print(f"{one[3:]:5s} 1 GPU {st.median(m1.values()) * 1e3:7.1f} ms  2 GPUs {st.median(m2.values()) * 1e3:7.1f} ms  "
          f"speed-up {st.median(m1.values()) / st.median(m2.values()):.2f}x [{min(sp):.2f}, {max(sp):.2f}]")
print(f"all {len(pairs)} pairs: median {st.median(pairs):.2f}x, range [{min(pairs):.2f}, {max(pairs):.2f}]")
