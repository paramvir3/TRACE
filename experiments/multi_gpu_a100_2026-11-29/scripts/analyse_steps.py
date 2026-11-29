"""Median time per optimiser step of the first five runs (bench_first/), epoch 1 dropped.

Usage: python analyse_steps.py bench_first
(Recreated after the session's scratch copy was lost; same computation as the one that produced the README's first
table: the stamps of the optimiser called last in each train.py step, intervals after the first epoch.)
"""
import json
import statistics
import sys

CASES = {  # name: (structures per optimiser step, GPUs)
    "A_1gpu_b8_acc1": (8, 1), "B_1gpu_b4_acc2": (8, 1), "C_2gpu_b4_acc2": (8, 2),
    "D_1gpu_b8_acc2": (16, 1), "E_2gpu_b8_acc2": (16, 2),
}
directory = sys.argv[1]
for name, (per_step, gpus) in CASES.items():
    d = json.load(open(f"{directory}/{name}.json"))
    names, stamps = d["names"], d["stamps"]
    last = names[-1]
    t = [s for n, s in zip(names, stamps) if n == last]
    dt = [b - a for a, b in zip(t, t[1:])]
    per_epoch = len(t) // 4
    later = dt[per_epoch:]
    med = statistics.median(later)
    q = statistics.quantiles(later, n=4)
    print(f"{name:16s} gpus={gpus} steps={len(t):4d} ({per_epoch}/epoch) median={med * 1e3:7.1f} ms  "
          f"IQR=[{q[0] * 1e3:.1f}, {q[2] * 1e3:.1f}]  structures/s={per_step / med:6.1f}  total={d['total']:.0f} s")
