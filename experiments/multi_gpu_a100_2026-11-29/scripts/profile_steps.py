"""Profile optimiser steps START..START+N of train.main with torch.profiler (CPU + CUDA).

Usage: python profile_steps.py CONFIG OUT_PREFIX [START] [N]
Writes OUT_PREFIX_cpu.txt (sorted by self CPU time), OUT_PREFIX_cuda.txt (by self CUDA time), OUT_PREFIX_summary.txt.
"""
import os
import sys
import time

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.getcwd())


def main(config_path, prefix, start=20, n=5):
    import train

    state = {"step": 0, "prof": None, "t0": None}

    def hook(optimizer, args, kwargs):
        state["step"] += 1
        s = state["step"]
        if s == start:
            torch.cuda.synchronize()
            state["prof"] = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            state["prof"].__enter__()
            state["t0"] = time.perf_counter()
        elif s == start + n and state["prof"] is not None:
            torch.cuda.synchronize()
            wall = time.perf_counter() - state["t0"]
            prof = state["prof"]
            prof.__exit__(None, None, None)
            state["prof"] = None
            ka = prof.key_averages()
            with open(f"{prefix}_cpu.txt", "w") as f:
                f.write(ka.table(sort_by="self_cpu_time_total", row_limit=40))
            with open(f"{prefix}_cuda.txt", "w") as f:
                f.write(ka.table(sort_by="self_device_time_total", row_limit=40))
            evts = [e for e in ka]
            cuda_total = sum(getattr(e, "self_device_time_total", 0) for e in evts) / 1e6
            launches = sum(e.count for e in evts if e.key in ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel"))
            with open(f"{prefix}_summary.txt", "w") as f:
                f.write(f"steps profiled: {n}\nwall per step (profiled, includes profiler overhead): {wall / n * 1e3:.1f} ms\n"
                        f"GPU busy (sum of self device time) per step: {cuda_total / n * 1e3:.1f} ms\n"
                        f"kernel launches per step: {launches / n:.0f}\n")
            raise SystemExit(0)

    register_optimizer_step_post_hook(hook)
    train.main(["--config", config_path])


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[3]) if len(a) > 3 else 20, int(a[4]) if len(a) > 4 else 5)
