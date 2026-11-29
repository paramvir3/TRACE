"""Time every optimiser step of train.main (wall clock between successive steps, CUDA-synchronised).

Usage: python time_steps.py CONFIG OUT_JSON   (alone, or under torchrun; rank 0 writes OUT_JSON)

Optional environment:
  TRACE_SNAPSHOT=PATH   rank 0 saves the flat parameter vector after every optimiser step to PATH (torch.save)
  TRACE_NUDGE_STEP=k    after optimiser step k (1-based), move every parameter one ulp towards +inf, on every rank
"""
import json
import math
import os
import sys
import time

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

sys.path.insert(0, os.getcwd())


def main(config_path, out_path):
    import train

    rank = int(os.environ.get("RANK", 0))
    stamps, names, snaps = [], [], []
    snapshot = os.environ.get("TRACE_SNAPSHOT")
    nudge = int(os.environ.get("TRACE_NUDGE_STEP", "0"))

    def params(optimizer):
        return [p for g in optimizer.param_groups for p in g["params"]]

    def hook(optimizer, args, kwargs):
        names.append(type(optimizer).__name__)
        step = len(names)
        if nudge and step == nudge:
            with torch.no_grad():
                for p in params(optimizer):
                    p.copy_(torch.nextafter(p, torch.full_like(p, math.inf)))
        if snapshot and rank == 0:
            snaps.append(torch.cat([p.detach().reshape(-1).cpu() for p in params(optimizer)]))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        stamps.append(time.perf_counter())

    register_optimizer_step_post_hook(hook)
    t0 = time.perf_counter()
    train.main(["--config", config_path])
    total = time.perf_counter() - t0
    if rank == 0:
        with open(out_path, "w") as f:
            json.dump({"stamps": stamps, "names": names, "total": total,
                       "world": int(os.environ.get("WORLD_SIZE", 1))}, f)
        if snapshot:
            torch.save(torch.stack(snaps), snapshot)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
