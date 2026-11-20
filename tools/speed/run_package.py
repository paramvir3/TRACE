"""Run an exported TRACE package on one LAMMPS-like input inside cudaProfilerStart/Stop, for Nsight Systems
(nsys profile --capture-range=cudaProfilerApi). Pads the input as profile_aot.py does.

    python tools/speed/run_package.py PACKAGE.pt2 INPUT.pt R_MAX [calls]
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_aot import KEYS  # noqa: E402
from transformers_ace.aot import load_aot_force_program, pad_lammps_inputs  # noqa: E402


def main():
    pkg, inp, r_max = sys.argv[1], sys.argv[2], float(sys.argv[3])
    calls = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    d = torch.load(inp, weights_only=False)
    raw = tuple(d[k].to("cuda") for k in KEYS)
    inputs = pad_lammps_inputs(raw, int(math.ceil((raw[0].shape[0] + 2) / 64) * 64),
                               int(math.ceil(raw[3].shape[1] / 1024) * 1024), r_max)
    run = load_aot_force_program(Path(pkg), device_index=0)
    for _ in range(20):
        run(*inputs)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for _ in range(calls):
        run(*inputs)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
