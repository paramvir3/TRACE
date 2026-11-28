"""Run an exported TRACE package on one LAMMPS-like input inside cudaProfilerStart/Stop, for Nsight Systems
(nsys profile --capture-range=cudaProfilerApi). Pads the input as profile_aot.py does.

    python tools/speed/run_package.py PACKAGE.pt2 INPUT.pt R_MAX [calls]
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/bp443/pa483/trace-speed/tools/speed")
from bench_aot import KEYS  # noqa: E402
from transformers_ace.aot import load_aot_force_program, pad_lammps_inputs  # noqa: E402


def main():
    pkg, inp, r_max = sys.argv[1], sys.argv[2], float(sys.argv[3])
    calls = int(sys.argv[4])
    d = torch.load(inp, weights_only=False)
    raw = tuple(d[k].to("cuda") for k in KEYS)
    inputs = pad_lammps_inputs(raw, int(sys.argv[5]),
                               int(sys.argv[6]), r_max)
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
