"""Run two exported TRACE packages on the same padded input and report the relative max difference of energy, forces
and virial (2026-11-20). Used to check that an export option changes only rounding.

    python tools/speed/compare_packages.py A.pt2 B.pt2 INPUT.pt R_MAX MAX_ATOMS MAX_EDGES
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_aot import KEYS  # noqa: E402
from transformers_ace.aot import load_aot_force_program, pad_lammps_inputs  # noqa: E402


def main():
    a, b, inp, r_max, max_atoms, max_edges = sys.argv[1:7]
    d = torch.load(inp, weights_only=False)
    raw = tuple(d[k].to("cuda") for k in KEYS)
    inputs = pad_lammps_inputs(raw, int(max_atoms), int(max_edges), float(r_max))
    out_a = [t.detach().double().cpu() for t in load_aot_force_program(Path(a), device_index=0)(*inputs)]
    out_b = [t.detach().double().cpu() for t in load_aot_force_program(Path(b), device_index=0)(*inputs)]
    for name, x, y in zip(("energy", "forces", "virial"), out_a, out_b):
        print(f"{name:7s} relative max |A - B| = {float((x - y).abs().max()) / max(float(y.abs().max()), 1e-30):.2e}")


if __name__ == "__main__":
    main()
