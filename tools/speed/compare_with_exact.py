"""Check B (2026-11-24): a deployed float32 GPU package against the exact float64 model, on the same graphs.

The reference files come from tools/speed/check_spline_accuracy.py --save (inputs plus the exact float64 energy,
forces and virial of the exact export program: no splines, no fused or generated kernels, float64). Each package is
run on its GPU with the graph padded to the package's capacity, so this measures everything the benchmarks used at
once: float32 weights and arithmetic, radial splines, all fused/generated kernels, the float64 energy sum.

Pre-registered bars (2026-11-24, before the first run):
    |dE| <= 1e-5 eV/atom  (float32 rounding of a per-atom energy of ~32 eV is ~4e-6 eV),
    max |dF| <= 1e-4 eV/A,  max |d virial| <= 1e-5 x max |virial|.

    python tools/speed/compare_with_exact.py PACKAGE.pt2 MAX_ATOMS MAX_EDGES R_MAX REF.pt [REF.pt ...]
"""
import sys

import torch

from transformers_ace.aot import load_aot_force_program, pad_lammps_inputs

KEYS = ("z", "pos", "cell", "edge_index", "edge_shift", "strain", "local_mask")


def main():
    pkg, max_atoms, max_edges, r_max = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    run = load_aot_force_program(pkg, device_index=0)
    failed = False
    for ref_path in sys.argv[5:]:
        d = torch.load(ref_path, weights_only=False)
        n_local = int(d["meta"]["n_local"])
        n_rows = d["z"].shape[0]
        raw = tuple(d[k].float().cuda() if d[k].is_floating_point() else d[k].cuda() for k in KEYS)
        e, f, v = run(*pad_lammps_inputs(raw, max_atoms, max_edges, r_max))
        ex = d["exact"]
        e0, f0, v0 = ex["energy"].double(), ex["forces"].double(), ex["virial"].double()
        de = abs(float(e.double().cpu() - e0)) / n_local
        df = float((f[:n_rows].double().cpu() - f0[:n_rows]).abs().max())
        dv = float((v.double().cpu() - v0).abs().max()) / float(v0.abs().max())
        ok = de <= 1e-5 and df <= 1e-4 and dv <= 1e-5
        failed |= not ok
        print(f"{ref_path.split('/')[-1]}: |dE| {de:.2e} eV/atom  max |dF| {df:.2e} eV/A (max |F| "
              f"{float(f0.abs().max()):.2f})  virial {dv:.2e} rel  {'PASS' if ok else 'FAIL'}")
    print("ALL PASS" if not failed else "SOME FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
