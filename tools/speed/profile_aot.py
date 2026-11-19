"""Kernel-level GPU profile of the exported TRACE program (inference-speed work, 2026-11-19).

Exports the program for one LAMMPS-like input (as bench_aot.py), runs it under torch.profiler and writes the CUDA
kernels ranked by total device time, with call counts, plus the launch count and the device time per call.

    python tools/speed/profile_aot.py CHECKPOINT INPUT.pt OUT_PREFIX [--species 55 82 53] [--spline-knots 1024]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_aot import KEYS, build_program  # noqa: E402
from transformers_ace.aot import compile_aot_force_program, load_aot_force_program, pad_lammps_inputs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint"); ap.add_argument("input"); ap.add_argument("out")
    ap.add_argument("--species", nargs="*", type=int, default=[55, 82, 53]); ap.add_argument("--spline-knots", type=int, default=None)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    import transformers_ace.aot as aot
    calc_program, r_max = build_program(a.checkpoint, "cuda", a.species, True, True)
    if a.spline_knots:                       # rebuild with splines (build_program has no spline option)
        from transformers_ace import TransformersACECalculator
        from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel
        calc = TransformersACECalculator(model_path=a.checkpoint, device="cuda")
        model = aot.make_aot_compatible(calc.model.eval(), species=a.species, fold_attention=True, share_radial_basis=True,
                                        spline_knots=a.spline_knots).to("cuda").eval()
        aet = calc.atomic_energy_tensor
        calc_program = LAMMPSAOTForceModel(LAMMPSEnergyModel(model, atomic_energy_tensor=None if aet is None else aet.to("cuda"),
                                                             energy_shift_per_atom=calc.energy_shift_per_atom)).to("cuda").eval()
    d = torch.load(a.input, weights_only=False)
    raw = tuple(d[k].to("cuda") for k in KEYS)
    n_local = d["meta"]["n_local"]
    calc_program.energy_model.local_rows = int(math.ceil(n_local / 64) * 64)
    inputs = pad_lammps_inputs(raw, int(math.ceil((raw[0].shape[0] + 2) / 64) * 64), int(math.ceil(raw[3].shape[1] / 1024) * 1024), r_max)
    pkg = compile_aot_force_program(calc_program, inputs, Path(a.out + ".pt2"))
    run = load_aot_force_program(pkg, device_index=0)
    for _ in range(20):
        run(*inputs)
    torch.cuda.synchronize()
    calls = 20
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(calls):
            run(*inputs)
        torch.cuda.synchronize()
    stats = defaultdict(lambda: [0.0, 0])
    for ev in prof.events():
        if ev.device_type == torch.autograd.DeviceType.CUDA:
            stats[ev.name][0] += ev.device_time_total if hasattr(ev, "device_time_total") else ev.cuda_time_total
            stats[ev.name][1] += 1
    total = sum(v[0] for v in stats.values())
    rows = sorted(((k, v[0] / calls / 1e3, v[1] // calls) for k, v in stats.items()), key=lambda r: -r[1])
    out = {"input": a.input, "n_local": n_local, "spline_knots": a.spline_knots, "device_ms_per_call": total / calls / 1e3,
           "kernel_launches_per_call": sum(r[2] for r in rows), "kernels": [{"name": k, "ms": ms, "launches": n} for k, ms, n in rows]}
    Path(a.out + ".json").write_text(json.dumps(out, indent=1))
    print(f"device time {out['device_ms_per_call']:.2f} ms/call, {out['kernel_launches_per_call']} kernel launches/call")
    for k, ms, n in rows[:25]:
        print(f"  {ms:7.3f} ms  {100 * ms / out['device_ms_per_call']:5.1f}%  x{n:<3d} {k[:110]}")


if __name__ == "__main__":
    main()
