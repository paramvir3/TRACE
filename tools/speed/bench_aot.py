"""Time the exported TRACE energy/force/virial program on a GPU (inference-speed work, 2026-11-19).

For each input file from make_lammps_like_inputs.py:
1. build the program exactly as transformers_ace.aot_deploy does;
2. export it with capacities just above the input (fixed shapes, as in deployment);
3. verify the package against the eager program (aot_deploy._verify_package);
4. time the package through the C++ loader LAMMPS uses: warm-up, then timed calls with CUDA events;
5. time the eager float32 program the same way, for reference.

    python tools/speed/bench_aot.py CHECKPOINT OUT.json INPUT.pt [INPUT.pt ...] [--label baseline]
"""
from __future__ import annotations

import argparse
import os
import json
import math
import platform
import statistics
import time
from pathlib import Path

import torch

from transformers_ace import TransformersACECalculator
from transformers_ace.aot import compile_aot_force_program, load_aot_force_program, make_aot_compatible, pad_lammps_inputs
from transformers_ace.aot_deploy import _verify_package
from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

KEYS = ("z", "pos", "cell", "edge_index", "edge_shift", "strain", "local_mask")


def build_program(checkpoint: str, device: str, species=None, fold_attention=False, share_radial_basis=False,
                  spline_knots=None, dense_node_maps=False, fuse_edges=False, fused_node_kernels=False, tf32x3=False, generated_cg=False, csr_edges=False, fused_node_chain=False, fused_attention=False):
    calc = TransformersACECalculator(model_path=checkpoint, device=device)
    model = make_aot_compatible(calc.model.eval(), species=species, fold_attention=fold_attention, share_radial_basis=share_radial_basis,
                                spline_knots=spline_knots, dense_node_maps=dense_node_maps, fuse_edges=fuse_edges,
                                fused_node_kernels=fused_node_kernels, tf32x3=tf32x3, generated_cg=generated_cg, csr_edges=csr_edges, fused_node_chain=fused_node_chain, fused_attention=fused_attention).to(device).eval()
    aet = calc.atomic_energy_tensor
    energy = LAMMPSEnergyModel(model, atomic_energy_tensor=None if aet is None else aet.detach().to(device),
                               energy_shift_per_atom=calc.energy_shift_per_atom).to(device).eval()
    energy.strain_form = os.environ.get("TRACE_STRAIN_FORM", energy.strain_form)      # A/B switch (Tier 4.5)
    return LAMMPSAOTForceModel(energy).to(device).eval(), calc.r_max


def timed(fn, inputs, min_calls: int = 50, min_seconds: float = 3.0, warmup: int = 20):
    for _ in range(warmup):
        fn(*inputs)
    torch.cuda.synchronize()
    times = []
    t_end = time.perf_counter() + min_seconds
    while len(times) < min_calls or time.perf_counter() < t_end:
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(); fn(*inputs); stop.record(); torch.cuda.synchronize()
        times.append(start.elapsed_time(stop))
        if len(times) >= 5000:
            break
    return {"median_ms": statistics.median(times), "min_ms": min(times), "p90_ms": sorted(times)[int(0.9 * len(times))],
            "calls": len(times)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint"); ap.add_argument("out"); ap.add_argument("inputs", nargs="+")
    ap.add_argument("--label", default="baseline"); ap.add_argument("--species", nargs="*", type=int, default=None); ap.add_argument("--workdir", default="speed_packages"); ap.add_argument("--fold-attention", action="store_true"); ap.add_argument("--share-radial-basis", action="store_true"); ap.add_argument("--local-rows", action="store_true", help="T6: local_rows = n_local rounded up to 64"); ap.add_argument("--spline-knots", type=int, default=None); ap.add_argument("--dense-node-maps", action="store_true"); ap.add_argument("--fuse-edges", action="store_true"); ap.add_argument("--fused-node-kernels", action="store_true"); ap.add_argument("--tf32x3", action="store_true"); ap.add_argument("--generated-cg", action="store_true"); ap.add_argument("--csr-edges", action="store_true"); ap.add_argument("--fused-node-chain", action="store_true"); ap.add_argument("--fused-attention", action="store_true")
    a = ap.parse_args()
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False      # as deployed: TF32 off
    program, r_max = build_program(a.checkpoint, device, a.species, a.fold_attention, a.share_radial_basis, a.spline_knots, a.dense_node_maps, a.fuse_edges, a.fused_node_kernels, a.tf32x3, a.generated_cg, a.csr_edges, a.fused_node_chain, a.fused_attention)
    results = {"label": a.label, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "cuda": torch.version.cuda, "host": platform.node(), "checkpoint": a.checkpoint, "species": a.species, "fold_attention": a.fold_attention, "share_radial_basis": a.share_radial_basis, "local_rows": a.local_rows, "spline_knots": a.spline_knots, "dense_node_maps": a.dense_node_maps, "fuse_edges": a.fuse_edges, "fused_node_kernels": a.fused_node_kernels, "tf32x3": a.tf32x3, "generated_cg": a.generated_cg, "csr_edges": a.csr_edges, "fused_node_chain": a.fused_node_chain, "fused_attention": a.fused_attention, "runs": []}
    Path(a.workdir).mkdir(parents=True, exist_ok=True)
    for path in a.inputs:
        d = torch.load(path, weights_only=False)
        meta = d["meta"]
        raw = tuple(d[k].to(device) for k in KEYS)
        n_rows, n_edges = int(raw[0].shape[0]), int(raw[3].shape[1])
        max_atoms = int(math.ceil((n_rows + 2) / 64) * 64)
        max_edges = int(math.ceil(n_edges / 1024) * 1024)
        inputs = pad_lammps_inputs(raw, max_atoms=max_atoms, max_edges=max_edges, r_max=r_max)
        if a.local_rows:
            program.energy_model.local_rows = int(math.ceil(meta['n_local'] / 64) * 64)
            assert not bool(inputs[-1][program.energy_model.local_rows:].any())
        entry = {"input": path, **meta, "max_atoms": max_atoms, "max_edges": max_edges, "local_rows": program.energy_model.local_rows}
        print(f"\n=== {Path(path).name}: {meta['n_local']} local, {meta['n_ghost']} ghost, {n_edges} edges "
              f"(capacity {max_atoms} rows, {max_edges} edges)", flush=True)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        reference = tuple(t.detach().cpu() for t in program(*inputs))
        entry["eager"] = timed(lambda *x: program(*x), inputs, min_calls=10, min_seconds=2.0, warmup=3)
        entry["eager"]["peak_GiB"] = torch.cuda.max_memory_allocated() / 2**30
        entry["energy_eV"] = float(reference[0])
        torch.cuda.empty_cache()
        t0 = time.perf_counter()
        pkg = compile_aot_force_program(program, inputs, Path(a.workdir) / f"{a.label}_{Path(path).stem}.pt2")
        entry["export_s"] = time.perf_counter() - t0
        torch.cuda.empty_cache()
        run = load_aot_force_program(pkg, device_index=0)
        # aot_deploy._verify_package uses absolute tolerances sized for its small example structure; the energy and
        # virial here are sums over up to 2e4 atoms, so float32 reassociation grows with N. Record absolute and
        # relative deviations; fail on forces > 1e-4 eV/A or a relative energy / virial deviation > 1e-5.
        produced = tuple(t.detach().cpu() for t in run(*inputs))
        entry["verify"] = {}
        for name, p, e in zip(("energy", "forces", "virial"), produced, reference):
            dev, scale = float((p - e).abs().max()), float(e.abs().max())
            entry["verify"][name] = {"max_abs": dev, "max_ref": scale, "rel": dev / scale if scale else 0.0}
            print(f"  verify {name:<7} max |delta| {dev:.3e} (max |ref| {scale:.3e}, relative {dev / max(scale, 1e-30):.2e})")
        v = entry["verify"]
        if v["forces"]["max_abs"] > 1e-4 or v["energy"]["rel"] > 1e-5 or v["virial"]["rel"] > 1e-5:
            raise RuntimeError(f"package does not reproduce the eager program: {v}")
        torch.cuda.reset_peak_memory_stats()
        entry["aot"] = timed(run, inputs)
        entry["aot"]["peak_GiB"] = torch.cuda.max_memory_allocated() / 2**30
        n = meta["n_local"]
        for kind in ("eager", "aot"):
            ms = entry[kind]["median_ms"]
            entry[kind]["us_per_atom_step"] = 1e3 * ms / n
            entry[kind]["ns_per_edge_step"] = 1e6 * ms / n_edges
            entry[kind]["Mt_per_day"] = 86400 / (ms / 1e3) / 1e6
        print(f"  eager {entry['eager']['median_ms']:.2f} ms | AOT {entry['aot']['median_ms']:.2f} ms/step = "
              f"{entry['aot']['us_per_atom_step']:.3f} us/atom-step, {entry['aot']['ns_per_edge_step']:.1f} ns/edge-step, "
              f"{entry['aot']['Mt_per_day']:.2f} M steps/day; export {entry['export_s']:.0f} s", flush=True)
        results["runs"].append(entry)
        Path(a.out).write_text(json.dumps(results, indent=1))
        del run
    print("wrote", a.out)


if __name__ == "__main__":
    main()
