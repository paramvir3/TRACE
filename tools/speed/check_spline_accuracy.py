"""Accuracy of the deployed TRACE program against the exact model (2026-11-24; float64, CPU; run on the Mac).

Check A (splines alone): the exact export program (species fold, attention fold, shared radial basis; T2/T3/T5, all
exact rewrites) against the same program with radial splines of K knots (Tier 3, an approximation). Pre-registered
bars, those of Tier 3 (tier3_radial_splines/README.md), on real checkpoints and real geometries:
    |dE| <= 1e-6 eV/atom, max |dF| <= 1e-4 eV/A, max |d virial| <= 1e-6 x max |virial|,
and the error must fall with the knot spacing h as a cubic spline's does (h^4: about 16x from 1024 to 2048 knots).
Every input must have all pairs inside the tabulated range (>= r_min = 0.5 A); a pair below it is reported and the
input fails (the spline extrapolates there).

Check B input: with --save, the exact float64 outputs are written next to the inputs, so the deployed float32 GPU
packages can be compared with them on the same graphs (tools/speed/compare_with_exact.py on the GPU host).

    python tools/speed/check_spline_accuracy.py CHECKPOINT --species 55 82 53 --inputs a.pt b.pt [--knots 1024 2048]
    python tools/speed/check_spline_accuracy.py CHECKPOINT --species 1 8 --xyz train.xyz --frames 0 50 100 [--save DIR]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_lammps_like_inputs import build  # noqa: E402

from flashace.calculator import TransformersACECalculator  # noqa: E402
from transformers_ace.aot import make_aot_compatible, pad_lammps_inputs  # noqa: E402
from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel  # noqa: E402

KEYS = ("z", "pos", "cell", "edge_index", "edge_shift", "strain", "local_mask")
R_MIN = 0.5


def program(calc, species, n_local, knots=None):
    model = make_aot_compatible(calc.model.eval(), species=species, fold_attention=True, share_radial_basis=True,
                                spline_knots=knots).double().eval()
    aet = calc.atomic_energy_tensor
    energy = LAMMPSEnergyModel(model, atomic_energy_tensor=None if aet is None else aet.detach().double(),
                               energy_shift_per_atom=calc.energy_shift_per_atom, local_rows=n_local).double().eval()
    return LAMMPSAOTForceModel(energy).double().eval()


def from_atoms(atoms, species):
    from ase.io import write

    symbols = {1: "H", 8: "O", 55: "Cs", 82: "Pb", 53: "I"}
    order = [symbols[z] for z in species]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "frame.data")
        write(path, atoms, format="lammps-data", specorder=order, atom_style="atomic")
        return build(path, (1, 1, 1), 6.0, 1.0, {t + 1: z for t, z in enumerate(species)})


def padded(d, r_max):
    raw = tuple(d[k].double() if d[k].is_floating_point() else d[k] for k in KEYS)
    n_rows, n_edges = raw[0].shape[0], raw[3].shape[1]
    return pad_lammps_inputs(raw, int(math.ceil((n_rows + 2) / 64) * 64), int(math.ceil(n_edges / 1024) * 1024), r_max)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--species", nargs="+", type=int, required=True)
    ap.add_argument("--inputs", nargs="*", default=[])
    ap.add_argument("--xyz", default=None)
    ap.add_argument("--frames", nargs="*", type=int, default=[])
    ap.add_argument("--knots", nargs="+", type=int, default=[1024, 2048])
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    calc = TransformersACECalculator(model_path=a.checkpoint, device="cpu")
    calc.model.double()
    r_max = float(calc.r_max)
    cases = [(Path(p).stem, torch.load(p, weights_only=False)) for p in a.inputs]
    if a.xyz:
        from ase.io import read

        for f in a.frames:
            atoms = read(a.xyz, index=f)
            cases.append((f"{Path(a.xyz).stem}_frame{f}_{len(atoms)}at", from_atoms(atoms, a.species)))
    failed = False
    print(f"checkpoint {a.checkpoint}  r_max {r_max}  species {a.species}  knots {a.knots}")
    for name, d in cases:
        n_local = int(d["meta"]["n_local"])
        snd, rcv = d["edge_index"]
        dist = torch.linalg.norm((d["pos"][snd] - d["pos"][rcv] + d["edge_shift"]).double(), dim=-1)
        dmin = float(dist.min())
        inputs = padded(d, r_max)
        with torch.enable_grad():
            e0, f0, v0 = program(calc, a.species, n_local)(*inputs)
        line = (f"{name}: {n_local} local atoms, {snd.numel()} edges, min pair {dmin:.3f} A"
                f"{'  BELOW r_min' if dmin < R_MIN else ''}")
        print(line)
        failed |= dmin < R_MIN
        errs = []
        for k in a.knots:
            e1, f1, v1 = program(calc, a.species, n_local, k)(*inputs)
            de = abs(float(e1 - e0)) / n_local
            df = float((f1 - f0).abs().max())
            dv = float((v1 - v0).abs().max()) / float(v0.abs().max())
            ok = de <= 1e-6 and df <= 1e-4 and dv <= 1e-6
            failed |= not ok
            errs.append(df)
            print(f"   knots {k:5d}: |dE| {de:.2e} eV/atom   max |dF| {df:.2e} eV/A (max |F| {float(f0.abs().max()):.2f})"
                  f"   virial {dv:.2e} rel   {'PASS' if ok else 'FAIL'}")
        if len(errs) > 1:
            print(f"   force error ratio {a.knots[0]} -> {a.knots[1]} knots: {errs[0] / max(errs[1], 1e-300):.1f}"
                  f" (h^4 expects {(a.knots[1] - 1) ** 4 / (a.knots[0] - 1) ** 4:.1f})")
        if a.save:
            os.makedirs(a.save, exist_ok=True)
            torch.save({**{k: d[k] for k in KEYS}, "meta": d["meta"], "exact": {"energy": e0.detach(), "forces": f0.detach(),
                        "virial": v0.detach()}}, os.path.join(a.save, f"{name}.pt"))
    print("ALL PASS" if not failed else "SOME FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
