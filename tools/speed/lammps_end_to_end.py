"""End-to-end check (2026-11-24): LAMMPS with the deployed TRACE package against the training code's own model.

Reference: flashace.calculator.TransformersACECalculator in float64 (the model as trained; no export rewrites, no
splines, no custom kernels), on atoms read back from the very LAMMPS data file that LAMMPS reads (so both use the same
frame, cell and atom order). Compared: LAMMPS ``run 0`` on the GPU host, with pair style transformers_ace/aot/kk
(Kokkos) and transformers_ace/aot, total potential energy, per-atom forces (dump sorted by id) and the pressure
tensor (no velocities, so the virial only). LAMMPS P_ab = -sigma_ab of ASE (sigma = (1/V) dE/d epsilon), converted with
1 eV/A^3 = 1.602176634e6 bar.

Pre-registered bars (2026-11-24, before the first run): |dE| <= 1e-5 eV/atom, max |dF| <= 1e-4 eV/A,
max |dP| <= 1e-5 x max |P|.

    python tools/speed/lammps_end_to_end.py prepare CHECKPOINT OUTDIR --species 1 8 --xyz train.xyz --frames 55 150
    python tools/speed/lammps_end_to_end.py prepare CHECKPOINT OUTDIR --species 55 82 53 --data data.NVT
    python tools/speed/lammps_end_to_end.py score OUTDIR RUN_TAG [RUN_TAG ...]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

EV_A3_TO_BAR = 1.602176634e6
SYMBOL = {1: "H", 8: "O", 55: "Cs", 82: "Pb", 53: "I"}


def prepare(a):
    import torch
    from ase.io import read, write
    from ase.io.lammpsdata import read_lammps_data

    torch.set_default_dtype(torch.float64)
    from flashace.calculator import TransformersACECalculator

    calc = TransformersACECalculator(model_path=a.checkpoint, device="cpu")
    assert calc.dtype == torch.float64, calc.dtype
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    order = [SYMBOL[z] for z in a.species]
    structures = []
    if a.data:
        structures.append((Path(a.data).stem, read_lammps_data(a.data, Z_of_type={t + 1: z for t, z in enumerate(a.species)},
                                                               style="atomic")))
    for f in a.frames:
        atoms = read(a.xyz, index=f)
        structures.append((f"frame{f}_{len(atoms)}at", atoms))
    meta = {"species": a.species, "checkpoint": a.checkpoint, "cases": []}
    for name, atoms in structures:
        atoms.pbc = True
        path = out / f"{name}.data"
        write(path, atoms, format="lammps-data", specorder=order, atom_style="atomic", masses=True)
        back = read_lammps_data(str(path), Z_of_type={t + 1: z for t, z in enumerate(a.species)}, style="atomic")
        back.pbc = True
        if a.round32:
            # what the pair style hands the package: absolute positions and the cell in float32
            # (lammps/pair_style/pair_transformers_ace_aot.cpp, static_cast<float>(x[i][k]) and the cell lengths)
            back.positions = back.positions.astype(np.float32).astype(np.float64)
            back.set_cell(back.cell.array.astype(np.float32).astype(np.float64), scale_atoms=False)
        back.calc = calc
        e = back.get_potential_energy()
        f = back.get_forces()
        s = back.get_stress(voigt=True)                    # xx yy zz yz xz xy, eV/A^3
        np.savez(out / f"{name}.ref{'32' if a.round32 else ''}.npz", energy=e, forces=f, stress=s, n=len(back))
        d = back.get_all_distances(mic=True)
        np.fill_diagonal(d, np.inf)
        meta["cases"].append({"name": name, "n": len(back), "min_pair": float(d.min()) if len(back) < 3000 else None})
        print(f"{name}: {len(back)} atoms, E = {e:.8f} eV, max |F| = {np.abs(f).max():.3f} eV/A")
    (out / "cases.json").write_text(json.dumps(meta, indent=1))


def read_log(path):
    text = Path(path).read_text().splitlines()
    for k, line in enumerate(text):
        if line.split()[:2] == ["Step", "PotEng"]:
            vals = text[k + 1].split()
            return dict(zip(line.split(), map(float, vals)))
    raise ValueError(f"no thermo line in {path}")


def read_dump(path, n):
    lines = Path(path).read_text().splitlines()
    k = next(i for i, l in enumerate(lines) if l.startswith("ITEM: ATOMS"))
    rows = np.array([list(map(float, l.split())) for l in lines[k + 1:k + 1 + n]])
    assert rows.shape[0] == n and np.all(rows[:, 0] == np.arange(1, n + 1)), "dump not sorted by id 1..N"
    return rows[:, 1:4]


def score(a):
    out = Path(a.outdir)
    meta = json.loads((out / "cases.json").read_text())
    failed = False
    for tag in a.tags:
        print(f"== {tag}")
        for case in meta["cases"]:
            name, n = case["name"], case["n"]
            ref = np.load(out / f"{name}.{a.ref}.npz")
            log = read_log(out / f"log.{tag}.{name}")
            f = read_dump(out / f"f.{tag}.{name}", n)
            de = abs(log["PotEng"] - float(ref["energy"])) / n
            df = float(np.abs(f - ref["forces"]).max())
            s = ref["stress"]
            p_ref = -EV_A3_TO_BAR * np.array([s[0], s[1], s[2], s[3], s[4], s[5]])   # xx yy zz yz xz xy
            p = np.array([log["Pxx"], log["Pyy"], log["Pzz"], log["Pyz"], log["Pxz"], log["Pxy"]])
            dp = float(np.abs(p - p_ref).max()) / float(np.abs(p_ref).max())
            dp_flip = float(np.abs(p + p_ref).max()) / float(np.abs(p_ref).max())
            ok = de <= 1e-5 and df <= 1e-4 and dp <= 1e-5
            failed |= not ok
            print(f"  {name}: |dE| {de:.2e} eV/atom  max |dF| {df:.2e} eV/A (max |F| {np.abs(ref['forces']).max():.2f})"
                  f"  pressure {dp:.2e} rel (opposite sign would give {dp_flip:.1e})  {'PASS' if ok else 'FAIL'}")
    print("ALL PASS" if not failed else "SOME FAILED")
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("checkpoint"); p.add_argument("outdir")
    p.add_argument("--species", nargs="+", type=int, required=True)
    p.add_argument("--xyz"); p.add_argument("--frames", nargs="*", type=int, default=[]); p.add_argument("--data")
    p.add_argument("--round32", action="store_true", help="reference on float32-rounded positions and cell")
    s = sub.add_parser("score")
    s.add_argument("outdir"); s.add_argument("tags", nargs="+")
    s.add_argument("--ref", default="ref", help="ref (float64 positions) or ref32 (float32-rounded positions)")
    a = ap.parse_args()
    return prepare(a) if a.cmd == "prepare" else score(a)


if __name__ == "__main__":
    sys.exit(main() or 0)
