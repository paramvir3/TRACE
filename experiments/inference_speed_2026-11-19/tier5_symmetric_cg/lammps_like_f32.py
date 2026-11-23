"""Diagnosis: the exact float64 export program on LAMMPS's own float32 inputs (atoms wrapped into the box as read_data
does, ghost images formed in float64 and then cast to float32, as the pair style does), folded onto owners, against
(a) the LAMMPS dump forces and (b) the training calculator on the unrounded positions."""
import os, sys, tempfile
import numpy as np
import torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, "tools/speed")
from check_spline_accuracy import program, padded
from make_lammps_like_inputs import build
from flashace.calculator import TransformersACECalculator
from ase.io import write
from ase.io.lammpsdata import read_lammps_data

ckpt, datafile, dump, species = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4:]]
zmap = {t + 1: z for t, z in enumerate(species)}
calc = TransformersACECalculator(model_path=ckpt, device="cpu")
atoms = read_lammps_data(datafile, Z_of_type=zmap, style="atomic"); atoms.pbc = True
ref = atoms.copy(); ref.calc = calc; f_calc = ref.get_forces()
lines = open(dump).read().splitlines(); k = next(i for i, l in enumerate(lines) if l.startswith("ITEM: ATOMS"))
f_lmp = np.array([list(map(float, l.split()))[1:4] for l in lines[k + 1:k + 1 + len(atoms)]])
wrapped = atoms.copy(); wrapped.wrap()
order = {1: "H", 8: "O", 55: "Cs", 82: "Pb", 53: "I"}
with tempfile.TemporaryDirectory() as tmp:
    p = os.path.join(tmp, "w.data")
    write(p, wrapped, format="lammps-data", specorder=[order[z] for z in species], atom_style="atomic")
    d = build(p, (1, 1, 1), 6.0, 1.0, zmap)                      # pos float32: local float32(x), ghost float32(x + S L)
n = d["meta"]["n_local"]
e, f, v = program(calc, species, n)(*padded(d, float(calc.r_max)))
f = f.detach().numpy(); fold = f[:n].copy(); np.add.at(fold, d["ghost_owner"].numpy(), f[n:n + len(d["ghost_owner"])])
print(f"exact model on LAMMPS-like float32 inputs vs LAMMPS dump:  max |dF| {np.abs(fold - f_lmp).max():.2e} eV/A")
print(f"exact model on LAMMPS-like float32 inputs vs calculator:   max |dF| {np.abs(fold - f_calc).max():.2e} eV/A")
print(f"LAMMPS dump vs calculator:                                 max |dF| {np.abs(f_lmp - f_calc).max():.2e} eV/A")
