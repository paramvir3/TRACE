"""Diagnosis: export program (exact, float64, no splines) vs the training code's calculator (float64) on one frame.
Ghost-row forces of the export program are folded onto their owners."""
import sys
import numpy as np
import torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, "tools/speed")
from check_spline_accuracy import program, padded
from make_lammps_like_inputs import build
from flashace.calculator import TransformersACECalculator
from ase.io.lammpsdata import read_lammps_data

ckpt, datafile, species = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]]
calc = TransformersACECalculator(model_path=ckpt, device="cpu")
zmap = {t + 1: z for t, z in enumerate(species)}
atoms = read_lammps_data(datafile, Z_of_type=zmap, style="atomic"); atoms.pbc = True
atoms.calc = calc
e_ref, f_ref = atoms.get_potential_energy(), atoms.get_forces()
d = build(datafile, (1, 1, 1), 6.0, 1.0, zmap)
n = d["meta"]["n_local"]
assert np.allclose(d["pos"][:n].double().numpy(), atoms.positions, atol=1e-5), "atom order differs"
d["pos"] = torch.tensor(np.concatenate([atoms.positions, d["pos"][n:].double().numpy()]))  # float64 local positions
for knots in (None, 1024):
    e, f, v = program(calc, species, n, knots)(*padded(d, float(calc.r_max)))
    f = f.detach().numpy()
    folded = f[:n].copy()
    np.add.at(folded, d["ghost_owner"].numpy(), f[n:n + len(d["ghost_owner"])])
    df = np.abs(folded - f_ref)
    worst = int(df.max(axis=1).argmax())
    print(f"knots {knots}: |dE| {abs(float(e) - e_ref) / n:.2e} eV/atom  max |dF| {df.max():.2e} eV/A at atom {worst} "
          f"(Z={atoms.numbers[worst]}, |F|={np.linalg.norm(f_ref[worst]):.2f})  rms dF {np.sqrt((df ** 2).mean()):.1e}")
