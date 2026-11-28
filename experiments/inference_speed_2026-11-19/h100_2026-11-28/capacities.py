"""Exact step-0 counts for one LAMMPS domain (one GPU, periodic, orthogonal box) of a replicated data file (2026-11-28).

  owned   = n_rep x n_base
  ghosts  = LAMMPS's Nghost for one processor: periodic images within cutghost = r_c + skin = 7 A outside the box.
            Image (s_x, s_y, s_z), s_d in {-1, 0, 1}, of an atom at x lies in the ghost shell iff for every d with
            s_d = +1: x_d < 7, and with s_d = -1: x_d >= L_d - 7. Summed over the 26 non-zero shifts:
            sum_atoms prod_d (1 + [x_d < 7] + [x_d >= L_d - 7]) - n.  (Valid for L_d > 14 A.)
  edges   = directed pairs within r_c = 6 A with a local receiver = n_rep x (edges of the base cell under periodic
            boundaries), exact because every base length exceeds 2 r_c (the replicated cell's pair list is the base list
            repeated).
Checked against the logs: Nghost of the old H100 runs (6717, 10986, 17032, 35166) and of pc38 (18,521 at 51,200).
Usage: python capacities.py data.NVT 55 82 53 -- RX RY RZ [RX RY RZ ...]
"""
import sys
import numpy as np
from ase.io.lammpsdata import read_lammps_data
from ase.neighborlist import neighbor_list

R_C, CUTGHOST = 6.0, 7.0
args = sys.argv[1:]
sep = args.index("--")
path, zs, reps = args[0], [int(z) for z in args[1:sep]], [int(v) for v in args[sep + 1:]]
base = read_lammps_data(path, Z_of_type={t + 1: z for t, z in enumerate(zs)}, style="atomic")
base.pbc = True
assert np.allclose(base.cell.array, np.diag(np.diag(base.cell.array))), "orthogonal box assumed"
i, d = neighbor_list("id", base, R_C)
e_base = int((d <= R_C).sum())
print(f"base: {len(base)} atoms, cell {np.round(base.cell.lengths(), 4)}, directed edges within {R_C} A: {e_base} "
      f"({e_base / len(base):.4f} per atom)")
for k in range(0, len(reps), 3):
    rep = tuple(reps[k:k + 3])
    a = base.repeat(rep)
    L = a.cell.lengths()
    x = a.get_positions(wrap=True)
    f = np.ones(len(a), dtype=np.int64)
    for dd in range(3):
        assert L[dd] > 2 * CUTGHOST
        f *= 1 + (x[:, dd] < CUTGHOST) + (x[:, dd] >= L[dd] - CUTGHOST)
    ghosts = int(f.sum()) - len(a)
    n = len(a)
    print(f"rep {rep}: owned {n}, ghosts {ghosts}, edges {e_base * int(np.prod(rep))}, cell {np.round(L, 2)}")
