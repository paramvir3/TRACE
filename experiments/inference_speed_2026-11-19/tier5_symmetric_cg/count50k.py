"""Exact counts for the 50k-atom MD systems (2026-11-25): atoms, ghosts (within r_c + skin = 7 A of the domain) and
edges (pairs within r_c = 6 A with a local receiver), for one domain (the whole periodic box) and for two ranks
splitting the box in half along x (LAMMPS's 2x1x1 grid for these shapes, to be confirmed from its log)."""
import sys
import numpy as np
from ase.io.lammpsdata import read_lammps_data
from ase.neighborlist import neighbor_list

def counts(atoms, ranks):
    L = atoms.cell.lengths()
    pos = atoms.get_positions(wrap=True)
    i, j, S, d = neighbor_list("ijSd", atoms, 7.0)
    edges6 = d <= 6.0
    out = []
    for r in range(ranks):
        lo, hi = r * L[0] / ranks, (r + 1) * L[0] / ranks
        own = (pos[:, 0] >= lo) & (pos[:, 0] < hi)
        n_own = int(own.sum())
        # ghosts: images (j, S) within 7 A of an owned receiver i that are not the owned atom itself (S = 0 and j owned)
        sel = own[i]
        img = set(zip(j[sel].tolist(), map(tuple, S[sel].tolist())))
        ghosts = {k for k in img if not (k[1] == (0, 0, 0) and own[k[0]])}
        n_edges = int((sel & edges6).sum())
        out.append((n_own, len(ghosts), n_edges))
    return out

for name, path, zmap, rep in (("CsPbI3 51200", sys.argv[1], {1: 55, 2: 82, 3: 53}, (5, 1, 1)),
                              ("water 54000", sys.argv[2], {1: 1, 2: 8}, (5, 5, 5))):
    a = read_lammps_data(path, Z_of_type=zmap, style="atomic").repeat(rep)
    a.pbc = True
    print(name, len(a), "atoms, cell", np.round(a.cell.lengths(), 2))
    for ranks in (1, 2):
        c = counts(a, ranks)
        print(f"  {ranks} rank(s): " + "; ".join(f"owned {o}, ghosts {g}, edges {e}" for o, g, e in c))
