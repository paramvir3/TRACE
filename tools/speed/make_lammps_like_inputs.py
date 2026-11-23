"""Build LAMMPS-like inputs for the AOT force program, on the CPU (run on the Mac, not on a GPU host).

The layout is the one ``pair_style transformers_ace/aot`` hands the model each step:
- rows: local atoms first, then ghost atoms. Ghosts are the periodic images within r_cut + skin of a local atom,
  as LAMMPS keeps them.
- edges: sender -> receiver, receiver always local, distance <= r_cut. Senders may be ghosts.
- edge_shift: zero, because ghosts carry their own image coordinates.
- local_mask: 1 on local rows, 0 on ghosts.

    python tools/speed/make_lammps_like_inputs.py DATA OUT.pt [--replicate 2 1 1] [--r-cut 6] [--skin 1]
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from ase.io.lammpsdata import read_lammps_data
from ase.neighborlist import neighbor_list

Z_OF_TYPE = {1: 55, 2: 82, 3: 53}   # Cs, Pb, I: the type order of the CsPbI3 benchmark data files


def build(data: str, replicate=(1, 1, 1), r_cut: float = 6.0, skin: float = 1.0, z_of_type=None) -> dict:
    atoms = read_lammps_data(data, Z_of_type=z_of_type or Z_OF_TYPE, style="atomic").repeat(tuple(replicate))
    atoms.pbc = True
    n = len(atoms)
    cell = atoms.cell.array
    i, j, shift, dist = neighbor_list("ijSd", atoms, r_cut + skin)
    image = [tuple(s) for s in shift]
    ghosts: dict = {}
    sender = np.empty(len(i), dtype=np.int64)
    for k, (jj, s) in enumerate(zip(j, image)):
        if s == (0, 0, 0):
            sender[k] = jj
        else:
            sender[k] = ghosts.setdefault((int(jj), s), n + len(ghosts))
    keep = dist <= r_cut
    ghost_keys = sorted(ghosts, key=ghosts.get)
    pos = np.concatenate([atoms.positions, np.array([atoms.positions[jj] + np.array(s) @ cell for jj, s in ghost_keys]).reshape(-1, 3)])
    z = np.concatenate([atoms.numbers, np.array([atoms.numbers[jj] for jj, _ in ghost_keys], dtype=np.int64)])
    edge_index = np.stack([sender[keep], i[keep]])
    return {
        "z": torch.tensor(z, dtype=torch.long),
        "pos": torch.tensor(pos, dtype=torch.float32),
        "cell": torch.tensor(cell, dtype=torch.float32),
        "edge_index": torch.tensor(edge_index, dtype=torch.long),
        "edge_shift": torch.zeros((int(keep.sum()), 3), dtype=torch.float32),
        "strain": torch.zeros(6, dtype=torch.float32),
        "local_mask": torch.cat([torch.ones(n), torch.zeros(len(ghost_keys))]).to(torch.float32),
        "ghost_owner": torch.tensor([jj for jj, _ in ghost_keys], dtype=torch.long),
        "meta": {"data": data, "replicate": list(replicate), "n_local": n, "n_ghost": len(ghost_keys),
                 "n_edges": int(keep.sum()), "edges_per_atom": float(keep.sum()) / n, "r_cut": r_cut, "skin": skin},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--replicate", nargs=3, type=int, default=(1, 1, 1))
    ap.add_argument("--r-cut", type=float, default=6.0); ap.add_argument("--skin", type=float, default=1.0)
    ap.add_argument("--z-of-type", nargs="*", type=int, default=None, help="atomic number of LAMMPS type 1, 2, ... (default Cs Pb I)")
    a = ap.parse_args()
    zmap = None if a.z_of_type is None else {t + 1: z for t, z in enumerate(a.z_of_type)}
    d = build(a.data, a.replicate, a.r_cut, a.skin, zmap)
    torch.save(d, a.out)
    print(a.out, d["meta"])


if __name__ == "__main__":
    main()
