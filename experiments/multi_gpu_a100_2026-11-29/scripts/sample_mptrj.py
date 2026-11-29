"""Seeded, frame-weighted random sample of MPtrj for timing runs.

Materials are drawn uniformly (one file per material); all their frames are pooled; frames are then drawn uniformly
from the pool, which weights each material by its frame count as a full-MPtrj epoch does.

Usage: python -I sample_mptrj.py ZIP OUT.extxyz N_FILES N_FRAMES SEED
Prints the atom-count and neighbour-count (r = 6 A) statistics of the sample.
"""
import io
import random
import sys
import zipfile

import numpy as np
from ase.io import read, write
from ase.neighborlist import neighbor_list


def main(zip_path, out_path, n_files, n_frames, seed):
    rng = random.Random(seed)
    z = zipfile.ZipFile(zip_path)
    names = sorted(z.namelist())
    chosen = rng.sample(names, n_files)
    pool = []
    for name in chosen:
        text = z.read(name).decode()
        pool.extend(read(io.StringIO(text), index=":", format="extxyz"))
    frames = rng.sample(pool, n_frames)
    write(out_path, frames, format="extxyz")
    natoms = np.array([len(a) for a in frames])
    nbrs = np.array([len(neighbor_list("i", a, 6.0)) / len(a) for a in frames[:500]])
    print(f"materials drawn {n_files} (of {len(names)}), frames pooled {len(pool)}, frames kept {n_frames}")
    print(f"atoms per frame: mean {natoms.mean():.1f} median {np.median(natoms):.0f} p90 {np.percentile(natoms, 90):.0f} "
          f"max {natoms.max()}")
    print(f"neighbours per atom within 6 A (first 500 frames): mean {nbrs.mean():.1f} median {np.median(nbrs):.1f} "
          f"p90 {np.percentile(nbrs, 90):.1f}")
    print(f"distinct elements in sample: {len({s for a in frames for s in a.get_chemical_symbols()})}")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[3]), int(a[4]), int(a[5]))
