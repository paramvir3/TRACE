"""A memory-mapped structure store: the whole of MPtrj (1.58 M frames, 49 M atoms) without loading it per process.

Layout of a store directory (every array a raw little-endian binary file, read with ``np.memmap``):

    per atom   numbers uint8 [N], positions float64 [N, 3], forces float64 [N, 3]
    per frame  atom_start int64 [F + 1], cell float64 [F, 3, 3], pbc bool [F, 3], energy float64 [F],
               has_energy bool [F], stress float64 [F, 3, 3], has_stress bool [F], force_weight float64 [F],
               group int32 [F]
    manifest.json  counts, dtypes and shapes, group names, conventions, the caller's ``source`` record

The labels are read with train.py's own functions (``energy_target_from_atoms``, ``stress_target_from_atoms``), so a
frame's energy, its ``has_energy`` flag and its stress (eV/Å^3, ASE sign, a virial converted as train.py does) are
stored exactly as training would read them from the extxyz.  ``manifest.json`` is written last: a directory without
it is an interrupted build and is refused.

``StructureStore.atoms_sequence()`` returns a sequence of ``ase.Atoms`` built on demand, each with a
``SinglePointCalculator`` holding its labels, so ``AtomisticDataset`` takes it unchanged; the items equal those of
the extxyz route bitwise (tests/test_trace_data_store.py).  Electrostatic labels are not stored.
"""

import json
import os
from pathlib import Path

import numpy as np

FORMAT = "trace-structure-store"
VERSION = 1

ATOM_ARRAYS = {"numbers": ("uint8", ()), "positions": ("float64", (3,)), "forces": ("float64", (3,))}
FRAME_ARRAYS = {
    "cell": ("float64", (3, 3)), "pbc": ("bool", (3,)), "energy": ("float64", ()), "has_energy": ("bool", ()),
    "stress": ("float64", (3, 3)), "has_stress": ("bool", ()), "force_weight": ("float64", ()),
    "group": ("int32", ()),
}


def _voigt(matrix):
    """ASE order xx, yy, zz, yz, xz, xy."""
    m = matrix
    return np.array([m[0, 0], m[1, 1], m[2, 2], m[1, 2], m[0, 2], m[0, 1]], dtype=np.float64)


def write_store(frames, out_dir, group_key=None, source=None):
    """Write ``frames`` (any iterable of ``ase.Atoms`` with forces; streamed, never held) to a new store.

    ``group_key``: the ``atoms.info`` key naming each frame's group (``material_id`` for MPtrj); frames without it, or
    with ``group_key=None``, get the group ``""``.  ``source``: a JSON-serialisable record kept in the manifest (the
    archive's name and md5, say).  Refuses a directory that already holds files.  Returns the manifest.
    """
    from train import energy_target_from_atoms, stress_target_from_atoms

    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; a store is only written to a new or empty directory")
    out.mkdir(parents=True, exist_ok=True)

    files = {name: open(out / f"{name}.bin", "wb") for name in (*ATOM_ARRAYS, *FRAME_ARRAYS, "atom_start")}
    group_index, group_names = {}, []
    n_atoms, n_frames = 0, 0
    try:
        np.array([0], dtype="<i8").tofile(files["atom_start"])
        for atoms in frames:
            n = len(atoms)
            numbers = np.asarray(atoms.numbers)
            if numbers.min(initial=1) < 1 or numbers.max(initial=1) > 118:
                raise ValueError(f"frame {n_frames}: atomic numbers outside 1..118")
            forces = np.asarray(atoms.get_forces(), dtype=np.float64)
            energy, has_energy = energy_target_from_atoms(atoms)
            stress, has_stress = stress_target_from_atoms(atoms)
            name = "" if group_key is None else str(atoms.info.get(group_key, ""))
            if name not in group_index:
                group_index[name] = len(group_names)
                group_names.append(name)

            numbers.astype("<u1").tofile(files["numbers"])
            np.asarray(atoms.positions, dtype="<f8").tofile(files["positions"])
            forces.astype("<f8").tofile(files["forces"])
            n_atoms += n
            n_frames += 1
            np.array([n_atoms], dtype="<i8").tofile(files["atom_start"])
            np.asarray(atoms.cell.array, dtype="<f8").tofile(files["cell"])
            np.asarray(atoms.pbc, dtype=bool).tofile(files["pbc"])
            np.array([energy], dtype="<f8").tofile(files["energy"])
            np.array([has_energy], dtype=bool).tofile(files["has_energy"])
            np.asarray(stress, dtype="<f8").tofile(files["stress"])
            np.array([has_stress], dtype=bool).tofile(files["has_stress"])
            np.array([float(atoms.info.get("force_weight", 1.0) or 1.0)], dtype="<f8").tofile(files["force_weight"])
            np.array([group_index[name]], dtype="<i4").tofile(files["group"])
    finally:
        for f in files.values():
            f.close()

    arrays = {"atom_start": {"dtype": "<i8", "shape": [n_frames + 1]}}
    for name, (dtype, tail) in ATOM_ARRAYS.items():
        arrays[name] = {"dtype": np.dtype(dtype).newbyteorder("<").str, "shape": [n_atoms, *tail]}
    for name, (dtype, tail) in FRAME_ARRAYS.items():
        arrays[name] = {"dtype": np.dtype(dtype).newbyteorder("<").str, "shape": [n_frames, *tail]}
    manifest = {
        "format": FORMAT, "version": VERSION, "n_frames": n_frames, "n_atoms": n_atoms, "arrays": arrays,
        "group_key": group_key, "group_names": group_names, "source": source,
        "conventions": {
            "energy": "eV, train.energy_target_from_atoms (calc results, then info; has_energy=F honoured)",
            "stress": "eV/A^3, ASE sign, train.stress_target_from_atoms (a virial becomes -virial/V)",
            "forces": "eV/A", "positions": "A, as in the source (not wrapped)",
        },
    }
    tmp = out / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp, out / "manifest.json")
    return manifest


class StructureStore:
    """Read side of a store; the arrays are opened lazily as ``np.memmap`` (read-only) in each process."""

    def __init__(self, path):
        self.path = Path(path)
        manifest = self.path / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"{self.path} has no manifest.json (not a store, or an interrupted build)")
        self.manifest = json.loads(manifest.read_text())
        if self.manifest.get("format") != FORMAT or self.manifest.get("version") != VERSION:
            raise ValueError(f"{self.path}: not a {FORMAT} version {VERSION}")
        self.group_names = list(self.manifest["group_names"])
        self._arrays = {}

    def __len__(self):
        return int(self.manifest["n_frames"])

    def __getstate__(self):
        return {"path": str(self.path)}

    def __setstate__(self, state):
        self.__init__(state["path"])

    def array(self, name):
        if name not in self._arrays:
            spec = self.manifest["arrays"][name]
            shape = tuple(spec["shape"])
            if int(np.prod(shape)) == 0:
                self._arrays[name] = np.zeros(shape, dtype=spec["dtype"])
            else:
                self._arrays[name] = np.memmap(self.path / f"{name}.bin", dtype=spec["dtype"], mode="r", shape=shape)
        return self._arrays[name]

    def n_atoms_per_frame(self):
        return np.diff(np.asarray(self.array("atom_start")))

    def atoms(self, frame):
        """Frame ``frame`` as ``ase.Atoms`` with a ``SinglePointCalculator`` holding its labels."""
        from ase import Atoms
        from ase.calculators.singlepoint import SinglePointCalculator

        f = int(frame)
        if not 0 <= f < len(self):
            raise IndexError(f"frame {frame} out of range for a store of {len(self)}")
        start, stop = (int(x) for x in self.array("atom_start")[f:f + 2])
        atoms = Atoms(
            numbers=np.array(self.array("numbers")[start:stop], dtype=np.int64),
            positions=np.array(self.array("positions")[start:stop]),
            cell=np.array(self.array("cell")[f]),
            pbc=np.array(self.array("pbc")[f]),
        )
        labels = {"forces": np.array(self.array("forces")[start:stop])}
        if bool(self.array("has_energy")[f]):
            labels["energy"] = float(self.array("energy")[f])
        if bool(self.array("has_stress")[f]):
            labels["stress"] = _voigt(np.array(self.array("stress")[f]))
        atoms.calc = SinglePointCalculator(atoms, **labels)
        weight = float(self.array("force_weight")[f])
        if weight != 1.0:
            atoms.info["force_weight"] = weight
        atoms.info["group_id"] = int(self.array("group")[f])
        atoms.info["store_frame"] = f
        return atoms

    def atoms_sequence(self, frame_indices=None):
        return LazyAtomsSequence(self, frame_indices)


class LazyAtomsSequence:
    """A list-like view of a store's frames (all of them, or ``frame_indices`` in that order); Atoms built on access."""

    def __init__(self, store, frame_indices=None):
        self.store = store
        self.frame_indices = None if frame_indices is None else np.asarray(frame_indices, dtype=np.int64)

    def __len__(self):
        return len(self.store) if self.frame_indices is None else len(self.frame_indices)

    def frame(self, k):
        """The store frame index of item ``k``."""
        if not -len(self) <= k < len(self):
            raise IndexError(k)
        k = k % len(self)
        return k if self.frame_indices is None else int(self.frame_indices[k])

    def __getitem__(self, k):
        if isinstance(k, slice):
            return self.subset(range(len(self))[k])
        return self.store.atoms(self.frame(int(k)))

    def __iter__(self):
        for k in range(len(self)):
            yield self[k]

    def subset(self, indices):
        """Items ``indices`` (positions in this sequence) as a new sequence."""
        indices = np.asarray(list(indices) if not isinstance(indices, np.ndarray) else indices, dtype=np.int64)
        frames = indices if self.frame_indices is None else self.frame_indices[indices]
        return LazyAtomsSequence(self.store, frames)

    def all_frames(self):
        return np.arange(len(self.store)) if self.frame_indices is None else self.frame_indices

    def n_atoms(self):
        """Atoms per item, from the index alone (no Atoms built)."""
        return self.store.n_atoms_per_frame()[self.all_frames()]


def _atoms_in_chunks(store, chunk):
    """All atoms of the store, ``chunk`` at a time: ``(first frame, last frame, frame - first of each atom, numbers)``."""
    start = np.asarray(store.array("atom_start"))
    numbers = store.array("numbers")
    n_atoms = int(start[-1])
    for lo in range(0, n_atoms, chunk):
        hi = min(n_atoms, lo + chunk)
        f_lo = int(np.searchsorted(start, lo, side="right")) - 1          # frame holding atom lo
        f_hi = int(np.searchsorted(start, hi - 1, side="right")) - 1      # frame holding atom hi - 1
        bounds = np.clip(start[f_lo:f_hi + 2], lo, hi) - lo
        yield f_lo, f_hi, np.repeat(np.arange(f_hi - f_lo + 1, dtype=np.int64), np.diff(bounds)), np.asarray(numbers[lo:hi])


def composition_counts(store, frames=None, chunk=4_000_000):
    """``[len(frames), 119]`` int64 counts of each atomic number per frame, vectorised and chunked over atoms."""
    counts = np.zeros((len(store), 119), dtype=np.int64)
    for f_lo, f_hi, owner, numbers in _atoms_in_chunks(store, chunk):
        flat = owner * 119 + numbers.astype(np.int64)
        counts[f_lo:f_hi + 1] += np.bincount(flat, minlength=(f_hi - f_lo + 1) * 119).reshape(-1, 119)
    return counts if frames is None else counts[np.asarray(frames, dtype=np.int64)]


def elements_in(store, frames=None, chunk=4_000_000):
    """The set of atomic numbers that occur in ``frames`` (all by default).

    One byte per frame, where the counts of :func:`composition_counts` take 952: 1.5 GB for the 1.6 million of MPtrj."""
    wanted = np.full(len(store), frames is None)
    if frames is not None:
        wanted[np.asarray(frames, dtype=np.int64)] = True
    found = set()
    for f_lo, _, owner, numbers in _atoms_in_chunks(store, chunk):
        found.update(np.unique(numbers[wanted[f_lo + owner]]).tolist())
    return found


def atomic_energies_from_store(store, frames=None):
    """Per-species reference energies of ``frames`` (all by default), as ``train.compute_atomic_energies_from_dataset``.

    Species are those present in any of the frames; rows are the frames with an energy, in order.
    """
    from train import solve_atomic_energies

    frames = np.arange(len(store)) if frames is None else np.asarray(frames, dtype=np.int64)
    counts = composition_counts(store, frames)
    species = [int(z) for z in np.nonzero(counts.sum(axis=0))[0]]
    if not species:
        return {}
    keep = np.asarray(store.array("has_energy"))[frames]
    if not keep.any():
        return {z: 0.0 for z in species}
    X = counts[keep][:, species].astype(float)
    y = np.asarray(store.array("energy"))[frames][keep].astype(float)
    return solve_atomic_energies(species, X, y)


def subset_store(store, out_dir, n_frames, seed=0):
    """Write a store of whole groups of ``store`` (a seeded random order of groups, taken until at least ``n_frames``
    frames), frames in the parent's order.  The manifest's ``source`` names the parent and lists ``parent_frames``.

    For pilots and timing scans on a fraction of MPtrj: a frame-random subset would keep near-copies of every
    material and read like more data than it is.
    """
    groups = np.asarray(store.array("group"))
    sizes = np.bincount(groups, minlength=len(store.group_names))
    order = np.random.default_rng(np.random.SeedSequence([int(seed) % 2 ** 64, 0x737562])).permutation(len(sizes))
    taken, count = [], 0
    for g in order:
        if count >= n_frames:
            break
        if sizes[g]:
            taken.append(g)
            count += int(sizes[g])
    frames = np.nonzero(np.isin(groups, taken))[0]
    names = store.group_names

    def generate():
        for f in frames.tolist():
            atoms = store.atoms(f)
            atoms.info["material_id"] = names[int(groups[f])]
            yield atoms

    source = {"parent": str(store.path), "parent_md5": (store.manifest.get("source") or {}).get("md5"),
              "seed": int(seed), "n_frames_requested": int(n_frames), "parent_frames": frames.tolist()}
    return write_store(generate(), out_dir, group_key="material_id", source=source)
