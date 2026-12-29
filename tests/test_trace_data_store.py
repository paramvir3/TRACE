"""The memory-mapped structure store must hand train.py exactly what the extxyz route hands it.

Pre-registered criteria (2026-12-03, branch mptrj-foundation-2026-12-03):
  S1  for every frame, every tensor of ``AtomisticDataset`` built on the store equals, bitwise, the tensor built on the
      original ``Atoms`` (float64 and float32; periodic with stress, periodic without stress, an open molecule without
      an energy, a frame declaring ``has_energy=F``, a stress given as a virial, a per-structure force weight);
  S2  the arrays are memory-mapped, not loaded, and the sequence pickles to a few kB (DataLoader workers re-open the
      files);
  S3  the per-species reference energies solved from the store equal ``compute_atomic_energies_from_dataset`` on the
      original frames bitwise;
  S4  groups (``material_id``) and their names round-trip; ``subset`` selects frames by index;
  S5  the writer refuses a directory that already holds files (nothing is overwritten), and the reader refuses a
      directory without a manifest (an interrupted build is never read).
"""

import pickle

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk, molecule
from ase.calculators.singlepoint import SinglePointCalculator

from train import AtomisticDataset, compute_atomic_energies_from_dataset
from trace_data.store import StructureStore, atomic_energies_from_store, write_store

R_MAX = 4.5


def _frames():
    rng = np.random.default_rng(20261203)
    frames = []

    def add(atoms, group, energy=None, stress=None, info=None, virial=None):
        atoms = atoms.copy()
        forces = rng.normal(0.0, 0.3, (len(atoms), 3))
        kwargs = {"forces": forces}
        if energy is not None:
            kwargs["energy"] = energy
        if stress is not None:
            kwargs["stress"] = stress
        atoms.calc = SinglePointCalculator(atoms, **kwargs)
        atoms.info["material_id"] = group
        atoms.info.update(info or {})
        if virial is not None:
            atoms.info["virial"] = virial
        frames.append(atoms)

    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    for k in range(3):
        a = nacl.copy()
        a.positions += rng.normal(0.0, 0.05, a.positions.shape)
        add(a, "mp-22862", energy=-27.1 + 0.1 * k, stress=rng.normal(0.0, 0.01, 6))
    mgo = bulk("MgO", "rocksalt", a=4.21)
    add(mgo, "mp-1265", energy=-11.9)                                       # no stress label
    add(mgo, "mp-1265", energy=-11.8, info={"force_weight": 0.5}, virial=rng.normal(0.0, 0.2, (3, 3)))
    add(molecule("H2O"), "mol-h2o")                                          # open, no energy: forces only
    add(molecule("CH4"), "mol-ch4", energy=-24.0, info={"has_energy": "F"})  # declared forces-only
    cu = bulk("Cu", "fcc", a=3.6).repeat(2)
    add(cu, "mp-30", energy=-29.6, stress=rng.normal(0.0, 0.01, 6))
    return frames


@pytest.fixture()
def store(tmp_path):
    frames = _frames()
    write_store(frames, tmp_path / "store", group_key="material_id", source={"name": "unit-test"})
    return frames, StructureStore(tmp_path / "store")


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_items_equal_the_extxyz_route_bitwise(store, dtype):
    frames, st = store
    seq = st.atoms_sequence()
    assert len(seq) == len(frames)
    ref = AtomisticDataset(frames, R_MAX, dtype=dtype)
    got = AtomisticDataset(seq, R_MAX, dtype=dtype)
    for k in range(len(frames)):
        a, b = ref[k], got[k]
        assert a.keys() == b.keys()
        for key in a:
            assert a[key].dtype == b[key].dtype, key
            assert torch.equal(a[key], b[key]), (k, key)


def test_arrays_are_memory_mapped_and_the_sequence_pickles_small(store):
    _frames_, st = store
    assert isinstance(st.array("positions"), np.memmap)
    assert isinstance(st.array("forces"), np.memmap)
    seq = st.atoms_sequence()
    blob = pickle.dumps(seq)
    assert len(blob) < 4096
    again = pickle.loads(blob)
    assert np.array_equal(again[3].positions, seq[3].positions)


def test_atomic_energies_equal_the_reference_solver(store):
    frames, st = store
    ref = compute_atomic_energies_from_dataset(frames)
    got = atomic_energies_from_store(st)
    assert ref.keys() == got.keys()
    for z in ref:
        assert ref[z] == got[z], z


def test_groups_and_subsets(store):
    frames, st = store
    names = st.group_names
    assert [names[g] for g in st.array("group")] == [a.info["material_id"] for a in frames]
    assert st.manifest["n_frames"] == len(frames)
    assert st.manifest["n_atoms"] == sum(len(a) for a in frames)
    assert st.manifest["source"] == {"name": "unit-test"}
    sub = st.atoms_sequence().subset([5, 0, 7])
    assert len(sub) == 3
    for k, f in enumerate([5, 0, 7]):
        assert np.array_equal(sub[k].numbers, frames[f].numbers)
        assert np.array_equal(sub[k].positions, frames[f].positions)
    assert np.array_equal(sub.frame_indices, [5, 0, 7])


def test_writer_refuses_a_non_empty_directory_and_reader_needs_a_manifest(tmp_path):
    out = tmp_path / "store"
    out.mkdir()
    (out / "something").write_text("keep me")
    with pytest.raises(FileExistsError):
        write_store(_frames(), out)
    assert (out / "something").read_text() == "keep me"
    with pytest.raises(FileNotFoundError, match="manifest"):
        StructureStore(out)


@pytest.mark.parametrize("chunk", [1, 3, 7, 10**9])
def test_composition_counts_are_exact_across_chunk_boundaries(store, chunk):
    from trace_data.store import composition_counts

    frames, st = store
    expected = np.zeros((len(frames), 119), dtype=np.int64)
    for f, a in enumerate(frames):
        for z in a.numbers:
            expected[f, z] += 1
    assert np.array_equal(composition_counts(st, chunk=chunk), expected)
    assert np.array_equal(composition_counts(st, frames=[6, 2], chunk=chunk), expected[[6, 2]])


def test_subset_store_keeps_whole_groups_and_equal_items(store, tmp_path):
    """S6: ``subset_store`` writes whole groups (seeded order) until at least ``n_frames`` frames; every item of the
    subset equals the parent store's item bitwise, group names carried over; a pure function of the seed."""
    from trace_data.store import subset_store

    frames, st = store
    sub_manifest = subset_store(st, tmp_path / "sub", n_frames=4, seed=1)
    sub = StructureStore(tmp_path / "sub")
    parent_frames = np.asarray(sub_manifest["source"]["parent_frames"])
    assert len(sub) == len(parent_frames) >= 4
    groups = np.asarray(st.array("group"))
    chosen = set(groups[parent_frames])
    assert set(np.nonzero(np.isin(groups, list(chosen)))[0]) == set(parent_frames)        # whole groups only
    ref = AtomisticDataset(st.atoms_sequence().subset(parent_frames), R_MAX, dtype=torch.float64)
    got = AtomisticDataset(sub.atoms_sequence(), R_MAX, dtype=torch.float64)
    for k in range(len(sub)):
        for key in ref[k]:
            assert torch.equal(ref[k][key], got[k][key]), (k, key)
    assert [sub.group_names[g] for g in sub.array("group")] == [st.group_names[g] for g in groups[parent_frames]]
    again = subset_store(st, tmp_path / "sub2", n_frames=4, seed=1)
    assert again["source"]["parent_frames"] == sub_manifest["source"]["parent_frames"]
