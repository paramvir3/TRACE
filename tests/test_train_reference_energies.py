"""Reference energies in training: subtracted in double precision, and no element without one."""
import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

import train as T
from test_train_foundation import MODEL_KWARGS, _config, _frames


@pytest.mark.parametrize("table, shift", [({1: -0.5, 8: -4.25, 17: -1.75}, None), (None, -3.3), (None, None)])
def test_the_reference_of_a_structure(table, shift):
    reference = T.ReferenceEnergies(table, shift)
    for numbers in ([1, 1, 8], [17], [8, 8, 17, 1]):
        expected = sum((table or {}).get(z, shift or 0.0) for z in numbers)
        assert reference(np.array(numbers)) == pytest.approx(expected, rel=1e-15, abs=0)


def test_an_unknown_element_never_counts_as_zero():
    reference = T.ReferenceEnergies({1: -0.5, 17: -1.75})
    for z in (8, 92):                                                  # inside the range of the table, and beyond it
        assert np.isnan(reference([1, z]))


def test_labels_of_large_total_energies_keep_their_precision():
    """A molecule of 300 atoms with all its electrons: the label is right to the last digit of single precision, although
    single precision resolves the total energy only to 0.03 eV."""
    rng, table = np.random.default_rng(0), {1: -13.587, 6: -1029.8564, 8: -2041.8397}
    numbers = rng.choice([1, 6, 8], 300)
    total = sum(table[z] for z in numbers)
    atoms = Atoms(numbers, rng.uniform(0, 30, (300, 3)))
    atoms.calc = SinglePointCalculator(atoms, energy=total - 1234.5678, forces=np.zeros((300, 3)))
    ds = T.AtomisticDataset([atoms], 1.0, dtype=torch.float32)
    assert float(ds[0]["t_E"]) == np.float32(total - 1234.5678)        # without references: the total energy, as ever
    ds.energy_reference = T.ReferenceEnergies(table)
    assert float(ds[0]["t_E"]) == pytest.approx(-1234.5678, abs=1e-4)
    in_single = np.float32(total - 1234.5678) - np.sum(np.array([table[z] for z in numbers], dtype=np.float32), dtype=np.float32)
    assert abs(total) > 1e5 and abs(float(in_single) + 1234.5678) > 5e-3       # what it used to be


def test_the_step_is_that_with_references_subtracted_on_the_device():
    """The data set subtracts the references, or a function given to the step does, one structure at a time as before."""
    table, frames = {11: -1.0, 17: -2.0}, _frames(4)
    torch.manual_seed(0)
    model, losses = T.TransformersACE(**MODEL_KWARGS).double(), []
    for inside in (True, False):
        ds = T.AtomisticDataset(frames, 4.0, dtype=torch.float64)
        ds.energy_reference = T.ReferenceEnergies(table) if inside else None
        outside = None if inside else lambda z: torch.tensor(sum(table[int(k)] for k in z), dtype=torch.float64)
        losses.append(float(T._batched_train_step(model, [ds[k] for k in range(4)], "cpu", 1.0, 1.0, 10.0, 5.0, 0.0, 0.0, outside,
                                                  T.MetricTracker(), torch.cuda.amp.GradScaler(enabled=False), 4)))
    assert losses[0] == pytest.approx(losses[1], rel=1e-13) and losses[0] > 0


def test_training_refuses_an_element_without_a_reference_before_it_starts(tmp_path):
    """Until 2026-12-25 such an element counted as 0 eV without a word, unless its number was above all others."""
    train, valid = _frames(6, seed=1), _frames(3, seed=2)
    write(tmp_path / "train.extxyz", train)
    write(tmp_path / "valid.extxyz", valid)
    given = _config(tmp_path, train_file=str(tmp_path / "train.extxyz"), epochs=1, atomic_energies={"Na": -1.0, "Ar": -2.0},
                    solve_atomic_energies=False)
    with pytest.raises(ValueError, match=r"Cl.*training"):
        T.main(["--config", str(given)])
    # an element that only the validation set has
    valid[1].numbers[0] = 12
    write(tmp_path / "valid.extxyz", valid)
    solved = _config(tmp_path, train_file=str(tmp_path / "train.extxyz"), valid_file=str(tmp_path / "valid.extxyz"), epochs=1,
                     solve_atomic_energies=True)
    with pytest.raises(ValueError, match=r"Mg.*validation"):
        T.main(["--config", str(solved)])


def test_the_same_check_for_a_memory_mapped_store(tmp_path):
    from trace_data.store import write_store

    write_store(_frames(6, seed=1), str(tmp_path / "store"), group_key="material_id")
    valid = _frames(3, seed=2)
    valid[2].numbers[0] = 12
    write(tmp_path / "valid.extxyz", valid)
    config = _config(tmp_path, train_store=str(tmp_path / "store"), train_file=None, valid_file=str(tmp_path / "valid.extxyz"),
                     epochs=1, solve_atomic_energies=True)
    with pytest.raises(ValueError, match=r"Mg.*validation"):
        T.main(["--config", str(config)])


@pytest.mark.parametrize("chunk", [1, 7, 10**6])                        # frames that span chunks, chunks that span frames
def test_the_elements_of_a_store_are_found_without_counting_every_frame(tmp_path, chunk):
    from trace_data.store import StructureStore, elements_in, write_store

    rng = np.random.default_rng(3)
    frames = [Atoms(rng.choice([1, 8, 26, 79, 92], n), rng.uniform(0, 5, (n, 3))) for n in rng.integers(1, 6, 23)]
    frames[11].numbers[0] = 57                                          # one atom of lanthanum in all
    for atoms in frames:
        atoms.calc = SinglePointCalculator(atoms, energy=0.0, forces=np.zeros((len(atoms), 3)))
    write_store(frames, str(tmp_path / "store"))
    store = StructureStore(str(tmp_path / "store"))
    for chosen in (None, [11], [0, 5, 22], list(range(11)) + list(range(12, 23)), []):
        expected = {int(z) for k in (range(23) if chosen is None else chosen) for z in frames[k].numbers}
        assert elements_in(store, chosen, chunk=chunk) == expected
