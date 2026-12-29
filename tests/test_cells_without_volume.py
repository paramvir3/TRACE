"""Slabs, wires and molecules without three lattice vectors: energies and forces, but no stress, which needs a volume.

Until 2026-12-25 the calculator gave a slab without a third lattice vector no energy at all, and a molecule a "stress" of
1e11 eV/A^3: the virial divided by a determinant of zero, clamped to 1e-12."""
import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk, fcc111, molecule
from ase.calculators.calculator import PropertyNotImplementedError
from ase.calculators.singlepoint import SinglePointCalculator

import train as T
from flashace.calculator import TransformersACECalculator
from flashace.model import TransformersACE
from trace_data.relax import ModelEvaluator

SIZE = dict(r_max=4.0, l_max=1, num_radial=4, hidden_dim=8, num_layers=1, correlation_order=2, correlation_channels=4,
            attention_num_heads=2)


@pytest.fixture(scope="module")
def calc(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("model") / "model.pt"
    torch.save({"config": {"architecture_version": 2, "atomic_energies": {1: -1.0, 8: -2.0, 29: -3.0}, **SIZE},
                "model_state_dict": TransformersACE(**SIZE).state_dict()}, path)
    return TransformersACECalculator(str(path), device="cpu")


def _slab():
    slab = fcc111("Cu", (2, 2, 2), a=3.6)
    slab.positions += np.random.default_rng(0).normal(0, 0.1, slab.positions.shape)
    assert slab.cell.rank == 2 and slab.pbc.tolist() == [True, True, False]
    return slab


def _wire():
    return Atoms("Cu2", [[0, 0, 0], [2.3, 0.2, 0]], cell=[4.8, 0, 0], pbc=[True, False, False])


@pytest.mark.parametrize("build", [_slab, _wire, lambda: molecule("H2O")], ids=["slab", "wire", "molecule"])
def test_energy_and_forces_need_no_volume_and_stress_is_refused(calc, build):
    atoms = build()
    boxed = atoms.copy()
    for k in range(3):                                                  # the same with room in the other directions
        if not np.any(boxed.cell[k]):
            boxed.cell[k] = np.eye(3)[k] * 40.0
    atoms.calc, boxed.calc = calc, calc
    energy, forces = boxed.get_potential_energy(), boxed.get_forces()
    assert np.abs(forces).max() > 1e-3 and np.isfinite(boxed.get_stress()).all()
    assert atoms.get_potential_energy() == pytest.approx(energy, rel=1e-6)
    assert np.allclose(atoms.get_forces(), forces, atol=1e-6)
    with pytest.raises(PropertyNotImplementedError):
        atoms.get_stress()
    assert atoms.get_potential_energy() == pytest.approx(energy, rel=1e-6)      # and is none the worse for it


def test_the_batched_evaluator_says_that_a_stress_is_undefined(calc):
    structures = [bulk("Cu", "fcc", a=3.6), _slab(), molecule("H2O"), bulk("Cu", "fcc", a=3.5, cubic=True)]
    results = ModelEvaluator(calc, neighbor_backend="ase")(structures)
    for k, atoms in enumerate(structures):
        energy, forces, stress = results[k]
        atoms.calc = calc
        assert energy == pytest.approx(atoms.get_potential_energy(), rel=1e-6) and np.allclose(forces, atoms.get_forces(), atol=1e-6)
        assert np.isnan(stress).all() if k in (1, 2) else np.allclose(stress, atoms.get_stress(), atol=1e-7)


def test_the_energy_is_the_force_consistent_one(calc):
    """Optimisers and samplers ask ASE for ``free_energy``, the energy whose gradient the forces are."""
    atoms = _slab()
    atoms.calc = calc
    assert atoms.get_potential_energy(force_consistent=True) == atoms.get_potential_energy()


def test_a_stress_label_without_a_volume_is_not_trained_on():
    """Some data sets store zeros for molecules."""
    atoms = molecule("H2O")
    atoms.calc = SinglePointCalculator(atoms, energy=-1.0, forces=np.zeros((3, 3)), stress=np.zeros(6))
    assert T.stress_target_from_atoms(atoms)[1] is False
    atoms.info["virial"] = np.eye(3)
    atoms.calc = SinglePointCalculator(atoms, energy=-1.0, forces=np.zeros((3, 3)))
    assert T.stress_target_from_atoms(atoms)[1] is False
    solid = bulk("Cu", "fcc", a=3.6)
    solid.calc = SinglePointCalculator(solid, energy=-1.0, forces=np.zeros((1, 3)), stress=np.arange(6.0))
    stress, present = T.stress_target_from_atoms(solid)
    assert present is True and stress[1, 2] == 3.0
