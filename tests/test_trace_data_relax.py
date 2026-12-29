"""Batched relaxation (Matbench Discovery protocol: FIRE + FrechetCellFilter, fmax 0.05 eV/A, at most 500 steps).

Pre-registered criteria (2026-12-03):
  R1  with a per-structure calculator, the lockstep driver reproduces ASE's own ``opt.run(fmax, steps)`` on each
      structure bitwise: final positions, cell, energy, step count and the converged flag; the cases include a
      structure converged before any step, structures that converge, and one stopped by the step limit;
  R2  the batched model evaluator gives the energy, forces and stress of ``TransformersACECalculator`` on each
      structure, to the model's own summation-order round-off (float64 model, checked against the calculator's
      spread under a permuted neighbour list);
  R3  batches respect ``max_atoms_per_batch`` (a structure above it alone).
"""

import numpy as np
import pytest
import torch
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE

from trace_data.relax import ModelEvaluator, relax_batched


def _structures():
    rng = np.random.default_rng(11)
    out = []
    cu = bulk("Cu", "fcc", a=3.6).repeat((2, 2, 2))
    cu.rattle(0.05, seed=1)
    cu.set_cell(cu.cell.array * 1.03, scale_atoms=True)
    out.append(cu)
    al = bulk("Al", "fcc", a=4.0, cubic=True)
    al.positions += rng.normal(0, 0.08, al.positions.shape)
    out.append(al)
    ni = bulk("Ni", "fcc", a=3.52, cubic=True).repeat((2, 1, 1))
    ni.set_cell(ni.cell.array @ np.array([[1.0, 0.04, 0.0], [0.0, 0.97, 0.0], [0.0, 0.0, 1.02]]), scale_atoms=True)
    out.append(ni)
    out.append(bulk("Ag", "fcc", a=4.09, cubic=True))
    relaxed = bulk("Pd", "fcc", a=3.9, cubic=True)                 # relaxed beforehand: converged at step 0
    relaxed.calc = EMT()
    FIRE(FrechetCellFilter(relaxed), logfile=None).run(fmax=0.005, steps=500)
    relaxed.calc = None
    out.append(relaxed)
    return out


def _emt_evaluate(atoms_list):
    results = []
    for atoms in atoms_list:
        calc = EMT()
        a = atoms.copy()
        a.calc = calc
        results.append((a.get_potential_energy(), a.get_forces(), a.get_stress()))
    return results


@pytest.mark.parametrize("steps", [500, 7])
def test_lockstep_equals_sequential_ase_bitwise(steps):
    reference = []
    for atoms in _structures():
        atoms.calc = EMT()
        opt = FIRE(FrechetCellFilter(atoms), logfile=None)
        converged = opt.run(fmax=0.05, steps=steps)
        reference.append((atoms, opt.nsteps, bool(converged)))
    batch = _structures()
    out = relax_batched(batch, _emt_evaluate, fmax=0.05, steps=steps)
    assert [r.nsteps for r in out] == [r[1] for r in reference]
    assert [r.converged for r in out] == [r[2] for r in reference]
    for (ref_atoms, _n, _c), atoms, res in zip(reference, batch, out):
        assert np.array_equal(atoms.positions, ref_atoms.positions)
        assert np.array_equal(atoms.cell.array, ref_atoms.cell.array)
        assert res.energy == ref_atoms.get_potential_energy()
    assert out[-1].converged and out[-1].nsteps == 0                # the edge "converged before any step" occurred
    if steps == 7:
        assert any(not r.converged and r.nsteps == 7 for r in out)  # the edge "stopped by the step limit" occurred
    else:
        assert all(r.converged for r in out)


def _checkpoint(tmp_path):
    import train as T
    from flashace.model import TransformersACE

    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    try:
        model = TransformersACE(r_max=5.0, l_max=2, num_radial=6, hidden_dim=16, num_layers=2, correlation_order=3,
                                correlation_channels=8, attention_num_heads=2, attention_dropout=0.0)
    finally:
        torch.set_default_dtype(torch.float32)
    config = dict(r_max=5.0, l_max=2, num_radial=6, hidden_dim=16, num_layers=2, correlation_order=3,
                  correlation_channels=8, attention_num_heads=2, attention_dropout=0.0)
    path = tmp_path / "model.pt"
    opt = torch.optim.Adam(model.parameters())
    T.save_checkpoint(str(path), 0, model, opt, None, None, config, None, {29: -3.1, 13: -2.7, 28: -4.4, 47: -2.2, 46: -3.7})
    return path


def test_model_evaluator_matches_the_calculator(tmp_path):
    from transformers_ace import TransformersACECalculator

    path = _checkpoint(tmp_path)
    torch.set_default_dtype(torch.float64)       # e3nn fixes its dtype at construction; conftest restores it
    calc = TransformersACECalculator(str(path), device="cpu")
    assert calc.dtype == torch.float64
    evaluator = ModelEvaluator(calc, max_atoms_per_batch=20)
    structures = _structures()
    got = evaluator(structures)
    for atoms, (e, f, s) in zip(structures, got):
        a = atoms.copy()
        a.calc = calc
        e_ref, f_ref, s_ref = a.get_potential_energy(), a.get_forces(), a.get_stress()
        scale = max(1.0, abs(e_ref))
        # vesin's edge order versus ASE's: summation-order round-off only (tests/test_trace_data_neighbors.py N4)
        assert abs(e - e_ref) <= 1e-9 * scale
        assert np.max(np.abs(f - f_ref)) <= 1e-9 * max(1.0, float(np.max(np.abs(f_ref))))
        assert np.max(np.abs(s - s_ref)) <= 1e-9 * max(1e-3, float(np.max(np.abs(s_ref))))


def test_the_model_evaluator_without_vesin(tmp_path, monkeypatch):
    """vesin is optional: without it ASE makes the same neighbour lists, and a request for it names the package.

    Until 2026-12-25 every structure "failed" with a ModuleNotFoundError of its own."""
    import sys

    from trace_data.neighbors import neighbor_ijS
    from transformers_ace import TransformersACECalculator

    calc = TransformersACECalculator(str(_checkpoint(tmp_path)), device="cpu")
    monkeypatch.setitem(sys.modules, "vesin", None)                         # what Python does for a package that is not installed
    with pytest.warns(UserWarning, match="pip install vesin"):
        evaluator = ModelEvaluator(calc)
    atoms = _structures()[1]
    (energy, forces, _), = evaluator([atoms])
    atoms.calc = calc
    assert energy == pytest.approx(atoms.get_potential_energy(), rel=1e-6)
    assert np.abs(forces - atoms.get_forces()).max() < 1e-5
    with pytest.raises(ImportError, match="pip install vesin"):
        ModelEvaluator(calc, neighbor_backend="vesin")
    with pytest.raises(ImportError, match="pip install vesin"):
        neighbor_ijS(atoms, 4.0, "vesin")
    with pytest.raises(ValueError, match="neighbor_backend"):
        ModelEvaluator(calc, neighbor_backend="matscipy")


def test_model_evaluator_batches_by_atom_count(tmp_path):
    from transformers_ace import TransformersACECalculator

    calc = TransformersACECalculator(str(_checkpoint(tmp_path)), device="cpu")
    evaluator = ModelEvaluator(calc, max_atoms_per_batch=10)
    sizes = [len(a) for a in _structures()]                 # 16, 4, 8, 4, 4
    plan = evaluator.plan(sizes)
    assert plan == [[0], [1], [2], [3, 4]]
    assert all(sum(sizes[i] for i in b) <= 10 or len(b) == 1 for b in plan)


@pytest.mark.parametrize("cap", [1, 12, 10**6])
def test_streaming_pool_equals_sequential_ase_bitwise(cap):
    """R4: the refilling pool (at most ``cap`` atoms in flight, a larger structure alone) returns every structure
    once, with ASE's own result, whatever the cap; results come back keyed by index."""
    from trace_data.relax import relax_stream

    reference = []
    for atoms in _structures():
        atoms.calc = EMT()
        opt = FIRE(FrechetCellFilter(atoms), logfile=None)
        converged = opt.run(fmax=0.05, steps=9)
        reference.append((atoms, opt.nsteps, bool(converged)))
    seen = {}
    rounds = []

    def evaluate(batch):
        rounds.append(sum(len(a) for a in batch))
        return _emt_evaluate(batch)

    for index, atoms, res in relax_stream(enumerate(_structures()), evaluate, max_atoms=cap, fmax=0.05, steps=9):
        assert index not in seen
        seen[index] = (atoms, res)
    assert sorted(seen) == list(range(len(reference)))
    for index, (ref_atoms, n, c) in enumerate(reference):
        atoms, res = seen[index]
        assert (res.nsteps, res.converged) == (n, c)
        assert np.array_equal(atoms.positions, ref_atoms.positions)
        assert np.array_equal(atoms.cell.array, ref_atoms.cell.array)
    largest = max(len(a) for a in _structures())
    assert max(rounds) <= max(cap, largest)
    if cap == 12:
        assert len(rounds) > 10          # the pool was refilled, not one lockstep batch
