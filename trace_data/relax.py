"""Relax many structures at once: ASE's own optimisers, one batched model evaluation per round.

Matbench Discovery relaxes each WBM structure with FIRE on a ``FrechetCellFilter`` to fmax 0.05 eV/A in at most 500
steps.  One structure per model call leaves a GPU idle (a TRACE step is launch-bound below ~5,000 atoms per batch,
experiments/multi_gpu_a100_2026-11-29).  Here every structure keeps its own ASE filter and optimiser -- the
algorithm and its state are ASE's -- and each round evaluates all unfinished structures in one batched graph, hands
each its results through a ``SinglePointCalculator``, and takes one ``step()`` of each optimiser.  The loop is that of
``ase.optimize.Dynamics.irun``: forces, convergence test (largest per-row norm of the filter's forces below fmax),
step, until converged or ``steps`` steps taken.  With a per-structure evaluator it reproduces ``opt.run`` bitwise
(tests/test_trace_data_relax.py).
"""

from dataclasses import dataclass

import numpy as np
import torch
from ase.calculators.singlepoint import SinglePointCalculator

from trace_data.neighbors import _check_backend, fastest_backend


@dataclass
class RelaxResult:
    converged: bool
    nsteps: int
    energy: float
    error: str = None


def relax_stream(indexed_atoms, evaluate, max_atoms=4096, fmax=0.05, steps=500, optimizer=None, cell_filter=None,
                 optimizer_kwargs=None, filter_kwargs=None):
    """Relax structures from ``indexed_atoms`` (an iterable of ``(key, atoms)``) in a refilling pool.

    At most ``max_atoms`` atoms are in flight (a larger structure runs alone); each round evaluates the pool in one
    call of ``evaluate(list_of_atoms) -> [(energy, forces, stress_voigt) or Exception, ...]``, takes one step of each
    unfinished optimiser, and refills the pool from the iterable as structures finish, so the batch stays full to the
    end.  Yields ``(key, atoms, RelaxResult)`` as each structure finishes (converged, out of steps, or failed: an
    Exception or a non-finite energy from ``evaluate``).  Each structure's sequence of evaluations and steps is the one
    ``opt.run(fmax, steps)`` makes, whatever else is in the pool.
    """
    if optimizer is None:
        from ase.optimize import FIRE as optimizer
    if cell_filter is None:
        from ase.filters import FrechetCellFilter as cell_filter
    source = iter(indexed_atoms)
    pending = None
    pool = []

    def start(key, atoms):
        target = cell_filter(atoms, **(filter_kwargs or {})) if cell_filter else atoms
        opt = optimizer(target, logfile=None, **(optimizer_kwargs or {}))
        return {"key": key, "atoms": atoms, "target": target, "opt": opt, "nsteps": 0}

    while True:
        in_flight = sum(len(s["atoms"]) for s in pool)
        while True:
            if pending is None:
                pending = next(source, None)
                if pending is None:
                    break
            if pool and in_flight + len(pending[1]) > max_atoms:
                break
            pool.append(start(*pending))
            in_flight += len(pending[1])
            pending = None
        if not pool:
            return
        results = evaluate([s["atoms"] for s in pool])
        survivors = []
        for state, result in zip(pool, results):
            atoms = state["atoms"]
            if isinstance(result, Exception) or not np.isfinite(result[0]):
                error = repr(result) if isinstance(result, Exception) else "non-finite energy"
                yield state["key"], atoms, RelaxResult(False, state["nsteps"], float("nan"), error)
                continue
            e, f, s = result
            atoms.calc = SinglePointCalculator(atoms, energy=float(e), forces=np.asarray(f), stress=np.asarray(s))
            if np.linalg.norm(state["target"].get_forces(), axis=1).max() < fmax:
                yield state["key"], atoms, RelaxResult(True, state["nsteps"], float(e))
                continue
            if state["nsteps"] >= steps:
                yield state["key"], atoms, RelaxResult(False, state["nsteps"], float(e))
                continue
            state["opt"].step()
            state["opt"].nsteps += 1
            state["nsteps"] += 1
            survivors.append(state)
        pool = survivors


def relax_batched(atoms_list, evaluate, fmax=0.05, steps=500, optimizer=None, cell_filter=None,
                  optimizer_kwargs=None, filter_kwargs=None):
    """Relax ``atoms_list`` in place, all in one pool (lockstep).  Returns one :class:`RelaxResult` per structure."""
    out = [None] * len(atoms_list)
    for key, _atoms, result in relax_stream(enumerate(atoms_list), evaluate, float("inf"), fmax, steps, optimizer,
                                            cell_filter, optimizer_kwargs, filter_kwargs):
        out[key] = result
    return out


class ModelEvaluator:
    """Batched energies, forces and stress of a ``TransformersACECalculator``'s model (no electrostatics).

    The energy is assembled as the calculator does: the model's energy plus the per-species references (or the
    per-atom shift).  Neighbour lists come from vesin (``trace_data.neighbors``; ASE's edge set, another order), or from ASE
    where vesin is not installed, unless ``neighbor_backend`` names one.
    The stress of a structure without three lattice vectors is NaN: it has no volume.
    """

    def __init__(self, calc, max_atoms_per_batch=4096, neighbor_backend=None):
        if calc.electrostatics is not None:
            raise ValueError("ModelEvaluator does not handle electrostatic checkpoints; use the calculator")
        self.calc = calc
        self.max_atoms = int(max_atoms_per_batch)
        self.backend = fastest_backend() if neighbor_backend is None else neighbor_backend
        _check_backend(self.backend)

    def plan(self, sizes):
        batches, current, total = [], [], 0
        for k, n in enumerate(sizes):
            if current and total + n > self.max_atoms:
                batches.append(current)
                current, total = [], 0
            current.append(k)
            total += n
        if current:
            batches.append(current)
        return batches

    def _items(self, atoms_list):
        from train import build_neighbor_tensors

        calc = self.calc
        items = []
        for atoms in atoms_list:
            edge_index, edge_shift = build_neighbor_tensors(atoms, calc.r_max, calc.dtype, self.backend)
            items.append({
                "z": torch.tensor(atoms.numbers, dtype=torch.long),
                "pos": torch.tensor(atoms.positions, dtype=calc.dtype),
                "cell": torch.tensor(atoms.cell.array, dtype=calc.dtype),
                "volume": torch.tensor(atoms.get_volume() if atoms.cell.rank == 3 else 1.0, dtype=calc.dtype),
                "edge_index": edge_index, "edge_shift": edge_shift,
            })
        return items

    def __call__(self, atoms_list):
        """``[(energy, forces, stress_voigt) or Exception, ...]``.  A batch whose evaluation raises (an out-of-memory
        error, a species without a reference energy) is re-evaluated structure by structure, so only the structure
        that fails gets its exception."""
        out = [None] * len(atoms_list)
        for batch in self.plan([len(a) for a in atoms_list]):
            try:
                results = self._evaluate([atoms_list[k] for k in batch])
            except Exception:                                   # noqa: BLE001 -- isolated below
                if self.calc.device != "cpu" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                results = []
                for k in batch:
                    try:
                        results.append(self._evaluate([atoms_list[k]])[0])
                    except Exception as error:                  # noqa: BLE001 -- recorded per structure
                        results.append(error)
            for k, result in zip(batch, results):
                out[k] = result
        return out

    def _evaluate(self, atoms_list):
        calc = self.calc
        out = []
        references = [calc.reference_energy(atoms.numbers) for atoms in atoms_list]
        items = self._items(atoms_list)
        z, pos, cells, vols, owner, e_idx, e_shift = [], [], [], [], [], [], []
        offset = 0
        for b, it in enumerate(items):
            n = int(it["z"].shape[0])
            z.append(it["z"]); pos.append(it["pos"]); cells.append(it["cell"]); vols.append(it["volume"])
            owner.append(torch.full((n,), b, dtype=torch.long))
            e_idx.append(it["edge_index"] + offset); e_shift.append(it["edge_shift"])
            offset += n
        dev = calc.device
        data = {
            "z": torch.cat(z).to(dev), "pos": torch.cat(pos).to(dev), "cell": torch.stack(cells).to(dev),
            "volume": torch.stack(vols).to(dev), "batch": torch.cat(owner).to(dev), "n_structures": len(items),
            "edge_index": torch.cat(e_idx, dim=1).to(dev), "edge_shift": torch.cat(e_shift).to(dev),
            "n_atoms": torch.tensor([int(it["z"].shape[0]) for it in items], dtype=torch.long).to(dev),
        }
        E, F, S, _ = calc.model.forward_batched(data, training=False, compute_stress=True)
        E, F, S = E.detach(), F.detach(), S.detach()
        starts = np.cumsum([0] + [int(it["z"].shape[0]) for it in items])
        for b in range(len(items)):
            energy = float(E[b]) + references[b]
            forces = F[starts[b]:starts[b + 1]].cpu().numpy()
            m = S[b].cpu().numpy()
            stress = np.array([m[0, 0], m[1, 1], m[2, 2], m[1, 2], m[0, 2], m[0, 1]])
            if atoms_list[b].cell.rank < 3:                     # no volume, so no stress
                stress = np.full(6, np.nan)
            out.append((energy, forces, stress))
        return out
