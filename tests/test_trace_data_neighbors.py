"""The vesin neighbour backend must give ASE's edge set, so the model sees the same graph.

Pre-registered criteria (2026-12-03, branch mptrj-foundation-2026-12-03):
  N1  the multiset of (receiver i, sender j, integer image shift S) is identical to ASE's ``neighbor_list('ijS')`` for
      periodic cells (cubic, triclinic, a cell shorter than the cutoff, unwrapped positions) and open boundaries;
  N2  mixed periodicity falls back to ASE and returns ASE's edges in ASE's order;
  N3  the backend default is ASE: ``build_neighbor_tensors`` without a backend returns ASE's tensors bitwise;
  N4  a model's energy and forces on the two graphs are bitwise identical once the edges are put in one canonical
      order, and in each backend's own order differ no more than ASE's graph differs from permutations of itself;
  N5  an unknown backend name is refused.
"""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk, molecule
from ase.neighborlist import neighbor_list

from train import AtomisticDataset, build_neighbor_tensors

vesin = pytest.importorskip("vesin")

R_MAX = 6.0


def _edge_multiset(edge_index, edge_shift):
    """Sorted rows (i, j, Sx, Sy, Sz); edge_index rows are (sender j, receiver i)."""
    j = edge_index[0].numpy()
    i = edge_index[1].numpy()
    s = np.rint(edge_shift.numpy()).astype(np.int64)
    assert np.array_equal(s, edge_shift.numpy()), "shifts must be integers"
    rows = np.column_stack([i, j, s])
    return rows[np.lexsort(rows.T[::-1])]


def _structures():
    rng = np.random.default_rng(20261203)
    out = {}
    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    nacl.positions += rng.normal(0.0, 0.05, nacl.positions.shape)
    out["cubic"] = nacl
    tri = Atoms("SiO2", scaled_positions=rng.random((3, 3)),
                cell=[[4.9, 0.0, 0.0], [-2.1, 4.3, 0.0], [0.7, -1.2, 5.4]], pbc=True)
    out["triclinic"] = tri
    out["short_cell"] = bulk("Cu", "fcc", a=3.6)                 # primitive cell, lengths 2.55 Å < cutoff 6 Å
    unwrapped = bulk("MgO", "rocksalt", a=4.21, cubic=True)
    unwrapped.positions += np.array([7.3, -11.2, 4.4])           # outside the cell, as in some MPtrj frames
    out["unwrapped"] = unwrapped
    mol = molecule("CH3CH2OH")
    out["open"] = mol                                           # pbc all False, zero cell
    return out


@pytest.mark.parametrize("name", ["cubic", "triclinic", "short_cell", "unwrapped", "open"])
def test_vesin_edge_set_equals_ase(name):
    atoms = _structures()[name]
    ref = build_neighbor_tensors(atoms, R_MAX, torch.float64, backend="ase")
    got = build_neighbor_tensors(atoms, R_MAX, torch.float64, backend="vesin")
    assert got[0].dtype == torch.long and got[1].dtype == torch.float64
    assert got[0].shape[1] == ref[0].shape[1] > 0
    assert np.array_equal(_edge_multiset(*got), _edge_multiset(*ref))


def test_mixed_periodicity_falls_back_to_ase():
    slab = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    slab.pbc = (True, True, False)
    slab.cell[2, 2] += 10.0
    ref = build_neighbor_tensors(slab, R_MAX, torch.float64, backend="ase")
    got = build_neighbor_tensors(slab, R_MAX, torch.float64, backend="vesin")
    assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])


def test_default_backend_is_ase_bitwise():
    atoms = _structures()["triclinic"]
    i, j, S = neighbor_list("ijS", atoms, R_MAX)
    edge_index, edge_shift = build_neighbor_tensors(atoms, R_MAX, torch.float64)
    assert torch.equal(edge_index, torch.stack([torch.tensor(j), torch.tensor(i)]).long())
    assert torch.equal(edge_shift, torch.tensor(S, dtype=torch.float64))


def test_unknown_backend_refused():
    with pytest.raises(ValueError, match="neighbor_backend"):
        build_neighbor_tensors(_structures()["cubic"], R_MAX, torch.float64, backend="matscipy")


def _canonical(item):
    ei, es = item["edge_index"], item["edge_shift"]
    rows = np.column_stack([ei[1].numpy(), ei[0].numpy(), es.numpy()])
    order = torch.as_tensor(np.lexsort(rows.T[::-1]))
    return _reordered(item, order)


def _reordered(item, order):
    out = dict(item)
    out["edge_index"] = item["edge_index"][:, order]
    out["edge_shift"] = item["edge_shift"][order]
    return out


def test_model_energy_and_forces_agree_on_both_graphs():
    """N4, measured: the two graphs differ only in edge order.

    (a) In one canonical order the model's energy and forces are bitwise identical.
    (b) In each backend's own order the difference is no larger than ASE's own graph against random permutations of
        its edges (the model's sensitivity to summation order alone; measured 1e-13 to 1e-10 relative on these
        structures, 2026-12-03), with a factor 4 for the sampling of five permutations.
    """
    from ase.calculators.singlepoint import SinglePointCalculator
    from flashace.model import TransformersACE

    torch.manual_seed(0)
    model = TransformersACE(
        r_max=5.0, l_max=2, num_radial=6, hidden_dim=16, num_layers=2,
        correlation_order=3, correlation_channels=8, attention_num_heads=2, attention_dropout=0.0,
    ).double().eval()

    def run(item):
        energy, forces = model(item, training=False, compute_stress=False)[:2]
        return float(energy), forces.detach().numpy()

    rng = np.random.default_rng(7)
    tiny = np.finfo(np.float64).tiny
    for atoms in _structures().values():
        atoms = atoms.copy()
        atoms.calc = SinglePointCalculator(atoms, energy=0.0, forces=np.zeros((len(atoms), 3)))
        item_a = AtomisticDataset([atoms], 5.0, dtype=torch.float64)[0]
        item_v = AtomisticDataset([atoms], 5.0, dtype=torch.float64, neighbor_backend="vesin")[0]

        e_ca, f_ca = run(_canonical(item_a))
        e_cv, f_cv = run(_canonical(item_v))
        assert e_ca == e_cv and np.array_equal(f_ca, f_cv)

        e_a, f_a = run(item_a)
        e_v, f_v = run(item_v)
        spread_e, spread_f = 0.0, 0.0
        for _ in range(5):
            e_p, f_p = run(_reordered(item_a, torch.as_tensor(rng.permutation(item_a["edge_index"].shape[1]))))
            spread_e = max(spread_e, abs(e_p - e_a))
            spread_f = max(spread_f, float(np.max(np.abs(f_p - f_a))))
        eps = np.finfo(np.float64).eps
        assert abs(e_v - e_a) <= 4.0 * spread_e + 4.0 * eps * abs(e_a) + tiny
        assert np.max(np.abs(f_v - f_a)) <= 4.0 * spread_f + 4.0 * eps * float(np.max(np.abs(f_a))) + tiny
