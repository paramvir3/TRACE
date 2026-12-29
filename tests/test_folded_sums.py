"""Sums that do not depend on the bond are taken once per element or once per atom, not once per bond: same numbers.

The density: ``a_ij = sum_u x_u(Z_j) sum_k h_k(r_ij) M_k,uw Y(r_ij)``; the sum over u is the same for all neighbours of one
element.  The attention: ``sum_j alpha_ij V a_ij = V sum_j alpha_ij a_ij`` for a linear map V.  And the derivatives of the
energy with respect to positions and strain share all of the backward pass but its last step.
"""
import copy

import numpy as np
import pytest
import torch
from ase.build import bulk

import flashace.model as M
from flashace.directional import TransformersACEV5
from flashace.model import TransformersACE, TransformersACEV3, TransformersACEV4
from flashace.physics import ACEV2Descriptor, _element_blocks
from test_batched_graph import _item
from train import AtomisticDataset

collate = AtomisticDataset.collate_batched

SMALL = dict(r_max=4.5, l_max=2, num_radial=6, hidden_dim=16, num_layers=1, correlation_channels=8, correlation_order=4,
             radial_mlp_hidden=8, radial_mlp_layers=2, attention_num_heads=2, attention_ffn_hidden=24)
EXACT = 1e-12


def structures():
    """Three rattled crystals of up to five elements, periodic, each with its own cell."""
    items, rng = [], np.random.default_rng(3)
    for numbers in ([8, 26, 3, 8], [92, 8, 55, 26, 8, 8], [3, 3]):
        atoms = bulk("Cu", "fcc", a=4.1).repeat((1, 1, len(numbers)))
        atoms.numbers = numbers
        atoms.positions += rng.normal(0, 0.15, (len(numbers), 3))
        items.append(_item(atoms))
    return items


@pytest.fixture(autouse=True)
def double_precision():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def cluster(n=9, seed=0, species=(8, 26, 3, 8, 92)):
    """Atoms at random places with all bonds between them; the elements in no order, one of them only once."""
    g = torch.Generator().manual_seed(seed)
    pos = 5.0 * torch.rand(n, 3, generator=g)
    z = torch.tensor([species[k % len(species)] for k in range(n - 1)] + [55])
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j and (pos[i] - pos[j]).norm() < 4.5]
    return z, pos, torch.tensor(pairs).T


def close(a, b, tolerance=EXACT):
    return (a - b).abs().max() <= tolerance * b.abs().max()


@pytest.mark.parametrize("change", [{}, {"radial_mlp_layers": 1}, {"radial_mlp_layers": 3}, {"l_max": 0}, {"l_max": 3},
                                    {"hidden_dim": 10, "correlation_channels": 5}, {"radial_basis_type": "gaussian"}])
def test_the_density_is_that_of_the_tensor_product(change):
    torch.manual_seed(0)
    keys = ("r_max", "l_max", "num_radial", "hidden_dim", "correlation_order", "correlation_channels", "radial_mlp_hidden",
            "radial_mlp_layers")
    ace = ACEV2Descriptor(**{**{k: SMALL[k] for k in keys}, **change})
    z, pos, edges = cluster()
    x = torch.nn.Embedding(118, ace.hidden_dim)(z)
    vec = pos[edges[0]] - pos[edges[1]]
    per_bond = ace._density(x, edges, vec, vec.norm(dim=1))
    folded = ace._density(x, edges, vec, vec.norm(dim=1), species=z)
    assert len(per_bond) == len(folded) == 3 and per_bond[1].abs().max() > 0.01
    assert all(close(a, b) for a, b in zip(folded, per_bond))


@pytest.mark.parametrize("size, multiple", [(1, 1), (3, 1), (7, 4), (256, 1), (256, 16)])
def test_every_block_holds_bonds_of_one_element(size, multiple):
    z, _, edges = cluster(n=12)
    first, place, owner = _element_blocks(z, edges[0], size, multiple)
    assert sorted(z[first].tolist()) == sorted(set(z.tolist()))
    assert len(set(place.tolist())) == len(place)                                  # no place is taken twice
    assert torch.equal(z[first[owner[place // size]]], z[edges[0]])                # and each lies with its element
    bonds = torch.bincount(z[edges[0]])
    needed = int(sum((int(n) + size - 1) // size for n in bonds))
    assert len(owner) % multiple == 0 and needed <= len(owner) < needed + multiple


def test_the_blocks_do_not_change_the_result(monkeypatch):
    torch.manual_seed(0)
    model = TransformersACE(**SMALL)
    z, pos, edges = cluster(n=12)
    vec = pos[edges[0]] - pos[edges[1]]
    reference = model.ace._density(model.emb(z), edges, vec, vec.norm(dim=1))[1]
    for size, multiple in ((1, 1), (5, 3), (256, 16)):
        monkeypatch.setattr(ACEV2Descriptor, "block_size", size)
        monkeypatch.setattr(ACEV2Descriptor, "block_multiple", multiple)
        assert close(model.ace._density(model.emb(z), edges, vec, vec.norm(dim=1), species=z)[1], reference)


def test_atoms_without_bonds_and_no_bonds_at_all():
    torch.manual_seed(0)
    model = TransformersACE(**SMALL)
    z, pos, edges = cluster()
    lonely = edges[:, (edges[0] != 8) & (edges[1] != 8)]            # the caesium atom, the only one of its element
    for e in (lonely, edges[:, :0]):
        vec = pos[e[0]] - pos[e[1]]
        a, b = (model.ace._density(model.emb(z), e, vec, vec.norm(dim=1), species=s)[0] for s in (z, None))
        assert (a - b).abs().max() <= EXACT


@pytest.mark.parametrize("model_class, options", [
    (TransformersACE, {}), (TransformersACE, {"attention_mode": "none"}), (TransformersACEV5, {"attention_score": "bounded"}),
    (TransformersACEV5, {"attention_directional": True}), (TransformersACEV5, {"attention_density": "element"}),
    (TransformersACEV5, {"attention_density": "directional", "attention_mode": "none"})])
def test_a_training_step_gives_the_same_forces_and_gradients(model_class, options, monkeypatch):
    """Energy, forces, stress, and the gradient of a loss on all three, which differentiates the density twice."""
    torch.manual_seed(1)
    model = model_class(**SMALL, attention_layer_scale_init=1.0, **options)
    data = collate(structures())
    per_bond = copy.deepcopy(model)
    unfold(per_bond)
    results = []
    for m, derivatives in ((model, M._energy_derivatives), (per_bond, two_passes)):
        monkeypatch.setattr(M, "_energy_derivatives", derivatives)
        E, F, S, _ = m.forward_batched(data, training=True, compute_stress=True)
        ((E ** 2).sum() + (F ** 2).sum() + (S ** 2).sum()).backward()
        results.append([E, F, S] + [p.grad for p in m.parameters() if p.grad is not None])
    assert len(results[0]) == len(results[1]) > 10
    assert all(close(a, b, 1e-10) for a, b in zip(*results) if b.abs().max() > 1e-9)


def unfold(model):
    """The sums as they are written down: a weight for every bond and element channel, a value for every bond and head."""
    density = type(model.ace)._density
    model.ace._density = lambda *args, species=None: density(model.ace, *args)
    for layer in model.layers:
        layer._weighted_values = lambda alpha, bonds, receiver, n, layer=layer: sum(
            torch.zeros(n, layer.node_irreps.dim).index_add(0, receiver, alpha[:, h:h + 1] * V(bonds))
            for h, V in enumerate(layer.value_proj))


def two_passes(energy, positions, strain, training, keep_graph):
    """Forces and stress from a backward pass each."""
    options = dict(create_graph=training, retain_graph=True, allow_unused=True)
    first = torch.autograd.grad(energy, positions, **options)[0]
    return first, None if strain is None else torch.autograd.grad(energy, strain, **options)[0]


@pytest.mark.parametrize("model_class", [M.LegacyTransformersACE, TransformersACE, TransformersACEV3, TransformersACEV4,
                                         TransformersACEV5])
def test_one_backward_pass_gives_forces_and_stress(model_class, monkeypatch):
    torch.manual_seed(1)
    keys = ("r_max", "l_max", "num_radial", "hidden_dim", "num_layers", "attention_num_heads")
    model, passes, grad = model_class(**{k: SMALL[k] for k in keys}), [], torch.autograd.grad
    monkeypatch.setattr(torch.autograd, "grad", lambda *a, **k: (passes.append(1), grad(*a, **k))[1])
    item = structures()[0]
    E, F, S = model(item, training=False, compute_stress=True)[:3]
    assert len(passes) == 1 and F.abs().max() > 0 and S.abs().max() > 0
    assert torch.allclose(F, model(item, training=False, compute_stress=False)[1], rtol=0, atol=1e-13)
    if hasattr(model, "forward_batched"):
        passes.clear()
        E, F_, S_, _ = model.forward_batched(collate([item]), training=False, compute_stress=True)
        assert len(passes) == 1 and close(F_, F, 1e-10) and close(S_[0], S, 1e-10)


def kept_per_bond(model, data):
    """Numbers per bond that a training step keeps for its backward passes."""
    seen, total = set(), [0]

    def keep(t):
        if t.is_floating_point() and t.untyped_storage().data_ptr() not in seen:
            seen.add(t.untyped_storage().data_ptr())
            total[0] += t.numel()
        return t

    alive = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (alive.append(keep(t)), t)[1], lambda t: t):
        E, F, S, _ = model.forward_batched(data, training=True, compute_stress=True)
        (F ** 2).sum()
    return total[0] / data["edge_index"].shape[1]


def test_a_training_step_keeps_far_fewer_numbers_per_bond(monkeypatch):
    torch.manual_seed(1)
    model = TransformersACE(**{**SMALL, "hidden_dim": 64, "correlation_channels": 16, "attention_ffn_hidden": 128})
    data = collate(structures())
    per_bond = copy.deepcopy(model)
    unfold(per_bond)
    now = kept_per_bond(model, data)
    monkeypatch.setattr(M, "_energy_derivatives", two_passes)
    before = kept_per_bond(per_bond, data)
    assert before > 3 * 1792 and now < before / 5, (now, before)


def test_dropout_acts_on_the_weights_as_before():
    torch.manual_seed(1)
    model = TransformersACE(**SMALL, attention_layer_scale_init=1.0, attention_dropout=0.4).train()
    per_bond = copy.deepcopy(model)
    unfold(per_bond)
    data, out = collate(structures()), []
    for m in (model, per_bond):
        torch.manual_seed(5)
        out.append(m.forward_batched(data, training=True, compute_stress=False)[1])
    torch.manual_seed(6)
    other = model.forward_batched(data, training=True, compute_stress=False)[1]
    assert close(out[0], out[1], 1e-10) and not close(other, out[0], 1e-3)


def test_single_structure_and_batch_agree():
    torch.manual_seed(2)
    model = TransformersACE(**SMALL, attention_layer_scale_init=1.0).eval()
    items = structures()
    E, F, S, _ = model.forward_batched(collate(items), training=False, compute_stress=True)
    start = 0
    for k, item in enumerate(items):
        e, f, s, _ = model(item, training=False)
        n = len(item["z"])
        assert abs(float(e.detach() - E[k])) < 1e-10 and close(f, F[start:start + n], 1e-9)
        start += n
