"""Neighbours with states of their own in the looped transformer (docs/TRACE_V5.md, section 4.2, Eqs. (20) to (24)), in float64."""
import pytest
import torch
import torch.nn.functional as F

from flashace.physics import ACEV2Descriptor
from test_architecture_v5 import _cluster, _crystal, _float64, _model, _run  # noqa: F401
from test_looped_transformer import LOOP, _bounded, _feed_forward, _inputs, _join, _split

STATES = {**LOOP, "neighbor_states": 6}


def _invariants(ace, h, bonds, receiver):
    """``u_ij[h]`` and ``k_ij^0``, the scalars of the bond's side."""
    inv, degrees = ace.bond_invariants, len(ace.bond_invariants.degrees)
    state = inv.query(_join(_bounded(_split(ace.irreps_out, h)[:degrees], 1.0, inv.state_norm)))[receiver]
    key = inv.key(_join(_bounded(_split(ace.irreps_correlation, bonds)[:degrees], 1e-5, inv.bond_norm)))
    pairs = zip(_split(ace.irreps_correlation[:degrees], state), _split(ace.irreps_correlation[:degrees], key))
    return torch.cat([(q * k).sum(2) / q.shape[2] ** 0.5 for q, k in pairs], 1), key[:, :ace.irreps_correlation[0].mul]


def _unit(t):
    return t / torch.sqrt(1 + (t ** 2).mean(1, keepdim=True))


def _written_out(model, data):
    ace, inputs = model.ace, _inputs(model, data)
    plain, bonds, _ = ACEV2Descriptor._density(ace, *inputs)
    W, C, receiver = ace.order_mix[0], ace.contractions[0], inputs[1][1]
    U, V, E = ace.neighbor_net[0], ace.neighbor_net[2], ace.neighbor_start
    N, M = ace.density_score.weight.T, ace.neighbor_density_score.weight.T
    h = F.pad(ace.center_proj(inputs[0]), (0, ace.irreps_out_dim - ace.hidden_dim)) + W(plain)
    B, t, states, neighbors = plain, None, [h], []
    for _ in range(ace.block_passes):
        u, k0 = _invariants(ace, h, bonds, receiver)
        t = k0 @ E.weight.T if t is None else t                                                     # (20)
        t = t + F.silu(torch.cat([u, _unit(t)], 1) @ U.weight.T + U.bias) @ V.weight.T              # (21)
        weighted = (1 + torch.tanh(u @ N + _unit(t) @ M))[:, ace.channel] * bonds                   # (22)
        A = torch.stack([weighted[receiver == i].sum(0) for i in range(len(h))])
        B = A + C(_join(_bounded(_split(ace.irreps_correlation, B), 1.0)), A)
        h = _feed_forward(model.layers[0], h + W(B), ace.irreps_out)
        states.append(h)
        neighbors.append(t)
    return states, neighbors


@pytest.mark.parametrize("options", ({"transformer_passes": 1}, {"transformer_passes": 2}, {}, {"attention_density": "scalar"}))
def test_the_model_is_the_written_loop(options):
    model, data = _model(**{**STATES, **options}), _cluster()
    states, neighbors = _written_out(model, data)
    energy = model.readout(states[-1][:, :model.hidden_dim]).sum()
    assert abs(float(_run(model, data)[0] - energy)) < 1e-12 * max(1.0, abs(float(energy)))
    assert all((a - b).abs().max() > 1e-3 for a, b in zip(neighbors, neighbors[1:]))      # every pass changes the neighbours


@pytest.mark.parametrize("data", (_cluster, _crystal))
def test_without_its_score_the_model_is_the_looped_transformer(data):
    """The queued model is the case M = 0: the one difference between the two is what the neighbours carry."""
    states, loop = _model(**STATES), _model(**LOOP)
    names = dict(loop.named_parameters())
    with torch.no_grad():
        for name, p in states.named_parameters():
            if name in names:
                p.copy_(names[name])
    differences = [(a - b).abs().max() for a, b in zip(_run(states, data())[:2], _run(loop, data())[:2])]
    with torch.no_grad():
        states.ace.neighbor_density_score.weight.zero_()
    assert all(d > 1e-6 for d in differences)
    for a, b in zip(_run(states, data()), _run(loop, data())):
        assert a is b is None or torch.equal(a, b)
    new = {n for n, _ in states.named_parameters()} - set(names)
    assert new == {"ace.neighbor_net.0.weight", "ace.neighbor_net.0.bias", "ace.neighbor_net.2.weight",
                   "ace.neighbor_start.weight", "ace.neighbor_density_score.weight"}


def test_training_starts_from_the_looped_transformer():
    assert not _model(scores=None, **STATES).ace.neighbor_density_score.weight.any()


def test_a_running_sum_without_a_net_would_add_nothing():
    """Eq. (23): u is linear in the normalised state, so a sum over the passes is one attention with the summed state."""
    ace, data = _model(**STATES).ace, _cluster()
    _, bonds, _ = ACEV2Descriptor._density(ace, *_inputs(_model(**STATES), data))
    keys, receiver = ace.bond_invariants.keys(bonds), data["edge_index"][1]
    one, two = (torch.randn(len(data["z"]), ace.bond_invariants.query.irreps_in.dim) for _ in range(2))
    u = lambda x: torch.cat([b.reshape(-1, m, d).sum(2) / d ** 0.5 for b, (m, d) in zip(
        (ace.bond_invariants.query(x)[receiver] * keys).split(ace.bond_invariants.edge_widths, 1), ace.bond_invariants.degrees)], 1)
    assert (u(one) + u(two) - u(one + two)).abs().max() < 1e-12


def test_neighbors_that_carry_tensors_of_the_product_would_add_nothing():
    """Eq. (24): sum_j g_ij C(X_i, a_ij) = C(X_i, sum_j g_ij a_ij)."""
    model, data = _model(**STATES), _cluster()
    _, bonds, _ = ACEV2Descriptor._density(model.ace, *_inputs(model, data))
    receiver, X = data["edge_index"][1], torch.randn(len(data["z"]), bonds.shape[1])
    g, C, zero = torch.randn(len(bonds), 1), model.ace.contractions[0], torch.zeros(len(X), bonds.shape[1])
    left = zero.index_add(0, receiver, g * C(X[receiver], bonds))
    right = C(X, zero.index_add(0, receiver, g * bonds))
    assert (left - right).abs().max() < 1e-12 * right.abs().max()


def test_the_states_grow_at_most_linearly_with_the_passes():
    sizes = []
    for passes in (5, 10, 20, 40):
        model = _model(**{**STATES, "transformer_passes": passes})
        with torch.no_grad():
            for layer in (model.ace.neighbor_net[0], model.ace.neighbor_net[2], model.ace.neighbor_density_score):
                layer.weight.mul_(20)
        states, neighbors = _written_out(model, _cluster())
        sizes.append((float(states[-1].abs().max()), float(neighbors[-1].abs().max())))
        assert torch.isfinite(_run(model, _cluster())[1]).all()
    assert all(b < 2.2 * a for small, large in zip(sizes, sizes[1:]) for a, b in zip(small, large)), sizes


def test_a_neighbor_knows_the_others_through_the_centre_only_and_nothing_beyond_the_cutoff():
    """An atom's energy does not change when an atom outside its own cutoff moves, although both share neighbours."""
    model, line = _model(**STATES), torch.tensor([[0.0, 0, 0], [3.0, 0.4, 0], [6.1, 0, 0.3]])
    def energies(pos):
        pairs = [(j, i) for i in range(3) for j in range(3) if i != j and (pos[i] - pos[j]).norm() < model.r_max]
        data = {"z": torch.tensor([1, 8, 14]), "pos": pos, "edge_index": torch.tensor(pairs).T}
        return model.readout(_written_out(model, data)[0][-1][:, :model.hidden_dim])[:, 0]
    moved = line.clone()
    moved[2] += torch.tensor([0.05, 0.2, -0.1])
    assert (line[0] - line[2]).norm() > model.r_max and (line[1] - line[2]).norm() < model.r_max
    change = (energies(moved) - energies(line)).abs()
    assert change[0] < 1e-14 and change[1] > 1e-6 and change[2] > 1e-6


@pytest.mark.parametrize("options", ({"neighbor_states": -1}, {"neighbor_states": True}, {"neighbor_states": 6.0},
                                     {"transformer_passes": 0}))
def test_the_option_is_checked(options):
    with pytest.raises(ValueError, match="neighbor_states"):
        _model(**{**STATES, **options})


def test_an_isolated_atom_is_that_of_the_looped_transformer():
    outputs = []
    for options in (STATES, LOOP):
        model = _model(**options)
        with torch.no_grad():
            for i, p in enumerate(model.layers.parameters()):
                p.copy_(torch.randn(p.shape, generator=torch.Generator().manual_seed(i)))
        outputs.append(model.ace(model.emb(torch.tensor([8])), torch.zeros((2, 0), dtype=torch.long), torch.zeros(0, 3), torch.zeros(0)))
    assert torch.equal(*outputs)
