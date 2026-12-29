"""TRACE v5, attention that sees direction: the statements of docs/TRACE_V5.md, checked in float64."""
import copy
import math

import numpy as np
import pytest
import torch
from ase.build import bulk
from ase.neighborlist import neighbor_list
from e3nn import o3

import flashace.directional
import flashace.model
from flashace.directional import TransformersACEV5
from flashace.model import TransformersACE
from flashace.physics import ACEV2Descriptor
from test_attention_information import _environment

R_MAX = 4.0
#: Direction in the attention weights, in the density, in both.
SETTINGS = [{"attention_directional": True}, {"attention_density": "directional", "attention_mode": "none"},
            {"attention_density": "directional", "attention_directional": True}]
IDS = ["weights", "density", "both"]
#: The bounded score of Eq. (10), without and with direction.
BOUNDED = [{"attention_score": "bounded"}, {"attention_score": "bounded", "attention_directional": True}]
BOUNDED_IDS = ["bounded", "bounded+direction"]
#: Coefficients that depend on the element of the centre, Eq. (13): alone, and with weights inside the density.
ELEMENT = [{"element_coefficients": True, "attention_mode": "none"},
           {"element_coefficients": True, "attention_density": "directional"}]
ELEMENT_IDS = ["elements", "elements+density"]
#: Attention, ACE product and feed-forward net repeated with the same parameters, section 4.1.
LOOPED = [{"transformer_passes": 3, "attention_density": "directional", "attention_mode": "none", "num_layers": 1}]
LOOPED.append({**LOOPED[0], "neighbor_states": 6})
LOOPED_IDS = ["looped", "neighbors"]
#: Every physical statement is checked for these, and for v2 itself with l_max = 3.
each_setting = pytest.mark.parametrize("options", SETTINGS + BOUNDED + ELEMENT + LOOPED + [{"l_max": 3}],
                                       ids=IDS + BOUNDED_IDS + ELEMENT_IDS + LOOPED_IDS + ["lmax3"])
LEGENDRE = {1: lambda x: x, 2: lambda x: (3 * x**2 - 1) / 2, 3: lambda x: (5 * x**3 - 3 * x) / 2}


def _softmax64(logits, index, cutoff, num_nodes):
    """The attention weights of Eq. (4), as written there."""
    weight = cutoff[:, None] * torch.exp(logits)
    total = logits.new_zeros(num_nodes, logits.shape[1]).index_add(0, index, weight)
    return weight / (1.0 + total[index])


@pytest.fixture(autouse=True)
def _float64():
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(before)


def _model(cls=TransformersACEV5, seed=0, scores=1.0, **options):
    """A small model; ``scores`` is the size of the random score matrices M, N, and 0.1 of it that of the element factors
    (None: their zero start is kept)."""
    torch.manual_seed(seed)
    settings = dict(r_max=R_MAX, l_max=2, num_radial=6, hidden_dim=16, num_layers=2, correlation_order=4,
                    correlation_channels=8, attention_num_heads=2, attention_layer_scale_init=0.7)
    model = cls(**{**settings, **options}).eval()
    for name, parameter in model.named_parameters():
        if scores is not None and name.endswith(("direction_score.weight", "density_score.weight")):
            torch.nn.init.normal_(parameter, std=scores)
        if scores is not None and "element_scale" in name:
            torch.nn.init.normal_(parameter, std=0.1 * scores)
    return model


def _cluster(n=9, seed=0):
    """Random open cluster, every pair an edge: the edge list does not depend on the positions."""
    rng, positions = np.random.default_rng(seed), []
    while len(positions) < n:
        trial = rng.uniform(0, 4.6, 3)
        if all(np.linalg.norm(trial - p) > 1.5 for p in positions):
            positions.append(trial)
    pairs = [(j, i) for i in range(n) for j in range(n) if i != j]
    return {"z": torch.tensor(rng.choice([1, 8, 14, 78], n)), "pos": torch.tensor(np.array(positions)),
            "edge_index": torch.tensor(pairs).T}


def _crystal(seed=0, rattle=0.12):
    """Periodic MgO, sheared and rattled (or perfect, with rattle=0)."""
    atoms = bulk("MgO", "rocksalt", a=4.2) * (2, 1, 1)
    if rattle:
        atoms.set_cell(atoms.cell.array @ (np.eye(3) + 0.03 * np.random.default_rng(seed).normal(size=(3, 3))),
                       scale_atoms=True)
        atoms.rattle(rattle, seed=seed)
    i, j, shift = neighbor_list("ijS", atoms, R_MAX + 0.2)  # bonds beyond the cutoff contribute zero
    return {"z": torch.tensor(atoms.numbers), "pos": torch.tensor(atoms.positions),
            "cell": torch.tensor(atoms.cell.array), "volume": torch.tensor(atoms.get_volume()),
            "edge_index": torch.tensor(np.stack([j, i])), "edge_shift": torch.tensor(shift, dtype=torch.float64)}


def _run(model, data, **kwargs):
    """Energy, forces and stress."""
    out = model({k: v.clone() for k, v in data.items()}, compute_stress="cell" in data, **kwargs)
    return [value.detach() for value in out[:3]]


def _same(a, b):
    """Equal up to the last bits: one v2 object evaluated twice on one thread already differs there now and then."""
    return float((a - b).abs().max()) <= 1e-14 * float(a.abs().max())


def _atomic_energies(model, data):
    """E_i of every atom, by the steps of ``forward``."""
    edge_index = data["edge_index"]
    vec = data["pos"][edge_index[0]] - data["pos"][edge_index[1]]
    length = vec.norm(dim=1)
    h, edge_features, cutoff = model.ace(model.emb(data["z"]), edge_index, vec, length, return_edge_features=True)
    for layer in model.layers:
        h = layer(h, edge_features, edge_index[1], length, cutoff)
    return model.readout(h[:, :model.hidden_dim]).squeeze(-1).detach()


# ---- v5 and v2 -----------------------------------------------------------------------------------------------------
def test_without_options_v5_is_v2():
    v2, v5 = _model(TransformersACE), _model()
    assert (v2.architecture_version, v5.architecture_version) == (2, 5)
    assert list(v2.state_dict()) == list(v5.state_dict())
    for data in (_crystal(), _cluster()):
        for expected, produced in zip(_run(v2, data), _run(v5, data)):
            assert _same(expected, produced)


@pytest.mark.parametrize("options", SETTINGS + ELEMENT + [{"attention_density": "element"}, {"attention_density": "scalar"}])
def test_options_start_from_v2(options):
    """The score matrices start at zero, so the first energy, forces and stress are v2's."""
    v2 = _model(TransformersACE, attention_mode=options.get("attention_mode", "full"))
    v5 = _model(scores=None, **options)
    for data in (_crystal(), _cluster()):
        for expected, produced in zip(_run(v2, data), _run(v5, data)):
            assert _same(expected, produced)
    # and the option does something as soon as they are not zero
    changed = _run(_model(**options), _crystal())
    assert (changed[1] - _run(v2, _crystal())[1]).abs().max() > 1e-3


def test_the_options_do_not_move_the_random_stream():
    """Same seed: v2's weights, and the numbers drawn after the model (data order, dropout), stay what they were."""
    drawn, weights = [], []
    for cls, options in ((TransformersACE, {}), (TransformersACEV5, {}),
                         (TransformersACEV5, {**SETTINGS[2], "element_coefficients": True})):
        torch.manual_seed(3)
        weights.append(cls(r_max=R_MAX, l_max=2, num_radial=6, hidden_dim=16, num_layers=2, **options).state_dict())
        drawn.append(torch.rand(4))
    assert torch.equal(drawn[0], drawn[1]) and torch.equal(drawn[0], drawn[2])
    assert all(torch.equal(weights[0][name], weights[2][name]) for name in weights[0])
    assert len(weights[2]) > len(weights[0])


# ---- the equations -------------------------------------------------------------------------------------------------
def _matrix(linear, l):
    """The channel matrix of an equivariant linear map at degree l, read off its action on the m = 0 components."""
    def start(irreps):
        return next(s.start for s, (_, ir) in zip(irreps.slices(), irreps) if ir.l == l)

    def width(irreps):
        return next(mul for mul, ir in irreps if ir.l == l)

    rows = torch.zeros(width(linear.irreps_in), linear.irreps_in.dim)
    for channel, row in enumerate(rows):
        row[start(linear.irreps_in) + channel * (2 * l + 1)] = 1.0
    first = start(linear.irreps_out)
    return linear(rows)[:, first:first + width(linear.irreps_out) * (2 * l + 1):2 * l + 1].detach().numpy()


def _radial_functions(model, z, r, l):
    """R_cl(r, Z) of Eq. (2): the edge density of a neighbour on e3nn's polar axis (y), where only m = 0 survives."""
    density = model.ace._density(model.emb(torch.tensor([1, z])), torch.tensor([[1], [0]]),
                                 torch.tensor([[0.0, r, 0.0]]), torch.tensor([r]))[1][0]
    irreps = model.ace.irreps_correlation
    block = density[next(s for s, (_, ir) in zip(irreps.slices(), irreps) if ir.l == l)]
    return block[l::2 * l + 1].detach().numpy() / math.sqrt(2 * l + 1)


def _explicit_invariants(model, invariants, data, degrees):
    """Eqs. (6) and (9) for a state C(Z_i) + W_1 A_i, linear in the density: loops over pairs of bonds with P_1, P_2,
    P_3 of the angle between them. No spherical harmonic enters."""
    W, C = model.ace.order_mix[0], model.ace.center_proj(model.emb(data["z"])).detach().numpy()
    x, z, columns = data["pos"].numpy(), data["z"].tolist(), []
    unit = lambda i, j: (x[j] - x[i]) / np.linalg.norm(x[j] - x[i])
    for l in degrees:
        query, key, w = _matrix(invariants.query, l), _matrix(invariants.key, l), _matrix(W, l)
        bond = {(i, j): _radial_functions(model, z[j], np.linalg.norm(x[j] - x[i]), l)
                for i in range(len(x)) for j in range(len(x)) if i != j}
        rows = []
        for j, i in data["edge_index"].T.tolist():
            others = [k for k in range(len(x)) if k != i]
            if l == 0:
                norm = lambda layer, v: layer.weight.detach().numpy() * (v - v.mean()) / np.sqrt(v.var() + 1e-5) \
                    + layer.bias.detach().numpy()
                state = C[i] + sum(bond[i, k] for k in others) @ w
                rows.append((norm(invariants.state_norm, state) @ query) * (norm(invariants.bond_norm, bond[i, j]) @ key))
                continue
            state = {k: bond[i, k] @ w for k in others}
            mean_square = sum(state[k] @ state[m] * LEGENDRE[l](unit(i, k) @ unit(i, m))
                              for k in others for m in others) / w.shape[1]
            total = sum((state[k] @ query) * LEGENDRE[l](unit(i, j) @ unit(i, k)) for k in others)
            kappa = bond[i, j] @ key / math.sqrt(1e-5 + np.mean(bond[i, j] ** 2))
            rows.append(math.sqrt(2 * l + 1) * kappa * total / math.sqrt(1 + mean_square))
        columns.append(np.array(rows))
    return np.concatenate(columns, axis=1)


def _bonds(model, data):
    """v2's density and bond tensors (2), and the bond vectors."""
    vec = data["pos"][data["edge_index"][0]] - data["pos"][data["edge_index"][1]]
    density, bonds, _ = ACEV2Descriptor._density(model.ace, model.emb(data["z"]), data["edge_index"], vec, vec.norm(dim=1))
    return density, bonds, vec


def test_bond_invariants_are_the_explicit_angular_sum():
    model, data = _model(l_max=3, num_layers=1, attention_directional=True), _cluster()
    density, bonds, _ = _bonds(model, data)
    invariants = model.layers[0].bond_invariants
    produced = invariants(model.ace.order_mix[0](density), bonds, data["edge_index"][1]).detach().numpy()
    expected = _explicit_invariants(model, invariants, data, (1, 2, 3))
    assert np.abs(expected).max() > 1e-2 and produced.shape == expected.shape
    np.testing.assert_allclose(produced, expected, rtol=0, atol=1e-12 * np.abs(expected).max())


@pytest.mark.parametrize("level, degrees", (("scalar", (0,)), ("directional", (0, 1, 2, 3))))
def test_the_density_is_equations_8_and_9(level, degrees):
    model, data = _model(l_max=3, attention_density=level), _cluster()
    _, bonds, vec = _bonds(model, data)
    produced, passed_on, _ = model.ace._density(model.emb(data["z"]), data["edge_index"], vec, vec.norm(dim=1))
    u = _explicit_invariants(model, model.ace.bond_invariants, data, degrees)
    weight = 1 + np.tanh(u @ model.ace.density_score.weight.detach().numpy().T)
    assert weight.min() < 0.7 and weight.max() > 1.3
    widths = [ir.dim for mul, ir in model.ace.irreps_correlation for _ in range(mul)]
    expected = np.zeros(produced.shape)
    np.add.at(expected, data["edge_index"][1].numpy(), np.repeat(weight, widths, axis=1) * bonds.detach().numpy())
    np.testing.assert_allclose(produced.detach().numpy(), expected, rtol=0, atol=1e-12 * np.abs(expected).max())
    assert _same(bonds, passed_on)  # the attention block still receives the a_ij of Eq. (2)


def test_direction_in_the_density_is_an_ace_term_of_higher_degree():
    """sum_j u_ij a_ij, the new part of the density for small g, is the product of the state with densities of degree
    L <= l + l' <= 2 l_max: checked with Gaunt coefficients from an exact quadrature over the sphere."""
    model, data = _model(attention_density="directional"), _cluster()
    density, bonds, vec = _bonds(model, data)
    receiver, l_max = data["edge_index"][1], 2
    nodes, weights = np.polynomial.legendre.leggauss(8)
    phi = 2 * math.pi * np.arange(16) / 16
    ring = np.sqrt(1 - nodes[:, None] ** 2)
    sphere = np.stack([ring * np.cos(phi), ring * np.sin(phi), np.repeat(nodes[:, None], 16, 1)], -1).reshape(-1, 3)
    weights = torch.tensor(np.repeat(weights, 16) / 32)  # integrates to 1, exact up to degree 15
    Y = lambda l, r: o3.spherical_harmonics(l, torch.as_tensor(r), normalize=True, normalization="component")

    state = model.ace.order_mix[0](density)
    state = flashace.directional._normalised(state[:, 16:], [8 * 3, 4 * 5], 1.0)
    query = model.ace.bond_invariants.query(torch.cat((torch.zeros(len(state), 16), state), dim=1))
    bond = flashace.directional._normalised(bonds[:, 8:], [4 * 3, 2 * 5], 1e-5)
    key = model.ace.bond_invariants.key(torch.cat((torch.zeros(len(bond), 8), bond), dim=1))
    start, channels = {0: 0, 1: 8, 2: 8 + 12}, {0: 8, 1: 4, 2: 2}
    beyond = 0.0
    for lp in (1, 2):
        for l in (0, 1, 2):
            tensor = lambda t, degree, c: t[:, start[degree] + c * (2 * degree + 1):start[degree] + (c + 1) * (2 * degree + 1)]
            q, k, a = tensor(query, lp, 1), tensor(key, lp, 1), tensor(bonds, l, channels[l] - 1)
            u = (q[receiver] * k).sum(1) / math.sqrt(2 * lp + 1)
            direct = torch.zeros(len(state), 2 * l + 1).index_add(0, receiver, u[:, None] * a)
            radial = (k * Y(lp, vec)).sum(1) / (2 * lp + 1) * (a * Y(l, vec)).sum(1) / (2 * l + 1)  # kappa R
            by_degree = []
            for L in range(abs(l - lp), l + lp + 1):
                gaunt = torch.einsum("s,sa,sb,sc->abc", weights, Y(lp, sphere), Y(l, sphere), Y(L, sphere))
                higher = torch.zeros(len(state), 2 * L + 1).index_add(0, receiver, radial[:, None] * Y(L, vec))
                by_degree.append(torch.einsum("abc,na,nc->nb", gaunt, q, higher) / math.sqrt(2 * lp + 1))
                if L > l_max:
                    beyond = max(beyond, float(by_degree[-1].abs().max() / direct.abs().max()))
            assert (sum(by_degree) - direct).abs().max() < 1e-12 * direct.abs().max()
    assert beyond > 0.1  # and the degrees beyond l_max matter


@pytest.mark.parametrize("options", ELEMENT, ids=ELEMENT_IDS)
def test_the_state_is_equation_13(options):
    """h_i = C(Z_i) + sum_nu W_nu ((1 + G_nu(Z_i)) B_i^nu), atom by atom and channel by channel."""
    model, data = _model(l_max=3, **options), _cluster()
    ace, x = model.ace, model.emb(data["z"])
    vec = data["pos"][data["edge_index"][0]] - data["pos"][data["edge_index"][1]]
    density, _, _ = ace._density(x, data["edge_index"], vec, vec.norm(dim=1))
    produced = ace(x, data["edge_index"], vec, vec.norm(dim=1)).detach().numpy()
    products, slices = [density], ace.irreps_correlation.slices()
    for contraction in ace.contractions:
        products.append(contraction(products[-1], density))
    assert len(products) == len(ace.element_scale) == 3
    expected = np.zeros(produced.shape)
    for i in range(len(x)):
        expected[i, :16] = (ace.center_proj.weight @ x[i]).detach().numpy()
        for nu, B in enumerate(products):
            factor = 1 + (ace.element_scale[nu].weight @ x[i]).detach().numpy()              # one per channel
            assert len(factor) == 8 + 4 + 2 + 2 and np.abs(factor - 1).max() > 0.05
            scaled, channel = B[i].detach().numpy().copy(), 0
            for block, (mul, ir) in zip(slices, ace.irreps_correlation):
                for c in range(mul):
                    scaled[block.start + c * ir.dim:block.start + (c + 1) * ir.dim] *= factor[channel]
                    channel += 1
            expected[i] += ace.order_mix[nu](torch.tensor(scaled)[None])[0].detach().numpy()
    np.testing.assert_allclose(produced, expected, rtol=0, atol=1e-12 * np.abs(expected).max())


def test_without_element_coefficients_a_mixed_dimer_is_the_mean_of_the_pure_ones():
    """v2's state is C(Z_i) plus a function of the neighbours alone.  So anything linear in the state, summed over the
    atoms, gives the dimer AB at every distance exactly the mean of AA and BB: NaCl the mean of Na2 and Cl2.  Only the
    nets behind the state can tell them apart.  With a coefficient that knows the centre the state itself does."""
    def curve(model, a, b):
        """A random linear function of the scalars, summed over the two atoms, at three distances."""
        torch.manual_seed(5)
        read, values = torch.randn(16), []
        for r in (1.7, 2.4, 3.3):
            vec, edges = torch.tensor([[0.0, 0.6 * r, 0.8 * r], [0.0, -0.6 * r, -0.8 * r]]), torch.tensor([[1, 0], [0, 1]])
            h = model.ace(model.emb(torch.tensor([a, b])), edges, vec, vec.norm(dim=1))
            values.append(float((h[:, :16] @ read).sum()))
        return np.array(values)

    for options, additive in (({}, True), ({"attention_density": "element"}, False), (ELEMENT[0], False)):
        model = _model(**options)
        mixed, mean = curve(model, 11, 17), (curve(model, 11, 11) + curve(model, 17, 17)) / 2
        excess, size = np.abs(mixed - mean).max(), np.ptp(mean)
        assert size > 0.1 and (excess < 1e-12 * size if additive else excess > 1e-2 * size), options


def test_the_softmax_is_equation_4():
    torch.manual_seed(1)
    index, logits, cutoff = torch.randint(0, 5, (40,)), 4 * torch.randn(40, 2), torch.rand(40)
    produced = flashace.model._segment_cutoff_softmax(logits, index, cutoff, 6)
    assert (produced - _softmax64(logits, index, cutoff, 6)).abs().max() < 1e-14


def test_the_weights_are_equations_4_and_7():
    """The weights a block uses, against the logit written out term by term, at a temperature other than 1."""
    model, data, seen = _model(attention_directional=True), _cluster(), []
    for block in model.layers:
        block.dropout.register_forward_hook(lambda _, inputs, __: seen.append(inputs[0].detach()))
    states = []
    for block in model.layers:
        block.register_forward_pre_hook(lambda _, inputs: states.append([v.detach() for v in inputs]))
    _run(model, data, temperature_scale=1.3)
    assert len(seen) == len(states) == 2
    for block, (x, a, receiver, r, cutoff), alpha in zip(model.layers, states, seen):
        scalars, n_edge = block.node_norm(x)[:, :16], block.edge_scalar_dim
        q = (scalars @ block.q_proj.weight.T).reshape(-1, 2, block.key_dim)
        k = (block.edge_scalar_norm(a[:, :n_edge]) @ block.k_proj.weight.T).reshape(-1, 2, block.key_dim)
        u, M = block.bond_invariants(x, a, receiver), block.direction_score.weight
        s = torch.stack([(q[receiver, n] * k[:, n]).sum(1) / math.sqrt(block.key_dim)
                         + block.radial_bias(block.radial_basis(r))[:, n]
                         - torch.log1p(torch.exp(block.distance_log_scale[n])) * r
                         + u @ M[n] for n in range(2)], dim=1)
        assert (u @ M.T).abs().max() > 0.05
        assert (alpha - _softmax64(s / 1.3, receiver, cutoff, len(x))).abs().max() < 1e-13


def _attention_inputs(model, data, **kwargs):
    """What every attention block gets, ``(x, a, receiver, r, f_c)``, and the weights it computes."""
    states, weights = [], []
    hooks = [block.register_forward_pre_hook(lambda _, inputs: states.append([v.detach() for v in inputs[:5]]))
             for block in model.layers]
    hooks += [block.dropout.register_forward_hook(lambda _, inputs, __: weights.append(inputs[0].detach()))
              for block in model.layers]
    _run(model, data, **kwargs)
    for hook in hooks:
        hook.remove()
    assert len(states) == len(weights) == len(model.layers)
    return states, weights


def _radial_part(block, r):
    """b_n(r) - b_n(r_c) - softplus(lambda_n) r of Eq. (10)."""
    at = lambda distance: block.radial_bias(block.radial_basis(distance))
    return (at(r) - at(torch.tensor([R_MAX])) - torch.log1p(torch.exp(block.distance_log_scale)) * r[:, None]).detach()


@pytest.mark.parametrize("options", BOUNDED, ids=BOUNDED_IDS)
def test_the_weights_are_equations_4_and_10(options):
    """The weights a block uses, against Eq. (10) in loops over bonds, heads and degrees, at a temperature other than 1."""
    model, data = _model(num_layers=1, **options), _cluster()
    if options.get("attention_directional"):
        model.layers[0].bounded_score.degree_share.data.copy_(torch.tensor([[0.3, -0.4, 0.9], [1.1, 0.2, -0.6]]))
    states, weights = _attention_inputs(model, data, temperature_scale=1.3)
    block, (x, a, receiver, r, cutoff), alpha = model.layers[0], states[0], weights[0]
    score, degrees = block.bounded_score, 3 if options.get("attention_directional") else 1
    size = lambda v, constant: np.sqrt(constant + np.sum(v ** 2))
    q0, k0 = (m.weight.detach().numpy().reshape(2, block.key_dim, -1) for m in (block.q_proj, block.k_proj))
    scalars = block.node_norm(x)[:, :16].detach().numpy()
    bond_scalars = block.edge_scalar_norm(a[:, :block.edge_scalar_dim]).detach().numpy()

    def blocks(row, irreps):
        """The channels x components of every degree of one tensor."""
        return [row[s].reshape(mul, ir.dim) for s, (mul, ir) in zip(o3.Irreps(irreps).slices(), o3.Irreps(irreps))]

    share = np.ones((2, 1)) if score.degree_share is None else np.exp(score.degree_share.detach().numpy())
    share /= share.sum(axis=1, keepdims=True)
    s = _radial_part(block, r).numpy()
    for e, i in enumerate(receiver.tolist()):
        for n in range(2):
            q, k = q0[n] @ scalars[i], k0[n] @ bond_scalars[e]
            total = share[n, 0] * (q @ k) / size(q, 1e-5 * np.sum(q0[n] ** 2)) / size(k, 1e-5 * np.sum(k0[n] ** 2))
            for l in range(1, degrees):
                Q, K, m = score.query[l - 1][n].detach().numpy(), score.key[l - 1][n].detach().numpy(), 2 * l + 1
                h, b = blocks(x[i].numpy(), block.node_irreps)[l], blocks(a[e].numpy(), block.edge_irreps)[l]
                q, k = Q @ h, K @ b
                total += share[n, l] * np.sum(q * k) / size(q, m * np.sum(Q ** 2)) / size(k, 1e-5 * m * np.sum(K ** 2))
            s[e, n] += 4.0 * total
    assert (alpha - _softmax64(torch.tensor(s) / 1.3, receiver, cutoff, len(x))).abs().max() < 1e-13


@pytest.mark.parametrize("options", BOUNDED, ids=BOUNDED_IDS)
def test_the_bounded_score_does_not_depend_on_the_size_of_its_matrices(options):
    """Muon keeps growing the query and key matrices.  Here that changes nothing, and no weights give |score| > 4."""
    model, data = _model(**options), _crystal()
    before = _run(model, data)
    with torch.no_grad():
        for block in model.layers:
            for number, matrix in enumerate((block.q_proj.weight, block.k_proj.weight, *block.bounded_score.query,
                                             *block.bounded_score.key)):
                matrix.mul_(1000.0 * (1 + number))
    for old, new in zip(before, _run(model, data)):
        assert (new - old).abs().max() < 1e-11 * old.abs().max()
    states, _ = _attention_inputs(model, data)
    for block, (x, a, receiver, r, _) in zip(model.layers, states):
        content = block.logits(x, a, receiver, r).detach() - _radial_part(block, r)
        assert 0.05 < content.abs().max() < 4.0
    # aligned on purpose: one bond, and a key matrix whose image is the query
    x, a, receiver, r, _ = states[0]
    block = model.layers[0]
    with torch.no_grad():
        q = block.q_proj(block.node_norm(x)[:1, :16])[0]
        k = block.edge_scalar_norm(a[:1, :block.edge_scalar_dim])[0]
        block.k_proj.weight.copy_(1e4 * torch.outer(q, k))
        if block.bounded_score.degree_share is not None:
            block.bounded_score.degree_share[:, 0] = 30.0
    content = (block.logits(x, a, receiver, r).detach() - _radial_part(block, r))[(receiver == 0).nonzero()[0]]
    assert receiver[0] == 0 and (content - 4.0).abs().max() < 1e-3


@pytest.mark.parametrize("options", BOUNDED, ids=BOUNDED_IDS)
def test_at_the_cutoff_no_weights_give_a_logit_above_the_bound(options):
    """Below tau = 4 there for ANY parameters, the radial ones included; so Eq. (12) holds with s = 4 for every model."""
    torch.manual_seed(5)
    model, data = _model(**options), _cluster()
    states, _ = _attention_inputs(model, data)
    x, a, receiver, r, _ = states[0]
    block, largest = model.layers[0], []
    for size in (1.0, 30.0, 1000.0):
        with torch.no_grad():
            for parameter in block.parameters():
                parameter.normal_(std=size)
        largest.append(float(block.logits(x, a, receiver, torch.full_like(r, R_MAX)).max()))
        # inside the cutoff the radial term is free: it can still switch a shell of neighbours on or off
        assert block.logits(x, a, receiver, 0.5 * r).abs().max() > 0.1 * size
    assert max(largest) < 4.0
    assert max(largest) > 0.0                       # the content does reach it: the test sees more than the penalty


def test_how_steeply_the_weight_of_a_leaving_bond_turns_on():
    """Eq. (12): a bond with logit s at the cutoff and no competitor; steepest slope 1.81 exp(s/3) / r_c for large s."""
    for s in (0.0, 4.0, 12.0, 24.0, 48.0):
        # the slope peaks where f exp(s) = 1/2; scan around it in x = 1 - r / r_c
        x = torch.tensor(np.concatenate([np.logspace(-12, 0, 40001)]), requires_grad=True)
        cutoff = x ** 3 * (1 + 3 * (1 - x) + 6 * (1 - x) ** 2)
        one = torch.arange(len(x))
        weight = flashace.model._segment_cutoff_softmax(torch.full((len(x), 1), s), one, cutoff, len(x))
        steepest = float(torch.autograd.grad(weight.sum(), x)[0].max())
        law = 4 / 3 * 0.5 ** (2 / 3) * (10 * math.exp(s)) ** (1 / 3)
        assert law == pytest.approx(1.8096 * math.exp(s / 3), rel=1e-4)
        if s >= 12.0:
            assert steepest == pytest.approx(law, rel=0.02)
        assert steepest < 1.05 * law


# ---- physics -------------------------------------------------------------------------------------------------------
@each_setting
def test_symmetries(options):
    model, data = _model(**options), _cluster()
    energy, forces, _ = _run(model, data)
    turn = o3.rand_matrix()
    mirror = torch.diag(torch.tensor([1.0, 1.0, -1.0]))
    for g in (turn, -torch.eye(3), turn @ mirror):
        e, f, _ = _run(model, {**data, "pos": data["pos"] @ g.T + torch.tensor([3.0, -2.0, 0.7])})
        assert abs(e - energy) < 1e-11 * abs(energy)
        assert (f - forces @ g.T).abs().max() < 1e-10 * forces.abs().max()
    order = torch.randperm(len(data["z"]))
    e, f, _ = _run(model, {"z": data["z"][order], "pos": data["pos"][order],
                           "edge_index": torch.argsort(order)[data["edge_index"]]})
    assert abs(e - energy) < 1e-11 * abs(energy)
    assert (f - forces[order]).abs().max() < 1e-10 * forces.abs().max()


def _derivative(function, h=2.5e-4):
    """Central difference of fourth order, error ``h^4 f^(5) / 30``.  With score matrices of size 1 the argument of a weight
    ``1 + tanh g`` changes by up to 40 per angstrom, so ``f^(5)`` reaches 1e8 and the step has to be this small."""
    return (8 * (function(h) - function(-h)) - (function(2 * h) - function(-2 * h))) / (12 * h)


@each_setting
def test_forces_and_stress_are_the_energy_derivatives(options):
    model, data = _model(**options), _crystal()
    _, forces, stress = _run(model, data)

    def moved(atom, axis, step):
        pos = data["pos"].clone()
        pos[atom, axis] += step
        return float(_run(model, {**data, "pos": pos})[0])

    def strained(a, b, step):
        F = torch.eye(3)
        F[a, b] += step / 2
        F[b, a] += step / 2
        return float(_run(model, {**data, "pos": data["pos"] @ F, "cell": data["cell"] @ F})[0])

    scale = float(forces.abs().max())
    assert scale > 0.1
    for atom in range(len(data["z"])):
        for axis in range(3):
            assert abs(_derivative(lambda t: moved(atom, axis, t)) + float(forces[atom, axis])) < 1e-7 * scale
    volume = float(torch.det(data["cell"]).abs())
    for a in range(3):
        for b in range(a, 3):
            assert abs(_derivative(lambda t: strained(a, b, t), 1e-4) / volume - float(stress[a, b])) \
                < 1e-7 * float(stress.abs().max())


@each_setting
def test_a_bond_leaves_smoothly(options):
    """At a distance d inside the cutoff the bond still changes the energy by O(d^3): value, slope and curvature are
    continuous. The change must fall at least eightfold when d is halved."""
    model, change = _model(r_max=3.0, **options), []
    for gap in (0.04, 0.02, 0.01):
        pos = torch.tensor([[0.0, 0, 0], [1.6, 0.4, 0], [-0.5, 1.7, 0.6], [0.0, 0, -(3.0 - gap)]])
        pairs = [(j, i) for i in range(4) for j in range(4) if i != j]
        without = [p for p in pairs if p not in ((3, 0), (0, 3))]
        z = torch.tensor([14, 8, 8, 78])
        change.append(float(_run(model, {"z": z, "pos": pos, "edge_index": torch.tensor(pairs).T})[0]
                            - _run(model, {"z": z, "pos": pos, "edge_index": torch.tensor(without).T})[0]))
    assert abs(change[0]) > 1e-9
    assert abs(change[0] / change[1]) > 7.5 and abs(change[1] / change[2]) > 7.5


@each_setting
def test_strict_locality(options):
    """Two attention layers, and still E_0 does not know of atom 2, which only atom 1 can see."""
    model = _model(**options)
    data = {"z": torch.tensor([14, 8, 78]), "pos": torch.tensor([[0.0, 0, 0], [2.5, 0, 0], [5.0, 0.5, 0]]),
            "edge_index": torch.tensor([[1, 0, 2, 1], [0, 1, 1, 2]])}
    moved = {**data, "pos": data["pos"] + torch.tensor([[0.0, 0, 0], [0, 0, 0], [0.3, 0.9, -0.4]])}
    before, after = _atomic_energies(model, data), _atomic_energies(model, moved)
    assert _same(before[0], after[0]) and abs(before[1] - after[1]) > 1e-4


@each_setting
def test_an_atom_without_neighbours(options):
    model, molecule = _model(**options), _cluster()
    atom = {"z": torch.tensor([78]), "pos": torch.full((1, 3), 90.0), "edge_index": torch.zeros(2, 0, dtype=torch.long)}
    both = {"z": torch.cat([molecule["z"], atom["z"]]), "pos": torch.cat([molecule["pos"], atom["pos"]]),
            "edge_index": molecule["edge_index"]}
    (E_molecule, F_molecule), (E_atom, F_atom), (E_both, F_both) = (_run(model, d)[:2] for d in (molecule, atom, both))
    assert E_atom.abs() > 1e-3 and not F_atom.any()
    assert (E_both - E_molecule - E_atom).abs() < 1e-14 * len(both["z"])
    assert (F_both - torch.cat([F_molecule, F_atom])).abs().max() < 1e-13 * F_molecule.abs().max()


@pytest.mark.parametrize("seed", (0, 1, 2))
def test_which_weights_add_angular_information(seed):
    """Octahedron and trigonal prism have the same l <= 2 density. Direction-aware weights tell them apart once an
    extra neighbour gives the centre a direction to ask with, and not at the symmetric site."""
    def difference(extra, **options):
        """E(octahedron) - E(prism) of the central atom; the energies themselves are 0.05 to 0.5 eV."""
        model = _model(TransformersACEV5, seed, r_max=6.0, num_layers=1, **options)
        octahedron, prism = (float(_atomic_energies(model, _environment(twist, extra))[0]) for twist in (60, 0))
        assert abs(octahedron) > 0.01
        return abs(octahedron - prism)

    for blind in ({}, {"attention_density": "element"}, {"attention_density": "scalar"}, BOUNDED[0]):
        assert difference(True, **blind) < 1e-14
    for options in [*SETTINGS, BOUNDED[1]]:
        assert difference(True, **options) > 1e-7
        assert difference(False, **options) < 1e-14
    assert difference(False, l_max=3) > 1e-7  # a higher degree does resolve the symmetric site


def test_equal_neighbours_get_equal_weights_only_without_direction():
    """Six equal ligands at one distance: v2 cannot weight them differently, v5 can."""
    for options, spread in (({}, 0.0), ({"attention_directional": True}, 1e-3), (BOUNDED[0], 0.0), (BOUNDED[1], 1e-3)):
        model, seen = _model(num_layers=1, r_max=6.0, **options), []
        model.layers[0].dropout.register_forward_hook(lambda _, inputs, __: seen.append(inputs[0].detach()))
        _atomic_energies(model, _environment(60, True))
        ligands = seen[0][:6]
        measured = float((ligands.max(0).values - ligands.min(0).values).max() / ligands.max())
        assert measured < 1e-6 if spread == 0.0 else measured > spread


def test_what_each_level_of_the_density_weight_sees():
    """The degree-0 density of an atom with two neighbours, which in v2 is a sum over bonds that ignores Z_i."""
    def scalars(model, centre, angle, neighbours=(8, 14), lengths=(2.0, 2.6)):
        ends = [[r * math.cos(t), r * math.sin(t), 0.3 * r] for r, t in zip(lengths, (0.0, math.radians(angle)))]
        vec, count = torch.tensor(ends[:len(neighbours)]), len(neighbours)
        edges = torch.tensor([list(range(1, count + 1)), [0] * count])
        z = torch.tensor([centre, *neighbours])
        return model.ace._density(model.emb(z), edges, vec, vec.norm(dim=1))[0][0, :8].detach()

    changes = {}
    for level in ("none", "element", "scalar", "directional"):
        model = _model(attention_density=level)
        both = scalars(model, 78, 90)
        bonds = scalars(model, 78, 90, (8,), (2.0,)) + scalars(model, 78, 90, (14,), (2.6,))
        size = float(both.abs().max())
        changes[level] = [float((both - other).abs().max()) / size > 1e-6
                          for other in (scalars(model, 22, 90), bonds, scalars(model, 78, 130))]
    #                              central element, other neighbours, angle
    assert changes == {"none": [False, False, False], "element": [True, False, False],
                       "scalar": [True, True, False], "directional": [True, True, True]}


# ---- training, reloading, refusing ---------------------------------------------------------------------------------
@each_setting
@pytest.mark.parametrize("rattle", (0.0, 0.12))
def test_a_force_loss_has_finite_gradients(rattle, options):
    """Also in the perfect crystal, where every state of degree l >= 1 vanishes and a plain norm would divide by 0."""
    model, data = _model(**options), _crystal(rattle=rattle)
    energy, forces, stress, _ = model.train()({k: v.clone() for k, v in data.items()}, training=True)
    (energy**2 + ((forces - 0.1) ** 2).sum() + (stress**2).sum()).backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
    new = [p.grad.abs().max() for n, p in model.named_parameters() if any(w in n for w in ("_score", "bond_invariants", "neighbor_"))]
    scales = [p.grad.abs().max() for n, p in model.named_parameters() if "element_scale" in n]
    assert len(scales) == 3 * ("element_coefficients" in options) and all(g > 0 for g in scales)
    if "attention_score" in options:            # per block: two matrices per degree 1 and 2, and the shares of the degrees
        assert len(new) == (10 if "attention_directional" in options else 0)
    else:
        assert len(new) == 6 * ("attention_directional" in options) + 7 * ("attention_density" in options) + 5 * ("neighbor_states" in options)
    assert rattle == 0.0 or not new or min(new) > 0


@each_setting
def test_batched_equals_single(options):
    from train import AtomisticDataset

    model = _model(**options)
    frames = [_crystal(seed) for seed in range(3)]
    single = [_run(model, data) for data in frames]
    zeros = {"t_E": torch.tensor(0.0), "t_S": torch.zeros(3, 3), "has_stress": torch.tensor(True)}
    batch = AtomisticDataset.collate_batched([{**d, "t_F": torch.zeros(len(d["z"]), 3), **zeros} for d in frames])
    energy, forces, stress, _ = model.forward_batched(batch, compute_stress=True)
    assert (energy - torch.stack([s[0] for s in single])).abs().max() < 1e-11
    assert (forces - torch.cat([s[1] for s in single])).abs().max() < 1e-11
    assert (stress - torch.stack([s[2] for s in single])).abs().max() < 1e-12


@pytest.mark.parametrize("options", SETTINGS + BOUNDED + ELEMENT + LOOPED, ids=IDS + BOUNDED_IDS + ELEMENT_IDS + LOOPED_IDS)
def test_v5_trains_and_reloads(tmp_path, options):
    """One epoch of train.py: the new weights leave zero, and the calculator rebuilds the model with its options."""
    import train
    from flashace.calculator import TransformersACECalculator
    from test_attention_ablation import _tiny_training

    torch.set_default_dtype(torch.float32)
    config, checkpoint, frames = _tiny_training(tmp_path, 5, attention_layer_scale_init=1.0, **options)
    history = train.main(["--config", str(config)])
    assert np.isfinite(history["val_loss"][-1])
    calc = TransformersACECalculator(str(checkpoint), device="cpu")
    settings = {"attention_mode": "full", "attention_directional": False, "attention_density": "none",
                "attention_score": "dot", "element_coefficients": False, "transformer_passes": 0, "neighbor_states": 0,
                **{name: value for name, value in options.items() if name != "num_layers"}}
    assert calc.model.architecture_version == 5
    assert {"attention_mode": calc.model.attention_mode, **calc.model.v5_options} == settings
    scores = [p for n, p in calc.model.named_parameters() if "_score" in n or "element_scale" in n]
    bounded, directional = "attention_score" in options, "attention_directional" in options
    assert len(scores) == (5 * directional if bounded else directional + ("attention_density" in options)
                           + 3 * ("element_coefficients" in options) + ("neighbor_states" in options))
    assert all(p.abs().min() > 0 for p in scores)
    atoms = frames[0].copy()
    atoms.rattle(0.15, seed=1)                  # in the perfect crystal every direction-aware term is zero
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    saved = torch.load(str(checkpoint), map_location="cpu")
    assert saved["config"]["architecture_version"] == 5
    assert {name: saved["config"][name] for name in settings} == settings
    for p in scores or [calc.model.layers[0].q_proj.weight]:
        p.data.copy_(torch.randn(p.shape, generator=torch.Generator().manual_seed(0)))
    calc.reset()
    # the calculator does use the term: a change far above the rounding of single precision
    assert abs(atoms.get_potential_energy() - energy) > 1e-4


def test_the_electrostatic_heads_see_the_new_terms(tmp_path):
    """v5 with the block of trace_electrostatics: trained, reloaded, and its forces against energy differences."""
    import train
    import yaml
    from flashace.calculator import TransformersACECalculator
    from test_train_electrostatics import _write_config, water

    path = _write_config(tmp_path, batched=True)
    options = {"architecture_version": 5, "attention_directional": True, "attention_density": "directional"}
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **options}))
    train.main(["--config", str(path)])
    calc = TransformersACECalculator(str(tmp_path / "model.pt"), device="cpu")
    model, atoms, seen = calc.model, water(7), []
    model.electrostatics.register_forward_hook(lambda module, inputs, output: seen.append(float(output[0])))

    def energy():
        calc.reset()
        return atoms.get_potential_energy()

    atoms.calc = calc
    before = energy(), seen[-1]
    torch.manual_seed(5)
    for block in (model.layers[0].direction_score, model.ace.density_score):
        assert block.weight.abs().max() > 0, "training did not reach it"
        torch.nn.init.normal_(block.weight)
        after = energy(), seen[-1]
        # total and electrostatic energy, in eV: a change far above the rounding of a few 1e-15
        assert min(abs(a - b) for a, b in zip(after, before)) > 1e-8, (before, after)
        before = after
    forces, h = atoms.get_forces(), 1e-3
    for i, k in ((0, 0), (1, 1), (2, 2)):
        values = []
        for step in (-2, -1, 1, 2):
            atoms.positions[i, k] += step * h
            values.append(energy())
            atoms.positions[i, k] -= step * h
        slope = (values[0] - 8 * values[1] + 8 * values[2] - values[3]) / (12 * h)
        assert abs(forces[i, k] + slope) < 1e-6 * np.abs(forces).max()


@pytest.mark.parametrize("version", (2, 3, 4))
@pytest.mark.parametrize("options", ({"attention_directional": True}, {"attention_density": "element"},
                                     {"attention_score": "bounded"}))
def test_other_versions_refuse_the_options(tmp_path, version, options):
    import train
    from test_attention_ablation import _tiny_training

    config, _, _ = _tiny_training(tmp_path, version, **options)
    with pytest.raises(ValueError, match="architecture_version: 5"):
        train.main(["--config", str(config)])


@pytest.mark.parametrize("options", ({"attention_mode": "none"}, {"attention_mode": "uniform"},
                                     {"attention_mode": "no_qk"}, {"l_max": 0}))
def test_direction_needs_logits_and_degrees(options):
    with pytest.raises(ValueError, match="attention_directional"):
        _model(attention_directional=True, **options)


@pytest.mark.parametrize("options", ({"attention_density": "angular"}, {"attention_density": True},
                                     {"attention_density": "directional", "l_max": 0}))
def test_density_levels_are_checked(options):
    with pytest.raises(ValueError, match="attention_density"):
        _model(**options)


@pytest.mark.parametrize("options", ({"attention_score": "cosine"}, {"attention_score": "bounded", "attention_mode": "none"},
                                     {"attention_score": "bounded", "attention_mode": "no_qk"}))
def test_the_score_is_checked(options):
    with pytest.raises(ValueError, match="attention_score"):
        _model(**options)


def test_the_exports_refuse_an_architecture_they_do_not_know(tmp_path):
    """They call the parts of a model by name and would drop a term they do not know without a word.  Until 2026-12-25
    they refused v5 as well; what they do with it now is in test_export_v5.py."""
    from transformers_ace.aot_deploy import compile_lammps_aot_model
    from transformers_ace.deploy import LAMMPSEnergyModel, export_lammps_model

    model = _model(**SETTINGS[2])
    LAMMPSEnergyModel(model)
    model.architecture_version = 6
    with pytest.raises(ValueError):
        LAMMPSEnergyModel(model)

    config = dict(architecture_version=6, r_max=R_MAX, l_max=2, num_radial=6, hidden_dim=16, num_layers=2,
                  correlation_order=4, correlation_channels=8, attention_num_heads=2,
                  attention_mode="full", atomic_energies={}, **SETTINGS[2])
    path = tmp_path / "v6.pt"
    torch.save({"config": config, "model_state_dict": model.state_dict()}, str(path))
    with pytest.raises(ValueError, match="architecture_version"):
        export_lammps_model(path, tmp_path / "v6.ts", ["O"])
    with pytest.raises(ValueError, match="architecture_version"):
        compile_lammps_aot_model(path, tmp_path / "v6.pt2", ["O"], max_atoms=8, max_edges=16, device="cpu")
