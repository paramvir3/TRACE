"""The looped transformer block (docs/TRACE_V5.md, section 4.1, Eqs. (15) to (19)), in float64."""
import copy

import pytest
import torch
import torch.nn.functional as F

from flashace.physics import ACEV2Descriptor
from test_architecture_v5 import _cluster, _crystal, _float64, _model, _run  # noqa: F401

LOOP = {"transformer_passes": 3, "attention_density": "directional", "attention_mode": "none", "num_layers": 1}


def _inputs(model, data):
    vec = data["pos"][data["edge_index"][0]] - data["pos"][data["edge_index"][1]]
    return model.emb(data["z"]), data["edge_index"], vec, vec.norm(dim=1)


def _split(irreps, x):
    out, start = [], 0
    for mul, ir in irreps:
        out.append(x[:, start:start + mul * ir.dim].reshape(-1, mul, ir.dim))
        start += mul * ir.dim
    return out


def _join(blocks):
    return torch.cat([b.flatten(1) for b in blocks], 1)


def _bounded(blocks, constant, first=None):
    out = [b / torch.sqrt(constant + (b ** 2).mean(dim=(1, 2), keepdim=True)) for b in blocks]
    return out if first is None else [first(blocks[0][:, :, 0])[:, :, None]] + out[1:]


def _attend(ace, h, bonds, receiver):
    """Eq. (16): sum_j [1 + tanh N u_ij[h]] a_ij."""
    inv, u = ace.bond_invariants, []
    degrees = len(inv.degrees)          # 1 for attention_density: scalar, which sees the scalars only
    state = inv.query(_join(_bounded(_split(ace.irreps_out, h)[:degrees], 1.0, inv.state_norm)))[receiver]
    key = inv.key(_join(_bounded(_split(ace.irreps_correlation, bonds)[:degrees], 1e-5, inv.bond_norm)))
    for q, k in zip(_split(ace.irreps_correlation[:degrees], state), _split(ace.irreps_correlation[:degrees], key)):
        u.append((q * k).sum(2) / q.shape[2] ** 0.5)
    w = 1 + torch.tanh(torch.cat(u, 1) @ ace.density_score.weight.T)
    weighted = w[:, ace.channel] * bonds
    return torch.stack([weighted[receiver == i].sum(0) for i in range(len(h))])


def _feed_forward(block, h, irreps):
    """Eq. (18) without dropout: the net of all invariants of the state is added to its scalars."""
    s, *rest = _split(irreps, h)
    invariants = torch.cat([s[:, :, 0]] + [(b ** 2).sum(2) for b in rest], 1)
    first, last = block.scalar_ffn[0], block.scalar_ffn[3]
    y = F.silu(block.scalar_norm(invariants) @ first.weight.T + first.bias) @ last.weight.T + last.bias
    return torch.cat([h[:, :s.shape[1]] + block.layer_scale_ffn * y, h[:, s.shape[1]:]], 1)


def _written_out(model, data):
    ace, inputs = model.ace, _inputs(model, data)
    plain, bonds, _ = ACEV2Descriptor._density(ace, *inputs)
    W, C, receiver = ace.order_mix[0], ace.contractions[0], inputs[1][1]
    h = F.pad(ace.center_proj(inputs[0]), (0, ace.irreps_out_dim - ace.hidden_dim)) + W(plain)
    B, states = plain, [h]
    for _ in range(ace.block_passes):
        A = _attend(ace, h, bonds, receiver)
        B = A + C(_join(_bounded(_split(ace.irreps_correlation, B), 1.0)), A)
        h = _feed_forward(model.layers[0], h + W(B), ace.irreps_out)
        states.append(h)
    return states


@pytest.mark.parametrize("options", ({"transformer_passes": 1}, {"transformer_passes": 2}, {}, {"attention_density": "scalar"}))
def test_the_model_is_the_written_loop(options):
    model, data = _model(**{**LOOP, **options}), _cluster()
    states = _written_out(model, data)
    energy = model.readout(states[-1][:, :model.hidden_dim]).sum()
    assert abs(float(_run(model, data)[0] - energy)) < 1e-12 * max(1.0, abs(float(energy)))
    # every pass changes the state
    assert all((a - b).abs().max() > 1e-3 for a, b in zip(states, states[1:]))


def test_every_pass_has_the_same_parameters():
    few, many = (_model(**{**LOOP, "transformer_passes": n}).state_dict() for n in (1, 6))
    assert few.keys() == many.keys() and all(torch.equal(few[k], many[k]) for k in few)
    names = [n for n, _ in _model(**LOOP).named_parameters() if "contractions" in n or "order_mix" in n]
    assert names == ["ace.contractions.0.weight", "ace.order_mix.0.weight"]


def test_the_feed_forward_layer_is_one_module_also_in_a_copy():
    """The loop calls the net of the model's only layer; a copy (the average of the weights) must call its own."""
    model = _model(**LOOP)
    twin = copy.deepcopy(model)
    assert model.ace.block[0] is model.layers[0] and twin.ace.block[0] is twin.layers[0] and twin.layers[0] is not model.layers[0]
    names = [n for n, _ in model.named_parameters()]
    assert not any(n.startswith("ace.block") for n in names) and len(names) == len(set(names))
    before = _run(model, _crystal())[0].item()
    with torch.no_grad():
        twin.layers[0].scalar_ffn[3].weight.mul_(2)
    assert _run(model, _crystal())[0].item() == before != _run(twin, _crystal())[0].item()
    # ... and it runs in every pass
    calls = []
    model.layers[0].scalar_ffn.register_forward_hook(lambda *_: calls.append(1))
    _run(model, _crystal())
    assert len(calls) == LOOP["transformer_passes"]


def test_the_state_stays_bounded_for_any_number_of_passes():
    """Eq. (19): |h| grows at most linearly with the passes and with the density."""
    sizes = []
    for passes in (5, 10, 20, 40):
        model = _model(**{**LOOP, "transformer_passes": passes})
        with torch.no_grad():
            model.ace.radial_net[1].weight.mul_(30)
        sizes.append(float(_written_out(model, _cluster())[-1].abs().max()))
        assert torch.isfinite(_run(model, _cluster())[1]).all()
    assert all(b < 2.2 * a for a, b in zip(sizes, sizes[1:])), sizes


def test_an_isolated_atom_goes_through_the_feed_forward_layer_only():
    model, data = _model(**LOOP), _cluster()
    x = model.emb(data["z"])[:1]
    state = model.ace(x, torch.zeros((2, 0), dtype=torch.long), torch.zeros(0, 3), torch.zeros(0))
    expected = F.pad(model.ace.center_proj(x), (0, model.ace.irreps_out_dim - model.ace.hidden_dim))
    for _ in range(LOOP["transformer_passes"] - 1):         # the model's layer does the last one
        expected = _feed_forward(model.layers[0], expected, model.ace.irreps_out)
    assert (state - expected).abs().max() < 1e-13 * expected.abs().max()


def test_v2s_weights_stay_where_they_are():
    loop, v2 = (dict(m.named_parameters()) for m in (_model(**LOOP), _model(attention_mode="none", num_layers=1)))
    assert all(torch.equal(loop[k], v2[k]) for k in set(loop) & set(v2))
    assert set(v2) - set(loop) == {"ace.contractions.1.weight", "ace.order_mix.1.weight", "ace.order_mix.2.weight"}


@pytest.mark.parametrize("options", ({"transformer_passes": -1}, {"transformer_passes": True}, {"transformer_passes": 2.0},
                                     {"attention_density": "none"}, {"attention_density": "element"}, {"num_layers": 2},
                                     {"attention_mode": "full"}, {"correlation_order": 2}, {"element_coefficients": True}))
def test_the_option_is_checked(options):
    with pytest.raises(ValueError, match="transformer_passes"):
        _model(**{**LOOP, **options})


def test_code_that_has_one_density_is_refused():
    """The exports form the density, then the products.  They must stop, not give another model's energy."""
    model, data = _model(**LOOP), _cluster()
    with pytest.raises(NotImplementedError, match="transformer_passes"):
        model.ace._node_output(model.emb(data["z"]), torch.zeros(len(data["z"]), model.ace.irreps_correlation_dim))
    with pytest.raises(NotImplementedError, match="transformer_passes"):
        model.ace._density(*_inputs(model, data))


def test_the_export_for_local_rows_is_refused_before_a_fast_kernel_can_replace_the_density():
    """Some rewrites of the export put their own density and products on the model, past the two refusals above."""
    from transformers_ace.deploy import LAMMPSEnergyModel

    LAMMPSEnergyModel(_model(**LOOP))           # evaluates the descriptor's own forward
    with pytest.raises(ValueError, match="transformer_passes"):
        LAMMPSEnergyModel(_model(**LOOP), local_rows=2)
