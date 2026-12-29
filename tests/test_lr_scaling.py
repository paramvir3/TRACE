"""``lr_scaling: initial_size``: one relative step for every weight, whatever convention its layer is written in."""
import math

import pytest
import torch
from e3nn import o3

from flashace.model import TransformersACE
from flashace.optim import _is_no_decay_name, build_optimizer, initial_sizes

BASE = {"optimizer": "muon", "learning_rate": 1.0e-2, "weight_decay": 1.0e-5, "attention_layer_scale_init": 0.01}


def small_model(seed=0):
    torch.manual_seed(seed)
    return TransformersACE(r_max=5.0, l_max=2, num_radial=6, hidden_dim=16, num_layers=1, attention_num_heads=2,
                           correlation_order=4, correlation_channels=4, attention_layer_scale_init=0.01)


def steps(optimizer, model, n=4):
    """n optimiser steps on a fixed sequence of made-up gradients."""
    g = torch.Generator().manual_seed(7)
    for _ in range(n):
        for p in model.parameters():
            p.grad = torch.randn(p.shape, generator=g, dtype=p.dtype)
        optimizer.step()
    return {k: p.detach().clone() for k, p in model.named_parameters()}


def test_the_default_is_unchanged():
    runs = []
    for extra in ({}, {"lr_scaling": "none"}):
        model = small_model()
        optimizer = build_optimizer(model, {**BASE, **extra})
        assert [g["name"] for g in optimizer.param_groups] == ["muon_matrix", "adamw_aux_decay", "adamw_aux_no_decay"]
        assert all("lr_scale" not in g for g in optimizer.param_groups)
        runs.append(steps(optimizer, model))
    assert all(torch.equal(runs[0][k], runs[1][k]) for k in runs[0])


def test_initial_sizes_are_the_rms_of_the_weights_a_fresh_model_starts_with():
    model = small_model()
    sizes = initial_sizes(model)
    assert set(sizes) == {k for k, _ in model.named_parameters()}
    checked = 0
    for name, p in model.named_parameters():
        rms = float(p.detach().pow(2).mean().sqrt())
        if rms == 0.0:                              # zero-initialised shifts of quantities of order one
            assert sizes[name] == 1.0, name
        elif p.numel() >= 200:                      # enough entries for the sample rms to mean something
            assert abs(rms / sizes[name] - 1.0) < 0.2, (name, rms, sizes[name])
            checked += 1
    assert checked >= 5
    assert sizes["layers.0.layer_scale_ffn"] == sizes["layers.0.layer_scale_attn"] == 1.0      # not their start, 0.01
    assert sizes["readout.0.weight"] == pytest.approx(1.0 / math.sqrt(3 * 16))
    assert sizes["ace.contractions.0.weight"] == sizes["emb.weight"] == 1.0


def test_sizes_come_from_the_layer_type_not_from_the_current_values():
    """A resumed run must get the learning rates of the run it continues."""
    model = small_model()
    before = initial_sizes(model)
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(3.0).add_(0.1)
    assert initial_sizes(model) == before


def test_a_residual_layer_scale_can_grow():
    """It starts near zero so that the branch it multiplies fades in; its working range is of order one.  Steps relative
    to the start (the first version of this rule) kept attention and feed-forward net switched off: 0.010 to 0.013 after
    a pass over the data, where a common rate for all weights had brought it to 0.15."""
    model = small_model()
    optimizer = build_optimizer(model, {**BASE, "lr_scaling": "initial_size"})
    for _ in range(50):
        for p in model.parameters():
            p.grad = -torch.ones_like(p)
        optimizer.step()
    for name in ("layer_scale_attn", "layer_scale_ffn"):
        scale = getattr(model.layers[0], name).detach()
        assert torch.allclose(scale, torch.full_like(scale, 0.01 + 50 * BASE["learning_rate"]), rtol=1e-3)


def test_every_parameter_is_in_one_group_and_muon_keeps_its_rate():
    model = small_model()
    optimizer = build_optimizer(model, {**BASE, "lr_scaling": "initial_size"})
    names = {id(p): k for k, p in model.named_parameters()}
    seen = [names[id(p)] for g in optimizer.param_groups for p in g["params"]]
    assert sorted(seen) == sorted(names.values())
    sizes = initial_sizes(model)
    for g in optimizer.param_groups:
        assert g["lr"] == 1.0e-2                    # schedules act on this one, also their minimum and warm-up
        for p in g["params"]:
            assert g.get("lr_scale", 1.0) == (1.0 if g["use_muon"] else sizes[names[id(p)]])
        if not g["use_muon"]:                       # biases, norms and layer scales still do not decay
            assert {_is_no_decay_name(names[id(p)]) for p in g["params"]} == {g["weight_decay"] == 0.0}


class E3nnStyle(torch.nn.Module):
    """nn.Linear written in e3nn's convention: weights of size 1, divided by sqrt(3 n) in the forward pass."""

    def __init__(self, linear):
        super().__init__()
        self.size = 1.0 / math.sqrt(3 * linear.in_features)
        self.w = torch.nn.Parameter(linear.weight.detach() / self.size)
        self.b = torch.nn.Parameter(linear.bias.detach() / self.size)

    def forward(self, x):
        return torch.nn.functional.linear(x, self.size * self.w, self.size * self.b)


def test_a_layer_trains_the_same_in_either_convention():
    """The identity behind the rule: with W = s w and lr_W = s lr_w, AdamW walks both to the same function."""
    torch.manual_seed(1)
    torch_style = torch.nn.Sequential(torch.nn.Linear(12, 5)).double()
    e3nn_style = E3nnStyle(torch_style[0])
    x, y = torch.randn(40, 12, dtype=torch.float64), torch.randn(40, 5, dtype=torch.float64)
    config = {"optimizer": "muon", "learning_rate": 0.03, "weight_decay": 0.02, "muon_aux_eps": 1.0e-30}
    outputs = []
    for model, scaling in ((torch_style, "initial_size"), (e3nn_style, "none")):
        optimizer = build_optimizer(model, {**config, "lr_scaling": scaling, "muon_exclude": ["*"]})
        if scaling == "none":                       # its bias is called ``b``: same decay as the other's ``.bias``
            group, = optimizer.param_groups
            group["params"] = [model.w]
            optimizer.add_param_group({**group, "params": [model.b], "weight_decay": 0.0})
        track = []
        for _ in range(25):
            optimizer.zero_grad()
            loss = (model(x) - y).abs().mean()
            loss.backward()
            optimizer.step()
            track.append(model(x).detach().clone())
        outputs.append(torch.stack(track))
    moved = (outputs[0][-1] - outputs[0][0]).abs().max()
    assert moved > 0.1
    assert torch.allclose(outputs[0], outputs[1], rtol=1e-9, atol=1e-10)


def test_the_scale_survives_a_checkpoint():
    model = small_model()
    optimizer = build_optimizer(model, {**BASE, "lr_scaling": "initial_size"})
    steps(optimizer, model)
    fresh = build_optimizer(model, {**BASE, "lr_scaling": "initial_size"})
    fresh.load_state_dict(optimizer.state_dict())
    assert [g.get("lr_scale") for g in fresh.param_groups] == [g.get("lr_scale") for g in optimizer.param_groups]


def test_mistakes_are_refused():
    with pytest.raises(ValueError, match="lr_scaling"):
        build_optimizer(small_model(), {**BASE, "lr_scaling": "typo"})
    for other in ("adam", "adamw"):
        with pytest.raises(ValueError, match="lr_scaling"):
            build_optimizer(small_model(), {**BASE, "optimizer": other, "lr_scaling": "initial_size"})
