"""What an attention weight can add to the ACE density, checked exactly.

Two environments whose l <= 2 densities at the centre are identical: six equal ligands at the polar angle 54.7 deg, as an
octahedron or, twisted by 60 deg, as a trigonal prism (Bailar twist), with the same extra neighbour in both.  A weight
that depends on distance, element and the centre's scalar state only is the same for all six ligands, so it cannot
separate the two, whatever the parameters.  A weight that also sees direction can, as soon as the centre has a
direction to ask with (the extra neighbour gives it one).
"""
import math

import numpy as np
import pytest
import torch

from flashace.model import TransformersACE, TransformersACEV3

SEEDS = (0, 1, 2)


def _environment(twist, extra=True, drop=None):
    """Centre Pt, six S at 2.4 A, optionally one O off every symmetry element; edges end on the centre only."""
    theta, ligands = math.acos(1 / math.sqrt(3)), []
    for k in range(3):
        for phi, side in ((2 * math.pi * k / 3, 1), (2 * math.pi * k / 3 + math.radians(twist), -1)):
            ligands.append((math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), side * math.cos(theta)))
    neighbours, elements = list(2.4 * np.array(ligands)), [16] * 6
    if drop is not None:
        del neighbours[drop], elements[drop]
    if extra:
        neighbours.append(np.array([1.7, 2.1, 1.4]))
        elements.append(8)
    n = len(neighbours)
    return {"z": torch.tensor([78] + elements), "pos": torch.tensor(np.vstack([np.zeros(3), *neighbours])),
            "edge_index": torch.tensor([list(range(1, n + 1)), [0] * n])}


def _energy(model, data):
    return float(model({k: v.clone() for k, v in data.items()}, compute_stress=False)[0])


def _difference(cls, seed, l_max=2, extra=True, **options):
    """Octahedron minus prism, relative to the effect of removing one ligand from the octahedron."""
    torch.manual_seed(seed)
    model = cls(r_max=6.0, l_max=l_max, num_radial=8, hidden_dim=32, num_layers=1, correlation_order=4,
                correlation_channels=16, attention_num_heads=2, attention_layer_scale_init=1.0, **options).double().eval()
    octahedron = _energy(model, _environment(60, extra))
    scale = abs(octahedron - _energy(model, {
        **_environment(60, extra, drop=0)})) if cls is TransformersACE else abs(octahedron)
    return abs(octahedron - _energy(model, _environment(0, extra))) / scale


@pytest.fixture(autouse=True)
def _float64():
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(before)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("mode", ["none", "full"])
def test_weights_without_direction_add_no_angular_information(mode, seed):
    assert _difference(TransformersACE, seed, attention_mode=mode) < 1e-12
    # the test can see a difference where there is one: l_max = 3 separates the two
    assert _difference(TransformersACE, seed, l_max=3, attention_mode=mode) > 1e-6


@pytest.mark.parametrize("seed", SEEDS)
def test_direction_aware_weights_add_angular_information(seed):
    """v3 at the same l_max = 2: blind at the symmetric site, where the centre has no l = 1, 2 state, but only there."""
    assert _difference(TransformersACEV3, seed, extra=False) < 1e-12
    assert _difference(TransformersACEV3, seed, extra=True) > 1e-9
