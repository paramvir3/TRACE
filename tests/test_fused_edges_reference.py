"""Tier 4.3a (2026-11-19): the plain-PyTorch reference of the fused edge-feature sum and its hand-written backward.

The GPU kernel mirrors these functions lane by lane, so they are pinned here, in float64 on the CPU:
- the harmonics and their derivatives against the export's ExportableSphericalHarmonics and against autograd;
- the fused sum against the unfused program (spline values -> SpeciesFoldedDensity.assemble -> index_add);
- the hand-written backward against autograd of the fused sum.
The edges include lengths below the spline's r_min, beyond r_max, and padding edges (the null species row).
"""

import torch

from flashace.model import TransformersACE
from transformers_ace.aot import make_aot_compatible
from transformers_ace.fused_edges import (
    EdgeFeatureSpec,
    edge_feature_sum_backward_reference,
    edge_feature_sum_reference,
    harmonics,
)

R_MAX = 4.0
SPECIES = (55, 82, 53)


def _converted():
    torch.manual_seed(0)
    model = TransformersACE(r_max=R_MAX, l_max=2, num_radial=4, hidden_dim=8, num_layers=1, correlation_order=3,
                            correlation_channels=8, attention_num_heads=2).double().eval()
    return make_aot_compatible(model, species=SPECIES, fold_attention=True, share_radial_basis=True,
                               spline_knots=256).double().eval()


def _edges(n_edges=300, n_rows=20, heads=2):
    torch.manual_seed(2)
    direction = torch.nn.functional.normalize(torch.randn(n_edges, 3, dtype=torch.float64), dim=-1)
    length = torch.empty(n_edges, dtype=torch.float64).uniform_(0.3, 1.2 * R_MAX)    # below r_min and beyond r_max
    vec = direction * length.unsqueeze(-1)
    species = torch.randint(0, len(SPECIES) + 1, (n_edges,))                        # the last index is the null row
    recv = torch.randint(0, n_rows, (n_edges,))
    weights = torch.rand(n_edges, heads, dtype=torch.float64)
    return vec, species, recv, weights, n_rows


def test_harmonics_match_the_export_and_their_derivatives_match_autograd():
    ace = _converted().ace
    u = torch.nn.functional.normalize(torch.randn(50, 3, dtype=torch.float64), dim=-1).requires_grad_(True)
    Y, dY = harmonics(u)
    assert float((Y - ace.sh(u)).abs().max()) <= 1e-14
    for k in range(9):
        (grad,) = torch.autograd.grad(Y[:, k].sum(), u, retain_graph=True)
        assert float((grad - dY[:, k]).abs().max()) <= 1e-13, k


def test_fused_sum_matches_the_unfused_program():
    ace = _converted().ace
    spec = EdgeFeatureSpec(ace.species_fold, ace.radial_splines)
    vec, species, recv, weights, n_rows = _edges()
    r = torch.linalg.vector_norm(vec, dim=-1)
    values = ace.radial_splines(species, r)[:, : ace.radial_splines.n_out]
    features = ace.species_fold.assemble(values, ace.sh(vec))
    expected = vec.new_zeros((n_rows, weights.shape[1], features.shape[1]))
    expected.index_add_(0, recv, weights.unsqueeze(-1) * features.unsqueeze(1))
    produced = edge_feature_sum_reference(spec, vec, species, recv, weights, n_rows)
    assert float(expected.abs().max()) > 0
    assert float((produced - expected).abs().max()) <= 1e-12 * float(expected.abs().max())


def test_hand_written_backward_matches_autograd():
    ace = _converted().ace
    spec = EdgeFeatureSpec(ace.species_fold, ace.radial_splines)
    vec, species, recv, weights, n_rows = _edges()
    vec, weights = vec.clone().requires_grad_(True), weights.clone().requires_grad_(True)
    out = edge_feature_sum_reference(spec, vec, species, recv, weights, n_rows)
    torch.manual_seed(3)
    grad_out = torch.randn_like(out)
    auto_vec, auto_w = torch.autograd.grad((out * grad_out).sum(), (vec, weights))
    hand_vec, hand_w = edge_feature_sum_backward_reference(spec, vec.detach(), species, recv, weights.detach(), grad_out)
    assert float((hand_vec - auto_vec).abs().max()) <= 1e-10 * float(auto_vec.abs().max())
    assert float((hand_w - auto_w).abs().max()) <= 1e-12 * float(auto_w.abs().max())
