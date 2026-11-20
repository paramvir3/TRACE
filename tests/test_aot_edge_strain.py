"""Tier 4.5 (2026-11-19): the strain applied once, to the edge vector (exact rewrite).

edge_vec = (pos[s] - pos[r] + shift @ cell) (I + eps) is the same vector as pos[s] F - pos[r] F + shift (cell F),
by linearity. Written as a broadcast multiply-sum, its strain derivative is one reduction over edges, instead of the
three skinny [3, K] @ [K, 3] matrix products (K = atoms or edges) that cuBLAS ran far below bandwidth (measured on pc10,
water 11.7k atoms: ~0.7 ms each). Pre-registered: the energy, forces and virial equal the legacy form's to 1e-12
relative in float64, and the exported force graph has no matrix product whose inner dimension is the edge count.
"""

import torch

from test_aot_fused_edges import BASE, _inputs, _model
from transformers_ace.aot import make_aot_compatible
from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel


def _program(strain_form):
    converted = make_aot_compatible(_model(), **BASE).double().eval()
    energy = LAMMPSEnergyModel(converted, local_rows=6).double().eval()
    energy.strain_form = strain_form
    return LAMMPSAOTForceModel(energy).eval()


def test_edge_strain_equals_the_legacy_form():
    inputs = list(_inputs())
    inputs[5] = torch.tensor([0.01, -0.02, 0.005, 0.003, -0.004, 0.002], dtype=torch.float64)
    torch.manual_seed(7)
    inputs[4] = torch.randint(-1, 2, inputs[4].shape).to(torch.float64)       # non-zero periodic shifts
    produced, expected = _program("edge")(*inputs), _program("legacy")(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), produced, expected):
        scale = float(e.abs().max())
        assert scale > 0, name
        assert float((p - e).abs().max()) <= 1e-12 * scale, name


def test_edge_strain_graph_has_no_edge_length_matrix_product():
    from torch.fx.experimental.proxy_tensor import make_fx

    inputs = _inputs()
    n_edges = inputs[3].shape[1]
    graph = make_fx(_program("edge"))(*inputs).graph
    for node in graph.nodes:
        if node.op == "call_function" and node.target in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default,
                                                           torch.ops.aten.bmm.default):
            a = node.args[-2].meta["val"]
            assert a.shape[-1] != n_edges, f"{node.target} with inner dimension {n_edges}"
