"""Option 1, step 2 (2026-11-20): the generated node-chain kernels' algorithm, on the CPU (no Triton needed).

Pre-registered: in float64, (1) the chain X = [D | CG_0(D, D) | CG_1(X_1, D)] equals the sequence of the dense
contractions to 1e-13 relative; (2) the backward algorithm (G accumulation with the transposed products) equals
autograd of X to 1e-13 relative; (3) the generated source is valid Python with both kernels.
"""

import ast

import torch

from transformers_ace.aot import DenseExportableTensorProduct, make_aot_compatible
from transformers_ace.chain_codegen import chain_spec, generate_chain_source, reference_chain, reference_chain_backward


def _contractions():
    """Two chained contractions, as in the H100 model (correlation order 4; 16/8/4 channels)."""
    from flashace.model import TransformersACE

    torch.manual_seed(0)
    model = TransformersACE(r_max=4.0, l_max=2, num_radial=4, hidden_dim=16, num_layers=1, correlation_order=4,
                            correlation_channels=16, attention_num_heads=2).double().eval()
    converted = make_aot_compatible(model, dense_node_maps=True).eval()
    found = [m for m in converted.ace.contractions if isinstance(m, DenseExportableTensorProduct)]
    assert len(found) == 2
    return found


def _rel(x, y):
    return float((x - y).abs().max()) / float(y.abs().max())


def test_chain_equals_the_sequence_of_contractions():
    contractions = _contractions()
    torch.manual_seed(11)
    dens = torch.randn(131, contractions[0].d1, dtype=torch.float64)
    levels = [dens]
    for tp in contractions:
        levels.append(tp(levels[-1], dens))
    assert _rel(reference_chain(chain_spec(contractions), dens), torch.cat(levels, dim=-1)) <= 1e-13


def test_chain_backward_algorithm_equals_autograd():
    contractions = _contractions()
    specs = chain_spec(contractions)
    torch.manual_seed(12)
    dens = torch.randn(97, contractions[0].d1, dtype=torch.float64, requires_grad=True)
    x = reference_chain(specs, dens)
    grad_x = torch.randn_like(x)
    (expected,) = torch.autograd.grad((x * grad_x).sum(), dens)
    with torch.no_grad():
        produced = reference_chain_backward(specs, dens, grad_x)
    assert _rel(produced, expected) <= 1e-13


def test_generated_chain_source_parses():
    code, weights, meta = generate_chain_source(chain_spec(_contractions()), "k")
    ast.parse(code)
    assert "def k_fwd(" in code and "def k_bwd(" in code
    assert meta["dx"] == meta["d"] * (meta["n"] + 1)
    assert all(w.numel() > 0 for w in weights)
