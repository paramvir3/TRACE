"""An l_max = 3 model through the export: every exact rewrite reproduces the model, and the one that cannot refuses.

The export accepted l_max = 3, but no test ran it. Compared in float64 with the plain PyTorch program.
"""
import pytest
import torch

from flashace.model import TransformersACE
from test_aot_attention_fold import R_MAX, SPECIES, _assert_same, _inputs, _program
from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

DEPLOY = dict(species=SPECIES, fold_attention=True, share_radial_basis=True)


@pytest.fixture
def model():
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)  # e3nn fixes the precision of its coefficients at construction
    torch.manual_seed(0)
    yield TransformersACE(r_max=R_MAX, l_max=3, num_radial=4, hidden_dim=8, num_layers=2, correlation_order=4,
                          correlation_channels=8, attention_num_heads=2).eval()
    torch.set_default_dtype(before)


@pytest.mark.parametrize("rewrites", (
    {}, DEPLOY, dict(DEPLOY, dense_node_maps=True), dict(DEPLOY, dense_node_maps=True, fused_node_chain=True),
    dict(DEPLOY, dense_node_maps=True, symmetric_cg=True), dict(DEPLOY, dense_node_maps=True, merged_value_out=True)),
    ids=("plain", "deploy", "dense", "chain", "symmetric", "values"))
def test_exact_rewrites_reproduce_an_lmax3_model(model, rewrites):
    plain = LAMMPSAOTForceModel(LAMMPSEnergyModel(model).eval()).eval()(*_inputs())
    _assert_same(_program(model, **rewrites)(*_inputs()), plain)


def test_the_fused_edge_kernel_refuses_lmax3(model):
    with pytest.raises(ValueError, match="up to l = 2"):
        _program(model, **DEPLOY, spline_knots=64, fuse_edges=True)
