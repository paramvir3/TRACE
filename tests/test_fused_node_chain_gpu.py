"""Option 1, step 2 (2026-11-20): the generated node-chain kernels on a CUDA GPU (skipped without one).

Pre-registered bar (written before the first GPU run): IEEE mode, the chain X = [D | C1 | C2] equals the dense
contractions to 1e-6 relative and dL/dD equals autograd through them to 1e-5; the force program with the fused chain
equals the program without to 1e-5 relative (energy, forces, virial), and so does its exported package.
"""

import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _model():
    from flashace.model import TransformersACE

    torch.manual_seed(0)
    return TransformersACE(r_max=4.0, l_max=2, num_radial=4, hidden_dim=16, num_layers=1, correlation_order=4,
                           correlation_channels=16, attention_num_heads=2).float().cuda().eval()


def _rel(x, y):
    return float((x - y).abs().max()) / float(y.abs().max())


def test_chain_kernel_matches_the_dense_contractions():
    from transformers_ace.aot import make_aot_compatible

    dense = make_aot_compatible(_model(), dense_node_maps=True).eval()
    fused = make_aot_compatible(_model(), dense_node_maps=True, generated_cg=True, fused_node_chain=True,
                                generated_chain=True).eval()
    chain = fused.ace.node_chain
    assert chain.generated
    torch.manual_seed(3)
    d = dense.ace.contractions[0].d1
    dens_a = torch.randn(5003, d, device="cuda", requires_grad=True)
    dens_b = dens_a.detach().clone().requires_grad_(True)
    from transformers_ace.chain_codegen import build_chain

    x = build_chain(chain.chain_specs)[0](dens_a, chain.chain_wf, chain.chain_wa, chain.chain_wb, False)
    levels = [dens_b]
    for tp in dense.ace.contractions:
        levels.append(tp(levels[-1], dens_b))
    ref = torch.cat(levels, dim=-1)
    print("chain X vs dense:", _rel(x, ref))
    assert _rel(x, ref) <= 1e-6
    grad = torch.randn_like(ref)
    (ga,) = torch.autograd.grad((x * grad).sum(), dens_a)
    (gb,) = torch.autograd.grad((ref * grad).sum(), dens_b)
    print("chain dL/dD vs dense:", _rel(ga, gb))
    assert _rel(ga, gb) <= 1e-5


def test_fused_chain_in_the_program_and_its_package(tmp_path):
    from test_aot_fused_edges import BASE, _inputs
    from transformers_ace.aot import compile_aot_force_program, load_aot_force_program, make_aot_compatible
    from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

    model = _model()
    inputs = tuple(t.float().cuda() if t.is_floating_point() else t.cuda() for t in _inputs())

    def program(**kw):
        return LAMMPSAOTForceModel(LAMMPSEnergyModel(
            make_aot_compatible(model, dense_node_maps=True, generated_cg=True, **BASE, **kw).eval(),
            local_rows=6).cuda().eval())

    fused, plain = program(fused_node_chain=True, generated_chain=True), program()
    produced, expected = fused(*inputs), plain(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), produced, expected):
        assert float((p - e).abs().max()) <= 1e-5 * max(1.0, float(e.abs().max())), name
    package = compile_aot_force_program(fused, inputs, tmp_path / "chain.pt2")
    compiled = load_aot_force_program(package, device_index=0)(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), compiled, produced):
        assert float((p - e).abs().max()) <= 1e-5 * max(1.0, float(e.abs().max())), name
