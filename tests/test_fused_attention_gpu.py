"""Option 2 (2026-11-20): the attention logits, cutoff softmax and weighted edge sum as fused Triton kernels, on a
CUDA GPU (skipped without one).

Pre-registered bar (written before the first GPU run): the force program with fused attention equals the program
without (the 4.3a / 4.10 path: spline lookup, Inductor logits and segment softmax, fused edge sum) to 1e-5 relative in
energy, forces and virial, with local rows (sink row) and without; its exported package equals its eager program to
1e-5 relative.
"""

import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _check(produced, expected):
    for name, p, e in zip(("energy", "forces", "virial"), produced, expected):
        scale = max(1.0, float(e.abs().max()))
        print(name, float((p - e).abs().max()) / scale)
        assert float((p - e).abs().max()) <= 1e-5 * scale, name


def _programs(model, local_rows, **kw):
    from test_aot_fused_edges import BASE
    from transformers_ace.aot import make_aot_compatible
    from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

    def program(**extra):
        converted = make_aot_compatible(model, fuse_edges=True, **BASE, **kw, **extra).eval()
        return LAMMPSAOTForceModel(LAMMPSEnergyModel(converted, local_rows=local_rows).cuda().eval())

    return program(fused_attention=True), program()


@pytest.mark.parametrize("local_rows", [None, 6])
def test_fused_attention_reproduces_the_attention_path(local_rows):
    from test_aot_fused_edges import _inputs, _model

    model = _model().float().cuda()
    inputs = tuple(t.float().cuda() if t.is_floating_point() else t.cuda() for t in _inputs())
    fused, plain = _programs(model, local_rows)
    assert any(getattr(m, "fused_attention", False) for m in fused.modules())
    _check(fused(*inputs), plain(*inputs))


def test_fused_attention_with_the_h100_shapes():
    from test_aot_fused_edges import _inputs
    from test_fused_node_chain_gpu import _model

    model = _model()
    inputs = tuple(t.float().cuda() if t.is_floating_point() else t.cuda() for t in _inputs())
    fused, plain = _programs(model, 6, dense_node_maps=True, generated_cg=True)
    _check(fused(*inputs), plain(*inputs))


def test_fused_attention_package(tmp_path):
    from test_aot_fused_edges import _inputs, _model
    from transformers_ace.aot import compile_aot_force_program, load_aot_force_program

    model = _model().float().cuda()
    inputs = tuple(t.float().cuda() if t.is_floating_point() else t.cuda() for t in _inputs())
    fused, _ = _programs(model, 6)
    eager = fused(*inputs)
    package = compile_aot_force_program(fused, inputs, tmp_path / "attn.pt2")
    _check(load_aot_force_program(package, device_index=0)(*inputs), eager)


@pytest.mark.parametrize("ends", [False, True])
def test_logits_backward_both_reductions(ends, monkeypatch):
    """The fused-logits backward with per-edge atomics and with block-end sums (dense neighbourhoods) gives the same
    gradients as autograd through the plain PyTorch logits (spline table forward, gather, dot), on grouped edges."""
    import torch.nn.functional as F

    import transformers_ace.fused_attention as fa
    from test_aot_fused_edges import BASE, _model
    from transformers_ace.aot import make_aot_compatible

    monkeypatch.setattr(fa, "ENDS_MIN_DEGREE", 1 if ends else 10**9)
    converted = make_aot_compatible(_model().float().cuda(), fuse_edges=True, **BASE).cuda().eval()
    splines = converted.ace.radial_splines
    block = converted.layers[0]
    slot = splines.block_slices[0]
    torch.manual_seed(9)
    n_edges, n_rows, heads, nes = 5000, 60, block.num_heads, block.edge_scalar_dim
    direction = torch.nn.functional.normalize(torch.randn(n_edges, 3, device="cuda"), dim=-1)
    vec = direction * torch.empty(n_edges, 1, device="cuda").uniform_(0.3, splines.r_max + 0.5)
    species = torch.randint(0, splines.table.shape[0] // (splines.knots - 1), (n_edges,), device="cuda")
    recv = torch.sort(torch.randint(0, n_rows, (n_edges,), device="cuda")).values
    fq = torch.randn(n_rows, heads, nes, device="cuda")
    sig = F.softplus(block.distance_log_scale).float()
    va, fa_ = vec.clone().requires_grad_(True), fq.clone().requires_grad_(True)
    vb, fb = vec.clone().requires_grad_(True), fq.clone().requires_grad_(True)
    out = fa.attention_logits(va, species, recv, fa_, splines.table.float().contiguous(), sig.contiguous(), int(slot[0]),
                              int(splines.knots), float(splines.r_min), float(splines.step), float(splines.r_max), 1.0)
    r = torch.linalg.norm(vb, dim=-1)
    splines.use_triton = False
    channels = splines(species, r, int(slot[0]))
    splines.use_triton = True
    keys, bias = channels[:, : nes], channels[:, nes:nes + heads]
    ref = (fb[recv] * keys.unsqueeze(1)).sum(-1) + bias - sig[None, :] * r[:, None]
    assert float((out - ref).abs().max()) <= 1e-5 * float(ref.abs().max())
    g = torch.randn_like(ref)
    ga = torch.autograd.grad((out * g).sum(), (va, fa_))
    gb = torch.autograd.grad((ref * g).sum(), (vb, fb))
    for x, y in zip(ga, gb):
        assert float((x - y).abs().max()) <= 1e-4 * float(y.abs().max())
