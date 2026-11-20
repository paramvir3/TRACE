"""Tier 4.3a (2026-11-19): the Triton kernels of the fused edge-feature sum, on a CUDA GPU (skipped without one).

- the Triton forward and backward against the plain-PyTorch reference, in float32 on the same GPU;
- the fused program (Triton path) against the unfused spline program;
- the AOTInductor package of the fused program against its eager program.
Tolerances are float32 round-off of sums over up to ~100 edges per receiver (atomic adds: order not fixed).
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _setup():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_aot_fused_edges import BASE, _inputs, _model, _program

    return BASE, _inputs, _model, _program


def _random_edges(device, n_edges=4000, n_rows=300, heads=2, n_species=3):
    torch.manual_seed(2)
    direction = torch.nn.functional.normalize(torch.randn(n_edges, 3, device=device), dim=-1)
    vec = direction * torch.empty(n_edges, device=device).uniform_(0.3, 4.8).unsqueeze(-1)
    species = torch.randint(0, n_species + 1, (n_edges,), device=device)
    recv = torch.randint(0, n_rows, (n_edges,), device=device)
    weights = torch.rand(n_edges, heads, device=device)
    return vec, species, recv, weights, n_rows


@pytest.mark.parametrize("order", ["random", "grouped"])
def test_triton_kernels_match_the_reference(order):
    """``grouped``: receivers sorted, as LAMMPS emits them (Tier 4.6's segmented sums then do almost all the work);
    ``random``: any order, where the segmented forward must stay exact."""
    BASE, _inputs, _model, _program = _setup()
    from transformers_ace.aot import make_aot_compatible
    from transformers_ace.fused_edges import edge_feature_sum_reference

    converted = make_aot_compatible(_model().float(), fuse_edges=True, **BASE).cuda().eval()
    fusion = converted.ace.edge_fusion
    vec, species, recv, weights, n_rows = _random_edges("cuda")
    if order == "grouped":
        recv = torch.sort(recv).values
    vec_a, w_a = vec.clone().requires_grad_(True), weights.clone().requires_grad_(True)
    vec_b, w_b = vec.clone().requires_grad_(True), weights.clone().requires_grad_(True)
    out_t = fusion(vec_a, species, recv, w_a, n_rows)                                   # Triton (CUDA)
    out_r = edge_feature_sum_reference(fusion._spec(), vec_b, species, recv, w_b, n_rows)
    scale = float(out_r.abs().max())
    assert float((out_t - out_r).abs().max()) <= 1e-5 * scale
    grad = torch.randn_like(out_r)
    gt = torch.autograd.grad((out_t * grad).sum(), (vec_a, w_a))
    gr = torch.autograd.grad((out_r * grad).sum(), (vec_b, w_b))
    for a, b in zip(gt, gr):
        assert float((a - b).abs().max()) <= 1e-4 * float(b.abs().max())


def test_fused_program_on_the_gpu_matches_the_spline_program():
    BASE, _inputs, _model, _program = _setup()
    # Converted on the GPU, as transformers_ace.aot_deploy does: the frozen attention layer scale is a plain tensor
    # attribute, not a buffer, so it does not follow a later .cuda().
    model = _model().float().cuda()
    inputs = tuple(t.float().cuda() if t.is_floating_point() else t.cuda() for t in _inputs())
    from transformers_ace.aot import make_aot_compatible
    from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

    def prog(**kw):
        return LAMMPSAOTForceModel(LAMMPSEnergyModel(make_aot_compatible(model, **kw).cuda().eval(), local_rows=6).cuda().eval())

    fused, plain = prog(fuse_edges=True, **BASE)(*inputs), prog(**BASE)(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), fused, plain):
        assert float((p - e).abs().max()) <= 1e-5 * max(1.0, float(e.abs().max())), name


def test_exported_fused_package_reproduces_its_eager_program(tmp_path):
    BASE, _inputs, _model, _program = _setup()
    from transformers_ace.aot import compile_aot_force_program, load_aot_force_program, make_aot_compatible
    from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

    model = _model().float().cuda()
    program = LAMMPSAOTForceModel(LAMMPSEnergyModel(make_aot_compatible(model, fuse_edges=True, **BASE).cuda().eval(),
                                                    local_rows=6).cuda().eval())
    inputs = tuple(t.float().cuda() if t.is_floating_point() else t.cuda() for t in _inputs())
    expected = program(*inputs)
    package = compile_aot_force_program(program, inputs, tmp_path / "fused.pt2")
    produced = load_aot_force_program(package, device_index=0)(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), produced, expected):
        assert float((p - e).abs().max()) <= 1e-5 * max(1.0, float(e.abs().max())), name


def test_receiver_major_kernel_matches_the_reference():
    """Tier 4.8: the CSR forward (no atomics) on receiver-sorted edges, with empty rows, against the reference; its
    backward is the 4.3a kernel. Two calls must agree bit for bit (fixed order of additions)."""
    BASE, _inputs, _model, _program = _setup()
    from transformers_ace.aot import make_aot_compatible
    from transformers_ace.fused_edges import edge_feature_sum_reference

    converted = make_aot_compatible(_model().float(), fuse_edges=True, csr_edges=True, **BASE).cuda().eval()
    fusion = converted.ace.edge_fusion
    assert fusion.csr
    vec, species, recv, weights, n_rows = _random_edges("cuda")
    recv = torch.sort(recv % (n_rows - 7)).values             # sorted, the last 7 rows empty
    vec_a, w_a = vec.clone().requires_grad_(True), weights.clone().requires_grad_(True)
    vec_b, w_b = vec.clone().requires_grad_(True), weights.clone().requires_grad_(True)
    out_t = fusion(vec_a, species, recv, w_a, n_rows)
    out_r = edge_feature_sum_reference(fusion._spec(), vec_b, species, recv, w_b, n_rows)
    scale = float(out_r.abs().max())
    assert float((out_t - out_r).abs().max()) <= 1e-5 * scale
    assert torch.equal(out_t, fusion(vec, species, recv, weights, n_rows))
    grad = torch.randn_like(out_r)
    gt = torch.autograd.grad((out_t * grad).sum(), (vec_a, w_a))
    gr = torch.autograd.grad((out_r * grad).sum(), (vec_b, w_b))
    for a, b in zip(gt, gr):
        assert float((a - b).abs().max()) <= 1e-4 * float(b.abs().max())


def test_receiver_major_program_and_package(tmp_path):
    BASE, _inputs, _model, _program = _setup()
    from transformers_ace.aot import compile_aot_force_program, load_aot_force_program, make_aot_compatible
    from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

    model = _model().float().cuda()
    inputs = tuple(t.float().cuda() if t.is_floating_point() else t.cuda() for t in _inputs())

    def prog(**kw):
        return LAMMPSAOTForceModel(LAMMPSEnergyModel(make_aot_compatible(model, fuse_edges=True, **BASE, **kw).cuda().eval(),
                                                     local_rows=6).cuda().eval())

    csr, plain = prog(csr_edges=True), prog()
    produced, expected = csr(*inputs), plain(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), produced, expected):
        assert float((p - e).abs().max()) <= 1e-5 * max(1.0, float(e.abs().max())), name
    package = compile_aot_force_program(csr, inputs, tmp_path / "csr.pt2")
    compiled = load_aot_force_program(package, device_index=0)(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), compiled, produced):
        assert float((p - e).abs().max()) <= 1e-5 * max(1.0, float(e.abs().max())), name


def test_triton_spline_lookup_matches_the_table():
    """Tier 4.10: the attention channels of the radial spline table evaluated by a Triton op (no [E, 4, F] gather of
    coefficients) equal the table's PyTorch forward, value and derivative, including r beyond r_max and below r_min."""
    BASE, _inputs, _model, _program = _setup()
    from transformers_ace.aot import make_aot_compatible

    converted = make_aot_compatible(_model().float(), fuse_edges=True, **BASE).cuda().eval()
    splines = converted.ace.radial_splines
    assert splines.use_triton
    torch.manual_seed(5)
    n = 5003
    r = torch.empty(n, device="cuda").uniform_(0.2, splines.r_max + 0.7)
    r[:3] = torch.tensor([splines.r_max, splines.r_min, 0.0], device="cuda")
    species = torch.randint(0, splines.table.shape[0] // (splines.knots - 1), (n,), device="cuda")
    first = splines.n_out
    r_a, r_b = r.clone().requires_grad_(True), r.clone().requires_grad_(True)
    out = splines(species, r_a, first)
    splines.use_triton = False
    ref = splines(species, r_b, first)
    splines.use_triton = True
    assert out.shape == ref.shape
    assert float((out - ref).abs().max()) <= 1e-6 * float(ref.abs().max())
    grad = torch.randn_like(ref)
    (ga,), (gb,) = torch.autograd.grad((out * grad).sum(), r_a), torch.autograd.grad((ref * grad).sum(), r_b)
    assert float((ga - gb).abs().max()) <= 1e-5 * float(gb.abs().max())


@pytest.mark.parametrize("order", ["random", "grouped"])
def test_block_end_sums_match_the_reference(order, monkeypatch):
    """Tier 4.11: the first/last-receiver block sums (dense neighbourhoods) against the reference, for receiver-grouped
    and for arbitrary edge order (exact for any order)."""
    BASE, _inputs, _model, _program = _setup()
    import transformers_ace.fused_edges_triton as kernels
    from transformers_ace.aot import make_aot_compatible
    from transformers_ace.fused_edges import edge_feature_sum_reference

    monkeypatch.setattr(kernels, "ENDS_MIN_DEGREE", 1)           # force the dense-neighbourhood path
    converted = make_aot_compatible(_model().float(), fuse_edges=True, **BASE).cuda().eval()
    fusion = converted.ace.edge_fusion
    vec, species, recv, weights, n_rows = _random_edges("cuda", n_edges=6000, n_rows=90)
    if order == "grouped":
        recv = torch.sort(recv).values
    out_t = fusion(vec, species, recv, weights, n_rows)
    out_r = edge_feature_sum_reference(fusion._spec(), vec, species, recv, weights, n_rows)
    assert float((out_t - out_r).abs().max()) <= 1e-5 * float(out_r.abs().max())


@pytest.mark.parametrize("dense", [False, True])
def test_sink_row_edges_are_skipped(dense, monkeypatch):
    """Tier 4.12: edges into ``skip_row`` are skipped in the plain forward (that row stays zero) and in the backward
    (zero gradients); every other row equals the reference in both the plain and the block-end kernels."""
    BASE, _inputs, _model, _program = _setup()
    import transformers_ace.fused_edges_triton as kernels
    from transformers_ace.aot import make_aot_compatible
    from transformers_ace.fused_edges import edge_feature_sum_reference

    monkeypatch.setattr(kernels, "ENDS_MIN_DEGREE", 1 if dense else 10**9)     # force the kernel under test
    monkeypatch.setattr(kernels, "SKIP_BWD", True)
    converted = make_aot_compatible(_model().float(), fuse_edges=True, **BASE).cuda().eval()
    fusion = converted.ace.edge_fusion
    vec, species, recv, weights, n_rows = _random_edges("cuda", n_edges=6000, n_rows=90)
    sink = n_rows - 1
    recv = torch.sort(recv).values
    recv[-700:] = sink                                            # a padding tail, all into the sink row
    vec_a = vec.clone().requires_grad_(True)
    w_a = weights.clone().requires_grad_(True)
    out = fusion(vec_a, species, recv, w_a, n_rows, sink)
    ref = edge_feature_sum_reference(fusion._spec(), vec, species, recv, weights, n_rows)
    if not dense:      # the plain kernel skips sink-row edges; the block-end kernel sums them (either is exact)
        assert float(out[sink].abs().max()) == 0.0
    assert float((out[:sink] - ref[:sink]).abs().max()) <= 1e-5 * float(ref[:sink].abs().max())
    gv, gw = torch.autograd.grad((out * torch.randn_like(out)).sum(), (vec_a, w_a))
    into_sink = recv == sink
    assert float(gv[into_sink].abs().max()) == 0.0 and float(gw[into_sink].abs().max()) == 0.0
    assert float(gv[~into_sink].abs().max()) > 0.0
