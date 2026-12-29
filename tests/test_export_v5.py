"""TRACE v5 in LAMMPS: the exported programs give the model's energy, forces and virial, for every option of v5.

Compared in float64 with the model in Python, on a cell in which one LAMMPS row in four is a ghost atom, with padding.
"""
import numpy as np
import pytest
import torch

from flashace.directional import TransformersACEV5
from flashace.model import TransformersACE
from test_aot_attention_fold import R_MAX, SPECIES, _assert_same, _inputs
from transformers_ace.aot import make_aot_compatible
from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

VARIANTS = {
    "dot": {},
    "bounded": {"attention_score": "bounded"},
    "bounded_directional": {"attention_score": "bounded", "attention_directional": True},
    "directional": {"attention_directional": True},
    "element": {"attention_density": "element", "attention_mode": "none"},
    "scalar": {"attention_density": "scalar"},
    "density": {"attention_density": "directional", "attention_mode": "none"},
    "everything": {"attention_density": "directional", "attention_score": "bounded", "attention_directional": True},
    "element_coefficients": {"element_coefficients": True},
    "elements_and_density": {"element_coefficients": True, "attention_density": "directional", "attention_mode": "none"},
    "no_query_key": {"attention_mode": "no_qk"},
    "no_attention": {"attention_mode": "none"},
}
DEPLOY = dict(species=SPECIES, fold_attention=True, share_radial_basis="auto")


def make(options, kind=TransformersACEV5):
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)  # e3nn fixes the precision of its coefficients at construction
    torch.manual_seed(0)
    model = kind(r_max=R_MAX, l_max=2, num_radial=4, hidden_dim=8, num_layers=2, correlation_order=4, correlation_channels=8,
                 attention_num_heads=2, attention_layer_scale_init=1.0, **options).eval()
    torch.set_default_dtype(before)
    for name, parameter in model.named_parameters():
        if "_score" in name or "element_scale" in name:  # some start at zero, where they would do nothing
            torch.nn.init.normal_(parameter, std=0.2 if "element_scale" in name else 1.0)
    return model


@pytest.fixture(params=VARIANTS, ids=list(VARIANTS))
def model(request):
    return make(VARIANTS[request.param])


def program(model, local_rows=None, **rewrites):
    if rewrites:
        model = make_aot_compatible(model, **{k: v for k, v in rewrites.items() if k != "plain"})
    return LAMMPSAOTForceModel(LAMMPSEnergyModel(model, local_rows=local_rows).eval()).eval()


def reference(model):
    """Energy of the local atoms, forces and virial from the model's own code (no export class involved)."""
    z, pos, cell, edge_index, edge_shift, strain, local = _inputs()
    pos, strain = pos.clone().requires_grad_(True), strain.clone().requires_grad_(True)
    e = torch.stack([torch.stack([strain[0], strain[3], strain[4]]), torch.stack([strain[3], strain[1], strain[5]]),
                     torch.stack([strain[4], strain[5], strain[2]])])
    vec = (pos[edge_index[0]] - pos[edge_index[1]] + edge_shift @ cell) @ (torch.eye(3, dtype=pos.dtype) + e)
    length = vec.norm(dim=1)
    h, bonds, cutoff = model.ace(model.emb(z), edge_index, vec, length, return_edge_features=True, species=z)
    for layer in model.layers:
        h = layer(h, bonds, edge_index[1], length, cutoff)
    energy = (model.readout(h[:, : model.hidden_dim]).view(-1) * local).sum()
    dpos, dstrain = torch.autograd.grad(energy, (pos, strain))
    half = torch.tensor([1, 1, 1, 0.5, 0.5, 0.5], dtype=pos.dtype)
    return energy.detach(), -dpos, -dstrain * half


@pytest.mark.parametrize("rewrites", (
    {}, {"plain": True}, DEPLOY, dict(DEPLOY, dense_node_maps=True),
    dict(DEPLOY, dense_node_maps=True, fused_node_chain=True, merged_value_out=True, fused_softmax=True),
    dict(DEPLOY, dense_node_maps=True, symmetric_cg=True)), ids=("wrapper", "plain", "deploy", "dense", "chain", "symmetric"))
def test_the_export_is_the_model(model, rewrites):
    _assert_same(program(model, **rewrites)(*_inputs()), reference(model))


def test_ghost_rows_can_be_left_out(model):
    """``local_rows``: node work for the local atoms only."""
    local = int(_inputs()[-1].sum())
    _assert_same(program(model, local_rows=local, **DEPLOY)(*_inputs()), reference(model))


@pytest.mark.parametrize("name", ["bounded", "everything"])
def test_the_force_program_can_be_traced(name):
    """What AOTInductor compiles is a trace of the force program: no value of the traced example may be baked into it."""
    from torch.fx.experimental.proxy_tensor import make_fx

    compiled = program(make(VARIANTS[name]), **DEPLOY)
    example = _inputs()
    traced = make_fx(compiled)(*example)
    other = list(example)
    other[0] = example[0].clone()
    other[0][:8] = torch.tensor([53, 55, 82, 82, 55, 53, 53, 55])
    moved = torch.randn(8, 3, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    other[1] = example[1].clone()
    other[1][:8] += 0.2 * moved
    _assert_same(traced(*other), compiled(*other))
    assert abs(float(traced(*other)[0] - traced(*example)[0])) > 1e-3


@pytest.fixture(scope="module", params=["v2", "bounded", "directional", "density", "everything"])
def saved(request, tmp_path_factory):
    """A checkpoint in single precision, its calculator and its TorchScript export."""
    from flashace.calculator import TransformersACECalculator
    from transformers_ace.deploy import export_lammps_model

    options = VARIANTS["dot" if request.param == "v2" else request.param]
    model = make(options).float()
    folder = tmp_path_factory.mktemp("export")
    config = dict(architecture_version=5, r_max=R_MAX, l_max=2, num_radial=4, hidden_dim=8, num_layers=2, correlation_order=4,
                  correlation_channels=8, attention_num_heads=2, attention_layer_scale_init=1.0, atomic_energies={},
                  **{"attention_mode": "full", **options})
    state = model.state_dict()
    if request.param == "v2":
        config["architecture_version"] = 2
    torch.save({"config": config, "model_state_dict": state}, str(folder / "model.pt"))
    export_lammps_model(folder / "model.pt", folder / "model.ts", ["Cs", "Pb", "I"])
    return TransformersACECalculator(str(folder / "model.pt"), device="cpu"), torch.jit.load(str(folder / "model.ts"))


@pytest.mark.parametrize("atoms", (2, 5, 12))
def test_the_torchscript_export_is_the_calculator(saved, atoms):
    """On cells of other sizes and elements than the example it was traced with."""
    from ase import Atoms

    from transformers_ace.deploy import _example_tensors

    calculator, exported = saved
    rng = np.random.default_rng(atoms)
    a = Atoms(rng.choice([55, 82, 53], atoms), cell=np.eye(3) * 2.6 * atoms ** (1 / 3) + 0.2 * rng.random((3, 3)), pbc=True)
    a.set_scaled_positions(rng.random((atoms, 3)))
    a.calc = calculator
    z, pos, cell, edge_index, edge_shift, strain, local = _example_tensors(a, R_MAX)
    pos.requires_grad_(True), strain.requires_grad_(True)
    energy = exported(z, pos, cell, edge_index, edge_shift, strain, local)
    dpos, dstrain = torch.autograd.grad(energy, (pos, strain))
    forces, stress = a.get_forces(), a.get_stress()            # xx yy zz yz xz xy
    size = np.abs(forces).max()
    assert size > 0.01 and abs(float(energy) - a.get_potential_energy()) < 1e-5 * max(1.0, abs(float(energy)))
    assert np.abs(-dpos.numpy() - forces).max() < 2e-4 * size
    produced = dstrain.numpy() * [1, 1, 1, 0.5, 0.5, 0.5] / a.get_volume()          # xx yy zz xy xz yz
    assert np.abs(produced[[0, 1, 2, 5, 4, 3]] - stress).max() < 2e-4 * np.abs(stress).max()


def _compiled_packages_can_be_built():
    try:
        import torch._inductor.package  # noqa: F401
    except Exception:                                                   # torch 2.2, for example
        return False
    return True


@pytest.mark.skipif(not _compiled_packages_can_be_built(), reason=f"torch {torch.__version__} cannot build AOTInductor packages")
@pytest.mark.parametrize("name", ["bounded", "everything", "elements_and_density"])
def test_the_compiled_package_is_the_calculator(name, tmp_path):
    """The package that ``pair_style transformers_ace/aot`` loads, through the loader that it uses: energy, forces and virial of cells
    with other sizes and elements than the example it was compiled with."""
    from ase import Atoms

    from flashace.calculator import TransformersACECalculator
    from transformers_ace.aot import load_aot_force_program, pad_lammps_inputs
    from transformers_ace.aot_deploy import compile_lammps_aot_model
    from transformers_ace.deploy import _example_tensors

    options = VARIANTS[name]
    config = dict(architecture_version=5, r_max=R_MAX, l_max=2, num_radial=4, hidden_dim=8, num_layers=2, correlation_order=4,
                  correlation_channels=8, attention_num_heads=2, attention_layer_scale_init=1.0,
                  atomic_energies={55: -551.2, 82: -48000.5, 53: -8100.25}, **{"attention_mode": "full", **options})
    torch.save({"config": config, "model_state_dict": make(options).float().state_dict()}, str(tmp_path / "model.pt"))
    package = compile_lammps_aot_model(tmp_path / "model.pt", tmp_path / "model.pt2", ["Cs", "Pb", "I"], max_atoms=16, max_edges=1024,
                                       device="cpu")
    run, calculator = load_aot_force_program(package), TransformersACECalculator(str(tmp_path / "model.pt"), device="cpu")
    for atoms in (1, 5, 12):
        rng = np.random.default_rng(atoms)
        a = Atoms(rng.choice([55, 82, 53], atoms), cell=np.eye(3) * 2.6 * atoms ** (1 / 3) + 0.2 * rng.random((3, 3)), pbc=True)
        a.set_scaled_positions(rng.random((atoms, 3)))
        a.calc = calculator
        energy, forces, virial = (x.detach().double().numpy() for x in run(*pad_lammps_inputs(_example_tensors(a, R_MAX), 16, 1024, R_MAX)))
        expected, stress = a.get_forces(), a.get_stress(voigt=False)
        w = -a.get_volume() * stress[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]          # xx yy zz xy xz yz
        size = max(np.abs(expected).max(), np.abs(w).max())
        assert size > 0.01
        assert abs(float(energy) - a.get_potential_energy()) < 0.01                    # single precision at -1e5 eV
        assert np.abs(forces[:atoms] - expected).max() < 2e-4 * size and np.abs(forces[atoms:]).max() == 0.0
        assert np.abs(np.ravel(virial) - w).max() < 2e-4 * size


def test_an_atom_without_neighbours_in_the_torchscript_export(saved):
    """A LAMMPS domain can hold atoms without any neighbour."""
    from ase import Atoms

    calculator, exported = saved
    a = Atoms([82], cell=np.eye(3) * 30, pbc=True)
    a.calc = calculator
    none = torch.zeros((2, 0), dtype=torch.long)
    energy = exported(torch.tensor([82]), torch.zeros(1, 3), torch.eye(3) * 30, none, torch.zeros(0, 3), torch.zeros(6), torch.ones(1))
    assert float(energy) == pytest.approx(a.get_potential_energy(), abs=1e-5)


@pytest.mark.parametrize("options", ({"attention_score": "bounded"}, {"attention_density": "directional"}))
def test_the_kernels_that_hold_v2_formulas_refuse_v5(options):
    with pytest.raises(NotImplementedError, match="v5"):
        program(make(options), **DEPLOY, spline_knots=64)


def test_v2_without_attention_can_be_exported():
    """The rewrite of the attention block failed on a block that has none."""
    model = make({"attention_mode": "none"}, TransformersACE)
    _assert_same(program(model, **DEPLOY)(*_inputs()), reference(model))
