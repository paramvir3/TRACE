"""TRACE inside LAMMPS, on the CPU: both pair styles give the calculator's energy, forces and pressure, for v2 and v5.

    TRACE_LMP=/path/to/lmp python -m pytest tests/test_lammps_runs.py

``lmp`` is a LAMMPS patched with ``lammps/pair_style/patch_lammps.sh`` (no GPU needed; see docs/LAMMPS.md).  ``TRACE_MPIRUN``
is the MPI launcher (default ``mpirun``).  The compiled packages of ``transformers_ace/aot`` need LibTorch 2.8 or newer, here and
in that LAMMPS.
"""
import os
import re
import shlex
import shutil
import subprocess

import numpy as np
import pytest
import torch

from test_export_v5 import R_MAX, VARIANTS, make

LMP = os.environ.get("TRACE_LMP")
MPIRUN = shlex.split(os.environ.get("TRACE_MPIRUN", "mpirun"))
BAR = 1.602176634e6                                                     # 1 eV/A^3
ENERGIES = {55: -551.2, 82: -1480.5, 53: -310.25}
MODELS = {"v2": (2, {}), "bounded": (5, VARIANTS["bounded"]), "density": (5, VARIANTS["elements_and_density"])}
KINDS = ["torchscript", "aot"]
pytestmark = pytest.mark.skipif(not LMP, reason="needs TRACE_LMP, a LAMMPS with TRACE's pair styles")


def packages():
    try:
        import torch._inductor.package  # noqa: F401
    except Exception:
        return False
    return True


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    """``model(name, kind)``: the checkpoint's calculator and the two LAMMPS lines that load its export."""
    from flashace.calculator import TransformersACECalculator
    from transformers_ace.aot_deploy import compile_lammps_aot_model
    from transformers_ace.deploy import export_lammps_model

    folder, made = tmp_path_factory.mktemp("models"), {}

    def get(name, kind):
        if kind == "aot" and not packages():
            pytest.skip(f"torch {torch.__version__} cannot build AOTInductor packages")
        version, options = MODELS[name]
        checkpoint = folder / f"{name}.pt"
        if name not in made:
            config = dict(architecture_version=version, r_max=R_MAX, l_max=2, num_radial=4, hidden_dim=8, num_layers=2, correlation_order=4,
                          correlation_channels=8, attention_num_heads=2, attention_layer_scale_init=1.0, atomic_energies=ENERGIES,
                          **{"attention_mode": "full", **options})
            torch.save({"config": config, "model_state_dict": make(options).float().state_dict()}, str(checkpoint))
            made[name] = TransformersACECalculator(str(checkpoint), device="cpu")
        style, path = {"torchscript": ("transformers_ace", folder / f"{name}.ts"), "aot": ("transformers_ace/aot", folder / f"{name}.pt2")}[kind]
        if not path.exists():
            if kind == "aot":
                compile_lammps_aot_model(checkpoint, path, ["Cs", "Pb", "I"], max_atoms=2000, max_edges=8000, device="cpu")
            else:
                export_lammps_model(checkpoint, path, ["Cs", "Pb", "I"])
        return made[name], style, path

    return get


def cell(atoms, seed=0, tilt=True, size=2.9):
    from ase import Atoms

    rng = np.random.default_rng(seed)
    h = np.diag(size * atoms ** (1 / 3) * np.array([1.0, 1.1, 0.95]))
    if tilt:
        h[1, 0], h[2, 0], h[2, 1] = 0.21 * h[0, 0], -0.13 * h[0, 0], 0.17 * h[1, 1]         # LAMMPS's restricted triclinic cell
    a = Atoms(rng.permutation(([55, 82, 53, 53, 53] * atoms)[:atoms]), cell=h, pbc=True)
    points = rng.random((atoms, 3))
    a.set_scaled_positions(points)
    for _ in range(200):                                                # no two atoms closer than 1.5 A
        d = a.get_all_distances(mic=True, vector=True)
        r = np.linalg.norm(d, axis=-1) + 9 * np.eye(atoms)
        close = np.where(r < 1.5, (1.55 - r) / 2, 0.0)
        if not close.any():
            break
        a.positions -= (close[..., None] * d / r[..., None]).sum(axis=1)
    a.wrap()
    return a


def lammps(folder, atoms, style, commands, ranks=1, units="metal", atom_style="atomic", read="", after="", check=True):
    """Runs LAMMPS and returns its log; ``read`` belongs to ``read_data``, ``after`` follows it, ``commands`` follow the pair style."""
    from ase.io import write

    write(str(folder / "data"), atoms, format="lammps-data", specorder=["Cs", "Pb", "I"], masses=True, atom_style=atom_style)
    (folder / "in.run").write_text(f"units {units}\natom_style {atom_style}\natom_modify map yes\nnewton on\nboundary p p p\n"
                                   f"read_data data {read}\n{after}\n{style}\n{commands}\n")
    environment = dict(os.environ, OMP_NUM_THREADS="1")
    if shutil.which("sw_vers"):                                         # macOS: compiled packages look for libc++ by @rpath
        environment["DYLD_FALLBACK_LIBRARY_PATH"] = "/usr/lib"
    done = subprocess.run([*(MPIRUN + ["-np", str(ranks)] if ranks > 1 else []), LMP, "-in", "in.run", "-log", "log.run", "-screen", "none"],
                          cwd=folder, capture_output=True, text=True, timeout=300, env=environment)
    text = (folder / "log.run").read_text() + done.stdout + done.stderr
    if check:
        assert done.returncode == 0, text[-2000:]
        return text
    return done.returncode, text


def pair(style, path, extra=""):
    return f"pair_style {style}{extra}\npair_coeff * * {path} Cs Pb I"


STATIC = ("thermo_style custom step pe pxx pyy pzz pxy pxz pyz\nthermo_modify format float %.12g\n"
          "dump f all custom 1 forces id fx fy fz\ndump_modify f sort id format float %.12g\nrun 0")


def results(folder, log):
    """Energy (eV), forces (eV/A) and stress (xx yy zz xy xz yz, eV/A^3) of a static run."""
    row = re.search(r"^ *Step .*\n *(.*)$", log, re.M).group(1).split()
    forces = np.loadtxt(str(folder / "forces"), skiprows=9, ndmin=2)[:, 1:]
    return float(row[1]), forces, -np.array(row[2:8], dtype=float) / BAR


def expected(calculator, atoms):
    atoms = atoms.copy()
    atoms.calc = calculator
    return atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress(voigt=False)[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]


def same(produced, reference, tolerance=2e-4):
    """Relative to the largest force and stress; the energy to single precision."""
    size, stress = np.abs(reference[1]).max(), np.abs(reference[2]).max()
    assert size > 0.01 and stress > 1e-5
    assert abs(produced[0] - reference[0]) < 1e-6 * abs(reference[0]) + 1e-5
    assert np.abs(produced[1] - reference[1]).max() < tolerance * size
    assert np.abs(produced[2] - reference[2]).max() < tolerance * stress


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", list(MODELS))
def test_lammps_gives_the_calculators_energy_forces_and_pressure(name, kind, model, tmp_path):
    calculator, style, path = model(name, kind)
    for seed, atoms, tilt in ((0, 40, False), (1, 40, True), (2, 5, True)):         # 5 atoms: a cell smaller than the cutoff
        a = cell(atoms, seed, tilt)
        same(results(tmp_path, lammps(tmp_path, a, pair(style, path), STATIC)), expected(calculator, a))


@pytest.mark.parametrize("kind", KINDS)
def test_two_ranks_give_what_one_gives(kind, model, tmp_path):
    calculator, style, path = model("bounded", kind)
    a = cell(60, 3)
    same(results(tmp_path, lammps(tmp_path, a, pair(style, path), STATIC, ranks=2)), expected(calculator, a))


@pytest.mark.parametrize("kind", KINDS)
def test_atoms_without_neighbours(kind, model, tmp_path):
    from ase import Atoms

    calculator, style, path = model("bounded", kind)
    a = Atoms([55, 82], [[1, 1, 1], [11, 11, 11]], cell=np.eye(3) * 20, pbc=True)
    energy, forces, stress = results(tmp_path, lammps(tmp_path, a, pair(style, path), STATIC))
    assert abs(energy - expected(calculator, a)[0]) < 1e-3 and np.abs(forces).max() == 0.0 and np.abs(stress).max() == 0.0


@pytest.mark.parametrize("kind", KINDS)
def test_other_units_are_refused(kind, model, tmp_path):
    """The model speaks eV and Angstrom; LAMMPS would take its numbers as kcal/mol without a word (its default is even ``lj``)."""
    _, style, path = model("bounded", kind)
    code, text = lammps(tmp_path, cell(40), pair(style, path), "run 0", units="real", check=False)
    assert code != 0 and "units metal" in text


@pytest.mark.parametrize("ranks", (1, 2))
@pytest.mark.parametrize("kind", KINDS)
def test_the_pressure_beside_another_pair_style(kind, ranks, model, tmp_path):
    """``hybrid/overlay`` takes the virial from sum x f if it may, but on one rank the ghosts' forces are already with their owners."""
    calculator, style, path = model("bounded", kind)
    a = cell(40, 4)
    both = f"pair_style hybrid/overlay {style} lj/cut 3.0\npair_coeff * * {style} {path} Cs Pb I\npair_coeff * * lj/cut 0.0 1.0"
    same(results(tmp_path, lammps(tmp_path, a, both, STATIC, ranks=ranks)), expected(calculator, a))


@pytest.mark.parametrize("kind", KINDS)
def test_pair_energies_are_refused(kind, model, tmp_path):
    """A many-body energy has no energy per pair; without the refusal ``compute group/group`` reports 0."""
    _, style, path = model("bounded", kind)
    code, text = lammps(tmp_path, cell(40), pair(style, path), "group g type 1\ncompute c g group/group all\nthermo_style custom step c_c\nrun 0",
                        check=False)
    assert code != 0 and "group/group" in text


@pytest.mark.parametrize("kind", KINDS)
def test_two_types_of_one_element(kind, model, tmp_path):
    calculator, style, path = model("bounded", kind)
    a = cell(40, 6)
    other = np.where(a.numbers == 53)[0][::2] + 1
    types = f"pair_style {style}\npair_coeff * * {path} Cs Pb I I"
    same(results(tmp_path, lammps(tmp_path, a, types, STATIC, after=f"group g id {' '.join(map(str, other))}\nset group g type 4\nmass 4 126.9",
                                  read="extra/atom/types 1")), expected(calculator, a))


@pytest.mark.parametrize("kind", KINDS)
def test_bonded_atoms_are_neighbours(kind, model, tmp_path):
    """By default LAMMPS leaves atoms that are up to three bonds apart out of its neighbour lists; the model needs them all."""
    if "MOLECULE" not in subprocess.run([LMP, "-h"], capture_output=True, text=True).stdout:
        pytest.skip("this LAMMPS has no bonds (package MOLECULE)")
    calculator, style, path = model("bounded", kind)
    a = cell(40, 7)
    close = np.argwhere(np.triu(a.get_all_distances(mic=True) < 2.5, 1))[:6] + 1
    assert len(close) == 6
    bonds = "".join(f"create_bonds single/bond 1 {i} {j}\n" for i, j in close)
    run = dict(atom_style="full", read="extra/bond/types 1 extra/bond/per/atom 6 extra/special/per/atom 40",
               after=f"bond_style zero\nbond_coeff *\n{bonds}")
    code, text = lammps(tmp_path, a, pair(style, path), STATIC, check=False, **run)
    assert code != 0 and "special_bonds lj/coul 1 1 1" in text
    run["after"] = "special_bonds lj/coul 1 1 1\n" + run["after"]
    same(results(tmp_path, lammps(tmp_path, a, pair(style, path), STATIC, **run)), expected(calculator, a))


@pytest.mark.parametrize("kind", KINDS)
def test_forces_do_not_depend_on_the_place_in_a_large_box(kind, model, tmp_path):
    """Coordinates are rounded to single precision, 1.5e-5 A at 200 A.  Distances must not be."""
    from ase import Atoms

    calculator, style, path = model("bounded", kind)
    cluster = cell(20, 5, tilt=False)
    a = Atoms(cluster.numbers, cluster.positions, cell=np.eye(3) * 260, pbc=True)
    near = expected(calculator, a)
    a.positions += [220.013, 231.037, 209.071]
    far = results(tmp_path, lammps(tmp_path, a, pair(style, path), STATIC))
    assert np.abs(far[1] - near[1]).max() < 2e-6 * max(1.0, np.abs(near[1]).max())
