from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_native_pair_style_allows_mpi_with_newton_guard():
    source = (ROOT / "lammps/pair_style/pair_transformers_ace.cpp").read_text()

    assert "comm->nprocs != 1" not in source
    assert "force->newton_pair" in source
    assert "reverse-communicated" in source
    assert "local_rank() % count" in source


def test_every_pair_style_enforces_the_model_unit_system():
    """One check for all (tests/test_lammps_runs.py sees it work): until 2026-12-25 only the first style had it."""
    folder = ROOT / "lammps/pair_style"
    assert "requires 'units metal'" in (folder / "pair_trace_base.cpp").read_text()
    styles = [folder / "pair_transformers_ace.cpp", folder / "pair_transformers_ace_aot.cpp", folder / "KOKKOS/pair_transformers_ace_aot_kokkos.cpp"]
    assert sorted(styles) == sorted(p for p in folder.rglob("pair_transformers*.cpp"))
    for style in styles:
        setup = style.read_text().split("::init_style()")[1].split("\n}")[0]
        assert 'check_run("transformers_ace' in setup, style.name


def test_native_cuda_path_does_not_claim_million_atom_readiness():
    source = (ROOT / "lammps/pair_style/pair_transformers_ace.cpp").read_text()

    assert "GPU-resident million-atom backend" in source


def test_lammps_examples_use_newton_on_for_parallel_force_comm():
    inputs = [
        ROOT / "lammps/pair_style/in.transformers_ace",
        ROOT / "tests/run_lammps/test_lammps_cspbi3/in.transformers_ace",
        ROOT / "tests/run_lammps/test_plumed_cspbi3/in.transformers_ace",
        ROOT / "tests/run_lammps/test_plumed_cspbi3_2/in.transformers_ace",
    ]

    for path in inputs:
        text = path.read_text()
        assert "newton          on" in text or "newton on" in text
        assert "newton off" not in text
