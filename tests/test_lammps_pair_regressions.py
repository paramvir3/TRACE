"""LAMMPS regressions of the TRACE AOT pair styles (2026-11-27): three bugs a review found that every earlier test
had passed, each pinned by a case that makes the bug's condition occur and asserts that it did.

1. Species cached across a type change without a neighbour-list rebuild (both styles).
   - ``fix sgcmc`` (naive total energy, one rank) flips types in post_force and calls the pair style with no rebuild,
     with the list aged ``every`` steps: the case that reaches the stale cache. At 1e9 K every flip is accepted, so the
     final configuration is the last trial's: the energy the style returned for that trial must equal a fresh
     evaluation of the final configuration (stale species return the unflipped energy instead). Per-call energies
     come from the styles' TRACE_AOT_DEBUG_ENERGY line. (A first version counted acceptances at 1 K expecting none;
     but sgcmc changes the composition, and with Delta mu = 0 flips can be downhill, so that premise was wrong.)
   - ``fix atom/swap`` at 1 K (composition kept, Cs <-> Pb antisites several eV uphill: none accepted) is the guard
     for the common case. In this LAMMPS it rebuilds the list (exchange, borders, build) at the start of every swap
     round, so ago == 0 at each trial and the cache refreshed anyway: it passed on the unfixed styles (measured
     2026-11-27), and the review's claim that atom/swap triggers the bug was wrong.
2. A second ``pair_coeff`` with another element order (Kokkos style kept its first type -> Z table). The energy after
   the change must equal a fresh run with that order, and differ from the first order's (the change matters).
3. ``newton off`` on two ranks where one rank owns no atoms but holds ghosts: that rank skipped the float32 reverse
   communication, and its neighbour waited for it. Energy and forces must match one rank; the debug line of the empty
   rank must show nlocal 0 and ghosts (the condition occurred).

GPU job: runs only where the binaries and packages are given (skipped otherwise):
  TRACE_LMP_KK   LAMMPS with the Kokkos style and the MC package     TRACE_LMP_CPU  LAMMPS with the CPU style and MC
  TRACE_PKG_CS   a Cs Pb I package                                   TRACE_PKG_WAT  an H O package
  TRACE_MPIRUN   mpirun prefix; the test adds -np (default: "mpirun"). Every run goes through it: on pc38 a
                 singleton Kokkos run aborts at start-up (FD_SETSIZE) under the fd limit mpirun needs.
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
from pathlib import Path

import numpy as np
import pytest

LMP_KK, LMP_CPU = os.environ.get("TRACE_LMP_KK"), os.environ.get("TRACE_LMP_CPU")
PKG_CS, PKG_WAT = os.environ.get("TRACE_PKG_CS"), os.environ.get("TRACE_PKG_WAT")
MPIRUN = shlex.split(os.environ.get("TRACE_MPIRUN", "mpirun"))
pytestmark = pytest.mark.skipif(not (LMP_KK and LMP_CPU and PKG_CS and PKG_WAT),
                                reason="needs TRACE_LMP_KK, TRACE_LMP_CPU, TRACE_PKG_CS, TRACE_PKG_WAT (GPU host)")

EPS32 = float(np.finfo(np.float32).eps)
STYLES = {"kk": ("transformers_ace/aot", ["-k", "on", "g", "1", "-sf", "kk"]), "cpu": ("transformers_ace/aot", [])}


def _binary(style):
    return LMP_KK if style == "kk" else LMP_CPU


def _perovskite(path: Path, reps=(3, 3, 3), a=6.29, rattle=0.05, seed=3):
    """Cubic CsPbI3 (Cs at the corner, Pb at the centre, I on the faces), types 1 Cs, 2 Pb, 3 I."""
    from ase import Atoms
    from ase.io import write

    cell = Atoms("CsPbI3", scaled_positions=[(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                 cell=[a, a, a], pbc=True).repeat(reps)
    cell.positions += np.random.default_rng(seed).normal(0.0, rattle, cell.positions.shape)
    write(path, cell, format="lammps-data", specorder=["Cs", "Pb", "I"], masses=True)


def _water_cluster(path: Path, box=200.0, x0=None, seed=5):
    """Four H2O molecules, types 1 H, 2 O, in a cubic box; x0 puts the cluster's lowest x there."""
    from ase import Atoms
    from ase.build import molecule
    from ase.io import write

    atoms = Atoms(cell=[box, box, box], pbc=True)
    rng = np.random.default_rng(seed)
    for k, shift in enumerate([(0, 0, 0), (2.9, 0, 0), (0, 2.9, 0), (1.4, 1.4, 2.6)]):
        w = molecule("H2O")
        w.rotate(rng.uniform(0, 360), "z", center="COM")
        w.translate(np.array(shift) + box / 2)
        atoms += w
    if x0 is not None:
        atoms.positions[:, 0] += x0 - atoms.positions[:, 0].min()
    write(path, atoms, format="lammps-data", specorder=["H", "O"], masses=True)


def _run(tmp: Path, name: str, style: str, body: str, nranks=1, newton="on", env=None, timeout=300):
    ps, flags = STYLES[style]
    if style == "kk":
        flags = flags + ["-pk", "kokkos", "newton", newton, "neigh", "half"]
    inp = tmp / f"in.{name}"
    inp.write_text(f"units metal\natom_style atomic\natom_modify map yes\nnewton {newton}\nboundary p p p\n{body}")
    cmd = MPIRUN + ["-np", str(nranks), _binary(style)] + flags + ["-in", str(inp), "-log", str(tmp / f"log.{name}")]
    run_env = dict(os.environ, **(env or {}))
    proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=timeout, env=run_env)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return (tmp / f"log.{name}").read_text(), proc.stderr


def _thermo(log: str, column: str) -> list[float]:
    lines = log.splitlines()
    out = []
    for i, line in enumerate(lines):
        if line.split()[:1] == ["Step"]:
            k = line.split().index(column)
            for row in lines[i + 1:]:
                if row.startswith("Loop time"):
                    break
                out.append(float(row.split()[k]))
    return out


def _forces(path: Path) -> np.ndarray:
    rows = [line.split() for line in path.read_text().splitlines()]
    start = next(i for i, r in enumerate(rows) if r[:2] == ["ITEM:", "ATOMS"]) + 1
    data = np.array(rows[start:], dtype=float)
    return data[np.argsort(data[:, 0])][:, 1:4]


@pytest.mark.parametrize("style", ["kk", "cpu"])
def test_swap_energies_see_the_new_species(tmp_path, style):
    _perovskite(tmp_path / "cpi.data")
    attempts, every = 12, 5
    # No integrator: atoms do not move, so the list is not rebuilt before the swap step; at the swap, ago = every - 1.
    body = (f"read_data cpi.data\npair_style {STYLES[style][0]}\npair_coeff * * {PKG_CS} Cs Pb I\n"
            "neighbor 1.0 bin\nneigh_modify every 1 delay 0 check yes\n"
            f"fix sw all atom/swap {every} {attempts} 2027 1.0 ke no types 1 2\n"
            f"thermo_style custom step pe f_sw[1] f_sw[2]\nthermo 1\nrun {every}\n")
    log, _ = _run(tmp_path, f"swap_{style}", style, body)
    tried, accepted = _thermo(log, "f_sw[1]")[-1], _thermo(log, "f_sw[2]")[-1]
    assert tried == attempts                         # the swaps were attempted
    builds = int(re.search(r"Neighbor list builds = (\d+)", log).group(1))
    assert builds == 2       # the swap step's forced rebuild and atom/swap's own (LAMMPS's count excludes setup's)
    assert accepted == 0, f"{accepted:.0f} of {attempts} Cs<->Pb swaps accepted at 1 K: stale species (Delta E = 0)"


@pytest.mark.parametrize("style", ["kk", "cpu"])
def test_semi_grand_mc_trial_energies_are_those_of_the_flipped_configuration(tmp_path, style):
    # sgcmc needs each processor cell >= 4 r_c (24 A for r_c = 6 A): 5 x 5 x 5 cells of 6.29 A = 31.4 A.
    _perovskite(tmp_path / "cpi.data", reps=(5, 5, 5))
    every = 5
    # No integrator: atoms do not move, the list is built once at setup and is `every` steps old when sgcmc flips.
    body = (f"read_data cpi.data\npair_style {STYLES[style][0]}\npair_coeff * * {PKG_CS} Cs Pb I\n"
            "neighbor 1.0 bin\nneigh_modify every 1 delay 0 check yes\n"
            f"fix sg all sgcmc {every} 0.03 1.0e9 0.0 0.0 randseed 2027\n"
            f"thermo_style custom step pe f_sg[1] f_sg[2]\nthermo 1\nrun {every}\n"
            "thermo_style custom step pe\nunfix sg\nwrite_data final.data\n")
    log, err = _run(tmp_path, f"sgcmc_{style}", style, body, env={"TRACE_AOT_DEBUG_ENERGY": "1"})
    accepted, rejected = _thermo(log, "f_sg[1]")[-1], _thermo(log, "f_sg[2]")[-1]
    assert accepted > 0 and rejected == 0            # every flip accepted: the final configuration is the last trial's
    builds = int(re.search(r"Neighbor list builds = (\d+)", log).group(1))
    assert builds == 0       # no rebuild during the run (LAMMPS's count excludes setup's)
    calls = [(int(a), int(b), float(c)) for a, b, c in re.findall(r"TRACE-E rank 0 step (\d+) ago (\d+) nall \d+ "
                                                                   r"energy (\S+)", err)]
    trials = [c for c in calls if c[0] == every][1:]    # the first call at that step is the MD force call
    assert len(trials) == 3 * int(accepted)              # per trial: new, old, restore (fix_sgcmc.cpp)
    assert all(ago > 0 for _, ago, _ in trials)          # the stale-cache path was taken
    last_new, initial = trials[-3][2], calls[0][2]
    fresh_body = (f"read_data final.data\npair_style {STYLES[style][0]}\npair_coeff * * {PKG_CS} Cs Pb I\n"
                  "thermo_style custom step pe\nthermo_modify format float %.15g\nrun 0\n")
    fresh, _ = _run(tmp_path, f"sgcmc_fresh_{style}", style, fresh_body)
    reference = _thermo(fresh, "PotEng")[0]
    assert abs(reference - initial) > 1.0                # the flips changed the energy (the condition matters)
    assert abs(last_new - reference) <= 8 * EPS32 * abs(reference), (last_new, reference, initial)


@pytest.mark.parametrize("style", ["kk", "cpu"])
def test_a_second_pair_coeff_takes_effect(tmp_path, style):
    _perovskite(tmp_path / "cpi.data")
    ps = STYLES[style][0]
    head = f"read_data cpi.data\npair_style {ps}\nneighbor 1.0 bin\nthermo_style custom step pe\n"
    thermo = "thermo_modify format float %.15g\n"
    changed, _ = _run(tmp_path, f"recoeff_{style}", style, head + f"pair_coeff * * {PKG_CS} Cs Pb I\n" + thermo
                      + "run 0\n" + f"pair_coeff * * {PKG_CS} I Pb Cs\nrun 0\n")
    fresh, _ = _run(tmp_path, f"fresh_{style}", style, head + f"pair_coeff * * {PKG_CS} I Pb Cs\n" + thermo + "run 0\n")
    first, second = _thermo(changed, "PotEng")[0], _thermo(changed, "PotEng")[-1]
    reference = _thermo(fresh, "PotEng")[0]
    assert abs(first - reference) > 1.0               # the new order changes the energy (the condition matters)
    # Per-atom energies are float32 and the GPU's atomic sums change order between runs: each carries ~eps32 |e_i|,
    # the total ~eps32 sum|e_i| = eps32 |E| (one sign); 8 roundings per atom (measured 2.9e-6 eV = 1.1e-9 |E|).
    assert abs(second - reference) <= 8 * EPS32 * abs(reference), (first, second, reference)


@pytest.mark.parametrize("newton", ["off", "on"])
def test_an_empty_rank_with_ghosts_on_two_ranks(tmp_path, newton):
    # Two ranks split x at 100 A; the cluster starts at x = 100.4 A, so rank 1 owns every atom and rank 0, within the
    # ghost cutoff of it, holds ghosts only.
    _water_cluster(tmp_path / "wat.data", x0=100.4)
    body = (f"processors 2 1 1\nread_data wat.data\npair_style transformers_ace/aot\npair_coeff * * {PKG_WAT} H O\n"
            "neighbor 1.0 bin\nthermo_style custom step pe\nthermo_modify format float %.15g\n"
            "dump d all custom 1 f.{tag} id fx fy fz\ndump_modify d sort id format float %.12g\nrun 0\n")
    one, _ = _run(tmp_path, f"one_{newton}", "kk", body.replace("processors 2 1 1\n", "").format(tag="one"),
                  newton=newton)
    two, err = _run(tmp_path, f"two_{newton}", "kk", body.format(tag="two"), nranks=2, newton=newton,
                    env={"TRACE_AOT_DEBUG_REVERSE": "1"}, timeout=180)
    if newton == "off":   # the empty rank's own line: nlocal 0 and ghosts present
        lines = re.findall(r"reverse_comm start nlocal (\d+) nall (\d+)", err)
        assert any(int(nl) == 0 and int(na) > 0 for nl, na in lines), err[-1500:]
    assert re.search(r"Nlocal:\s+\S+ ave\s+\S+ max\s+0 min", two)
    e1, e2 = _thermo(one, "PotEng")[0], _thermo(two, "PotEng")[0]
    assert abs(e1 - e2) <= 8 * EPS32 * abs(e1), (e1, e2)          # float32 per-atom energies, as above
    f1, f2 = _forces(tmp_path / "f.one"), _forces(tmp_path / "f.two")
    assert float(np.abs(f1).max()) > 0.1
    assert float(np.abs(f1 - f2).max()) <= 1e-5, float(np.abs(f1 - f2).max())
