"""Score the two-GPU water check (README, pre-registered step 4) from logs/mg/: B and C against A."""
import pathlib
import sys

import numpy as np

L = pathlib.Path(__file__).resolve().parent / "logs" / "mg"


def thermo(c):
    lines = (L / f"log.{c}").read_text().splitlines()
    i = next(k for k, s in enumerate(lines) if s.split()[:2] == ["Step", "PotEng"])
    return dict(zip(lines[i].split(), map(float, lines[i + 1].split())))


def forces(c):
    rows = (L / f"f_{c}.txt").read_text().splitlines()
    a = np.loadtxt(rows[rows.index("ITEM: ATOMS id fx fy fz") + 1:])
    assert np.all(a[:, 0] == np.arange(1, len(a) + 1))
    return a[:, 1:]


tA, fA = thermo("A"), forces("A")
ok = True
for c, name in (("B", "2 ranks, one GPU"), ("C", "pc10 + pc38")):
    t, f = thermo(c), forces(c)
    dE, dF = abs(t["PotEng"] - tA["PotEng"]), np.abs(f - fA).max()
    dP = abs(t["Press"] - tA["Press"]) / abs(tA["Press"])
    p = dE <= 1e-4 and dF <= 1e-5
    ok &= p
    print(f"{name}: |dE| {dE:.1e} eV  max|dF| {dF:.1e} eV/A (max|F| {np.abs(fA).max():.2f})  |dP|/|P| {dP:.1e}  "
          f"{'PASS' if p else 'FAIL'}")
print("ALL PASS" if ok else "SOME FAIL")
sys.exit(0 if ok else 1)
