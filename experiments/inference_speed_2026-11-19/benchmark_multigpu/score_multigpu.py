"""Score the 2-GPU correctness check (README, pre-registered bars) from logs/."""
import pathlib
import numpy as np

L = pathlib.Path(__file__).resolve().parent / "logs"


def thermo(name):
    lines = (L / f"log.{name}").read_text().splitlines()
    i = next(k for k, s in enumerate(lines) if s.split()[:2] == ["Step", "PotEng"])
    return dict(zip(lines[i].split(), map(float, lines[i + 1].split())))


def forces(name):
    rows = (L / f"f_{name}.txt").read_text().splitlines()
    i = rows.index("ITEM: ATOMS id fx fy fz")
    a = np.loadtxt(rows[i + 1:])
    assert np.all(a[:, 0] == np.arange(1, len(a) + 1))
    return a[:, 1:]


ok_all = True
for s in ("10k", "20k"):
    tA, fA = thermo(f"A_{s}"), forces(f"A_{s}")
    for c in ["B", "C"] + (["C2"] if s == "10k" else []):
        t, f = thermo(f"{c}_{s}"), forces(f"{c}_{s}")
        dE = abs(t["PotEng"] - tA["PotEng"])
        dF = np.abs(f - fA).max()
        dP = abs(t["Press"] - tA["Press"]) / abs(tA["Press"])
        ok = dE <= 1e-4 and dF <= 1e-5 and dP <= 1e-5
        ok_all &= ok
        print(f"{s} {c:<2} vs A: |dE| {dE:.1e} eV  max|dF| {dF:.1e} eV/A (max|F| {np.abs(fA).max():.2f})  "
              f"|dP|/|P| {dP:.1e}  {'PASS' if ok else 'FAIL'}")
print("ALL PASS" if ok_all else "SOME FAIL")
