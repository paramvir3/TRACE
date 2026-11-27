"""Score the short NVE check after the review fixes (section P): 2 GPUs, newton off, seed 7, against section N's
same-seed run (logs/t70) over the same steps. Bars pre-registered before the run:
  B1 step-0 PotEng and TotEng: abs(new - old) <= 8 eps32 abs(E)
  B2 detrended std of TotEng after t0 (1 ps CsPbI3, 0.5 ps water), new / old, in [0.8, 1.25]
  B3 run complete, Dangerous builds = 0, no lost atoms
Reported, no bar: the TotEng divergence over the first 20 thermo rows."""
import pathlib, sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t70"))
from score_t70 import read  # noqa: E402

EPS32 = float(np.finfo(np.float32).eps)
CASES = {"cs50": (51200, 1.0), "wat50": (54000, 0.5)}


def detrended_std(t, e, t0):
    k = t >= t0
    t, e = t[k], e[k]
    X = np.vstack([np.ones_like(t), t - t.mean()]).T
    b, *_ = np.linalg.lstsq(X, e, rcond=None)
    return float((e - X @ b).std(ddof=2))


ok = True
for s, (nat, t0) in CASES.items():
    new, stable, _ = read(HERE / f"log.nve_C_off_{s}_s7")
    old, _, _ = read(HERE.parent / "t70" / f"log.nve_C_off_{s}_s7")
    n = len(new["Step"])
    assert np.array_equal(new["Step"], old["Step"][:n]), "thermo steps differ"
    o = {k: v[:n] for k, v in old.items()}
    b1 = all(abs(new[c][0] - o[c][0]) <= 8 * EPS32 * abs(o[c][0]) for c in ("PotEng", "TotEng"))
    ratio = detrended_std(new["Time"], new["TotEng"], t0) / detrended_std(o["Time"], o["TotEng"], t0)
    b2 = 0.8 <= ratio <= 1.25
    div = np.abs(new["TotEng"][:20] - o["TotEng"][:20]) / nat * 1e6
    print(f"{s}: steps {int(new['Step'][-1])}; B1 step-0 dPE {new['PotEng'][0] - o['PotEng'][0]:+.3e} eV, "
          f"dTotE {new['TotEng'][0] - o['TotEng'][0]:+.3e} eV (bar {8 * EPS32 * abs(o['TotEng'][0]):.2e}) "
          f"{'PASS' if b1 else 'FAIL'}; B2 fluctuation ratio {ratio:.3f} {'PASS' if b2 else 'FAIL'}; "
          f"B3 {'PASS' if stable else 'FAIL'}; first-20-row TotEng divergence max {div.max():.3f} ueV/atom")
    ok &= b1 and b2 and stable
print("ALL PASS" if ok else "SOME FAIL")
sys.exit(0 if ok else 1)
