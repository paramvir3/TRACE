"""Score the water NVE runs (README, W1-W5) with the CsPbI3 scorer's measures (../benchmark_conservation/analyse_nve.py)."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "benchmark_conservation"))
import analyse_nve as a  # noqa: E402

a.HERE = pathlib.Path(__file__).resolve().parent / "logs"
a.N_ATOMS = 11664
RUNS = [("kk", 0.0005), ("kk", 0.00025), ("cpu", 0.0005)]


def main(discard=1.0):
    a.DISCARD_PS = discard
    r = {}
    print(f"discard {discard} ps; drift +- SE in micro-eV/atom/ns, fluctuation in micro-eV/atom")
    for code, dt in RUNS:
        s = a.score(a.HERE / f"log.nve_{code}_{dt}")
        r[(code, dt)] = s
        print(f"  {code} {dt * 1e3:.2f} fs: drift {s['drift'] * 1e3:8.3f} +- {s['se'] * 1e3:.3f}  fluct {s['fluct'] * 1e3:.4f}"
              f"  <T> {s['T']:.1f} K  g {s['g']:.1f}  t_end {s['tmax']:.1f} ps  stable {s['stable']}")
    k1, k2, c1 = r[("kk", 0.0005)], r[("kk", 0.00025)], r[("cpu", 0.0005)]
    ratio = k1["fluct"] / k2["fluct"]
    v = {
        "W1 stability": all(x["stable"] for x in r.values()),
        f"W3 fluct(0.5)/fluct(0.25) = {ratio:.2f} in [2, 8]": 2 <= ratio <= 8,
        "W4 |drift(0.25)| <= |drift(0.5)| + 2SE": abs(k2["drift"]) <= abs(k1["drift"]) + 2 * np.hypot(k1["se"], k2["se"]),
        "W5 |drift kk - drift cpu| <= 2SE (0.5 fs)": abs(k1["drift"] - c1["drift"]) <= 2 * np.hypot(k1["se"], c1["se"]),
    }
    for k, ok in v.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {k}")
    return all(v.values())


if __name__ == "__main__":
    ok = main(1.0)
    print()
    for d in (2.0, 5.0):
        main(d)
        print()
    sys.exit(0 if ok else 1)
