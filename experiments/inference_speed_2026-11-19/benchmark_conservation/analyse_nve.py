"""Score the step-2 NVE runs against the pre-registered criteria C1-C5 (README, "Step 2").

drift: least-squares slope of TotEng(t) after discarding the first 1 ps, in meV/atom/ns.
SE of the drift: the ordinary-least-squares SE, inflated by sqrt(g), where g is the statistical inefficiency of the
residuals from block averaging (g(L) = L var(block means) / var(residuals), taken as the maximum over block lengths
L = 5 ... N/10 samples, i.e. the plateau or its conservative upper end).
fluctuation: standard deviation of the residuals, in meV/atom.
"""
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent / "logs"
N_ATOMS = 10240
DISCARD_PS = 1.0
RUNS = [("trace_kk", 0.002), ("trace_kk", 0.001), ("trace_cpu", 0.002),
        ("sym32", 0.002), ("sym32", 0.001), ("symmix", 0.002), ("symmix", 0.001)]


def read(path):
    rows, header, ok = [], None, True
    for line in path.read_text().splitlines():
        s = line.split()
        if s[:2] == ["Step", "Time"]:
            header = s
            continue
        if header and len(s) == len(header) and re.fullmatch(r"\d+", s[0]):
            rows.append([float(x) for x in s])
        elif header and s[:2] == ["Loop", "time"]:
            header = None
    a = np.array(rows)
    cols = {h: a[:, i] for i, h in enumerate(header or ["Step", "Time", "Temp", "PotEng", "KinEng", "TotEng", "Press"])}
    text = path.read_text()
    stable = ("Dangerous builds = 0" in text) and ("Lost atoms" not in text) and ("Loop time" in text)
    return cols, stable


def score(path):
    c, stable = read(path)
    t, e = c["Time"], c["TotEng"]
    keep = t >= DISCARD_PS
    t, e = t[keep], e[keep] - e[keep][0]
    X = np.vstack([np.ones_like(t), t - t.mean()]).T
    beta, *_ = np.linalg.lstsq(X, e, rcond=None)
    r = e - X @ beta
    n = len(r)
    se_ols = np.sqrt(r.var(ddof=2) / np.sum((t - t.mean()) ** 2))
    g = 1.0
    for L in range(5, n // 10 + 1):
        nb = n // L
        m = r[: nb * L].reshape(nb, L).mean(axis=1)
        g = max(g, L * m.var(ddof=1) / r.var(ddof=1))
    to = 1e3 * 1e3 / N_ATOMS  # eV/ps -> meV/atom/ns
    return dict(drift=beta[1] * to, se=se_ols * np.sqrt(g) * to, fluct=r.std(ddof=2) * 1e3 / N_ATOMS,
                g=g, n=n, stable=stable, T=c["Temp"].mean(), Tend=c["Temp"][-1], tmax=c["Time"][-1])


def main():
    res = {}
    print(f"{'run':<18}{'drift meV/at/ns':>16}{'SE':>8}{'fluct meV/at':>14}{'g':>7}{'<T> K':>8}{'t_end ps':>9}  C1")
    for code, dt in RUNS:
        s = score(HERE / f"log.{code}_cs_{dt}")
        res[(code, dt)] = s
        print(f"{code + ' ' + str(dt * 1e3) + ' fs':<18}{s['drift']:>16.4f}{s['se']:>8.4f}{s['fluct']:>14.5f}"
              f"{s['g']:>7.1f}{s['T']:>8.1f}{s['tmax']:>9.1f}  {'ok' if s['stable'] else 'FAIL'}")

    def within(a, b):  # |a| <= |b| + 2 SE combined
        return abs(a["drift"]) <= abs(b["drift"]) + 2 * np.hypot(a["se"], b["se"])

    k2, k1, cpu, s2 = res[("trace_kk", 0.002)], res[("trace_kk", 0.001)], res[("trace_cpu", 0.002)], res[("sym32", 0.002)]
    ratio = k2["fluct"] / k1["fluct"]
    verdict = {
        "C1 stability": all(v["stable"] for v in res.values()),
        "C2 |drift TRACE| <= |drift Sym32| + 2SE (2 fs)": within(k2, s2),
        f"C3 fluct(2 fs)/fluct(1 fs) = {ratio:.2f} in [2, 8]": 2 <= ratio <= 8,
        "C4 |drift(1 fs)| <= |drift(2 fs)| + 2SE": within(k1, k2),
        "C5 |drift Kokkos - drift CPU| <= 2SE (2 fs)":
            abs(k2["drift"] - cpu["drift"]) <= 2 * np.hypot(k2["se"], cpu["se"]),
    }
    print()
    for k, v in verdict.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    for code in ("sym32", "symmix"):
        print(f"(reference) {code}: fluct ratio {res[(code, 0.002)]['fluct'] / res[(code, 0.001)]['fluct']:.2f}")
    return 0 if all(verdict.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
