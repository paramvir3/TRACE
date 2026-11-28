"""Score section N (README): NVE 1 GPU vs 2 GPUs, seeds 7, 2027, 31415; bars N1-N4 as pre-registered."""
import pathlib, re, sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
NAT = {"cs50": 51200, "wat50": 54000}
SEEDS = (7, 2027, 31415)


def read(p):
    rows, header = [], None
    txt = p.read_text()
    for line in txt.splitlines():
        s = line.split()
        if s[:2] == ["Step", "Time"]:
            header = s; continue
        if header and len(s) == len(header) and re.fullmatch(r"\d+", s[0]):
            rows.append([float(x) for x in s])
        elif header and s[:2] == ["Loop", "time"]:
            header = None
    a = np.array(rows)
    cols = {h: a[:, i] for i, h in enumerate(["Step", "Time", "Temp", "PotEng", "KinEng", "TotEng", "Press"])}
    stable = ("Dangerous builds = 0" in txt) and ("lost atoms" not in txt.lower()) and ("Loop time" in txt)
    m = re.search(r"Performance: .*?([\d.]+) timesteps/s", txt)
    ms = 1e3 / float(m.group(1)) if m else float("nan")
    return cols, stable, ms


def score(p, nat):
    c, stable, ms = read(p)
    t, e = c["Time"], c["TotEng"]
    k = t >= 1.0
    t, e = t[k], e[k] - e[k][0]
    X = np.vstack([np.ones_like(t), t - t.mean()]).T
    b, *_ = np.linalg.lstsq(X, e, rcond=None)
    r = e - X @ b
    n = len(r)
    se = np.sqrt(r.var(ddof=2) / np.sum((t - t.mean()) ** 2))
    g = 1.0
    for L in range(5, n // 10 + 1):
        nb = n // L
        g = max(g, L * r[: nb * L].reshape(nb, L).mean(axis=1).var(ddof=1) / r.var(ddof=1))
    to = 1e9 / nat  # eV/ps -> micro-eV/atom/ns (1e3 ps/ns x 1e6 micro-eV/eV)
    return dict(drift=b[1] * to, se=se * np.sqrt(g) * to, fl=r.std(ddof=2) * 1e6 / nat, stable=stable, ms=ms,
                tend=c["Time"][-1], T=c["Temp"].mean(), temp=c["Temp"], time=c["Time"])


def main():
    ok = {"N1": True, "N2": True}
    n3_fail2, n3_fail3 = 0, 0
    for s, nat in NAT.items():
        diffs, ses = [], []
        print(f"== {s}")
        for seed in SEEDS:
            a = score(HERE / f"log.nve_A_on_{s}_s{seed}", nat)
            c = score(HERE / f"log.nve_C_off_{s}_s{seed}", nat)
            for x in (a, c):
                ok["N1"] &= x["stable"]
            ratio = c["fl"] / a["fl"]
            ok["N2"] &= abs(ratio - 1) <= 0.2
            d = c["drift"] - a["drift"]; sd = np.hypot(a["se"], c["se"])
            if abs(d) > 2 * sd: n3_fail2 += 1
            if abs(d) > 3 * sd: n3_fail3 += 1
            diffs.append(d)
            j = min(len(a["temp"]), len(c["temp"]))
            dT = np.abs(a["temp"][:j] - c["temp"][:j])
            probe = {tp: dT[np.argmin(np.abs(a["time"][:j] - tp))] for tp in (1, 5, 10, 25, 50) if tp <= a["tend"]}
            print(f" seed {seed:>5}: 1GPU {a['drift']:+9.2f} +- {a['se']:6.2f}  2GPU {c['drift']:+9.2f} +- {c['se']:6.2f}"
                  f"  d/SE {d / sd:+5.2f}  fluct {a['fl']:.4f} / {c['fl']:.4f} (ratio {ratio:.3f})"
                  f"  ms {a['ms']:.2f} / {c['ms']:.2f} ({a['ms'] / c['ms']:.2f}x)  <T> {a['T']:.2f} / {c['T']:.2f}"
                  f"  t_end {a['tend']:.1f}/{c['tend']:.1f}  stable {a['stable']}/{c['stable']}")
            print("          |dT| (K) at ps: " + "  ".join(f"{k}: {v:.2e}" for k, v in probe.items()))
        diffs = np.array(diffs)
        se_m = diffs.std(ddof=1) / np.sqrt(len(diffs))
        n4 = abs(diffs.mean()) <= 2 * se_m
        ok[f"N4 {s}"] = n4
        print(f" N4: mean paired difference {diffs.mean():+.2f} +- {se_m:.2f} (seed scatter) -> {'pass' if n4 else 'FAIL'}")
    ok["N3"] = n3_fail3 == 0 and n3_fail2 <= 1
    print(f"N3: {n3_fail2} of 6 beyond 2 SE, {n3_fail3} beyond 3 SE")
    for k, v in ok.items():
        print(f"{'PASS' if v else 'FAIL'} {k}")
    return 0 if all(ok.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
