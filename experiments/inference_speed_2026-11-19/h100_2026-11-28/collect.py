"""Tables from the H100 benchmark logs (2026-11-28). Usage: python collect.py OUTDIR

Per (system, style): the 100 timed steps' Loop time over the repeats -> median, min, max ms/step; us/atom/step and
ns/day = dt x 86400 s / (s per step), dt = 2 fs for CsPbI3 (its MD timestep) and 0.5 fs for water (a force evaluation
at frozen positions, reported at 0.5 fs as in the README); for CsPbI3 it is checked against LAMMPS's own
"Performance: ... ns/day" line of the median run (which uses LAMMPS's own loop time, so the two must agree);
peak GPU memory; LAMMPS's timing breakdown and neighbour-list build count of the median run.
S1 (pre-registered): step-0 PotEng of the first run (the exact replica of data.NVT) against n x E(10,240) of the same
style and repeat 1; bar |dE| / |E| <= 1e-6.
S2: |TotEng(100) - TotEng(0)| / |TotEng| of the timed run (CsPbI3 only).
"""
import re
import sys
from pathlib import Path
from statistics import median

OUT = Path(sys.argv[1])
NATOMS = {"cs10k": 10240, "cs20k": 20480, "cs41k": 40960, "cs102k": 102400, "cs205k": 204800, "cs410k": 409600,
          "cs819k": 819200, "cs1638k": 1638400, "cs3277k": 3276800, "water": 11664, "water54k": 54000}
NREP = {k: v // 10240 for k, v in NATOMS.items() if k.startswith("cs")}
DT_FS = {"cs": 2.0, "water": 0.5}


def thermo_blocks(text):
    blocks, cur, head = [], None, None
    for line in text.splitlines():
        w = line.split()
        if w[:1] == ["Step"]:
            head, cur = w, []
            blocks.append(cur)
        elif cur is not None and w and re.fullmatch(r"-?\d+", w[0]) and len(w) == len(head):
            cur.append(dict(zip(head, map(float, w))))
        elif line.startswith("Loop time"):
            cur = None
    return blocks


def breakdown(text):
    out = {}
    part = text.split("MPI task timing breakdown")[-1]
    for name in ("Pair", "Neigh", "Comm", "Modify", "Output", "Other"):
        m = re.search(rf"^{name}\s*\|\s*([\d.e+-]+)\s*\|\s*([\d.e+-]+)\s*\|\s*([\d.e+-]+)\s*\|\s*([\d.e+-]+)\s*\|\s*([\d.e+-]+)",
                      part, re.M)
        if m:
            out[name] = float(m.group(1))
    m = re.findall(r"Neighbor list builds = (\d+)", text)
    out["builds"] = int(m[-1]) if m else None
    return out


rows = {}
for log in sorted(OUT.glob("log.*_r[0-9]*")):
    if log.suffix in (".out", ".mem"):
        continue
    m = re.fullmatch(r"log\.(kk|aot|ts)_(\w+?)_r(\d+)", log.name)
    if not m:
        continue
    st, sysn, rep = m.group(1), m.group(2), int(m.group(3))
    text = log.read_text(errors="replace")
    loops = re.findall(r"^Loop time of ([\d.e+-]+) on \d+ procs for (\d+) steps", text, re.M)
    mem = Path(str(log) + ".mem")
    peak = None
    if mem.exists():
        pm = re.findall(r"peak_MiB=(\d+)", mem.read_text())
        peak = int(pm[-1]) if pm else None
    if len(loops) < 2 or int(loops[-1][1]) != 100:
        rows.setdefault((sysn, st), []).append({"rep": rep, "failed": True, "peak": peak})
        continue
    b = thermo_blocks(text)
    rows.setdefault((sysn, st), []).append({
        "rep": rep, "failed": False, "loop": float(loops[-1][0]), "peak": peak,
        "pe0": b[0][0]["PotEng"], "first": b[1][0], "last": b[1][-1], "bd": breakdown(text),
        "lmp_nsday": float(re.findall(r"^Performance: ([\d.e+-]+) ns/day", text, re.M)[-1])
                     if re.findall(r"^Performance: ([\d.e+-]+) ns/day", text, re.M) else None})

print("## Timing (100 steps per run; median [min-max] over repeats)\n")
print("| system | atoms | style | repeats | ms/step | spread % | us/atom/step | ns/day | peak GPU MiB | "
      "Pair % | Neigh % | builds | LAMMPS ns/day (median run) |")
print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for (sysn, st), rs in sorted(rows.items(), key=lambda kv: (not kv[0][0].startswith("cs"), NATOMS[kv[0][0]], kv[0][1])):
    ok = [r for r in rs if not r["failed"]]
    nf = len(rs) - len(ok)
    if not ok:
        print(f"| {sysn} | {NATOMS[sysn]:,} | {st} | 0 ok, {nf} failed | | | | | {max((r['peak'] or 0) for r in rs)} | | | |")
        continue
    t = sorted(r["loop"] * 10.0 for r in ok)          # ms per step = loop (s) / 100 * 1000
    med = median(t)
    mr = min(ok, key=lambda r: abs(r["loop"] * 10.0 - med))
    n = NATOMS[sysn]
    dt = DT_FS["cs" if sysn.startswith("cs") else "water"]
    nsday = dt * 1e-6 * 86400.0 / (med * 1e-3)
    bd, tot = mr["bd"], mr["loop"]
    print(f"| {sysn} | {n:,} | {st} | {len(ok)}{f' (+{nf} failed)' if nf else ''} | {med:.3f} [{t[0]:.3f}-{t[-1]:.3f}] | "
          f"{100 * (t[-1] - t[0]) / med:.1f} | {med * 1e3 / n:.4f} | {nsday:.3g} | {max(r['peak'] or 0 for r in ok)} | "
          f"{100 * bd.get('Pair', 0) / tot:.1f} | {100 * bd.get('Neigh', 0) / tot:.1f} | {bd.get('builds')} | "
          f"{mr['lmp_nsday'] if sysn.startswith('cs') else 'n/a (no timestep set)'} |")

print("\n## S1: step-0 PotEng of every repeat against n x E(10,240) of the same style, repeat 1 (bar 1e-6 relative)\n")
for st in ("kk", "aot", "ts"):
    base = [r for r in rows.get(("cs10k", st), []) if not r["failed"] and r["rep"] == 1]
    if not base:
        continue
    e10 = base[0]["pe0"]
    for sysn in NATOMS:
        if not sysn.startswith("cs"):
            continue
        for r in sorted(rows.get((sysn, st), []), key=lambda r: r["rep"]):
            if r["failed"]:
                continue
            rel = abs(r["pe0"] - NREP[sysn] * e10) / abs(r["pe0"])
            print(f"{st} {sysn} r{r['rep']}: PE0 {r['pe0']:.10g}  n*E10k {NREP[sysn] * e10:.10g}  rel {rel:.2e}  "
                  f"{'PASS' if rel <= 1e-6 else 'FAIL'}")
print("\n## Styles at step 0 (same system, repeat 1)\n")
for sysn in NATOMS:
    pe = {st: r["pe0"] for st in ("kk", "aot", "ts") for r in rows.get((sysn, st), [])
          if not r["failed"] and r["rep"] == 1}
    if len(pe) > 1:
        ref = pe.get("aot")
        print(f"{sysn}: " + "  ".join(f"{k} {v:.10g}" for k, v in pe.items()) +
              (f"  max |d| {max(abs(v - ref) for v in pe.values()):.3g} eV" if ref is not None else ""))
print("\n## S2: |TotEng(100) - TotEng(0)| / |TotEng| over the timed 100 steps (CsPbI3)\n")
for (sysn, st), rs in sorted(rows.items(), key=lambda kv: (NATOMS[kv[0][0]], kv[0][1])):
    if not sysn.startswith("cs"):
        continue
    d = [abs(r["last"]["TotEng"] - r["first"]["TotEng"]) / abs(r["first"]["TotEng"]) for r in rs if not r["failed"]]
    if d:
        print(f"{sysn} {st}: max over repeats {max(d):.2e}  (repeats {len(d)})")
