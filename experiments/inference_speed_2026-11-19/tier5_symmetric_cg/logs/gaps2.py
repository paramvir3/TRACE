"""GPU busy/idle over the last 100 model calls (marked by the _att_fwd kernel, one per call): window from the start of
the 100th-last call's first kernel to the end of the last kernel. Gaps split into those inside a model call and those
between calls."""
import sqlite3, sys
db = sqlite3.connect(sys.argv[1])
names = dict(db.execute("select id, value from StringIds"))
ks = db.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
att = [s for s, e, n in ks if names[n] == "_att_fwd"]
iv = [(s, e) for s, e, _ in ks]
for t in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
    iv += db.execute(f"select start, end from {t}").fetchall()
iv.sort()
# a call starts with the first kernel after the previous call's last kernel; approximate call boundaries by the
# kernel "trace_cg_*_fwd"? use the first kernel of the run's per-call pattern: the first kernel after the gap that
# precedes each _att_fwd. Simpler: window = [start of 100th-last _att_fwd minus its in-call offset, end].
fwd = [s for s, e, n in ks if names[n].endswith("_fwd") and names[n].startswith("trace_cg")]
w0 = fwd[-200] if len(fwd) >= 200 else fwd[0]   # 2 CG fwd launches per call (two contractions? one per call per op)
w1 = max(e for _, e in iv)
iv = [(max(s, w0), min(e, w1)) for s, e in iv if e > w0]
busy, gaps, cs, ce = 0, [], iv[0][0], iv[0][1]
for s, e in iv[1:]:
    if s > ce: busy += ce - cs; gaps.append(s - ce); cs, ce = s, e
    else: ce = max(ce, e)
busy += ce - cs; wall = w1 - w0
ncalls = sum(1 for s in att if s >= w0)
big = sorted(gaps)[-ncalls:]
print(f"calls {ncalls}  wall {wall/1e6:.2f} ms ({wall/1e6/ncalls:.3f} ms/call)  GPU busy {busy/1e6/ncalls:.3f} ms/call "
      f"({100*busy/wall:.1f}%)  idle {(wall-busy)/1e6/ncalls:.3f} ms/call; largest {ncalls} gaps (between calls) "
      f"{sum(big)/1e6/ncalls:.3f} ms/call, the rest {(sum(gaps)-sum(big))/1e6/ncalls:.3f} ms/call")
