"""GPU busy vs idle in an Nsight sqlite: union of kernel and memcpy/memset intervals over the last FRAC of the run
(the timed 100 steps of 130), and the idle gaps by size."""
import sqlite3, sys
db = sqlite3.connect(sys.argv[1]); FRAC = 0.6
iv = []
for t in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
    try: iv += db.execute(f"select start, end from {t}").fetchall()
    except sqlite3.OperationalError: pass
iv.sort(); t0, t1 = iv[0][0], max(e for _, e in iv)
cut = t1 - FRAC * (t1 - t0); iv = [(max(s, cut), e) for s, e in iv if e > cut]
busy, gaps, cs, ce = 0, [], iv[0][0], iv[0][1]
for s, e in iv[1:]:
    if s > ce: busy += ce - cs; gaps.append(s - ce); cs, ce = s, e
    else: ce = max(ce, e)
busy += ce - cs; wall = ce - iv[0][0]
big = [g for g in gaps if g > 20e3]
print(f"window {wall/1e6:.1f} ms  busy {busy/1e6:.1f} ms ({100*busy/wall:.1f}%)  idle {(wall-busy)/1e6:.1f} ms; "
      f"gaps >20us: {len(big)} totalling {sum(big)/1e6:.2f} ms, largest {max(gaps)/1e3:.0f} us; gaps <=20us total {(sum(gaps)-sum(big))/1e6:.2f} ms")
k = db.execute("select count(*) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
print("kernels", k)
