import torch
ref = torch.load("B_seeded.pt"); C = torch.load("C.pt"); B = torch.load("B_ref.pt"); N = torch.load("B_nudge.pt")
print("snapshots", tuple(ref.shape))
print(f"{'step':>5s} {'C vs B_seeded':>14s} {'B_ref vs B_seeded':>18s} {'B_nudge vs B_ref':>17s}")
for s in (0, 1, 2, 4, 8, 16, 32, 64, 108, 216, 324, 431):
    n = ref[s].double().norm()
    rel = lambda a, b: float((a[s].double() - b[s].double()).norm() / n)
    print(f"{s+1:5d} {rel(C, ref):14.3e} {rel(B, ref):18.3e} {rel(N, B):17.3e}")
d = (C[0].double() - ref[0].double()).abs()
print("step 1: max |C - B_seeded| =", float(d.max()), " elements differing:", int((d > 0).sum()), "of", d.numel())
print("bitwise equal at step 1:", bool(torch.equal(C[0], ref[0])))
