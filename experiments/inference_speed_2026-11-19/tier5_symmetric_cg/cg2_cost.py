"""5.2 cost model for the second contraction B(C1, A), irreps 16x0e+8x1o+4x2e (both inputs and output), per atom.
current: the generated kernel, X_{p,k}[u,v] = sum_ij C a_ui b_vj (nnz u v), then X_k @ W padded to WP = max(16, pow2(w))
         (do u v WP);
nopad:   the same with WP = w (no padding);
fact_b:  contract W with b first, z[u,w,j] = sum_v W[u,v,w] b[v,j] (u v w (2l2+1)), then out[w,k] = sum_{u,i,j} C a z
         (u w nnz);
fact_a:  contract W with a first (u v w (2l1+1) + v w nnz)."""
from e3nn import o3
ir = o3.Irreps("16x0e+8x1o+4x2e")
tp = o3.FullyConnectedTensorProduct(ir, ir, ir)
p2 = lambda x: 1 << (x - 1).bit_length()
tot = dict(current=0, nopad=0, fact_b=0, fact_a=0, best=0)
print(" l1 l2 l3   u  v  w  nnz  current   nopad  fact_b  fact_a")
for ins in tp.instructions:
    (u, (l1, _)), (v, (l2, _)), (w, (l3, _)) = ir[ins.i_in1], ir[ins.i_in2], ir[ins.i_out]
    nnz = int((o3.wigner_3j(l1, l2, l3).abs() > 1e-12).sum())
    do = 2 * l3 + 1
    cur = nnz * u * v + do * u * v * max(16, p2(w))
    nop = nnz * u * v + do * u * v * w
    fb = u * v * w * (2 * l2 + 1) + u * w * nnz
    fa = u * v * w * (2 * l1 + 1) + v * w * nnz
    for k, x in zip(("current", "nopad", "fact_b", "fact_a"), (cur, nop, fb, fa)):
        tot[k] += x
    tot["best"] += min(nop, fb, fa)
    print(f" {l1:2d} {l2:2d} {l3:2d}  {u:2d} {v:2d} {w:2d}  {nnz:3d}  {cur:7d} {nop:7d} {fb:7d} {fa:7d}")
print({k: v for k, v in tot.items()}, " current/best = %.2f, current/nopad = %.2f" % (tot["current"] / tot["best"], tot["current"] / tot["nopad"]))

# With tl.dot's constraint (every dot dimension >= 16, padded to a power of two), M = rows (BN):
P = lambda x: max(16, p2(x))
tot2 = dict(current=0, fact_b=0, fact_a=0, best=0); choice = {}
for ins in tp.instructions:
    (u, (l1, _)), (v, (l2, _)), (w, (l3, _)) = ir[ins.i_in1], ir[ins.i_in2], ir[ins.i_out]
    nnz = int((o3.wigner_3j(l1, l2, l3).abs() > 1e-12).sum()); do = 2 * l3 + 1
    cur = nnz * u * v + do * P(u * v) * P(w)
    fb = (2 * l2 + 1) * P(v) * P(u * w) + u * w * nnz        # z_j = b_j[BN, v] @ W[v, (u w)], then C with a (scalar)
    fa = (2 * l1 + 1) * P(u) * P(v * w) + v * w * nnz
    tot2["current"] += cur; tot2["fact_b"] += fb; tot2["fact_a"] += fa; tot2["best"] += min(cur, fb, fa)
    choice[(l1, l2, l3)] = min((cur, "current"), (fb, "fact_b"), (fa, "fact_a"))
print("with dot padding:", tot2, " current/best = %.2f" % (tot2["current"] / tot2["best"]))
print({k: v[1] for k, v in choice.items()})
