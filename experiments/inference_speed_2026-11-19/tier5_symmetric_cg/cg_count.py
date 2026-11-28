"""Count multiply-adds per atom of one CG contraction (16x0e+8x1o+4x2e)^2 -> same, three ways:
T: baked dense table nonzeros (current generated kernel); F: factorised, contract weights over the second
input's channel first, then the CG; S: the self-product A x A with symmetric pairs merged (only for contraction 0)."""
import torch, itertools
from e3nn import o3
ir = o3.Irreps("16x0e+8x1o+4x2e")
tp = o3.FullyConnectedTensorProduct(ir, ir, ir, internal_weights=True, shared_weights=True)
T = 0; F = 0; Fbest = 0; rows = []
for ins in tp.instructions:
    m1, (l1, _) = ir[ins.i_in1]; m2, (l2, _) = ir[ins.i_in2]; m3, (l3, _) = ir[ins.i_out]
    w = o3.wigner_3j(l1, l2, l3)
    nnz = int((w.abs() > 1e-12).sum())
    t = m1 * m2 * m3 * nnz
    # factorised A: z[u, w, m2] = sum_v W[u,v,w] y[v,m2]  (m1*m2*m3*(2l2+1)),  then out[w,m3] += CG(x_u, z_uw) (m1*m3*nnz)
    fa = m1 * m2 * m3 * (2 * l2 + 1) + m1 * m3 * nnz
    # factorised B: contract over u first (symmetric)
    fb = m1 * m2 * m3 * (2 * l1 + 1) + m2 * m3 * nnz
    T += t; F += fa; Fbest += min(t, fa, fb)
    rows.append((l1, l2, l3, m1, m2, m3, nnz, t, fa, fb))
print("path l1 l2 l3  m1 m2 m3  CGnnz   T   F_a   F_b")
for r in rows: print(" ", *r)
print(f"T (baked table) = {T} MAC/atom; factorised (first input fixed) = {F}; best per path = {Fbest}; T/best = {T/Fbest:.2f}")
# dense table check
print("dense T entries", ir.dim**3, "nonzero fraction", T / ir.dim**3)

# Self-product B(A, A): the table T[i,j,k] can be replaced by its symmetrised form over (i,j), and only i<=j kept.
Tm = torch.zeros(ir.dim, ir.dim, ir.dim, dtype=torch.float64)
tp64 = tp.double()
for k in range(ir.dim): pass
# build T exactly from the module: out_k = sum_ij T_ijk x_i y_j  -> probe with unit vectors
eye = torch.eye(ir.dim, dtype=torch.float64)
with torch.no_grad():
    for i in range(ir.dim):
        Tm[i] = tp64(eye[i].expand(ir.dim, -1), eye)  # [j, k]
nnz_T = int((Tm.abs() > 1e-12).sum())
S = Tm + Tm.transpose(0, 1)
iu = torch.triu_indices(ir.dim, ir.dim)
Su = S[iu[0], iu[1]].clone(); Su[iu[0] == iu[1]] /= 2
nnz_S = int((Su.abs() > 1e-12).sum())
x = torch.randn(5, ir.dim, dtype=torch.float64)
ref = tp64(x, x)
alt = torch.einsum("np,pk->nk", x[:, iu[0]] * x[:, iu[1]], Su)
print(f"self-product: table nnz {nnz_T} -> symmetric upper-triangle nnz {nnz_S} (x{nnz_T/nnz_S:.2f}); max |diff| {float((ref-alt).abs().max()):.1e}")
