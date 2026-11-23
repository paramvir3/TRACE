"""Cost model of the generated kernel (cg_codegen._emit_bilinear): per path, building X costs nnz(C)*u*v multiplies,
the dot costs (2l3+1)*u*v*WP with WP = max(16, pow2(w)) (padded). Compare: current forward; forward with the
(l1,l2)/(l2,l1) path pairs of the self-product merged (regular shapes, exact)."""
from e3nn import o3
ir = o3.Irreps("16x0e+8x1o+4x2e")
tp = o3.FullyConnectedTensorProduct(ir, ir, ir)
p2 = lambda x: 1 << (x - 1).bit_length()
def cost(paths):
    build = dot = 0
    for (l1, l2, l3, u, v, w) in paths:
        nnz = int((o3.wigner_3j(l1, l2, l3).abs() > 1e-12).sum())
        build += nnz * u * v; dot += (2 * l3 + 1) * u * v * max(16, p2(w))
    return build, dot
paths = []
for ins in tp.instructions:
    (u, (l1, _)), (v, (l2, _)), (w, (l3, _)) = ir[ins.i_in1], ir[ins.i_in2], ir[ins.i_out]
    paths.append((l1, l2, l3, u, v, w))
merged = [p for p in paths if p[0] <= p[1]]
for name, ps in (("current", paths), ("merged l1<=l2", merged)):
    b, d = cost(ps); print(f"{name:14s} paths {len(ps):2d}  build {b:6d}  dot {d:6d}  total {b+d:6d}")
