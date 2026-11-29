"""Both float32 paths of test_chain_kernel_matches_the_dense_contractions against a float64 dense reference."""
import sys, copy
sys.path.insert(0, "tests")
import torch
from test_fused_node_chain_gpu import _model, _rel
from transformers_ace.aot import make_aot_compatible
from transformers_ace.chain_codegen import build_chain
print("tf32 matmul:", torch.backends.cuda.matmul.allow_tf32, "cudnn tf32:", torch.backends.cudnn.allow_tf32,
      "float32 precision:", torch.get_float32_matmul_precision())
dense = make_aot_compatible(_model(), dense_node_maps=True).eval()
fused = make_aot_compatible(_model(), dense_node_maps=True, generated_cg=True, fused_node_chain=True, generated_chain=True).eval()
chain = fused.ace.node_chain
torch.manual_seed(3)
d = dense.ace.contractions[0].d1
D = torch.randn(5003, d, device="cuda")
with torch.no_grad():
    x = build_chain(chain.chain_specs)[0](D, chain.chain_wf, chain.chain_wa, chain.chain_wb, False)
    lv = [D]
    for tp in dense.ace.contractions: lv.append(tp(lv[-1], D))
    ref32 = torch.cat(lv, -1)
    d64 = copy.deepcopy(dense).double(); D64 = D.double(); lv = [D64]
    for tp in d64.ace.contractions: lv.append(tp(lv[-1], D64))
    ref64 = torch.cat(lv, -1)
print("chain(f32) vs dense(f32):", _rel(x, ref32))
print("chain(f32) vs dense(f64):", _rel(x.double(), ref64))
print("dense(f32) vs dense(f64):", _rel(ref32.double(), ref64))
print("float32 eps:", torch.finfo(torch.float32).eps, " width of X:", x.shape[1])
