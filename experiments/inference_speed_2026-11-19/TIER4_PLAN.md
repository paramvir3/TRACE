# Tier 4 plan: making TRACE's GPU program faster than Symmetrix-MACE (written 2026-11-19, before any Tier 4 code)

## Where we are (measured)

Same GPU (tcm-pc10, RTX 5060 Ti 16 GB), same LAMMPS 30 Sep 2026, CsPbI3 NVE, 10,240 atoms:

| | ms/step |
|---|---:|
| TRACE on `main` | 90.9 |
| TRACE now (T1-T6, Tier 2, Tier 3 at 1024 knots) | 17.1 |
| Symmetrix-MACE MP-0b3 medium, float32 | 12.1 |
| Symmetrix-MACE MP-0b3 medium, float32-mixed | 10.6 |

**Target:** TRACE below 10.6 ms/step at 10,240 atoms on this GPU, i.e. faster than Symmetrix's fastest mode, with the
exact export (no accuracy change), and the same on 20,480 atoms and water.

## Where the remaining time goes (measured 2026-11-19, `profiles/` on tcm-pc10)

Nsight Systems (CUDA 13.4) on the exported package, 10,240 atoms, 20 calls (torch's own profiler cannot attach on
this GPU: CUPTI_ERROR_INVALID_DEVICE):

- 15.26 ms GPU time per call, 447 kernel launches, 181 distinct kernels.
- About 75 % of the GPU time is GEMMs: two CUTLASS SIMT `sgemm 128x32` kernels alone take 6.36 ms (42 %), the cuBLAS
  GEMV-shaped `gemmSN` kernels about 2.4 ms, MAGMA batched `sgemmEx` 1.24 ms (97 launches of 11-14 us).
- The Triton (fused element-wise / gather / scatter) kernels of the per-edge path are small: the largest is 0.36 ms.

FLOP count of the energy forward per module (CPU, FlopCounterMode; the force program adds about 2x in the same
modules): 1.72 GFLOP = 168 kFLOP per atom, all of it per atom:

| module | share |
|---|---:|
| `layers.0.scalar_ffn.0` (Linear 112 -> 128) | 17.0 % |
| `ace.contractions.0` and `.1` (CG products 60 x 60 -> 60) | 16.9 % each |
| `layers.0.out_proj` (o3.Linear 240 -> 240) | 10.0 % |
| `layers.0.scalar_ffn.3` (Linear 128 -> 64) | 9.7 % |
| `center_proj`, `q_proj`, `readout.0` | 4.9 % each |
| `order_mix` x 3, `value_proj` x 2 | 2.5 % each |

So about 5 GFLOP per step run at roughly 0.4 TFLOP/s on a GPU with about 23 TFLOP/s of FP32 (estimate from the card's
class; not measured here). The per-atom layers are thin GEMMs with odd shapes, split per irrep block, plus their
backward. That is the gap, more than the per-edge path.

Estimated floor (hypothesis, from bytes and FLOPs): about 5 GFLOP at 30-50 % of peak is 0.4-0.7 ms; the per-edge path
moves about 0.3 GB per step (fwd + bwd), 0.7 ms at 448 GB/s. A program near 2-4 ms per step at 10k atoms is
physically possible on this card; today's is 15.3 ms.

## Steps, in order (each: test first, exactness or a pre-registered tolerance, benchmark on tcm-pc10)

### 4.1 Per-atom layers as a few large dense GEMMs (exact) - first, biggest expected gain

NEW-TO-TRACE in this setting; the dense re-expression of e3nn maps is ESTABLISHED (e3nn computes the same thing per
path).
- `o3.Linear` (order_mix, value_proj, out_proj): one dense `[N, D_in] @ [D_in, D_out]` with the block-structured
  weight expanded at export (the extra entries are exact zeros), instead of one small einsum per irrep block.
- CG contractions with shared weights (`contractions.0/1`, 11 paths each): pre-contract the weights with the Wigner
  blocks into one dense bilinear form `T[60, 60, 60]` at export. Evaluate as `B = b @ T.reshape(60, 3600)` (one large
  GEMM) then `out = a . B` per atom (batched GEMV). Exact up to summation order (adds exact zeros). Larger FLOP count
  (4.4 GFLOP forward at 10k atoms) but in one well-shaped GEMM; if it loses to the sparse form, keep the sparse paths
  but concatenate them into one batched call.
- Fuse `node_norm -> q_proj`, the FFN and the readout into fewer launches where Inductor does not.
- Pass: energy/forces/virial equal to the current program within float32 round-off (export verification; float64
  CPU check to 1e-12 relative). Expected effect (estimate): GEMM time 11 ms -> 2-4 ms; step 17 ms -> 8-10 ms.

### 4.2 Fewer launches and the fixed cost per step (exact)

ESTABLISHED (Symmetrix-foundation, TorchMD-Net).
- CUDA-graph capture of the AOTI run with persistent buffers (Tier 2 made the buffers persistent; capture safety of
  AOTI must be tested).
- Measure the small-N sweep first (640-5,120 atoms) with Nsight; today 640 atoms take 2.4 ms per step.
- Pass: identical outputs; expected gain mostly below 5k atoms.

### 4.3 Fused per-receiver edge kernel (exact up to summation order)

ESTABLISHED ingredients (FlashAttention-2, Symmetrix k_Phi1, FlashTP); NEW-TO-TRACE: the whole strict-local attention
(spline lookup, Y_l, feature assembly, density scatter, logits, online softmax with the null channel, aggregation) in
one pass per receiver, with a hand-written backward.
- Route: a Triton kernel registered with `torch.library` (custom op + backward) so `make_fx` / AOTInductor keep it
  as one call; the precedent is Allegro's Triton TP inside AOTI (arXiv 2504.16068).
- Do this after 4.1: today the edge path is a few ms at most, so its gain is bounded (estimate 1-2 ms at 10k), but it
  matters more in dense systems (water: 4.9x more edges per atom) and for memory (capacity per GPU).
- Pass: agreement with the unfused program to float32 round-off; finite-difference force check; NVE drift.

### 4.4 Fused per-atom kernel (exact up to summation order) - only if 4.1 leaves the node path dominant

ESTABLISHED: Symmetrix's register-resident coupling trees (NICE, arXiv 2007.03407). One kernel per atom for the CG
products, linears, FFN and readout, forward and backward.
- Weeks of work; decide after measuring 4.1.

### 4.5 Precision (pre-registered tolerance, opt-in)

ESTABLISHED: Symmetrix float32-mixed uses compensated fp16 tensor-core GEMMs. For TRACE: TF32 or 3xTF32 for the dense
node GEMMs of 4.1. Only behind a flag, gated by force errors against float32 and NVE drift, as Tier 3 was.

### 4.6 Scalability (separate track)

Kokkos device-resident pair style and multi-GPU (design in `docs/HPC_BACKEND.md`); TRACE needs only a 7 A halo
(strictly local, one receptive field) against about 12 A for 2-layer MACE. Weak and strong scaling, measured only
when the user's GPUs allow.

## Benchmarks for every step

The same harness as today: `tools/speed/bench_aot.py` (model program), `lammps_md` and `head_to_head_symmetrix`
(LAMMPS MD on tcm-pc10, CsPbI3 10k/20k NVE and water 11.7k frozen), Nsight kernel table, full test suite on the Mac.
Everything on tcm-pc10 inside `/home/bp443/pa483`.

## Not verified (said plainly)

- The GPU's FP32 peak (about 23 TFLOP/s) is a class estimate, not a data-sheet number read here.
- Every expected gain above is an estimate from FLOP and byte counts.
- Whether AOTI runs can be captured in a CUDA graph, and whether a Triton custom op with a hand-written backward
  survives `make_fx` + AOTInductor on this stack (torch 2.11), are both untested.
