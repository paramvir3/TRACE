# Tier 5 plan: more MD speed at the same accuracy (written 2026-11-24, before any Tier 5 code)

The user asked on 2026-11-24 for more ways to speed up TRACE MD "using the same accuracy". Here that means rewrites
that are exact algebra (the results differ only in float32 summation order). Anything that changes the numbers beyond
that is listed separately and is the user's decision.

## Where we are (measured)

Idle pc38, RTX 5060 Ti, TRACE Kokkos (`benchmark_timing_pc38/`, `benchmark_water/`):

| system | ms/step |
|---|---:|
| CsPbI3 10240 | 4.03 |
| CsPbI3 20480 | 7.85 |
| water 11664 | 10.10-10.27 |

Last kernel profiles (`option2_fused_attention/`, model call only):
- CsPbI3 10k, 3.53 ms device time: edge forward 0.64, CG products 0.88, node GEMMs about 0.8, edge backward 0.3.
- water, 9.26 ms: edge forward 2.41, edge backward 1.54, CG 1.04, node GEMMs 0.85, logits forward 0.43, logits
  backward 0.69.

The model call is 3.5-3.7 ms of the 4.03 ms CsPbI3 step. So about 0.3-0.5 ms per step lies outside the model
call. That gap has not been profiled with the Kokkos style.

Already tried and measured as no gain (not to be repeated):
- CUDA graphs (4.7);
- receiver-major CSR sums (4.8);
- the whole node chain as one kernel (option 1, step 2);
- 3xTF32 CG kernels (4.4b).

## Steps, ranked by expected gain per unit of risk

### 5.0 Measure first: an Nsight profile of the whole Kokkos MD step (no code change)

`nsys` on 100 MD steps, CsPbI3 10k and water, on an idle pc38. It gives the GPU's idle time between model calls
and a fresh kernel table for the current package (`d416`). It decides whether 5.3 is worth doing, and it re-bases
every estimate below, which come from an older package. Cost: about 1 hour.

### 5.1 Symmetric self-product for the first CG contraction (exact) - NEW-TO-TRACE

`contractions[0]` evaluates B(A, A): both inputs are the same density A (`flashace/physics.py`, `_node_output`).
For identical inputs only the symmetric part of the bilinear table counts:
`sum_ij T_ijk A_i A_j = sum_{i<=j} S_ijk A_i A_j`, with `S = T + T^T` and the diagonal halved. ESTABLISHED identity.

- Measured on the Mac (2026-11-24, e3nn, irreps 16x0e+8x1o+4x2e, float64): T has 27200 non-zeros per atom, S 14216
  (1.91x fewer). Its output equals e3nn's to 2.7e-15.
- Backward: dB/dA = (S + S^T) A. That is one generated kernel instead of the current grad_a and grad_b, which
  would also halve the backward launches.
- Route: a symmetric variant in `cg_codegen.py`; the table is built at export, so the checkpoint is unchanged.
- Pass: output and gradients equal to the current generated kernel within float32 round-off (the 4.4b test bars:
  1e-6 relative for the output, 1e-5 for the gradients). The package's energy, forces and virial equal the current
  package's within float32 round-off. Full suite green.
- Expected (estimate, if the kernel stays arithmetic-bound as option 1 found): about 0.2 ms of the 0.88 ms CG time
  at CsPbI3 10k.

### 5.2 Factorised order for the second CG contraction (exact) - NEW-TO-TRACE in this kernel

`contractions[1]` is B(C, A) with distinct inputs. For each path, first contract the weight with one input over its
channel index (a small dense product), then apply the Clebsch-Gordan coefficients. Choose per path whichever input
to contract first, whichever is cheaper. This is a re-association: exact up to summation order.

- Measured (same script): 27200 multiply-adds per atom for the baked table, against 15632 for the cheapest order per
  path (1.74x fewer). The largest gains are the l = 2 paths, e.g. (2,2 -> 2) 1600 -> 720 and (0,2 -> 2) 1280 -> 336.
- Pass and route as for 5.1.
- Expected (estimate): about 0.2 ms at CsPbI3 10k.
- 5.1 and 5.2 together: about 0.4 ms of 4.03 ms (about 10%) on CsPbI3 and 4-5% on water.

### 5.3 Close the host-side gaps in the MD step (exact) - only if 5.0 shows them

**Outcome (2026-11-24): dropped. 5.0 measured about 0.05 ms per step between model calls.**

If 5.0 shows the GPU idle between model calls, move the remaining host work onto the device or overlap it. That
work is the edge filter's `nonzero()` synchronisation, the host-side neighbour check and the D2H copies. The upper
bound on the gain is the idle time measured in 5.0.

### 5.4 Pair-symmetric edge evaluation (exact) - NEW-TO-TRACE, mainly for water

**Outcome (2026-11-24): prototyped and dropped. The paired forward was 1.69x slower on water and 1.16-1.19x on
CsPbI3, because of the second end's per-edge atomics (`tier5_symmetric_cg/README.md`). The text below is the
plan as written.**

Edge j -> i and edge i -> j share |r|, the radial-spline knot interval and Y_l up to the sign (-1)^l
(ESTABLISHED: parity of the real spherical harmonics). The density edge feature depends only on the sender's species
and r_ij. One pass per pair could therefore evaluate the spline basis and Y_l once and scatter into both receivers.

- The scatters are unchanged; the loads and the geometric work are halved.
- Water's edge path is about 5 ms of 9.3 (forward, backward and logits), so this is the largest lever for water.
- The gain depends on how memory-bound the kernel is. Estimate 10-25% of the edge path: a hypothesis, to be
  measured with the kernel benchmark before any package is built.

### 5.5 Recompute the edge features in the backward pass (exact)

Water's edge backward (1.54 ms) reads per-edge intermediates saved by the forward pass. Recomputing them from r, as
FlashAttention does (ESTABLISHED), trades memory traffic for arithmetic. It also lowers the memory per GPU, which
raises the largest system that fits. Expected gain: a hypothesis; measure with the kernel benchmark.

### 5.6 Two GPUs: packages sized for one rank (exact)

Measured on 2026-11-24 (`benchmark_multigpu_timing/`): with a whole-system package each rank pays for the full
capacity, so two GPUs run 1.7-4.6x slower than one. The fix is a package per rank, sized for owned plus ghost atoms
(about 10k for CsPbI3 10k split in two), and a re-timing.

At these sizes the ghosts are about 0.9x the owned atoms, so even the best case is about 0.57 of the one-GPU work
per GPU (an estimate). Two GPUs only pay for systems far larger than 10k atoms per GPU, and only when pc10 is idle.

## Not the same accuracy: the user's decision, not in this plan

- **TF32 or BF16 node GEMMs** with compensation (as Symmetrix float32-mixed does). They change the numbers; they would
  need a pre-registered force tolerance and an NVE check, as Tier 3 did.
- **Larger time step for water** (hydrogen mass repartitioning, or multiple time stepping). These leave the model
  unchanged but change the dynamics: HMR changes the kinetics, and MTS is an integrator approximation. They could give
  2-3x on water, the largest single factor available, but they are a choice about the physics, not a speed-up of
  the model.

## Rules for every step

- One change per step.
- Write the test first and watch it fail, then make it pass, then run the full suite on the Mac.
- GPU tests and timing on pc38 only when its GPU is idle, inside `/home/bp443/pa483/`.
- Timing: the `h2h.sh` protocol (3 interleaved repeats, median), against the current package in the same run.
- Every estimate above is marked as one. Only measured numbers go into READMEs.
