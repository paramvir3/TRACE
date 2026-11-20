# Tiers 4.7–4.9 — CUDA graphs, receiver-major edge sums, edge-kernel launch tuning (2026-11-19, pc10)

All on pc10 (RTX 5060 Ti) with the GPU otherwise idle (each run logs the GPU's process list; all empty). Base program:
tier 4.4b + 4.5 (generated CG kernels, strain on the edge vector), float32, IEEE arithmetic.

## 4.7 CUDA graph replay — no gain, disabled

`tools/speed/bench_cudagraph.py` captures one package call in a CUDA graph. Capture needs the capture stream passed to
the AOTI runner and the single-threaded runner (`load_aot_force_program(..., single_threaded=True)`; the pair style
passes `run_single_threaded=cuda_graph_mode_`). Measured (model call alone): CsPbI3 10k plain 4.237 ms, replay
4.373 ms; water plain 14.435 ms, replay 15.023 ms. The step is GPU-bound, not launch-bound. A replay after moving the
atoms in place disagreed with a fresh plain call (forces ~100 % relative); not explained. The pair style refuses
`TRACE_AOT_CUDA_GRAPH=1` with that record; the code is kept.

## 4.8 Receiver-major (CSR) edge sums — measured loss, opt-in only

`--csr-edges` (`fused_edges_triton._fwd_csr`): one program per receiver, no atomics, deterministic; row pointers from
per-row counts and a cumulative sum (Inductor's searchsorted lowering refused the view input). The pair style refuses a
`sorted_receivers=1` package when ilist is not increasing. 6 GPU tests pass (reference, empty rows, bit-identical
repeat, program and package). Model call (`logs/b_*.json` vs `logs/csr_*.json`):

| ms | without | with CSR |
|---|---:|---:|
| CsPbI3 10,240 | 4.41 | 5.35 |
| CsPbI3 20,480 | 9.01 | 10.80 |
| water 11,664 | 15.07 | 15.37 |

Kernel level (nsys, `logs/q47*.kern.csv`): the CSR forward takes 2.11 / 5.63 ms per two calls against the atomic
kernel's 0.91 / 5.31 ms. In water (93 edges per receiver) the two are equal: the atomics were not the cost.

## 4.9 Edge-kernel launch configuration — kept

`tools/speed/bench_fused_kernel.py`, swept at both sizes (195,584 and 1,083,392 edges). New per-kernel launches
`LAUNCH_FWD = {1: (16, 2), 2: (16, 2)}`, `LAUNCH_BWD = {1: (32, 2), 2: (16, 1)}` (edges per program, warps) in place of
(64, 4): water forward W = 2 4.23 -> 2.44 ms, W = 1 1.64 -> 1.26 ms; CsPbI3 forward W = 2 0.628 -> 0.378 ms. Only the
order of the atomic additions changes. Model call (`logs/cs.json`, `logs/w.json`): CsPbI3 10k 4.41 -> **4.11** ms,
20k 9.01 -> **8.40** ms, water 15.07 -> **13.51** ms; forces 2.8e-7 / 8.8e-7 and virial ≤ 7.7e-8 relative to eager.

## LAMMPS MD on pc10 (ms per step = Loop time / 100; `logs/log.q49_*`)

| system | d45 (4.4b + 4.5, device edges) | **d49 (+ 4.9)** | Symmetrix float32 (pc10, `../head_to_head_symmetrix`) | Symmetrix float32-mixed (pc10) |
|---|---:|---:|---:|---:|
| CsPbI3 10,240 | 5.80 | **5.51** | 12.06 | 10.56 |
| CsPbI3 20,480 | 11.34 | **10.73** | 23.55 | 21.18 |
| water 11,664 | 17.61 | **16.03** | 33.57 | 28.59 |

TRACE d49 against Symmetrix on the same machine: float32 2.19x, 2.19x, 2.09x; float32-mixed 1.92x, 1.97x, 1.78x. (The
Symmetrix pc10 runs are from the morning's head-to-head, also with the GPU idle. On pc38 the same comparison gave
1.98x / 1.98x / 1.88x for d45; pc38's host side is slower.)

## Remaining profile (water, model call, before 4.9; `logs/q47Bw_water_11664.kern.csv`)

Fused edge sums 5.31 ms forward (now ~3.7) and 1.69 ms backward; Inductor's attention edge kernels (spline values of
the attention keys and radial bias, logits, per-receiver softmax) ~3.4 ms; CG 1.17 ms; small node GEMMs ~0.8 ms.
Next lever: one flash-attention-style kernel per receiver block (splines, logits, online softmax, weighted sum; backward
by recomputation), which writes nothing per edge.
