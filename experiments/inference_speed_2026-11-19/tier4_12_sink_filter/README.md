# Tiers 4.12 and 4.13 — sink-row edges skipped, float32 device edge filter (2026-11-20)

## Finding: padded edges cost 20 % of the CsPbI3 model call

On the same 10,240-atom CsPbI3 input, the LAMMPS package (18,432 rows, 217,088 edges) took 4.26 ms per call against
3.54 ms for the benchmark package (15,360 / 196,608). Separating the two (pc10, `tools/speed/bench_cudagraph.py`):
15,360 / 217,088 -> 4.23 ms, 18,432 / 196,608 -> 3.55 ms. The extra rows cost nothing; the extra 20,480 padded edges
cost 0.69 ms. All padding edges have the sink row as receiver, so their atomics in the fused edge forward serialised on
one row.

## 4.12 Sink-row edges skipped (kept in the plain forward; off elsewhere)

`LAMMPSEnergyModel` (local-rows path) passes the sink row (`local_rows`) to the fused edge kernels; edges into it are
skipped. Exact: the sink row's energy is masked (local_mask 0; the pair style enforces nlocal <= local_rows), so its
sums are never used and its gradient is zero; padding edges also sit at 2 r_c. A/B on pc38 (`logs/skipab.log`, model
call with LAMMPS padding): CsPbI3 10k 4.29 -> 3.84 ms; water unchanged (9.53 -> 9.52 ms) with the skip only in the plain
kernel. The block-end kernel already sums a block's padding edges into one atomic: with the skip there water was 0.35 ms
slower, so it is off there. Backward skip: CsPbI3 3.85 vs 3.84 ms, water 9.91 vs 9.52 ms -> off by default
(`TRACE_EDGE_SKIP_BWD=1`). Test `test_sink_row_edges_are_skipped` (both kernels; 11 GPU edge tests pass on pc38).

## 4.13 Float32 device edge filter (kept)

The pair style's cutoff test now runs on the model's own float32 coordinates (uploaded once per step) with a 1e-4 A
margin, instead of a float64 copy. Exact: edges beyond r_c contribute exactly zero (compact envelope, clamped splines),
so any superset of the model's in-cutoff edges gives the same energy, forces and virial; the margin is ~20x the float32
rounding of a 6 A distance. Forces are copied back for the nall real rows only. pc38 medians of 3 interleaved runs
(`logs/var38.log`): CsPbI3 10k 5.45 -> 5.35 ms, water 11.68 -> 11.05 ms per MD step (old vs new binary, same package).
Thermo output against the previous build: equal to the printed precision except last-digit float32 round-off
(`logs/q412.log`). The pair-style profiler now skips the first 32 calls (TRACE_AOT_PROFILE_SKIP) and reports the whole
compute() and the host time between calls.

## Measurement note

pc10 shared its CPU with another user's 6-core ORCA job (12 cores); 100-step MD timings then varied by ±15 % (same
binary and package: 6.64 vs 5.67 ms). All numbers below are from pc38 (4 cores, otherwise idle, GPU idle in every run;
`apps:[]` and the load average in each log line). TRACE now uses OMP_NUM_THREADS=4 there; the earlier pc38 runs (tier
4.4b README) used 6 threads on 4 cores, which penalised TRACE's host side.

## Head-to-head, pc38 (`logs/final38.log`; medians of 3 interleaved runs; ms per step = Loop time / 100)

| system | TRACE (d413) | Symmetrix float32 | Symmetrix float32-mixed | TRACE vs float32 | vs mixed |
|---|---:|---:|---:|---:|---:|
| CsPbI3 10,240 (2 fs) | **4.88** (35.4 ns/day) | 12.14 (14.2) | 10.65 (16.2) | 2.49x | 2.18x |
| CsPbI3 20,480 (2 fs) | **9.53** (18.1 ns/day) | 23.64 (7.3) | 21.33 (8.1) | 2.48x | 2.24x |
| water 11,664 (1 fs, frozen) | **11.03** (7.8 ns/day) | 33.77 (2.6) | 28.73 (3.0) | 3.06x | 2.60x |

Each TRACE series had one slow run in three (6.33 ms at 10k, 12.14 ms at 20k), Symmetrix none; the medians exclude them
by construction. Not yet explained (hypothesis: host-side jitter with 4 threads on 4 cores).

## Profile now (pc38, model call with LAMMPS padding, Nsight)

CsPbI3 10k, 3.86 ms: edge forward 0.65, CG 1.02, small node GEMMs (22 cuBLAS calls) 0.80, edge backward 0.30.
Water, 9.83 ms: edge forward 2.47, edge backward 1.55, CG 1.19, node GEMMs 0.85.

## 4.14 Inductor GEMM templates (opt-in; small gain)

`compile_aot_force_program(..., gemm_templates=True)` or `TRACE_AOT_GEMM_TEMPLATES=1`: Inductor autotunes its Triton
matrix-product templates against cuBLAS for every GEMM (its `is_big_gpu` check, >= 68 SMs, is lifted for the export
only; the RTX 5060 Ti has 36). IEEE float32 enforced; pointwise autotuning stays off. pc38 (`logs/gemm.log`), model call
with LAMMPS padding, two repeats: CsPbI3 10k 3.788 / 3.786 -> 3.725 / 3.726 ms (-1.6 %), water 9.518 / 9.568 ->
9.369 / 9.371 ms (-1.8 %); export 174 s instead of ~60 s. Outputs against the default package: energy equal, forces
2.8e-7 / 5.0e-7, virial 3.6e-9 / 7.5e-8 relative. Kept opt-in.

The 22 GEMMs (`magma_sgemmEx` x16, cutlass x6; 0.80 ms at 10k) are the per-atom chain: the dense maps 60 -> 240 and
240 -> 60 around the CG kernels, the FFN (112 -> 128 -> 64), attention query and key fold, and their backward products.
Each moves ~5-10 MB at 10k atoms, so each is bounded by memory traffic; tuning them one by one gains little. A larger
gain needs fusion of the per-atom chain so the [N, 240] intermediates never reach memory.
