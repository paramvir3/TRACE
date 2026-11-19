# Tier 2: the AOT pair style's per-step host work (2026-11-19)

Changes in `lammps/pair_style/pair_transformers_ace_aot.{cpp,h}` (exact; same inputs, same edge order):
- the 6 A edge filter runs in two OpenMP passes (count, then fill at prefix-sum offsets), keeping the serial order;
- the tag-to-owner map, the species and the mask are rebuilt and re-sent only when LAMMPS rebuilds its lists
  (`neighbor->ago == 0`, or a change in nlocal / nall);
- host staging in pinned memory, persistent device buffers, asynchronous host-to-device copies;
- the padding-edge tail is rewritten only where this step's edges shrank;
- optional section timers (`TRACE_AOT_PROFILE=1`), printed at exit.

Measured on tcm-pc10 (RTX 5060 Ti), LAMMPS 30 Sep 2026, same packages and inputs as `../head_to_head_symmetrix`.
OpenMP threads come from `OMP_NUM_THREADS` (LAMMPS defaults to 1, which makes the two-pass filter slower than before:
1.97 vs 1.61 ms per step at 10k; with 6 threads 0.42 ms).

Per-step host sections at 10,240 atoms (ms; profile includes the first calls):

| section | before | after, OMP_NUM_THREADS=6 |
|---|---:|---:|
| tag map | 0.343 | 0.013 |
| edge filter | 1.611 | 0.419 |
| host fill | 0.037 | 0.014 |
| H2D | 0.423 | 0.281 |
| D2H | 0.080 | 0.082 |
| fold | 0.027 | 0.027 |

| system | before ms/step | after ms/step | gain |
|---|---:|---:|---:|
| CsPbI3 10,240 (NVE) | 20.21 | 18.59 | 1.09x |
| CsPbI3 20,480 (NVE) | 39.80 | 36.73 | 1.08x |
| water 11,664 (frozen) | 50.32 | 42.83 | 1.17x |

Physics: temperatures and potential energies equal to the printed digits; pressure within ~1e-6 relative. The float32
GPU run is not bitwise reproducible even with the same binary (atomic scatter-adds): two runs of the same binary differ
in the same digits (`log.tier2_cspbi3_10k` vs `log.tier2_repeat_10k`).
