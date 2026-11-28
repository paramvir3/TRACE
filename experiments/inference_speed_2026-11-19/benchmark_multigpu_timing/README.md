# Two-GPU timing, pc10 + pc38, with pc10's GPU shared (2026-11-24)

The user asked for it on 2026-11-24, with pc10's GPU still busy: "can you still run our 2 gpu tests, I mean if
this is busy for long time, we should run our tests anyway". Since 2026-11-21, pc10's GPU has been running another
user's job: rz391, PID 370257, `bebe_ehrenfest_414_smallstep`, 1.6 GB, active in bursts of up to 99%. This run
shares the GPU with that job and does not stop it. pc38's GPU was idle at 05:32 GMT; GRACE was not running.

## Pre-registered (2026-11-24, written before any run)

Packages: `d416_10k`, `d416_20k` and `w1_water`, as in `../benchmark_timing_pc38/` and `../benchmark_water/`.
Inputs: `in.cspbi3` (NVE, 30 warm-up and 100 timed steps) and `in.water.t` (frozen positions, same step counts).
Pair style `transformers_ace/aot/kk`, the same Kokkos flags, `OMP_NUM_THREADS=2`, MPI over TCP as in
`../benchmark_multigpu/`. Configurations, interleaved, 3 repeats each:

| tag | ranks | GPUs |
|---|---|---|
| A | 1 | pc38 (idle) |
| P | 1 | pc10 (shared) - measures what the sharing costs |
| B | 2 | both on pc38's GPU |
| C | 2 | one on pc10, one on pc38 |

Measure: ms per step, from `Loop time` of the 100-step run, median of 3. Record pc10's GPU use (sampled every
0.5 s) and the compute processes on both GPUs for every run.

How it will be read; there is no pass bar, because this is a measurement:
1. Speedup S = t(A) / t(C). S > 1 means two GPUs help.
2. pc10's sharing slows rank 0. In a step, MPI waits for the slower rank, so t(C) is an upper bound on the idle
   two-GPU time. t(P) / t(A) states how much slower pc10's shared GPU is.
3. The result is only valid if the other user's job stays the same throughout: it is present in every run, or
   absent in every run. If it starts or stops partway, the runs are split and reported separately.
4. This is not the idle-GPU two-GPU number the plan asked for. Write-ups must label it "pc10 GPU shared".

## Results (2026-11-24 05:34-05:37 GMT)

All 36 runs completed (exit 0). The other user's job (PID 370257) was on pc10's GPU in every run. pc38's GPU had
no other process in any run. pc10's mean GPU use during a run was 53-97%. Rank placement is in `logs/where`.
Logs are in `logs/` and `run.log`.

ms per step, median of 3 (the 3 values in brackets):

| system | A: 1 GPU (pc38) | P: 1 GPU (pc10, shared) | B: 2 ranks, pc38's GPU | C: pc10 + pc38 | S = A / C |
|---|---:|---:|---:|---:|---:|
| CsPbI3 10240 | 4.04 (4.09, 4.04, 4.04) | 4.66 (3.91, 4.66, 4.66) | 9.65 (9.65, 9.64, 9.65) | 18.59 (10.08, 20.29, 18.59) | 0.22 |
| CsPbI3 20480 | 7.88 (7.88, 7.88, 7.87) | 7.78 (18.38, 7.76, 7.78) | 18.14 (18.32, 18.14, 18.12) | 25.42 (20.45, 25.42, 26.04) | 0.31 |
| water 11664 | 10.12 (10.12, 10.18, 10.11) | 11.08 (10.26, 11.08, 11.15) | 25.70 (25.70, 25.69, 25.80) | 17.01 (17.42, 14.83, 17.01) | 0.59 |

Reading 1: with these packages, two GPUs are 1.7-4.6x slower than one (S < 1 in every system). A matches the
idle-GPU numbers of `../benchmark_timing_pc38/` (4.03, 7.85, and 10.10-10.27 for water).

### The cause: the cost follows the package's capacity, not the atom count

AOTInductor packages have fixed padded shapes (`*.pt2.metadata.txt`). `d416_10k` holds 18432 atoms (owned plus
ghosts) and 217088 edges. Split over two ranks, each rank holds 5120 owned and about 4610 ghost atoms, 9730 in all,
but it still computes all 18432 slots. Each rank therefore costs as much as the whole system. In `log.C_cs10k_r1`,
the fastest rank spends 0.43 s in Pair, against 0.40 s for all 10240 atoms in `log.A_cs10k_r1`. In B the two ranks
share one GPU and take 2 x 0.44 s.

Falsifying check (2026-11-24, idle pc38, `logs/cap/`): the same 10240 atoms run with the 20k package
(capacity 32768 atoms, 425984 edges). Step-0 energies were identical.

| package | ms/step (3 repeats) |
|---|---|
| `d416_10k` (capacity 18432) | 4.11, 4.04, 4.06 |
| `d416_20k` (capacity 32768) | 8.26, 8.27, 8.27 |

The capacity sets the cost: twice the capacity costs 2.04x, for the same atoms. The hypothesis survived the check
that could have refuted it.

What follows:
- These numbers measure the padding, not what two GPUs can do. A fair two-GPU timing needs packages sized for one
  rank's owned plus ghost atoms; for CsPbI3 10k that is about 10k atoms rather than 18k. That run has not been done.
- Even then, the ghost atoms are close to the owned ones at these sizes (about 0.9x for CsPbI3 10k). Each rank's
  work therefore falls to about (5120 + 4610) / 16995 = 0.57 of the one-GPU work, not 0.5. That is an estimate,
  not a measurement.
- In C, Comm is 33% of the loop (CsPbI3 10k, r1). That figure includes the wait for the slower, shared pc10 rank,
  so the TCP cost has not been separated from the load imbalance.
