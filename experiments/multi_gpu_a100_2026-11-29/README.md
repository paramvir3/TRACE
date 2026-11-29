# Multi-GPU training on two A100s, 2026-11-29

Branch `multi-gpu-training-2026-11-29`, commit `d5fc758` (copied by `git archive`, nothing pushed). One rented
Vast.ai container: 2 × NVIDIA A100-PCIE-40GB on one PCIe host bridge (`PHB`, no NVLink), AMD EPYC 7713 (128
threads visible), 251 GB RAM, driver 550.107.02. Python 3.12.16, torch 2.12.0+cu126, e3nn 0.6.0, ase 3.28.0,
numpy 2.4.6 (`packages.txt`, `environment.txt`). TF32 off (`torch.backends.cuda.matmul.allow_tf32 = False`).

The host is shared: its 1-minute load average ranged from 7 to 22 during the timing runs (`bench_repeats/load.txt`),
and clocks cannot be locked in the container. Repeats of one configuration differ by up to ~18 %; nothing below is
quoted to better precision than that.

All training runs use the architecture and loss of `training/h100_run/config_h100.yaml` (131,877 parameters,
float32, Muon + AdamW, `deterministic: true` unless stated), with the epoch count and the schedule ramps shortened
(the step cost does not depend on them). Step time is the wall time between successive optimiser steps,
CUDA-synchronised (`scripts/time_steps.py`).

## 1. Tests

- `tests/test_train_data_parallel.py` and `tests/test_train_data_parallel_allreduce.py`: **17 passed, none skipped**
  (90 s), including `test_two_gpus_equal_one_gpu_to_round_off` (NCCL, two GPUs).
- Whole suite, `pytest tests`: **2290 passed, 1 failed, 20 skipped, 2 xfailed** (25 min; `tests_logs/full_suite.log`;
  the skips need data or LAMMPS builds not on this machine).
  - The failure: `tests/test_fused_node_chain_gpu.py::test_chain_kernel_matches_the_dense_contractions`,
    1.157e-6 against a fixed bar of 1e-6 (float32), the same value on three reruns. Against a float64 dense
    reference (`scripts/chain_f64.py`): fused chain kernel 1.03e-6 (≈ 8.6 ε₃₂), dense float32 path 3.5e-7
    (≈ 3 ε₃₂). Float32 round-off of the inference-export kernel, not a defect of the training code; the bar was
    set on an RTX 5060 Ti. **Not changed** (a pre-registered bar; the user decides).

## 2. Two GPUs reproduce one GPU to round-off

CsPbI3, batch 4, two batches per optimiser step, 432 steps; flat parameter vector saved after every step
(`divergence/`, `comparison_output.txt`). Relative distance ‖p − p_ref‖ / ‖p_ref‖:

| after step | 2 GPUs vs 1 GPU (`batch_seeded_rng: true`) | 1 GPU vs itself + 1 ulp after step 1 | 1 GPU, unseeded vs seeded |
|---|---|---|---|
| 1 | 4.0e-10 | 8.8e-8 | 9.4e-5 |
| 2 | 1.2e-9 | 4.8e-7 | 1.3e-4 |
| 217 | 7.9e-5 | 7.9e-5 | 2.6e-3 |
| 432 | 1.8e-4 | 2.4e-4 | 3.6e-3 |

- After step 1, 37 of 131,877 parameters differ, by at most 1.19e-7: the reordered sum of two batch gradients.
  Afterwards the two-GPU run drifts no faster than a one-ulp perturbation of the one-GPU run.
- The same one-GPU run on GPU 0 and on GPU 1: **bitwise identical at all 432 steps**.
- **The comparison needs `batch_seeded_rng: true` on the one-GPU side.** Data parallel turns it on (each batch's
  dropout masks and Sobolev displacements are seeded by (seed, epoch, batch)); a one-GPU run without it draws from one
  stream, and differs from the two-GPU run by 9.4e-5 after one step. The first comparison made here had that flaw;
  it is kept in the table (third column) and in `bench_first/`.

## 3. Speed-up from the second GPU (CsPbI3, 40 atoms per structure)

Interleaved repeats (`bench_repeats/`): 4 batch sizes × 3 repeats, the order of the 1- and 2-GPU runs alternated;
median step of epoch 2. Two batches per optimiser step: accumulated on 1 GPU, one per GPU on 2.

| batch per GPU | 1 GPU, 3 repeats (ms) | 2 GPUs, 3 repeats (ms) | speed-up, median (range over repeat pairs) |
|---|---|---|---|
| 4 | 499, 522, 524 | 280, 237, 236 | 2.20× (1.78–2.22) |
| 8 | 545, 503, 463 | 282, 265, 270 | 1.87× (1.72–1.94) |
| 16 | 462, 521, 530 | 298, 274, 286 | 1.82× (1.55–1.90) |
| 32 | 568, 488, 436 | 259, 260, 310 | 1.88× (1.40–2.20) |

Median over all 12 pairs: **1.89×** (1.40–2.22). Values above 2× are host noise.

## 4. Batch size on one GPU, and the profile (CsPbI3)

`batch_scan/`; medians over full batches only (each epoch's first step, which holds validation, and its partial
last batch dropped):

| GPUs | structures per step | median step | structures/s |
|---|---|---|---|
| 1 | 8 | 234 ms | 34 |
| 1 | 32 | 245 ms | 131 |
| 1 | 64 | 257 ms | 249 |
| 1 | 128 | 331 ms | 387 |
| 1 | 256 | 421 ms | 608 |
| 2 (64 each) | 128 | 288 ms | 445 (1.79× one GPU at 64) |
| 2 (128 each) | 256 | 375 ms | 684 (1.77× one GPU at 128) |

`profiles/` (torch.profiler, 5 steps; wall times include the profiler's overhead): at batch 8 a step launches
10,709 kernels and the GPU is busy 120 ms of it; `cudaLaunchKernel` is the largest self-CPU entry (17 %). At batch
128, 12,198 launches and 310 ms of GPU work. Below ~5,000 atoms per batch the step is CPU dispatch, not arithmetic.

## 5. MPtrj

`mp_trj_extxyz` of Matbench Discovery (figshare file 49034296, 1,521,713,089 bytes, md5
`7f433171e4e5f2ef9304dccd42d5488f`, matches the published one; CC BY 4.0). Counted here: **1,580,395 frames,
49,295,660 atoms, 31.19 atoms per frame**, 145,923 materials. Timing sample (`scripts/sample_mptrj.py`, seed 2026):
1,500 materials drawn uniformly, their 15,655 frames pooled, 4,000 frames drawn from the pool (frame-weighted, as an
epoch is): 84 elements, 32.0 atoms per frame (median 22, max 216), **56.7 neighbours per atom within 6 Å** against
16.6 for CsPbI3.

| run (`mptrj/`) | GPUs | structures per step | median step (min–max) | structures/s | atoms/s |
|---|---|---|---|---|---|
| batch 32 | 1 | 32 | 238 ms (224–284) | 134 | 4,301 |
| batch 128 | 1 | 128 | 422 ms (368–553) | 303 | 9,701 |
| batch 128, `deterministic: false` | 1 | 128 | 370 ms (308–507) | 346 | 11,086 |
| 128 per GPU | 2 | 256 | 471 ms (420–1223) | 544 | 17,404 |

Two GPUs over one at 128 per GPU: **1.79×**. Deterministic kernels cost 14 % here (one pair of runs).

### Cost of a full MPtrj training of this model (derived from the measured rates)

Epoch time = 49,295,660 atoms / measured atoms per second; this assumes cost proportional to atoms at the
sample's neighbour density, and leaves out validation passes.

| setup | time per epoch | 100 epochs |
|---|---|---|
| 1 A100, batch 128, deterministic | 1.41 h | 141 A100-hours |
| 1 A100, batch 128, non-deterministic | 1.24 h | 124 A100-hours |
| 2 A100, 128 per GPU, deterministic | 0.79 h | 79 h wall, 157 A100-hours |

Not established by these runs:
- whether batch 128 trains as well as small batches (only step cost was measured);
- scaling beyond two GPUs;
- larger models (Matbench-competitive models have millions of parameters; this one has 0.13 M);
- memory: every process loads the whole dataset with precomputed neighbour lists. An estimate (not measured):
  2.8 × 10⁹ edges at ≥ 28 bytes each is ≥ 78 GB per process, so full MPtrj needs the streaming loader first.

## Files

`scripts/` (timing hook, profiler hook, sampler, analyses), `bench_first/` (first five runs, unseeded one-GPU
reference), `divergence/` (parameter-trajectory runs; the 228 MB snapshots were not copied), `bench_repeats/`,
`batch_scan/`, `profiles/`, `mptrj/` (configs, logs, timings, the archive's md5), `tests_logs/full_suite.log`.
The 4,000-frame sample `mptrj/mptrj_sample.extxyz` is gitignored (`*.extxyz`); remake it from the md5-checked
archive with `python -I scripts/sample_mptrj.py mptrj.zip mptrj_sample.extxyz 1500 4000 2026`.
