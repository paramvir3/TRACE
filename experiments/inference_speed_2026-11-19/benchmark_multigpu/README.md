# Step 3b: two GPUs (pc10 + pc38), correctness first

## Correctness check — PRE-REGISTERED (2026-11-22, written before any run)

The user asked for the correctness half now (2026-11-22: "run the 2-GPU correctness check now"); pc10's GPU is
shared with another user's job, so no timing is taken from these runs.

Runs (TRACE Kokkos `transformers_ace/aot/kk`, `d416` packages, `newton on neigh half`, `run 0` with a force dump):
- A, reference: 1 MPI rank, 1 GPU (pc38).
- B, decomposition control: 2 ranks on the one pc38 GPU (domain decomposition without the network).
- C, the target: 2 ranks, one on pc10's GPU and one on pc38's (Open MPI 4.1.6 over TCP).
Systems: CsPbI3 10240 atoms (`d416_10k`) and 20480 atoms (`d416_20k`).

Pass, B and C each against A:
- energy: |dE| <= 1e-4 eV for the whole cell (float32 per-atom errors with order-dependent sums gave spreads of
  5e-5 eV at most in step 1);
- forces: max over atoms and components |dF| <= 1e-5 eV/A (1-rank Kokkos vs CPU style gave 4.2e-7 eV/A);
- pressure: |dP| / |P| <= 1e-5 (virial, float32).
A failure of B points at the pair style's ghost-atom handling; a failure of C alone, at the inter-node setup.

## Correctness check scored (2026-11-22 21:55-22:02 GMT): PASSED

`score_multigpu.py` on `logs/` (output `score_multigpu.out`):

| system | run | |dE| (eV, whole cell) | max |dF| (eV/A) | |dP|/|P| |
|---|---|---:|---:|---:|
| 10240 | B, 2 ranks on one GPU | 7.0e-6 | 4.8e-7 | 2.4e-8 |
| 10240 | C, pc10 + pc38 | 8.0e-6 | 4.3e-7 | 0 |
| 10240 | C repeated, with rank placement logged | 4.0e-6 | 4.8e-7 | 2.4e-8 |
| 20480 | B, 2 ranks on one GPU | 7.0e-6 | 5.4e-7 | 1.2e-8 |
| 20480 | C, pc10 + pc38 | 3.0e-6 | 7.1e-7 | 1.2e-8 |

All against A (1 rank, 1 GPU); bars 1e-4 eV, 1e-5 eV/A, 1e-5. Largest force 1.68 eV/A, so the force differences are
2-6 float32 ulps (one ulp at 1.68 is 1.2e-7): the same per-atom round-off as 1-rank Kokkos vs CPU style (4.2e-7).

Checks that the runs are what they claim:
- C ran on both machines with one GPU each: a wrapper logged rank 0 on phy-tcm-pc10 and rank 1 on phy-tcm-pc38
  (`logs/where.C`), and during the repeat each machine's nvidia-smi listed an `lmp` process on its GPU.
- The work was split, not duplicated: LAMMPS reports 2 MPI tasks owning 5119 and 5121 atoms, with about 4600 ghost atoms each (10240
  atoms), and the dumped forces differ from A by a few ulps rather than being bit-identical.
- Open MPI over TCP on 10.185.91.0/24; Kokkos turned GPU-aware MPI off (not detected), so ghost data goes through
  the host. That costs time, not accuracy; it is relevant to the timing half.

Not done: the timing half (needs pc10's GPU free; another user's job was on it during these runs).
