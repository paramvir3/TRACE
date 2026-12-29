# Training TRACE

Moved verbatim from the README on 2026-11-28 (the README now keeps a short example).


Prepare an ASE-readable extended XYZ trajectory containing energies, forces,
periodic cells, and optionally stresses. Copy and edit the example configuration:

```bash
cp configs/cspbi3.yaml my_training.yaml
python train.py --config my_training.yaml
```

To train the v3 research architecture on the supplied local data:

```bash
python train.py --config configs/trace_v3_cspbi3.yaml
python train.py --config configs/trace_v3_water_ccsd.yaml
```

Training saves the configured `.pt` checkpoint. By default it also writes:

```text
plots/training_curves.png
plots/training_history.csv
```

`model.pt` is the best validation checkpoint after the stress-weight ramp;
`model_last.pt` records the final epoch. The supplied CsPbI3 configuration uses
a deterministic blocked trajectory split so adjacent frames are not scattered
between training and validation. Set `optimizer: "muon"` in the YAML to use
Muon on transformer hidden matrices with auxiliary AdamW for embeddings,
readout layers, radial/tensor-product support weights, biases, normalization
weights, and other non-hidden parameters.

Muon uses `muon_ns_dtype: "auto"` by default: Newton--Schulz arithmetic stays
at the model precision on CPU and uses BF16 on CUDA hardware that supports it,
matching the reference Muon throughput path. Set `muon_ns_dtype: "float32"`
when an exactly FP32 optimizer trajectory is required.


## What the log says, and what the configuration may say

- **Force errors** in the table are averaged over the atoms of each structure first and then over the structures: a cell of
  4 atoms counts as much as one of 400. An error per atom, as usually published, can differ a lot from it.
- **Misspelled options stop the run.** A key that `train.py` does not know and that resembles one it knows is an error
  (`did you mean ...?`); any other unknown key is named in a warning. Until 2026-12-25 both were ignored in silence.
- **Every element needs a reference energy.** With `solve_atomic_energies: true` they are fitted to the training data; a table
  in `atomic_energies` must hold every element of the training and validation data. Otherwise training stops at once and
  names the element. The trained model then accepts these elements only, in Python and in LAMMPS. Until 2026-12-25 an element
  missing from the table counted as 0 eV without a word, unless its atomic number was above all others in it.
- **Large total energies are safe.** References are subtracted and added in double precision, so all-electron energies of
  1e5 eV per structure lose nothing, although the model computes in single precision.
- **No volume, no stress.** Slabs, wires and molecules without three lattice vectors train on energies and forces. A stress in
  their file (often zeros) is not used, and the calculator raises ASE's `PropertyNotImplementedError` for it.

## Continuing a run

```yaml
resume_from: path/to/model_last.pt
resume_load_optimizer: true
resume_load_scheduler: true
batch_seeded_rng: true          # in the first run as well
```

With these settings the continued run is the uninterrupted one, bit for bit on a CPU (`tests/test_train_resume.py`). To train in pieces, for example under the time limit of a cluster, keep `epochs` at
the length of the whole run and set `stop_after_epoch`: the schedules of learning rate, temperature and loss depend on
`epochs`. The checkpoint also carries the best validation loss so far and the count of the
early stopping. Until 2026-12-25 a continued run forgot both, and its first epoch replaced `model.pt` even with a worse
model. Checkpoints are written to a temporary file and then renamed, so a run that is killed while saving keeps the last
complete one.

## Is the model learning forces at all?

Many structures in large relaxation data sets are close to equilibrium: about a third of MPtrj's force components are
below 0.01 eV/Å. A model that predicts **zero force on every atom** then has a small force error, and a run can look
converged while it has learned nothing. After the first epoch `train.py` therefore prints what zero force would score
on the validation set; compare every force error with that line. It is also in the history as `val_zero_force_rmse`.

A run whose model predicts zero force on *every* validation structure that has DFT forces is stopped with an error. Its
readout is saturated: all gradients are zero, and no further step can change it.

## Options for large, chemically diverse data

All of them are off by default, and a configuration without them trains exactly as before.

| key | default | what it does |
|---|---|---|
| `lr_scaling: initial_size` | `none` | With `optimizer: muon`: every AdamW step is relative to the size the weights start with. TRACE mixes two conventions (e3nn weights of size 1; `torch.nn.Linear` weights of size `1/sqrt(3 n_in)`, about 0.07), and at one learning rate the second kind moves about 14 times faster relative to its size. On MPtrj that saturates the readout at learning rates of 1.6e-2 and above. Residual layer scales count as weights of size 1 whatever they start at, so that attention and feed-forward net can grow out of a small `attention_layer_scale_init`. |
| `lr_warmup_steps` | 0 | Linear warm-up counted in optimiser steps, with `lr_scheduler_interval: step`. |
| `readout_init_scale` | 1 | Factor on the last readout layer at the start. |
| `element_init: periodic_table` | `random` | Element vectors that start similar for elements of similar electronegativity, covalent radius, period and group. |
| `rotation_invariant_loss: true` | `false` | Penalises the length of each atom's force error and the Frobenius norm of the stress error instead of their Cartesian components. The published loss depends on how a structure is oriented: a large force error costs up to `sqrt(3)` times more along a cube diagonal than along an axis, and a shear stress error counts once although it stands twice in the tensor. Averaged over all orientations a large force error costs 3/2 times more in the published loss, so use 1.5 times the Huber widths. Needs `batched_graphs: true`. |
| `huber_delta_energy_start`, `huber_delta_force_start`, `huber_delta_stress_start` | none | Width of the Huber loss at the first step; it falls geometrically to `huber_delta_*` over `huber_anneal_epochs` (default: all epochs). The slope for large errors stays the same, and the validation loss always uses the final widths. |

**Schedule with gradient accumulation (fixed 2026-12-24).** With `lr_scheduler_interval: step` the schedule used to count
batches while the scheduler steps once per `grad_accum_steps` batches, so with two batches per step a cosine ended
half-way down instead of at its minimum. It now counts optimiser steps. Runs without accumulation are unchanged.

**Small tests need few elements.** Learning depends on how often each combination of elements is seen. 20,000 random
frames of MPtrj hold a median of 10 frames per pair of elements, the full set 618. The same recipe learns within one
pass over 10,000 frames of 12 elements and not at all on 10,000 frames of 88. To compare models or settings on a small
budget, restrict the elements instead of sampling all of them thinly.

## Several GPUs (or CPU processes)

`train.py` runs data-parallel under `torchrun`, one process per GPU:

```bash
torchrun --nproc_per_node=4 train.py --config my_training.yaml
```

The YAML needs `batched_graphs: true` and a `grad_accum_steps` that is a multiple of the number of
GPUs. Each optimiser step evaluates `grad_accum_steps` batches of `batch_size` structures, and
these batches are dealt out across the GPUs. A run on 4 GPUs with `grad_accum_steps: 4` is
therefore the same training as one GPU with `grad_accum_steps: 4`: the same effective batch
(`batch_size × grad_accum_steps` structures) and the same learning-rate schedule. It is only
computed 4 batches at a time. To use more GPUs at a fixed effective batch, lower `batch_size` and
raise `grad_accum_steps` in proportion.

**Random numbers: set `batch_seeded_rng: true` on the one-GPU run you compare against.** Data
parallelism switches it on by itself: before each batch the generator is reseeded from (seed, epoch,
batch index), so a batch's random rotation, attention-dropout masks and Sobolev displacements do not
depend on which process evaluates it. A one-GPU run leaves it off by default and draws from one
continuous stream, so with dropout or the Sobolev term on, it is a different (equally valid) training
run. Measured on two A100s (CsPbI3, `attention_dropout: 0.03`, Sobolev on): after one optimiser step
the two-GPU run differed from the default one-GPU run by 9.4e-5 in relative parameter distance, and
from the one-GPU run with `batch_seeded_rng: true` by 4.0e-10, which is round-off
(`experiments/multi_gpu_a100_2026-11-29/README.md`, §2).

| `data_parallel` | backend | how gradients are summed | result |
|---|---|---|---|
| `allreduce` (default on CUDA) | NCCL on GPUs, gloo on CPUs | each process sums its own batches, then one all-reduce over a single flat buffer | the sequential run, up to the order in which each step's batch gradients are added |
| `exact` (default on CPU) | gloo, CPU only | every batch gradient is gathered and added in batch order | the sequential run bit for bit |

Details:
- Rank 0 writes the log and the checkpoints. The other ranks write `stdout_rank<R>.txt` next to the
  checkpoint.
- Rank 0's parameters are broadcast after every step, and at the end of each epoch the ranks are
  checked to be bitwise identical.
- Metrics travel as per-batch sums (a few numbers per batch), not as predictions.
- Every process reads the whole training set into memory. That bounds the dataset size per node.
- The electrostatics response priors are refused under data parallelism.

Tests: `tests/test_train_data_parallel.py` (exact) and `tests/test_train_data_parallel_allreduce.py`
(allreduce). In the allreduce test, step 0's gradients must agree with the sequential run within the
rounding bound 2(k−1)u Σ_b|g_b| for summing k batch gradients in another order. The two-GPU test
in that file runs only on a machine with two CUDA devices; it passed on 2 × A100-PCIE-40GB on
2026-11-29, where two GPUs trained 1.8–1.9× as fast as one (same README).
