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
