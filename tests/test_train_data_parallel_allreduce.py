"""Data-parallel training with ``data_parallel: allreduce``: the path that runs on GPUs (NCCL).

The batches of each optimiser step (a window of ``grad_accum_steps`` batches) are dealt out across
the ranks exactly as in the bitwise ``exact`` mode (tests/test_train_data_parallel.py): batch ``b``
of a window goes to rank ``b mod world``.  What differs is how the window's gradients are summed:

* each rank lets ``.grad`` accumulate over its own batches, then ONE all-reduce over a flat buffer
  sums the ranks' partial sums (gloo on the CPU, NCCL on GPUs; the code is the same);
* every rank receives the same summed buffer, so all ranks step identically; rank 0's parameters
  and buffers are still broadcast after every step (one coalesced broadcast);
* metrics are reduced per batch to their sufficient statistics (sums, counts, and the weighted
  mean and M2 of the offset-free energy error) and merged in batch order at the end of the epoch,
  instead of recording every predicted force.

So a run on W ranks is the sequential run with the same ``grad_accum_steps`` up to the ORDER in
which each window's batch gradients are added.  Summing k terms in two orders differs by at most
2 (k - 1) u sum_b |g_b| elementwise (u the unit round-off; Higham, Accuracy and Stability of
Numerical Algorithms, 2nd ed., section 4.2).  That bound is asserted at every step for the reduction
itself: the reduced gradient against the ranks' own partial sums.  The run is compared with the
sequential one by pre-registered relative tolerances: after the first step the parameters differ by
round-off, and at the first step the batch gradients can, too.  TorchScript profiles a function in
its first call and optimises it after that, so a batch that is one process's first can differ in the
last digit from the same batch as another's second (2026-12-25, torch 2.12, four ranks: 1.4e-17 for
one batch, exactly 0 for all with the profiling off; until then the bound was asserted between the
two runs, which failed).

The CPU tests run the redox configuration of the exact-mode tests (float64).  The GPU test needs
two CUDA devices and is skipped otherwise.
"""
import math

import pytest
import torch

import train
from test_train_data_parallel import _equal, _run, _write_config  # noqa: F401  (helpers only)

ACCUM = 4                       # windows of 4 and 3 batches: 7 training structures, batch size 1


def _windows(n_batches, accum):
    """The batch indices of each optimiser step of one epoch, in order."""
    return [list(range(s, min(s + accum, n_batches))) for s in range(0, n_batches, accum)]


def _batch_gradient_magnitudes(sequential, accum, n_batches=7, epochs=2):
    """sum_b |g_b| of every step's window, from the sequential run's accumulated snapshots.

    In the sequential run ``.grad`` accumulates batch by batch and is cleared after each step, so
    batch b's own gradient is the difference of successive snapshots within a window.
    """
    snapshots = iter(sequential["accumulated"])
    magnitudes = []
    for _epoch in range(epochs):
        for window in _windows(n_batches, accum):
            previous, total = None, None
            for _batch in window:
                current = next(snapshots)
                own = [None if c is None else (c if p is None else c - p)
                       for c, p in zip(current, previous or [None] * len(current))]
                total = [None if g is None else (g.abs() if t is None else t + g.abs())
                         for g, t in zip(own, total or [None] * len(own))]
                previous = current
            magnitudes.append((len(window), total))
    return magnitudes


def _partial_sums(ranks, accum, n_batches=7, epochs=2):
    """For every step: what each rank's ``.grad`` held before the reduction (None for a rank without a batch)."""
    snapshots = [iter(record["accumulated"]) for record in ranks]
    steps = []
    for _epoch in range(epochs):
        for window in _windows(n_batches, accum):
            partial = [None] * len(ranks)
            for position, _batch in enumerate(window):
                rank = position % len(ranks)
                partial[rank] = next(snapshots[rank])
            steps.append(partial)
    assert all(next(s, None) is None for s in snapshots)
    return steps


def _assert_within_reorder_bound(parallel_grads, sequential_grads, k, magnitude, unit_roundoff):
    for a, b, m in zip(parallel_grads, sequential_grads, magnitude):
        assert (a is None) == (b is None), "a parameter has a gradient in one run only"
        if a is None:
            continue
        bound = 2.0 * max(k - 1, 1) * unit_roundoff * m
        excess = (a - b).abs() - bound
        assert float(excess.max()) <= 0.0, (
            f"gradient differs by more than the reordering bound: max |diff| {float((a - b).abs().max()):.3e}, "
            f"max bound {float(bound.max()):.3e}")


def _close(a, b, rtol, atol):
    if a is None or b is None:
        return a is None and b is None
    return torch.allclose(a, b, rtol=rtol, atol=atol)


def _history_close(a, b, rtol):
    def same(x, y):
        return (math.isnan(x) and math.isnan(y)) or math.isclose(x, y, rel_tol=rtol, abs_tol=1e-12)
    return a.keys() == b.keys() and all(
        len(a[k]) == len(b[k]) and all(same(x, y) for x, y in zip(a[k], b[k])) for k in a)


@pytest.fixture(scope="module")
def sequential(tmp_path_factory):
    directory = tmp_path_factory.mktemp("sequential_allreduce")
    (record,) = _run(_write_config(directory, grad_accum_steps=ACCUM), directory / "out", 1)
    return directory, record


@pytest.mark.parametrize("world", [2, 4])
def test_allreduce_run_equals_the_sequential_run_to_round_off(sequential, tmp_path, world):
    seq_dir, seq = sequential
    ranks = _run(_write_config(tmp_path, grad_accum_steps=ACCUM, data_parallel="allreduce"),
                 tmp_path / "out", world)

    # the work was split: each batch evaluated by exactly one rank, every batch evaluated
    evaluated = sorted(batch for record in ranks for batch in record["batches"])
    assert evaluated == sorted(seq["batches"])
    assert all(len(record["batches"]) < len(seq["batches"]) for record in ranks)

    magnitudes = _batch_gradient_magnitudes(seq, ACCUM)
    assert len(seq["model_grads"]) == len(magnitudes) == 4      # 2 epochs x windows of 4 and 3
    dtype = next(g for g in seq["model_grads"][0] if g is not None).dtype
    assert dtype == torch.float64                                # the redox configuration
    u = torch.finfo(dtype).eps / 2

    # the reduction: the sum of the ranks' partial sums, up to the order of the additions
    for step, partial in enumerate(_partial_sums(ranks, ACCUM)):
        held = [p for p in partial if p is not None]
        for j, reduced in enumerate(ranks[0]["reduced"][step]):
            terms = [p[j] for p in held if p[j] is not None]
            assert (reduced is None) == (not terms)
            if terms:
                _assert_within_reorder_bound([reduced], [sum(terms[1:], terms[0].clone())], len(terms), [sum(t.abs() for t in terms)], u)

    for record in ranks:
        assert len(record["model_grads"]) == len(seq["model_grads"])
        # Against the sequential run: the parameters differ by round-off, so an element's gradient can move by
        # any fraction of its OWN size where the batch gradients nearly cancel (seen: |diff| 7e-19 on an
        # element with sum_b |g_b| < 1e-9).  The scale is the tensor's: |diff| <= 1e-9 max(sum_b |g_b|).
        # (Changed from an elementwise 1e-9 sum_b |g_b|, first written, which that element failed; the
        # worst measured ratio over all four steps was 6e-15, 2026-11-29.)
        for step in range(len(seq["model_grads"])):
            k, magnitude = magnitudes[step]
            for a, b, m in zip(record["model_grads"][step], seq["model_grads"][step], magnitude):
                assert (a is None) == (b is None)
                if a is not None:
                    assert float((a - b).abs().max()) <= 1e-9 * float(m.max()), f"gradients differ at step {step}"
        for step, (p_par, p_seq) in enumerate(zip(record["params"], seq["params"])):
            assert all(_close(a, b, 1e-10, 1e-13) for a, b in zip(p_par, p_seq)), f"parameters differ after step {step}"
        assert _history_close(record["history"], seq["history"], 1e-9)

    # every rank received the same summed gradients, bit for bit
    for record in ranks[1:]:
        for g_r, g_0 in zip(record["model_grads"], ranks[0]["model_grads"]):
            assert all(_equal(a, b) for a, b in zip(g_r, g_0))

    for rank in range(1, world):
        assert "Training finished" in (tmp_path / f"stdout_rank{rank}.txt").read_text()
    saved = torch.load(tmp_path / "model.pt", map_location="cpu")["model_state_dict"]
    reference = torch.load(seq_dir / "model.pt", map_location="cpu")["model_state_dict"]
    assert saved.keys() == reference.keys()
    assert all(_close(saved[k], reference[k], 1e-10, 1e-13) for k in reference)


def test_allreduce_broadcasts_rank_zero_state_after_every_step(sequential, tmp_path):
    """Rank 1's optimiser step is nudged one ulp; the coalesced broadcast overwrites it."""
    _seq_dir, seq = sequential
    rank0, rank1 = _run(_write_config(tmp_path, grad_accum_steps=ACCUM, data_parallel="allreduce"),
                        tmp_path / "out", 2, perturb_rank=1)
    assert not all(_equal(a, b) for a, b in zip(rank1["params"][0], rank0["params"][0]))   # the nudge happened
    for g1, g0 in zip(rank1["model_grads"], rank0["model_grads"]):
        assert all(_equal(a, b) for a, b in zip(g1, g0))     # so every later step started from rank 0's state
    for p0, p_seq in zip(rank0["params"], seq["params"]):
        assert all(_close(a, b, 1e-10, 1e-13) for a, b in zip(p0, p_seq))


def test_metric_trackers_merge_their_batch_statistics_exactly():
    """Per-batch trackers merged in batch order give the one-tracker result to round-off."""
    torch.manual_seed(0)
    whole, merged = train.MetricTracker(), train.MetricTracker()
    for b in range(5):
        n_struct = 3 + b % 2
        n_atoms = torch.tensor([2 + (b + s) % 4 for s in range(n_struct)])
        batch = torch.repeat_interleave(torch.arange(n_struct), n_atoms)
        n = int(n_atoms.sum())
        args = (torch.randn(n_struct, dtype=torch.float64) * 3 - 100.0, torch.randn(n, 3, dtype=torch.float64),
                torch.randn(n_struct, 3, 3, dtype=torch.float64), torch.randn(n_struct, dtype=torch.float64) - 100.0,
                torch.randn(n, 3, dtype=torch.float64), torch.randn(n_struct, 3, 3, dtype=torch.float64),
                torch.tensor([1.0, 0.0] * 2)[:n_struct].double(), batch, n_atoms)
        has_energy = torch.tensor([1.0] * (n_struct - 1) + [float(b % 2)], dtype=torch.float64)
        whole.update_batched(*args, has_energy=has_energy)
        part = train.MetricTracker()
        part.update_batched(*args, has_energy=has_energy)
        merged.merge(part.state())
    for x, y in zip(whole.get_metrics(), merged.get_metrics()):
        assert math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)

    whole_e, merged_e = train.ElectrostaticMetricTracker(), train.ElectrostaticMetricTracker()
    name = train.ELECTROSTATIC_OBSERVABLES[0][0]
    for b in range(3):
        errors = {name: [torch.randn(3, dtype=torch.float64), None]}
        whole_e.update(errors)
        part = train.ElectrostaticMetricTracker()
        part.update(errors)
        merged_e.merge(part.state())
    assert whole_e.count == merged_e.count
    assert all(math.isclose(whole_e.sse[k], merged_e.sse[k], rel_tol=1e-12) for k in whole_e.sse)


@pytest.mark.parametrize("config,environ,match", [
    ({"device": "cpu", "batched_graphs": True, "data_parallel": "allreduce", "grad_accum_steps": 3},
     {"WORLD_SIZE": "2", "RANK": "0"}, "multiple"),
    ({"device": "cuda", "batched_graphs": True, "data_parallel": "exact", "grad_accum_steps": 2},
     {"WORLD_SIZE": "2", "RANK": "0"}, "allreduce"),
    ({"device": "cpu", "batched_graphs": True, "data_parallel": "bogus", "grad_accum_steps": 2},
     {"WORLD_SIZE": "2", "RANK": "0"}, "data_parallel"),
])
def test_unsupported_allreduce_settings_are_refused(config, environ, match):
    with pytest.raises(ValueError, match=match):
        train.data_parallel_world(config, environ)


def test_data_parallel_mode_defaults():
    assert train.data_parallel_mode({"device": "cpu"}) == "exact"
    assert train.data_parallel_mode({"device": "cuda"}) == "allreduce"
    assert train.data_parallel_mode({"device": "cuda:1"}) == "allreduce"
    assert train.data_parallel_mode({"device": "cpu", "data_parallel": "allreduce"}) == "allreduce"
    config = {"device": "cuda", "batched_graphs": True, "grad_accum_steps": 4}
    assert train.data_parallel_world(config, {"WORLD_SIZE": "2", "RANK": "1"}) == (1, 2)
    assert train.data_parallel_world(config, {}) == (0, 1)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_two_gpus_equal_one_gpu_to_round_off(tmp_path_factory):
    """NCCL on two GPUs against one GPU with the same grad_accum_steps (local model, float32)."""
    def config(directory, **extra):
        return _write_config(directory, device="cuda", grad_accum_steps=ACCUM, electrostatics={"enabled": False},
                             deterministic=True, **extra)

    one_dir = tmp_path_factory.mktemp("one_gpu")
    (seq,) = _run(config(one_dir), one_dir / "out", 1)
    two_dir = tmp_path_factory.mktemp("two_gpus")
    ranks = _run(config(two_dir, data_parallel="allreduce"), two_dir / "out", 2)
    assert sorted(b for r in ranks for b in r["batches"]) == sorted(seq["batches"])
    k, magnitude = _batch_gradient_magnitudes(seq, ACCUM)[0]
    u = torch.finfo(torch.float32).eps / 2
    for record in ranks:
        _assert_within_reorder_bound(record["model_grads"][0], seq["model_grads"][0], k, magnitude, u)
