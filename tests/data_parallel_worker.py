"""One process of a training run for tests/test_train_data_parallel.py (not a test module).

Run alone (one process) or under ``torchrun`` (one per rank).  Records, for the test to compare:

* every batch this process evaluated, by its energy labels (``AtomisticDataset.collate_batched``
  is called once per evaluated batch, in training and in validation);
* the gradients handed to every optimiser step and the parameters after it;
* the history ``train.main`` returns.

Usage: python data_parallel_worker.py CONFIG OUT_PREFIX  ->  OUT_PREFIX_rank<R>.pt
"""
import math
import os
import sys
import warnings

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(config_path, out_prefix):
    warnings.simplefilter("ignore")
    import train

    record = {"batches": [], "grads": [], "params": []}
    collate = train.AtomisticDataset.collate_batched

    def recording_collate(items):
        record["batches"].append(tuple(float(item["t_E"]) for item in items))
        return collate(items)

    train.AtomisticDataset.collate_batched = staticmethod(recording_collate)

    # The accumulated .grad after every training batch this process evaluated (on the CPU), so a
    # test can recover each batch's own gradient as the difference of successive snapshots and bound
    # the round-off of summing a window's batch gradients in another order.
    record["accumulated"] = []
    batched_step = train._batched_train_step
    seen_model = []

    def recording_step(model, *args, **kwargs):
        seen_model[:] = [model]
        loss = batched_step(model, *args, **kwargs)
        record["accumulated"].append(
            [None if p.grad is None else p.grad.detach().cpu().clone() for p in model.parameters()])
        return loss

    train._batched_train_step = recording_step

    # The gradients right after the all-reduce, before they are clipped.
    record["reduced"] = []
    reduce = train._AllReduceDataParallel.sum_gradients

    def recording_reduce(self, parameters):
        reduce(self, parameters)
        record["reduced"].append([None if p.grad is None else p.grad.detach().cpu().clone() for p in seen_model[0].parameters()]
                                 if seen_model else None)

    train._AllReduceDataParallel.sum_gradients = recording_reduce

    def parameters(optimizer):
        """The optimiser's parameters, in the model's order once a training batch has shown the model
        (so that ``grads`` and ``params`` line up with ``accumulated``)."""
        owned = [p for group in optimizer.param_groups for p in group["params"]]
        if not seen_model:
            return owned
        ids = {id(p) for p in owned}
        return [p for p in seen_model[0].parameters() if id(p) in ids]

    # TRACE_TEST_PERTURB_RANK=r: rank r's optimiser step lands one ulp off (parameters and optimiser
    # state), as a non-deterministic kernel can make it; registered first, so the record shows it.
    perturbed = os.environ.get("TRACE_TEST_PERTURB_RANK")
    if perturbed is not None and int(perturbed) == int(os.environ.get("RANK", 0)):
        def nudge(optimizer, args, kwargs):
            with torch.no_grad():
                for p in parameters(optimizer):
                    for t in [p] + [v for v in optimizer.state.get(p, {}).values() if torch.is_tensor(v)]:
                        t.copy_(torch.nextafter(t, torch.full_like(t, math.inf)))
        register_optimizer_step_post_hook(nudge)

    register_optimizer_step_pre_hook(lambda optimizer, args, kwargs: record["grads"].append(
        [None if p.grad is None else p.grad.detach().cpu().clone() for p in parameters(optimizer)]))
    # Every model parameter's gradient at each step (None where it has none), in the order of
    # ``accumulated``.
    record["model_grads"] = []
    register_optimizer_step_pre_hook(lambda optimizer, args, kwargs: record["model_grads"].append(
        [None if p.grad is None else p.grad.detach().cpu().clone() for p in seen_model[0].parameters()]
        if seen_model else None))
    register_optimizer_step_post_hook(lambda optimizer, args, kwargs: record["params"].append(
        [p.detach().cpu().clone() for p in parameters(optimizer)]))

    record["history"] = train.main(["--config", config_path])
    torch.save(record, f"{out_prefix}_rank{int(os.environ.get('RANK', 0))}.pt")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
