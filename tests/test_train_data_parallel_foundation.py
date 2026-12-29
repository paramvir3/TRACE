"""The MPtrj training options under data parallelism (torchrun, gloo, CPU, ``data_parallel: exact``).

Pre-registered (2026-12-04): with ``train_store``, ``split_mode: group``, ``neighbor_backend: vesin``,
``max_atoms_per_batch``, ``loss_type: huber``, ``ema_decay`` and attention dropout all on, a two-process run equals the
one-process run with ``batch_seeded_rng: true`` BITWISE -- every batch evaluated by exactly one rank, the same gradients
at every optimiser step, the same parameters after it, the same history (validated with the EMA weights), and the same
``model.pt`` (EMA weights and raw weights).
"""
import sys
from pathlib import Path

import pytest
import torch
import yaml
from ase.io import write

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_train_data_parallel import _equal, _run, _same_history  # noqa: E402
from test_train_foundation import MODEL_KWARGS, _frames  # noqa: E402

pytest.importorskip("vesin")


def _config(directory):
    from trace_data.build import build

    directory.mkdir(parents=True, exist_ok=True)
    frames = _frames(20, seed=9, groups=[f"mp-{(7 * k) % 10}" for k in range(20)])
    write(directory / "train.extxyz", frames)
    build(directory / "train.extxyz", directory / "store", group_key="material_id")
    config = {
        "device": "cpu", "seed": 3, "architecture_version": 2, **MODEL_KWARGS, "attention_dropout": 0.1,
        "train_store": str(directory / "store"), "split_mode": "group", "val_split": 0.2,
        "neighbor_backend": "vesin", "max_atoms_per_batch": 24, "batch_size": 1, "grad_accum_steps": 2,
        "epochs": 2, "optimizer": "adamw", "learning_rate": 5e-3, "clip_grad_norm": 1.0,
        "energy_weight": 1.0, "forces_weight": 10.0, "stress_weight": 1.0, "num_workers": 0,
        "loss_type": "huber", "huber_delta_energy": 0.01, "huber_delta_force": 0.05, "huber_delta_stress": 0.01,
        "ema_decay": 0.8, "solve_atomic_energies": True,
        "batched_graphs": True, "batch_seeded_rng": True, "data_parallel": "exact",
        "torch_num_threads": 1, "torch_num_interop_threads": 1,
        "model_save_path": str(directory / "model.pt"), "save_last_checkpoint": False, "plot_training_curves": False,
    }
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_foundation_options_two_processes_equal_one_bitwise(tmp_path):
    (seq,) = _run(_config(tmp_path / "one"), tmp_path / "one" / "out", 1)
    ranks = _run(_config(tmp_path / "two"), tmp_path / "two" / "out", 2)

    evaluated = sorted(batch for record in ranks for batch in record["batches"])
    assert evaluated == sorted(seq["batches"])
    assert all(len(record["batches"]) < len(seq["batches"]) for record in ranks)   # the work was split
    assert len(seq["grads"]) >= 4
    for record in ranks:
        assert len(record["grads"]) == len(seq["grads"])
        for step, (g_par, g_seq) in enumerate(zip(record["grads"], seq["grads"])):
            assert all(_equal(a, b) for a, b in zip(g_par, g_seq)), f"gradients differ at step {step}"
        for step, (p_par, p_seq) in enumerate(zip(record["params"], seq["params"])):
            assert all(_equal(a, b) for a, b in zip(p_par, p_seq)), f"parameters differ after step {step}"
        assert _same_history(record["history"], seq["history"])

    one = torch.load(tmp_path / "one" / "model.pt", map_location="cpu")
    two = torch.load(tmp_path / "two" / "model.pt", map_location="cpu")
    for key in ("model_state_dict", "raw_model_state_dict"):
        assert one[key].keys() == two[key].keys()
        assert all(_equal(one[key][k], two[key][k]) for k in one[key]), key
    assert any(not torch.equal(one["model_state_dict"][k], one["raw_model_state_dict"][k])
               for k in one["model_state_dict"] if one["model_state_dict"][k].is_floating_point())
