"""Training features for foundation-model data (MPtrj): Huber loss, EMA weights, group split, atom-count batches,
training from a memory-mapped store.  Written red before the implementation (2026-12-03).

Pre-registered criteria:
  H1  ``penalty(r, None)`` is ``r**2``; ``penalty(r, delta)`` equals ``r**2`` bitwise where ``|r| <= delta`` and
      ``2 delta |r| - delta^2`` beyond, which is continuous with a continuous first derivative at ``|r| = delta``;
  H2  a batched training step with Huber deltas larger than every residual gives the MSE step's loss and gradients
      bitwise; with small deltas its loss equals the hand-computed value;
  H3  ``loss_type: huber`` is refused without ``batched_graphs: true`` and without its three deltas;
  E1  ``ModelEMA.update`` sets ``s <- d s + (1 - d) p`` for every floating parameter and copies buffers;
  E2  ``ModelEMA.applied(model)`` swaps the EMA weights in and restores the raw weights bitwise afterwards;
  E3  (end to end) the saved ``model.pt`` holds the EMA weights, the raw weights are stored beside them, and the
      saved weights reproduce the logged validation force RMSE of the best epoch;
  G1  ``split_by_group`` puts every frame on exactly one side, no group on both, is a pure function of the seed, and
      reaches at least the target validation fraction with whole groups;
  A1  ``AtomCountBatchSampler``: every index once per epoch; no batch over ``max_atoms`` unless it is one structure
      larger than that; the batches are a pure function of (seed, epoch) and differ between epochs;
  T1  (end to end) training from ``train_store`` gives the same history, bitwise, as training from the extxyz file it
      was built from, with the same group split.
"""

import numpy as np
import pytest
import torch
import yaml
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

import train as T

MODEL_KWARGS = dict(r_max=4.0, l_max=1, num_radial=4, hidden_dim=8, num_layers=1, correlation_order=2,
                    correlation_channels=4, attention_num_heads=2, attention_dropout=0.0)


# ---------------------------------------------------------------- Huber
def test_penalty_is_mse_inside_and_linear_outside():
    r = torch.tensor([-3.0, -0.5, -0.1, 0.0, 0.05, 0.1, 0.7, 2.0], dtype=torch.float64)
    assert torch.equal(T.penalty(r, None), r ** 2)
    assert torch.equal(T.penalty(r, 3.0), r ** 2)
    d = 0.1
    h = T.penalty(r, d)
    inside = r.abs() <= d
    assert torch.equal(h[inside], (r ** 2)[inside])
    assert torch.allclose(h[~inside], 2 * d * r.abs()[~inside] - d * d, rtol=0, atol=4 * torch.finfo(r.dtype).eps)
    x = torch.tensor([d, -d], dtype=torch.float64, requires_grad=True)
    for side in (1 - 1e-12, 1 + 1e-12):
        y = (x * side).requires_grad_(True)
        g, = torch.autograd.grad(T.penalty(y, d).sum(), y)
        assert torch.allclose(g.abs(), torch.full_like(g, 2 * d), rtol=1e-9, atol=0)


def _frames(n, seed=0, groups=None):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        a = bulk("NaCl", "rocksalt", a=5.5 + 0.02 * (k % 5), cubic=(k % 2 == 0))
        a.positions += rng.normal(0.0, 0.04, a.positions.shape)
        a.calc = SinglePointCalculator(a, energy=-3.3 * len(a) + rng.normal(0, 0.1),
                                       forces=rng.normal(0.0, 0.3, (len(a), 3)), stress=rng.normal(0.0, 0.01, 6))
        a.info["material_id"] = f"mp-{k // 3}" if groups is None else groups[k]
        out.append(a)
    return out


def _model(seed=0):
    torch.manual_seed(seed)
    return T.TransformersACE(**MODEL_KWARGS).double()


def _step(model, items, huber):
    model.zero_grad(set_to_none=True)
    scaler = torch.amp.GradScaler("cpu", enabled=False) if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler") \
        else torch.cuda.amp.GradScaler(enabled=False)
    loss = T._batched_train_step(
        model, items, "cpu", 1.0, 1.0, 10.0, 5.0, 0.0, 0.0, lambda z: torch.zeros((), dtype=torch.float64),
        T.MetricTracker(), scaler, len(items), huber=huber,
    )
    return float(loss), [p.grad.clone() for p in model.parameters() if p.grad is not None]


def test_batched_step_huber_large_delta_is_the_mse_step_bitwise():
    ds = T.AtomisticDataset(_frames(4), 4.0, dtype=torch.float64)
    items = [ds[k] for k in range(4)]
    model = _model()
    l_mse, g_mse = _step(model, items, None)
    l_hub, g_hub = _step(model, items, {"energy": 1e6, "force": 1e6, "stress": 1e6})
    assert l_mse == l_hub
    assert len(g_mse) == len(g_hub) and all(torch.equal(a, b) for a, b in zip(g_mse, g_hub))


def test_batched_step_huber_small_delta_matches_hand_computation():
    ds = T.AtomisticDataset(_frames(3), 4.0, dtype=torch.float64)
    items = [ds[k] for k in range(3)]
    model = _model().eval()
    deltas = {"energy": 1e-3, "force": 0.05, "stress": 2e-3}
    loss, _ = _step(model, items, deltas)
    bat = T.AtomisticDataset.collate_batched(items)
    E, F, S, _ = model.forward_batched(bat, training=True, compute_stress=True)
    E, F, S = E.detach(), F.detach(), S.detach()
    n = bat["n_atoms"].double()
    le = T.penalty((E - bat["t_E"]) / n, deltas["energy"]).sum()
    per_f = torch.zeros_like(E).index_add(0, bat["batch"], T.penalty(F - bat["t_F"], deltas["force"]).sum(1))
    lf = (per_f / (3 * n)).sum()
    dS = (S - bat["t_S"]).flatten(1)[:, [0, 4, 8, 5, 2, 1]]
    ls = (T.penalty(dS, deltas["stress"]).sum(1) / 6.0).sum()
    expected = float(1.0 * le + 10.0 * lf + 5.0 * ls)
    assert loss == pytest.approx(expected, rel=1e-12)


def test_huber_config_is_validated():
    with pytest.raises(ValueError, match="batched_graphs"):
        T.huber_deltas({"loss_type": "huber", "huber_delta_energy": 0.01, "huber_delta_force": 0.01,
                        "huber_delta_stress": 0.01, "batched_graphs": False})
    with pytest.raises(ValueError, match="huber_delta_force"):
        T.huber_deltas({"loss_type": "huber", "huber_delta_energy": 0.01, "huber_delta_stress": 0.01,
                        "batched_graphs": True})
    with pytest.raises(ValueError, match="loss_type"):
        T.huber_deltas({"loss_type": "l1", "batched_graphs": True})
    assert T.huber_deltas({}) is None
    assert T.huber_deltas({"loss_type": "huber", "huber_delta_energy": 0.01, "huber_delta_force": 0.02,
                           "huber_delta_stress": 0.03, "batched_graphs": True}) == \
        {"energy": 0.01, "force": 0.02, "stress": 0.03}


# ---------------------------------------------------------------- EMA
def test_ema_update_formula_and_buffers():
    model = _model()
    ema = T.ModelEMA(model, decay=0.9)
    before = {k: v.clone() for k, v in ema.shadow.items()}
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1)
    ema.update(model)
    for name, p in model.named_parameters():
        assert torch.allclose(ema.shadow[name], 0.9 * before[name] + 0.1 * p.detach(), rtol=0,
                              atol=4 * torch.finfo(p.dtype).eps * (1 + float(p.detach().abs().max())))
    for name, b in model.named_buffers():
        assert torch.equal(ema.shadow[name], b)


def test_ema_applied_swaps_in_and_restores_bitwise():
    model = _model()
    ema = T.ModelEMA(model, decay=0.5)
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(1.7).add_(0.3)
    raw = {k: v.clone() for k, v in model.state_dict().items()}
    ema.update(model)
    with ema.applied(model):
        for name, p in model.named_parameters():
            assert torch.equal(p.detach(), ema.shadow[name])
    for k, v in model.state_dict().items():
        assert torch.equal(v, raw[k])


# ---------------------------------------------------------------- group split
def test_split_by_group():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(40), rng.integers(1, 12, 40))
    rng.shuffle(groups)
    tr, va = T.split_by_group(groups, val_fraction=0.1, seed=7)
    assert np.array_equal(np.sort(np.concatenate([tr, va])), np.arange(len(groups)))
    assert not set(groups[tr]) & set(groups[va])
    assert len(va) >= round(0.1 * len(groups))
    largest = np.bincount(groups).max()
    assert len(va) < round(0.1 * len(groups)) + largest
    tr2, va2 = T.split_by_group(groups, val_fraction=0.1, seed=7)
    assert np.array_equal(tr, tr2) and np.array_equal(va, va2)
    _tr3, va3 = T.split_by_group(groups, val_fraction=0.1, seed=8)
    assert not np.array_equal(va, va3)
    with pytest.raises(ValueError, match="group"):
        T.split_by_group(np.zeros(10, dtype=int), val_fraction=0.1, seed=0)


# ---------------------------------------------------------------- atom-count batches
def test_atom_count_batch_sampler():
    rng = np.random.default_rng(2)
    n_atoms = rng.integers(1, 60, 500)
    n_atoms[17] = 300                                   # one structure above the cap
    s = T.AtomCountBatchSampler(n_atoms, max_atoms=256, shuffle=True, seed=5)
    s.set_epoch(0)
    b0 = list(s)
    assert len(b0) == len(s)
    flat = np.concatenate(b0)
    assert np.array_equal(np.sort(flat), np.arange(500))
    for b in b0:
        assert n_atoms[b].sum() <= 256 or len(b) == 1
    s.set_epoch(0)
    assert [list(b) for b in s] == [list(b) for b in b0]
    s.set_epoch(1)
    assert [list(b) for b in s] != [list(b) for b in b0]
    fixed = T.AtomCountBatchSampler(n_atoms, max_atoms=256, shuffle=False, seed=5)
    assert np.array_equal(np.concatenate(list(fixed)), np.arange(500))


# ---------------------------------------------------------------- end to end
def _config(tmp_path, **over):
    config = {
        "device": "cpu", "seed": 3, "architecture_version": 2, **MODEL_KWARGS,
        "batch_size": 3, "epochs": 3, "optimizer": "adamw", "learning_rate": 5e-3,
        "energy_weight": 1.0, "forces_weight": 10.0, "stress_weight": 1.0, "num_workers": 0,
        "batched_graphs": True, "batch_seeded_rng": True, "deterministic": True,
        "torch_num_threads": 1, "torch_num_interop_threads": 1, "solve_atomic_energies": True,
        "model_save_path": str(tmp_path / "model.pt"), "save_last_checkpoint": False,
        "plot_training_curves": False, "valid_file": None, "split_mode": "group", "val_split": 0.25,
        "split_group_key": "material_id",
    }
    config.update(over)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_training_from_the_store_equals_training_from_the_file(tmp_path):
    from trace_data.build import build

    frames = _frames(18, seed=4, groups=[f"mp-{(7 * k) % 18}" for k in range(18)])   # mp-10 sorts before mp-2
    write(tmp_path / "train.extxyz", frames)
    build(tmp_path / "train.extxyz", tmp_path / "store", group_key="material_id")   # from the file, as in use
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    h_file = T.main(["--config", str(_config(tmp_path / "a", train_file=str(tmp_path / "train.extxyz")))])
    h_store = T.main(["--config", str(_config(tmp_path / "b", train_file=None, train_store=str(tmp_path / "store")))])
    assert h_file.keys() == h_store.keys()
    for key in h_file:
        assert h_file[key] == h_store[key], key


def test_ema_weights_are_validated_and_saved(tmp_path):
    frames = _frames(18, seed=6)
    write(tmp_path / "train.extxyz", frames)
    history = T.main(["--config", str(_config(
        tmp_path, train_file=str(tmp_path / "train.extxyz"), ema_decay=0.5, loss_type="huber",
        huber_delta_energy=0.01, huber_delta_force=0.05, huber_delta_stress=0.01, max_atoms_per_batch=40))])
    ckpt = torch.load(tmp_path / "model.pt", map_location="cpu", weights_only=False)
    assert ckpt["ema_decay"] == 0.5
    assert "raw_model_state_dict" in ckpt
    assert any(not torch.equal(ckpt["model_state_dict"][k], ckpt["raw_model_state_dict"][k])
               for k in ckpt["model_state_dict"] if ckpt["model_state_dict"][k].is_floating_point())
    # Re-evaluate the saved weights on the validation frames: the best epoch's logged force RMSE.
    groups = np.array([a.info["material_id"] for a in frames])
    _codes, inverse = np.unique(groups, return_inverse=True)
    _tr, va = T.split_by_group(inverse, val_fraction=0.25, seed=3)
    model = T.TransformersACE(**MODEL_KWARGS)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    ds = T.AtomisticDataset([frames[i] for i in va], 4.0)
    sq, n = 0.0, 0
    for k in range(len(ds)):
        _e, f, _s, _ = model(ds[k], training=False, compute_stress=False)
        sq += float(((f.detach() - ds[k]["t_F"]) ** 2).mean()) ; n += 1
    best = int(np.argmin(history["val_loss"]))
    assert np.sqrt(sq / n) == pytest.approx(history["val_force_rmse"][best], rel=1e-5)
