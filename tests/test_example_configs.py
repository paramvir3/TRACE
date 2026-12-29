"""Every training configuration that ships with the package must train: people start from them."""
from pathlib import Path

import numpy as np
import pytest
import yaml
from ase.io import write

import train as T
from test_train_foundation import _frames

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [p for pattern in ("configs/*.yaml", "training/config.yaml", "training/h100_run/*.yaml", "training_examples/**/*.yaml")
           for p in sorted(ROOT.glob(pattern)) if "r_max" in (yaml.safe_load(p.read_text()) or {})]


def test_the_list_is_not_empty():
    names = {str(p.relative_to(ROOT)) for p in CONFIGS}
    assert {"configs/cspbi3.yaml", "training/config.yaml", "training_examples/water_ccsd/config.yaml"} <= names


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: str(p.relative_to(ROOT)))
def test_a_shipped_configuration_trains(path, tmp_path):
    """One epoch on a few small structures, on the CPU; the model, the loss and the optimiser as shipped."""
    write(tmp_path / "train.extxyz", _frames(8))
    config = yaml.safe_load(path.read_text())
    config.update(train_file=str(tmp_path / "train.extxyz"), valid_file=None, val_split=0.25, split_block_size=2, split_gap=0,
                  epochs=1, temperature_scale_epochs=0, model_save_path=str(tmp_path / "model.pt"), plot_dir=str(tmp_path),
                  checkpoint_dir=str(tmp_path), device="cpu", num_workers=0, resume_from=None, torch_num_threads=1,
                  plot_training_curves=False)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    history = T.main(["--config", str(tmp_path / "config.yaml")])
    assert len(history["val_loss"]) == 1 and np.isfinite(history["val_loss"][0]) and (tmp_path / "model.pt").exists()
