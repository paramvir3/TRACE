"""A misspelled option must not pass in silence: the run would train something else than the user asked for."""
import ast
from pathlib import Path

import pytest
import yaml

import train as T

ROOT = Path(__file__).resolve().parents[1]


def keys_read(source, name="config"):
    """Every string key that ``source`` reads from a dictionary called ``name``."""
    out = set()
    for n in ast.walk(ast.parse(source)):
        key = owner = None
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("get", "pop", "setdefault") and n.args:
            key, owner = n.args[0], n.func.value
        elif isinstance(n, ast.Subscript):
            key, owner = getattr(n.slice, "value", None) if type(n.slice).__name__ == "Index" else n.slice, n.value
        elif isinstance(n, ast.Compare) and isinstance(n.ops[0], (ast.In, ast.NotIn)):
            key, owner = n.left, n.comparators[0]
        if isinstance(owner, ast.Name) and owner.id == name and isinstance(key, ast.Constant) and isinstance(key.value, str):
            out.add(key.value)
    return out


def test_the_list_holds_what_the_code_reads_and_nothing_else():
    read = keys_read((ROOT / "train.py").read_text()) | keys_read((ROOT / "flashace/optim.py").read_text())
    assert len(read) > 100                                          # the search itself works
    widths = {f"huber_delta_{name}{end}" for name in ("energy", "force", "stress") for end in ("", "_start")}
    refused = {"temperature_force_ref", "temperature_force_exponent"}       # known, and refused with their own message
    assert T.CONFIG_KEYS == read | widths | refused | set(T.V5_OPTIONS)


@pytest.mark.parametrize("wrong, right", [("attention_scor", "attention_score"), ("forces_wieght", "forces_weight"),
                                          ("huber_delta_forces", "huber_delta_force"), ("Learning_rate", "learning_rate"),
                                          ("batched_graph", "batched_graphs"), ("epoch", "epochs")])
def test_a_misspelled_option_is_refused(wrong, right):
    with pytest.raises(ValueError, match=f"{wrong}.*did you mean '{right}'"):
        T.check_config_keys({"r_max": 6.0, wrong: 1})


def test_a_key_that_resembles_nothing_is_named(capsys):
    T.check_config_keys({"r_max": 6.0, "epochs": 3})
    assert capsys.readouterr().out == ""
    T.check_config_keys({"r_max": 6.0, "comment": "third try", "output_dir": "x"})
    assert "comment, output_dir" in capsys.readouterr().out


def test_training_starts_with_the_check(tmp_path):
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({"r_max": 6.0, "attention_scor": "bounded"}))
    with pytest.raises(ValueError, match="attention_score"):
        T.main(["--config", str(tmp_path / "c.yaml")])


def test_no_configuration_of_the_repository_is_refused():
    checked = 0
    for p in ROOT.glob("**/*.yaml"):
        c = yaml.safe_load(p.read_text()) if ".claude" not in p.relative_to(ROOT).parts else None
        if isinstance(c, dict) and "r_max" in c:
            T.check_config_keys(c)
            checked += 1
    assert checked > 50
