"""``element_init: periodic_table``: element vectors that start similar for similar elements."""
import math

import pytest
import torch
from ase.data import chemical_symbols
from ase.io import write

import train as T
from flashace.elements import element_properties, init_elements, periodic_table_vectors
from test_train_foundation import MODEL_KWARGS, _config, _frames

Z = {s: z for z, s in enumerate(chemical_symbols)}


def test_the_table_is_complete_and_right_where_everyone_knows_it():
    symbols, values = element_properties()
    assert symbols == chemical_symbols[1:119] and values.shape == (118, 4)
    period, group, chi, radius = values.T
    assert torch.isfinite(values).all() and (radius > 0.2).all() and (radius < 2.7).all() and (chi >= 0.7).all()
    for s, p, g in (("H", 1, 1), ("He", 1, 18), ("O", 2, 16), ("Fe", 4, 8), ("La", 6, 3), ("Lu", 6, 3), ("Hf", 6, 4), ("Au", 6, 11), ("Og", 7, 18)):
        assert (period[Z[s] - 1], group[Z[s] - 1]) == (p, g), s
    assert int(chi.argmax()) + 1 in (Z["F"], Z["Ne"]) and chi[Z["O"] - 1] == pytest.approx(3.44)
    assert radius[Z["C"] - 1] == pytest.approx(0.76) and radius[Z["Cs"] - 1] == pytest.approx(2.44)


def test_the_products_of_the_vectors_are_the_similarity_of_the_elements():
    n = 40000
    v = periodic_table_vectors(n, torch.Generator().manual_seed(3))
    x = element_properties()[1].double()
    x = x[:, [2, 3, 0, 1]]
    x = (x - x[:94].mean(0)) / x[:94].std(0, unbiased=False)
    kernel = torch.exp(-torch.cdist(x, x) ** 2 / (2 * 2.0 ** 2))
    found = (v.double() @ v.double().T) / n
    assert v.shape == (118, n)
    assert (found - kernel).abs().max() < 6 / math.sqrt(n)
    assert (v.pow(2).mean(1) - 1).abs().max() < 6 / math.sqrt(n)         # the size of a fresh embedding
    k = lambda a, b: float(kernel[Z[a] - 1, Z[b] - 1])
    assert min(k("Mg", "Ca"), k("Ag", "Au"), k("O", "S"), k("F", "Cl")) > 0.6 and k("Na", "Cl") < 0.2


def test_only_the_element_table_changes():
    def model():
        torch.manual_seed(5)
        return T.TransformersACE(**MODEL_KWARGS)

    a, b, c = model(), model(), model()
    after = torch.random.get_rng_state()
    init_elements(b, "random")
    init_elements(c, "periodic_table")
    assert torch.equal(after, torch.random.get_rng_state())               # the random stream of the run stays
    for name, p in a.state_dict().items():
        assert torch.equal(p, b.state_dict()[name]), name
        same = torch.equal(p, c.state_dict()[name])
        assert same is (name != "emb.weight"), name
    size = MODEL_KWARGS["hidden_dim"]
    expected = periodic_table_vectors(size, torch.Generator().manual_seed(5))
    assert torch.allclose(c.emb.weight[1:], expected[:117]) and torch.equal(c.emb.weight[0], a.emb.weight[0])


def test_atoms_of_similar_elements_start_with_similar_energies():
    """Row Z of the table is used for element Z: exchange Mg for Ca, and for Cl."""
    from ase.build import bulk

    torch.manual_seed(0)
    model = T.TransformersACE(**{**MODEL_KWARGS, "hidden_dim": 64}).double().eval()
    init_elements(model, "periodic_table")
    h = {}
    for s in ("Mg", "Ca", "Cl"):
        h[s] = model.emb(torch.tensor([Z[s]]))[0]
    cos = lambda a, b: float(h[a] @ h[b] / h[a].norm() / h[b].norm())
    assert cos("Mg", "Ca") > 0.6 > 0.4 > cos("Mg", "Cl")
    assert bulk("Mg").numbers[0] == Z["Mg"]


def test_training_starts_from_it_and_a_checkpoint_wins(tmp_path, monkeypatch):
    write(tmp_path / "train.extxyz", _frames(12, seed=6))
    seen, build = [], T.build_optimizer

    def recorded(model, config):
        seen.append(model.emb.weight.detach().clone())
        return build(model, config)

    monkeypatch.setattr(T, "build_optimizer", recorded)
    common = dict(train_file=str(tmp_path / "train.extxyz"), epochs=1, element_init="periodic_table", seed=3)
    T.main(["--config", str(_config(tmp_path, **common))])
    expected = periodic_table_vectors(seen[0].shape[1], torch.Generator().manual_seed(3))
    assert torch.allclose(seen[0][1:], expected[:117])

    trained = torch.load(tmp_path / "model.pt", map_location="cpu", weights_only=False)["model_state_dict"]["emb.weight"]
    present = trained.sub(seen[0]).abs().amax(1) > 1e-4                   # the elements of the frames have moved
    assert present.any()
    T.main(["--config", str(_config(tmp_path, **common, resume_from=str(tmp_path / "model.pt"), learning_rate=1e-12,
                                    model_save_path=str(tmp_path / "again.pt")))])
    again = torch.load(tmp_path / "again.pt", map_location="cpu", weights_only=False)["model_state_dict"]["emb.weight"]
    assert torch.allclose(again, trained, atol=1e-6) and not torch.allclose(again[present], seen[1][present], atol=1e-5)


@pytest.mark.parametrize("bad", ["mendeleev", 3, True])
def test_unknown_names_are_refused(bad):
    torch.manual_seed(0)
    with pytest.raises(ValueError, match="element_init"):
        init_elements(T.TransformersACE(**MODEL_KWARGS), bad)
