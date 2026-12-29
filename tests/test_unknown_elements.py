"""An element the model was not trained on is refused, in Python and in both LAMMPS exports; and total energies keep their
digits.  Until 2026-12-25 only elements beyond the largest atomic number of the table were refused: a model of Cs, Pb and
I accepted Br, with an embedding that no data had ever touched and a reference energy of 0."""
import numpy as np
import pytest
import torch
from ase import Atoms

from flashace.calculator import TransformersACECalculator
from flashace.model import TransformersACE

SIZE = dict(r_max=4.0, l_max=1, num_radial=4, hidden_dim=8, num_layers=1, correlation_order=2, correlation_channels=4,
            attention_num_heads=2)
TABLE = {11: -44123.456789012, 17: -12521.987654321}                    # the size of all-electron energies


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(0)
    model = TransformersACE(**SIZE)
    torch.save({"config": {"architecture_version": 2, "atomic_energies": TABLE, **SIZE}, "model_state_dict": model.state_dict()},
               tmp_path / "model.pt")
    return tmp_path / "model.pt"


def _salt(numbers=(11, 17, 11, 17)):
    return Atoms(numbers, [[0, 0, 0], [2.7, 0, 0], [2.7, 2.7, 0], [0, 2.7, 0]], cell=[9, 9, 9], pbc=True)


@pytest.mark.parametrize("stranger, symbol", [(12, "Mg"), (92, "U")])    # inside the range of the table, and beyond it
def test_the_calculator_refuses_a_stranger(checkpoint, stranger, symbol):
    calc = TransformersACECalculator(str(checkpoint), device="cpu")
    atoms = _salt()
    atoms.calc = calc
    atoms.get_potential_energy()
    atoms = _salt((11, 17, stranger, 17))
    atoms.calc = calc
    with pytest.raises(ValueError, match=f"{symbol}.*Na, Cl"):
        atoms.get_potential_energy()


def test_the_batched_evaluator_refuses_only_the_structure_with_the_stranger(checkpoint):
    from trace_data.relax import ModelEvaluator

    calc = TransformersACECalculator(str(checkpoint), device="cpu")
    results = ModelEvaluator(calc, neighbor_backend="ase")([_salt(), _salt((11, 17, 12, 17)), _salt((17, 17, 11, 11))])
    assert isinstance(results[1], ValueError) and "Mg" in str(results[1])
    assert all(np.isfinite(results[k][0]) for k in (0, 2))


def test_the_exports_refuse_a_stranger(checkpoint, tmp_path):
    from transformers_ace.aot_deploy import compile_lammps_aot_model
    from transformers_ace.deploy import export_lammps_model

    with pytest.raises(ValueError, match="Mg.*Na, Cl"):
        export_lammps_model(checkpoint, tmp_path / "x.ts", ["Na", "Mg"])
    with pytest.raises(ValueError, match="Mg.*Na, Cl"):
        compile_lammps_aot_model(checkpoint, tmp_path / "x.pt2", ["Na", "Mg"], max_atoms=8, max_edges=64, device="cpu")
    export_lammps_model(checkpoint, tmp_path / "x.ts", ["Cl", "Na"])


def test_the_total_energy_keeps_its_digits(checkpoint):
    """The references are added in double precision: the model's own small energy is not lost in a total of 1e5 eV, where
    single precision resolves 0.008 eV."""
    from trace_data.relax import ModelEvaluator

    calc, atoms = TransformersACECalculator(str(checkpoint), device="cpu"), _salt()
    atoms.calc = calc
    reference = 2 * TABLE[11] + 2 * TABLE[17]
    seen = []
    calc.model.register_forward_hook(lambda module, inputs, output: seen.append(float(output[0])))
    energy = atoms.get_potential_energy()
    assert abs(seen[0]) > 1e-3 and abs(energy - reference - seen[0]) < 1e-9
    batched = ModelEvaluator(calc, neighbor_backend="ase")([atoms])[0][0]
    assert abs(batched - energy) < 1e-6 * (1 + abs(seen[0]))
