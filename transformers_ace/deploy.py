"""Export Transformers-ACE checkpoints for native LAMMPS/LibTorch inference."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
from ase import Atoms
from ase.data import atomic_numbers
from ase.io import read
from ase.neighborlist import neighbor_list

from transformers_ace import TransformersACECalculator


def refuse_electrostatics(model: nn.Module, what: str) -> None:
    """Refuse to export a model that has trace_electrostatics attached.

    The deploy wrappers rebuild the energy from the local TRACE layers only
    (``emb``, ``ace``, ``layers``, ``readout``), so exporting such a model would
    silently drop the long-range electrostatic energy together with its forces
    and virial -- a different potential from the one that was trained.
    """
    if getattr(model, "electrostatics", None) is not None:
        raise NotImplementedError(
            f"{what}: this model has trace_electrostatics attached "
            "(model.electrostatics). The LAMMPS TorchScript/AOT export rebuilds the "
            "energy from the local TRACE layers only, so the electrostatic energy, "
            "forces and virial would be silently dropped, and exporting the "
            "electrostatic solve is not supported. Evaluate this checkpoint with the "
            "ASE calculator (transformers_ace.TransformersACECalculator) instead."
        )


class LAMMPSEnergyModel(nn.Module):
    """Energy-only deploy wrapper for native LAMMPS pair styles.

    The wrapped graph returns one scalar energy. LAMMPS/LibTorch differentiates
    that energy with respect to positions and a symmetric strain tensor to
    obtain conservative forces and virial.
    """

    def __init__(
        self,
        model: nn.Module,
        atomic_energy_tensor: torch.Tensor | None = None,
        energy_shift_per_atom: float = 0.0,
        local_rows: int | None = None,
    ) -> None:
        super().__init__()
        refuse_electrostatics(model, "LAMMPSEnergyModel")
        self.architecture_version = int(getattr(model, "architecture_version", 0))
        if self.architecture_version not in (2, 3, 4, 5):
            raise ValueError("LAMMPSEnergyModel supports TRACE architecture_version 2, 3, 4 or 5")
        # v5 is v2 with another attention block and another way to sum the density, behind the same calls
        self.v2_layout = self.architecture_version in (2, 5)
        # T6 (inference speed, 2026-11-19): node work on rows 0..local_rows only. LAMMPS puts local atoms first;
        # row local_rows is a sink for every edge whose receiver lies at or beyond it (the padding edges, as long as
        # nlocal <= local_rows, which the pair style enforces). Exact for the energy, forces and virial.
        if local_rows is not None:
            if getattr(model, "v5_options", {}).get("transformer_passes"):
                raise ValueError("local_rows forms the density once and then the products; transformer_passes needs the bonds again")
            if not self.v2_layout or not hasattr(model.ace, "_node_output"):
                raise ValueError("local_rows needs the architecture v2 descriptor (ACEV2Descriptor._node_output)")
            if int(local_rows) < 1:
                raise ValueError("local_rows must be positive")
        self.local_rows = None if local_rows is None else int(local_rows)
        # Tier 4.5 (2026-11-19): "edge" applies the deformation once, to the edge vector, as a broadcast multiply-sum
        # (exact by linearity; its strain derivative is one reduction over edges). "legacy": pos F, cell F, shift (cell F)
        # as matrix products, whose derivative ran as three skinny [3, K] @ [K, 3] GEMMs far below bandwidth.
        self.strain_form = "edge"
        self.hidden_dim = int(model.hidden_dim)
        self.emb = model.emb
        self.ace = model.ace
        self.layers = model.layers
        self.readout = model.readout
        self.energy_shift_per_atom = float(energy_shift_per_atom)
        if atomic_energy_tensor is None:
            self.register_buffer("atomic_energy_tensor", torch.empty(0))
        else:
            # float64 (benchmark step 1, 2026-11-21): reference energies of 1e2-1e4 eV per atom lose up to 5e-4 eV each
            # in float32; they enter the float64 total below.
            self.register_buffer("atomic_energy_tensor", atomic_energy_tensor.detach().double())

    def forward(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        cell: torch.Tensor,
        edge_index: torch.Tensor,
        edge_shift: torch.Tensor,
        strain: torch.Tensor,
        local_mask: torch.Tensor,
    ) -> torch.Tensor:
        epsilon = torch.zeros((3, 3), dtype=pos.dtype, device=pos.device)
        epsilon[0, 0] = strain[0]
        epsilon[1, 1] = strain[1]
        epsilon[2, 2] = strain[2]
        epsilon[0, 1] = strain[3]
        epsilon[1, 0] = strain[3]
        epsilon[0, 2] = strain[4]
        epsilon[2, 0] = strain[4]
        epsilon[1, 2] = strain[5]
        epsilon[2, 1] = strain[5]

        deformation = torch.eye(3, dtype=pos.dtype, device=pos.device) + epsilon
        if getattr(self, "strain_form", "legacy") == "edge":
            shift = edge_shift.to(dtype=pos.dtype)
            periodic = (shift[:, :, None] * cell[None, :, :]).sum(1)
            raw = pos[edge_index[0]] - pos[edge_index[1]] + periodic
            edge_vec = (raw[:, :, None] * deformation[None, :, :]).sum(1)
        else:
            pos_deformed = pos @ deformation
            cell_deformed = cell @ deformation
            edge_vec = (
                pos_deformed[edge_index[0]]
                - pos_deformed[edge_index[1]]
                + edge_shift.to(dtype=pos.dtype) @ cell_deformed
            )
        edge_len = torch.norm(edge_vec, dim=1)

        if self.v2_layout and self.local_rows is not None:
            rows = self.local_rows + 1
            receiver = edge_index[1].clamp_max(self.local_rows)
            node_attrs = self.emb(z)
            # Tier 4.12 (2026-11-20): row local_rows is the sink (padding edges, receivers beyond it); its energy is
            # masked, so fused edge kernels may skip its edges exactly. Set for this call only.
            object.__setattr__(self.ace, "_skip_row", self.local_rows)
            try:
                density, edge_features, cutoff = self.ace._density(
                    node_attrs, torch.stack((edge_index[0], receiver)), edge_vec, edge_len
                )
                h = self.ace._node_output(node_attrs[:rows], density[:rows])
                for layer in self.layers:
                    h = layer(h, edge_features, receiver, edge_len, cutoff, temperature_scale=1.0)
            finally:
                object.__setattr__(self.ace, "_skip_row", -1)
            atomic_energy = self.readout(h[:, : self.hidden_dim]).view(-1)
            z = z[:rows]
            local_mask = local_mask[:rows]
        elif self.v2_layout:
            h, edge_features, cutoff = self.ace(
                self.emb(z),
                edge_index,
                edge_vec,
                edge_len,
                return_edge_features=True,
            )
            receiver = edge_index[1]
            for layer in self.layers:
                h = layer(
                    h,
                    edge_features,
                    receiver,
                    edge_len,
                    cutoff,
                    temperature_scale=1.0,
                )
            atomic_energy = self.readout(h[:, : self.hidden_dim]).view(-1)
        else:
            h, tokens, receiver, token_length, token_cutoff, token_kind = self.ace(
                self.emb(z), edge_index, edge_vec, edge_len
            )
            for layer in self.layers:
                h = layer(
                    h,
                    tokens,
                    receiver,
                    token_length,
                    token_cutoff,
                    token_kind,
                    temperature_scale=1.0,
                )
            atomic_energy = self.readout(h).view(-1)
        # The total is accumulated in float64 (benchmark step 1, 2026-11-21; tests/test_deploy_energy_precision.py):
        # a float32 sum of N per-atom energies plus reference energies errs by ~ulp(|E|) per addition (0.03 eV at
        # 3.3e5 eV) and depends on the summation order. In float64 the total carries only the per-atom float32 errors.
        # Forces and virial stay in the model's dtype (the derivative of the cast is the identity).
        mask = local_mask.to(dtype=torch.float64)
        energy = torch.sum(atomic_energy.to(torch.float64) * mask)

        if self.atomic_energy_tensor.numel() > 0:
            baseline = self.atomic_energy_tensor[z].to(dtype=torch.float64)
            energy = energy + torch.sum(baseline * mask)
        else:
            energy = energy + self.energy_shift_per_atom * torch.sum(mask)
        return energy.reshape(())


class LAMMPSAOTForceModel(nn.Module):
    """Statically exportable TRACE energy, force, and virial program.

    The force and virial are evaluated as derivatives of the same scalar energy
    as the reference LAMMPS wrapper.  ``torch.func.grad`` is intentionally used
    here instead of imperative ``autograd.grad`` so AOTInductor can capture the
    derivative program ahead of time.  A Kokkos CUDA pair style can therefore
    invoke one compiled program on device-resident buffers without constructing
    a dynamic autograd graph at every MD step.
    """

    def __init__(self, energy_model: LAMMPSEnergyModel) -> None:
        super().__init__()
        self.energy_model = energy_model

    def forward(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        cell: torch.Tensor,
        edge_index: torch.Tensor,
        edge_shift: torch.Tensor,
        strain: torch.Tensor,
        local_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        def energy_from_pos_and_strain(
            positions: torch.Tensor,
            strain_parameters: torch.Tensor,
        ) -> torch.Tensor:
            return self.energy_model(
                z,
                positions,
                cell,
                edge_index,
                edge_shift,
                strain_parameters,
                local_mask,
            )

        if any(getattr(m, "uses_triton", False) for m in self.energy_model.modules()):
            # Tiers 4.3a / 4.4a: custom Triton kernels with a registered backward are rejected by torch.func transforms
            # (measured 2026-11-19), so take the gradient with torch.autograd.grad; still one forward.
            p = pos.detach().requires_grad_(True)
            s = strain.detach().requires_grad_(True)
            with torch.enable_grad():
                energy = energy_from_pos_and_strain(p, s)
                grad_pos, grad_strain = torch.autograd.grad(energy, (p, s))
            energy = energy.detach()
        else:
            # One forward: grad_and_value returns the energy together with its gradients. Evaluating the energy
            # separately and then calling torch.func.grad ran the whole model forward twice (inference-speed T1,
            # 2026-11-19; tests/test_aot_single_forward.py).
            (grad_pos, grad_strain), energy = torch.func.grad_and_value(
                energy_from_pos_and_strain,
                argnums=(0, 1),
            )(pos, strain)
        virial = torch.stack(
            (
                -grad_strain[0],
                -grad_strain[1],
                -grad_strain[2],
                -0.5 * grad_strain[3],
                -0.5 * grad_strain[4],
                -0.5 * grad_strain[5],
            )
        )
        return energy, -grad_pos, virial


def _synthetic_atoms(type_map: Sequence[str], cutoff: float) -> Atoms:
    numbers = [atomic_numbers[symbol] for symbol in type_map]
    spacing = min(max(0.35 * cutoff, 1.5), 3.0)
    positions = [[idx * spacing, 0.2 * (idx % 2), 0.15 * (idx % 3)] for idx in range(len(numbers))]
    cell_length = max(cutoff * 3.0, spacing * (len(numbers) + 2))
    return Atoms(numbers=numbers, positions=positions, cell=[cell_length] * 3, pbc=True)


def _example_tensors(atoms: Atoms, cutoff: float):
    atoms = atoms.copy()
    atoms.pbc = True
    i, j, shifts = neighbor_list("ijS", atoms, cutoff)
    if len(i) == 0:
        raise ValueError("Export example contains no neighbor edges; use a denser example structure")

    z = torch.tensor(atoms.numbers, dtype=torch.long)
    pos = torch.tensor(atoms.positions, dtype=torch.float32)
    cell = torch.tensor(atoms.cell.array, dtype=torch.float32)
    edge_index = torch.stack(
        [torch.tensor(j, dtype=torch.long), torch.tensor(i, dtype=torch.long)],
        dim=0,
    )
    edge_shift = torch.tensor(shifts, dtype=torch.float32)
    strain = torch.zeros(6, dtype=torch.float32)
    local_mask = torch.ones(len(atoms), dtype=torch.float32)
    return z, pos, cell, edge_index, edge_shift, strain, local_mask


def _metadata_text(type_map: Sequence[str], atomic_numbers_for_types: Sequence[int], cutoff: float) -> str:
    return "\n".join(
        [
            "format=transformers_ace_lammps_v1",
            "units=metal",
            f"r_max={float(cutoff):.12g}",
            "type_symbols=" + " ".join(type_map),
            "type_atomic_numbers=" + " ".join(str(int(z)) for z in atomic_numbers_for_types),
            "energy_output=scalar_eV",
            "force_convention=forces_from_negative_position_gradient",
            "virial_convention=minus_diagonal_strain_gradient_minus_half_shear_gradient",
            "",
        ]
    )


def export_lammps_model(
    checkpoint: Path,
    output: Path,
    type_map: Sequence[str],
    example_structure: Path | None = None,
    device: str = "cpu",
) -> None:
    calculator = TransformersACECalculator(model_path=str(checkpoint), device=device)
    model = calculator.model.eval()
    refuse_electrostatics(model, "export_lammps_model")
    calculator.check_elements([atomic_numbers[symbol] for symbol in type_map])
    if int(getattr(model, "architecture_version", 0)) not in (2, 3, 4, 5):
        raise ValueError("Native LAMMPS export supports architecture_version=2, 3, 4 or 5 checkpoints")
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    # The trace must run on the device the model will be deployed to.
    # LAMMPSEnergyModel builds its strain basis with
    #   torch.eye(3, dtype=pos.dtype, device=pos.device)
    # and torch.jit.trace evaluates `pos.device` once and bakes the result in as
    # a constant. Tracing on CPU therefore produces a module that always mixes a
    # CPU constant into `pos @ deformation`, and running it on CUDA fails with
    #   "Expected all tensors to be on the same device, but got mat2 is on cpu".
    # This previously forced model.cpu() and built CPU example inputs regardless
    # of `device`, so the flag was silently ignored and every exported artifact
    # was CPU-only.
    target = torch.device(device)
    atomic_energy_tensor = calculator.atomic_energy_tensor
    if atomic_energy_tensor is not None:
        atomic_energy_tensor = atomic_energy_tensor.detach().to(target)

    deploy_model = LAMMPSEnergyModel(
        model.to(target),
        atomic_energy_tensor=atomic_energy_tensor,
        energy_shift_per_atom=calculator.energy_shift_per_atom,
    ).eval()

    if example_structure is None:
        atoms = _synthetic_atoms(type_map, calculator.r_max)
    else:
        atoms = read(example_structure.expanduser())
    example_inputs = tuple(
        tensor.to(target) for tensor in _example_tensors(atoms, calculator.r_max)
    )

    traced = torch.jit.trace(deploy_model, example_inputs, check_trace=False)
    metadata = _metadata_text(
        type_map=type_map,
        atomic_numbers_for_types=[atomic_numbers[symbol] for symbol in type_map],
        cutoff=calculator.r_max,
    )
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(traced, str(output), _extra_files={"metadata.txt": metadata})
    _verify_traced_model(output, deploy_model, example_inputs, target)
    print(f"Wrote LAMMPS TorchScript model: {output}")
    print(metadata, end="")


def _verify_traced_model(output, eager, example_inputs, target) -> None:
    """Reload the saved module on the target device and compare against eager.

    ``check_trace=False`` disables the only check torch performs, and the test
    suite runs on CPU, so nothing else exercises the saved artifact on the
    device it will be deployed to. That combination let a module ship whose
    strain basis was a baked CPU constant: it loaded cleanly and then aborted on
    the first CUDA step with "mat2 is on cpu". Reloading here closes the gap,
    and does so on the device that actually matters.
    """
    reloaded = torch.jit.load(str(output), map_location=target).eval()
    with torch.no_grad():
        expected = eager(*example_inputs)
        produced = reloaded(*example_inputs)
    if isinstance(expected, torch.Tensor):
        expected, produced = (expected,), (produced,)
    deviation = max(
        float((p - e).abs().max()) for p, e in zip(produced, expected)
    )
    # float32 kernels may reassociate between eager and the traced module, so
    # this is a round-off bound, not an equality test.
    print(f"  verify traced module: max |delta| = {deviation:.3e}  "
          f"[{'ok' if deviation <= 1e-3 else 'FAILED'}] on {target}")
    if deviation > 1e-3:
        raise RuntimeError(
            f"Traced TorchScript module does not reproduce the eager model on "
            f"{target}: max |delta| = {deviation:.3e}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Training checkpoint, e.g. model.pt")
    parser.add_argument("--output", required=True, type=Path, help="Output .transformers_ace.pt file")
    parser.add_argument("--type-map", nargs="+", required=True, help="Model type symbols, e.g. Cs Pb I")
    parser.add_argument("--example-structure", type=Path, default=None, help="Optional ASE-readable trace example")
    parser.add_argument("--device", default="cpu", help="Device used while exporting")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_lammps_model(
        checkpoint=args.checkpoint.expanduser().resolve(),
        output=args.output,
        type_map=args.type_map,
        example_structure=args.example_structure,
        device=args.device,
    )


if __name__ == "__main__":
    main()
