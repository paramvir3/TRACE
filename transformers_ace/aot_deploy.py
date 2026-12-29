"""Compile a fixed-capacity TRACE v3/v4 energy/force/virial program for AOTI."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import torch
from ase.data import atomic_numbers
from ase.io import read

from transformers_ace.aot import (
    compile_aot_force_program,
    load_aot_force_program,
    make_aot_compatible,
    pad_lammps_inputs,
)
from transformers_ace import TransformersACECalculator
from transformers_ace.deploy import (
    LAMMPSEnergyModel,
    LAMMPSAOTForceModel,
    _example_tensors,
    _synthetic_atoms,
    refuse_electrostatics,
)


def _metadata(
    type_map: Sequence[str],
    r_max: float,
    max_atoms: int,
    max_edges: int,
    architecture_version: int,
) -> str:
    return "\n".join(
        (
            "format=transformers_ace_aoti_v1",
            "units=metal",
            f"architecture=trace_v{int(architecture_version)}",
            f"r_max={float(r_max):.12g}",
            f"max_atoms={int(max_atoms)}",
            f"max_edges={int(max_edges)}",
            "outputs=energy_eV forces_eV_per_angstrom virial_eV",
            "force_convention=negative_position_gradient",
            "virial_convention=minus_diagonal_strain_gradient_minus_half_shear_gradient",
            "type_symbols=" + " ".join(type_map),
            "type_atomic_numbers=" + " ".join(str(atomic_numbers[symbol]) for symbol in type_map),
            "",
        )
    )


def default_rewrites(type_map: Sequence[str], architecture_version: int, species_fold: bool = True,
                     fold_attention: bool = True) -> dict:
    """The exact rewrites every export applies by default (make_aot_compatible keywords).

    - species fold of the density's radial weights (T2, 2026-11-19), for the v2 descriptor and v5's; a type map may
      repeat an element (two LAMMPS types of one element), the fold is over distinct species;
    - key fold and values after aggregation in the attention (T3, 2026-11-19);
    - the descriptor's radial basis shared with the attention blocks only where it is the same ("auto", 2026-11-27:
      sharing it unconditionally refused models whose bases differ, e.g. radial_trainable).
    """
    species = [atomic_numbers[symbol] for symbol in type_map] if species_fold and architecture_version in (2, 5) else None
    share = "auto" if species is not None and fold_attention else False
    return dict(species=species, fold_attention=fold_attention, share_radial_basis=share)


def compile_lammps_aot_model(
    checkpoint: Path,
    output: Path,
    type_map: Sequence[str],
    max_atoms: int,
    max_edges: int,
    example_structure: Path | None = None,
    device: str = "cuda",
    max_autotune: bool = False,
    species_fold: bool = True,
    fold_attention: bool = True,
    max_local: int | None = None,
    spline_knots: int | None = None,
    dense_node_maps: bool = False,
    fuse_edges: bool = False,
    fused_node_kernels: bool = False,
    tf32x3: bool = False,
    generated_cg: bool = False,
    csr_edges: bool = False,
    fused_node_chain: bool = False,
    fused_attention: bool = False,
    symmetric_cg: bool = False,
    merged_value_out: bool = False,
    cg_strategy: str = "x",
    fused_softmax: bool = False,
) -> Path:
    """Create an architecture-specific AOTI shared library on the target GPU host."""
    # AOT kernels are architecture- and toolkit-specific, so a production
    # artifact must be compiled on the GPU host that will run it. A CPU export
    # is still permitted: it exercises the identical trace/compile/package/verify
    # path and is how the pipeline is validated without occupying a GPU.
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; compile this artifact on the H100/B100 target host")
    if not device.startswith("cuda"):
        print(
            f"Note: compiling for '{device}'. The resulting package runs on "
            f"'{device}' only -- re-export on the GPU host for production MD."
        )

    calculator = TransformersACECalculator(model_path=str(checkpoint), device=device)
    # Before make_aot_compatible touches the model: its rewrites would otherwise
    # reach the electrostatic heads first and fail on something unrelated.
    refuse_electrostatics(calculator.model, "compile_lammps_aot_model")
    calculator.check_elements([atomic_numbers[symbol] for symbol in type_map])
    # LAMMPSEnergyModel supports v2 to v5; v2 is the production architecture
    # of the manuscript, so it must be exportable. The AOT-compatible rewrites in
    # make_aot_compatible cover every module v2 uses (o3.Linear,
    # FullyConnectedTensorProduct, Norm, SphericalHarmonics).
    architecture_version = int(getattr(calculator.model, "architecture_version", 0))
    if architecture_version not in (2, 3, 4, 5):
        raise ValueError("AOT LAMMPS deployment supports TRACE architecture_version 2, 3, 4 or 5")
    if calculator.model.l_max > 3:
        raise ValueError("AOT LAMMPS deployment currently supports l_max <= 3")

    source_model = calculator.model.eval()
    export_model = make_aot_compatible(
        source_model, **default_rewrites(type_map, architecture_version, species_fold, fold_attention),
        # Tier 3 (2026-11-19): per-species cubic splines of the per-edge radial functions. Approximation; opt-in.
        spline_knots=spline_knots,
        # Tier 4.1 (2026-11-19): per-atom equivariant maps as dense matrix products (exact up to summation order).
        dense_node_maps=dense_node_maps,
        # Tier 4.3a (2026-11-19): fused Triton edge-feature sums (needs --spline-knots).
        fuse_edges=fuse_edges,
        # Tier 4.4a (2026-11-19): fused Clebsch-Gordan kernels (needs --dense-node-maps); --tf32x3: compensated TF32.
        fused_node_kernels=fused_node_kernels,
        tf32x3=tf32x3,
        # Tier 4.4b (2026-11-19): generated, factorised Clebsch-Gordan kernels (needs --dense-node-maps).
        generated_cg=generated_cg,
        # Tier 4.8 (2026-11-19): receiver-major edge sums (needs --fuse-edges; the pair style checks the edge order).
        csr_edges=csr_edges,
        # Option 1 (2026-11-20): the ACE node chain with one stacked order-mix product (needs --dense-node-maps).
        fused_node_chain=fused_node_chain,
        # Option 2 (2026-11-20): attention logits from one fused kernel (needs --fuse-edges).
        fused_attention=fused_attention,
        # Tier 5.1 (2026-11-24): the first contraction B(A, A) with its mirror paths merged (exact; needs --generated-cg).
        symmetric_cg=symmetric_cg,
        # Tier 5.7 (2026-11-24): attention value maps, output map and layer scale as one matrix (exact).
        merged_value_out=merged_value_out,
        # Tier 5.2 (2026-11-24): per-path evaluation order of the generated CG kernels (exact; with --generated-cg).
        cg_strategy=cg_strategy,
        # Tier 6 G-2 (2026-11-24): the attention's cutoff softmax as fused kernels (exact; with fold_attention).
        fused_softmax=fused_softmax,
    ).to(device).eval()
    atomic_energy_tensor = calculator.atomic_energy_tensor
    if atomic_energy_tensor is not None:
        atomic_energy_tensor = atomic_energy_tensor.detach().to(device)
    energy_model = LAMMPSEnergyModel(
        export_model,
        atomic_energy_tensor=atomic_energy_tensor,
        energy_shift_per_atom=calculator.energy_shift_per_atom,
        local_rows=max_local,
    ).to(device).eval()
    program = LAMMPSAOTForceModel(energy_model).to(device).eval()

    atoms = (
        read(example_structure.expanduser())
        if example_structure is not None
        else _synthetic_atoms(type_map, calculator.r_max)
    )
    inputs = tuple(tensor.to(device) for tensor in _example_tensors(atoms, calculator.r_max))
    padded_inputs = pad_lammps_inputs(
        inputs,
        max_atoms=max_atoms,
        max_edges=max_edges,
        r_max=calculator.r_max,
    )
    if max_local is not None and bool(padded_inputs[-1][max_local:].any()):
        raise ValueError(f"the export example has more than --max-local {max_local} local atoms")
    # The eager reference, the make_fx trace and the Inductor compile each hold
    # activations proportional to max_edges. Holding all three at once is what
    # makes export peak far above inference: a 4.2M-edge program needs ~32 GiB
    # to run but OOMed at 76 GiB to export. Keep only the small outputs on the
    # host between phases and hand the allocator its blocks back.
    reference = tuple(tensor.detach().to("cpu") for tensor in program(*padded_inputs))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    output = compile_aot_force_program(
        program, padded_inputs, output, max_autotune=max_autotune
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _verify_package(output, padded_inputs, reference, device)
    output.with_suffix(output.suffix + ".metadata.txt").write_text(
        _metadata(type_map, calculator.r_max, max_atoms, max_edges, architecture_version)
        + (f"max_local={int(max_local)}\n" if max_local is not None else "")
        + (f"spline_knots={int(spline_knots)}\n" if spline_knots is not None else "")
        + ("sorted_receivers=1\n" if csr_edges else "")
    )
    return output


# float32 AOT kernels reassociate reductions relative to eager, so agreement is
# to round-off rather than bitwise. The thresholds below are ~3 orders of
# magnitude tighter than any physically meaningful error and still hold with
# margin in practice (observed: 1.1e-6 eV, 3.4e-7 eV/A, 2.7e-6 eV).
_VERIFY_TOLERANCES = (("energy", "eV", 1e-3), ("forces", "eV/A", 1e-4), ("virial", "eV", 1e-3))


def _verify_package(package, inputs, reference, device) -> None:
    """Run the exported package through the C++ loader LAMMPS will use.

    Exporting a silently wrong program is the failure mode that costs the most
    downstream, because the pair style has no way to detect it. Checking here
    means a package that reaches LAMMPS has already reproduced eager physics.
    """
    device_index = torch.device(device).index or 0 if torch.device(device).type == "cuda" else -1
    produced = load_aot_force_program(package, device_index=device_index)(*inputs)
    failures = []
    for value, expected, (name, unit, tolerance) in zip(produced, reference, _VERIFY_TOLERANCES):
        # `reference` is held on the host so it does not occupy the device
        # across the compile; compare there.
        deviation = float((value.detach().to("cpu") - expected).abs().max())
        status = "ok" if deviation <= tolerance else "FAILED"
        print(f"  verify {name:<7} max |delta| = {deviation:.3e} {unit}   [{status}]")
        if deviation > tolerance:
            failures.append(f"{name}: {deviation:.3e} {unit} > {tolerance:.0e}")
    if failures:
        raise RuntimeError(
            "Exported AOTI package does not reproduce the eager program: "
            + "; ".join(failures)
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output AOTI package, e.g. trace_h100.pt2")
    parser.add_argument("--type-map", nargs="+", required=True)
    parser.add_argument("--max-atoms", type=int, required=True, help="Maximum local-plus-ghost atoms per MPI rank")
    parser.add_argument("--max-edges", type=int, required=True, help="Maximum directed local edges per MPI rank")
    parser.add_argument("--example-structure", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fused-node-kernels", action="store_true",
                        help="Fused Triton Clebsch-Gordan products (needs --dense-node-maps).")
    parser.add_argument("--fused-attention", action="store_true",
                        help="Attention logits from one fused Triton kernel (needs --fuse-edges).")
    parser.add_argument("--fused-node-chain", action="store_true",
                        help="ACE node chain with one stacked order-mix product (exact; needs --dense-node-maps).")
    parser.add_argument("--csr-edges", action="store_true",
                        help="Receiver-major fused edge sums without atomics (needs --fuse-edges; edges sorted by receiver).")
    parser.add_argument("--fused-softmax", action="store_true",
                        help="The attention's cutoff softmax as fused Triton kernels with a hand-written backward (exact).")
    parser.add_argument("--cg-strategy", default="x", choices=("x", "auto"),
                        help="Order of the generated CG kernels' paths: x (Tier 4.4b) or auto (cheapest per path; exact).")
    parser.add_argument("--merged-value-out", action="store_true",
                        help="Attention value maps, output map and layer scale as one export-time matrix (exact; needs --dense-node-maps).")
    parser.add_argument("--symmetric-cg", action="store_true",
                        help="First ACE contraction B(A, A) with mirror paths merged (exact; with --generated-cg).")
    parser.add_argument("--generated-cg", action="store_true",
                        help="Generated, factorised Triton Clebsch-Gordan kernels: only the non-zero CG entries (needs --dense-node-maps).")
    parser.add_argument("--tf32x3", action="store_true",
                        help="Fused kernels multiply on tensor cores in compensated TF32 (3xTF32) instead of IEEE fp32.")
    parser.add_argument("--fuse-edges", action="store_true",
                        help="Fused Triton edge-feature sums for the density and the attention aggregation (needs --spline-knots).")
    parser.add_argument("--dense-node-maps", action="store_true",
                        help="Per-atom equivariant maps as dense matrix products (exact up to summation order).")
    parser.add_argument("--spline-knots", type=int, default=None,
                        help="Tabulate the per-edge radial functions as per-species cubic splines with this many knots (approximation; 1024 or more).")
    parser.add_argument("--max-local", type=int, default=None,
                        help="Node work on the first MAX_LOCAL rows only (local atoms; exact). The pair style refuses more local atoms per rank.")
    parser.add_argument(
        "--max-autotune",
        action="store_true",
        help="Benchmark Triton variants during export. Slow, and has triggered a "
             "CUDA codegen assertion on the derivative graph; off by default.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = compile_lammps_aot_model(
        checkpoint=args.checkpoint.expanduser().resolve(),
        output=args.output,
        type_map=args.type_map,
        max_atoms=args.max_atoms,
        max_edges=args.max_edges,
        max_autotune=args.max_autotune,
        example_structure=args.example_structure,
        device=args.device,
        max_local=args.max_local,
        spline_knots=args.spline_knots,
        dense_node_maps=args.dense_node_maps,
        fuse_edges=args.fuse_edges,
        fused_node_kernels=args.fused_node_kernels,
        tf32x3=args.tf32x3,
        generated_cg=args.generated_cg,
        csr_edges=args.csr_edges,
        fused_node_chain=args.fused_node_chain,
        fused_attention=args.fused_attention,
        symmetric_cg=args.symmetric_cg,
        merged_value_out=args.merged_value_out,
        cg_strategy=args.cg_strategy,
        fused_softmax=args.fused_softmax,
    )
    print(f"Wrote TRACE AOTI force program: {output}")
    print(f"Wrote metadata: {output.with_suffix(output.suffix + '.metadata.txt')}")


if __name__ == "__main__":
    main()
