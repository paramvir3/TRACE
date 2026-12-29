"""Export-safe tensor algebra for compiling TRACE v3 with AOTInductor.

The training model uses e3nn modules, whose generated TorchScript helpers are
excellent for eager execution but are not consistently compatible with
``torch.export`` plus functional differentiation.  This module freezes the
same learned maps into ordinary PyTorch tensor operations.  It is used only for
deployment; training continues to use e3nn.
"""

from __future__ import annotations

import copy
import math
import os
from pathlib import Path

import torch
import torch.nn as nn
from e3nn import o3


def _irrep_blocks(irreps: o3.Irreps):
    return tuple((int(mul), int(irrep.l), int(irrep.dim)) for mul, irrep in irreps)


class ExportableLinear(nn.Module):
    """Exact e3nn ``o3.Linear`` evaluation without generated helper modules."""

    def __init__(self, source: o3.Linear) -> None:
        super().__init__()
        self.input_blocks = _irrep_blocks(source.irreps_in)
        self.output_blocks = _irrep_blocks(source.irreps_out)
        self.input_slices = tuple((part.start, part.stop) for part in source.irreps_in.slices())
        self.output_slices = tuple((part.start, part.stop) for part in source.irreps_out.slices())
        self.instructions = tuple(
            (
                int(instruction.i_in),
                int(instruction.i_out),
                float(instruction.path_weight),
                tuple(int(value) for value in instruction.path_shape),
            )
            for instruction in source.instructions
        )
        offsets = []
        offset = 0
        for instruction in source.instructions:
            width = math.prod(instruction.path_shape)
            offsets.append((offset, offset + width))
            offset += width
        self.weight_slices = tuple(offsets)
        self.register_buffer("weight", source.weight.detach().clone())
        self.register_buffer("bias", source.bias.detach().clone())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch = features.shape[0]
        outputs = [
            features.new_zeros((batch, multiplicity, irrep_dim))
            for multiplicity, _, irrep_dim in self.output_blocks
        ]
        for instruction_index, (input_index, output_index, path_weight, path_shape) in enumerate(
            self.instructions
        ):
            input_start, input_stop = self.input_slices[input_index]
            input_mul, _, input_dim = self.input_blocks[input_index]
            output_mul, _, output_dim = self.output_blocks[output_index]
            weight_start, weight_stop = self.weight_slices[instruction_index]
            value = features[:, input_start:input_stop].reshape(batch, input_mul, input_dim)
            weight = self.weight[weight_start:weight_stop].reshape(path_shape)
            update = torch.einsum("bui,uw->bwi", value, weight) * path_weight
            outputs[output_index] = outputs[output_index] + update.reshape(
                batch, output_mul, output_dim
            )
        return torch.cat([block.reshape(batch, -1) for block in outputs], dim=-1)


class ExportableFullyConnectedTensorProduct(nn.Module):
    """Exact frozen ``uvw`` e3nn tensor product using stored Wigner-3j maps."""

    def __init__(self, source: o3.FullyConnectedTensorProduct) -> None:
        super().__init__()
        unsupported = {instruction.connection_mode for instruction in source.instructions} - {"uvw"}
        if unsupported:
            raise ValueError(f"AOT TRACE supports only uvw tensor products, got {unsupported}")
        self.input1_blocks = _irrep_blocks(source.irreps_in1)
        self.input2_blocks = _irrep_blocks(source.irreps_in2)
        self.output_blocks = _irrep_blocks(source.irreps_out)
        self.input1_slices = tuple((part.start, part.stop) for part in source.irreps_in1.slices())
        self.input2_slices = tuple((part.start, part.stop) for part in source.irreps_in2.slices())
        self.instructions = tuple(
            (
                int(instruction.i_in1),
                int(instruction.i_in2),
                int(instruction.i_out),
                bool(instruction.has_weight),
                float(instruction.path_weight),
                tuple(int(value) for value in instruction.path_shape),
            )
            for instruction in source.instructions
        )
        offsets = []
        offset = 0
        for instruction_index, instruction in enumerate(source.instructions):
            width = math.prod(instruction.path_shape) if instruction.has_weight else 0
            offsets.append((offset, offset + width))
            offset += width
            l1 = source.irreps_in1[instruction.i_in1].ir.l
            l2 = source.irreps_in2[instruction.i_in2].ir.l
            l3 = source.irreps_out[instruction.i_out].ir.l
            self.register_buffer(
                f"wigner_{instruction_index}",
                o3.wigner_3j(l1, l2, l3, dtype=source.weight.dtype),
            )
        self.weight_slices = tuple(offsets)
        self.shared_weights = bool(source.shared_weights)
        self.internal_weights = bool(source.internal_weights)
        if self.internal_weights:
            self.register_buffer("weight", source.weight.detach().clone())

    def forward(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.internal_weights and weights is None:
            raise ValueError("External tensor-product weights are required")
        batch = first.shape[0]
        outputs = [
            first.new_zeros((batch, multiplicity, irrep_dim))
            for multiplicity, _, irrep_dim in self.output_blocks
        ]
        for instruction_index, (
            input1_index,
            input2_index,
            output_index,
            has_weight,
            path_weight,
            path_shape,
        ) in enumerate(self.instructions):
            input1_start, input1_stop = self.input1_slices[input1_index]
            input2_start, input2_stop = self.input2_slices[input2_index]
            input1_mul, _, input1_dim = self.input1_blocks[input1_index]
            input2_mul, _, input2_dim = self.input2_blocks[input2_index]
            output_mul, _, output_dim = self.output_blocks[output_index]
            first_block = first[:, input1_start:input1_stop].reshape(batch, input1_mul, input1_dim)
            second_block = second[:, input2_start:input2_stop].reshape(batch, input2_mul, input2_dim)
            wigner = getattr(self, f"wigner_{instruction_index}").to(dtype=first.dtype)
            if has_weight:
                start, stop = self.weight_slices[instruction_index]
                flat_weight = self.weight[start:stop] if self.internal_weights else weights[:, start:stop]
                if self.shared_weights:
                    coupling_weight = flat_weight.reshape(1, *path_shape)
                else:
                    coupling_weight = flat_weight.reshape(batch, *path_shape)
                update = torch.einsum(
                    "bui,bvj,ijk,buvw->bwk",
                    first_block,
                    second_block,
                    wigner,
                    coupling_weight,
                )
            else:
                update = torch.einsum("bui,bvj,ijk->buvk", first_block, second_block, wigner)
            outputs[output_index] = outputs[output_index] + (
                update * path_weight
            ).reshape(batch, output_mul, output_dim)
        return torch.cat([block.reshape(batch, -1) for block in outputs], dim=-1)


class DenseExportableLinear(nn.Module):
    """ExportableLinear as one dense matrix product (inference-speed Tier 4.1, 2026-11-19).

    The per-irrep-block weights are expanded at export into ``W[D_in, D_out]``:
    ``W[in_start + u * d + m, out_start + w * d + m] += path_weight * weight[u, w]`` for every instruction and every
    component m of the irrep; all other entries are exact zeros. Like ExportableLinear, no bias is applied.
    """

    def __init__(self, source: ExportableLinear) -> None:
        super().__init__()
        d_in = sum(mul * dim for mul, _, dim in source.input_blocks)
        d_out = sum(mul * dim for mul, _, dim in source.output_blocks)
        out_starts, start = [], 0
        for mul, _, dim in source.output_blocks:
            out_starts.append(start)
            start += mul * dim
        dense = torch.zeros((d_in, d_out), dtype=source.weight.dtype, device=source.weight.device)
        for index, (i_in, i_out, path_weight, path_shape) in enumerate(source.instructions):
            in_start, _ = source.input_slices[i_in]
            mul_in, _, dim = source.input_blocks[i_in]
            mul_out = source.output_blocks[i_out][0]
            w0, w1 = source.weight_slices[index]
            weight = source.weight[w0:w1].reshape(path_shape) * path_weight                                # [u, w]
            block = torch.kron(weight, torch.eye(dim, dtype=weight.dtype, device=weight.device))         # [u d, w d]
            dense[in_start:in_start + mul_in * dim, out_starts[i_out]:out_starts[i_out] + mul_out * dim] += block
        self.register_buffer("dense", dense.contiguous())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features @ self.dense.to(features.dtype)


class DenseExportableTensorProduct(nn.Module):
    """A shared-weight ExportableFullyConnectedTensorProduct as ``(a outer b) @ T`` (Tier 4.1, 2026-11-19).

    ``T[D1, D2, D3]`` is the sum over paths of ``path_weight * W[u, v, w] * C[i, j, k]`` placed at the paths' irrep
    slices; ``out[k] = sum_ij a[i] b[j] T[i, j, k]`` is then one ``[N, D1 * D2] @ [D1 * D2, D3]`` product. Exact up to
    summation order. Only for internal, shared weights (the ACE contractions); per-edge-weight products stay as they are.
    """

    def __init__(self, source: ExportableFullyConnectedTensorProduct) -> None:
        super().__init__()
        if not (source.internal_weights and source.shared_weights):
            raise ValueError("DenseExportableTensorProduct needs internal, shared weights")
        dims = [sum(mul * dim for mul, _, dim in blocks)
                for blocks in (source.input1_blocks, source.input2_blocks, source.output_blocks)]
        out_starts, start = [], 0
        for mul, _, dim in source.output_blocks:
            out_starts.append(start)
            start += mul * dim
        dtype, device = source.weight.dtype, source.weight.device
        table = torch.zeros(dims, dtype=dtype, device=device)
        for index, (i1, i2, io, has_weight, path_weight, path_shape) in enumerate(source.instructions):
            if not has_weight:
                raise ValueError("DenseExportableTensorProduct needs weighted paths")
            s1, _ = source.input1_slices[i1]
            s2, _ = source.input2_slices[i2]
            u, v, w = path_shape
            d1, d2, d3 = source.input1_blocks[i1][2], source.input2_blocks[i2][2], source.output_blocks[io][2]
            w0, w1 = source.weight_slices[index]
            weight = source.weight[w0:w1].reshape(u, v, w)
            wigner = getattr(source, f"wigner_{index}").to(dtype=dtype, device=device)
            block = path_weight * torch.einsum("uvw,ijk->uivjwk", weight, wigner).reshape(u * d1, v * d2, w * d3)
            table[s1:s1 + u * d1, s2:s2 + v * d2, out_starts[io]:out_starts[io] + w * d3] += block
        self.d1, self.d2 = dims[0], dims[1]
        # Stored transposed, [D3, D1 * D2]: the forward runs as (T^T outer^T)^T. cuBLAS picks a much slower kernel for
        # the tall-thin [N, D1 D2] @ [D1 D2, D3] above ~10k rows (RTX 5060 Ti: 2.47 vs 1.42 ms at 20,481 rows); the
        # backward [N, D3] @ [D3, D1 D2] is already the fast orientation. Same product, exact up to summation order.
        self.register_buffer("table_t", table.reshape(dims[0] * dims[1], dims[2]).t().contiguous())
        from transformers_ace.cg_codegen import codegen_spec

        self.codegen = codegen_spec(source)          # plain data for Tier 4.4b (the generated, factorised kernel)

    uses_triton = False
    generated = False
    self_product = False

    def mark_self_product(self) -> None:
        """Tier 5.1 (2026-11-24): this product is only ever called as B(A, A). The generated kernel then uses the
        merged spec (cg_codegen.merge_self_product: mirror paths folded, 11 -> 8 paths for 16x0e+8x1o+4x2e), and
        forward refuses two different tensors, the case where the merge would be wrong. Exact for equal inputs."""
        from transformers_ace.cg_codegen import merge_self_product

        if self.d1 != self.d2:
            raise ValueError("mark_self_product needs equal input dimensions")
        self.codegen = merge_self_product(self.codegen)
        self.self_product = True

    def use_generated_kernel(self, tf32x3: bool = False, strategy: str = "x") -> None:
        """Tier 4.4b: evaluate on CUDA with a generated, factorised Triton kernel (transformers_ace.cg_codegen):
        only the non-zero Clebsch-Gordan entries, then the learned channel maps on tensor cores. ~21k instead of
        216k multiply-adds per atom for the H100 model; never forms the outer product. ``strategy`` (Tier 5.2): the
        per-path evaluation order, 'x' (4.4b) or 'auto' (cheapest of x / za / zb per path; exact)."""
        from transformers_ace.cg_codegen import build

        if strategy != "x":
            self.codegen = {**self.codegen, "strategy": strategy}

        _, (wf, wa, wb), _ = build(self.codegen)
        device = self.table_t.device
        self.register_buffer("cg_wf", wf.to(device=device, dtype=self.table_t.dtype))
        self.register_buffer("cg_wa", wa.to(device=device, dtype=self.table_t.dtype))
        self.register_buffer("cg_wb", wb.to(device=device, dtype=self.table_t.dtype))
        self.tf32x3, self.uses_triton, self.generated = bool(tf32x3), True, True

    def use_fused_kernel(self, tf32x3: bool = False) -> None:
        """Tier 4.4a: evaluate on CUDA with the fused Triton kernel (transformers_ace.fused_cg_triton), which never
        forms the outer product. The table is stored zero-padded to powers of two, [D1, P2, P3]."""
        import triton

        d3 = self.table_t.shape[0]
        p2, p3 = triton.next_power_of_2(max(16, self.d2)), triton.next_power_of_2(max(16, d3))
        table = self.table_t.t().reshape(self.d1, self.d2, d3)
        padded = torch.zeros((self.d1, p2, p3), dtype=table.dtype, device=table.device)
        padded[:, : self.d2, :d3] = table
        self.register_buffer("table_padded", padded.contiguous())
        self.d3, self.tf32x3, self.uses_triton = d3, bool(tf32x3), True

    def forward(self, first: torch.Tensor, second: torch.Tensor, weights=None) -> torch.Tensor:
        if self.self_product and first is not second:
            raise ValueError("this product is marked as a self-product B(A, A); it was called with two different tensors")
        if self.generated and first.is_cuda:
            from transformers_ace.cg_codegen import op_for

            op = op_for(self.codegen)
            return op(first.contiguous(), second.contiguous(), self.cg_wf.to(first.dtype), self.cg_wa.to(first.dtype),
                      self.cg_wb.to(first.dtype), self.tf32x3)
        if self.uses_triton and first.is_cuda:
            from transformers_ace.fused_cg_triton import fused_cg

            return fused_cg(first.contiguous(), second.contiguous(), self.table_padded.to(first.dtype),
                            self.d2, self.d3, self.tf32x3)
        outer = (first.unsqueeze(-1) * second.unsqueeze(-2)).reshape(first.shape[0], self.d1 * self.d2)
        return (self.table_t.to(first.dtype) @ outer.t()).t()


class FusedNodeChain(nn.Module):
    """The ACE node chain with one order-mix product (option 1, step 1; 2026-11-20).

    ``ACEV2Descriptor._node_output`` computes ``center + sum_k X_k M_k`` with ``X_0 = D`` and
    ``X_{k+1} = CG_k(X_k, D)``, one ``[N, d_k] @ [d_k, D_out]`` product per body order. Here the dense order-mix
    matrices are stacked once, ``[M_0; M_1; ...]``, and the sum is one product of ``[X_0 | X_1 | ...]``. Its backward is
    one product too. Exact up to summation order. Needs dense_node_maps (DenseExportableLinear order-mix maps).
    """

    def __init__(self, ace: nn.Module) -> None:
        super().__init__()
        maps = list(ace.order_mix)
        if not all(isinstance(m, DenseExportableLinear) for m in maps):
            raise ValueError("fused_node_chain needs dense_node_maps")
        self.register_buffer("stacked", torch.cat([m.dense for m in maps], dim=0).contiguous())
        self.n_orders = len(maps)
        self.generated = False

    uses_triton = False

    def use_generated_kernel(self, contractions, tf32x3: bool = False) -> None:
        """Step 2 (2026-11-20): X = [D | C1 | ...] from one generated Triton kernel (transformers_ace.chain_codegen),
        with its backward in one kernel too. Needs the contractions' generated specs (generated_cg)."""
        from transformers_ace.chain_codegen import build_chain, chain_name, chain_spec

        self.chain_specs = chain_spec(contractions)
        self.chain_name = chain_name(self.chain_specs)       # computed once: forward must not touch the specs' tensors
        _, (wf, wa, wb), _ = build_chain(self.chain_specs)
        dtype, device = self.stacked.dtype, self.stacked.device
        self.register_buffer("chain_wf", wf.to(device=device, dtype=dtype))
        self.register_buffer("chain_wa", wa.to(device=device, dtype=dtype))
        self.register_buffer("chain_wb", wb.to(device=device, dtype=dtype))
        self.tf32x3, self.generated, self.uses_triton = bool(tf32x3), True, True

    def forward(self, ace: nn.Module, node_attrs: torch.Tensor, density: torch.Tensor) -> torch.Tensor:
        non_scalar_dim = ace.irreps_out_dim - ace.hidden_dim
        center = torch.cat((ace.center_proj(node_attrs),
                            node_attrs.new_zeros((node_attrs.shape[0], non_scalar_dim))), dim=-1)
        if self.generated and density.is_cuda:
            from transformers_ace.chain_codegen import op_for_chain

            op = op_for_chain(self.chain_name, self.chain_specs)
            stacked_input = op(density.contiguous(), self.chain_wf.to(density.dtype), self.chain_wa.to(density.dtype),
                               self.chain_wb.to(density.dtype), self.tf32x3)
        else:
            terms = [density]
            correlation = density
            for k in range(self.n_orders - 1):
                correlation = ace.contractions[k](correlation, density)
                terms.append(correlation)
            stacked_input = torch.cat(terms, dim=-1)
        if getattr(ace, "has_element_coefficients", False):      # v5, Eq. (13)
            stacked_input = stacked_input * torch.cat([ace.element_factors(k, node_attrs) for k in range(self.n_orders)], dim=-1)
        return center + stacked_input @ self.stacked.to(density.dtype)


class ExportableSquaredNorm(nn.Module):
    """Squared O(3)-invariant norm for a direct sum of non-scalar irreps."""

    def __init__(self, source: o3.Norm) -> None:
        super().__init__()
        self.blocks = _irrep_blocks(source.irreps_in)
        self.slices = tuple((part.start, part.stop) for part in source.irreps_in.slices())
        if not source.squared:
            raise ValueError("TRACE AOT export requires squared tensor norms")

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch = features.shape[0]
        if not self.blocks:
            return features.new_empty((batch, 0))
        values = []
        for (multiplicity, _, irrep_dim), (start, stop) in zip(self.blocks, self.slices):
            block = features[:, start:stop].reshape(batch, multiplicity, irrep_dim)
            values.append(block.square().sum(dim=-1))
        return torch.cat(values, dim=-1)


class ExportableSphericalHarmonics(nn.Module):
    """Real e3nn component-normalized spherical harmonics through l=3."""

    def __init__(self, source: o3.SphericalHarmonics) -> None:
        super().__init__()
        if not source.normalize or source.normalization != "component" or not source._is_range_lmax:
            raise ValueError("TRACE AOT export requires normalized component spherical harmonics")
        self.l_max = int(source._lmax)
        if self.l_max > 3:
            raise ValueError("TRACE AOT export currently supports l_max <= 3")

    def forward(self, vector: torch.Tensor) -> torch.Tensor:
        vector = torch.nn.functional.normalize(vector, dim=-1)
        x, y, z = vector.unbind(dim=-1)
        values = [torch.ones_like(x)]
        if self.l_max == 0:
            return torch.stack(values, dim=-1)
        root3 = math.sqrt(3.0)
        values.extend((root3 * x, root3 * y, root3 * z))
        if self.l_max == 1:
            return torch.stack(values, dim=-1)
        root15 = math.sqrt(15.0)
        y2 = y.square()
        x2z2 = x.square() + z.square()
        h20 = root15 * x * z
        h24 = 0.5 * root15 * (z.square() - x.square())
        values.extend((h20, root15 * x * y, math.sqrt(5.0) * (y2 - 0.5 * x2z2), root15 * y * z, h24))
        if self.l_max == 2:
            return torch.stack(values, dim=-1)
        values.extend(
            (
                math.sqrt(42.0) * (h20 * z + h24 * x) / 6.0,
                math.sqrt(7.0) * h20 * y,
                math.sqrt(168.0) * (4.0 * y2 - x2z2) * x / 8.0,
                math.sqrt(7.0) * y * (2.0 * y2 - 3.0 * x2z2) / 2.0,
                math.sqrt(168.0) * z * (4.0 * y2 - x2z2) / 8.0,
                math.sqrt(7.0) * h24 * y,
                math.sqrt(42.0) * (h24 * z - h20 * x) / 6.0,
            )
        )
        return torch.stack(values, dim=-1)


class SpeciesFoldedDensity(nn.Module):
    """Exact per-species fold of the ACE v2 density's radial weights (inference-speed T2, 2026-11-19).

    The unfolded density forms, per edge, ``W = L(h(r))`` with ``weight_numel`` entries (``L`` the radial net's last
    layer: linear, no bias) and contracts it with the sender's embedding ``x(z_j)``:
    ``f_l[w, m] = pw_l * sum_u x_u W_l[u, w] * (Y_l C_l)[m]``, where the first tensor-product input is scalar so the
    Wigner block ``C_l`` is ``(2l+1) x (2l+1)``. Because ``x`` takes one value per species, ``sum_u x_u W_l[u, w]``
    equals ``h(r) @ B_s`` with ``B_s[k, (l, w)] = sum_u x_u(s) M[k, (l, u, w)]`` and ``M`` the last layer's effective
    matrix. Only ``[E, n_species * n_out]`` is formed instead of ``[E, weight_numel]``.

    The sender's species is recovered by exact equality of its embedding row with the listed species' rows, so the
    fold is exact for every atom whose species is listed. A row matching no listed species (the padding atoms, which
    carry z = 1 and only edges beyond the cutoff) contributes zero. Atoms of an unlisted species would also contribute
    zero, so the list must be the deployment's full type map.
    """

    def __init__(self, ace: nn.Module, embedding: nn.Embedding, species) -> None:
        super().__init__()
        tp = ace.tp_density
        last = ace.radial_net[-1]
        if getattr(last, "act", None) is not None:
            raise ValueError("species fold needs a linear last radial layer")
        if len(tp.input1_blocks) != 1 or tp.input1_blocks[0][1] != 0 or tp.internal_weights or tp.shared_weights:
            raise ValueError("species fold needs a scalar first input and per-edge weights")
        # A type map may repeat an element (two LAMMPS types of one element); the fold is over distinct species,
        # first occurrence first (2026-11-27).
        species = list(dict.fromkeys(int(z) for z in species))
        if not species:
            raise ValueError("species fold needs a non-empty list of atomic numbers")
        dtype = last.weight.dtype
        x = embedding.weight.detach()[torch.tensor(species, device=embedding.weight.device)].to(dtype)   # [S, U]
        matrix = (last.weight.detach() / (last.h_in * last.var_in / last.var_out) ** 0.5).to(dtype)        # [K, P]
        n_hidden, n_u = matrix.shape[0], x.shape[1]
        blocks, out_width, path = [], 0, []
        for index, (_, i_in2, i_out, has_weight, path_weight, path_shape) in enumerate(tp.instructions):
            if not has_weight or path_shape[0] != n_u or path_shape[1] != 1:
                raise ValueError("species fold supports only weighted 0e x Y_l -> l paths with one Y_l copy")
            start, stop = tp.weight_slices[index]
            part = matrix[:, start:stop].reshape(n_hidden, n_u, path_shape[2])                            # [K, U, W]
            blocks.append(torch.einsum("su,kuw->skw", x, part))                                            # [S, K, W]
            path.append((i_in2, i_out, float(path_weight), out_width, out_width + path_shape[2]))
            out_width += path_shape[2]
            self.register_buffer(f"wigner_{index}", getattr(tp, f"wigner_{index}")[0].to(dtype))         # [2l+1, 2l+1]
        folded = torch.cat(blocks, dim=-1)                                                                 # [S, K, n_out]
        self.n_species, self.n_out = len(species), out_width
        self.register_buffer("species_rows", embedding.weight.detach()[torch.tensor(species, device=embedding.weight.device)].clone())
        self.register_buffer("folded", folded.permute(1, 0, 2).reshape(n_hidden, len(species) * out_width).contiguous())
        self.paths = tuple(path)
        self.input2_slices = tp.input2_slices
        self.output_blocks = tp.output_blocks
        self.hidden = nn.Sequential(*list(ace.radial_net)[:-1])

    def forward(self, node_attrs, sender, radial, harmonics):
        match = (node_attrs.unsqueeze(1) == self.species_rows.unsqueeze(0)).all(dim=-1).to(radial.dtype)  # [N, S]
        h = self.hidden(radial)                                                                           # [E, K]
        per_species = (h @ self.folded.to(h.dtype)).reshape(-1, self.n_species, self.n_out)               # [E, S, n_out]
        g = (match[sender].unsqueeze(-1) * per_species).sum(dim=1)                                         # [E, n_out]
        return self.assemble(g, harmonics)

    def species_index(self, node_attrs: torch.Tensor) -> torch.Tensor:
        """Per row: the index of its listed species, or n_species for rows that match none (padding)."""
        match = (node_attrs.unsqueeze(1) == self.species_rows.unsqueeze(0)).all(dim=-1)                 # [N, S]
        return torch.where(match.any(dim=-1), match.to(torch.int64).argmax(dim=-1),
                           torch.full_like(match[:, 0], self.n_species, dtype=torch.int64))

    def assemble(self, g: torch.Tensor, harmonics: torch.Tensor) -> torch.Tensor:
        """Edge features from the folded radial weights ``g`` [E, n_out] and the spherical harmonics."""
        batch = g.shape[0]
        outputs = [g.new_zeros((batch, mul, dim)) for mul, _, dim in self.output_blocks]
        for index, (i_in2, i_out, path_weight, start, stop) in enumerate(self.paths):
            lo, hi = self.input2_slices[i_in2]
            wigner = getattr(self, f"wigner_{index}").to(g.dtype)
            y = harmonics[:, lo:hi] @ wigner                                                               # [E, 2l+1]
            outputs[i_out] = outputs[i_out] + path_weight * g[:, start:stop].unsqueeze(-1) * y.unsqueeze(1)
        return torch.cat([block.reshape(batch, -1) for block in outputs], dim=-1)


class RadialSplineTable(nn.Module):
    """Per-species cubic Hermite splines of every per-edge radial function (inference-speed Tier 3, 2026-11-19).

    Approximation, not an exact rewrite. Channels, in order: the folded ACE radial weights g_z(r) (n_out), then for each
    attention block its normalised edge keys LN(e0_z(r)) (edge_scalar_dim) and its radial bias b(r) (num_heads). Knots
    are uniform on [r_min, r_max]; values and derivatives come from the model's own modules in float64, so the spline
    interpolates both exactly at the knots (error O(h^4)). Beyond r_max the argument is clamped: there g is exactly zero
    and the attention terms carry a cutoff weight of exactly zero. Below r_min the first cubic is extrapolated. Row
    n_species is a zero row for padding atoms. Forces are the spline's own derivative, so dynamics stay conservative.
    """

    def __init__(self, ace: nn.Module, blocks, knots: int, r_min: float = 0.5) -> None:
        super().__init__()
        if knots < 4:
            raise ValueError("spline_knots must be at least 4")
        fold = ace.species_fold
        r_max = float(ace.r_max)
        # Built on a CPU float64 copy: during export some converted buffers are still on the host while the weights
        # are already on the GPU. The table moves with the model afterwards.
        r = torch.linspace(r_min, r_max, knots, dtype=torch.float64).requires_grad_(True)
        unit = torch.zeros((knots, 3), dtype=torch.float64)
        unit[:, 0] = 1.0
        n_species, n_out = fold.n_species, fold.n_out
        tables = []
        with torch.enable_grad():
            ace64 = copy.deepcopy(ace).double().cpu()
            blocks64 = [copy.deepcopy(b).double().cpu() for b in blocks]
            fold64 = ace64.species_fold
            radial = ace64.radial_basis(r)
            h = fold64.hidden(radial)
            harmonics = ace64.sh(unit * r.unsqueeze(-1))
            for sp in range(n_species):
                g = h @ fold64.folded[:, sp * n_out:(sp + 1) * n_out]
                channels = [g]
                features = fold64.assemble(g, harmonics)
                for block in blocks64:
                    channels.append(block.edge_scalar_norm(features[:, : block.edge_scalar_dim]))
                    channels.append(block.radial_bias(radial))
                values = torch.cat(channels, dim=-1)                                                     # [K, F]
                slopes = torch.stack([torch.autograd.grad(values[:, c].sum(), r, retain_graph=True)[0]
                                      for c in range(values.shape[1])], dim=-1)
                tables.append(self._hermite(values.detach(), slopes.detach(), (r_max - r_min) / (knots - 1)))
        tables.append(torch.zeros_like(tables[0]))                                                      # padding row
        self.register_buffer("table", torch.stack(tables).reshape(-1, 4, tables[0].shape[-1]).contiguous())
        self.knots, self.r_min, self.r_max = int(knots), float(r_min), r_max
        self.step = (r_max - r_min) / (knots - 1)
        self.n_out = n_out
        offsets, start = [], n_out
        for block in blocks:
            offsets.append((start, start + block.edge_scalar_dim, start + block.edge_scalar_dim + block.num_heads))
            start = offsets[-1][2]
        self.block_slices = tuple(offsets)

    @staticmethod
    def _hermite(y: torch.Tensor, d: torch.Tensor, step: float) -> torch.Tensor:
        """Coefficients [K-1, 4, F] of p(t) = c0 + c1 t + c2 t^2 + c3 t^3 on each interval, t in [0, 1]."""
        y0, y1, d0, d1 = y[:-1], y[1:], d[:-1] * step, d[1:] * step
        return torch.stack((y0, d0, 3 * (y1 - y0) - 2 * d0 - d1, 2 * (y0 - y1) + d0 + d1), dim=1)

    def forward(self, species: torch.Tensor, r: torch.Tensor, first: int = 0) -> torch.Tensor:
        """Channels first.. of the table (with first > 0 the returned columns are shifted: column j is channel
        first + j); the fused path asks only for the attention channels."""
        if first > 0 and r.is_cuda and getattr(self, "use_triton", False):
            # Tier 4.10 (2026-11-20): same arithmetic in one Triton op, without gathering [E, 4, F] coefficients.
            from transformers_ace.fused_edges_triton import spline_lookup

            return spline_lookup(r.contiguous(), species.contiguous(), self.table.to(r.dtype).contiguous(), int(first),
                                 int(self.table.shape[-1]) - int(first), int(self.knots), float(self.r_min),
                                 float(self.step), float(self.r_max))
        u = (torch.clamp(r, max=self.r_max) - self.r_min) / self.step
        k = torch.clamp(torch.floor(u), 0, self.knots - 2)
        t = (u - k).unsqueeze(-1)
        table = self.table if first == 0 else self.table[:, :, first:]
        c = table.to(r.dtype)[species * (self.knots - 1) + k.to(torch.int64)]                            # [E, 4, F]
        return c[:, 0] + t * (c[:, 1] + t * (c[:, 2] + t * c[:, 3]))


def _species_folded_density_method(ace: nn.Module):
    def _density(node_attrs, edge_index, edge_vec, edge_len, species=None):    # species: found from node_attrs here
        sender, receiver = edge_index[0], edge_index[1]
        splines = getattr(ace, "radial_splines", None)
        fusion = getattr(ace, "edge_fusion", None)
        if fusion is not None:
            # Tier 4.3a: the density as a fused edge-feature sum; no [E, F] feature tensor. The attention blocks reuse
            # the edge context and take their keys and bias from the spline table (attention channels only).
            species_e = ace.species_fold.species_index(node_attrs)[sender]
            object.__setattr__(ace, "_edge_ctx", (edge_len, edge_vec, species_e))
            if not (getattr(ace, "fused_attention_all", False) and edge_vec.is_cuda):   # option 2 reads them itself
                object.__setattr__(ace, "_spline_cache", (edge_len, splines(species_e, edge_len, splines.n_out)))
            ones = edge_vec.new_ones((edge_vec.shape[0], 1))
            density = fusion(edge_vec, species_e, receiver, ones, node_attrs.shape[0],
                             int(getattr(ace, "_skip_row", -1)))[:, 0]
            return density, None, ace.cutoff(edge_len)
        if splines is not None:
            # Tier 3: every per-edge radial function from one spline lookup per edge.
            values = splines(ace.species_fold.species_index(node_attrs)[sender], edge_len)
            object.__setattr__(ace, "_spline_cache", (edge_len, values))
            edge_features = ace.species_fold.assemble(values[:, : splines.n_out], ace.sh(edge_vec))
        else:
            radial = ace.radial_basis(edge_len)
            # T5: the attention blocks of a share_radial_basis export reuse this basis for the same edge lengths.
            object.__setattr__(ace, "_radial_cache", (edge_len, radial))
            edge_features = ace.species_fold(node_attrs, sender, radial, ace.sh(edge_vec))
        density = torch.zeros(node_attrs.shape[0], ace.irreps_correlation_dim, device=node_attrs.device,
                              dtype=edge_features.dtype)
        density.index_add_(0, receiver, edge_features)
        if hasattr(ace, "weighted"):    # v5's attention inside the density
            density = ace.weighted(node_attrs, density, edge_features, receiver)
        return density, edge_features, ace.cutoff(edge_len)

    return _density


def _folded_attention_forward(block: nn.Module, shared_basis_owner: nn.Module | None = None, spline_slot=None):
    """Exact export-time forward of ``StrictLocalEquivariantAttentionBlock`` (inference-speed T3, 2026-11-19).

    Same arithmetic as the block's own forward, reordered:
    - key fold: ``(q_i . W_k e_j) / sqrt(K) = ((W_k^T q_i) / sqrt(K)) . e_j``, so no ``[E, heads * K]`` keys;
    - values after aggregation: ``sum_j alpha_jh V_h(f_j) = V_h(sum_j alpha_jh f_j)`` (``V_h`` linear, no bias), so
      the value maps run on ``[N, ...]`` rows instead of ``[E, ...]``.
    The blocks of v5 compute their logits themselves; everything after the logits is v2's.
    Inference only: dropout must be inactive (the converted model is in eval mode).
    """
    import torch.nn.functional as F

    from flashace.directional import V5AttentionBlock
    from flashace.model import _segment_cutoff_softmax

    own_logits = isinstance(block, V5AttentionBlock)
    if own_logits and spline_slot is not None:
        raise NotImplementedError("the spline table holds the keys of v2's logit, not those of TRACE v5")
    for value in block.value_proj or ():         # none with attention_mode: none
        bias = getattr(value, "bias", None)
        if bias is not None and bias.numel() > 0:
            raise ValueError("attention fold needs bias-free value projections")
    heads, key_dim = block.num_heads, block.key_dim

    def forward(x, edge_features, receiver, edge_len, cutoff, temperature_scale: float = 1.0):
        if block.training:
            raise RuntimeError("the folded attention forward is for inference only")
        if receiver.numel() == 0 or not block._uses_attention_update:
            return block._apply_scalar_ffn(x)
        fusion0 = getattr(shared_basis_owner, "edge_fusion", None) if shared_basis_owner is not None else None
        ctx0 = getattr(shared_basis_owner, "_edge_ctx", None) if fusion0 is not None else None
        if (getattr(block, "fused_attention", False) and ctx0 is not None and ctx0[0] is edge_len and x.is_cuda
                and spline_slot is not None and block._uses_query_key and block.radial_bias is not None
                and block.distance_log_scale is not None):
            # Option 2 (2026-11-20): the logits from one fused kernel (spline keys and bias, folded queries, distance
            # term); the cutoff softmax and the fused weighted edge sum are unchanged.
            from transformers_ace.fused_attention import attention_logits

            x_norm = block.node_norm(x)
            queries = block.q_proj(x_norm[:, : block.hidden_dim]).view(-1, heads, key_dim)
            w_k = block.k_proj.weight.view(heads, key_dim, block.edge_scalar_dim)
            folded_queries = torch.einsum("nha,had->nhd", queries, w_k.to(queries.dtype)) / math.sqrt(key_dim)
            splines = shared_basis_owner.radial_splines
            logits = attention_logits(
                ctx0[1], ctx0[2], receiver, folded_queries.contiguous(), splines.table.to(x.dtype).contiguous(),
                F.softplus(block.distance_log_scale).to(x.dtype).contiguous(), int(spline_slot[0]), int(splines.knots),
                float(splines.r_min), float(splines.step), float(splines.r_max),
                1.0 / max(float(temperature_scale), 1e-4), int(getattr(shared_basis_owner, "_skip_row", -1)))
            alpha = _softmax(logits, receiver, cutoff, x.shape[0]).to(ctx0[1].dtype)
            aggregated = fusion0(ctx0[1], ctx0[2], receiver, alpha, x.shape[0],
                                 int(getattr(shared_basis_owner, "_skip_row", -1)))
            return block._apply_scalar_ffn(x + _value_out(aggregated, x))
        cached = getattr(shared_basis_owner, "_radial_cache", None) if shared_basis_owner is not None else None
        radial = cached[1] if cached is not None and cached[0] is edge_len else None
        if own_logits:
            logits = block.logits(x, edge_features, receiver, edge_len, radial)
        elif block._uses_query_key:
            x_norm = block.node_norm(x)
            queries = block.q_proj(x_norm[:, : block.hidden_dim]).view(-1, heads, key_dim)
            w_k = block.k_proj.weight.view(heads, key_dim, block.edge_scalar_dim)
            folded_queries = torch.einsum("nha,had->nhd", queries, w_k.to(queries.dtype)) / math.sqrt(key_dim)
            spline = getattr(shared_basis_owner, "_spline_cache", None) if spline_slot is not None else None
            shift = shared_basis_owner.radial_splines.n_out if getattr(shared_basis_owner, "edge_fusion", None) is not None else 0
            if spline is not None and spline[0] is edge_len:
                edge_scalars = spline[1][:, spline_slot[0] - shift:spline_slot[1] - shift]
            else:
                edge_scalars = block.edge_scalar_norm(edge_features[:, : block.edge_scalar_dim])
            logits = (folded_queries[receiver] * edge_scalars.unsqueeze(1)).sum(dim=-1)
        else:
            logits = torch.zeros((receiver.shape[0], heads), dtype=edge_features.dtype, device=edge_features.device)
        if block.radial_bias is not None and not own_logits:
            spline = getattr(shared_basis_owner, "_spline_cache", None) if spline_slot is not None else None
            shift = shared_basis_owner.radial_splines.n_out if getattr(shared_basis_owner, "edge_fusion", None) is not None else 0
            if spline is not None and spline[0] is edge_len:
                logits = logits + spline[1][:, spline_slot[1] - shift:spline_slot[2] - shift]
            else:
                logits = logits + block.radial_bias(block.radial_basis(edge_len) if radial is None else radial)
        if block.distance_log_scale is not None and not own_logits:
            logits = logits - F.softplus(block.distance_log_scale)[None, :] * edge_len[:, None]
        logits = logits / max(float(temperature_scale), 1e-4)
        fusion = getattr(shared_basis_owner, "edge_fusion", None) if shared_basis_owner is not None else None
        ctx = getattr(shared_basis_owner, "_edge_ctx", None) if fusion is not None else None
        if ctx is not None and ctx[0] is edge_len:
            # Tier 4.3a: the aggregation as a fused, alpha-weighted edge-feature sum.
            alpha = _softmax(logits, receiver, cutoff, x.shape[0]).to(ctx[1].dtype)
            aggregated = fusion(ctx[1], ctx[2], receiver, alpha, x.shape[0],
                                int(getattr(shared_basis_owner, "_skip_row", -1)))
        else:
            alpha = _softmax(logits, receiver, cutoff, x.shape[0]).to(edge_features.dtype)
            aggregated = edge_features.new_zeros((x.shape[0], heads, edge_features.shape[1]))
            aggregated.index_add_(0, receiver, alpha.unsqueeze(-1) * edge_features.unsqueeze(1))
        return block._apply_scalar_ffn(x + _value_out(aggregated, x))

    def _softmax(logits, receiver, cutoff, num_nodes):
        if getattr(block, "fused_softmax", False) and logits.is_cuda:
            # Tier 6 G-2 (2026-11-24): the cutoff softmax as fused kernels with a hand-written backward (exact).
            from transformers_ace.fused_softmax import fused_cutoff_softmax

            return fused_cutoff_softmax(logits, receiver, cutoff, num_nodes)
        return _segment_cutoff_softmax(logits, receiver, cutoff, num_nodes)

    def _value_out(aggregated, x):
        merged = getattr(block, "merged_value_out", None)
        if merged is not None:
            # Tier 5.7 (2026-11-24): value maps, output map and layer scale as one export-time matrix (exact).
            return aggregated.reshape(aggregated.shape[0], -1) @ merged.to(aggregated.dtype)
        update = torch.zeros_like(x)
        for head, value_layer in enumerate(block.value_proj):
            update = update + value_layer(aggregated[:, head])
        update = block.out_proj(update / heads)
        if block.layer_scale_attn is not None:
            update = update * block._attention_layer_scale()
        return update

    return forward


def _script_function_memo(model: nn.Module) -> dict:
    """A ``deepcopy`` memo that SHARES any ``torch.jit.ScriptFunction`` it finds.

    ``e3nn`` 0.6.x caches a compiled ``ScriptFunction`` on ``o3.SphericalHarmonics``
    (``sph_func``); 0.4.x does not.  ``torch.jit.ScriptFunction`` refuses to
    pickle -- ``ScriptFunction cannot be pickled`` -- so a plain
    ``copy.deepcopy`` of a TRACE model raises on 0.6.x and the whole AOT export
    path, LAMMPS deployment included, stops working.  That is a production
    break, not a test break, which is why the fix is here rather than in a test.

    Pre-seeding the memo with ``{id(f): f}`` tells ``deepcopy`` that each
    ScriptFunction has "already been copied" to itself, so it is shared instead
    of pickled.  Sharing is sound: a ScriptFunction is immutable compiled code
    with no tensor state to alias, and every module that carries one here --
    ``SphericalHarmonics`` -- is replaced outright by an ``Exportable*``
    equivalent a few lines below, so the shared object does not survive into the
    returned model at all.

    On 0.4.x the walk finds nothing and the memo is empty, so this is exactly
    the call it replaces.  Written against the module ``__dict__`` rather than a
    recursive container walk because that is where e3nn puts it, and a general
    walk would have to guard against cycles for no gain.
    """
    memo: dict = {}
    for module in model.modules():
        for value in vars(module).values():
            if isinstance(value, torch.jit.ScriptFunction):
                memo[id(value)] = value
    return memo


def _same_radial_basis(a: nn.Module, b: nn.Module) -> bool:
    # Compared by value: the converted copy is frozen at the end of make_aot_compatible, so trainable parameters
    # (radial_trainable) are shared exactly when their values agree (2026-11-27; requires_grad refused them all).
    sa, sb = a.state_dict(), b.state_dict()
    if type(a) is not type(b) or sa.keys() != sb.keys():
        return False
    device = next(iter(sa.values())).device if sa else torch.device("cpu")
    probe = torch.linspace(0.05, 2.0 * float(getattr(a, "r_max", 6.0) or 6.0), 257, dtype=torch.float64, device=device)
    a64, b64 = copy.deepcopy(a).double(), copy.deepcopy(b).double()
    return all(torch.equal(sa[k], sb[k]) for k in sa) and torch.equal(a64(probe), b64(probe))


def make_aot_compatible(model: nn.Module, species=None, fold_attention: bool = False,
                        share_radial_basis: bool = False, spline_knots: int | None = None,
                        dense_node_maps: bool = False, fuse_edges: bool = False,
                        fused_node_kernels: bool = False, tf32x3: bool = False,
                        generated_cg: bool = False, csr_edges: bool = False,
                        fused_node_chain: bool = False, generated_chain: bool = False,
                        fused_attention: bool = False, symmetric_cg: bool = False,
                        merged_value_out: bool = False, cg_strategy: str = "x",
                        fused_softmax: bool = False) -> nn.Module:
    """Return a frozen TRACE copy with export-safe equivariant primitives.

    ``species``: the atomic numbers of the deployment's type map. When given, the ACE v2 density's radial weights are
    folded per species (``SpeciesFoldedDensity``; exact). Atoms of species not in the list must not occur.
    """
    version = int(getattr(model, "architecture_version", 0))
    if version == 5 and spline_knots is not None:
        raise NotImplementedError("spline_knots and the fused edge kernels hold v2's density and logit, not those of TRACE v5")
    if species is not None:
        from flashace.directional import V5Descriptor, WeightedDensityDescriptor
        from flashace.physics import ACEV2Descriptor

        if version not in (2, 5) or type(getattr(model, "ace", None)) not in (ACEV2Descriptor, V5Descriptor, WeightedDensityDescriptor):
            raise ValueError("species fold is implemented for architecture_version 2 and 5 (ACEV2Descriptor) only")

    # The residual layer scale is a compile-time constant at inference. Baking it
    # removes a (mul, 2l+1) expand-and-concatenate from the exported graph, which
    # the CUDA Triton backend of Inductor could not lower ("failed to set ranges
    # [4, 1] ([N, 4, 5], [])"), and saves the broadcast at every MD step.
    from flashace.model import freeze_layer_scales

    freeze_layer_scales(model)
    converted = copy.deepcopy(model, _script_function_memo(model)).eval()

    def replace(module: nn.Module) -> None:
        for name, child in tuple(module.named_children()):
            if isinstance(child, o3.FullyConnectedTensorProduct):
                setattr(module, name, ExportableFullyConnectedTensorProduct(child))
            elif isinstance(child, o3.Linear):
                setattr(module, name, ExportableLinear(child))
            elif isinstance(child, o3.Norm):
                setattr(module, name, ExportableSquaredNorm(child))
            elif isinstance(child, o3.SphericalHarmonics):
                setattr(module, name, ExportableSphericalHarmonics(child))
            else:
                replace(child)

    replace(converted)
    if dense_node_maps:
        # Tier 4.1: per-atom equivariant maps as dense matrix products (exact up to summation order).
        def densify(module: nn.Module) -> None:
            for name, child in tuple(module.named_children()):
                if isinstance(child, ExportableLinear):
                    setattr(module, name, DenseExportableLinear(child))
                elif isinstance(child, ExportableFullyConnectedTensorProduct) and child.internal_weights and child.shared_weights:
                    setattr(module, name, DenseExportableTensorProduct(child))
                else:
                    densify(child)

        densify(converted)
    if fused_node_kernels:
        if not dense_node_maps:
            raise ValueError("fused_node_kernels needs dense_node_maps")
        for module in converted.modules():
            if isinstance(module, DenseExportableTensorProduct):
                module.use_fused_kernel(tf32x3=tf32x3)
    if symmetric_cg:
        # Tier 5.1 (2026-11-24): the first contraction of the v2/v3 descriptor is B(A, A) (ACEV2Descriptor._node_output:
        # contractions[0](density, density)); merge its mirror paths. Exact; the module refuses unequal inputs.
        from flashace.directional import V5Descriptor, WeightedDensityDescriptor
        from flashace.physics import ACEV2Descriptor, ACEV3TokenDescriptor

        if not dense_node_maps or fused_node_kernels or generated_chain:
            raise ValueError("symmetric_cg needs dense_node_maps and excludes fused_node_kernels and generated_chain")
        if type(getattr(converted, "ace", None)) not in (ACEV2Descriptor, V5Descriptor, WeightedDensityDescriptor,
                                                         ACEV3TokenDescriptor):
            raise ValueError("symmetric_cg is implemented for the ACEV2Descriptor / ACEV3TokenDescriptor only")
        if len(converted.ace.contractions):
            first = converted.ace.contractions[0]
            if not isinstance(first, DenseExportableTensorProduct):
                raise ValueError("symmetric_cg: the first contraction is not a dense shared-weight product")
            first.mark_self_product()
    if generated_cg:
        if not dense_node_maps or fused_node_kernels:
            raise ValueError("generated_cg needs dense_node_maps and excludes fused_node_kernels")
        for module in converted.modules():
            if isinstance(module, DenseExportableTensorProduct):
                module.use_generated_kernel(tf32x3=tf32x3, strategy=cg_strategy)
    if generated_chain and not fused_node_chain:
        raise ValueError("generated_chain needs fused_node_chain")
    if fused_node_chain:
        # Option 1, step 1 (2026-11-20): one stacked order-mix product (exact up to summation order).
        chain = FusedNodeChain(converted.ace)
        converted.ace.node_chain = chain
        if generated_chain:
            # Step 2: one generated kernel for the whole chain. MEASURED LOSS, opt-in (pc38, 2026-11-20, model call with
            # LAMMPS padding, CsPbI3 10k, 3 interleaved runs): 3.86 ms vs 3.72 ms for step 1 and 3.79 ms without.
            if not generated_cg:
                raise ValueError("generated_chain needs generated_cg")
            chain.use_generated_kernel(converted.ace.contractions, tf32x3=tf32x3)
        object.__setattr__(converted.ace, "_node_output",
                           lambda node_attrs, density, _ace=converted.ace: _ace.node_chain(_ace, node_attrs, density))
    if species is not None:
        import types

        converted.ace.species_fold = SpeciesFoldedDensity(converted.ace, converted.emb, species)
        # An instance attribute shadows the class method, for this converted copy only.
        object.__setattr__(converted.ace, "_density", _species_folded_density_method(converted.ace))
    if share_radial_basis == "auto":
        # 2026-11-27: share only where exact, i.e. where every attention block with a radial bias has the descriptor's
        # radial basis; otherwise keep each block's own basis (the deploy default, transformers_ace.aot_deploy).
        from flashace.model import StrictLocalEquivariantAttentionBlock

        share_radial_basis = species is not None and fold_attention and all(
            _same_radial_basis(converted.ace.radial_basis, b.radial_basis)
            for b in converted.modules()
            if isinstance(b, StrictLocalEquivariantAttentionBlock) and b.radial_bias is not None)
    if share_radial_basis and (species is None or not fold_attention):
        raise ValueError("share_radial_basis needs the species fold and fold_attention (T2 and T3)")
    if spline_knots is not None and not share_radial_basis:
        raise ValueError("spline_knots needs species, fold_attention and share_radial_basis (T2, T3, T5)")
    if fused_softmax and not fold_attention:
        raise ValueError("fused_softmax needs fold_attention")
    if merged_value_out and not (dense_node_maps and fold_attention):
        raise ValueError("merged_value_out needs dense_node_maps and fold_attention")
    if fold_attention:
        from flashace.model import StrictLocalEquivariantAttentionBlock

        for block in converted.modules():
            if isinstance(block, StrictLocalEquivariantAttentionBlock):
                owner = None
                if share_radial_basis:
                    if block.radial_bias is not None and not _same_radial_basis(converted.ace.radial_basis, block.radial_basis):
                        raise ValueError("share_radial_basis: an attention block's radial basis differs from the descriptor's")
                    owner = converted.ace
                object.__setattr__(block, "forward", _folded_attention_forward(block, owner))
    if spline_knots is not None:
        from flashace.model import StrictLocalEquivariantAttentionBlock

        blocks = [b for b in converted.modules() if isinstance(b, StrictLocalEquivariantAttentionBlock)]
        if any(not b._uses_query_key or b.radial_bias is None for b in blocks):
            raise ValueError("spline_knots supports attention blocks in 'full' mode only")
        converted.ace.radial_splines = RadialSplineTable(converted.ace, blocks, int(spline_knots))
        for b, slot in zip(blocks, converted.ace.radial_splines.block_slices):
            object.__setattr__(b, "forward", _folded_attention_forward(b, converted.ace, slot))
    if fuse_edges:
        if spline_knots is None:
            raise ValueError("fuse_edges needs spline_knots (and species, fold_attention, share_radial_basis)")
        from transformers_ace.fused_edges import EdgeFusion

        converted.ace.edge_fusion = EdgeFusion(converted.ace.species_fold, converted.ace.radial_splines)
        converted.ace.radial_splines.use_triton = True       # Tier 4.10: attention channels by a Triton lookup
        if fused_attention:
            # Option 2 (2026-11-20): every attention block takes its logits from one fused kernel on CUDA.
            blocks = [b for b in converted.layers if hasattr(b, "_uses_query_key")]
            ok = all(b._uses_query_key and b.radial_bias is not None and b.distance_log_scale is not None for b in blocks)
            if not ok:
                raise ValueError("fused_attention needs query-key attention with radial bias and distance scale")
            for b in blocks:
                b.fused_attention = True
                b.uses_triton = True      # Triton op with a registered backward: the force program must take torch.autograd.grad (2026-11-27)
            converted.ace.fused_attention_all = True
        # Tier 4.8 (2026-11-19): receiver-major edge sums without atomics; needs edges sorted by receiver.
        converted.ace.edge_fusion.csr = bool(csr_edges)
    else:
        if csr_edges:
            raise ValueError("csr_edges needs fuse_edges")
        if fused_attention:
            raise ValueError("fused_attention needs fuse_edges")
    if fused_softmax:
        from flashace.model import StrictLocalEquivariantAttentionBlock

        for block in converted.modules():
            if isinstance(block, StrictLocalEquivariantAttentionBlock):
                block.fused_softmax = True
                block.uses_triton = True  # Triton op with a registered backward: the force program must take torch.autograd.grad (2026-11-27)
    if merged_value_out:
        # Tier 5.7 (2026-11-24): update = [a_0 | a_1 | ...] @ M with M = [V_0; V_1; ...] @ W_out @ diag(s) / heads, built in
        # float64 (exact up to summation order; the folded forward uses it when present).
        from flashace.model import StrictLocalEquivariantAttentionBlock

        for block in converted.modules():
            if not isinstance(block, StrictLocalEquivariantAttentionBlock) or not block._uses_attention_update:
                continue
            values, out = list(block.value_proj), block.out_proj
            if not (all(isinstance(v, DenseExportableLinear) for v in values) and isinstance(out, DenseExportableLinear)):
                raise ValueError("merged_value_out needs dense value and output maps")
            stacked = torch.cat([v.dense.double() for v in values], dim=0)
            merged = stacked @ out.dense.double() / len(values)
            if block.layer_scale_attn is not None:
                scale = block._attention_layer_scale().double().reshape(-1)
                if scale.numel() != merged.shape[1]:
                    raise ValueError("merged_value_out: layer scale does not match the output width")
                merged = merged * scale[None, :]
            block.register_buffer("merged_value_out", merged.to(out.dense.dtype).contiguous())
    for parameter in converted.parameters():
        parameter.requires_grad_(False)
    return converted


def pad_lammps_inputs(
    inputs: tuple[torch.Tensor, ...],
    max_atoms: int,
    max_edges: int,
    r_max: float,
) -> tuple[torch.Tensor, ...]:
    """Pad one LAMMPS graph with physically null atoms and edges.

    Ahead-of-time model containers use fixed tensor extents.  Padded atoms have
    zero local-energy mask; padded edges join two padding atoms at a separation
    larger than the compact cutoff.  They therefore contribute exactly zero to
    the ACE density, energy, forces, and strain derivative.
    """
    z, pos, cell, edge_index, edge_shift, strain, local_mask = inputs
    n_atoms = int(z.shape[0])
    n_edges = int(edge_index.shape[1])
    if max_atoms < n_atoms + 2:
        raise ValueError("max_atoms must leave room for two null padding atoms")
    if max_edges < n_edges:
        raise ValueError("max_edges is smaller than the example edge count")

    padded_z = torch.ones(max_atoms, dtype=z.dtype, device=z.device)
    padded_pos = torch.zeros((max_atoms, 3), dtype=pos.dtype, device=pos.device)
    padded_mask = torch.zeros(max_atoms, dtype=local_mask.dtype, device=local_mask.device)
    padded_z[:n_atoms] = z
    padded_pos[:n_atoms] = pos
    padded_mask[:n_atoms] = local_mask
    padded_pos[-1, 0] = 2.0 * float(r_max)

    padded_edges = torch.empty((2, max_edges), dtype=edge_index.dtype, device=edge_index.device)
    padded_edges[0].fill_(max_atoms - 1)
    padded_edges[1].fill_(max_atoms - 2)
    padded_edges[:, :n_edges] = edge_index
    padded_shifts = torch.zeros((max_edges, 3), dtype=edge_shift.dtype, device=edge_shift.device)
    padded_shifts[:n_edges] = edge_shift
    return padded_z, padded_pos, cell, padded_edges, padded_shifts, strain, padded_mask


AOTI_MODEL_NAME = "model"


def compile_aot_force_program(
    program: nn.Module,
    inputs: tuple[torch.Tensor, ...],
    output: Path,
    max_autotune: bool = False,
    gemm_templates: bool | None = None,
) -> Path:
    """Compile a fixed-shape energy/force/virial program into an AOTI package.

    ``gemm_templates`` (Tier 4.14, 2026-11-20; default from TRACE_AOT_GEMM_TEMPLATES=1): let Inductor autotune its own
    Triton matrix-product templates (fused with neighbouring element-wise work) against cuBLAS for every GEMM.
    Inductor allows that only on GPUs with >= 68 SMs (``is_big_gpu``); the check is lifted for this export only.
    IEEE float32 is enforced (no TF32) and only GEMM autotuning is enabled, not pointwise autotuning.

    ``make_fx`` materializes the functional derivative graph before invoking
    Inductor.  This avoids the current ``torch.export`` limitation for
    ``torch.func.grad`` and produces one callable ``.pt2`` model package.
    The documented C++ ``AOTIModelPackageLoader`` consumes this package rather
    than the raw shared library returned by ``aot_compile``.
    Compilation must be run on the target CUDA software stack, since CUDA AOT
    kernels are architecture- and toolkit-specific.
    """
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch._inductor import aot_compile
    from torch._inductor.package import package_aoti

    graph = make_fx(program)(*inputs)
    # ``make_fx`` records FakeTensor instances from more than one tracing mode;
    # AOTInductor expects to construct its own mode from real example tensors.
    for node in graph.graph.nodes:
        node.meta.clear()
    output = output.expanduser().resolve()
    if output.suffix != ".pt2":
        raise ValueError("AOT LAMMPS deployment output must end in .pt2")
    output.parent.mkdir(parents=True, exist_ok=True)
    # ``torch.export`` cannot capture this functional derivative graph on all
    # supported PyTorch releases. Package the already-static FX graph directly.
    # PyTorch 2.12 returns a single artifact while newer versions return a list.
    # ``max_autotune`` is off by default. It is a poor trade for a one-shot AOT
    # export: it benchmarks tens of thousands of Triton variants (minutes of pure
    # CPU time) for a marginal gain, and on the CUDA backend it drove the
    # derivative graph into a codegen assertion,
    #   "failed to set ranges [4, 1] ([N, 4, 5], [])",
    # where (4, 5) is the l=2 irrep block that e3nn materialises throughout the
    # graph (193 such nodes; the shape is intrinsic to the layout, not removable).
    # Plain Inductor lowering compiles the same graph.
    # ``aot_inductor.package`` makes aot_compile emit the full artifact set
    # (wrapper, kernels and their ``*_metadata.json`` entries) instead of a bare
    # shared library. Without it the archive carries only a ``.so`` and the
    # loader fails with "File not found: _metadata.json".
    options = {"max_autotune": bool(max_autotune), "aot_inductor.package": True}
    if gemm_templates is None:
        gemm_templates = os.environ.get("TRACE_AOT_GEMM_TEMPLATES", "0") == "1"
    if gemm_templates:
        import torch._inductor.utils as inductor_utils

        if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() != "highest":
            raise RuntimeError("gemm_templates needs IEEE float32 matmuls (allow_tf32 False, precision 'highest')")
        options.update({"max_autotune_gemm": True, "max_autotune_gemm_backends": "TRITON,ATEN",
                        "max_autotune_pointwise": False})
        original = inductor_utils.is_big_gpu
        inductor_utils.is_big_gpu = lambda *args, **kwargs: True
        try:
            artifacts = aot_compile(graph, inputs, options=options)
        finally:
            inductor_utils.is_big_gpu = original
    else:
        artifacts = aot_compile(graph, inputs, options=options)
    if isinstance(artifacts, (str, Path)):
        artifacts = [str(artifacts)]
    # Package under an explicit model name, which must match the one the LAMMPS
    # pair style asks for (``"model"``).
    #
    # Note on loaders: the Python ``torch._inductor.aoti_load_package`` helper
    # cannot read this archive. It calls ``treespec_loads`` to recover the
    # input/output pytree specs, and those are only written when packaging an
    # ``ExportedProgram`` -- which is exactly the path ``torch.func.grad``
    # blocks. That limitation does not affect deployment: the C++
    # ``AOTIModelPackageLoader`` used by the pair style passes a flat tensor
    # vector and never consults a pytree spec. ``load_aot_force_program`` below
    # binds to that same C++ loader, so the Python and LAMMPS paths agree.
    package_aoti(str(output), {AOTI_MODEL_NAME: artifacts})
    return output


def load_aot_force_program(package: Path | str, device_index: int = -1, single_threaded: bool = False):
    """Load a ``.pt2`` produced by :func:`compile_aot_force_program`.

    Binds the C++ ``AOTIModelPackageLoader`` -- the same loader the LAMMPS pair
    style uses -- so a package validated here is validated for deployment.
    Returns a callable mapping the padded LAMMPS inputs to
    ``(energy, forces, virial)``.
    """
    loader = torch._C._aoti.AOTIModelPackageLoader(
        str(Path(package).expanduser().resolve()),
        AOTI_MODEL_NAME,
        bool(single_threaded),  # run_single_threaded: no runner locking or events; needed to capture a CUDA graph
        1,  # num_runners
        device_index,
    )

    def run(*inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(loader.boxed_run(list(inputs)))

    run.loader = loader  # keep the container alive for the caller
    return run
