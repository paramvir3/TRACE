"""TRACE v5: TRACE v2 whose attention sees direction, in its weights and inside the ACE density, and whose ACE
coefficients can depend on the central element.

Equation numbers refer to docs/TRACE_V5.md. The v2 model of ``flashace.model`` is used as it is: with all options off,
v5 is v2.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3

from .model import StrictLocalEquivariantAttentionBlock, TransformersACE, _segment_cutoff_softmax
from .physics import ACEV2Descriptor

#: The settings v5 has on top of v2, with the values that make it v2 (read by train.py and the calculator).
V5_OPTIONS = {"attention_directional": False, "attention_density": "none", "attention_score": "dot",
              "element_coefficients": False, "transformer_passes": 0, "neighbor_states": 0}


def _normalised(x, widths, constant, scalar_norm=None):
    """Every degree of an equivariant tensor over sqrt(constant + its mean square), an invariant factor per degree.
    With ``scalar_norm`` the first block is degree 0 and goes through that LayerNorm instead."""
    blocks = x.split(widths, dim=1)
    first = () if scalar_norm is None else (scalar_norm(blocks[0]),)
    rest = blocks[len(first):]
    return torch.cat((*first, *(b / torch.sqrt(constant + b.square().mean(dim=1, keepdim=True)) for b in rest)), dim=1)


class BondInvariants(nn.Module):
    """``u_ij = (2l+1)^(-1/2) <Q x_i, K a_ij>_l`` for the degrees l_min to l_max, Eqs. (5) and (9): one O(3) invariant
    per bond and channel.

    By the addition theorem it is a sum over all neighbours k of ``P_l(cos theta_jik)``, Eq. (6), at the cost of one
    contraction per bond.
    """

    STATE_CONSTANT = 1.0  # linear in the state near a symmetric site, bounded far from one
    BOND_CONSTANT = 1e-5  # the constant of the LayerNorm that v2 applies to the bond's scalars

    def __init__(self, state_irreps, edge_irreps, l_min, l_max):
        super().__init__()
        state, edge = o3.Irreps(state_irreps), o3.Irreps(edge_irreps)  # one block per degree, in order
        state_start, edge_start = o3.Irreps(state[:l_min]).dim, o3.Irreps(edge[:l_min]).dim
        state, edge = o3.Irreps(state[l_min:l_max + 1]), o3.Irreps(edge[l_min:l_max + 1])
        self.state_columns = slice(state_start, state_start + state.dim)
        self.edge_columns = slice(edge_start, edge_start + edge.dim)
        self.state_widths = [mul * ir.dim for mul, ir in state]
        self.edge_widths = [mul * ir.dim for mul, ir in edge]
        self.degrees = [(mul, ir.dim) for mul, ir in edge]
        self.count = sum(mul for mul, _ in self.degrees)
        self.state_norm = nn.LayerNorm(state[0].mul) if l_min == 0 else None
        self.bond_norm = nn.LayerNorm(edge[0].mul) if l_min == 0 else None
        self.query = o3.Linear(state, edge)  # Q^l
        self.key = o3.Linear(edge, edge)  # K^l

    def forward(self, state, edge_features, receiver):
        return self.invariants(state, self.keys(edge_features), receiver)

    def keys(self, edge_features):
        """``K a_ij``, the bond's side of every ``u_ij``.  It does not depend on the state."""
        return self.key(_normalised(edge_features[:, self.edge_columns], self.edge_widths, self.BOND_CONSTANT,
                                    self.bond_norm))

    def invariants(self, state, keys, receiver):
        """``u_ij`` for a state and the :meth:`keys` of the bonds."""
        state = _normalised(state[:, self.state_columns], self.state_widths, self.STATE_CONSTANT, self.state_norm)
        product = self.query(state)[receiver] * keys
        return torch.cat([block.reshape(-1, mul, dim).sum(dim=2) / math.sqrt(dim)
                          for block, (mul, dim) in zip(product.split(self.edge_widths, dim=1), self.degrees)], dim=1)


class V5Descriptor(ACEV2Descriptor):
    """v2's ACE descriptor, taken over as it is, with room for coefficients that know the central element, Eq. (13):
    ``h_i = C(Z_i) + sum_nu W_nu ((1 + G_nu(Z_i)) B_i^nu)``."""

    def __init__(self, ace: ACEV2Descriptor):
        nn.Module.__init__(self)
        self.__dict__.update(ace.__dict__)  # v2's weights and settings
        self.channels = [ir.dim for mul, ir in self.irreps_correlation for _ in range(mul)]
        # the channel that each component of a density belongs to
        self.register_buffer("channel", torch.arange(len(self.channels)).repeat_interleave(torch.tensor(self.channels)),
                             persistent=False)

    def add_element_coefficients(self):
        """G_nu of Eq. (13) for every order: one factor per channel, linear in the element's vector, zero at the start."""
        self.element_scale = nn.ModuleList(nn.Linear(self.hidden_dim, len(self.channels), bias=False) for _ in self.order_mix)
        for scale in self.element_scale:
            nn.init.zeros_(scale.weight)

    @property
    def has_element_coefficients(self):
        return "element_scale" in self._modules

    def element_factors(self, order, node_attrs):
        """``1 + G_nu(Z_i)`` for every component of ``B_i^nu``."""
        return (1.0 + self.element_scale[order](node_attrs))[:, self.channel]

    def _mixed(self, order, correlation, node_attrs):
        """The part of the state that ``B^nu`` gives."""
        if self.has_element_coefficients:
            correlation = correlation * self.element_factors(order, node_attrs)
        return self.order_mix[order](correlation)

    def _node_output(self, node_attrs, density):
        if not self.has_element_coefficients:
            return super()._node_output(node_attrs, density)
        state = F.pad(self.center_proj(node_attrs), (0, self.irreps_out_dim - self.hidden_dim))
        state, correlation = state + self._mixed(0, density, node_attrs), density
        for order, contraction in enumerate(self.contractions, start=1):
            correlation = contraction(correlation, density)
            state = state + self._mixed(order, correlation, node_attrs)
        return state


class WeightedDensityDescriptor(V5Descriptor):
    """v2's ACE descriptor with attention inside the density, Eq. (8): ``A_i = sum_j (1 + tanh g_ij) a_ij``."""

    LEVELS = ("element", "scalar", "directional")  # what the weight sees of the centre; each level adds to the last

    def __init__(self, ace: ACEV2Descriptor, level: str):
        super().__init__(ace)
        self.level = level
        l_max = self.irreps_correlation.lmax if level == "directional" else 0
        self.bond_invariants = BondInvariants(self.irreps_out, self.irreps_correlation, 0, l_max)
        self.density_score = nn.Linear(self.bond_invariants.count, len(self.channels), bias=False)  # N of Eq. (8)
        nn.init.zeros_(self.density_score.weight)

    def _density(self, node_attrs, edge_index, edge_vec, edge_len, species=None):
        density, bonds, cutoff = super()._density(node_attrs, edge_index, edge_vec, edge_len, species=species)
        return self.weighted(node_attrs, density, bonds, edge_index[1]), bonds, cutoff

    def weighted(self, node_attrs, density, bonds, receiver):
        """``sum_j (1 + tanh g_ij) a_ij`` from the plain ``density`` ``sum_j a_ij``."""
        # the state to first order, x_i = C(Z_i) + W_1 A_i, or C(Z_i) alone
        state = F.pad(self.center_proj(node_attrs), (0, self.irreps_out_dim - self.hidden_dim))
        if self.level != "element":
            state = state + self._mixed(0, density, node_attrs)
        change = torch.tanh(self.density_score(self.bond_invariants(state, bonds, receiver)))
        return density.index_add(0, receiver, change[:, self.channel] * bonds)


class LoopedTransformerDescriptor(WeightedDensityDescriptor):
    """A looped transformer on ACE, Eqs. (15) to (18): attention over the neighbours, one ACE product and the
    feed-forward net, repeated ``passes`` times with the same parameters.

        h^0 = C(Z_i) + W A^0,  B^0 = A^0 = sum_j a_ij
        A^t = sum_j [1 + tanh N u_ij[h^(t-1)]] a_ij                          attention, from the original bonds
        B^t = A^t + C(N(B^(t-1)), A^t)                                       one more correlation order
        h^t = g + FFN(g),  g = h^(t-1) + W B^t                               the state reads the pass

    ``feed_forward`` is the model's only layer.  It is held without being registered, because its parameters belong to the
    model; the model itself applies it for the last pass, so ``forward`` returns ``g`` of that pass.
    """

    def __init__(self, ace: ACEV2Descriptor, level: str, passes: int, feed_forward: nn.Module):
        super().__init__(ace, level)
        self.block_passes, self.block = int(passes), (feed_forward,)
        self.contractions = nn.ModuleList([self.contractions[0]])
        self.order_mix = nn.ModuleList([self.order_mix[0]])
        self.density_widths = [mul * ir.dim for mul, ir in self.irreps_correlation]

    def scores(self, state, keys, receiver, neighbors):
        """The arguments of the tanh in Eq. (16), and the states of the neighbours for the next pass (none here)."""
        return self.density_score(self.bond_invariants.invariants(state, keys, receiver)), None

    def forward(self, node_attrs, edge_index, edge_vec, edge_len, return_edge_features: bool = False, species=None):
        plain, bonds, cutoff = V5Descriptor._density(self, node_attrs, edge_index, edge_vec, edge_len, species=species)
        keys, receiver, product, mix = self.bond_invariants.keys(bonds), edge_index[1], self.contractions[0], self.order_mix[0]
        state = F.pad(self.center_proj(node_attrs), (0, self.irreps_out_dim - self.hidden_dim)) + mix(plain)
        correlation, neighbors = plain, None
        for t in range(self.block_passes):
            if t > 0:
                state = self.block[0]._apply_scalar_ffn(state)
            scores, neighbors = self.scores(state, keys, receiver, neighbors)
            density = plain.index_add(0, receiver, torch.tanh(scores)[:, self.channel] * bonds)
            correlation = density + product(_normalised(correlation, self.density_widths, 1.0), density)
            state = state + mix(correlation)
        return (state, bonds, cutoff) if return_edge_features else state

    def _density(self, *args, **kwargs):
        raise NotImplementedError("transformer_passes: every pass has a density of its own; use forward")

    def _node_output(self, node_attrs, density):
        raise NotImplementedError("transformer_passes: every pass needs the bonds; use forward")


class NeighborStateDescriptor(LoopedTransformerDescriptor):
    """The looped transformer whose neighbours learn too, Eqs. (20) to (22).  Atom i keeps ``width`` numbers t_ij for each
    neighbour j, its own view of j, and carries them through the passes:

        t^0 = E k_ij                                            the bond's scalars: element and distance
        t^t = t^(t-1) + V silu(U [u_ij[h^(t-1)], n(t^(t-1))] + c)
        A^t = sum_j [1 + tanh(N u_ij[h^(t-1)] + M n(t^t))] a_ij          n(t) = t / sqrt(1 + <t^2>)

    ``u_ij`` is a sum over all neighbours k, so through the atom every neighbour sees all others at a linear cost.  M starts
    at zero, and with M = 0 this is the looped transformer.
    """

    def __init__(self, ace: ACEV2Descriptor, level: str, passes: int, feed_forward: nn.Module, width: int):
        super().__init__(ace, level, passes, feed_forward)
        seen = self.bond_invariants.count
        self.neighbor_start = nn.Linear(self.scalars, width, bias=False)  # E
        self.neighbor_net = nn.Sequential(nn.Linear(seen + width, 2 * width), nn.SiLU(),  # U, c
                                          nn.Linear(2 * width, width, bias=False))  # V
        self.neighbor_density_score = nn.Linear(width, len(self.channels), bias=False)  # M
        nn.init.zeros_(self.neighbor_density_score.weight)

    @property
    def scalars(self):
        return self.irreps_correlation[0].mul

    def scores(self, state, keys, receiver, neighbors):
        seen = self.bond_invariants.invariants(state, keys, receiver)
        if neighbors is None:
            neighbors = self.neighbor_start(keys[:, :self.scalars])
        neighbors = neighbors + self.neighbor_net(torch.cat((seen, self._unit(neighbors)), dim=1))
        return self.density_score(seen) + self.neighbor_density_score(self._unit(neighbors)), neighbors

    @staticmethod
    def _unit(neighbors):
        return _normalised(neighbors, [neighbors.shape[1]], 1.0)


def _within_unit(vectors, matrix, constant):
    """``v / sqrt(constant |M|^2 + |v|^2)`` per head, for vectors ``v = M x`` [n, heads, d] of a matrix [heads, d', in]:
    shorter than 1, and the same for ``M`` and any multiple of ``M``."""
    size = matrix.square().sum(dim=(1, 2))[:, None]
    return vectors / torch.sqrt(constant * size + vectors.square().sum(dim=-1, keepdim=True))


class BoundedScore(nn.Module):
    """``tau sum_l p_l <q_i^l, k_ij^l>``, Eqs. (10) and (11): what a logit takes from the contents of atom and bond.

    It is an O(3) invariant between -tau and tau for any weights.  The radial part of the logit is at most 0 at the
    cutoff, so no bond can turn on abruptly there, Eq. (12).  The score depends on the directions of the query and key
    matrices and not on their size.
    """

    BOUND = 4.0  # tau
    STATE_CONSTANT, BOND_CONSTANT = BondInvariants.STATE_CONSTANT, BondInvariants.BOND_CONSTANT

    def __init__(self, num_heads, state_irreps, edge_irreps, l_max):
        super().__init__()
        state, edge = o3.Irreps(state_irreps), o3.Irreps(edge_irreps)  # one block per degree, in order
        self.columns = [(state.slices()[l], edge.slices()[l], 2 * l + 1) for l in range(1, l_max + 1)]
        self.query, self.key = nn.ParameterList(), nn.ParameterList()  # Q^l and K^l; those of degree 0 are v2's
        for l in range(1, l_max + 1):
            channels = max(1, edge[l].mul // num_heads)
            self.query.append(nn.Parameter(torch.randn(num_heads, channels, state[l].mul)))
            self.key.append(nn.Parameter(torch.randn(num_heads, channels, edge[l].mul)))
        # p = softmax over the degrees, equal shares at the start
        self.degree_share = nn.Parameter(torch.zeros(num_heads, l_max + 1)) if l_max > 0 else None

    def forward(self, queries, keys, query_matrix, key_matrix, state, edge_features, receiver):
        """``queries`` [N, heads, d] and ``keys`` [E, heads, d] are the degree-0 vectors, with the matrices that made them
        [heads, d, in]."""
        query = _within_unit(queries, query_matrix, self.BOND_CONSTANT)
        key = _within_unit(keys, key_matrix, self.BOND_CONSTANT)
        score = [(query[receiver] * key).sum(dim=-1)]
        for Q, K, (atom_columns, bond_columns, dim) in zip(self.query, self.key, self.columns):
            query = torch.einsum("hdc,ncm->nhdm", Q, state[:, atom_columns].reshape(-1, Q.shape[2], dim)).flatten(2)
            key = torch.einsum("hdc,ncm->nhdm", K, edge_features[:, bond_columns].reshape(-1, K.shape[2], dim)).flatten(2)
            query = _within_unit(query, Q, self.STATE_CONSTANT * dim)
            key = _within_unit(key, K, self.BOND_CONSTANT * dim)
            score.append((query[receiver] * key).sum(dim=-1))
        if self.degree_share is None:
            return self.BOUND * score[0]
        return self.BOUND * (torch.stack(score, dim=-1) * torch.softmax(self.degree_share, dim=-1)).sum(dim=-1)


class V5AttentionBlock(StrictLocalEquivariantAttentionBlock):
    """A v2 attention block with the direction-aware logit of Eq. (7), or with the bounded one of Eq. (10)."""

    def __init__(self, block: StrictLocalEquivariantAttentionBlock, directional: bool, score: str):
        nn.Module.__init__(self)
        self.__dict__.update(block.__dict__)  # v2's weights and settings, taken over as they are
        self.score, l_max = score, self.edge_irreps.lmax if directional else 0
        self.bounded_score = self.bond_invariants = None
        if score == "bounded":
            self.bounded_score = BoundedScore(self.num_heads, self.node_irreps, self.edge_irreps, l_max)
        elif directional:
            self.bond_invariants = BondInvariants(self.node_irreps, self.edge_irreps, 1, l_max)
            self.direction_score = nn.Linear(self.bond_invariants.count, self.num_heads, bias=False)  # M of Eq. (7)
            nn.init.zeros_(self.direction_score.weight)

    def logits(self, x, edge_features, receiver, edge_len, radial=None):
        """``s_ij`` of every bond and head, before the temperature.  ``radial``: this block's radial basis at ``edge_len``,
        if it is known already."""
        shape = (-1, self.num_heads, self.key_dim)
        queries = self.q_proj(self.node_norm(x)[:, : self.hidden_dim]).view(shape)
        keys = self.k_proj(self.edge_scalar_norm(edge_features[:, : self.edge_scalar_dim])).view(shape)
        if self.bounded_score is None:
            logits = (queries[receiver] * keys).sum(dim=-1) / math.sqrt(self.key_dim)
        else:
            matrices = (layer.weight.view(self.num_heads, self.key_dim, -1) for layer in (self.q_proj, self.k_proj))
            logits = self.bounded_score(queries, keys, *matrices, x, edge_features, receiver)
        radial = self.radial_basis(edge_len) if radial is None else radial  # zero at the cutoff
        logits = logits + self.radial_bias(radial)
        if self.bounded_score is not None:  # b(r) - b(r_c): no learned constant either lifts a bond at the cutoff
            logits = logits - self.radial_bias(torch.zeros_like(radial[:1]))
        if self.distance_log_scale is not None:
            logits = logits - F.softplus(self.distance_log_scale)[None, :] * edge_len[:, None]
        if self.bond_invariants is not None:
            logits = logits + self.direction_score(self.bond_invariants(x, edge_features, receiver))
        return logits

    def forward(self, x, edge_features, receiver, edge_len, cutoff, temperature_scale: float = 1.0):
        if receiver.numel() == 0:
            return self._apply_scalar_ffn(x)

        logits = self.logits(x, edge_features, receiver, edge_len) / max(float(temperature_scale), 1e-4)

        # weights, values and update as in v2
        alpha = self.dropout(_segment_cutoff_softmax(logits, receiver, cutoff, x.shape[0]))
        update = self.out_proj(self._weighted_values(alpha, edge_features, receiver, x.shape[0]) / self.num_heads)
        if self.layer_scale_attn is not None:
            update = update * self._attention_layer_scale()
        return self._apply_scalar_ffn(x + update)


class TransformersACEV5(TransformersACE):
    """TRACE v2 with direction in the attention weights (``attention_directional``), attention inside the density
    (``attention_density``: none, element, scalar or directional), a bounded score (``attention_score: bounded``), ACE
    coefficients that depend on the central element (``element_coefficients``), and a looped transformer: weights in the
    density, one ACE product and the feed-forward net in ``transformer_passes`` passes with the same parameters,
    in which every neighbour can carry ``neighbor_states`` numbers of its own."""

    architecture_version = 5

    def __init__(self, *args, attention_directional: bool = False, attention_density: str = "none",
                 attention_score: str = "dot", element_coefficients: bool = False,
                 transformer_passes: int = 0, neighbor_states: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.v5_options = {"attention_directional": bool(attention_directional), "attention_density": attention_density,
                           "attention_score": attention_score, "element_coefficients": bool(element_coefficients),
                           "transformer_passes": transformer_passes, "neighbor_states": neighbor_states}
        if attention_directional and (self.attention_mode != "full" or self.l_max < 1):
            raise ValueError("attention_directional adds to the logits of attention_mode: full and needs l_max >= 1")
        if attention_score not in ("dot", "bounded"):
            raise ValueError(f"attention_score must be dot or bounded, not {attention_score!r}")
        if attention_score == "bounded" and self.attention_mode != "full":
            raise ValueError("attention_score: bounded replaces the query-key term, which only attention_mode: full has")
        if attention_density not in ("none", *WeightedDensityDescriptor.LEVELS):
            raise ValueError(f"attention_density must be none, element, scalar or directional, not {attention_density!r}")
        if attention_density == "directional" and self.l_max < 1:
            raise ValueError("attention_density: directional needs l_max >= 1")
        if type(transformer_passes) is not int or transformer_passes < 0:
            raise ValueError(f"transformer_passes must be 0 or a number of passes, not {transformer_passes!r}")
        if transformer_passes and (attention_density not in ("scalar", "directional") or self.attention_mode != "none"
                                   or len(self.layers) != 1 or not self.ace.contractions or element_coefficients):
            raise ValueError("transformer_passes repeats attention_density: scalar or directional, one ACE product "
                             "(correlation_order >= 3) and the net of num_layers: 1 with attention_mode: none, without "
                             "element_coefficients")
        if type(neighbor_states) is not int or neighbor_states < 0 or (neighbor_states and not transformer_passes):
            raise ValueError("neighbor_states must be 0 or the size of each neighbour's state, which transformer_passes "
                             f"carries from pass to pass, not {neighbor_states!r}")
        # v2 is complete here. The new weights draw from a private random stream, so v2's weights and everything drawn
        # after the model (data order, dropout) are the same with and without the options.
        with torch.random.fork_rng(devices=[]):
            if attention_directional or attention_score != "dot":
                self.layers = nn.ModuleList(V5AttentionBlock(block, bool(attention_directional), attention_score)
                                            for block in self.layers)
            if element_coefficients:
                self.ace = V5Descriptor(self.ace)
                self.ace.add_element_coefficients()
            if attention_density != "none":
                if neighbor_states:
                    self.ace = NeighborStateDescriptor(self.ace, attention_density, transformer_passes, self.layers[0],
                                                       neighbor_states)
                elif transformer_passes:
                    self.ace = LoopedTransformerDescriptor(self.ace, attention_density, transformer_passes, self.layers[0])
                else:
                    self.ace = WeightedDensityDescriptor(self.ace, attention_density)
