# TRACE v5: attention that sees direction

Architecture v5 is TRACE v2 with options that put attention **inside** the ACE density, before the many-body products are
formed. With all of them off it **is** v2: the same weights at the same seed, and the same operations. It is experimental.
Every form is strictly local: the energy of an atom depends only on its neighbours within `r_max`.

## Which form to use

| Model | Settings | Example | Section |
|---|---|---|---|
| **Density weights** | `attention_density: directional` | [v5_density_weights.yaml](../configs/v5_density_weights.yaml) | 4 |
| **Looped transformer** | also `transformer_passes: 3` | [v5_looped_transformer.yaml](../configs/v5_looped_transformer.yaml) | 4.1 |
| **Neighbours that learn too** | also `neighbor_states: 16` | [v5_neighbor_states.yaml](../configs/v5_neighbor_states.yaml) | 4.2 |

All three use `architecture_version: 5` and `attention_mode: none`, which switches off v2's own attention block behind the
ACE products. Set `train_file` and `valid_file` in an example and start it with `python train.py --config FILE`.
Start with density weights: it is the fastest of the three, and no form was clearly more accurate.

**Measured** on a part of MPtrj: 54,368 structures of 3,520 materials with 12 elements, 50 epochs, about 132,000
parameters, `r_max` 6 Å, one layer; mean of three seeds on 2,007 structures of materials not seen in training.

| Model | Loss | Energy MAE (meV/atom) | Force MAE (meV/Å) | Stress MAE (meV/Å³) | Training step |
|---|---:|---:|---:|---:|---:|
| plain ACE, no attention (`attention_mode: none`, wider net for equal size) | 0.0203 | 23.6 | 82.5 | 2.6 | 68 ms |
| density weights | 0.0183 | 23.8 | 75.4 | 2.4 | 93 ms |
| looped transformer | 0.0182 | 23.2 | 76.7 | 2.3 | 144 ms |
| neighbours that learn too | 0.0180 | 23.2 | 75.8 | 2.3 | 159 ms |

- Each form lowers the loss by 10 to 12 % (95 % interval ±6 %). The gain is in forces and
  stress; the energy error is unchanged within the scatter.
- The three forms are **not** distinguished by this test: their losses differ by less than 2 %.
- This is a small test and no benchmark of a finished potential. Times are those of one RTX 5060 Ti with about 1,000 atoms
  per step, two trainings side by side.

**LAMMPS.** Both exports (TorchScript and AOTInductor) take density weights and the options of sections 3, 5 and 6, and give
the model's energy, forces and virial (`tests/test_export_v5.py`, float64, 1e-12). The compiled packages and both pair
styles in a real LAMMPS (`tests/test_lammps_runs.py`, one and two MPI ranks) give the calculator's energy, forces and
pressure on the CPU. Neither has been run with v5 on a GPU, and the optional spline tables and fused CUDA kernels of the
AOT export refuse v5. **`transformer_passes` and `neighbor_states` have not been tested in either
export**: use them for training and through the ASE calculator only.

## All settings

| Setting (with `architecture_version: 5`) | Meaning | Section |
|---|---|---|
| `attention_directional: true` | the attention weights of v2 also see the directions of the bonds | 3 |
| `attention_density: element`, `scalar` or `directional` | the neighbours are weighted inside the ACE density, before the tensor products | 4 |
| `attention_score: bounded` | the attention weights stay smooth at the cutoff, however long the model is trained | 5 |
| `element_coefficients: true` | the ACE coefficients depend on the element of the central atom | 6 |
| `transformer_passes: T` | attention, one ACE product and the feed-forward net are repeated `T` times with the same parameters | 4.1 |
| `neighbor_states: d` | in that loop every neighbour carries `d` learned numbers | 4.2 |

Code: `flashace/directional.py`. Tests: `tests/test_architecture_v5.py`, `tests/test_looped_transformer.py`,
`tests/test_neighbor_states.py`.

## 1. TRACE v2 in equations

Atom `i` is the centre; `j`, `k` are its neighbours, closer than `r_c`. `r̂_ij` is the unit vector from `i` to `j`, and
`θ_jik` the angle at `i` between the bonds to `j` and `k`. `l`, `m` are degree and order, `c` a channel, `n` a head.

**Spherical harmonics** are real and in e3nn's `component` normalisation, for which the addition theorem reads

```math
\sum_{m=-l}^{l} Y_{lm}(\hat r)\, Y_{lm}(\hat r') = (2l+1)\, P_l(\hat r\cdot\hat r').            (1)
```

**Bond tensor.** One equivariant tensor per bond, all of parity `(-1)^l`:

```math
a_{ij,cm}^{l} = R_{cl}(r_{ij}, Z_j)\, Y_{lm}(\hat r_{ij}).                                      (2)
```

`R_cl` and its first two derivatives vanish at `r_c`.

**ACE state.** `⊗_ν` is a learned Clebsch-Gordan product, `W_ν` a learned mixing of channels, `C(Z_i)` a learned vector
of the central element:

```math
A_i = \sum_j a_{ij}, \qquad B_i^{(1)} = A_i, \qquad B_i^{(\nu+1)} = B_i^{(\nu)} \otimes_\nu A_i, \qquad
h_i = C(Z_i) + \sum_{\nu} W_\nu B_i^{(\nu)}.                                                    (3)
```

**Attention.** The scalars of `h_i` give the query `q_i`, the scalars of `a_ij` the key `k_ij`; both go through a
LayerNorm first. `f_c` is the cutoff function, `τ` the temperature (1 after training), `Λ` the layer scale:

```math
s_{ij}^{(n)} = \frac{q_i^{(n)}\cdot k_{ij}^{(n)}}{\sqrt{d_k}} + b_n(r_{ij}) - \mathrm{softplus}(\lambda_n)\, r_{ij}, \qquad
\alpha_{ij}^{(n)} = \frac{f_c(r_{ij})\, e^{s_{ij}^{(n)}/\tau}}{1+\sum_k f_c(r_{ik})\, e^{s_{ik}^{(n)}/\tau}},   (4)
```
```math
h_i \leftarrow h_i + \Lambda\, W_o\, \frac1{n_{heads}} \sum_n \sum_j \alpha_{ij}^{(n)}\, V_n a_{ij}.
```

A feed-forward net then updates the scalars of `h_i`, from these scalars and the squared norms `Σ_m (h_{i,cm}^l)²` of the
higher degrees. After the last layer a readout net turns the scalars into the energy of atom `i`; forces and stress are
the exact derivatives of the summed energy.

The score `s_ij` depends on the bond only through `r_ij` and `Z_j`. Two neighbours of one element at one distance
therefore always get the same weight, whatever their directions.

## 2. The invariants of a bond in its environment

For every degree `l ≥ 1` and channel `c`,

```math
u_{ij}^{cl} = \frac{1}{\sqrt{2l+1}} \sum_{m=-l}^{l} [Q^l\, \bar h_i^l]_{cm}\, [K^l\, \bar a_{ij}^l]_{cm}, \qquad
\bar h_i^l = \frac{h_i^l}{\sqrt{1+\langle (h_i^l)^2\rangle}}, \qquad
\bar a_{ij}^l = \frac{a_{ij}^l}{\sqrt{\epsilon+\langle (a_{ij}^l)^2\rangle}}.                   (5)
```

`Q^l` and `K^l` are learned matrices that mix channels and leave `m` alone. `⟨·⟩` is the mean over the channels and
components of degree `l`.

**What it is.** By (1), `⟨(a_ij^l)²⟩` is the mean of `R_cl²` over the channels. So `[K^l ā_ij^l]_cm = κ_cl(r_ij, Z_j)
Y_lm(r̂_ij)`, again a function of distance and element times a harmonic. The part of the state that is linear in the
density, `h_i^l = W_1^l A_i^l`, gives `[Q^l h_i^l]_cm = Σ_k ρ_cl(r_ik, Z_k) Y_lm(r̂_ik)`. With (1),

```math
u_{ij}^{cl} = \frac{\sqrt{2l+1}\;\kappa_{cl}(r_{ij},Z_j)}{\sqrt{1+\langle (h_i^l)^2\rangle}}
              \sum_{k} \rho_{cl}(r_{ik},Z_k)\, P_l(\cos\theta_{jik}).                           (6)
```

This is an explicit sum over the angles between bond `ij` and every bond `ik` of the atom, in Legendre polynomials. It
costs one contraction per bond, because the sum over `k` is already in `A_i`: the density trick of ACE. The term
`k = j` has `P_l(1) = 1` and depends on `r_ij` and `Z_j` only. The products `B^(ν≥2)` in `h_i` add higher body orders.

**Symmetry.** Under a rotation or reflection `g`, `h_i^l` and `a_ij^l` both transform with the orthogonal matrix
`D^l(g)` and the parity `(-1)^l`. The two normalisations are invariant. So `u_ij^{cl}` is invariant under O(3).

**The two constants.** `ε = 1e-5` is that of the LayerNorm which v2 applies to the scalars of `a_ij`. Without the
normalisation of `a_ij` the term would start five to seven times smaller and would learn that much more slowly.
Measured with fresh weights on 37 MPtrj structures, four seeds, bonds shorter than 3.5 Å: rms `u_ij` 0.04–0.06 without
it and 0.29–0.37 with it, against 0.23–0.30 for the spread of v2's `q·k` around an atom. The state is treated
differently on purpose. At a symmetric site `h_i^l = 0`, and thermal motion makes it small and proportional to the
displacement. Dividing by its size alone would make the energy change abruptly there; the 1 keeps the term linear in
`h_i^l` when that is small, and bounded when it is large.

## 3. Direction-aware attention weights

Option `attention_directional: true`. The score in (4) becomes

```math
s_{ij}^{(n)} \;\leftarrow\; s_{ij}^{(n)} + \sum_{l=1}^{l_{max}}\sum_{c} M^{(n)}_{cl}\, u_{ij}^{cl}.  (7)
```

Degree 0 is left out because `q·k` is that term already. Nothing else of v2 changes. The learned matrix `M` starts at
zero, so training starts from v2's energies and forces.

## 4. Attention inside the density

**Why.** In v2 the attention acts after the ACE products (3) are formed. Its weights never enter `B^(ν)`, so they
cannot change what the many-body terms see. They also sum to less than 1 by (4), so the number of neighbours is mostly
lost. And the central element enters (3) only through the added vector `C(Z_i)`: a bond tensor (2) knows `Z_j` but not
`Z_i`, whereas the radial functions of the published ACE depend on both elements of a bond.

**The density.** Let `A_i^{(0)} = Σ_j a_ij` be v2's density, and `x_i` the state of the atom to first order, with the
`C` and `W_1` of (3). Every channel of the density gets its own weight on every bond:

```math
x_i = C(Z_i) + W_1 A_i^{(0)}, \qquad
g_{ij}^{cl} = \sum_{l'} \sum_{c'} N^{cl}_{c'l'}\, u_{ij}^{c'l'}[x_i], \qquad
A_i^{l} \Big|_{cm} = \sum_j \big[1+\tanh g_{ij}^{cl}\big]\, a_{ij,cm}^{l}.                       (8)
```

`u_ij[x_i]` is (5) with `x_i` in place of `h_i`. It now includes degree 0, where the two normalisations are LayerNorms
(LN), as for v2's query and key but with weights of their own:

```math
u_{ij}^{c0} = [Q^0\, \mathrm{LN}(x_i^0)]_c\, [K^0\, \mathrm{LN}(a_{ij}^0)]_c.                     (9)
```

This `A_i` replaces `A_i^{(0)}` in every term of (3). The bond tensors handed to the attention block stay the `a_ij` of
(2). The learned matrix `N` starts at zero, so training starts from v2.

**The weight** `w = 1 + tanh g` lies between 0 (the bond is screened away) and 2, and is 1 where nothing is learned. It
is not divided by a sum over the neighbours, so the density still counts them. No radial term is added to `g`, because
a factor that depends on `r_ij` and `Z_j` only is already part of the learned `R_cl`.

On the structures of section 2 the invariants start at an rms of 0.8–1.0 (degree 0) and 0.2–0.35 (degrees 1 and 2). An
optimiser step of 1e-3 in every element of `N` then moves `g` by about 0.01, so a few hundred steps can use the whole
range of the weight.

**Three levels**, each adding one thing the weight can see:

| `attention_density` | State `x_i` in (8) | The weight depends on |
|---|---|---|
| `element` | `C(Z_i)`, degree 0 | `r_ij`, `Z_j` and `Z_i`: the two-element radial functions of the published ACE |
| `scalar` | `C(Z_i) + W_1 A_i^{(0)}`, degree 0 | also on how crowded the site is, and by what |
| `directional` | the same, all degrees | also on the angles to the other bonds, by (6) |

`element` is the control. If it is as good as `directional`, the gain comes from the element pair and not from
attention.

**What `directional` adds to ACE.** For small `g` the new part of the density is `Σ_j u_ij^{c'l'} a_ij^{cl}`. It
contains `Y_{l'm'}(r̂_ij) Y_{lm}(r̂_ij)`, and a product of two harmonics is a sum of harmonics of degree `|l-l'|` to
`l+l'`. So this is a three-body ACE term built from densities of degree up to `2 l_max`, which (3) with the same
`l_max` does not contain. That is the source of the angular information in section 7.

## 4.1 A looped transformer on ACE

Option `transformer_passes: T` with `attention_density: directional` (or `scalar`), `attention_mode: none`, `num_layers: 1`.

**Why.** With density weights the attention sees the state to first order only. A looped transformer repeats its whole block with the same parameters, so that later passes see the many-body state. Here the block is attention over the neighbours, one ACE product, and the
feed-forward net; it starts from the plain density `A_i^0 = Σ_j a_ij`:

```math
h_i^{0} = C(Z_i) + W A_i^{0}, \qquad B_i^{0} = A_i^{0},                                                           (15)
```

and repeats for `t = 1 … T`

```math
A_i^{t} = \sum_j \big[1 + \tanh N u_{ij}[h_i^{t-1}]\big] \circ a_{ij},                                              (16)
```

```math
B_i^{t} = A_i^{t} + C\big(N(B_i^{t-1}),\, A_i^{t}\big), \qquad N(x)^l = x^l \big/ \sqrt{1 + \langle (x^l)^2 \rangle},          (17)
```

```math
g_i = h_i^{t-1} + W B_i^{t}, \qquad h_i^{t} = g_i + \mathrm{FFN}(g_i).                                               (18)
```

`u_ij` is (5), `C(·,·)` one learned Clebsch-Gordan product, `W` one mixer; `FFN` acts on the scalars and reads all invariants of the state, as in v2. In (16) `N` without brackets is the matrix of (8). `Q, K, N, C, W` and the net are the same
for every `t`, so the number of parameters does not depend on `T`. The energy is read from `h^T`.

- *The input returns in every pass:* (16) always weights the original bonds.
- *What is new against section 4:* the weights of pass `t` see the products and the net of pass `t-1`.
- *Every pass is read,* though `W` is shared: the net works on the state after each pass, that is on `A^0 + B^1`, `A^0 + B^1 + B^2`, and so on.
- *Bounded:* the weights are below 2, `N(x)` has a mean square below 1 in every degree, and the net sees its input through a LayerNorm. So for constants that depend on the parameters only

```math
|h_i^{T}| \le |C(Z_i)| + T\,\big(c_1 + c_2 \sum_j |a_{ij}|\big).                                                    (19)
```

- *Local:* only the state of atom `i` changes. The energy is that of a fixed `T`.

**Where from.** Tied blocks: Universal Transformers (Dehghani et al., 2019); the input at every pass: Yang et al., arXiv 2311.12424. Attention stages with ACE-like products between them, each stage with parameters of its own and the new sum
added to the state: DeepTensorMoment, arXiv 2611.40243, the closest model found. Not a complete search.

## 4.2 Neighbours that learn too

Option `neighbor_states: d` on top of 4.1. In (16) a neighbour is an element and a position in every pass; only the atom changes. Here atom `i` keeps `d` numbers `t_ij` for each neighbour, its own view of `j`:

```math
t_{ij}^{0} = E\, k_{ij}^{0},                                                                                        (20)
```

```math
t_{ij}^{t} = t_{ij}^{t-1} + V\, \mathrm{silu}\big(U\, [\,u_{ij}[h_i^{t-1}],\; n(t_{ij}^{t-1})\,] + c\big), \qquad n(t) = t \big/ \sqrt{1 + \langle t^2 \rangle},          (21)
```

```math
A_i^{t} = \sum_j \big[1 + \tanh\big(N u_{ij}[h_i^{t-1}] + M\, n(t_{ij}^{t})\big)\big] \circ a_{ij},                      (22)
```

and (17), (18) as before. `k_ij^0` are the scalars of the bond's side of `u_ij`: element and distance. `E, U, V, c, M` are the same in every pass. `M` starts at zero, and with `M = 0` this is 4.1 exactly.

- *It is a transformer over the neighbours.* `u_ij = ⟨Q h_i, K a_ij⟩` contains `Σ_k ⟨Q W a_ik, K a_ij⟩`: neighbour `j` looks at every neighbour `k`, through the atom, at a cost linear in their number. (21) is the net that each token of a
  transformer has. Unlike softmax attention between all pairs, `j` cannot weight the `k` for itself: it reads one sum.
- *The net is necessary.* `u_ij` is linear in the normalised state `ĥ`, so a mere sum over the passes is one attention with the summed state,

```math
\sum_t u_{ij}[\hat h^{t}] = u_{ij}\big[\textstyle\sum_t \hat h^{t}\big],                                              (23)
```

  which the atom's residual state offers already (up to its normalisation).
- *Scalars are enough at first order.* If neighbours carried the tensors `C(X_i, a_ij)` with invariant weights `g_ij`, their sum would be the ACE product of a weighted density:

```math
\sum_j g_{ij}\, C(X_i, a_{ij}) = C\big(X_i, \textstyle\sum_j g_{ij}\, a_{ij}\big).                                      (24)
```

  Several products along one bond would give harmonics of higher degree than `l_max`; those are left out.
- *No new information.* The energy of atom `i` is still a function of its own neighbours within the cutoff; `t_ij` belongs to `i`, not to `j`. What is new is a nonlinear function per neighbour, with memory.
- *Smooth and bounded.* `t_ij` enters through a weight below 2 on `a_ij`, which vanishes at the cutoff. So (19) holds, and `|t^T|` grows at most linearly with `T`.

**Where from.** Tokens of neighbours that change from layer to layer: Point Edge Transformer (arXiv 2305.19302) and EScAIP (arXiv 2410.24169), with attention between all pairs of neighbours. States of pairs refined by the summed environment:
Allegro (without attention). Not found in three searches (28 December 2026; not a complete survey): neighbours that exchange through the ACE density and enter an ACE product, with the same parameters in every pass.

## 5. A score that stays bounded

Option `attention_score: bounded`.

**Why.** By (4) a bond that enters the cutoff gets a weight of about `f_c e^s`, with `f_c ≈ 10 (1 - r/r_c)³` near `r_c`.
That is small only while `e^s` is not large. With no other bond around, which is the worst case, the weight rises
fastest where `f_c e^s = 1/2`, with the slope

```math
\max_r \left|\frac{d\alpha}{dr}\right| \simeq \frac43\, 2^{-2/3}\, \frac{(10\, e^{s})^{1/3}}{r_c}
   = 1.81\, \frac{e^{s/3}}{r_c}.                                                                 (12)
```

For `r_c = 6 Å` this is 0.3 Å⁻¹ at `s = 0`, 1.1 Å⁻¹ at `s = 4` and 900 Å⁻¹ at `s = 24`. The energy is twice
differentiable for every `s`, but at 24 a new neighbour gets its full weight within about 1e-3 Å: a kick on every atom
involved, which no time step of a simulation resolves. Nothing in (4) limits `s`. `q·k` grows with the size of the
query and key matrices, and an optimiser that moves a matrix at a constant rate, such as Muon, keeps enlarging them.
Small models trained on MPtrj with a high learning rate had logits of 17 to 25 at the cutoff after 750 steps. The
released models have -1.6 to -3.8 there and are smooth.

**The score.** Each degree contributes the cosine of the angle between a query and a key, both slightly shortened:

```math
s_{ij}^{(n)} = \tau \sum_{l=0}^{L} p_l^{(n)}\, \langle \hat q_i^{\,l}, \hat k_{ij}^{\,l} \rangle
   + b_n(r_{ij}) - b_n(r_c) - \mathrm{softplus}(\lambda_n)\, r_{ij}, \qquad \tau = 4,             (10)
```
```math
\hat q_i^{\,l} = \frac{Q^l x_i^l}{\sqrt{\kappa_l\, \lVert Q^l\rVert^2 + |Q^l x_i^l|^2}}, \qquad
\hat k_{ij}^{\,l} = \frac{K^l a_{ij}^l}{\sqrt{\epsilon_l\, \lVert K^l\rVert^2 + |K^l a_{ij}^l|^2}}.  (11)
```

Every head has its own `Q^l`, `K^l`. They mix channels and leave the component `m` alone; `⟨·,·⟩` and `|·|` run over both,
and `‖·‖` is the Frobenius norm. `p` is a softmax over the degrees of learned numbers that start at zero. `L = 0`, or
`l_max` together with `attention_directional`; the score then includes the angular sum (6), and the matrix `M` of (7) is
not used. At degree 0, `Q^0` and `K^0` are v2's matrices, `x` and `a` stand for the LayerNorms of the scalars as in v2, and
`κ_0 = ε_0 = 1e-5`. At degree `l ≥ 1`, `κ_l = 2l+1` and `ε_l = 1e-5 (2l+1)`, for the reason given for (5): `x_i^l`
vanishes at a symmetric site, and the score has to be smooth there.

**What follows for any values of the parameters:**

- `|q̂| < 1`, `|k̂| < 1` and `Σ_l p_l = 1`, so the first term of (10) lies between `-τ` and `τ`.
- At `r = r_c` the radial terms are `-softplus(λ_n) r_c ≤ 0`. So the logit there is below `τ`, and (12) gives at most
  1.1 Å⁻¹ for `r_c = 6 Å`. Inside the cutoff the radial term is free, as in v2.
- Multiplying `Q^l` or `K^l` by a number changes nothing. The optimiser can turn these matrices but not inflate the score.
- The score is invariant under O(3), because `q̂` and `k̂` of one degree transform with the same orthogonal matrix.

Two neighbours at the same distance can still differ by a factor of `e^{2τ} ≈ 3000` in weight, so little freedom is lost.
`τ = 4` is a choice and not a fit. With this option training does not start from v2's energies, because the starting
logits differ.

## 6. Coefficients that know the central element

Option `element_coefficients: true`.

**Why.** In (3) the central element enters only through the added vector `C(Z_i)`. Everything else in the state depends on
the neighbours alone, on their elements and positions, and is the same around a sodium and a chlorine atom. So any energy
that is linear in the state gives for a dimer AB, at every distance,

```math
E_{AB}(r) = \tfrac12\, [E_{AA}(r) + E_{BB}(r)],
```

NaCl as the mean of Na2 and Cl2. Only the nets behind the state, and in the attention the query, can tell the two centres
apart. In the published ACE every coefficient belongs to a central element.

**The option** gives every order `ν` and channel a factor that depends on the central element:

```math
h_i = C(Z_i) + \sum_\nu W_\nu \left[\big(1+G_\nu(Z_i)\big) \circ B_i^{(\nu)}\right], \qquad
G_\nu(Z) = \Gamma_\nu\, x(Z).                                                                  (13)
```

`x(Z)` is the learned vector of the element, `Γ_ν` a learned matrix that starts at zero, so training starts from v2. All
components `m` of a channel share its factor, which keeps the symmetry. The bond tensors and the density stay those of
v2: the cost is one multiplication per atom. In (8) the first-order state `x_i` contains the factor of `ν = 1`.

(13) scales the channels of `B^(ν)`; it does not give every element its own matrix `W_ν(Z)`, as the published ACE does.
`attention_density: element` goes further in another direction: its factor also depends on `r_ij` and `Z_j`, and costs an
evaluation per bond.

## 7. What is exact, and the test of it

| Statement | Test |
|---|---|
| with all options off, v5 has v2's weights, energy, forces and stress | `test_without_options_v5_is_v2` |
| with any option but the bounded score and the loop of 4.1, training starts from v2's energy, forces and stress | `test_options_start_from_v2` |
| the options leave v2's initial weights and the random stream alone | `test_the_options_do_not_move_the_random_stream` |
| the code's (5) is the angular sum (6): loops over pairs of bonds, `P_1`, `P_2`, `P_3`, no harmonics | `test_bond_invariants_are_the_explicit_angular_sum` |
| the weights in the model are (4) with (7) | `test_the_softmax_is_equation_4`, `test_the_weights_are_equations_4_and_7` |
| with the bounded score they are (4) with (10) and (11) | `test_the_weights_are_equations_4_and_10` |
| the bounded score ignores the size of its matrices, and its content stays below `τ` | `test_the_bounded_score_does_not_depend_on_the_size_of_its_matrices` |
| at the cutoff no parameters give a logit above `τ` | `test_at_the_cutoff_no_weights_give_a_logit_above_the_bound` |
| the steepest slope of a leaving bond's weight is (12) | `test_how_steeply_the_weight_of_a_leaving_bond_turns_on` |
| the density in the model is (8) with (9), from explicit sums | `test_the_density_is_equations_8_and_9` |
| to lowest order `directional` adds ACE terms built from densities of degree up to `2 l_max` | `test_direction_in_the_density_is_an_ace_term_of_higher_degree` |
| the state is (13), atom by atom and channel by channel | `test_the_state_is_equation_13` |
| linear in the state, AB is the mean of AA and BB in v2, and not with (13) or with `attention_density: element` | `test_without_element_coefficients_a_mixed_dimer_is_the_mean_of_the_pure_ones` |
| `element` keeps the density a sum over bonds, but one that depends on `Z_i`; `scalar` sees the other neighbours, but no angle; `directional` sees angles | `test_what_each_level_of_the_density_weight_sees` |
| the looped model is (15) to (18), written out; the same parameters in every pass; the growth (19) up to 40 passes | `tests/test_looped_transformer.py` |
| with neighbour states it is (20) to (22), written out, and 4.1 while `M = 0` | `tests/test_neighbor_states.py` |
| rotation, reflection, inversion, translation, permutation | `test_symmetries` |
| forces and stress are derivatives of the energy | `test_forces_and_stress_are_the_energy_derivatives` |
| a bond leaves at `r_c` with energy, slope and curvature continuous | `test_a_bond_leaves_smoothly` |
| an atom's energy does not depend on atoms beyond its cutoff, also with two layers | `test_strict_locality` |
| an atom without neighbours adds its own energy and nothing else | `test_an_atom_without_neighbours` |
| weights without direction add no angular information; these do | `test_which_weights_add_angular_information`, `test_equal_neighbours_get_equal_weights_only_without_direction` |
| training gradients are finite in a perfect crystal, where every `h_i^{l≥1} = 0` | `test_a_force_loss_has_finite_gradients` |
| the heads of the electrostatics block read a state that contains these terms, and the forces stay exact | `test_the_electrostatic_heads_see_the_new_terms` |

The physical statements (symmetry, forces and stress, cutoff, locality, lone atom, gradients) are checked in the same way
for v2 with `l_max = 3`, and `tests/test_aot_lmax3.py` checks the exports of such a model.

"Same" means to the last bits: one v2 model evaluated twice on one thread already differs by 1e-16 now and then, which
is the maths library.

**The limit of the angular information.** Every directional term, in (7) and in (8), needs a state of some degree
`l ≥ 1`. At a site whose density has no component of degree `1 … l_max`, such as the centre of a perfect octahedron
with `l_max = 2`, all of them vanish and v5 is as blind as v2. Only a larger `l_max` resolves such a site.

## 8. Cost

**How the sums are ordered.** The radial functions in (2) come from a net of the distance whose last matrix `M` is
combined with the vector `x(Z_j)` of the neighbour's element. With `h(r)` the last hidden layer of that net (32 numbers,
all factors of normalisation in `M`),

```math
R_{w}(r_{ij}, Z_j) = \sum_k h_k(r_{ij})\, T_{kw}(Z_j), \qquad T_{kw}(Z) = \sum_u x_u(Z)\, M_{k,uw}.        (14)
```

`T` is the same for all neighbours of one element, so it is formed once per element and not once per bond. In the
attention `V_n` is linear, so `Σ_j α_ij V_n a_ij = V_n Σ_j α_ij a_ij`: `V_n` acts once per atom. Forces and stress are
derivatives of one energy and come from one backward pass. None of this changes a number (`tests/test_folded_sums.py`: energies,
forces, stress and all parameter gradients, to 1e-10 in double precision). A training step takes 1/6 to 1/9 of its
earlier time on a CPU and about 1/4 on an Apple GPU, with 1/3 of the memory.

**What the options cost**, relative to v2 at the size of the comparisons (one layer, 64 scalars, 16 channels). PyTorch on
two CPU threads of a Mac, 136 atoms of MPtrj, two sets of 15 repeats beside a training; the sets differ by up to 0.1.
Measured on 2026-12-25.

| Model | Parameters | Energy, forces, stress | Training step |
|---|---:|---:|---:|
| v2 | 131,877 | 1.00 | 1.00 |
| v2 with `l_max: 3` | 146,197 | 1.5 | 1.4 |
| v2 with 24 channels instead of 16 | 206,085 | 1.3 | 1.35 |
| `attention_directional: true` | 132,301 | 1.25 | 1.25 |
| `attention_score: bounded` | 131,877 | 1.05 | 1.05 |
| both | 132,283 | 1.3 | 1.3 |
| `attention_density: directional`, `attention_mode: none` | 120,929 | 1.1 | 1.1 |
| `attention_density: element`, `attention_mode: none` | 120,193 | 0.85 | 0.8 |
| v2 with `attention_mode: none` | 118,305 | 0.65 | 0.65 |

## 9. Where this comes from

Sections 3, 4 and 6 use known ideas; the sources of 4.1 and 4.2 are named there. If they enter a paper, cite:

| Part | Source |
|---|---|
| the ACE density, a cost linear in the neighbours, radial functions of both elements, coefficients for every central element | Drautz, Phys. Rev. B 99, 014104 (2019) |
| attention weights from features of degree `l > 0` | Fuchs et al., SE(3)-Transformers, arXiv 2006.10503 (2020) |
| angles in a strictly local attention | Zhang et al., DPA-1, arXiv 2208.08236 (2022) |
| the form of (5): equivariant query, bond key | TRACE v3 (July 2026); Chen et al., DeepTensorMoment, arXiv 2611.40243 (2026) |
| a bond's strength depends on its angles to the other bonds | Tersoff, Phys. Rev. B 37, 6991 (1988) |
| weighting the neighbours inside the density sums by their angular surroundings | the screening factor of MEAM; formulas in Nouranian et al., Phys. Chem. Chem. Phys. 16, 6233 (2014) |
| learned weights on equivariant features in a strictly local model | Musaelian et al., Allegro, arXiv 2204.05249 (2022) |
| attention-weighted neighbour sums enter the moments before the tensor products | DeepTensorMoment, as above |
| the weight `1 + g` around the identity | Wang et al., Residual Attention Network, arXiv 1704.06904 (2017) |
| queries and keys of fixed length, so that logits cannot grow | Henry et al., arXiv 2010.04245 (2020); Dehghani et al., arXiv 2302.05442 (2023), for large models |
| softmax attention as a source of rough energy surfaces, seen in tests of trained potentials | Liu et al., arXiv 2602.04861 (2026) |

Ours in section 5 are the turn-on law (12), the constants in (11) that scale with the matrices and keep the score smooth
at symmetric sites, and the bound that holds at the cutoff for any parameters. A short literature search on 2026-12-25
found none of the three; that is not proof that they are new.
