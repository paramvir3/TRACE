"""Element vectors that start from the periodic table instead of at random.

A fresh embedding gives every element an unrelated random vector.  Whatever the model learns about magnesium then says
nothing about calcium, and with 89 elements most of them are seen rarely.  ``element_init: periodic_table`` starts the
vectors so that their products are the similarity of the elements,

    e(a) . e(b) / dim  ~  exp(-|x(a) - x(b)|^2 / (2 * 2^2)),

where ``x`` holds four properties, each in units of its spread over the elements 1 to 94: Pauling electronegativity,
covalent radius, period and group.  The random Fourier features below have exactly this product on average (Rahimi and
Recht, NIPS 2007), and entries of size 1 like the random vectors they replace.  These are starting values only: the
vectors are trained like before, and the architecture and its deployment do not change.  Describing elements by such
properties is established (for example the crystal graph network of Xie and Grossman, Phys. Rev. Lett. 120, 145301,
2018); using them to start TRACE's embedding is new here.
"""
import math

import torch

# symbol, period, group, electronegativity, covalent radius (Angstrom).  Lanthanides and actinides count as group 3.
# Electronegativity: Pauling's scale as tabulated in pymatgen 2023.8.10; He, Ne, Ar from Allen's scale (J. Am. Chem.
# Soc. 111, 9003, 1989).  Radius: Cordero et al., Dalton Trans. 2008, 2832, as tabulated in ASE 3.23; berkelium to
# lawrencium take curium's.  Elements 104 to 118 take both values from their lighter homologue.
TABLE = """
H  1  1 2.20 0.31; He 1 18 4.16 0.28; Li 2  1 0.98 1.28; Be 2  2 1.57 0.96; B  2 13 2.04 0.84
C  2 14 2.55 0.76; N  2 15 3.04 0.71; O  2 16 3.44 0.66; F  2 17 3.98 0.57; Ne 2 18 4.79 0.58
Na 3  1 0.93 1.66; Mg 3  2 1.31 1.41; Al 3 13 1.61 1.21; Si 3 14 1.90 1.11; P  3 15 2.19 1.07
S  3 16 2.58 1.05; Cl 3 17 3.16 1.02; Ar 3 18 3.24 1.06; K  4  1 0.82 2.03; Ca 4  2 1.00 1.76
Sc 4  3 1.36 1.70; Ti 4  4 1.54 1.60; V  4  5 1.63 1.53; Cr 4  6 1.66 1.39; Mn 4  7 1.55 1.39
Fe 4  8 1.83 1.32; Co 4  9 1.88 1.26; Ni 4 10 1.91 1.24; Cu 4 11 1.90 1.32; Zn 4 12 1.65 1.22
Ga 4 13 1.81 1.22; Ge 4 14 2.01 1.20; As 4 15 2.18 1.19; Se 4 16 2.55 1.20; Br 4 17 2.96 1.20
Kr 4 18 3.00 1.16; Rb 5  1 0.82 2.20; Sr 5  2 0.95 1.95; Y  5  3 1.22 1.90; Zr 5  4 1.33 1.75
Nb 5  5 1.60 1.64; Mo 5  6 2.16 1.54; Tc 5  7 1.90 1.47; Ru 5  8 2.20 1.46; Rh 5  9 2.28 1.42
Pd 5 10 2.20 1.39; Ag 5 11 1.93 1.45; Cd 5 12 1.69 1.44; In 5 13 1.78 1.42; Sn 5 14 1.96 1.39
Sb 5 15 2.05 1.39; Te 5 16 2.10 1.38; I  5 17 2.66 1.39; Xe 5 18 2.60 1.40; Cs 6  1 0.79 2.44
Ba 6  2 0.89 2.15; La 6  3 1.10 2.07; Ce 6  3 1.12 2.04; Pr 6  3 1.13 2.03; Nd 6  3 1.14 2.01
Pm 6  3 1.13 1.99; Sm 6  3 1.17 1.98; Eu 6  3 1.20 1.98; Gd 6  3 1.20 1.96; Tb 6  3 1.10 1.94
Dy 6  3 1.22 1.92; Ho 6  3 1.23 1.92; Er 6  3 1.24 1.89; Tm 6  3 1.25 1.90; Yb 6  3 1.10 1.87
Lu 6  3 1.27 1.87; Hf 6  4 1.30 1.75; Ta 6  5 1.50 1.70; W  6  6 2.36 1.62; Re 6  7 1.90 1.51
Os 6  8 2.20 1.44; Ir 6  9 2.20 1.41; Pt 6 10 2.28 1.36; Au 6 11 2.54 1.36; Hg 6 12 2.00 1.32
Tl 6 13 1.62 1.45; Pb 6 14 2.33 1.46; Bi 6 15 2.02 1.48; Po 6 16 2.00 1.40; At 6 17 2.20 1.50
Rn 6 18 2.20 1.50; Fr 7  1 0.70 2.60; Ra 7  2 0.90 2.21; Ac 7  3 1.10 2.15; Th 7  3 1.30 2.06
Pa 7  3 1.50 2.00; U  7  3 1.38 1.96; Np 7  3 1.36 1.90; Pu 7  3 1.28 1.87; Am 7  3 1.30 1.80
Cm 7  3 1.30 1.69; Bk 7  3 1.30 1.69; Cf 7  3 1.30 1.69; Es 7  3 1.30 1.69; Fm 7  3 1.30 1.69
Md 7  3 1.30 1.69; No 7  3 1.30 1.69; Lr 7  3 1.30 1.69; Rf 7  4 1.30 1.75; Db 7  5 1.50 1.70
Sg 7  6 2.36 1.62; Bh 7  7 1.90 1.51; Hs 7  8 2.20 1.44; Mt 7  9 2.20 1.41; Ds 7 10 2.28 1.36
Rg 7 11 2.54 1.36; Cn 7 12 2.00 1.32; Nh 7 13 1.62 1.45; Fl 7 14 2.33 1.46; Mc 7 15 2.02 1.48
Lv 7 16 2.00 1.40; Ts 7 17 2.20 1.50; Og 7 18 2.20 1.50
"""
LENGTH = 2.0            # similarity length in units of the spread of the properties
ELEMENT_INITS = ("random", "periodic_table")


def element_properties():
    """``(symbols, values)`` of elements 1 to 118; the columns are period, group, electronegativity, radius."""
    rows = [cell.split() for cell in TABLE.replace("\n", ";").split(";") if cell.strip()]
    return [r[0] for r in rows], torch.tensor([[float(x) for x in r[1:]] for r in rows], dtype=torch.float64)


def periodic_table_vectors(dim, generator=None):
    """``[118, dim]``: row ``Z - 1`` is the vector of element ``Z``."""
    x = element_properties()[1]
    x = (x - x[:94].mean(0)) / x[:94].std(0, unbiased=False)
    w = torch.randn(x.shape[1], dim, dtype=x.dtype, generator=generator) / LENGTH
    phase = 2.0 * math.pi * torch.rand(dim, dtype=x.dtype, generator=generator)
    return (math.sqrt(2.0) * torch.cos(x @ w + phase)).to(torch.get_default_dtype())


def init_elements(model, kind="random"):
    """Overwrite the element table ``model.emb`` of a fresh model (``element_init`` of ``train.py``).

    Row ``Z`` belongs to element ``Z``; row 0 is not an element and stays.  The vectors come from a generator of their
    own, seeded like the run, so every other weight and the random stream of the run stay as they are.
    """
    if kind not in ELEMENT_INITS:
        raise ValueError(f"element_init must be one of {', '.join(ELEMENT_INITS)}, not {kind!r}")
    if kind == "random":
        return
    weight = model.emb.weight
    vectors = periodic_table_vectors(weight.shape[1], torch.Generator().manual_seed(torch.initial_seed()))
    n = min(weight.shape[0] - 1, len(vectors))
    with torch.no_grad():
        weight[1:n + 1] = vectors[:n].to(weight)
