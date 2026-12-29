"""Neighbour lists for training: ASE (the reference) or vesin (the same edge set, ~80x faster on MPtrj).

Both return ``(i, j, S)`` with ``r_ij = x_j - x_i + S @ cell``, a full list (each pair both ways) and no self pair at
zero shift: ASE's ``neighbor_list('ijS')`` convention.  Only the ORDER of the edges differs between the two backends,
which changes the order of the model's sums and nothing else (tests/test_trace_data_neighbors.py).

vesin handles a cell that is periodic in all three directions or in none; mixed periodicity (slabs, wires) falls
back to ASE, so every structure gets the reference edge set.  It is an optional package (``pip install vesin``).
"""

import warnings

import numpy as np
from ase.neighborlist import neighbor_list

BACKENDS = ("ase", "vesin")


def _check_backend(backend):
    """Raises unless ``backend`` is known and installed."""
    if backend not in BACKENDS:
        raise ValueError(f"neighbor_backend must be one of {BACKENDS}, got {backend!r}")
    if backend == "vesin":
        try:
            import vesin  # noqa: F401
        except ImportError as error:
            raise ImportError("neighbor_backend 'vesin' needs that package (pip install vesin); 'ase' needs none and gives the "
                              "same edges, much more slowly") from error


def fastest_backend():
    """``"vesin"`` where it is installed, else ``"ase"``."""
    try:
        _check_backend("vesin")
    except ImportError:
        warnings.warn("neighbour lists come from ASE; vesin gives the same edges many times faster (pip install vesin)", stacklevel=3)
        return "ase"
    return "vesin"


def neighbor_ijS(atoms, r_max, backend="ase"):
    """``(i, j, S)`` within ``r_max`` (strict, as ASE) with the backend named; int64 arrays."""
    _check_backend(backend)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    if backend == "vesin" and (pbc.all() or not pbc.any()):
        from vesin import NeighborList

        periodic = bool(pbc.all())
        box = np.asarray(atoms.cell.array, dtype=np.float64) if periodic else np.zeros((3, 3))
        i, j, S = NeighborList(cutoff=float(r_max), full_list=True).compute(
            points=np.asarray(atoms.positions, dtype=np.float64), box=box, periodic=periodic,
            quantities="ijS", copy=True,
        )
        return np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64), np.asarray(S, dtype=np.int64)
    i, j, S = neighbor_list("ijS", atoms, r_max)
    return i, j, S
