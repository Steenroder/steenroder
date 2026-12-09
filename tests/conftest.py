"""Shared fixtures: complexes and barcode providers.

A *provider* computes ``(ordinary, steenrod)`` from a list of simplices and
their filtration values.  Two are known:

``steenroder``
    this package, always present;
``gudhi``
    ``gudhi.SimplexTree.compute_steenrod_barcodes``, used when a GUDHI build
    with the Steenrod_persistence module is importable.

Both are built from the same C++ headers and must return equal arrays.
"""

from itertools import combinations

import numpy as np
import pytest

import steenroder


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------

def _steenroder_provider(simplices, values, k, **kwargs):
    return steenroder.barcodes(k, simplices, values, **kwargs)


def _gudhi_simplex_tree(simplices, values):
    from gudhi import SimplexTree
    st = SimplexTree()
    for simplex, value in zip(simplices, values):
        st.insert(list(simplex), filtration=float(value))
    return st


def _gudhi_provider(simplices, values, k, **kwargs):
    return _gudhi_simplex_tree(simplices, values).compute_steenrod_barcodes(k=k, **kwargs)


def gudhi_available():
    """True when GUDHI is importable and has ``compute_steenrod_barcodes``."""
    try:
        from gudhi import SimplexTree
    except ImportError:
        return False
    return hasattr(SimplexTree, "compute_steenrod_barcodes")


PROVIDERS = {"steenroder": _steenroder_provider}
if gudhi_available():
    PROVIDERS["gudhi"] = _gudhi_provider


@pytest.fixture(params=sorted(PROVIDERS))
def provider(request):
    """Callable ``(simplices, values, k, **kwargs) -> (ordinary, steenrod)``."""
    return PROVIDERS[request.param]


requires_gudhi = pytest.mark.skipif(
    not gudhi_available(),
    reason="no GUDHI build with compute_steenrod_barcodes is importable",
)


def gudhi_importable():
    """True when any GUDHI, such as a release from PyPI, is importable.

    The names are imported, not just the module: with ``tests/`` on the path,
    a bare ``import gudhi`` also succeeds on the directory ``tests/gudhi``.
    """
    try:
        from gudhi import RipsComplex, SimplexTree  # noqa: F401
    except ImportError:
        return False
    return True


# For cases that use GUDHI only to build complexes (stock API: SimplexTree,
# RipsComplex, get_filtration) and do not need compute_steenrod_barcodes.
requires_gudhi_package = pytest.mark.skipif(
    not gudhi_importable(), reason="GUDHI is not installed")


# ---------------------------------------------------------------------------
# Complexes
# ---------------------------------------------------------------------------

def all_faces(tops):
    """All faces (as sorted tuples) of a list of top simplices."""
    faces = set()
    for s in tops:
        for d in range(len(s)):
            for f in combinations(s, d + 1):
                faces.add(tuple(sorted(f)))
    return faces


def by_dim_then_lex(faces):
    """Order faces by (dimension, lexicographic): a valid filtration order."""
    return sorted(faces, key=lambda f: (len(f), f))


# Minimal triangulation of RP^2: 6 vertices, 15 edges, 10 triangles.
# H^*(RP^2; F_2) = F_2 in degrees 0, 1, 2 and Sq^1: H^1 -> H^2 is an isomorphism.
RP2_TOP = [
    [1, 2, 4], [2, 3, 4], [1, 3, 5], [2, 3, 5], [1, 4, 5],
    [1, 2, 6], [1, 3, 6], [3, 4, 6], [2, 5, 6], [4, 5, 6],
]

# 9-vertex Kuehnel-Banchoff triangulation of CP^2 (36 top 4-simplices).
# Reference: Kuehnel & Banchoff, Math. Intelligencer 5(3), 1983.
CP2_TOP = (
    (1, 2, 4, 5, 6), (2, 3, 5, 6, 4), (3, 1, 6, 4, 5),
    (1, 2, 4, 5, 9), (2, 3, 5, 6, 7), (3, 1, 6, 4, 8),
    (2, 3, 6, 4, 9), (3, 1, 4, 5, 7), (1, 2, 5, 6, 8),
    (3, 1, 5, 6, 9), (1, 2, 6, 4, 7), (2, 3, 4, 5, 8),
    (4, 5, 7, 8, 9), (5, 6, 8, 9, 7), (6, 4, 9, 7, 8),
    (4, 5, 7, 8, 3), (5, 6, 8, 9, 1), (6, 4, 9, 7, 2),
    (5, 6, 9, 7, 3), (6, 4, 7, 8, 1), (4, 5, 8, 9, 2),
    (6, 4, 8, 9, 3), (4, 5, 9, 7, 1), (5, 6, 7, 8, 2),
    (7, 8, 1, 2, 3), (8, 9, 2, 3, 1), (9, 7, 3, 1, 2),
    (7, 8, 1, 2, 6), (8, 9, 2, 3, 4), (9, 7, 3, 1, 5),
    (8, 9, 3, 1, 6), (9, 7, 1, 2, 4), (7, 8, 2, 3, 5),
    (9, 7, 2, 3, 6), (7, 8, 3, 1, 4), (8, 9, 1, 2, 5),
)
CONE_V = 10    # new vertex not in CP^2
N_CP2 = 255    # number of faces of the CP^2 triangulation


def rp2():
    """RP^2 with filtration values 0, 1, 2, ... in (dim, lex) order."""
    simplices = by_dim_then_lex(all_faces(RP2_TOP))
    return simplices, [float(i) for i in range(len(simplices))]


def cone_cp2():
    """Cone on CP^2 with integer filtration values.

    The CP^2 faces, in (dim, lex) order, get the values 0..254.  The cone
    simplices (each CP^2 face joined with CONE_V, plus CONE_V alone; 256 in
    total), in (dim, lex) order, get the values 255..510.
    """
    cp2_faces = all_faces(CP2_TOP)
    assert len(cp2_faces) == N_CP2
    cone_faces = {tuple(sorted(list(f) + [CONE_V])) for f in cp2_faces}
    cone_faces.add((CONE_V,))
    assert len(cone_faces) == 256
    simplices = by_dim_then_lex(cp2_faces) + by_dim_then_lex(cone_faces)
    return simplices, [float(i) for i in range(len(simplices))]


COMPLEXES = {"RP2": rp2, "CCP2": cone_cp2}


# ---------------------------------------------------------------------------
# Array helpers
# ---------------------------------------------------------------------------

def sort_rows(arr):
    """Sort a barcode array by whole rows, keeping duplicates."""
    arr = np.asarray(arr)
    if arr.ndim == 1 or arr.size == 0:
        return np.sort(arr, axis=0)
    return arr[np.lexsort(arr.T[::-1])]


def per_dim_equal(a, b):
    """True if two per-dim lists of arrays are equal up to row order."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        x = np.asarray(x)
        y = np.asarray(y)
        if x.shape != y.shape:
            return False
        if x.size and not np.array_equal(sort_rows(x), sort_rows(y)):
            return False
    return True


def count_rows(per_dim):
    """Total number of bars across all dimensions."""
    return sum(arr.shape[0] for arr in per_dim)
