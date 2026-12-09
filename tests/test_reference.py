"""Comparison with the frozen reference implementation (``python/steenroder``,
version 0.1.0, Numba).

The reference lives next to this repository, in ``../python``, and is loaded
from its files under another module name; it is never installed and never
modified.  Every test here is skipped when the reference or one of its
dependencies (numba, gudhi, psutil, plotly) is not importable.

The reference returns bars as filtration positions (or values), with ``-1``
(or ``inf``) marking essential bars; both outputs are normalised to
``{dimension: sorted list of (slot 0, slot 1)}`` before comparison.
"""

import importlib.util
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import steenroder

REFERENCE_DIR = Path(__file__).resolve().parents[2] / "python"
REFERENCE_INIT = REFERENCE_DIR / "steenroder" / "__init__.py"
REFERENCE_EXAMPLES = REFERENCE_DIR / "notebooks" / "examples.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


@pytest.fixture(scope="module")
def reference():
    """The reference package, loaded as ``steenroder_reference``."""
    if not REFERENCE_INIT.exists():
        pytest.skip(f"reference implementation not found at {REFERENCE_DIR}")
    for dependency in ("numba", "gudhi", "psutil", "plotly"):
        pytest.importorskip(dependency)
    return _load("steenroder_reference", REFERENCE_INIT)


@pytest.fixture(scope="module")
def examples(reference):
    """The example filtrations of the reference notebooks (RP^n, CP^2).

    ``examples.py`` does ``from steenroder import ...``; the name is pointed
    at the reference while it is imported, then restored.
    """
    if not REFERENCE_EXAMPLES.exists():
        pytest.skip(f"reference examples not found at {REFERENCE_EXAMPLES}")
    saved = sys.modules["steenroder"]
    sys.modules["steenroder"] = reference
    try:
        return _load("steenroder_reference_examples", REFERENCE_EXAMPLES)
    finally:
        sys.modules["steenroder"] = saved


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def _is_essential_marker(x):
    return x == -1 or math.isinf(x)


def normalize_reference(barcode, absolute):
    """Reference rows are ``(death, birth)`` when relative (essential death
    in slot 0) and ``(birth, death)`` when absolute (essential death in
    slot 1)."""
    out = {}
    for d, arr in enumerate(barcode):
        bars = []
        for row in arr:
            a, b = float(row[0]), float(row[1])
            if absolute:
                bars.append((a, math.inf if _is_essential_marker(b) else b))
            else:
                bars.append((-math.inf if _is_essential_marker(a) else a, b))
        if bars:
            out[d] = sorted(bars)
    return out


def normalize_ours(barcode, absolute):
    """Essential bars become ``(-inf, a)`` when relative, ``(a, inf)`` when
    absolute; finite bars are ``(lower, upper)`` in both."""
    finites, infinites = barcode
    out = {}
    for d in range(len(finites)):
        bars = [(float(a), float(b)) for a, b in finites[d]]
        for a in infinites[d]:
            bars.append((float(a), math.inf) if absolute else (-math.inf, float(a)))
        if bars:
            out[d] = sorted(bars)
    return out


def assert_close(ours, theirs, atol):
    assert set(ours) == set(theirs), f"dimensions differ: {sorted(ours)} vs {sorted(theirs)}"
    for d in ours:
        assert len(ours[d]) == len(theirs[d]), f"dim {d}: {len(ours[d])} vs {len(theirs[d])} bars"
        for (a0, a1), (b0, b1) in zip(ours[d], theirs[d]):
            for x, y in ((a0, b0), (a1, b1)):
                assert math.isinf(x) == math.isinf(y), f"dim {d}: {(a0, a1)} vs {(b0, b1)}"
                if not math.isinf(x):
                    assert abs(x - y) <= atol, f"dim {d}: {(a0, a1)} vs {(b0, b1)}"


# ---------------------------------------------------------------------------
# Small complexes, positions as values (exact comparison)
# ---------------------------------------------------------------------------

def _cases(reference, examples):
    cone, suspension = reference.cone, reference.suspension
    s2_s4 = reference.wedge(reference.sphere(2), reference.sphere(4))
    return {
        "RP2": (1, examples.rp2, False),
        "RP2-abs": (1, examples.rp2, True),
        "RP3": (1, examples.rp3, False),
        "RP3-abs": (1, examples.rp3, True),
        "RP4": (1, examples.rp4, False),
        "RP4-abs": (1, examples.rp4, True),
        "cone(RP2)": (1, cone(examples.rp2), False),
        "cone(RP2)-abs": (1, cone(examples.rp2), True),
        "cone(RP3)": (1, cone(examples.rp3), False),
        "cone(RP3)-abs": (1, cone(examples.rp3), True),
        "Sus(RP2)": (1, suspension(examples.rp2), False),
        "Sus(RP3)": (1, suspension(examples.rp3), False),
        "CP2": (2, examples.cp2, False),
        "S2vS4": (2, s2_s4, False),
        "Sus(CP2)": (2, suspension(examples.cp2), False),
        "Sus(S2vS4)": (2, suspension(s2_s4), False),
        "CSus(CP2)-abs": (2, cone(suspension(examples.cp2)), True),
        "CSus(S2vS4)-abs": (2, cone(suspension(s2_s4)), True),
    }


CASE_NAMES = [
    "RP2", "RP2-abs", "RP3", "RP3-abs", "RP4", "RP4-abs",
    "cone(RP2)", "cone(RP2)-abs", "cone(RP3)", "cone(RP3)-abs",
    "Sus(RP2)", "Sus(RP3)",
    "CP2", "S2vS4", "Sus(CP2)", "Sus(S2vS4)",
    "CSus(CP2)-abs", "CSus(S2vS4)-abs",
]


@pytest.fixture(scope="module")
def cases(reference, examples):
    built = _cases(reference, examples)
    assert sorted(built) == sorted(CASE_NAMES)
    return built


@pytest.mark.parametrize("name", CASE_NAMES)
def test_matches_reference_on_positions(reference, cases, name):
    k, filtration, absolute = cases[name]
    ref_ordinary, ref_steenrod = reference.barcodes(k, filtration, absolute=absolute)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ordinary, steenrod = steenroder.barcodes(k, filtration, absolute=absolute)
    assert normalize_ours(ordinary, absolute) == normalize_reference(ref_ordinary, absolute)
    assert normalize_ours(steenrod, absolute) == normalize_reference(ref_steenrod, absolute)


# ---------------------------------------------------------------------------
# Flat Klein bottle, Rips filtration with real filtration values
# ---------------------------------------------------------------------------

def _flat_klein_distance_matrix(num=10):
    """Distance matrix of a num x num grid on the flat Klein bottle."""
    from scipy.spatial.distance import squareform

    grid = np.linspace(0, 1, num, endpoint=False)
    square = np.array([(x, y) for x in grid for y in grid])
    n = len(square)
    squares = np.tile(square.T, 9).T
    squares[n:2 * n] += [0, 1]
    squares[2 * n:3 * n] += [0, -1]
    squares[3 * n:4 * n] += [1, 0]
    squares[3 * n:4 * n, 1] *= -1
    squares[3 * n:4 * n] += [0, 1]
    squares[4 * n:5 * n] += [-1, 0]
    squares[4 * n:5 * n, 1] *= -1
    squares[4 * n:5 * n] += [0, 1]
    squares[5 * n:6 * n] = squares[3 * n:4 * n] + [0, 1]
    squares[6 * n:7 * n] = squares[3 * n:4 * n] + [0, -1]
    squares[7 * n:8 * n] = squares[4 * n:5 * n] + [0, 1]
    squares[8 * n:9 * n] = squares[4 * n:5 * n] + [0, -1]

    condensed = np.empty((n * (n - 1)) // 2, dtype=np.float64)
    pos = 0
    for i in range(n):
        for j in range(i + 1, n):
            condensed[pos] = np.min(np.sum((squares[j::n, :] - square[i]) ** 2, axis=1))
            pos += 1
    return squareform(np.sqrt(condensed).astype(np.float32))


def _collapsed_rips(dm, max_edge_length, max_dimension):
    """Rips complex with iterated edge collapse, as in the reference."""
    from gudhi import RipsComplex

    st = RipsComplex(distance_matrix=dm, max_edge_length=max_edge_length) \
        .create_simplex_tree(max_dimension=1)
    previous = st.num_simplices()
    while True:
        st.collapse_edges()
        current = st.num_simplices()
        if current == previous:
            break
        previous = current
    st.expansion(max_dimension)
    return st


@pytest.fixture(scope="module")
def flat_klein_dm(reference):
    pytest.importorskip("scipy")
    return _flat_klein_distance_matrix()


@pytest.mark.parametrize("max_edge_length, absolute", [(0.3, False), (None, True)],
                         ids=["R=0.3-relative", "no-threshold-absolute"])
def test_matches_reference_on_flat_klein(reference, flat_klein_dm, max_edge_length, absolute):
    if max_edge_length is None:
        max_edge_length = float(np.max(flat_klein_dm))
    st = _collapsed_rips(flat_klein_dm, max_edge_length, 3)
    pairs = list(st.get_filtration())
    filtration = [tuple(simplex) for simplex, _ in pairs]
    values = np.asarray([value for _, value in pairs], dtype=np.float32)

    ref_ordinary, ref_steenrod = reference.barcodes(
        1, filtration, filtration_values=values, absolute=absolute,
        return_filtration_values=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ordinary, steenrod = steenroder.barcodes(1, filtration, values, absolute=absolute)

    assert_close(normalize_ours(ordinary, absolute),
                 normalize_reference(ref_ordinary, absolute), atol=1e-4)
    assert_close(normalize_ours(steenrod, absolute),
                 normalize_reference(ref_steenrod, absolute), atol=1e-4)


def test_rips_barcodes_matches_reference_on_flat_klein(reference, flat_klein_dm):
    """``rips_barcodes`` builds the complex as the reference does, with
    iterated edge collapse, and returns the same barcodes."""
    ref_ordinary, ref_steenrod = reference.rips_barcodes(
        flat_klein_dm, max_edge_length=0.3, distance_matrix=True, k=1,
        max_simplex_dimension=3)
    ordinary, steenrod = steenroder.rips_barcodes(
        1, distance_matrix=flat_klein_dm, max_edge_length=0.3, max_dimension=3)
    assert_close(normalize_ours(ordinary, False),
                 normalize_reference(ref_ordinary, False), atol=1e-4)
    assert_close(normalize_ours(steenrod, False),
                 normalize_reference(ref_steenrod, False), atol=1e-4)


# ---------------------------------------------------------------------------
# Filtration constructors
# ---------------------------------------------------------------------------

def test_constructors_match_reference(reference, examples):
    """The constructors return the filtrations of 0.1.0, simplex by simplex.

    The reference shuffles the list it is given, so it gets copies.
    """
    for name in ["top_rp2", "top_rp3", "top_rp4", "top_cp2"]:
        top = [tuple(s) for s in getattr(examples, name)]
        ours = steenroder.make_filtration(steenroder.make_simplices(top))
        theirs = reference.make_filtration(list(reference.make_simplices(top)))
        assert ours == theirs, name
    for n in range(4):
        assert steenroder.sphere(n) == reference.sphere(n)
    s1, s2 = reference.sphere(1), reference.sphere(2)
    assert steenroder.cone(s2) == reference.cone(list(s2))
    assert steenroder.suspension(s1) == reference.suspension(list(s1))
    assert steenroder.wedge(s1, s2) == reference.wedge(list(s1), list(s2))
