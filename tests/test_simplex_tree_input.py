"""Simplex trees as input, and the Rips entry point.

The package relies on stock GUDHI semantics only: ``get_filtration()``
yielding ``(simplex, filtration_value)`` pairs in filtration order.  The cases
marked ``requires_gudhi_package`` run with any GUDHI, including a release
from PyPI; they are skipped when GUDHI is not installed.
"""

import sys
import warnings

import numpy as np
import pytest

import steenroder

from conftest import cone_cp2, requires_gudhi, requires_gudhi_package, rp2


def _equal(result_a, result_b):
    for barcode_a, barcode_b in zip(result_a, result_b):
        for part_a, part_b in zip(barcode_a, barcode_b):
            if len(part_a) != len(part_b):
                return False
            for a, b in zip(part_a, part_b):
                if a.shape != b.shape or not np.array_equal(a, b):
                    return False
    return True


class FakeSimplexTree:
    """The only thing needed from a simplex tree: get_filtration()."""

    def __init__(self, simplices, values):
        self._pairs = list(zip(simplices, values))

    def get_filtration(self):
        # A generator of (list, float) pairs, as in GUDHI.
        return ((list(reversed(s)), v) for s, v in self._pairs)


def _gudhi_tree(simplices, values):
    from gudhi import SimplexTree
    st = SimplexTree()
    for simplex, value in zip(simplices, values):
        st.insert(list(simplex), filtration=float(value))
    return st


def _noisy_circle(n=40, seed=0):
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, n)
    return np.c_[np.cos(angles), np.sin(angles)] + rng.normal(0, 0.05, (n, 2))


# ---------------------------------------------------------------------------
# Duck-typed simplex trees (no GUDHI needed)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("entry", ["barcodes", "barcodes_from_simplex_tree"])
def test_duck_typed_tree(entry):
    simplices, values = cone_cp2()
    expected = steenroder.barcodes(2, simplices, values, max_dim=4)
    tree = FakeSimplexTree(simplices, values)
    assert _equal(expected, getattr(steenroder, entry)(2, tree, max_dim=4))


def test_tree_with_filtration_values_is_an_error():
    tree = FakeSimplexTree(*rp2())
    with pytest.raises(ValueError, match="filtration_values must not be given"):
        steenroder.barcodes(1, tree, [0.0] * 31)


def test_barcodes_from_simplex_tree_rejects_other_objects():
    with pytest.raises(TypeError, match="get_filtration"):
        steenroder.barcodes_from_simplex_tree(1, [(0,), (1,), (0, 1)])


def test_tree_input_is_validated():
    class Broken:
        def get_filtration(self):
            return iter([([0], 0.0), ([0, 1], 1.0)])     # vertex 1 is missing
    with pytest.raises(ValueError, match="closed under faces"):
        steenroder.barcodes(1, Broken())

    class Decreasing:
        def get_filtration(self):
            return iter([([0], 1.0), ([1], 0.0)])
    with pytest.raises(ValueError, match="non-decreasing"):
        steenroder.barcodes(1, Decreasing())

    class NotPairs:
        def get_filtration(self):
            return iter([[0], [1]])
    with pytest.raises(TypeError, match="pairs"):
        steenroder.barcodes(1, NotPairs())


@pytest.mark.parametrize("entry", ["barcodes", "barcodes_from_simplex_tree"])
def test_tree_warning_points_at_the_caller(entry):
    tree = FakeSimplexTree(*rp2())
    with pytest.warns(UserWarning, match="duality condition") as record:
        getattr(steenroder, entry)(1, tree, absolute=True)
    assert len(record) == 1
    assert record[0].filename == __file__


# ---------------------------------------------------------------------------
# Stock GUDHI objects
# ---------------------------------------------------------------------------

@requires_gudhi_package
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("entry", ["barcodes", "barcodes_from_simplex_tree"])
def test_gudhi_simplex_tree_equals_list_input(entry, absolute):
    """A gudhi.SimplexTree and the list of its simplices give the same bars."""
    simplices, values = cone_cp2()
    st = _gudhi_tree(simplices, values)
    expected = steenroder.barcodes(2, simplices, values, absolute=absolute)
    assert _equal(expected, getattr(steenroder, entry)(2, st, absolute=absolute))


@requires_gudhi_package
def test_gudhi_rips_tree_with_tied_values_equals_list_input():
    """A Rips filtration has many simplices at equal values; the tree and
    the list read off get_filtration() must agree."""
    from gudhi import RipsComplex
    st = RipsComplex(points=_noisy_circle(), max_edge_length=1.2) \
        .create_simplex_tree(max_dimension=3)
    pairs = list(st.get_filtration())
    simplices = [s for s, _ in pairs]
    values = [v for _, v in pairs]
    assert len(simplices) > 1000
    assert _equal(steenroder.barcodes(1, simplices, values, max_dim=2),
                  steenroder.barcodes(1, st, max_dim=2))


@requires_gudhi_package
def test_gudhi_tree_with_invalid_filtration_is_rejected():
    """assign_filtration can leave a face above its coface; GUDHI then lists
    the coface first.  The input is refused instead of giving wrong bars."""
    st = _gudhi_tree([(0,), (1,), (0, 1)], [0.0, 0.0, 1.0])
    st.assign_filtration([1], 5.0)
    with pytest.raises(ValueError):
        steenroder.barcodes(1, st)


@requires_gudhi_package
def test_gudhi_tree_is_not_modified():
    st = _gudhi_tree(*rp2())
    before = list(st.get_filtration())
    steenroder.barcodes(1, st)
    assert list(st.get_filtration()) == before


# ---------------------------------------------------------------------------
# rips_barcodes
# ---------------------------------------------------------------------------

def _without_empty_bars(result):
    """The barcodes with the bars of length zero removed, finite bars
    sorted; the form in which an edge collapse leaves barcodes unchanged."""
    out = []
    for finites, infinites in result:
        finites = [np.asarray(sorted(map(tuple, f[f[:, 0] != f[:, 1]])),
                              dtype=float).reshape(-1, 2) for f in finites]
        infinites = [np.sort(i) for i in infinites]
        out.append((finites, infinites))
    return out


@requires_gudhi_package
def test_rips_barcodes_from_points():
    from gudhi import RipsComplex
    points = _noisy_circle()
    st = RipsComplex(points=points, max_edge_length=1.2).create_simplex_tree(max_dimension=2)
    expected = steenroder.barcodes(1, st, max_dim=1)
    result = steenroder.rips_barcodes(1, points, max_edge_length=1.2, max_dimension=2,
                                      max_dim=1, collapse_edges=False)
    assert _equal(expected, result)
    (_, infinites), _ = result
    assert len(infinites[0]) == 1          # one connected component


@requires_gudhi_package
@pytest.mark.parametrize("k", [1, 2])
def test_rips_barcodes_edge_collapse_keeps_the_barcodes(k):
    from gudhi import RipsComplex
    points = np.r_[_noisy_circle(30, seed=1), _noisy_circle(30, seed=2) * 0.5 + 3]
    kwargs = dict(max_edge_length=1.5, max_dimension=3, max_dim=2)
    collapsed = steenroder.rips_barcodes(k, points, **kwargs)
    full = steenroder.rips_barcodes(k, points, collapse_edges=False, **kwargs)
    assert _equal(_without_empty_bars(collapsed), _without_empty_bars(full))
    st = RipsComplex(points=points, max_edge_length=1.5).create_simplex_tree(max_dimension=1)
    st.collapse_edges()
    assert st.num_simplices() < RipsComplex(
        points=points, max_edge_length=1.5).create_simplex_tree(max_dimension=1).num_simplices()


@requires_gudhi_package
def test_rips_barcodes_from_distance_matrix():
    points = _noisy_circle()
    dm = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    from_points = steenroder.rips_barcodes(1, points, max_edge_length=1.2, max_dimension=2)
    from_matrix = steenroder.rips_barcodes(1, distance_matrix=dm, max_edge_length=1.2,
                                           max_dimension=2)
    for barcode_a, barcode_b in zip(from_points, from_matrix):
        for part_a, part_b in zip(barcode_a, barcode_b):
            for a, b in zip(part_a, part_b):
                assert a.shape == b.shape
                assert np.allclose(a, b)


@requires_gudhi_package
def test_rips_barcodes_absolute_warns_at_the_caller():
    points = _noisy_circle()
    with pytest.warns(UserWarning, match="duality condition") as record:
        steenroder.rips_barcodes(1, points, max_edge_length=0.5, max_dimension=2,
                                 collapse_edges=False, absolute=True)
    assert record[0].filename == __file__


def test_rips_barcodes_argument_checks():
    points = _noisy_circle(10)
    with pytest.raises(ValueError, match="exactly one"):
        steenroder.rips_barcodes(1, max_dimension=2)
    with pytest.raises(ValueError, match="exactly one"):
        steenroder.rips_barcodes(1, points, distance_matrix=np.zeros((10, 10)), max_dimension=2)
    with pytest.raises(TypeError):
        steenroder.rips_barcodes(1, points)                  # max_dimension is required
    with pytest.raises(TypeError):
        steenroder.rips_barcodes(1, points, None, 1.0, 2)    # keyword-only
    with pytest.raises(ValueError, match="max_dimension"):
        steenroder.rips_barcodes(1, points, max_dimension=-1)


def test_rips_barcodes_without_gudhi_raises_import_error(monkeypatch):
    """With GUDHI absent, the error says how to install it."""
    monkeypatch.setitem(sys.modules, "gudhi", None)    # makes ``import gudhi`` fail
    with pytest.raises(ImportError, match=r'pip install "steenroder\[gudhi\]"'):
        steenroder.rips_barcodes(1, _noisy_circle(10), max_dimension=2)


# ---------------------------------------------------------------------------
# Against GUDHI's own method, when the build has it
# ---------------------------------------------------------------------------

@requires_gudhi
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("absolute", [False, True])
def test_gudhi_simplex_tree_matches_gudhi_method(absolute):
    st = _gudhi_tree(*cone_cp2())
    ours = steenroder.barcodes(2, st, absolute=absolute)
    theirs = st.compute_steenrod_barcodes(k=2, absolute=absolute)
    assert _equal(ours, theirs)


@requires_gudhi
def test_gudhi_rips_tree_matches_gudhi_method():
    from gudhi import RipsComplex
    st = RipsComplex(points=_noisy_circle(), max_edge_length=1.2) \
        .create_simplex_tree(max_dimension=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for absolute in (False, True):
            ours = steenroder.barcodes(1, st, absolute=absolute, max_dim=2)
            theirs = st.compute_steenrod_barcodes(k=1, absolute=absolute, max_dim=2)
            assert _equal(ours, theirs)


@requires_gudhi_package
def test_absolute_ordinary_barcode_matches_gudhi_persistence():
    """With absolute=True the ordinary barcode is GUDHI's persistence, mod 2."""
    from gudhi import RipsComplex
    st = RipsComplex(points=_noisy_circle(), max_edge_length=1.2) \
        .create_simplex_tree(max_dimension=3)
    st.compute_persistence(homology_coeff_field=2, min_persistence=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (finites, infinites), _ = steenroder.barcodes(1, st, absolute=True, max_dim=2)
    for d in range(3):
        theirs = st.persistence_intervals_in_dimension(d).reshape(-1, 2)
        finite = np.isfinite(theirs[:, 1])
        assert sorted(map(tuple, theirs[finite])) == sorted(map(tuple, finites[d]))
        assert np.array_equal(np.sort(theirs[~finite, 0]), np.sort(infinites[d]))
