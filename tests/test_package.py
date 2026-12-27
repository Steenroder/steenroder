"""Cases specific to the ``steenroder`` package: input handling, validation
and the simplex-tree entry point."""

import subprocess
import sys
import warnings

import numpy as np
import pytest

import steenroder

from conftest import cone_cp2, rp2

CIRCLE = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]


def _equal(result_a, result_b):
    for barcode_a, barcode_b in zip(result_a, result_b):
        for part_a, part_b in zip(barcode_a, barcode_b):
            if len(part_a) != len(part_b):
                return False
            for a, b in zip(part_a, part_b):
                if a.shape != b.shape or not np.array_equal(a, b):
                    return False
    return True


def test_version():
    assert steenroder.__version__ == "1.0.0"


def test_does_not_import_gudhi():
    """The package must work without GUDHI and must never import it."""
    code = ("import sys, steenroder; "
            "steenroder.barcodes(1, [(0,), (1,), (0, 1)]); "
            "assert 'gudhi' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)


# ---------------------------------------------------------------------------
# Classes born after every simplex of the dimension below the target
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("absolute", [False, True])
def test_no_square_of_a_class_of_degree_below_k(absolute):
    """Sq^2 vanishes on classes of degree 0 and 1.  The class of the edge
    (4, 5) is born after every triangle and that of the vertex 6 after
    every edge; 0.1.0 returned a Sq^2 bar for each."""
    filtration = [(0,), (1,), (2,), (3,), (0, 1), (0, 2), (1, 2), (0, 3),
                  (1, 3), (2, 3), (0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3),
                  (0, 1, 2, 3), (4,), (5,), (4, 5), (6,)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ordinary, steenrod = steenroder.barcodes(2, filtration,
                                                 absolute=absolute)
    finites, infinites = steenrod
    assert [len(bars) for bars in finites] == [0, 0, 0, 0]
    assert [len(bars) for bars in infinites] == [0, 0, 0, 0]


@pytest.mark.parametrize("absolute", [False, True])
def test_no_essential_square_when_every_class_is_born_late(absolute):
    """A tetrahedron at value 0, a vertex at 1, an edge at 2.  The bars of
    degree 1 inside the tetrahedron have length zero and are dropped, so the
    only class of degree 1 left is that of the last edge, born after every
    triangle; 0.1.0 returned an essential Sq^2 bar in degree 3 for it."""
    tetrahedron = [(0,), (1,), (2,), (3,), (0, 1), (0, 2), (0, 3), (1, 2),
                   (1, 3), (2, 3), (0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3),
                   (0, 1, 2, 3)]
    filtration = tetrahedron + [(4,), (3, 4)]
    values = [0.0] * len(tetrahedron) + [1.0, 2.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ordinary, steenrod = steenroder.barcodes(2, filtration, values,
                                                 absolute=absolute)
    finites, infinites = steenrod
    assert [len(bars) for bars in finites] == [0, 0, 0, 0]
    assert [len(bars) for bars in infinites] == [0, 0, 0, 0]


def test_steenrod_bars_lie_inside_ordinary_bars():
    """The image of Sq^k is a submodule: at every position its rank is at
    most that of the ordinary barcode, in every degree."""
    filtration = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2), (3,)]
    for k in (1, 2, 3):
        (fin, inf), (st_fin, st_inf) = steenroder.barcodes(k, filtration)
        for d in range(len(fin)):
            for position in range(len(filtration)):
                def alive(finite, infinite):
                    return (sum(a <= position < b for a, b in finite[d])
                            + sum(position < b for b in infinite[d]))
                assert alive(st_fin, st_inf) <= alive(fin, inf)


# ---------------------------------------------------------------------------
# Input forms
# ---------------------------------------------------------------------------

def test_positions_are_the_default_values():
    """Without filtration_values, bars are expressed in filtration positions."""
    ordinary, steenrod = steenroder.barcodes(1, CIRCLE)
    fin, inf = ordinary
    assert inf[0].tolist() == [0.0]          # the component of vertex 0
    assert inf[1].tolist() == [5.0]          # the cycle closed by the last edge
    assert sorted(map(tuple, fin[1].tolist())) == [(1.0, 3.0), (2.0, 4.0)]
    assert _equal((ordinary, steenrod),
                  steenroder.barcodes(1, CIRCLE, [0, 1, 2, 3, 4, 5]))


def test_filtration_values_are_used_and_zero_length_bars_dropped():
    values = [0.0, 0.0, 0.0, 0.5, 0.5, 2.0]
    (fin, inf), _ = steenroder.barcodes(1, CIRCLE, values)
    assert inf[0].tolist() == [0.0]
    assert inf[1].tolist() == [2.0]
    assert sorted(map(tuple, fin[1].tolist())) == [(0.0, 0.5), (0.0, 0.5)]

    # All simplices at the same value: every finite bar has length zero.
    (fin, inf), _ = steenroder.barcodes(1, CIRCLE, [1.0] * 6)
    assert sum(len(a) for a in fin) == 0
    assert inf[0].tolist() == [1.0] and inf[1].tolist() == [1.0]


@pytest.mark.parametrize("convert", [
    list,
    tuple,
    lambda s: tuple(reversed(s)),          # vertex order is irrelevant
    frozenset,
    lambda s: np.array(s, dtype=np.int64),
    lambda s: [np.int32(v) for v in s],
], ids=["list", "tuple", "reversed", "frozenset", "ndarray", "numpy-scalars"])
def test_simplex_container_types(convert):
    simplices, values = rp2()
    expected = steenroder.barcodes(1, simplices, values)
    assert _equal(expected, steenroder.barcodes(1, [convert(s) for s in simplices], values))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
def test_filtration_values_array_types(dtype):
    simplices, values = rp2()
    expected = steenroder.barcodes(1, simplices, values)
    assert _equal(expected, steenroder.barcodes(1, simplices, np.asarray(values, dtype=dtype)))
    assert _equal(expected, steenroder.barcodes(1, iter(simplices), tuple(values)))


@pytest.mark.parametrize("n_jobs", [-1, 1, 2, 4])
def test_n_jobs_is_accepted_and_does_not_change_the_result(n_jobs):
    """n_jobs is accepted whether or not the build uses TBB."""
    simplices, values = cone_cp2()
    expected = steenroder.barcodes(2, simplices, values)
    assert _equal(expected, steenroder.barcodes(2, simplices, values, n_jobs=n_jobs))


def test_filtration_may_be_a_one_shot_iterable():
    simplices, values = rp2()
    expected = steenroder.barcodes(1, simplices, values)
    assert _equal(expected, steenroder.barcodes(1, (s for s in simplices), values))
    assert _equal(steenroder.barcodes(1, simplices),
                  steenroder.barcodes(1, (list(s) for s in simplices)))


def test_keyword_only_options():
    with pytest.raises(TypeError):
        steenroder.barcodes(1, CIRCLE, None, True)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs, match", [
    (dict(k=-1, filtration=CIRCLE), "k must be a non-negative integer"),
    (dict(k=1, filtration=CIRCLE, max_dim=-1), "max_dim must be None or a non-negative integer"),
    (dict(k=1, filtration=[(0,), (0, 1)]), "closed under faces"),
    (dict(k=1, filtration=[(0,), (0, 1), (1,)]), "comes before its face"),
    (dict(k=1, filtration=[(0,), (1,), (2,), (0, 1), (0, 2), (0, 1, 2)]), r"face \(1, 2\)"),
    (dict(k=1, filtration=[(0,), (1,), (0, 1), (1, 0)]), "appears twice"),
    (dict(k=1, filtration=[(0,), (0, 0)]), "repeated vertex"),
    (dict(k=1, filtration=[(0,), ()]), "is empty"),
    (dict(k=1, filtration=CIRCLE, filtration_values=[0, 1, 2, 3, 2, 5]), "non-decreasing"),
    (dict(k=1, filtration=CIRCLE, filtration_values=[0, 1]), "2 entries"),
    (dict(k=1, filtration=CIRCLE, filtration_values=[0, 1, 2, float("nan"), 4, 5]), "NaN"),
    (dict(k=1, filtration=CIRCLE, filtration_values=[[0, 1, 2], [3, 4, 5]]), "one-dimensional"),
])
def test_invalid_input_raises_value_error(kwargs, match):
    with pytest.raises(ValueError, match=match):
        steenroder.barcodes(**kwargs)


@pytest.mark.parametrize("kwargs", [
    dict(k=1.0, filtration=CIRCLE),
    dict(k=1, filtration=CIRCLE, max_dim=1.5),
    dict(k=1, filtration=[(0,), (1.5,)]),
    dict(k=1, filtration=[(0,), (2**40,)]),
    dict(k=1, filtration=[(0,), ("a",)]),
    dict(k=1, filtration=[(0,), 1]),
    dict(k=1, filtration=7),
])
def test_wrong_types_raise_type_error(kwargs):
    with pytest.raises(TypeError):
        steenroder.barcodes(**kwargs)


# ---------------------------------------------------------------------------
# Calls written for steenroder 0.1.0
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("func, kwargs, match", [
    (steenroder.barcodes, dict(maxdim=1), "max_dim only truncates the output"),
    (steenroder.barcodes, dict(return_filtration_values=True), "always expressed in filtration values"),
    (steenroder.barcodes, dict(verbose=True), "verbose was removed"),
    (steenroder.barcodes_from_simplex_tree, dict(maxdim=1), "max_dim only truncates the output"),
])
def test_removed_keywords_are_explained(func, kwargs, match):
    with pytest.raises(TypeError, match=match):
        func(1, CIRCLE, **kwargs)


def test_maxdim_error_names_the_way_back():
    with pytest.raises(TypeError, match=r"steenroder<1"):
        steenroder.barcodes(1, CIRCLE, maxdim=1)


def test_positional_absolute_of_0_1_0_is_explained():
    with pytest.raises(TypeError, match="absolute is keyword-only"):
        steenroder.barcodes(1, CIRCLE, True)


@pytest.mark.parametrize("args, kwargs, match", [
    ((np.zeros((3, 2)),), dict(max_dimension=1), "first argument of rips_barcodes"),
    ((1, np.zeros((3, 3))), dict(distance_matrix=True, max_dimension=1), "not a bool"),
    ((1,), dict(X=np.zeros((3, 2)), max_dimension=1), "points="),
    ((1, np.zeros((3, 2))), dict(max_simplex_dimension=1), "renamed max_dimension"),
])
def test_rips_calls_of_0_1_0_are_explained(args, kwargs, match):
    with pytest.raises(TypeError, match=match):
        steenroder.rips_barcodes(*args, **kwargs)


def test_unknown_keywords_still_raise_type_error():
    with pytest.raises(TypeError):
        steenroder.barcodes(1, CIRCLE, no_such_option=1)


def test_signatures_and_docstrings_are_unchanged():
    import inspect
    params = inspect.signature(steenroder.barcodes).parameters
    assert list(params) == ["k", "filtration", "filtration_values",
                            "absolute", "max_dim", "n_jobs"]
    assert steenroder.barcodes.__doc__.startswith("Compute the ordinary")
