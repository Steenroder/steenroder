"""The filtration constructors of ``steenroder.preprocessing``, checked on
their output and, through ``barcodes``, on the cohomology of the spaces they
build."""

from itertools import combinations

import pytest

import steenroder
from steenroder import (cone, make_filtration, make_simplices, sphere,
                        suspension, wedge)


def _essential_counts(filtration, k=1):
    """Numbers of essential bars by degree, ordinary and Sq^k."""
    ordinary, steenrod = steenroder.barcodes(k, filtration)
    return ([len(inf) for inf in ordinary[1]],
            [len(inf) for inf in steenrod[1]])


def _is_filtration(filtration):
    seen = set()
    for s in filtration:
        if s != tuple(sorted(s)) or s in seen:
            return False
        for size in range(1, len(s)):
            if any(f not in seen for f in combinations(s, size)):
                return False
        seen.add(s)
    return True


def test_make_simplices_of_a_triangle():
    assert make_simplices([(2, 0, 1)]) == [
        (0,), (1,), (0, 1), (2,), (0, 2), (1, 2), (0, 1, 2)]


def test_make_simplices_accepts_mixed_dimensions():
    assert make_simplices([(0, 1, 2), (2, 3)]) == [
        (0,), (1,), (0, 1), (2,), (0, 2), (1, 2), (0, 1, 2), (3,), (2, 3)]


def test_make_filtration_orders_and_deduplicates():
    filtration = make_filtration([(1, 0), (0,), (1,), (0, 1)])
    assert filtration == [(0,), (1,), (0, 1)]


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_sphere(n):
    filtration = sphere(n)
    assert _is_filtration(filtration)
    assert len(filtration) == 2 ** (n + 2) - 2
    ordinary, steenrod = _essential_counts(filtration)
    expected = [0] * (n + 1)
    expected[0] += 1
    expected[n] += 1
    assert ordinary == expected
    assert sum(steenrod) == 0


def test_sphere_rejects_negative_dimension():
    with pytest.raises(ValueError):
        sphere(-1)


def test_cone_is_contractible():
    filtration = cone(sphere(2))
    assert _is_filtration(filtration)
    assert _essential_counts(filtration)[0] == [1, 0, 0, 0]


def test_suspension_of_a_sphere_is_a_sphere():
    filtration = suspension(sphere(1))
    assert _is_filtration(filtration)
    assert _essential_counts(filtration)[0] == [1, 0, 1]


def test_wedge_of_spheres():
    filtration = wedge(sphere(1), sphere(2))
    assert _is_filtration(filtration)
    assert _essential_counts(filtration)[0] == [1, 1, 1]
    vertices = {v for s in filtration if len(s) == 1 for v in s}
    assert len(vertices) == 3 + 4 - 1


def test_wedge_with_a_complex_starting_at_vertex_zero():
    circle = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]
    filtration = wedge(circle, circle)
    assert _is_filtration(filtration)
    assert _essential_counts(filtration)[0] == [1, 2]


def test_constructors_are_exported_by_the_package():
    assert steenroder.preprocessing.sphere is sphere
    for name in ["make_simplices", "make_filtration", "cone", "suspension",
                 "sphere", "wedge"]:
        assert name in steenroder.__all__
