"""Persistence Steenrod barcodes.

Computes, for a filtered simplicial complex, the ordinary persistence barcode
and the Sq^k Steenrod barcode over the field with two elements, following

    U. Lupo, A. M. Medina-Mardones, G. Tauzin,
    *Persistence Steenrod modules*, J. Appl. Comput. Topol. 6 (2022).
    https://doi.org/10.1007/s41468-022-00093-7

The computation is done by a compiled extension built from the same C++
headers as the ``Steenrod_persistence`` module proposed for GUDHI (pull
request 1332); the results are identical to those of its method
``SimplexTree.compute_steenrod_barcodes``.

Public API
----------
barcodes(k, filtration, filtration_values=None, *, absolute=False,
         max_dim=None, n_jobs=-1)
    Barcodes of a filtration given as a list of simplices, or as a
    ``gudhi.SimplexTree``.

barcodes_from_simplex_tree(k, simplex_tree, *, absolute=False, max_dim=None,
                           n_jobs=-1)
    Barcodes of any object exposing ``get_filtration()`` in the manner of
    ``gudhi.SimplexTree``; ``barcodes`` accepts such an object as well.

rips_barcodes(k, points=None, *, distance_matrix=None, max_edge_length=inf,
              max_dimension, collapse_edges=True, absolute=False,
              max_dim=None, n_jobs=-1)
    Barcodes of a Vietoris-Rips filtration, built with GUDHI.

make_simplices, make_filtration, cone, suspension, sphere, wedge
    Constructors of simplicial complexes and their filtrations, as in
    steenroder 0.1.0 (module ``steenroder.preprocessing``).

NumPy is the only required dependency.  GUDHI is optional: it is needed by
``rips_barcodes`` only and is never imported when this package is imported.
"""

from __future__ import annotations

import functools
import warnings
from operator import index as _index

import numpy as np

from . import _steenroder_ext as _ext
from .preprocessing import (cone, make_filtration, make_simplices, sphere,
                            suspension, wedge)

__version__ = "1.0.0rc1"

__all__ = ["barcodes", "barcodes_from_simplex_tree", "rips_barcodes",
           "make_simplices", "make_filtration", "cone", "suspension",
           "sphere", "wedge", "__version__"]


# Keywords of steenroder 0.1.0 that 1.0 no longer accepts, with the reason.
# A call that uses one of them raises TypeError with this explanation instead
# of the generic "unexpected keyword argument".
_PIN_OLD = "To keep the 0.1.0 behaviour, install steenroder<1."
_REMOVED_KEYWORDS = {
    "maxdim": (
        "maxdim was removed in steenroder 1.0.  Its replacement max_dim does "
        "not do the same thing: max_dim only truncates the output, and the "
        "bars in dimensions 0..max_dim are those of the full complex, "
        "whereas maxdim removed the simplices of dimension above maxdim from "
        "the complex, which can change the bars in dimension maxdim.  To "
        "obtain the 0.1.0 result, remove those simplices from the filtration "
        "before the call.  " + _PIN_OLD
    ),
    "return_filtration_values": (
        "return_filtration_values was removed in steenroder 1.0: bars are "
        "always expressed in filtration values, which are the positions of "
        "the simplices when filtration_values is None.  " + _PIN_OLD
    ),
    "verbose": "verbose was removed in steenroder 1.0.",
    "max_simplex_dimension": (
        "max_simplex_dimension was renamed max_dimension in steenroder 1.0."
    ),
    "X": (
        "X was removed in steenroder 1.0: pass the point cloud as points= or "
        "the matrix of distances as distance_matrix=.  " + _PIN_OLD
    ),
}


def _reject_removed_keywords(func):
    """Raise an explanatory TypeError for the keywords of 0.1.0 that the
    decorated function no longer accepts.  The signature shown by help()
    and inspect is that of ``func``.  The wrapper adds one frame to the
    stack, which the ``stacklevel`` passed to ``_barcodes`` accounts for."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        for name in kwargs:
            if name in _REMOVED_KEYWORDS:
                raise TypeError(
                    f"{func.__name__}(): {_REMOVED_KEYWORDS[name]}")
        return func(*args, **kwargs)
    return wrapper


def _as_int(name, value):
    try:
        return _index(value)
    except TypeError:
        raise TypeError(
            f"{name} must be an integer; got {type(value).__name__}"
        ) from None


@_reject_removed_keywords
def barcodes(k, filtration, filtration_values=None, *, absolute=False,
             max_dim=None, n_jobs=-1):
    """Compute the ordinary and Sq^k Steenrod persistence barcodes of a
    filtered simplicial complex, with coefficients in GF(2).

    Parameters
    ----------
    k : int
        Non-negative integer selecting the Steenrod square Sq^k.  Sq^0 is the
        identity, so for ``k=0`` the Steenrod barcode equals the ordinary one.

    filtration : iterable of iterables of int, or simplex tree
        A simplex-wise filtration: entry ``i`` holds the vertices of the
        ``i``-th simplex to enter.  Vertices may come in any order.  The
        list must be closed under taking faces, and every face must come
        before its cofaces.

        Alternatively a ``gudhi.SimplexTree``, or any object whose
        ``get_filtration()`` method yields pairs
        ``(simplex, filtration_value)`` in filtration order.  The tree
        carries its own filtration values, so ``filtration_values`` must
        then be left as ``None``.  GUDHI is not imported.

    filtration_values : array-like of float or None, default None
        One filtration value per simplex, in the same order as
        ``filtration``; it must be non-decreasing.  Bars whose two endpoints
        have equal filtration values are discarded.  If ``None``, the
        position ``i`` of each simplex is used as its value, so bars are
        expressed in filtration positions.

    absolute : bool, default False
        If ``False``, return the barcodes in the relative-cohomology
        convention (see Returns).  If ``True``, return them in the
        absolute-cohomology convention: finite bars move one dimension down
        and essential bars stay in place; the stored values do not change.
        For the Steenrod barcode the conversion is guaranteed only when the
        ordinary barcode has no essential bars in degrees ``1..max_dim``
        (the duality condition); otherwise a ``UserWarning`` names the
        degrees where it fails.

    max_dim : int or None, default None
        Largest dimension returned.  ``None`` returns every dimension of the
        complex.  The bars returned for dimensions ``0..max_dim`` are
        identical to those of the full computation: only the output is
        truncated, never the complex.

    n_jobs : int, default -1
        Maximum number of threads when the package was built with TBB;
        ``-1`` uses all available cores.  Accepted and ignored in a serial
        build.

    Returns
    -------
    ordinary, steenrod : pair of pairs
        Each of the two barcodes is a pair ``(finites, infinites)`` of lists
        indexed by cohomological degree.  In the Steenrod barcode the degree
        is that of the image: degree ``d`` holds the bars of the classes
        Sq^k(x) with x of degree ``d - k``.

        ``finites[d]`` is a float array of shape ``(n_bars, 2)``.  Each row
        ``(a, b)`` with ``a < b`` is a finite bar, encoding the interval
        ``[a, b)``.

        ``infinites[d]`` is a float array of shape ``(n_bars,)`` holding the
        single finite endpoint ``a`` of each essential bar: the interval
        ``[-inf, a)`` in the relative convention, ``[a, +inf)`` in the
        absolute one.

    Raises
    ------
    ValueError
        If ``k`` or ``max_dim`` is negative, if ``filtration`` is not a
        valid simplex-wise filtration, if ``filtration_values`` has the
        wrong length, contains NaN or decreases, or if it is given
        together with a simplex tree.

    Warns
    -----
    UserWarning
        If ``absolute=True`` and the duality condition is not satisfied.

    Notes
    -----
    The output has the same format and conventions as the method
    ``SimplexTree.compute_steenrod_barcodes`` proposed for GUDHI (pull
    request 1332), which no GUDHI release has yet.

    Examples
    --------
    The boundary of a triangle, a circle, has one essential class in each of
    the degrees 0 and 1:

    >>> import steenroder
    >>> circle = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]
    >>> ordinary, steenrod = steenroder.barcodes(1, circle)
    >>> finites, infinites = ordinary
    >>> [len(inf) for inf in infinites]
    [1, 1]
    """
    return _barcodes(k, filtration, filtration_values, absolute, max_dim,
                     n_jobs, stacklevel=4)


def _barcodes(k, filtration, filtration_values, absolute, max_dim, n_jobs,
              stacklevel):
    """Shared implementation; ``stacklevel`` places the duality warning at
    the caller of the public function."""
    k = _as_int("k", k)
    if k < 0:
        raise ValueError(f"k must be a non-negative integer; got {k}")
    if max_dim is not None:
        max_dim = _as_int("max_dim", max_dim)
        if max_dim < 0:
            raise ValueError(
                f"max_dim must be None or a non-negative integer; got {max_dim}"
            )
    n_jobs = _as_int("n_jobs", n_jobs)

    values = None
    get_filtration = getattr(filtration, "get_filtration", None)
    if get_filtration is not None:
        # A simplex tree: the values come with the simplices.
        if filtration_values is not None:
            raise ValueError(
                "filtration_values must not be given when filtration is a "
                "simplex tree: the tree already carries its filtration values"
            )
        source, pairs = get_filtration(), True
    else:
        source, pairs = filtration, False
        if isinstance(filtration_values, (bool, np.bool_)):
            raise TypeError(
                "filtration_values must be an array of values, not a bool.  "
                "In steenroder 1.0 the third positional argument of "
                "barcodes() is filtration_values; absolute is keyword-only: "
                "barcodes(k, filtration, absolute=True)."
            )
        if filtration_values is not None:
            values = np.ascontiguousarray(filtration_values, dtype=np.float64)
            if values.ndim != 1:
                raise ValueError(
                    "filtration_values must be one-dimensional; got an array "
                    f"of shape {values.shape}"
                )

    ordinary, steenrod, problematic_dims = _ext._compute(
        k, source, values, pairs, bool(absolute), n_jobs,
        -1 if max_dim is None else max_dim)

    if problematic_dims:
        dims_str = ", ".join(f"H^{d}" for d in problematic_dims)
        warnings.warn(
            f"absolute=True: the duality condition is not satisfied "
            f"(ordinary {dims_str} has essential bars in relative "
            f"convention).  The absolute interpretation of the "
            f"Steenrod barcode is not theoretically guaranteed.  "
            f"Use absolute=False for the unambiguous relative "
            f"convention, or pass a smaller max_dim to limit the "
            f"check to the dimensions you care about.",
            UserWarning,
            stacklevel=stacklevel,
        )

    return ordinary, steenrod


@_reject_removed_keywords
def barcodes_from_simplex_tree(k, simplex_tree, *, absolute=False,
                               max_dim=None, n_jobs=-1):
    """Compute the ordinary and Sq^k Steenrod persistence barcodes of a
    simplex tree.

    This is the explicit form of ``barcodes(k, simplex_tree, ...)``.
    ``simplex_tree`` may be a ``gudhi.SimplexTree`` or any object whose
    ``get_filtration()`` method yields pairs ``(simplex, filtration_value)``
    in filtration order.  GUDHI itself is not imported.

    The remaining parameters and the return value are those of
    :func:`barcodes`.
    """
    if not hasattr(simplex_tree, "get_filtration"):
        raise TypeError(
            "simplex_tree must have a get_filtration() method; got "
            f"{type(simplex_tree).__name__}"
        )
    return _barcodes(k, simplex_tree, None, absolute, max_dim, n_jobs,
                     stacklevel=4)


@_reject_removed_keywords
def rips_barcodes(k, points=None, *, distance_matrix=None,
                  max_edge_length=float("inf"), max_dimension,
                  collapse_edges=True, absolute=False, max_dim=None,
                  n_jobs=-1):
    """Compute the ordinary and Sq^k Steenrod persistence barcodes of a
    Vietoris-Rips filtration.

    The Rips complex is built with GUDHI, which must be installed
    (``pip install gudhi``, or ``pip install "steenroder[gudhi]"``).

    Parameters
    ----------
    k : int
        Non-negative integer selecting the Steenrod square Sq^k.

    points : array-like of shape (n_points, dimension) or None
        A point cloud.  Exactly one of ``points`` and ``distance_matrix``
        must be given.

    distance_matrix : array-like of shape (n_points, n_points) or None
        A matrix of pairwise distances.

    max_edge_length : float, default inf
        Edges longer than this are left out of the complex.

    max_dimension : int
        Largest dimension of the simplices of the Rips complex.  Bars in
        degree ``d`` are exact only when the complex contains its
        ``(d + 1)``-simplices, so use ``max_dimension = d + 1`` to study
        degree ``d``.  The number of simplices grows quickly with
        ``max_dimension`` and ``max_edge_length``.  Not to be confused with
        ``max_dim``, which only truncates the output.

    collapse_edges : bool, default True
        Simplify the 1-skeleton by edge collapse (GUDHI's
        ``SimplexTree.collapse_edges``, repeated until nothing changes)
        before adding the simplices of dimension 2 to ``max_dimension``, as
        steenroder 0.1.0 did.  The collapsed filtration is homotopy
        equivalent to the Rips filtration at every scale, so the ordinary
        and Steenrod barcodes in degrees below ``max_dimension`` are the
        same (up to bars of length zero), and it is usually much smaller.

    absolute, max_dim, n_jobs
        As in :func:`barcodes`.

    Returns
    -------
    ordinary, steenrod
        As in :func:`barcodes`.

    Raises
    ------
    ImportError
        If GUDHI is not installed.
    """
    try:
        _as_int("k", k)
    except TypeError:
        raise TypeError(
            f"k must be an integer; got {type(k).__name__}.  In steenroder "
            "1.0 the first argument of rips_barcodes() is k: "
            "rips_barcodes(k, points, ...).  " + _PIN_OLD
        ) from None
    if isinstance(distance_matrix, (bool, np.bool_)):
        raise TypeError(
            "distance_matrix must be a matrix of distances, not a bool.  In "
            "steenroder 1.0 the call is rips_barcodes(k, points, ...) for a "
            "point cloud and rips_barcodes(k, distance_matrix=D, ...) for a "
            "matrix of distances.  " + _PIN_OLD
        )
    if (points is None) == (distance_matrix is None):
        raise ValueError(
            "exactly one of points and distance_matrix must be given"
        )
    max_dimension = _as_int("max_dimension", max_dimension)
    if max_dimension < 0:
        raise ValueError(
            f"max_dimension must be a non-negative integer; got {max_dimension}"
        )
    try:
        from gudhi import RipsComplex
    except ImportError:
        raise ImportError(
            "rips_barcodes requires GUDHI to build the Rips complex; install "
            'it with `pip install gudhi` or `pip install "steenroder[gudhi]"`'
        ) from None

    if points is not None:
        rips = RipsComplex(points=points, max_edge_length=max_edge_length)
    else:
        rips = RipsComplex(distance_matrix=distance_matrix,
                           max_edge_length=max_edge_length)
    if collapse_edges and max_dimension >= 1:
        simplex_tree = rips.create_simplex_tree(max_dimension=1)
        size = simplex_tree.num_simplices()
        while True:
            simplex_tree.collapse_edges()
            size, previous = simplex_tree.num_simplices(), size
            if size == previous:
                break
        simplex_tree.expansion(max_dimension)
    else:
        simplex_tree = rips.create_simplex_tree(max_dimension=max_dimension)
    return _barcodes(k, simplex_tree, None, absolute, max_dim, n_jobs,
                     stacklevel=4)
