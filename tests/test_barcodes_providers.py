"""Provider-agnostic cases.

Every test taking the ``provider`` fixture runs once per available provider
(see conftest.py).  The mathematical cases are those of GUDHI's
``test_simplex_tree_steenrod.py``.
"""

import warnings

import numpy as np
import pytest

from conftest import (COMPLEXES, N_CP2, PROVIDERS, cone_cp2, count_rows,
                      per_dim_equal, requires_gudhi, rp2, sort_rows)

DUALITY_WARNING_RP2 = (
    "absolute=True: the duality condition is not satisfied "
    "(ordinary H^1, H^2 has essential bars in relative "
    "convention).  The absolute interpretation of the "
    "Steenrod barcode is not theoretically guaranteed.  "
    "Use absolute=False for the unambiguous relative "
    "convention, or pass a smaller max_dim to limit the "
    "check to the dimensions you care about."
)


# ---------------------------------------------------------------------------
# RP^2, Sq^1: essential bars
# ---------------------------------------------------------------------------

def test_rp2_sq1_three_essential_ordinary_bars(provider):
    ordinary, _ = provider(*rp2(), 1)
    _, ord_inf = ordinary
    assert count_rows(ord_inf) == 3


def test_rp2_sq1_one_essential_steenrod_bar_in_dim2(provider):
    """Sq^1: H^1 -> H^2 is an isomorphism over F_2 (RP^2 is non-orientable)."""
    _, steenrod = provider(*rp2(), 1)
    st_fin, st_inf = steenrod
    assert st_inf[2].shape[0] == 1
    assert count_rows(st_inf) == 1
    assert count_rows(st_fin) == 0


def test_output_format(provider):
    ordinary, steenrod = provider(*rp2(), 1)
    for finites, infinites in (ordinary, steenrod):
        assert len(finites) == len(infinites) == 3
        for d in range(3):
            assert isinstance(finites[d], np.ndarray)
            assert isinstance(infinites[d], np.ndarray)
            assert finites[d].dtype == np.float64
            assert infinites[d].dtype == np.float64
            assert finites[d].ndim == 2 and finites[d].shape[1] == 2
            assert infinites[d].ndim == 1
            # Finite bars are (lower, upper) with lower < upper.
            assert np.all(finites[d][:, 0] < finites[d][:, 1])


def test_rejects_negative_k(provider):
    with pytest.raises(ValueError):
        provider(*rp2(), -1)


def test_empty_input_returns_empty_barcodes(provider):
    for absolute in (False, True):
        ordinary, steenrod = provider([], [], 1, absolute=absolute)
        ord_fin, ord_inf = ordinary
        st_fin, st_inf = steenrod
        assert ord_fin == [] and ord_inf == []
        assert st_fin == [] and st_inf == []


def test_negative_max_dim_raises(provider):
    for absolute in (False, True):
        with pytest.raises(ValueError, match="max_dim"):
            provider(*rp2(), 1, absolute=absolute, max_dim=-1)


def test_k0_returns_ordinary_in_both(provider):
    """Sq^0 is the identity, so the Steenrod barcode equals the ordinary one."""
    ordinary, steenrod = provider(*rp2(), 0)
    ord_fin, ord_inf = ordinary
    st_fin, st_inf = steenrod
    assert len(ord_fin) == len(st_fin) and len(ord_inf) == len(st_inf)
    for d in range(len(ord_fin)):
        assert np.array_equal(sort_rows(ord_fin[d]), sort_rows(st_fin[d]))
        assert np.array_equal(sort_rows(ord_inf[d]), sort_rows(st_inf[d]))
        # Distinct arrays: mutating one must not change the other.
        assert not np.shares_memory(ord_fin[d], st_fin[d])
        assert not np.shares_memory(ord_inf[d], st_inf[d])


def test_max_dim_truncates_output_not_input(provider):
    """On RP^2, H^1 has exactly one essential bar only because the triangles
    are present to kill the other 1-cycles.  Truncating the input at
    dimension 1 would leave ten of them."""
    ord_full, _ = provider(*rp2(), 1)
    ord_full_fin, ord_full_inf = ord_full
    assert len(ord_full_fin) == 3

    ord_trunc, _ = provider(*rp2(), 1, max_dim=1)
    ord_trunc_fin, ord_trunc_inf = ord_trunc
    assert len(ord_trunc_fin) == 2
    assert len(ord_trunc_inf) == 2
    for d in range(2):
        assert np.array_equal(sort_rows(ord_trunc_fin[d]), sort_rows(ord_full_fin[d]))
        assert np.array_equal(sort_rows(ord_trunc_inf[d]), sort_rows(ord_full_inf[d]))
    assert ord_trunc_inf[1].shape[0] == 1


# ---------------------------------------------------------------------------
# Cone on CP^2, Sq^2: one finite bar
#
#   ordinary H^2:  [73, 329),  length 256
#   ordinary H^4:  [254, 510), length 256
#   Sq^2:          [254, 329), length 75
# ---------------------------------------------------------------------------

def test_cone_cp2_total_simplex_count():
    simplices, values = cone_cp2()
    assert len(simplices) == len(values) == 511


def test_cone_cp2_relative_convention(provider):
    """Relative convention: the Sq^2 bar sits at relative dimension 5 as the
    single finite bar [254, 329)."""
    _, steenrod = provider(*cone_cp2(), 2, absolute=False)
    st_fin, st_inf = steenrod
    assert st_fin[5].shape == (1, 2)
    assert st_inf[5].shape == (0,)
    lower, upper = st_fin[5][0]
    assert lower == 254.0
    assert upper == 329.0


def test_absolute_default_is_false(provider):
    _, steenrod_default = provider(*cone_cp2(), 2)
    _, steenrod_explicit = provider(*cone_cp2(), 2, absolute=False)
    for default_part, explicit_part in zip(steenrod_default, steenrod_explicit):
        assert len(default_part) == len(explicit_part)
        for a, b in zip(default_part, explicit_part):
            assert np.array_equal(a, b)


def test_cone_cp2_sq2_one_finite_bar_in_dim4(provider):
    """Absolute convention: the same bar, with unchanged values, sits in
    degree 4.  The cone is contractible, so no warning is emitted."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, steenrod = provider(*cone_cp2(), 2, absolute=True)
    st_fin, st_inf = steenrod
    assert st_fin[4].shape == (1, 2)
    assert st_inf[4].shape == (0,)
    birth, death = st_fin[4][0]
    assert birth == 254.0
    assert death == 329.0
    assert birth < N_CP2 <= death   # born in CP^2, killed in the cone


def test_cone_cp2_sq2_shorter_than_h4_bar(provider):
    """The Sq^2 bar (length 75) is strictly shorter than the H^4 bar (256):
    the Steenrod barcode sees what ordinary persistence does not."""
    ordinary, steenrod = provider(*cone_cp2(), 2, absolute=True)
    ord_fin, _ = ordinary
    st_fin, _ = steenrod
    h4 = ord_fin[4]
    h4_boundary = h4[(h4[:, 0] < N_CP2) & (h4[:, 1] >= N_CP2)]
    assert h4_boundary.shape[0] == 1
    assert st_fin[4][0, 1] - st_fin[4][0, 0] == 75.0
    assert h4_boundary[0, 1] - h4_boundary[0, 0] == 256.0


def test_cone_cp2_ordinary_h0_essential_h2_h4_boundary_bar(provider):
    ordinary, _ = provider(*cone_cp2(), 2, absolute=True)
    ord_fin, ord_inf = ordinary
    assert ord_inf[0].shape[0] == 1
    for deg in (2, 4):
        bars = ord_fin[deg]
        boundary = bars[(bars[:, 0] < N_CP2) & (bars[:, 1] >= N_CP2)]
        assert boundary.shape[0] == 1


# ---------------------------------------------------------------------------
# Absolute convention and the duality warning
# ---------------------------------------------------------------------------

def test_absolute_warns_when_duality_condition_fails(provider):
    """RP^2 has essential bars in degrees 1 and 2; the text of the warning is
    part of the contract shared by the providers."""
    with pytest.warns(UserWarning) as record:
        provider(*rp2(), 1, absolute=True)
    assert [str(w.message) for w in record] == [DUALITY_WARNING_RP2]


def test_absolute_warning_respects_max_dim(provider):
    with pytest.warns(UserWarning, match=r"ordinary H\^1 has essential bars"):
        provider(*rp2(), 1, absolute=True, max_dim=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        provider(*rp2(), 1, absolute=True, max_dim=0)


def test_relative_never_warns(provider):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        provider(*rp2(), 1, absolute=False)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_absolute_is_a_shift_of_relative(provider):
    rel_ord, rel_st = provider(*rp2(), 1, absolute=False)
    abs_ord, abs_st = provider(*rp2(), 1, absolute=True)
    for (rel_fin, rel_inf), (abs_fin, abs_inf) in ((rel_ord, abs_ord), (rel_st, abs_st)):
        assert len(abs_fin) == len(rel_fin)
        for d in range(len(rel_fin)):
            assert np.array_equal(abs_inf[d], rel_inf[d])
            if d + 1 < len(rel_fin):
                assert np.array_equal(abs_fin[d], rel_fin[d + 1])
            else:
                assert abs_fin[d].shape == (0, 2)


# ---------------------------------------------------------------------------
# max_dim: the capped reduction equals the full one, truncated
# ---------------------------------------------------------------------------

@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("complex_name", sorted(COMPLEXES))
@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("k", [1, 2])
def test_max_dim_cap_matches_full_reduction(provider, absolute, k, complex_name):
    simplices, values = COMPLEXES[complex_name]()
    top = max(len(s) for s in simplices) - 1

    full_ord, full_st = provider(simplices, values, k, absolute=absolute)
    full_of, full_oi = full_ord
    full_sf, full_si = full_st
    assert count_rows(full_oi) > 0

    for max_dim in range(0, top + 1):
        ordn, steen = provider(simplices, values, k, absolute=absolute, max_dim=max_dim)
        of, oi = ordn
        sf, si = steen
        cut = max_dim + 1
        assert per_dim_equal(of, full_of[:cut])
        assert per_dim_equal(oi, full_oi[:cut])
        assert per_dim_equal(sf, full_sf[:cut])
        assert per_dim_equal(si, full_si[:cut])


# ---------------------------------------------------------------------------
# The providers agree exactly
# ---------------------------------------------------------------------------

@requires_gudhi
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("complex_name", sorted(COMPLEXES))
@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("k", [0, 1, 2, 3])
@pytest.mark.parametrize("max_dim", [None, 0, 1, 2, 4, 9])
def test_providers_return_equal_arrays(complex_name, absolute, k, max_dim):
    """Same arrays, in the same order, with the same shapes and dtypes."""
    simplices, values = COMPLEXES[complex_name]()
    kwargs = dict(absolute=absolute, max_dim=max_dim)
    ours = PROVIDERS["steenroder"](simplices, values, k, **kwargs)
    theirs = PROVIDERS["gudhi"](simplices, values, k, **kwargs)
    for our_barcode, their_barcode in zip(ours, theirs):
        for our_part, their_part in zip(our_barcode, their_barcode):
            assert len(our_part) == len(their_part)
            for a, b in zip(our_part, their_part):
                assert a.shape == b.shape
                assert a.dtype == b.dtype
                assert np.array_equal(a, b)


@requires_gudhi
def test_providers_emit_the_same_warning():
    messages = {}
    for name, provider in PROVIDERS.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            provider(*rp2(), 1, absolute=True)
        messages[name] = [(w.category, str(w.message)) for w in caught]
    assert messages["steenroder"] == messages["gudhi"]
    assert len(messages["steenroder"]) == 1
