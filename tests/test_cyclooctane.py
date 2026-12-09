"""Integration test on the cyclo-octane Klein-bottle Rips filtration
(1,443,596 simplices).

Skipped when the data file is not present: it lives outside this repository,
at ``../python/cyclooctane_klein_rips.bin``.

Binary format: a uint32 simplex count, then one 16-byte record per simplex in
filtration order: uint32 number of vertices, four uint16 vertex slots (unused
ones are 0xFFFF), float32 filtration value.
"""

import struct
from pathlib import Path

import numpy as np
import pytest

import steenroder

BIN_PATH = Path(__file__).resolve().parents[2] / "python" / "cyclooctane_klein_rips.bin"

RECORD = np.dtype([("n_vertices", "<u4"), ("vertices", "<u2", 4), ("value", "<f4")])


@pytest.fixture(scope="module")
def cyclooctane():
    if not BIN_PATH.exists():
        pytest.skip(f"cyclooctane_klein_rips.bin not found at {BIN_PATH}")
    raw = BIN_PATH.read_bytes()
    (n,) = struct.unpack_from("<I", raw, 0)
    records = np.frombuffer(raw, dtype=RECORD, count=n, offset=4)
    simplices = [tuple(v[:nv]) for nv, v in zip(records["n_vertices"].tolist(),
                                                records["vertices"].tolist())]
    values = records["value"].astype(np.float64)
    return steenroder.barcodes(1, simplices, values, max_dim=2)


def test_ordinary_betti_numbers_of_the_klein_bottle(cyclooctane):
    """Over F_2 the Klein bottle has Betti numbers 1, 2, 1."""
    (_, infinites), _ = cyclooctane
    assert [len(a) for a in infinites] == [1, 2, 1]


def test_sq1_one_essential_and_one_finite_bar_in_dim2(cyclooctane):
    """Sq^1: H^1 -> H^2 is non-zero on the Klein bottle."""
    _, (finites, infinites) = cyclooctane
    assert [len(a) for a in infinites] == [0, 0, 1]
    assert [len(a) for a in finites] == [0, 0, 1]


def test_finite_bars_are_lower_upper(cyclooctane):
    for finites, _ in cyclooctane:
        for arr in finites:
            assert np.all(arr[:, 0] < arr[:, 1])
