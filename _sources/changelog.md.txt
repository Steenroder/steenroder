# Changelog

## 1.1.0 (2027-01-01)

### Faster

- Sq^k of the cocycle representatives is now also computed by a loop over
  the simplices of the target dimension, whose cost grows with the number of
  those simplices and not with the square of the size of the representatives.
  For every dimension the library takes that loop or the previous one, over
  pairs of simplices of a representative, according to an estimate of the
  work. The barcodes do not change. On Vietoris-Rips filtrations with
  10^5 to 10^7 simplices the total time for a Steenrod barcode fell by a
  factor of up to 3.

### Documentation

- Two notebooks with worked examples on public data, under
  `notebooks/examples`: `earthquakes` (focal mechanisms of the Global CMT
  catalogue) and `crystal_orientations` (an EBSD map of a nickel
  superalloy). Each downloads its data when it is run and compares the
  result with uniformly random data.

## 1.0.0 (2026-12-27)

A new implementation. The computation is a header-only C++17 library,
wrapped for Python with nanobind; it replaces the Numba code of 0.1.0. The results agree with 0.1.0
on every case of the reference tests (see *Fixed* for the one known
difference), but the interface and the output format
are new, so code written for 0.1.0 needs the changes listed under *Migrating
from 0.1.0*. Code that has to keep working unchanged can pin the old version:

```bash
pip install "steenroder<1"
```

### New

- `barcodes(k, filtration, filtration_values=None, *, absolute=False, max_dim=None, n_jobs=-1)`
  accepts a list of simplices or a `gudhi.SimplexTree`.
- `barcodes_from_simplex_tree(k, simplex_tree, ...)`.
- `rips_barcodes(k, points=None, *, distance_matrix=None, max_edge_length=inf, max_dimension, ...)`.
- With `absolute=True` the ordinary barcode equals GUDHI's persistence
  intervals with coefficients in GF(2).
- Input validation: an invalid filtration or invalid filtration values raise
  `ValueError` with the position of the offending simplex or value.
- Wheels for CPython 3.10 to 3.14 on Linux (x86_64 and aarch64, glibc and
  musl), macOS (arm64 and x86_64) and Windows (AMD64). The wheels are serial;
  a build from source can enable TBB.
- NumPy 1.23 or later is the only requirement. GUDHI is optional
  (`pip install "steenroder[gudhi]"`) and is needed only by `rips_barcodes`.

### Fixed

- For k ≥ 2, 0.1.0 returned a Sq^k bar for a class whose square is zero when
  the class is born after every simplex of dimension d - 1, d being the
  degree of the square: for instance a Sq^2 bar in degree 2 for a filled
  triangle followed by an isolated vertex. Such bars are no longer returned.
  Sq^1 barcodes and ordinary barcodes are not concerned.

### Kept from 0.1.0

- The filtration constructors `make_simplices`, `make_filtration`, `cone`,
  `suspension`, `sphere` and `wedge`, in `steenroder.preprocessing` and at
  the top level, with the same arguments and the same filtrations: simplices
  in colexicographic order, the order 0.1.0 obtained from GUDHI. They no
  longer need GUDHI. `make_simplices` returns its simplices in that order
  (0.1.0 returned them in no particular order), accepts simplices of
  different dimensions, and `wedge` accepts a second complex whose smallest
  vertex is not 1.
- `rips_barcodes` simplifies the 1-skeleton by edge collapse before the
  expansion, as 0.1.0 did; `collapse_edges=False` builds the full complex.

### Migrating from 0.1.0

| 0.1.0 | 1.0 |
|---|---|
| `barcodes(k, filtration, absolute, ...)`, `absolute` third | `absolute` is keyword-only; the third positional argument is `filtration_values` |
| one `(n, 2)` array per dimension, `[death, birth]` in filtration indices, `-1` or `inf` as the death of an essential bar | `(finites, infinites)` per barcode: `finites[d]` of shape `(n, 2)`, `infinites[d]` of shape `(n,)`, in filtration values |
| `return_filtration_values=True` | always in filtration values; without `filtration_values`, the value of a simplex is its position |
| `maxdim=d` removes the simplices of dimension above `d` from the complex | `max_dim=d` only truncates the output (see below) |
| `n_jobs=1` by default | `n_jobs=-1` by default (all cores, in a TBB build) |
| `verbose` | removed |
| `k < 0` returns an empty Steenrod barcode | `k < 0` raises `ValueError` |
| `rips_barcodes(X, max_edge_length, distance_matrix=False, k=1, max_simplex_dimension=2, ...)` | `rips_barcodes(k, points, *, max_edge_length, max_dimension, ...)` or `rips_barcodes(k, distance_matrix=D, *, max_dimension, ...)` |
| `compute_reduced_triangular`, `compute_barcode_and_coho_reps`, `compute_steenrod_matrix`, `compute_steenrod_barcode`, `sort_filtration_by_dim` | removed; the stages are internal to the C++ library |
| `plot_diagrams` | removed |
| requires numba, psutil, gudhi and plotly | requires NumPy only |

**`maxdim` and `max_dim` differ.** Removing the simplices above dimension `d`,
as 0.1.0's `maxdim` did, can change the bars in dimension `d`: classes that
the `(d + 1)`-simplices would kill become essential. `max_dim` leaves the
complex whole and returns the bars of dimensions `0..d` of the full
computation. To reproduce a 0.1.0 result obtained with `maxdim=d`, remove the
simplices of dimension above `d` from the filtration before the call.

So that no call written for 0.1.0 returns different bars without notice, the
keywords `maxdim`, `return_filtration_values`, `verbose`,
`max_simplex_dimension` and `X`, a bool as the third positional argument of
`barcodes`, and the 0.1.0 argument order of `rips_barcodes` raise `TypeError`
with an explanation.

## 0.1.0 (2022)

The original implementation, in Python with Numba.
