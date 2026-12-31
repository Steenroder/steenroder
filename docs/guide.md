# C++ guide

This guide describes the C++ library and how the Python package sits on top
of it. For installation and the Python API see [`../README.md`](../README.md).

## Contents

1. [Mathematical background](#1-mathematical-background)
2. [Where the code lives](#2-where-the-code-lives)
3. [Types and the filtration](#3-types-and-the-filtration)
4. [Building a filtration](#4-building-a-filtration)
5. [The pipeline](#5-the-pipeline)
6. [Barcodes in filtration values](#6-barcodes-in-filtration-values)
7. [Conventions](#7-conventions)
8. [Parallelism](#8-parallelism)
9. [The Python package](#9-the-python-package)

---

## 1. Mathematical background

For a filtered simplicial complex, persistent cohomology with coefficients in
GF(2) decomposes into bars. The Steenrod squares
Sq^k : H^n → H^(n+k) are natural, so they act on the persistence module; the
image of Sq^k is again a persistence module, and its barcode is the
*Sq^k Steenrod barcode*. See Lupo, Medina-Mardones, Tauzin, *Persistence
Steenrod modules* (2022).

Sq^k is computed on cocycle representatives with the cup-i formulas of
Medina-Mardones (2023): for a cocycle given as a set of simplices, each pair
of simplices whose union has the right size contributes that union when an
index-parity condition holds.
The pairs are enumerated in one of two ways, chosen for every dimension by
an estimate of the work: by a loop over the pairs of simplices of each
cocycle, or by a loop over the simplices of the target dimension and the
pairs of faces of each (`Sq_loop` in `Steenrod_sq.h`). Both give the same
result.

## 2. Where the code lives

| Path | Content |
|---|---|
| `include/steenroder/Steenrod_*.h` | The algorithm. |
| `include/steenroder/*.hpp` | Helpers that build filtrations. They contain no part of the algorithm. |
| `src/bindings.cpp`, `src/steenroder/` | The Python package. |

Everything is in namespace `steenroder`. Add `include/` to the include path;
with CMake, link `steenroder_core`.

## 3. Types and the filtration

From `Steenrod_types.h` and `Steenrod_reduction.h`:

```cpp
using Index   = int32_t;
using Simplex = std::vector<Index>;       // sorted vertex ids
using Column  = std::vector<Index>;       // sorted row indices
using Bar     = std::array<Index, 2>;     // {death_index, birth_index}
using Barcode = std::vector<Bar>;
using BarcodeByDim = std::vector<Barcode>;

struct Dim_filtration {
  std::vector<Index>   idxs;   // absolute filtration positions
  std::vector<Simplex> tups;   // the simplices, vertices ascending
};
using Filtration_by_dim = std::vector<Dim_filtration>;
```

A filtration is a total order on the simplices in which every face comes
before its cofaces. `Filtration_by_dim[d]` lists the `d`-simplices in that
order together with their positions in the whole filtration.

## 4. Building a filtration

**From a list of simplices** (`steenroder/filtration.hpp`):

```cpp
Filtration_by_dim fbd = steenroder::filtration_from_simplices(simplices, &values);
```

`simplices[i]` is the `i`-th simplex, vertices in any order; `values` is
optional. The function throws `std::invalid_argument`, naming the position,
if a simplex is empty, has a repeated vertex or appears twice, if a face is
missing or comes after a coface, or if the values have the wrong length,
contain NaN or decrease. This is what the Python package calls.

**From top simplices** (`steenroder/preprocessing.hpp`):

```cpp
auto fbd = steenroder::make_filtration_from_top({{0,1,2}, {1,2,3}});
```

All faces are generated and ordered by (dimension, lexicographic). The Python
constructors use the colexicographic order instead, so the two give different
filtrations of the same complex.

**From a simplex tree** (`steenroder/from_simplex_tree.hpp`):

```cpp
auto r = steenroder::from_simplex_tree(st);   // r.fbd, r.filtration_values
```

`st` may be a `Gudhi::Simplex_tree<>` or any type with
`filtration_simplex_range()`, `dimension(sh)`, `simplex_vertex_range(sh)` and
`filtration(sh)`.

## 5. The pipeline

The computation has four stages; each is also callable on its own. The class
`Steenrod_persistence` (`Steenrod_persistence.h`) runs the first two at
construction and the last two in `steenrod_barcode(k)`; `barcodes()` in
`Steenrod_barcode.h` is one construction followed by one such call.

| Stage | Function | Header |
|---|---|---|
| R = DV reduction with clearing, per dimension | `compute_reduced_triangular(fbd, maxdim)` | `Steenrod_reduction.h` |
| Ordinary barcode and cocycle representatives | `compute_barcode_and_coho_reps(rt, filtration_values)` | `Steenrod_cocycles.h` |
| Sq^k of every representative | `compute_steenrod_matrix(k, coho_reps, fbd, spx2idx)` | `Steenrod_sq.h` |
| Augmented reduction giving the Steenrod barcode | `compute_steenrod_barcode(k, sm, rt, br, filtration_values)` | `Steenrod_barcode_impl.h` |

```cpp
Barcodes_result barcodes(int k,
                         const Filtration_by_dim& fbd,
                         const std::vector<double>* filtration_values = nullptr,
                         int n_jobs = -1,
                         int maxdim = -1);
```

- `result.ordinary[d]` and `result.steenrod[d]` hold bars
  `{death_index, birth_index}`; `death_index == -1` marks an essential bar.
- With `filtration_values`, bars whose two endpoints have equal values are
  dropped.
- `maxdim` caps the reduction. Degree `maxdim` itself is then unreliable
  (nothing above it was processed); `barcode_values()` below handles this.
- A negative `k` is checked with `STEENRODER_CHECK`, that is, in Debug builds only.
  `barcode_values()` checks it in every build.
- A `k` above the top dimension gives an empty Steenrod barcode, with one
  entry per dimension like any other.

To compute several Steenrod squares of one filtration, use the class: the
reduction, which does not depend on `k`, is then done once.

```cpp
#include <steenroder/Steenrod_persistence.h>

Steenrod_persistence persistence(std::move(fbd));           // or (fbd, values), each with an optional maxdim
const BarcodeByDim& ordinary = persistence.ordinary_barcode();
BarcodeByDim sq1 = persistence.steenrod_barcode(1);
BarcodeByDim sq2 = persistence.steenrod_barcode(2, /*n_jobs=*/4);
```

| Member | Meaning |
|---|---|
| `Steenrod_persistence(Filtration_by_dim, int maxdim = -1)` | Reduce a filtration given by positions only. The object keeps the filtration. |
| `Steenrod_persistence(Filtration_by_dim, std::vector<double> values, int maxdim = -1)` | The same with filtration values; zero-length bars are dropped. |
| `int num_dimensions() const` | Number of entries of every barcode it returns. |
| `const BarcodeByDim& ordinary_barcode() const` | Ordinary barcode. |
| `BarcodeByDim steenrod_barcode(int k, int n_jobs = -1) const` | Sq^k barcode; any number of calls, any `k`. |

An object can be moved, not copied. The values-level functions of the next
section and the Python package compute one `k` per call.

## 6. Barcodes in filtration values

`Steenrod_barcode_values.h` turns index bars into values and applies the
conventions. The Python module calls it.

```cpp
struct Barcode_values {
  std::vector<std::vector<std::array<double, 2>>> finite;   // per dimension: (lower, upper)
  std::vector<std::vector<double>>                infinite; // per dimension: finite endpoint
};

struct Barcode_values_result {
  Barcode_values ordinary, steenrod;
  std::vector<int> problematic_dims;   // absolute variant only
};

Barcode_values_result barcode_values(k, fbd, filtration_values, n_jobs = -1, max_dim = -1);
Barcode_values_result barcode_values_absolute(k, fbd, filtration_values, n_jobs = -1, max_dim = -1);
```

- `max_dim` is the largest dimension *returned*. The reduction is capped at
  `max_dim + 1`, so the bars returned equal those of a full computation.
- A negative `k` throws `std::invalid_argument` in every build type.
- The building blocks `to_values`, `truncate` and `to_absolute` are public.

## 7. Conventions

**Relative (default).** A finite bar is stored as `(a, b)` with `a < b` and
stands for the interval `[a, b)`. An essential bar is stored as its single
finite endpoint `a` and stands for `[-inf, a)`. In the index bars
`{death_index, birth_index}` of section 5, `death_index` is the lower
endpoint; the names are those of the original implementation.

**Absolute.** Finite bars move one dimension down; essential bars stay in
their dimension and read `[a, +inf)`. No stored number changes. The reading
is justified only if the relative ordinary barcode has no essential bars in
degrees `1..max_dim` (the duality condition).
`barcode_values_absolute()` lists the degrees that violate it in
`problematic_dims`; the Python layers turn that list into a `UserWarning`.

## 8. Parallelism

TBB is the only parallel backend. Defining `STEENRODER_USE_TBB`
(`-DSTEENRODER_USE_TBB=ON` with CMake) parallelises the Sq^k stage over
representatives and the Steenrod reduction over dimensions.
`Steenrod_persistence::steenrod_barcode()`, and through it `barcodes()` and
the `barcode_values*()` functions, run inside a `tbb::task_arena` of `n_jobs`
threads (`-1`: the TBB default). The individual stage functions ignore
`n_jobs`. Without `STEENRODER_USE_TBB` everything is serial and `n_jobs` is
ignored.

Results do not depend on the number of threads.

## 9. The Python package

`src/bindings.cpp` exposes one internal function, `_compute`, which:

1. receives the simplices and, optionally, a float64 array of values;
2. releases the GIL;
3. calls `steenroder::filtration_from_simplices` (validation) — when no
   values are given, positions `0, 1, 2, ...` are used;
4. calls `barcode_values` or `barcode_values_absolute`;
5. returns numpy arrays that own their data.

`src/steenroder/__init__.py` checks `k` and `max_dim`, normalises the input,
emits the duality warning and returns `(ordinary, steenrod)`.
`steenroder._ext.use_tbb` tells whether the module was built with TBB.
