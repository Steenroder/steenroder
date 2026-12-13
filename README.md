# steenroder

Persistence Steenrod barcodes.

Given a filtered simplicial complex, `steenroder` computes the ordinary
persistence barcode and the Sq^k Steenrod barcode, both with coefficients in
GF(2). The Steenrod barcode records how the Steenrod squares act on persistent
cohomology; it can tell apart filtrations that ordinary persistence cannot.

Ordinary persistence counts, at each scale, the independent classes in each
degree. The Steenrod square Sq^k sends a class of degree n to a class of
degree n + k, and a bar of the Sq^k barcode in degree d spans the scales at
which some class of degree d is Sq^k of a class of degree d - k. Spaces with
the same Betti numbers can differ here: the torus and the Klein bottle both
have mod 2 Betti numbers 1, 2, 1, but Sq^1 from degree 1 to degree 2 is zero
for the torus and non-zero for the Klein bottle. A long Sq^1 bar in degree 2
(with `absolute=True`, see [Output](#output)) thus points to a Klein bottle;
the cyclo-octane notebook does this on data.

Based on:

> U. Lupo, A. M. Medina-Mardones, G. Tauzin, *Persistence Steenrod modules*,
> J. Appl. Comput. Topol. 6 (2022). https://doi.org/10.1007/s41468-022-00093-7

> A. M. Medina-Mardones, *New formulas for cup-i products and fast computation
> of Steenrod squares*, Comput. Geom. 109 (2023).
> https://doi.org/10.1016/j.comgeo.2022.101921

The computation is a C++17 header-only library, wrapped for Python with
nanobind. It is meant to be used next to [GUDHI](https://gudhi.inria.fr/),
which builds the complexes, but does not depend on it.

---

## Python package

### Installation

Version 1.0 is not on PyPI yet: `pip install steenroder` still installs
0.1.0, the original Numba implementation, whose interface is different. Until
the release, install from source:

```bash
git clone https://github.com/Steenroder/steenroder
pip install ./steenroder
```

A build from source needs a C++17 compiler and CMake ≥ 3.26; it uses
scikit-build-core and nanobind. GUDHI is not needed at build time.

After the release:

```bash
pip install steenroder            # NumPy (1.23 or later) is the only dependency
pip install "steenroder[gudhi]"   # also installs GUDHI
```

Wheels will be provided for CPython 3.10 to 3.14 on Linux (x86_64 and aarch64,
glibc and musl), macOS (arm64 and x86_64) and Windows (AMD64). **The wheels
are serial.** The parallel code path uses
[TBB](https://github.com/uxlfoundation/oneTBB), and a portable parallel wheel
would have to bundle or depend on a TBB runtime on every platform; this is
left for a later release. A build from source can enable it:

```bash
pip install . --config-settings=cmake.define.STEENRODER_USE_TBB=ON
```

### Quick start

A filtration is given either as a list of simplices or as a
`gudhi.SimplexTree`.

**From a list of simplices** (no GUDHI needed):

```python
from itertools import combinations
import steenroder

# RP^2, minimal triangulation: all faces of the ten triangles, by dimension.
triangles = [(1,2,4), (2,3,4), (1,3,5), (2,3,5), (1,4,5),
             (1,2,6), (1,3,6), (3,4,6), (2,5,6), (4,5,6)]
faces = {f for t in triangles for d in (1, 2, 3) for f in combinations(t, d)}
filtration = sorted(faces, key=lambda f: (len(f), f))

ordinary, steenrod = steenroder.barcodes(1, filtration)

finites, infinites = steenrod
print(infinites[2])    # one essential Sq^1 bar in degree 2: RP^2 is non-orientable
```

**From a GUDHI simplex tree**, of any origin (Rips, alpha, cubical-to-simplicial,
built by hand):

```python
import gudhi
import numpy as np
import steenroder

points = np.random.default_rng(0).random((40, 3))
simplex_tree = gudhi.RipsComplex(points=points, max_edge_length=1.5) \
                    .create_simplex_tree(max_dimension=3)

ordinary, steenrod = steenroder.barcodes(1, simplex_tree)
```

**From a point cloud or a distance matrix**, in one call (GUDHI builds the
Vietoris-Rips complex):

```python
ordinary, steenrod = steenroder.rips_barcodes(
    1, points, max_edge_length=1.5, max_dimension=3,
    absolute=True, max_dim=2)
```

The Sq^k barcode in degree `d` needs the `(d + 1)`-simplices, so a Rips
complex has to be built one dimension higher than the highest degree of
interest, and `max_dim` drops the top degree. `absolute=True` gives the
degrees and intervals of the usual persistent homology barcode; see
[Output](#output).

### Functions

`steenroder.barcodes(k, filtration, filtration_values=None, *, absolute=False, max_dim=None, n_jobs=-1)`

| Parameter | Meaning |
|---|---|
| `k` | The Steenrod square Sq^k; a non-negative integer. |
| `filtration` | Either the simplices in the order they enter, each a sequence of vertex ids, faces before cofaces; or a `gudhi.SimplexTree` (more precisely, any object whose `get_filtration()` yields `(simplex, value)` pairs in filtration order). |
| `filtration_values` | For a list of simplices: one non-decreasing value per simplex. If omitted, the position of each simplex is its value. Must not be given with a simplex tree, which carries its own values. |
| `absolute` | `False` (default): relative-cohomology convention. `True`: absolute convention. |
| `max_dim` | Largest dimension returned. Only the output is truncated, never the complex. |
| `n_jobs` | Maximum number of threads in a TBB build; ignored in a serial build, such as the wheels. |

Bars with equal endpoints are discarded. Invalid input raises `ValueError`
with the position of the offending simplex or value.

`steenroder.barcodes_from_simplex_tree(k, simplex_tree, *, absolute=False, max_dim=None, n_jobs=-1)`
is the same computation for a simplex tree only; it raises `TypeError` for
anything else.

`steenroder.rips_barcodes(k, points=None, *, distance_matrix=None, max_edge_length=inf, max_dimension, collapse_edges=True, absolute=False, max_dim=None, n_jobs=-1)`
builds the Vietoris-Rips complex of `points` or of `distance_matrix` (exactly
one of the two) with `gudhi.RipsComplex`, up to simplices of dimension
`max_dimension`, and returns its barcodes. As in 0.1.0, the 1-skeleton is
first simplified by edge collapse, repeated until nothing changes; this keeps
the barcodes in degrees below `max_dimension` (up to bars of length zero) and
usually makes the complex much smaller. `collapse_edges=False`
builds the full complex. It raises `ImportError`, with the
command to install GUDHI, when GUDHI is missing.

GUDHI is imported only inside `rips_barcodes`; `import steenroder` never
imports it.

The filtration constructors of 0.1.0 are kept, in `steenroder.preprocessing`
and at the top level; they need no dependency and return the filtrations of
0.1.0, in colexicographic order (lexicographic on the reversed vertex tuple,
GUDHI's order for simplices of equal filtration value):

| Function | Returns |
|---|---|
| `make_simplices(top_faces)` | every face of the given simplices |
| `make_filtration(simplices)` | a filtration of the complex |
| `cone(simplices)` | a filtration of the cone, apex one more than the largest vertex |
| `suspension(simplices)` | a filtration of the unreduced suspension |
| `sphere(n)` | a filtration of the boundary of the (n + 1)-simplex on the vertices 1, ..., n + 2 |
| `wedge(simplices_1, simplices_2)` | a filtration of the wedge: the largest vertex of the first complex is identified with the smallest of the second |

```python
from steenroder import barcodes, sphere, suspension, wedge
ordinary, steenrod = barcodes(1, wedge(sphere(1), suspension(sphere(1))))
```

### Output

Every function returns `(ordinary, steenrod)`. Each barcode is a pair
`(finites, infinites)` of lists indexed by cohomological degree. In the
Steenrod barcode the degree is that of the image: `steenrod` in degree `d`
holds the bars of the classes Sq^k(x) with x of degree `d - k`.

- `finites[d]` is a float array of shape `(n_bars, 2)`; a row `(a, b)`, with
  `a < b`, is the bar `[a, b)`.
- `infinites[d]` is a float array of shape `(n_bars,)` with the single finite
  endpoint `a` of each essential bar.

In the relative convention (default) an essential bar is `[-inf, a)`. With
`absolute=True` finite bars move one dimension down, essential bars stay in
place and read `[a, +inf)`; the stored numbers do not change. A class of
degree `d` that dies within the filtration is thus a finite bar in degree
`d + 1` by default and in degree `d` with `absolute=True`. For the
ordinary barcode the two conventions are equivalent, and the absolute one is
the usual persistent homology barcode (de Silva, Morozov, Vejdemo-Johansson,
*Dualities in persistent (co)homology*, 2011). For the Steenrod barcode they
are known to be equivalent only in the degrees where the relative ordinary
barcode has no essential bar (*Persistence Steenrod modules*, Section 4.2). A
`UserWarning` names the degrees in `1..max_dim` where this fails; there the bars returned
with `absolute=True` need not be the Steenrod barcode of absolute cohomology.

### Relation to GUDHI

The same C++ headers are proposed for inclusion in GUDHI
([pull request 1332](https://github.com/GUDHI/gudhi-devel/pull/1332)). This
package does not depend on that pull request: it works with the GUDHI releases
on PyPI and without GUDHI. See section 11 of [`docs/guide.md`](docs/guide.md).

### Relation to steenroder 0.1.0

Version 0.1.0 is the original Numba implementation. This package accepts the
same `filtration` input and the same `filtration_values`, keeps the filtration
constructors, and agrees with 0.1.0 on every case of `tests/test_reference.py`.
It differs as follows:

- the output is the `(finites, infinites)` format above, in filtration values,
  instead of arrays of filtration indices with `-1` for essential bars;
- `max_dim` truncates the output only, whereas 0.1.0's `maxdim` removed the
  higher-dimensional simplices from the complex, which can change the bars in
  the top dimension;
- `absolute` is keyword-only, and `rips_barcodes` takes GUDHI's parameter
  names;
- invalid input raises `ValueError`;
- the pipeline functions and `plot_diagrams` are not part of this package.

The keywords and argument orders of 0.1.0 that 1.0 no longer accepts raise
`TypeError` with an explanation, so no call written for 0.1.0 returns
different bars without notice. `CHANGELOG.md` has the full list and the
corresponding 1.0 calls. Code that has to keep working unchanged can pin
`pip install "steenroder<1"`.

### License

MIT; see `LICENSE`.

### Citing

Please cite the two articles above; `CITATION.cff` has them in machine-readable
form.

---

## C++ library

### Layout

```
.
├── include/gudhi/         canonical headers, identical to GUDHI's module
│   ├── Steenrod_persistence.h      class: one reduction, Sq^k for any number of k
│   ├── Steenrod_barcode.h          barcodes(): the whole pipeline, in indices
│   ├── Steenrod_barcode_values.h   barcode_values(): the same in filtration values
│   ├── Steenrod_barcode_impl.h     Steenrod reduction
│   ├── Steenrod_sq.h               Sq^k on cocycle representatives
│   ├── Steenrod_cocycles.h         ordinary barcode and representatives
│   ├── Steenrod_reduction.h        R = DV reduction
│   ├── Steenrod_types.h, Steenrod_utils.h
├── shim/gudhi/Debug_utils.h   stand-in for the one GUDHI header they include
├── include/steenroder/    standalone helpers (not part of GUDHI)
│   ├── filtration.hpp              validate a simplex list, group by dimension
│   ├── preprocessing.hpp           make_filtration_from_top()
│   └── from_simplex_tree.hpp       any simplex-tree-like type → filtration
├── src/bindings.cpp       nanobind module of the Python package
├── src/steenroder/        the Python package
├── tests/                 Catch2 (C++), Boost (GUDHI's own test) and pytest
├── benchmarks/            timing programs; compare_with_0_1_0.py times 1.0 against 0.1.0
└── tools/sync_gudhi.sh    keeps include/gudhi and the GUDHI tree identical
```

The algorithm lives only in `include/gudhi`. Everything else converts input
and output.

### Build and test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build
```

Options:

| Option | Default | Effect |
|---|---|---|
| `STEENRODER_USE_TBB` | `OFF` | Define `GUDHI_USE_TBB` and link TBB; serial otherwise. |
| `BUILD_TESTS` | `ON` | Catch2 tests (fetches Catch2). |
| `BUILD_GUDHI_TESTS` | `OFF` | GUDHI's Boost unit test, compiled against these headers (needs Boost). |
| `BUILD_BENCHMARKS` | `OFF` | Timing programs. |
| `BUILD_PYTHON_EXT` | `OFF` | The nanobind module; normally built through `pip`. |

Without CMake, add `include/` and `shim/` to the include path and compile as
C++17:

```bash
c++ -std=c++17 -O2 -I include -I shim your_program.cpp
```

### Usage

```cpp
#include <gudhi/Steenrod_barcode.h>
#include "steenroder/preprocessing.hpp"

using namespace Gudhi::steenrod_persistence;

std::vector<Simplex> top = {
    {1,2,4}, {2,3,4}, {1,3,5}, {2,3,5}, {1,4,5},
    {1,2,6}, {1,3,6}, {3,4,6}, {2,5,6}, {4,5,6}};

auto result = barcodes(1, steenroder::make_filtration_from_top(top));
// result.ordinary[d], result.steenrod[d]: bars {death_index, birth_index};
// death_index == -1 marks an essential bar.
```

To compute several Sq^k of one filtration with a single reduction, construct
a `Steenrod_persistence` (`gudhi/Steenrod_persistence.h`) and call
`steenrod_barcode(k)` for each `k`; `barcodes()` is a shorthand for one such
call.

`barcode_values()` and `barcode_values_absolute()` in
`gudhi/Steenrod_barcode_values.h` return the same bars as filtration values,
split into finite and essential bars. See `docs/guide.md` in the repository.

### Python tests

```bash
pip install ".[test]"
cd tests && python -m pytest
```

Cases in `test_barcodes_providers.py` run against this package and, when a
GUDHI build with the Steenrod module is importable, against GUDHI; the two
must return equal arrays. `test_reference.py` compares with the frozen 0.1.0
implementation and is skipped when it, or numba, is not available.
