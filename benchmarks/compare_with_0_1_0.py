#!/usr/bin/env python3
"""Sq^2 on iterated suspensions of CP^2: steenroder 1.0 against 0.1.0.

Usage::

    python benchmarks/compare_with_0_1_0.py                      # 1.0 alone
    python benchmarks/compare_with_0_1_0.py --reference PATH     # both

The complexes are the suspensions S^n CP^2, n = 1, ..., ``--suspensions``,
of the 9-vertex triangulation of CP^2, each with 3 times the simplices of
the previous one.  The filtration is the list of simplices returned by
``steenroder.suspension`` (colexicographic order), and both versions receive
the same list.  Every computation is ``barcodes(2, filtration)``, relative
convention, serial, timed end to end; the time reported is the best of
``--repeats`` calls.

steenroder 0.1.0 (the Numba implementation) is not a dependency of this
package and is not installed by it.  The two versions have the same import
name, so 0.1.0 is never installed next to 1.0 either: it is read from a
checkout of the tag ``v0.1.0`` and loaded under another module name.

    git worktree add ../steenroder-0.1.0 v0.1.0
    pip install numba psutil gudhi plotly        # what 0.1.0 imports
    python benchmarks/compare_with_0_1_0.py --reference ../steenroder-0.1.0

With ``--reference`` the barcodes of the two versions are compared first,
and the columns of 0.1.0 are added: the first call on each complex, which
includes the Numba compilation for the new dimension, and the best of the
later calls.
"""

import argparse
import importlib.util
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

import steenroder

K = 2

TOP_CP2 = (
    (1, 2, 4, 5, 6), (2, 3, 5, 6, 4), (3, 1, 6, 4, 5),
    (1, 2, 4, 5, 9), (2, 3, 5, 6, 7), (3, 1, 6, 4, 8),
    (2, 3, 6, 4, 9), (3, 1, 4, 5, 7), (1, 2, 5, 6, 8),
    (3, 1, 5, 6, 9), (1, 2, 6, 4, 7), (2, 3, 4, 5, 8),
    (4, 5, 7, 8, 9), (5, 6, 8, 9, 7), (6, 4, 9, 7, 8),
    (4, 5, 7, 8, 3), (5, 6, 8, 9, 1), (6, 4, 9, 7, 2),
    (5, 6, 9, 7, 3), (6, 4, 7, 8, 1), (4, 5, 8, 9, 2),
    (6, 4, 8, 9, 3), (4, 5, 9, 7, 1), (5, 6, 7, 8, 2),
    (7, 8, 1, 2, 3), (8, 9, 2, 3, 1), (9, 7, 3, 1, 2),
    (7, 8, 1, 2, 6), (8, 9, 2, 3, 4), (9, 7, 3, 1, 5),
    (8, 9, 3, 1, 6), (9, 7, 1, 2, 4), (7, 8, 2, 3, 5),
    (9, 7, 2, 3, 6), (7, 8, 3, 1, 4), (8, 9, 1, 2, 5),
)


def load_reference(path):
    """Load the 0.1.0 package found in ``path`` as ``steenroder_reference``."""
    init = Path(path) / "steenroder" / "__init__.py"
    if not (init.parent / "core.py").exists():
        sys.exit(f"{path}: not a checkout of steenroder 0.1.0 "
                 "(steenroder/core.py is missing)")
    spec = importlib.util.spec_from_file_location("steenroder_reference", init)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def normalize(barcode):
    """``(finites, infinites)`` of 1.0 as ``{dimension: sorted bars}``."""
    finites, infinites = barcode
    out = {}
    for d in range(len(finites)):
        bars = [(float(a), float(b)) for a, b in finites[d]]
        bars += [(-math.inf, float(a)) for a in infinites[d]]
        if bars:
            out[d] = sorted(bars)
    return out


def normalize_reference(barcode):
    """Rows ``(death, birth)`` of 0.1.0, death ``-1`` for an essential bar."""
    out = {}
    for d, rows in enumerate(barcode):
        bars = [(-math.inf if a == -1 else float(a), float(b)) for a, b in rows]
        if bars:
            out[d] = sorted(bars)
    return out


def best(function, repeats):
    times = []
    for _ in range(repeats):
        tic = time.perf_counter()
        function()
        times.append(time.perf_counter() - tic)
    return min(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", metavar="PATH",
                        help="checkout of the tag v0.1.0")
    parser.add_argument("--suspensions", type=int, default=5,
                        help="largest number of suspensions (default 5)")
    parser.add_argument("--repeats", type=int, default=5,
                        help="timed calls per complex (default 5)")
    args = parser.parse_args()

    reference = load_reference(args.reference) if args.reference else None

    print(f"{platform.platform()}, Python {platform.python_version()}, "
          f"NumPy {np.__version__}, steenroder {steenroder.__version__}")
    header = ["complex", "dim", "simplices", "Sq^2 bars", "1.0 (s)"]
    if reference:
        import numba
        print(f"reference: steenroder {reference.__version__}, "
              f"Numba {numba.__version__}")
        header += ["same barcodes", "0.1.0 first call (s)", "0.1.0 (s)", "ratio"]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))

    filtration = steenroder.make_simplices(TOP_CP2)
    for n in range(1, args.suspensions + 1):
        filtration = steenroder.suspension(filtration)
        dim = max(len(simplex) for simplex in filtration) - 1

        ordinary, steenrod = steenroder.barcodes(K, filtration, n_jobs=1)
        n_bars = sum(len(a) + len(b) for a, b in zip(*steenrod))
        t_new = best(lambda: steenroder.barcodes(K, filtration, n_jobs=1),
                     args.repeats)
        row = [f"S^{n} CP^2", dim, len(filtration), n_bars, f"{t_new:.4f}"]

        if reference:
            # 0.1.0 is given its own list: some of its functions reorder
            # their argument in place.
            tic = time.perf_counter()
            ref_ordinary, ref_steenrod = reference.barcodes(
                K, list(filtration), n_jobs=1)
            first = time.perf_counter() - tic
            same = (normalize(ordinary) == normalize_reference(ref_ordinary)
                    and normalize(steenrod) == normalize_reference(ref_steenrod))
            t_ref = best(lambda: reference.barcodes(K, list(filtration), n_jobs=1),
                         args.repeats)
            row += ["yes" if same else "NO", f"{first:.2f}", f"{t_ref:.4f}",
                    f"{t_ref / t_new:.1f}"]

        print("| " + " | ".join(str(x) for x in row) + " |", flush=True)


if __name__ == "__main__":
    main()
