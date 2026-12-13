/*    This file is part of steenroder - https://github.com/Steenroder/steenroder - released under the MIT license.
 *    See the file LICENSE for details.
 *    Author(s):       Anibal M. Medina-Mardones
 *
 *    Copyright (C) 2026 Steenroder
 */

#ifndef STEENROD_TYPES_H_
#define STEENROD_TYPES_H_

#include <array>
#include <cstdint>
#include <vector>

namespace steenroder {

/** \brief Index type used throughout the module.
 *
 * ``std::int32_t`` suffices for any realistic filtered complex: simplex indices
 * never exceed 2B, and the 32-bit width improves cache utilisation in the
 * inner reduction loops compared to a 64-bit alternative.
 *
 * \ingroup steenrod_persistence
 */
using Index = std::int32_t;

/** \brief A column of the boundary/coboundary matrix.
 *
 * Stored as a sorted (ascending) list of row indices. Sorted order is an
 * invariant maintained by every operation acting on a ``Column``.
 *
 * \ingroup steenrod_persistence
 */
using Column = std::vector<Index>;

/** \brief A simplex: a sorted list of vertex indices.
 *
 * \ingroup steenrod_persistence
 */
using Simplex = std::vector<Index>;

/** \brief One persistence bar.
 *
 * Layout is ``{death_index, birth_index}`` (cohomology convention).
 * A ``death_index`` equal to ``-1`` marks an essential (infinite) bar.
 *
 * \ingroup steenrod_persistence
 */
using Bar = std::array<Index, 2>;

/** \brief All bars in one homological dimension. \ingroup steenrod_persistence */
using Barcode = std::vector<Bar>;

/** \brief Full barcode: one ``Barcode`` per dimension. \ingroup steenrod_persistence */
using BarcodeByDim = std::vector<Barcode>;

/** \brief A cohomology representative: a sorted list of *relative* (within-dim) indices.
 * \ingroup steenrod_persistence
 */
using CohoRep = std::vector<Index>;

}  // namespace steenroder

#endif  // STEENROD_TYPES_H_
