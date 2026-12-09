/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       David Salinas
 *
 *    Copyright (C) 2014 Inria
 *
 *    Modification(s):
 *      - 2026/12 Reduced to a minimal stand-in for standalone builds of the
 *        Steenrod_persistence headers outside the GUDHI tree: only GUDHI_DEBUG
 *        and GUDHI_CHECK are kept, with unchanged semantics.
 */

// Stand-in for GUDHI's <gudhi/Debug_utils.h>.
//
// This file lives in a separate include directory (shim/) and must never be
// copied into the GUDHI tree, where the real header is used instead.

#ifndef DEBUG_UTILS_H_
#define DEBUG_UTILS_H_

#ifndef NDEBUG
  // GUDHI_DEBUG is the Gudhi official flag for debug mode.
  #define GUDHI_DEBUG
#endif

// GUDHI_CHECK throw an exception if expression is false in debug mode, but does nothing in release mode
// Could assert in release mode, but cmake sets NDEBUG (for "NO DEBUG") in this mode, means assert does nothing.
#ifdef GUDHI_DEBUG
  #define GUDHI_CHECK(expression, excpt) ((expression) ? (void) 0 : (throw excpt))
#else
  #define GUDHI_CHECK(expression, excpt) (void) 0
#endif

#endif  // DEBUG_UTILS_H_
