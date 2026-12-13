/*    This file is part of steenroder - https://github.com/Steenroder/steenroder - released under the MIT license.
 *    See the file LICENSE for details.
 *    Author(s):       Anibal M. Medina-Mardones
 *
 *    Copyright (C) 2026 Steenroder
 */

#ifndef STEENROD_CHECK_H_
#define STEENROD_CHECK_H_

// STEENRODER_CHECK(expression, exception) throws the exception when the
// expression is false in a Debug build (NDEBUG undefined), and does nothing
// otherwise.
#ifndef NDEBUG
  #define STEENRODER_CHECK(expression, excpt) ((expression) ? (void) 0 : (throw excpt))
#else
  #define STEENRODER_CHECK(expression, excpt) (void) 0
#endif

#endif  // STEENROD_CHECK_H_
