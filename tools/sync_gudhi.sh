#!/bin/sh
# Generate the GUDHI copy of the steenroder headers and of their Boost unit
# test, for the Steenrod_persistence module proposed to GUDHI.
#
# Usage:
#   tools/sync_gudhi.sh --check          [GUDHI_TREE]
#   tools/sync_gudhi.sh --push-to-gudhi  [GUDHI_TREE]
#
# GUDHI_TREE is the root of a gudhi-devel checkout. It is taken from the
# argument, else from the environment variable GUDHI_TREE, else it defaults to
# ../gudhi-devel relative to this repository.
#
#   --check          Exit 0 when the GUDHI tree holds exactly the generated
#                    files; otherwise print the differences and exit 1.
#   --push-to-gudhi  Write the generated files into the GUDHI tree.
#
# Sources: include/steenroder/Steenrod_*.h (except Steenrod_check.h) and
# tests/boost/test_steenrod_barcode.cpp. The GUDHI copy differs only in
# GUDHI's file header, the include path <gudhi/...>, the namespace
# Gudhi::steenrod_persistence and the macros GUDHI_CHECK (from
# <gudhi/Debug_utils.h>) and GUDHI_USE_TBB. The script never runs git.

set -eu

usage() {
  sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
}

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
  usage >&2
  exit 2
fi

mode=$1
repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
gudhi_tree=${2:-${GUDHI_TREE:-$repo_root/../gudhi-devel}}

case $mode in
  --check|--push-to-gudhi) ;;
  -h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac

gudhi_inc=$gudhi_tree/src/Steenrod_persistence/include/gudhi
gudhi_test=$gudhi_tree/src/Steenrod_persistence/test
if [ ! -d "$gudhi_inc" ]; then
  echo "sync_gudhi.sh: not a GUDHI tree with Steenrod_persistence: $gudhi_tree" >&2
  exit 2
fi

# Translate one file of this repository into its GUDHI form.
to_gudhi() {
  perl -0pe '
    s{\A/\*.*?\*/\n}{/*    This file is part of the Gudhi Library - https://gudhi.inria.fr/ - which is released under MIT.
 *    See file LICENSE or go to https://gudhi.inria.fr/licensing/ for full license details.
 *    Author(s):       Anibal M. Medina-Mardones
 *
 *    Copyright (C) 2026 Steenroder
 *
 *    Modification(s):
 *      - YYYY/MM Author: Description of the modification
 */
}s;
    s{#include <steenroder/Steenrod_check\.h>}{#include <gudhi/Debug_utils.h>}g;
    s{#include <steenroder/Steenrod_}{#include <gudhi/Steenrod_}g;
    s{STEENRODER_CHECK}{GUDHI_CHECK}g;
    s{STEENRODER_USE_TBB}{GUDHI_USE_TBB}g;
    s|^namespace steenroder \{$|namespace Gudhi \{\n\nnamespace steenrod_persistence \{|mg;
    s|^\}  // namespace steenroder$|\}  // namespace steenrod_persistence\n\n\}  // namespace Gudhi|mg;
    s{using namespace steenroder;}{using namespace Gudhi::steenrod_persistence;}g;
  ' "$1"
}

generated=$(mktemp -d)
trap 'rm -rf "$generated"' EXIT
mkdir -p "$generated/include" "$generated/test"
for f in "$repo_root"/include/steenroder/Steenrod_*.h; do
  name=$(basename "$f")
  [ "$name" = Steenrod_check.h ] && continue
  to_gudhi "$f" > "$generated/include/$name"
done
to_gudhi "$repo_root/tests/boost/test_steenrod_barcode.cpp" > "$generated/test/test_steenrod_barcode.cpp"

status=0
case $mode in
  --check)
    for f in "$generated"/include/* "$gudhi_inc"/Steenrod_*.h; do
      name=$(basename "$f")
      if [ ! -e "$generated/include/$name" ]; then
        echo "only in GUDHI: $gudhi_inc/$name"; status=1
      elif [ ! -e "$gudhi_inc/$name" ]; then
        echo "missing in GUDHI: $gudhi_inc/$name"; status=1
      fi
    done
    for pair in "include:$gudhi_inc" "test:$gudhi_test"; do
      sub=${pair%%:*}; dst_dir=${pair#*:}
      for f in "$generated/$sub"/*; do
        dst=$dst_dir/$(basename "$f")
        if [ -e "$dst" ] && ! cmp -s "$f" "$dst"; then
          diff -u "$dst" "$f" || true
          status=1
        fi
      done
    done
    if [ $status -eq 0 ]; then
      echo "sync_gudhi.sh: in sync with $gudhi_tree"
    else
      echo "sync_gudhi.sh: OUT OF SYNC with $gudhi_tree" >&2
    fi
    ;;
  --push-to-gudhi)
    for pair in "include:$gudhi_inc" "test:$gudhi_test"; do
      sub=${pair%%:*}; dst_dir=${pair#*:}
      for f in "$generated/$sub"/*; do
        dst=$dst_dir/$(basename "$f")
        if [ ! -e "$dst" ] || ! cmp -s "$f" "$dst"; then
          cp "$f" "$dst"
          echo "wrote $dst"
        fi
      done
    done
    for f in "$gudhi_inc"/Steenrod_*.h; do
      [ -e "$generated/include/$(basename "$f")" ] || {
        echo "left in GUDHI, no longer generated: $f" >&2; status=1; }
    done
    ;;
esac
exit $status
