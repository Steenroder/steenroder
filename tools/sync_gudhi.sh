#!/bin/sh
# Keep the canonical Steenrod_persistence headers and Boost unit test in this
# repository and the copies in a GUDHI source tree byte-identical.
#
# Usage:
#   tools/sync_gudhi.sh --check          [GUDHI_TREE]
#   tools/sync_gudhi.sh --push-to-gudhi  [GUDHI_TREE]
#
# GUDHI_TREE is the root of a gudhi-devel checkout. It is taken from the
# argument, else from the environment variable GUDHI_TREE, else it defaults to
# ../gudhi-devel relative to this repository.
#
#   --check          Exit 0 when every file is identical on both sides;
#                    otherwise print a diff and exit 1.
#   --push-to-gudhi  Copy the files from this repository into the GUDHI tree.
#                    Only files are written; git is never run.
#
# Synced set: include/gudhi/Steenrod_*.h and tests/gudhi/test_steenrod_barcode.cpp.
# The shim directory (shim/) is deliberately not part of it.

set -eu

usage() {
  sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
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

local_inc=$repo_root/include/gudhi
gudhi_inc=$gudhi_tree/src/Steenrod_persistence/include/gudhi

if [ ! -d "$gudhi_inc" ]; then
  echo "sync_gudhi.sh: not a GUDHI tree with Steenrod_persistence: $gudhi_tree" >&2
  exit 2
fi

local_test=$repo_root/tests/gudhi
gudhi_test=$gudhi_tree/src/Steenrod_persistence/test

# Emit "local-path<TAB>gudhi-path" for every file of the synced set: the
# Steenrod_*.h headers and the Boost unit test. For the headers the union of
# the names present on either side is taken, so that additions and removals
# are detected as well.
pairs() {
  {
    for f in "$local_inc"/Steenrod_*.h "$gudhi_inc"/Steenrod_*.h; do
      [ -e "$f" ] && basename "$f"
    done
  } | sort -u | while read -r name; do
    printf '%s\t%s\n' "$local_inc/$name" "$gudhi_inc/$name"
  done
  printf '%s\t%s\n' "$local_test/test_steenrod_barcode.cpp" "$gudhi_test/test_steenrod_barcode.cpp"
}

status=0
tab=$(printf '\t')

case $mode in
  --check)
    pairs | {
      while IFS=$tab read -r src dst; do
        if [ ! -e "$src" ]; then
          echo "missing here:     $src"
          status=1
        elif [ ! -e "$dst" ]; then
          echo "missing in GUDHI: $dst"
          status=1
        elif ! cmp -s "$src" "$dst"; then
          diff -u "$dst" "$src" || true
          status=1
        fi
      done
      if [ $status -eq 0 ]; then
        echo "sync_gudhi.sh: in sync with $gudhi_tree"
      else
        echo "sync_gudhi.sh: OUT OF SYNC with $gudhi_tree" >&2
      fi
      exit $status
    }
    ;;
  --push-to-gudhi)
    pairs | {
      while IFS=$tab read -r src dst; do
        if [ ! -e "$src" ]; then
          echo "not copied (missing here, left untouched in GUDHI): $dst" >&2
          status=1
          continue
        fi
        if [ -e "$dst" ] && cmp -s "$src" "$dst"; then
          continue
        fi
        mkdir -p "$(dirname "$dst")"
        cp "$src" "$dst"
        echo "copied $src -> $dst"
      done
      exit $status
    }
    ;;
esac
