#!/bin/sh
# Build the documentation into docs/_build/html.
# Needs steenroder installed and the packages of docs/requirements.txt.
set -e
cd "$(dirname "$0")"
src=_build/src
rm -rf "$src" && mkdir -p "$src"
cp conf.py api.md notebooks.md "$src"
sed 's|(docs/guide.md)|(guide.md)|g' ../README.md > "$src/index.md"
printf '\n```{toctree}\n:hidden:\n\napi\nguide\nnotebooks\nchangelog\n```\n' >> "$src/index.md"
sed 's|(../README.md)|(index.md)|g' guide.md > "$src/guide.md"
cp ../CHANGELOG.md "$src/changelog.md"
cp -R ../notebooks ../data "$src"
PLOTLY_RENDERER="${PLOTLY_RENDERER:-notebook_connected}" python -m sphinx -b html "$src" _build/html "$@"
cp "$src"/notebooks/*.png _build/html/notebooks/
