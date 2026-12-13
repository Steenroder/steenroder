# Sphinx configuration.  Build with docs/build.sh.
import os
from importlib.metadata import version as _version

project = "steenroder"
author = "the steenroder authors"
copyright = "2022-2026, the steenroder authors"
release = version = _version("steenroder")

extensions = ["myst_nb", "sphinx.ext.autodoc", "sphinx.ext.napoleon"]
exclude_patterns = ["**.ipynb_checkpoints", "data"]

myst_heading_anchors = 3
myst_enable_extensions = ["dollarmath", "amsmath"]
suppress_warnings = ["myst.header"]

# The notebooks are stored without outputs and run at build time.
# NB_EXECUTION_MODE=off builds without running them; NB_EXCLUDE lists
# patterns of notebooks not to run (the two under examples/ are slow and
# need the packages of requirements.txt marked "examples").
nb_execution_mode = os.environ.get("NB_EXECUTION_MODE", "cache")
nb_execution_excludepatterns = os.environ.get("NB_EXCLUDE", "").split()
nb_execution_timeout = 3600
nb_execution_raise_on_error = True

html_theme = "pydata_sphinx_theme"
html_title = f"steenroder {release}"
html_theme_options = {"github_url": "https://github.com/Steenroder/steenroder"}
html_show_sourcelink = False
html_js_files = ["https://cdn.plot.ly/plotly-3.5.0.min.js"]
