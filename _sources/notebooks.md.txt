# Notebooks

The notebooks of 0.1.0, ported to steenroder 1.0, and two worked examples
added in 1.1, with the output of a run at build time. They are in the `notebooks` folder of the repository, with the
modules `examples.py` and `plotting.py` they import; the data are in `data`.
The notebooks `flat_Klein_bottle` and `cyclo-octane` under `examples` also
need giotto-tda, numba, SciPy, scikit-learn, hdbscan, Matplotlib and a LaTeX
installation.

The notebooks `earthquakes` and `crystal_orientations` under `examples` are
worked examples on public data. They need GUDHI, SciPy, pandas
and Matplotlib, and download their data into `notebooks/examples/data` when
they are run: 23 MB from the Global CMT catalogue and 192 MB from Zenodo.
The second one needs about 3 GB of memory.

```{toctree}
:maxdepth: 2

notebooks/barcode
notebooks/st_barcode
notebooks/squares
notebooks/rpn
notebooks/cp2
notebooks/examples/flat_Klein_bottle
notebooks/examples/cyclo-octane
notebooks/examples/earthquakes
notebooks/examples/crystal_orientations
```
