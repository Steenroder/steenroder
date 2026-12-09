// nanobind module of the standalone ``steenroder`` Python package.
//
// The computation is the one of the canonical headers in include/gudhi; this
// file only converts between Python objects and C++ containers.  It does not
// depend on GUDHI beyond those headers (no Simplex_tree, no GUDHI Python
// utilities).

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include <gudhi/Steenrod_barcode_values.h>

#include "steenroder/filtration.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace sp = Gudhi::steenrod_persistence;

namespace {

using Values_array = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// Copy ``n_rows * n_cols`` doubles into a new numpy array that owns its data.
// ``n_cols == 0`` gives a 1-D array of shape ``(n_rows,)``.
nb::object make_array(const double* src, std::size_t n_rows, std::size_t n_cols) {
  const std::size_t n = n_rows * (n_cols == 0 ? 1 : n_cols);
  double* data = new double[n];
  for (std::size_t i = 0; i < n; ++i) data[i] = src[i];
  nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
  if (n_cols == 0) {
    return nb::cast(nb::ndarray<nb::numpy, double>(data, {n_rows}, owner));
  }
  return nb::cast(nb::ndarray<nb::numpy, double>(data, {n_rows, n_cols}, owner));
}

// ``(finites_per_dim, infinites_per_dim)``: finite bars as arrays of shape
// ``(n_bars, 2)``, essential bars as arrays of shape ``(n_bars,)``.
nb::tuple wrap_values(const sp::Barcode_values& v) {
  nb::list finite_per_dim;
  nb::list infinite_per_dim;
  for (std::size_t d = 0; d < v.finite.size(); ++d) {
    // std::array<double, 2> is contiguous, so the rows can be read as one block.
    const double* fin = v.finite[d].empty() ? nullptr : v.finite[d].front().data();
    finite_per_dim.append(make_array(fin, v.finite[d].size(), 2));
    infinite_per_dim.append(make_array(v.infinite[d].data(), v.infinite[d].size(), 0));
  }
  return nb::make_tuple(finite_per_dim, infinite_per_dim);
}

// A vertex id from any integer-like Python object (int, numpy integer, ...).
// Floats and other non-integers are rejected, as are values outside 32 bits.
sp::Index to_vertex(nb::handle h) {
  long long v;
  if (PyLong_Check(h.ptr())) {
    v = PyLong_AsLongLong(h.ptr());
  } else {
    PyObject* as_int = PyNumber_Index(h.ptr());
    if (as_int == nullptr) {
      PyErr_Clear();
      throw nb::type_error("every vertex of the filtration must be an integer");
    }
    v = PyLong_AsLongLong(as_int);
    Py_DECREF(as_int);
  }
  if (v == -1 && PyErr_Occurred()) {
    PyErr_Clear();
    throw nb::type_error("every vertex of the filtration must be an integer that fits in 32 bits");
  }
  if (v < std::numeric_limits<sp::Index>::min() || v > std::numeric_limits<sp::Index>::max()) {
    throw nb::type_error("every vertex of the filtration must be an integer that fits in 32 bits");
  }
  return static_cast<sp::Index>(v);
}

// A simplex from any iterable of vertex ids (list, tuple, set, array, ...).
sp::Simplex to_simplex(nb::handle h) {
  sp::Simplex spx;
  PyObject* it = PyObject_GetIter(h.ptr());
  if (it == nullptr) {
    PyErr_Clear();
    throw nb::type_error("every simplex of the filtration must be an iterable of vertices");
  }
  nb::object iterator = nb::steal(it);
  while (PyObject* item = PyIter_Next(iterator.ptr())) {
    nb::object vertex = nb::steal(item);
    spx.push_back(to_vertex(vertex));
  }
  if (PyErr_Occurred()) throw nb::python_error();
  return spx;
}

// Wall-clock seconds spent in each stage of the last call to ``_compute``.
struct Timings {
  double extraction = 0, validation = 0, computation = 0, wrapping = 0;
};
Timings last_timings;

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Returns ``(ordinary, steenrod, problematic_dims)``.  ``problematic_dims`` is
// always empty when ``absolute`` is false.
//
// ``source`` is an iterable.  When ``pairs`` is false its items are simplices
// and ``values`` optionally gives their filtration values.  When ``pairs`` is
// true its items are ``(simplex, filtration_value)`` pairs, as yielded by
// ``gudhi.SimplexTree.get_filtration()``, and ``values`` must be None; the
// iterable is consumed here, without an intermediate Python list.
nb::tuple compute(int k,
                  nb::handle source,
                  std::optional<Values_array> values,
                  bool pairs,
                  bool absolute,
                  int n_jobs,
                  int max_dim) {
  Timings timings;
  auto t0 = std::chrono::steady_clock::now();

  std::vector<sp::Simplex> simplices;
  std::vector<double> fv;
  bool has_values = pairs || values.has_value();
  {
    PyObject* it = PyObject_GetIter(source.ptr());
    if (it == nullptr) {
      PyErr_Clear();
      throw nb::type_error("filtration must be an iterable of simplices");
    }
    nb::object iterator = nb::steal(it);
    Py_ssize_t hint = PyObject_Size(source.ptr());
    if (hint < 0) {
      PyErr_Clear();
    } else {
      simplices.reserve(static_cast<std::size_t>(hint));
      if (pairs) fv.reserve(static_cast<std::size_t>(hint));
    }
    while (PyObject* raw_item = PyIter_Next(iterator.ptr())) {
      nb::object item = nb::steal(raw_item);
      if (pairs) {
        if (!PyTuple_Check(item.ptr()) || PyTuple_Size(item.ptr()) != 2) {
          throw nb::type_error("get_filtration() must yield (simplex, filtration_value) pairs");
        }
        simplices.push_back(to_simplex(PyTuple_GetItem(item.ptr(), 0)));
        const double value = PyFloat_AsDouble(PyTuple_GetItem(item.ptr(), 1));
        if (value == -1.0 && PyErr_Occurred()) {
          PyErr_Clear();
          throw nb::type_error("every filtration value must be a real number");
        }
        fv.push_back(value);
      } else {
        simplices.push_back(to_simplex(item));
      }
    }
    if (PyErr_Occurred()) throw nb::python_error();
  }
  if (values.has_value()) fv.assign(values->data(), values->data() + values->shape(0));
  timings.extraction = seconds_since(t0);

  sp::Barcode_values_result result;
  {
    nb::gil_scoped_release release;

    t0 = std::chrono::steady_clock::now();
    const std::size_t n = simplices.size();
    // Validates the input; throws std::invalid_argument (a Python ValueError).
    const auto fbd = steenroder::filtration_from_simplices(std::move(simplices),
                                                           has_values ? &fv : nullptr);
    if (!has_values) {
      // No values given: every simplex enters at its own position.
      fv.resize(n);
      std::iota(fv.begin(), fv.end(), 0.0);
    }
    timings.validation = seconds_since(t0);

    t0 = std::chrono::steady_clock::now();
    result = absolute ? sp::barcode_values_absolute(k, fbd, fv, n_jobs, max_dim)
                      : sp::barcode_values(k, fbd, fv, n_jobs, max_dim);
    timings.computation = seconds_since(t0);
  }

  t0 = std::chrono::steady_clock::now();
  nb::list problematic;
  for (int d : result.problematic_dims) problematic.append(d);
  nb::tuple out = nb::make_tuple(wrap_values(result.ordinary), wrap_values(result.steenrod), problematic);
  timings.wrapping = seconds_since(t0);
  last_timings = timings;
  return out;
}

}  // namespace

NB_MODULE(_steenroder_ext, m) {
  m.doc() = "Compiled core of the steenroder package (internal).";

#ifdef GUDHI_USE_TBB
  m.attr("use_tbb") = true;
#else
  m.attr("use_tbb") = false;
#endif

  m.def("_compute", &compute,
        "k"_a, "source"_a, "values"_a.none(), "pairs"_a, "absolute"_a, "n_jobs"_a, "max_dim"_a);

  // Diagnostic: seconds spent in each stage of the last ``_compute`` call.
  m.def("_last_timings", []() {
    nb::dict d;
    d["extraction"] = last_timings.extraction;
    d["validation"] = last_timings.validation;
    d["computation"] = last_timings.computation;
    d["wrapping"] = last_timings.wrapping;
    return d;
  });
}
