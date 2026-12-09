cmake_minimum_required(VERSION 3.20)
project(steenroder_core VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ── Build type default ────────────────────────────────────────────────────────
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ── Parallelism ───────────────────────────────────────────────────────────────
# TBB is the only parallel backend. When enabled, GUDHI_USE_TBB is defined and
# the headers parallelise the Sq^k and Steenrod-barcode stages; otherwise they
# run serially.
option(STEENRODER_USE_TBB "Define GUDHI_USE_TBB and link TBB::tbb" OFF)

# ── Header-only core library ──────────────────────────────────────────────────
# include/gudhi holds the canonical headers (kept identical to the GUDHI module,
# see tools/sync_gudhi.sh); include/steenroder holds standalone-only helpers.
add_library(steenroder_core INTERFACE)
target_include_directories(steenroder_core INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  # Stand-in for GUDHI's Debug_utils.h; kept apart so it is never synced.
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/shim>
  $<INSTALL_INTERFACE:include>
)
target_compile_features(steenroder_core INTERFACE cxx_std_17)
if(MSVC)
  # /utf-8: the headers have non-ASCII characters in comments.
  # NOMINMAX: keep the min/max macros of <windows.h> away from std::min/max.
  target_compile_options(steenroder_core INTERFACE /W3 /utf-8)
  target_compile_definitions(steenroder_core INTERFACE NOMINMAX)
else()
  target_compile_options(steenroder_core INTERFACE -Wall -Wextra -Wpedantic)
endif()
if(STEENRODER_USE_TBB)
  find_package(TBB REQUIRED)
  target_compile_definitions(steenroder_core INTERFACE GUDHI_USE_TBB)
  target_link_libraries(steenroder_core INTERFACE TBB::tbb)
endif()

# ── Tests ─────────────────────────────────────────────────────────────────────
option(BUILD_TESTS "Build tests" ON)
if(BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

# ── GUDHI-layout headers: Boost unit test ─────────────────────────────────────
# Compiles tests/gudhi/test_steenrod_barcode.cpp against include/gudhi (the
# canonical headers) and shim/ (stand-in for GUDHI's Debug_utils.h).
option(BUILD_GUDHI_TESTS "Build the Boost unit test of the GUDHI-layout headers" OFF)
if(BUILD_GUDHI_TESTS)
  enable_testing()
  add_subdirectory(tests/gudhi)
endif()

# ── Benchmarks (future) ───────────────────────────────────────────────────────
option(BUILD_BENCHMARKS "Build benchmarks" OFF)
if(BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()

# ── Python extension (nanobind) ───────────────────────────────────────────────
# The compiled core of the standalone ``steenroder`` Python package, normally
# built through scikit-build-core (see pyproject.toml).  It uses include/gudhi
# and shim/ only; GUDHI itself is not needed.
option(BUILD_PYTHON_EXT "Build the nanobind Python extension" OFF)
if(BUILD_PYTHON_EXT)
  # Development.SABIModule, needed for the stable ABI, appeared in CMake 3.26.
  if(CMAKE_VERSION VERSION_LESS 3.26)
    message(FATAL_ERROR "The Python extension needs CMake >= 3.26.")
  endif()
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module
               OPTIONAL_COMPONENTS Development.SABIModule)

  # Locate nanobind from the active Python environment.
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import nanobind; print(nanobind.cmake_dir())"
    OUTPUT_VARIABLE NB_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
  )
  list(APPEND CMAKE_PREFIX_PATH "${NB_CMAKE_DIR}")
  find_package(nanobind CONFIG REQUIRED)

  nanobind_add_module(
    _steenroder_ext
    STABLE_ABI               # CPython stable ABI where available (3.12+)
    NB_STATIC                # statically link the nanobind runtime
    NOMINSIZE                # optimise for speed (nanobind defaults to -Os)
    src/bindings.cpp
  )
  # nanobind falls back to a version-specific module, without a word, when the
  # stable ABI is not available; the wheel would still be tagged abi3.
  if(Python_VERSION VERSION_GREATER_EQUAL 3.12 AND NOT TARGET Python::SABIModule)
    message(FATAL_ERROR "Python >= 3.12 found without Development.SABIModule; "
                        "the stable-ABI extension cannot be built.")
  endif()
  target_link_libraries(_steenroder_ext PRIVATE steenroder_core)
  # Install the module next to the Python package.
  install(TARGETS _steenroder_ext LIBRARY DESTINATION steenroder)
endif()
