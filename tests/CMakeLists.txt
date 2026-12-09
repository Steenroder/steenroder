# ── Catch2 via FetchContent ───────────────────────────────────────────────────
include(FetchContent)
FetchContent_Declare(
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG        v3.7.1
)
FetchContent_MakeAvailable(Catch2)
list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
include(Catch)

# ── Helper to register a test executable ─────────────────────────────────────
function(add_steenroder_test name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE steenroder_core Catch2::Catch2WithMain)
  catch_discover_tests(${name})
endfunction()

# ── Test targets ──────────────────────────────────────────────────────────────
add_steenroder_test(test_utils)
add_steenroder_test(test_reduction)
add_steenroder_test(test_ordinary_barcode)
add_steenroder_test(test_steenrod_matrix)
add_steenroder_test(test_steenrod_barcode)
add_steenroder_test(test_from_simplex_tree)
add_steenroder_test(test_barcodes)
add_steenroder_test(test_barcodes_k2)
add_steenroder_test(test_barcode_values)
add_steenroder_test(test_filtration)
