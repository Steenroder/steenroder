# Boost unit test of the canonical GUDHI headers (include/gudhi/Steenrod_*.h).
#
# test_steenrod_barcode.cpp is kept byte-identical to
# gudhi-devel/src/Steenrod_persistence/test/test_steenrod_barcode.cpp
# (see tools/sync_gudhi.sh). It is compiled here against include/ plus the
# Debug_utils.h stand-in in shim/, without any other part of GUDHI.

find_package(Boost REQUIRED COMPONENTS unit_test_framework)

add_executable(Steenrod_persistence_test_unit test_steenrod_barcode.cpp)
# steenroder_core carries include/, shim/, C++17 and the optional TBB settings.
target_link_libraries(Steenrod_persistence_test_unit PRIVATE steenroder_core Boost::unit_test_framework)

add_test(NAME Steenrod_persistence_test_unit COMMAND Steenrod_persistence_test_unit)
