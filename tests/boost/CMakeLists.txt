# Boost unit test of the headers in include/steenroder.

find_package(Boost REQUIRED COMPONENTS unit_test_framework)

add_executable(Steenrod_persistence_test_unit test_steenrod_barcode.cpp)
target_link_libraries(Steenrod_persistence_test_unit PRIVATE steenroder_core Boost::unit_test_framework)

add_test(NAME Steenrod_persistence_test_unit COMMAND Steenrod_persistence_test_unit)
