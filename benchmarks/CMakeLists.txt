add_executable(bench bench.cpp)
target_link_libraries(bench PRIVATE steenroder_core)

add_executable(bench_rips bench_rips.cpp)
target_link_libraries(bench_rips PRIVATE steenroder_core)
