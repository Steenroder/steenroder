#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <limits>
#include <stdexcept>
#include <vector>

#include "steenroder/filtration.hpp"

using namespace Gudhi::steenrod_persistence;
using namespace steenroder;
using Catch::Matchers::ContainsSubstring;

TEST_CASE("filtration_from_simplices: groups by dimension with positions as indices", "[filtration]") {
    // Vertices are given unsorted on purpose.
    auto fbd = filtration_from_simplices({{0}, {1}, {1, 0}, {2}, {2, 0}, {2, 1}, {1, 2, 0}});
    REQUIRE(fbd.size() == 3);
    REQUIRE(fbd[0].idxs == std::vector<Index>{0, 1, 3});
    REQUIRE(fbd[1].idxs == std::vector<Index>{2, 4, 5});
    REQUIRE(fbd[2].idxs == std::vector<Index>{6});
    REQUIRE(fbd[1].tups[0] == Simplex{0, 1});
    REQUIRE(fbd[2].tups[0] == Simplex{0, 1, 2});
}

TEST_CASE("filtration_from_simplices: empty input gives an empty filtration", "[filtration]") {
    REQUIRE(filtration_from_simplices({}).empty());
}

TEST_CASE("filtration_from_simplices: rejects a missing face", "[filtration]") {
    REQUIRE_THROWS_AS(filtration_from_simplices({{0}, {0, 1}}), std::invalid_argument);
    REQUIRE_THROWS_WITH(filtration_from_simplices({{0}, {0, 1}}), ContainsSubstring("face (1)"));
}

TEST_CASE("filtration_from_simplices: rejects a face placed after its coface", "[filtration]") {
    REQUIRE_THROWS_AS(filtration_from_simplices({{0}, {0, 1}, {1}}), std::invalid_argument);
}

TEST_CASE("filtration_from_simplices: rejects duplicates, repeated vertices and empty simplices", "[filtration]") {
    REQUIRE_THROWS_WITH(filtration_from_simplices({{0}, {1}, {0, 1}, {1, 0}}), ContainsSubstring("appears twice"));
    REQUIRE_THROWS_WITH(filtration_from_simplices({{0}, {0, 0}}), ContainsSubstring("repeated vertex"));
    REQUIRE_THROWS_WITH(filtration_from_simplices({{0}, {}}), ContainsSubstring("is empty"));
}

TEST_CASE("filtration_from_simplices: checks filtration values", "[filtration]") {
    const std::vector<Simplex> spx = {{0}, {1}, {0, 1}};
    std::vector<double> ok = {0.0, 0.0, 1.5};
    REQUIRE(filtration_from_simplices(spx, &ok).size() == 2);

    std::vector<double> decreasing = {0.0, 1.0, 0.5};
    REQUIRE_THROWS_WITH(filtration_from_simplices(spx, &decreasing), ContainsSubstring("non-decreasing"));

    std::vector<double> wrong_size = {0.0, 1.0};
    REQUIRE_THROWS_WITH(filtration_from_simplices(spx, &wrong_size), ContainsSubstring("2 entries"));

    std::vector<double> with_nan = {0.0, std::numeric_limits<double>::quiet_NaN(), 1.0};
    REQUIRE_THROWS_WITH(filtration_from_simplices(spx, &with_nan), ContainsSubstring("NaN"));
}
