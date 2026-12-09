#include <catch2/catch_test_macros.hpp>

#include <gudhi/Steenrod_utils.h>

using Gudhi::steenrod_persistence::Column;
using Gudhi::steenrod_persistence::Index;
using Gudhi::steenrod_persistence::pivot;
using Gudhi::steenrod_persistence::symm_diff;
using Gudhi::steenrod_persistence::symm_diff_inplace;

// ── symm_diff ─────────────────────────────────────────────────────────────────

TEST_CASE("symm_diff: disjoint sets", "[utils]") {
    Column a = {1, 3};
    Column b = {2, 4};
    REQUIRE(symm_diff(a, b) == Column{1, 2, 3, 4});
}

TEST_CASE("symm_diff: partial overlap", "[utils]") {
    Column a = {1, 2, 3};
    Column b = {2, 3, 4};
    REQUIRE(symm_diff(a, b) == Column{1, 4});
}

TEST_CASE("symm_diff: identical columns cancel to empty", "[utils]") {
    Column a = {1, 2, 3};
    Column b = {1, 2, 3};
    REQUIRE(symm_diff(a, b).empty());
}

TEST_CASE("symm_diff: left empty", "[utils]") {
    Column a = {};
    Column b = {1, 2};
    REQUIRE(symm_diff(a, b) == Column{1, 2});
}

TEST_CASE("symm_diff: right empty", "[utils]") {
    Column a = {1, 2};
    Column b = {};
    REQUIRE(symm_diff(a, b) == Column{1, 2});
}

TEST_CASE("symm_diff: both empty", "[utils]") {
    Column a = {};
    Column b = {};
    REQUIRE(symm_diff(a, b).empty());
}

TEST_CASE("symm_diff: result is sorted", "[utils]") {
    Column a = {0, 2, 4, 6};
    Column b = {1, 2, 3, 4};
    Column r = symm_diff(a, b);
    Column expected = {0, 1, 3, 6};
    REQUIRE(r == expected);
    // explicitly verify ascending order
    REQUIRE(std::is_sorted(r.begin(), r.end()));
}

TEST_CASE("symm_diff: does not modify inputs", "[utils]") {
    Column a = {1, 2, 3};
    Column b = {2, 3, 4};
    Column a_copy = a, b_copy = b;
    symm_diff(a, b);
    REQUIRE(a == a_copy);
    REQUIRE(b == b_copy);
}

// ── symm_diff_inplace ─────────────────────────────────────────────────────────

TEST_CASE("symm_diff_inplace: partial overlap", "[utils]") {
    Column a = {1, 2, 3};
    Column b = {2, 3, 4};
    symm_diff_inplace(a, b);
    REQUIRE(a == Column{1, 4});
}

TEST_CASE("symm_diff_inplace: identical cancels", "[utils]") {
    Column a = {1, 2, 3};
    Column b = {1, 2, 3};
    symm_diff_inplace(a, b);
    REQUIRE(a.empty());
}

TEST_CASE("symm_diff_inplace: does not modify b", "[utils]") {
    Column a = {1, 2, 3};
    Column b = {2, 3, 4};
    Column b_copy = b;
    symm_diff_inplace(a, b);
    REQUIRE(b == b_copy);
}

// ── pivot ─────────────────────────────────────────────────────────────────────

TEST_CASE("pivot: returns first element of non-empty column", "[utils]") {
    Column col = {1, 3, 7};
    REQUIRE(pivot(col) == 1);
}

TEST_CASE("pivot: returns -1 for empty column", "[utils]") {
    Column col = {};
    REQUIRE(pivot(col) == Index{-1});
}
