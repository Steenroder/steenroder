#include <catch2/catch_test_macros.hpp>

#include <gudhi/Steenrod_barcode.h>
#include "steenroder/preprocessing.hpp"

using namespace Gudhi::steenrod_persistence;
using namespace steenroder;

// ── Complexes ─────────────────────────────────────────────────────────────────

// CP² — 36 top 4-simplices from examples.py (each sorted ascending)
static std::vector<Simplex> top_cp2() {
    return {
        {1,2,4,5,6}, {2,3,4,5,6}, {1,3,4,5,6},
        {1,2,4,5,9}, {2,3,5,6,7}, {1,3,4,6,8},
        {2,3,4,6,9}, {1,3,4,5,7}, {1,2,5,6,8},
        {1,3,5,6,9}, {1,2,4,6,7}, {2,3,4,5,8},
        {4,5,7,8,9}, {5,6,7,8,9}, {4,6,7,8,9},
        {3,4,5,7,8}, {1,5,6,8,9}, {2,4,6,7,9},
        {3,5,6,7,9}, {1,4,6,7,8}, {2,4,5,8,9},
        {3,4,6,8,9}, {1,4,5,7,9}, {2,5,6,7,8},
        {1,2,3,7,8}, {1,2,3,8,9}, {1,2,3,7,9},
        {1,2,6,7,8}, {2,3,4,8,9}, {1,3,5,7,9},
        {1,3,6,8,9}, {1,2,4,7,9}, {2,3,5,7,8},
        {2,3,6,7,9}, {1,3,4,7,8}, {1,2,5,8,9},
    };
}

// S² ∨ S⁴ — top simplices of boundary of tetrahedron (S²) on {1,2,3,4}
// wedged with boundary of 5-simplex (S⁴) on {4,5,6,7,8,9} at vertex 4.
static std::vector<Simplex> top_s2_wedge_s4() {
    return {
        // S² = boundary of {1,2,3,4}
        {1,2,3}, {1,2,4}, {1,3,4}, {2,3,4},
        // S⁴ = boundary of {4,5,6,7,8,9}, all C(6,5)=6 facets
        {4,5,6,7,8}, {4,5,6,7,9}, {4,5,6,8,9},
        {4,5,7,8,9}, {4,6,7,8,9}, {5,6,7,8,9},
    };
}

// ── CP² k=2 ───────────────────────────────────────────────────────────────────

TEST_CASE("barcodes k=2: CP^2 ordinary H^0 essential", "[barcodes_k2]") {
    auto r = barcodes(2, make_filtration_from_top(top_cp2()));
    REQUIRE(r.ordinary[0].size() == 1);
    REQUIRE(r.ordinary[0][0][0] == -1);
}

TEST_CASE("barcodes k=2: CP^2 ordinary H^2 one essential bar", "[barcodes_k2]") {
    auto r = barcodes(2, make_filtration_from_top(top_cp2()));
    int n_essential = 0;
    for (const auto& bar : r.ordinary[2])
        if (bar[0] == -1) ++n_essential;
    REQUIRE(n_essential == 1);
}

TEST_CASE("barcodes k=2: CP^2 ordinary H^4 one essential bar", "[barcodes_k2]") {
    auto r = barcodes(2, make_filtration_from_top(top_cp2()));
    int n_essential = 0;
    for (const auto& bar : r.ordinary[4])
        if (bar[0] == -1) ++n_essential;
    REQUIRE(n_essential == 1);
}

TEST_CASE("barcodes k=2: CP^2 Steenrod barcode degree 4 one essential bar", "[barcodes_k2]") {
    auto r = barcodes(2, make_filtration_from_top(top_cp2()));
    REQUIRE(r.steenrod[4].size() == 1);
    REQUIRE(r.steenrod[4][0][0] == -1);
}

TEST_CASE("barcodes k=2: CP^2 Sq^2 maps H^2 generator to H^4", "[barcodes_k2]") {
    // The Steenrod bar in degree 4 must be born at the same absolute index
    // as the essential H^2 class — Sq^2 maps that generator.
    auto r = barcodes(2, make_filtration_from_top(top_cp2()));
    Index h2_birth = -1;
    for (const auto& bar : r.ordinary[2])
        if (bar[0] == -1) { h2_birth = bar[1]; break; }
    REQUIRE(h2_birth >= 0);
    REQUIRE(r.steenrod[4][0][1] == h2_birth);
}

// ── S² ∨ S⁴ k=2 ───────────────────────────────────────────────────────────────

TEST_CASE("barcodes k=2: S^2 v S^4 ordinary H^0 essential", "[barcodes_k2]") {
    auto r = barcodes(2, make_filtration_from_top(top_s2_wedge_s4()));
    REQUIRE(r.ordinary[0].size() == 1);
    REQUIRE(r.ordinary[0][0][0] == -1);
}

TEST_CASE("barcodes k=2: S^2 v S^4 ordinary H^2 one essential bar", "[barcodes_k2]") {
    auto r = barcodes(2, make_filtration_from_top(top_s2_wedge_s4()));
    int n_essential = 0;
    for (const auto& bar : r.ordinary[2])
        if (bar[0] == -1) ++n_essential;
    REQUIRE(n_essential == 1);
}

TEST_CASE("barcodes k=2: S^2 v S^4 ordinary H^4 one essential bar", "[barcodes_k2]") {
    auto r = barcodes(2, make_filtration_from_top(top_s2_wedge_s4()));
    int n_essential = 0;
    for (const auto& bar : r.ordinary[4])
        if (bar[0] == -1) ++n_essential;
    REQUIRE(n_essential == 1);
}

TEST_CASE("barcodes k=2: S^2 v S^4 Steenrod barcode all empty", "[barcodes_k2]") {
    auto r = barcodes(2, make_filtration_from_top(top_s2_wedge_s4()));
    for (const auto& bc : r.steenrod)
        REQUIRE(bc.empty());
}
