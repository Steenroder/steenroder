#include <catch2/catch_test_macros.hpp>

#include <steenroder/Steenrod_barcode.h>
#include "steenroder/preprocessing.hpp"

using namespace steenroder;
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

// ── Classes born after every simplex of the dimension below the target ───────

// A filled triangle, then an isolated vertex. Sq^2 vanishes on classes of
// degree 0, so the Sq^2 barcode is empty; the class of the last vertex is
// born after every edge.
TEST_CASE("barcodes k=2: no bar from a degree-0 class born after every edge", "[barcodes_k2]") {
    Filtration_by_dim fbd(3);
    fbd[0].idxs = {0, 1, 2, 7};
    fbd[0].tups = {{0}, {1}, {2}, {3}};
    fbd[1].idxs = {3, 4, 5};
    fbd[1].tups = {{0, 1}, {0, 2}, {1, 2}};
    fbd[2].idxs = {6};
    fbd[2].tups = {{0, 1, 2}};
    auto r = barcodes(2, fbd);
    REQUIRE(r.ordinary[2] == Barcode{{5, 6}});
    for (const auto& bars : r.steenrod) REQUIRE(bars.empty());
}

// The same situation at the level of one dimension, dense and sparse columns.
TEST_CASE("steenrod_barcode_single_dim: column unlocked from the start", "[barcodes_k2]") {
  // One Steenrod column, of a class born at position 7, after the three
  // (dim-1)-simplices at positions 3, 4, 5; the second of these has the
  // only dim-simplex in its coboundary.
  const std::vector<Index> idxs_prev = {3, 4, 5};
  const Matrix reduced_prev = {{}, {0}, {}};
  const std::vector<Index> births = {7};

  // A zero column is the zero class: no bar.
  {
    Matrix dense_in = {{}}, sparse_in = {{}};
    CHECK(steenrod_barcode_single_dim(dense_in, 1, idxs_prev, reduced_prev, births).empty());
    CHECK(steenrod_barcode_single_dim_sparse(sparse_in, 1, idxs_prev, reduced_prev, births).empty());
  }
  // A non-zero column lives until the coboundary of position 4 kills it.
  {
    Matrix dense_in = {{0}}, sparse_in = {{0}};
    const Barcode expected = {{4, 7}};
    CHECK(steenrod_barcode_single_dim(dense_in, 1, idxs_prev, reduced_prev, births) == expected);
    CHECK(steenrod_barcode_single_dim_sparse(sparse_in, 1, idxs_prev, reduced_prev, births) == expected);
  }
  // Two classes born after every (dim-1)-simplex with the same non-zero
  // column: the younger one is in the span of the older from its birth on.
  {
    const std::vector<Index> two_births = {8, 7};
    const Matrix no_coboundary = {{}, {}, {}};
    Matrix dense_in = {{0}, {0}}, sparse_in = {{0}, {0}};
    const Barcode expected = {{-1, 8}};
    CHECK(steenrod_barcode_single_dim(dense_in, 1, idxs_prev, no_coboundary, two_births) == expected);
    CHECK(steenrod_barcode_single_dim_sparse(sparse_in, 1, idxs_prev, no_coboundary, two_births) == expected);
  }
}
