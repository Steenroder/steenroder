#include <catch2/catch_test_macros.hpp>

#include <stdexcept>
#include <vector>

#include <gudhi/Steenrod_barcode_values.h>
#include "steenroder/preprocessing.hpp"

using namespace Gudhi::steenrod_persistence;
using namespace steenroder;

// ── Complexes ─────────────────────────────────────────────────────────────────

// Minimal triangulation of RP^2 (6 vertices, 15 edges, 10 triangles).
// H^*(RP^2; F_2) = F_2 in degrees 0, 1, 2 and Sq^1: H^1 -> H^2 is an isomorphism.
static Filtration_by_dim rp2_fbd() {
    return make_filtration_from_top({
        {1, 2, 4}, {2, 3, 4}, {1, 3, 5}, {2, 3, 5}, {1, 4, 5},
        {1, 2, 6}, {1, 3, 6}, {3, 4, 6}, {2, 5, 6}, {4, 5, 6}});
}

// A full triangle: contractible, so only H^0 carries an essential bar.
static Filtration_by_dim triangle_fbd() {
    return make_filtration_from_top({{0, 1, 2}});
}

static int n_simplices(const Filtration_by_dim& fbd) {
    int n = 0;
    for (const auto& df : fbd) n += static_cast<int>(df.idxs.size());
    return n;
}

// Filtration value of the simplex at position i is offset + scale * i.
static std::vector<double> affine_values(int n, double offset, double scale) {
    std::vector<double> fv(n);
    for (int i = 0; i < n; ++i) fv[i] = offset + scale * i;
    return fv;
}

static std::size_t count_infinite(const Barcode_values& v) {
    std::size_t n = 0;
    for (const auto& d : v.infinite) n += d.size();
    return n;
}

static std::size_t count_finite(const Barcode_values& v) {
    std::size_t n = 0;
    for (const auto& d : v.finite) n += d.size();
    return n;
}

// ── to_values ─────────────────────────────────────────────────────────────────

TEST_CASE("to_values: finite bars become (lower, upper) value pairs", "[values]") {
    // One finite bar {death_idx=1, birth_idx=3} in dim 1.
    BarcodeByDim bars = {{}, {{Index{1}, Index{3}}}};
    std::vector<double> fv = {0.5, 1.5, 2.5, 3.5};
    auto v = to_values(bars, fv);
    REQUIRE(v.finite.size() == 2);
    REQUIRE(v.infinite.size() == 2);
    REQUIRE(v.finite[1].size() == 1);
    REQUIRE(v.finite[1][0][0] == 1.5);
    REQUIRE(v.finite[1][0][1] == 3.5);
    REQUIRE(v.infinite[1].empty());
    REQUIRE(v.finite[0].empty());
}

TEST_CASE("to_values: essential bars expose only their finite endpoint", "[values]") {
    // One essential bar {-1, birth_idx=2} in dim 0.
    BarcodeByDim bars = {{{Index{-1}, Index{2}}}};
    std::vector<double> fv = {10.0, 20.0, 30.0};
    auto v = to_values(bars, fv);
    REQUIRE(v.finite[0].empty());
    REQUIRE(v.infinite[0] == std::vector<double>{30.0});
}

// ── truncate / to_absolute ────────────────────────────────────────────────────

TEST_CASE("truncate: keeps dimensions 0..max_dim and never pads", "[values]") {
    Barcode_values v;
    v.finite.resize(4);
    v.infinite.resize(4);
    v.infinite[1] = {7.0};
    truncate(v, 1);
    REQUIRE(v.finite.size() == 2);
    REQUIRE(v.infinite.size() == 2);
    REQUIRE(v.infinite[1] == std::vector<double>{7.0});

    truncate(v, 5);  // past the top dimension: unchanged
    REQUIRE(v.finite.size() == 2);
    REQUIRE(v.infinite.size() == 2);
}

TEST_CASE("to_absolute: finite bars shift down one dimension, essentials stay", "[values]") {
    Barcode_values rel;
    rel.finite.resize(3);
    rel.infinite.resize(3);
    rel.finite[1] = {{1.0, 2.0}};
    rel.finite[2] = {{3.0, 4.0}, {5.0, 6.0}};
    rel.infinite[0] = {0.0};
    rel.infinite[2] = {9.0};

    auto abs = to_absolute(std::move(rel), 2);
    REQUIRE(abs.finite.size() == 3);
    REQUIRE(abs.infinite.size() == 3);
    REQUIRE(abs.finite[0].size() == 1);
    REQUIRE(abs.finite[0][0][0] == 1.0);
    REQUIRE(abs.finite[0][0][1] == 2.0);
    REQUIRE(abs.finite[1].size() == 2);
    REQUIRE(abs.finite[1][1][0] == 5.0);
    REQUIRE(abs.finite[2].empty());           // nothing above the top dimension
    REQUIRE(abs.infinite[0] == std::vector<double>{0.0});
    REQUIRE(abs.infinite[1].empty());
    REQUIRE(abs.infinite[2] == std::vector<double>{9.0});
}

TEST_CASE("to_absolute: truncates to eff_max", "[values]") {
    Barcode_values rel;
    rel.finite.resize(3);
    rel.infinite.resize(3);
    rel.finite[1] = {{1.0, 2.0}};
    rel.finite[2] = {{3.0, 4.0}};
    auto abs = to_absolute(std::move(rel), 0);
    REQUIRE(abs.finite.size() == 1);
    REQUIRE(abs.infinite.size() == 1);
    REQUIRE(abs.finite[0].size() == 1);
    REQUIRE(abs.finite[0][0][1] == 2.0);
}

// ── barcode_values (relative) ─────────────────────────────────────────────────

TEST_CASE("barcode_values: RP^2 Sq^1 has one essential Steenrod bar in degree 2", "[values]") {
    auto fbd = rp2_fbd();
    auto fv = affine_values(n_simplices(fbd), 100.0, 0.5);
    auto r = barcode_values(1, fbd, fv);

    REQUIRE(r.ordinary.infinite.size() == 3);
    REQUIRE(count_infinite(r.ordinary) == 3);
    REQUIRE(r.ordinary.infinite[0].size() == 1);
    REQUIRE(r.ordinary.infinite[1].size() == 1);
    REQUIRE(r.ordinary.infinite[2].size() == 1);

    REQUIRE(r.steenrod.infinite.size() == 3);
    REQUIRE(count_infinite(r.steenrod) == 1);
    REQUIRE(count_finite(r.steenrod) == 0);
    REQUIRE(r.steenrod.infinite[2].size() == 1);
    REQUIRE(r.problematic_dims.empty());   // only set by the absolute variant
}

TEST_CASE("barcode_values: values are the filtration values of the index bars", "[values]") {
    auto fbd = rp2_fbd();
    const int n = n_simplices(fbd);
    auto fv = affine_values(n, 100.0, 0.5);
    auto r = barcode_values(1, fbd, fv);
    auto idx = barcodes(1, fbd, &fv);

    for (std::size_t d = 0; d < idx.ordinary.size(); ++d) {
        std::size_t i_fin = 0, i_inf = 0;
        for (const Bar& bar : idx.ordinary[d]) {
            if (bar[0] < 0) {
                REQUIRE(r.ordinary.infinite[d][i_inf++] == fv[bar[1]]);
            } else {
                REQUIRE(r.ordinary.finite[d][i_fin][0] == fv[bar[0]]);
                REQUIRE(r.ordinary.finite[d][i_fin][1] == fv[bar[1]]);
                REQUIRE(r.ordinary.finite[d][i_fin][0] < r.ordinary.finite[d][i_fin][1]);
                ++i_fin;
            }
        }
        REQUIRE(i_fin == r.ordinary.finite[d].size());
        REQUIRE(i_inf == r.ordinary.infinite[d].size());
    }
}

TEST_CASE("barcode_values: zero-length bars are discarded", "[values]") {
    auto fbd = triangle_fbd();
    // Every simplex at the same value: all finite bars have length zero.
    std::vector<double> fv(n_simplices(fbd), 1.0);
    auto r = barcode_values(1, fbd, fv);
    REQUIRE(count_finite(r.ordinary) == 0);
    REQUIRE(count_infinite(r.ordinary) == 1);
    REQUIRE(r.ordinary.infinite[0] == std::vector<double>{1.0});
}

TEST_CASE("barcode_values: max_dim equals the full result truncated", "[values]") {
    auto fbd = rp2_fbd();
    auto fv = affine_values(n_simplices(fbd), 0.0, 1.0);
    auto full = barcode_values(1, fbd, fv);

    for (int max_dim = 0; max_dim <= 2; ++max_dim) {
        auto cut = barcode_values(1, fbd, fv, -1, max_dim);
        REQUIRE(static_cast<int>(cut.ordinary.finite.size()) == max_dim + 1);
        REQUIRE(static_cast<int>(cut.ordinary.infinite.size()) == max_dim + 1);
        REQUIRE(static_cast<int>(cut.steenrod.finite.size()) == max_dim + 1);
        REQUIRE(static_cast<int>(cut.steenrod.infinite.size()) == max_dim + 1);
        for (int d = 0; d <= max_dim; ++d) {
            REQUIRE(cut.ordinary.finite[d] == full.ordinary.finite[d]);
            REQUIRE(cut.ordinary.infinite[d] == full.ordinary.infinite[d]);
            REQUIRE(cut.steenrod.finite[d] == full.steenrod.finite[d]);
            REQUIRE(cut.steenrod.infinite[d] == full.steenrod.infinite[d]);
        }
    }
    // Output truncation, not input truncation: H^1 keeps exactly one essential.
    auto cut1 = barcode_values(1, fbd, fv, -1, 1);
    REQUIRE(cut1.ordinary.infinite[1].size() == 1);
}

TEST_CASE("barcode_values: max_dim past the top dimension does not pad", "[values]") {
    auto fbd = rp2_fbd();
    auto fv = affine_values(n_simplices(fbd), 0.0, 1.0);
    auto r = barcode_values(1, fbd, fv, -1, 7);
    REQUIRE(r.ordinary.finite.size() == 3);
    REQUIRE(r.steenrod.infinite.size() == 3);
}

TEST_CASE("barcode_values: empty filtration gives empty barcodes", "[values]") {
    Filtration_by_dim fbd;
    std::vector<double> fv;
    auto rel = barcode_values(1, fbd, fv);
    REQUIRE(rel.ordinary.finite.empty());
    REQUIRE(rel.steenrod.infinite.empty());
    auto abs = barcode_values_absolute(1, fbd, fv);
    REQUIRE(abs.ordinary.finite.empty());
    REQUIRE(abs.steenrod.infinite.empty());
    REQUIRE(abs.problematic_dims.empty());
}

// ── barcode_values_absolute ───────────────────────────────────────────────────

TEST_CASE("barcode_values_absolute: same values, finite bars one dimension down", "[values][absolute]") {
    auto fbd = rp2_fbd();
    auto fv = affine_values(n_simplices(fbd), 0.0, 1.0);
    auto rel = barcode_values(1, fbd, fv);
    auto abs = barcode_values_absolute(1, fbd, fv);

    REQUIRE(abs.ordinary.finite.size() == rel.ordinary.finite.size());
    for (std::size_t d = 0; d < rel.ordinary.finite.size(); ++d) {
        REQUIRE(abs.ordinary.infinite[d] == rel.ordinary.infinite[d]);
        REQUIRE(abs.steenrod.infinite[d] == rel.steenrod.infinite[d]);
        if (d + 1 < rel.ordinary.finite.size()) {
            REQUIRE(abs.ordinary.finite[d] == rel.ordinary.finite[d + 1]);
            REQUIRE(abs.steenrod.finite[d] == rel.steenrod.finite[d + 1]);
        } else {
            REQUIRE(abs.ordinary.finite[d].empty());
            REQUIRE(abs.steenrod.finite[d].empty());
        }
    }
}

TEST_CASE("barcode_values_absolute: duality flag lists degrees with essential bars", "[values][absolute]") {
    auto fbd = rp2_fbd();
    auto fv = affine_values(n_simplices(fbd), 0.0, 1.0);

    // RP^2 has essential ordinary bars in degrees 1 and 2 (degree 0 is exempt).
    auto abs = barcode_values_absolute(1, fbd, fv);
    REQUIRE(abs.problematic_dims == std::vector<int>{1, 2});

    // max_dim limits the check to the returned degrees.
    auto abs1 = barcode_values_absolute(1, fbd, fv, -1, 1);
    REQUIRE(abs1.problematic_dims == std::vector<int>{1});
    REQUIRE(abs1.ordinary.finite.size() == 2);

    auto abs0 = barcode_values_absolute(1, fbd, fv, -1, 0);
    REQUIRE(abs0.problematic_dims.empty());
    REQUIRE(abs0.ordinary.finite.size() == 1);
}

TEST_CASE("barcode_values_absolute: no flag on a contractible complex", "[values][absolute]") {
    auto fbd = triangle_fbd();
    auto fv = affine_values(n_simplices(fbd), 0.0, 1.0);
    auto abs = barcode_values_absolute(1, fbd, fv);
    REQUIRE(abs.problematic_dims.empty());
    REQUIRE(abs.ordinary.infinite[0].size() == 1);
}

// ── Negative k ────────────────────────────────────────────────────────────────

// These run in every build type: the check in Steenrod_barcode_values.h is an
// active throw, unlike the GUDHI_CHECK in barcodes(), which is a no-op under
// NDEBUG.
TEST_CASE("barcode_values: negative k throws std::invalid_argument", "[values]") {
    auto fbd = rp2_fbd();
    auto fv = affine_values(n_simplices(fbd), 0.0, 1.0);
    REQUIRE_THROWS_AS(barcode_values(-1, fbd, fv), std::invalid_argument);
    REQUIRE_THROWS_AS(barcode_values_absolute(-1, fbd, fv), std::invalid_argument);
}
