#include <catch2/catch_test_macros.hpp>

#include <gudhi/Steenrod_cocycles.h>

using namespace Gudhi::steenrod_persistence;

// ── Helpers to build the circle filtration ────────────────────────────────────
//
// filtration: (0,) (1,) (2,) (0,1) (0,2) (1,2)
// abs idxs:    0    1    2    3      4     5
//
// Ground truth verified against the Python package.

static Reduced_triangular circle_rt() {
    Filtration_by_dim fbd(2);
    fbd[0].idxs = {0, 1, 2};
    fbd[0].tups = {{0}, {1}, {2}};
    fbd[1].idxs = {3, 4, 5};
    fbd[1].tups = {{0, 1}, {0, 2}, {1, 2}};
    return compute_reduced_triangular(fbd);
}

// ── lexsort_barcode ───────────────────────────────────────────────────────────

TEST_CASE("lexsort_barcode: sorts by decreasing birth", "[barcode]") {
    std::vector<Bar> bars = {{1, 3}, {2, 4}, {-1, 5}};
    auto order = lexsort_barcode(bars);
    // births: 3, 4, 5 → descending order: 5(idx 2), 4(idx 1), 3(idx 0)
    REQUIRE(order == std::vector<int>{2, 1, 0});
}

TEST_CASE("lexsort_barcode: empty input", "[barcode]") {
    std::vector<Bar> bars;
    REQUIRE(lexsort_barcode(bars).empty());
}

TEST_CASE("lexsort_barcode: single bar", "[barcode]") {
    std::vector<Bar> bars = {{-1, 7}};
    REQUIRE(lexsort_barcode(bars) == std::vector<int>{0});
}

// ── compute_barcode_and_coho_reps: circle ─────────────────────────────────────
//
// Python output (verified):
//   barcode[0]    = [[-1, 0]]
//   barcode[1]    = [[-1, 5], [2, 4], [1, 3]]
//   coho_reps[0]  = [[0, 1, 2]]
//   coho_reps[1]  = [[2], [1, 2], [0, 2]]

TEST_CASE("compute_barcode_and_coho_reps: circle dim-0 bars", "[barcode]") {
    auto br = compute_barcode_and_coho_reps(circle_rt());

    REQUIRE(br.barcode[0].size() == 1);
    REQUIRE(br.barcode[0][0] == Bar{-1, 0});

    REQUIRE(br.coho_reps[0].size() == 1);
    REQUIRE(br.coho_reps[0][0] == Column{0, 1, 2});
}

TEST_CASE("compute_barcode_and_coho_reps: circle dim-1 bars", "[barcode]") {
    auto br = compute_barcode_and_coho_reps(circle_rt());

    REQUIRE(br.barcode[1].size() == 3);

    // Sorted by decreasing birth (5, 4, 3)
    REQUIRE(br.barcode[1][0] == Bar{-1, 5});  // essential
    REQUIRE(br.barcode[1][1] == Bar{2, 4});   // finite: death=2, birth=4
    REQUIRE(br.barcode[1][2] == Bar{1, 3});   // finite: death=1, birth=3

    REQUIRE(br.coho_reps[1].size() == 3);
    REQUIRE(br.coho_reps[1][0] == Column{2});
    REQUIRE(br.coho_reps[1][1] == Column{1, 2});
    REQUIRE(br.coho_reps[1][2] == Column{0, 2});
}

TEST_CASE("compute_barcode_and_coho_reps: bar count equals simplex count", "[barcode]") {
    // Each simplex contributes to exactly one bar (either as birth or as part
    // of a birth-death pair). 6 simplices → 4 bars (2 pairs + 2 essentials).
    auto br = compute_barcode_and_coho_reps(circle_rt());
    const size_t n_bars = br.barcode[0].size() + br.barcode[1].size();
    REQUIRE(n_bars == 4);
}

TEST_CASE("compute_barcode_and_coho_reps: barcode and coho_reps are aligned", "[barcode]") {
    auto br = compute_barcode_and_coho_reps(circle_rt());
    for (int d = 0; d < (int)br.barcode.size(); ++d)
        REQUIRE(br.barcode[d].size() == br.coho_reps[d].size());
}

TEST_CASE("compute_barcode_and_coho_reps: essential bars have death == -1", "[barcode]") {
    auto br = compute_barcode_and_coho_reps(circle_rt());
    for (const auto& dim_bars : br.barcode)
        for (const auto& bar : dim_bars)
            if (bar[0] == -1)
                REQUIRE(bar[1] >= 0);  // birth is a valid non-negative index
}

TEST_CASE("compute_barcode_and_coho_reps: filtration_values filters zero-length bars", "[barcode]") {
    // Give all simplices the same filtration value → all finite bars discarded.
    auto rt = circle_rt();
    std::vector<double> fv(6, 0.0);  // all zero

    auto br = compute_barcode_and_coho_reps(rt, &fv);

    // Only essential bars survive (finite bars have fv[birth] == fv[death]).
    for (const auto& dim_bars : br.barcode)
        for (const auto& bar : dim_bars)
            REQUIRE(bar[0] == -1);
}
