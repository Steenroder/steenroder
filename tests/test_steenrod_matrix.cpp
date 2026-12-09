#include <catch2/catch_test_macros.hpp>

#include <gudhi/Steenrod_sq.h>

using namespace Gudhi::steenrod_persistence;

// ── Helpers ───────────────────────────────────────────────────────────────────

// Build the full pipeline result for a given filtration.
struct PipelineResult {
    Reduced_triangular        rt;
    Barcode_result            br;
    Steenrod_matrix           st;
    Filtration_by_dim          fbd;
    std::vector<Spx_to_idx>    spx2idx_vec;  // copy of rt.spx2idx as vector
};

static PipelineResult run_pipeline(Filtration_by_dim fbd, int k, int n_jobs = 1) {
    PipelineResult p;
    p.fbd  = fbd;
    p.rt   = compute_reduced_triangular(fbd);
    p.br   = compute_barcode_and_coho_reps(p.rt);
    p.spx2idx_vec = p.rt.spx2idx;
    p.st   = compute_steenrod_matrix(k, p.br.coho_reps, p.fbd, p.spx2idx_vec, n_jobs);
    return p;
}

// ── stsq_parity ───────────────────────────────────────────────────────────────
//
// From the S^2 hand-trace (verified against Python):
//   dim=1, k=1, length=3
//   Pair ((1,3),(2,3)) → u=(1,2,3): index_a={0}, index_b={0} → false
//   Pair ((1,3),(3,4)) → u=(1,3,4): index_a={0}, index_b={1} → true
//   Pair ((2,3),(3,4)) → u=(2,3,4): index_a={0}, index_b={1} → true

TEST_CASE("stsq_parity: same-index pair returns false", "[steenrod]") {
    Simplex a = {1, 3};
    Simplex b = {2, 3};
    Simplex u = {1, 2, 3};
    REQUIRE_FALSE(stsq_parity(a, b, u));
}

TEST_CASE("stsq_parity: complementary-index pair returns true", "[steenrod]") {
    Simplex a = {1, 3};
    Simplex b = {3, 4};
    Simplex u = {1, 3, 4};
    REQUIRE(stsq_parity(a, b, u));
}

TEST_CASE("stsq_parity: second complementary pair returns true", "[steenrod]") {
    Simplex a = {2, 3};
    Simplex b = {3, 4};
    Simplex u = {2, 3, 4};
    REQUIRE(stsq_parity(a, b, u));
}

// ── S^1, k=1 — Sq^1 on H^0 is zero ──────────────────────────────────────────
//
// Circle filtration: (0,)(1,)(2,)(0,1)(0,2)(1,2), abs idxs 0..5
// coho_reps[0] = [[0,1,2]]  (one H^0 rep spanning all vertices)
// steenrod_matrix[1] should be [[]]  (Sq^1 of H^0 is zero on S^1)
//
// Ground truth: verified against Python package.

TEST_CASE("compute_steenrod_matrix: S^1, k=1, padding has size k", "[steenrod]") {
    Filtration_by_dim fbd(2);
    fbd[0].idxs = {0,1,2}; fbd[0].tups = {{0},{1},{2}};
    fbd[1].idxs = {3,4,5}; fbd[1].tups = {{0,1},{0,2},{1,2}};

    auto p = run_pipeline(fbd, /*k=*/1);
    REQUIRE(p.st.size() == 2);       // k padding + 1 populated
    REQUIRE(p.st[0].empty());        // padding: no columns
}

TEST_CASE("compute_steenrod_matrix: S^1, k=1, Sq^1(H^0)=0", "[steenrod]") {
    Filtration_by_dim fbd(2);
    fbd[0].idxs = {0,1,2}; fbd[0].tups = {{0},{1},{2}};
    fbd[1].idxs = {3,4,5}; fbd[1].tups = {{0,1},{0,2},{1,2}};

    auto p = run_pipeline(fbd, /*k=*/1);
    REQUIRE(p.st[1].size() == 1);    // one column per H^0 rep
    REQUIRE(p.st[1][0].empty());     // Sq^1(H^0) = 0
}

// ── S^2, k=1 — non-trivial Steenrod squares ──────────────────────────────────
//
// S^2 filtration (from steenroder.preprocessing.sphere(2)):
//   (1,)(2,)(1,2)(3,)(1,3)(2,3)(1,2,3)(4,)(1,4)(2,4)(1,2,4)(3,4)(1,3,4)(2,3,4)
//   abs idxs: 0   1   2    3   4    5    6    7   8    9    10   11   12    13
//
// dim-0: idxs=[0,1,3,7]    tups=[(1,)(2,)(3,)(4,)]
// dim-1: idxs=[2,4,5,8,9,11]  tups=[(1,2)(1,3)(2,3)(1,4)(2,4)(3,4)]
// dim-2: idxs=[6,10,12,13]  tups=[(1,2,3)(1,2,4)(1,3,4)(2,3,4)]
//
// coho_reps[1] = [[3,4,5],[1,2,5],[0,2,4]]
// steenrod_matrix[2]:
//   col 0 (rep=[3,4,5]): []        (Sq^1 = 0 on this class)
//   col 1 (rep=[1,2,5]): [2,3]     (Sq^1 → (1,3,4) and (2,3,4), rel idxs 2,3)
//   col 2 (rep=[0,2,4]): [0,1]     (Sq^1 → (1,2,3) and (1,2,4), rel idxs 0,1)
//
// Ground truth: verified against Python package.

static Filtration_by_dim s2_filtration() {
    Filtration_by_dim fbd(3);
    fbd[0].idxs = {0,1,3,7};
    fbd[0].tups = {{1},{2},{3},{4}};
    fbd[1].idxs = {2,4,5,8,9,11};
    fbd[1].tups = {{1,2},{1,3},{2,3},{1,4},{2,4},{3,4}};
    fbd[2].idxs = {6,10,12,13};
    fbd[2].tups = {{1,2,3},{1,2,4},{1,3,4},{2,3,4}};
    return fbd;
}

TEST_CASE("compute_steenrod_matrix: S^2 k=1 padding and size", "[steenrod]") {
    auto p = run_pipeline(s2_filtration(), /*k=*/1);
    // k=1 → 1 padding + 2 populated dims = 3 total
    REQUIRE(p.st.size() == 3);
    REQUIRE(p.st[0].empty());     // padding
}

TEST_CASE("compute_steenrod_matrix: S^2 k=1 Sq^1(H^0)=0", "[steenrod]") {
    auto p = run_pipeline(s2_filtration(), /*k=*/1);
    // st[1] = Sq^1 on coho_reps[0] (one H^0 rep)
    REQUIRE(p.st[1].size() == 1);
    REQUIRE(p.st[1][0].empty());
}

TEST_CASE("compute_steenrod_matrix: S^2 k=1 Sq^1(H^1) non-trivial", "[steenrod]") {
    auto p = run_pipeline(s2_filtration(), /*k=*/1);
    // st[2] = Sq^1 on coho_reps[1] (three H^1 reps)
    REQUIRE(p.st[2].size() == 3);

    // col 0 (rep=[3,4,5]): Sq^1 = 0
    REQUIRE(p.st[2][0].empty());

    // col 1 (rep=[1,2,5]): Sq^1 = relative indices [2,3]
    REQUIRE(p.st[2][1] == Column{2, 3});

    // col 2 (rep=[0,2,4]): Sq^1 = relative indices [0,1]
    REQUIRE(p.st[2][2] == Column{0, 1});
}

TEST_CASE("compute_steenrod_matrix: S^2 k=1 columns are sorted", "[steenrod]") {
    auto p = run_pipeline(s2_filtration(), /*k=*/1);
    for (const auto& mat : p.st)
        for (const auto& col : mat)
            REQUIRE(std::is_sorted(col.begin(), col.end()));
}

TEST_CASE("compute_steenrod_matrix: S^2 k=1 same result with multiple threads", "[steenrod]") {
    auto p1 = run_pipeline(s2_filtration(), /*k=*/1, /*n_jobs=*/1);
    auto p4 = run_pipeline(s2_filtration(), /*k=*/1, /*n_jobs=*/4);
    REQUIRE(p1.st.size() == p4.st.size());
    for (int d = 0; d < (int)p1.st.size(); ++d) {
        REQUIRE(p1.st[d].size() == p4.st[d].size());
        for (int j = 0; j < (int)p1.st[d].size(); ++j)
            REQUIRE(p1.st[d][j] == p4.st[d][j]);
    }
}
