#include <catch2/catch_test_macros.hpp>

#include <gudhi/Steenrod_barcode_impl.h>

using namespace Gudhi::steenrod_persistence;

// ── Pipeline helper ───────────────────────────────────────────────────────────

struct FullResult {
    Reduced_triangular        rt;
    Barcode_result            br;
    Steenrod_matrix           st;
    std::vector<Spx_to_idx>    spx2idx_vec;
    BarcodeByDim             sb;
};

static FullResult run_full(Filtration_by_dim fbd, int k, int n_jobs = 1) {
    FullResult r;
    r.rt          = compute_reduced_triangular(fbd);
    r.br          = compute_barcode_and_coho_reps(r.rt);
    r.spx2idx_vec = r.rt.spx2idx;
    r.st          = compute_steenrod_matrix(k, r.br.coho_reps, fbd, r.spx2idx_vec, n_jobs);
    r.sb          = compute_steenrod_barcode(k, r.st, r.rt, r.br);
    return r;
}

// ── S^1 filtration ────────────────────────────────────────────────────────────
//
// Circle: (0,)(1,)(2,)(0,1)(0,2)(1,2)
//   abs idxs:   0   1   2   3    4   5
//
// Sq^1 on H^0(S^1) = 0  → empty Steenrod barcode in all degrees.
//
// Ground truth: verified against Python package.

static Filtration_by_dim s1_filtration() {
    Filtration_by_dim fbd(2);
    fbd[0].idxs = {0, 1, 2};
    fbd[0].tups = {{0}, {1}, {2}};
    fbd[1].idxs = {3, 4, 5};
    fbd[1].tups = {{0, 1}, {0, 2}, {1, 2}};
    return fbd;
}

TEST_CASE("compute_steenrod_barcode: S^1 k=1 has k+1 output dims", "[steenrod_barcode]") {
    auto r = run_full(s1_filtration(), /*k=*/1);
    // k=1 padding + 1 populated dim = 2 total
    REQUIRE(r.sb.size() == 2);
}

TEST_CASE("compute_steenrod_barcode: S^1 k=1 padding is empty", "[steenrod_barcode]") {
    auto r = run_full(s1_filtration(), /*k=*/1);
    REQUIRE(r.sb[0].empty());
}

TEST_CASE("compute_steenrod_barcode: S^1 k=1 Sq^1(H^0)=0 barcode is empty", "[steenrod_barcode]") {
    auto r = run_full(s1_filtration(), /*k=*/1);
    REQUIRE(r.sb[1].empty());
}

// ── S^2 filtration ────────────────────────────────────────────────────────────
//
// dim-0: idxs=[0,1,3,7]    tups=[(1,)(2,)(3,)(4,)]
// dim-1: idxs=[2,4,5,8,9,11]  tups=[(1,2)(1,3)(2,3)(1,4)(2,4)(3,4)]
// dim-2: idxs=[6,10,12,13]  tups=[(1,2,3)(1,2,4)(1,3,4)(2,3,4)]
//
// Sq^1 is zero on all cohomology of S^2 (simply connected & orientable).
// All Steenrod barcodes should be empty.
//
// Ground truth: verified against Python package.

static Filtration_by_dim s2_filtration() {
    Filtration_by_dim fbd(3);
    fbd[0].idxs = {0, 1, 3, 7};
    fbd[0].tups = {{1}, {2}, {3}, {4}};
    fbd[1].idxs = {2, 4, 5, 8, 9, 11};
    fbd[1].tups = {{1, 2}, {1, 3}, {2, 3}, {1, 4}, {2, 4}, {3, 4}};
    fbd[2].idxs = {6, 10, 12, 13};
    fbd[2].tups = {{1, 2, 3}, {1, 2, 4}, {1, 3, 4}, {2, 3, 4}};
    return fbd;
}

TEST_CASE("compute_steenrod_barcode: S^2 k=1 output has k+2 dims", "[steenrod_barcode]") {
    auto r = run_full(s2_filtration(), /*k=*/1);
    // k=1 padding + 2 populated dims = 3 total
    REQUIRE(r.sb.size() == 3);
}

TEST_CASE("compute_steenrod_barcode: S^2 k=1 padding is empty", "[steenrod_barcode]") {
    auto r = run_full(s2_filtration(), /*k=*/1);
    REQUIRE(r.sb[0].empty());
}

TEST_CASE("compute_steenrod_barcode: S^2 k=1 all Steenrod barcodes empty", "[steenrod_barcode]") {
    auto r = run_full(s2_filtration(), /*k=*/1);
    for (int d = 1; d < (int)r.sb.size(); ++d)
        REQUIRE(r.sb[d].empty());
}

// ── RP^2 filtration ───────────────────────────────────────────────────────────
//
// Projective plane, triangulation obtained from steenroder.preprocessing.sphere(2)
// with random.seed(42).  Simplex sequence (vertex labels 1-based):
//
//   abs  simplex          abs  simplex         abs  simplex
//    0   (1,)             11   (2,3,4)         22   (2,6)
//    1   (2,)             12   (5,)            23   (1,2,6)
//    2   (1,2)            13   (1,5)           24   (3,6)
//    3   (3,)             14   (2,5)           25   (1,3,6)
//    4   (1,3)            15   (3,5)           26   (4,6)
//    5   (2,3)            16   (1,3,5)         27   (3,4,6)
//    6   (4,)             17   (2,3,5)         28   (5,6)
//    7   (1,4)            18   (4,5)           29   (2,5,6)
//    8   (2,4)            19   (1,4,5)         30   (4,5,6)
//    9   (1,2,4)          20   (6,)
//   10   (3,4)            21   (1,6)
//
// Per-dimension:
//   dim-0: idxs=[0,1,3,6,12,20]    tups=[(1)(2)(3)(4)(5)(6)]
//   dim-1: idxs=[2,4,5,7,8,10,13,14,15,18,21,22,24,26,28]
//          tups=[(1,2)(1,3)(2,3)(1,4)(2,4)(3,4)(1,5)(2,5)(3,5)(4,5)(1,6)(2,6)(3,6)(4,6)(5,6)]
//   dim-2: idxs=[9,11,16,17,19,23,25,27,29,30]
//          tups=[(1,2,4)(2,3,4)(1,3,5)(2,3,5)(1,4,5)(1,2,6)(1,3,6)(3,4,6)(2,5,6)(4,5,6)]
//
// steenrod_barcode[2] = [[-1, 5]]  — one essential Sq^1 bar, born at abs index 5 = (2,3).
//
// Ground truth: verified against Python package (random.seed(42)).

static Filtration_by_dim rp2_filtration() {
    Filtration_by_dim fbd(3);

    fbd[0].idxs = {0, 1, 3, 6, 12, 20};
    fbd[0].tups = {{1}, {2}, {3}, {4}, {5}, {6}};

    fbd[1].idxs = {2, 4, 5, 7, 8, 10, 13, 14, 15, 18, 21, 22, 24, 26, 28};
    fbd[1].tups = {
        {1, 2}, {1, 3}, {2, 3}, {1, 4}, {2, 4}, {3, 4},
        {1, 5}, {2, 5}, {3, 5}, {4, 5},
        {1, 6}, {2, 6}, {3, 6}, {4, 6}, {5, 6}
    };

    fbd[2].idxs = {9, 11, 16, 17, 19, 23, 25, 27, 29, 30};
    fbd[2].tups = {
        {1, 2, 4}, {2, 3, 4}, {1, 3, 5}, {2, 3, 5}, {1, 4, 5},
        {1, 2, 6}, {1, 3, 6}, {3, 4, 6}, {2, 5, 6}, {4, 5, 6}
    };

    return fbd;
}

TEST_CASE("compute_steenrod_barcode: RP^2 k=1 output size", "[steenrod_barcode]") {
    auto r = run_full(rp2_filtration(), /*k=*/1);
    // k=1 padding + 2 populated dims = 3 total
    REQUIRE(r.sb.size() == 3);
}

TEST_CASE("compute_steenrod_barcode: RP^2 k=1 padding empty", "[steenrod_barcode]") {
    auto r = run_full(rp2_filtration(), /*k=*/1);
    REQUIRE(r.sb[0].empty());
}

TEST_CASE("compute_steenrod_barcode: RP^2 k=1 dim-1 Steenrod barcode empty", "[steenrod_barcode]") {
    // Sq^1 on H^0(RP^2) is zero (connected → single H^0 class, trivial Sq^1)
    auto r = run_full(rp2_filtration(), /*k=*/1);
    REQUIRE(r.sb[1].empty());
}

TEST_CASE("compute_steenrod_barcode: RP^2 k=1 dim-2 has one essential bar", "[steenrod_barcode]") {
    // The generator of H^2(RP^2; F_2) detects the non-trivial Sq^1.
    // Expected: exactly one bar, essential, born at absolute index 5.
    auto r = run_full(rp2_filtration(), /*k=*/1);
    REQUIRE(r.sb[2].size() == 1);
    REQUIRE(r.sb[2][0] == Bar{-1, 5});
}

TEST_CASE("compute_steenrod_barcode: RP^2 k=1 essential bar has death == -1", "[steenrod_barcode]") {
    auto r = run_full(rp2_filtration(), /*k=*/1);
    REQUIRE(r.sb[2][0][0] == -1);  // death
}

TEST_CASE("compute_steenrod_barcode: RP^2 k=1 essential bar has birth == 5", "[steenrod_barcode]") {
    auto r = run_full(rp2_filtration(), /*k=*/1);
    REQUIRE(r.sb[2][0][1] == 5);  // birth = absolute index of (2,3)
}
