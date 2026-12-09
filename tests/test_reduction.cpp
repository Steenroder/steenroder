#include <catch2/catch_test_macros.hpp>

#include <gudhi/Steenrod_reduction.h>

using namespace Gudhi::steenrod_persistence;

// ── drop_elements ─────────────────────────────────────────────────────────────

TEST_CASE("drop_elements: edge gives two vertices", "[reduction]") {
    Simplex edge = {0, 1};
    auto faces = drop_elements(edge);
    REQUIRE(faces.size() == 2);
    // Dropping index 0 (vertex 0) gives {1}; dropping index 1 gives {0}.
    REQUIRE(faces[0] == Simplex{1});
    REQUIRE(faces[1] == Simplex{0});
}

TEST_CASE("drop_elements: triangle gives three edges", "[reduction]") {
    Simplex tri = {0, 1, 2};
    auto faces = drop_elements(tri);
    REQUIRE(faces.size() == 3);
    REQUIRE(faces[0] == Simplex{1, 2});
    REQUIRE(faces[1] == Simplex{0, 2});
    REQUIRE(faces[2] == Simplex{0, 1});
}

TEST_CASE("drop_elements: faces are sorted", "[reduction]") {
    Simplex spx = {2, 5, 7, 11};
    auto faces = drop_elements(spx);
    REQUIRE(faces.size() == 4);
    for (const auto& f : faces)
        REQUIRE(std::is_sorted(f.begin(), f.end()));
}

// ── twist_reduction ───────────────────────────────────────────────────────────
//
// Hand-traced example: dim-0 coboundary of the circle filtration
//   vertices: (0,) (1,) (2,)   rel idxs: 0 1 2
//   edges:    (0,1)(0,2)(1,2)  rel idxs: 0 1 2
//
// Coboundary columns (rows = rel edge indices):
//   col 0 (vertex 0): edges (0,1)->0, (0,2)->1  →  [0, 1]
//   col 1 (vertex 1): edges (0,1)->0, (1,2)->2  →  [0, 2]
//   col 2 (vertex 2): edges (0,2)->1, (1,2)->2  →  [1, 2]
//
// Reduction (j from 2 to 0, pivot = first element):
//   j=2: pivot=1, unclaimed → pivots[1]=2
//   j=1: pivot=0, unclaimed → pivots[0]=1
//   j=0: pivot=0, claimed by col 1 → reduce:
//          coboundary[0] = symm_diff({0,1},{0,2}) = {1,2}
//          triangular[0] = symm_diff({0},{1})     = {0,1}
//        pivot=1, claimed by col 2 → reduce:
//          coboundary[0] = symm_diff({1,2},{1,2}) = {}
//          triangular[0] = symm_diff({0,1},{2})   = {0,1,2}
//        empty → no pivot set
//
// Expected:
//   reduced   = {[], [0,2], [1,2]}
//   triangular = {[0,1,2], [1], [2]}
//   rel_idxs_to_clear = {1, 0}   (pivot values in order: j=2→1, j=1→0)
//   pivots_lookup = [1, 2, -1]

TEST_CASE("twist_reduction: circle dim-0 coboundary", "[reduction]") {
    Matrix coboundary = {{0, 1}, {0, 2}, {1, 2}};
    Matrix triangular = {{0}, {1}, {2}};
    std::vector<Index> pivots_lookup(3, -1); // 3 edges

    auto rel_clear = twist_reduction(coboundary, triangular, pivots_lookup);

    // Reduced columns
    REQUIRE(coboundary[0].empty());
    REQUIRE(coboundary[1] == Column{0, 2});
    REQUIRE(coboundary[2] == Column{1, 2});

    // V matrix
    REQUIRE(triangular[0] == Column{0, 1, 2});
    REQUIRE(triangular[1] == Column{1});
    REQUIRE(triangular[2] == Column{2});

    // Cleared indices (order matters: j=2 adds first, j=1 adds second)
    REQUIRE(rel_clear == std::vector<Index>{1, 0});

    // Pivots lookup
    REQUIRE(pivots_lookup[0] == 1);
    REQUIRE(pivots_lookup[1] == 2);
    REQUIRE(pivots_lookup[2] == -1);
}

TEST_CASE("twist_reduction: already-reduced matrix is unchanged", "[reduction]") {
    // A diagonal matrix needs no reduction (all pivots distinct).
    Matrix coboundary = {{0}, {1}, {2}};
    Matrix triangular = {{0}, {1}, {2}};
    std::vector<Index> pivots_lookup(3, -1);

    auto rel_clear = twist_reduction(coboundary, triangular, pivots_lookup);

    REQUIRE(coboundary[0] == Column{0});
    REQUIRE(coboundary[1] == Column{1});
    REQUIRE(coboundary[2] == Column{2});
    REQUIRE(rel_clear.size() == 3);
}

TEST_CASE("twist_reduction: all-zero matrix stays zero", "[reduction]") {
    Matrix coboundary = {{}, {}, {}};
    Matrix triangular = {{0}, {1}, {2}};
    std::vector<Index> pivots_lookup(3, -1);

    auto rel_clear = twist_reduction(coboundary, triangular, pivots_lookup);

    for (const auto& col : coboundary) REQUIRE(col.empty());
    REQUIRE(rel_clear.empty());
}

// ── compute_reduced_triangular: circle (1-sphere) ────────────────────────────
//
// Filtration: (0,) (1,) (2,) (0,1) (0,2) (1,2)
// Absolute indices: 0    1    2     3      4     5
//
// Expected (hand-traced above):
//   reduced[0]    = {[], [0,2], [1,2]}
//   triangular[0] = {[0,1,2], [1], [2]}
//   reduced[1]    = {[], [], []}
//   triangular[1] = {[0,2], [1,2], [2]}

TEST_CASE("compute_reduced_triangular: circle (S^1)", "[reduction]") {
    Filtration_by_dim fbd(2);

    // dim 0: vertices
    fbd[0].idxs = {0, 1, 2};
    fbd[0].tups = {{0}, {1}, {2}};

    // dim 1: edges (in filtration order)
    fbd[1].idxs = {3, 4, 5};
    fbd[1].tups = {{0, 1}, {0, 2}, {1, 2}};

    auto rt = compute_reduced_triangular(fbd);

    // ── dim 0 ──
    REQUIRE(rt.reduced[0][0].empty());
    REQUIRE(rt.reduced[0][1] == Column{0, 2});
    REQUIRE(rt.reduced[0][2] == Column{1, 2});

    REQUIRE(rt.triangular[0][0] == Column{0, 1, 2});
    REQUIRE(rt.triangular[0][1] == Column{1});
    REQUIRE(rt.triangular[0][2] == Column{2});

    // ── dim 1 ──
    REQUIRE(rt.reduced[1][0].empty());
    REQUIRE(rt.reduced[1][1].empty());
    REQUIRE(rt.reduced[1][2].empty());

    REQUIRE(rt.triangular[1][0] == Column{0, 2});
    REQUIRE(rt.triangular[1][1] == Column{1, 2});
    REQUIRE(rt.triangular[1][2] == Column{2});

    // ── spx2idx sanity ──
    REQUIRE(rt.spx2idx[0].at(Simplex{0}) == 0);
    REQUIRE(rt.spx2idx[0].at(Simplex{1}) == 1);
    REQUIRE(rt.spx2idx[1].at(Simplex{0, 1}) == 0);
    REQUIRE(rt.spx2idx[1].at(Simplex{1, 2}) == 2);

    // ── absolute indices pass-through ──
    REQUIRE(rt.idxs[0] == std::vector<Index>{0, 1, 2});
    REQUIRE(rt.idxs[1] == std::vector<Index>{3, 4, 5});
}
