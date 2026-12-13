#include <catch2/catch_test_macros.hpp>

#include "steenroder/from_simplex_tree.hpp"
#include <steenroder/Steenrod_reduction.h>
#include <steenroder/Steenrod_cocycles.h>
#include <steenroder/Steenrod_sq.h>
#include <steenroder/Steenrod_barcode_impl.h>

using namespace steenroder;
using namespace steenroder;

// ── Minimal mock simplex tree ─────────────────────────────────────────────────
//
// Satisfies the concept required by from_simplex_tree<T>:
//   .filtration_simplex_range() → iterable of handles
//   .dimension(sh)              → int
//   .simplex_vertex_range(sh)   → iterable of vertex ids
//   .filtration(sh)             → double
//
// No gudhi headers needed.  Simplex handles are plain indices into a list of
// (vertices, filtration_value) records stored in filtration order.

struct MockSimplexTree {
    struct Record {
        std::vector<int> verts;
        double           filt;
    };

    std::vector<Record> records;   // must be in non-decreasing filtration order

    void insert(std::vector<int> verts, double filt) {
        // Sort vertices ascending (matching gudhi's convention).
        std::sort(verts.begin(), verts.end());
        records.push_back({std::move(verts), filt});
    }

    // ── Concept interface ─────────────────────────────────────────────────────
    // Handle = index into records.

    std::vector<size_t> filtration_simplex_range() const {
        std::vector<size_t> h(records.size());
        std::iota(h.begin(), h.end(), 0);
        return h;
    }

    int dimension(size_t h) const {
        return static_cast<int>(records[h].verts.size()) - 1;
    }

    const std::vector<int>& simplex_vertex_range(size_t h) const {
        return records[h].verts;
    }

    double filtration(size_t h) const { return records[h].filt; }
};

// ── Helper: build a MockSimplexTree for S^1 ───────────────────────────────────
//
// Same filtration as the S^1 used in test_steenrod_barcode.cpp:
//   abs 0: (0,)   filt 0   abs 3: (0,1) filt 3
//   abs 1: (1,)   filt 1   abs 4: (0,2) filt 4
//   abs 2: (2,)   filt 2   abs 5: (1,2) filt 5

static MockSimplexTree s1_tree() {
    MockSimplexTree st;
    st.insert({0},    0.0);
    st.insert({1},    1.0);
    st.insert({2},    2.0);
    st.insert({0, 1}, 3.0);
    st.insert({0, 2}, 4.0);
    st.insert({1, 2}, 5.0);
    return st;
}

// ── Helper: build a MockSimplexTree for RP^2 ─────────────────────────────────
//
// Same filtration as rp2_filtration() in test_steenrod_barcode.cpp.
// Each simplex gets filtration value == its absolute index (0..30) so the
// ordering is identical to the hard-coded Filtration_by_dim there.

static MockSimplexTree rp2_tree() {
    // Simplices listed in filtration order (abs index = position here).
    const std::vector<std::vector<int>> ordered = {
        {1},      {2},      {1,2},    {3},      {1,3},
        {2,3},    {4},      {1,4},    {2,4},    {1,2,4},
        {3,4},    {2,3,4},  {5},      {1,5},    {2,5},
        {3,5},    {1,3,5},  {2,3,5},  {4,5},    {1,4,5},
        {6},      {1,6},    {2,6},    {1,2,6},  {3,6},
        {1,3,6},  {4,6},    {3,4,6},  {5,6},    {2,5,6},
        {4,5,6},
    };
    MockSimplexTree st;
    for (int i = 0; i < (int)ordered.size(); ++i)
        st.insert(ordered[i], static_cast<double>(i));
    return st;
}

// ── Tests: from_simplex_tree output structure ─────────────────────────────────

TEST_CASE("from_simplex_tree: S^1 produces correct dim count", "[from_simplex_tree]") {
    auto r = from_simplex_tree(s1_tree());
    REQUIRE(r.fbd.size() == 2);   // dim 0 and dim 1
}

TEST_CASE("from_simplex_tree: S^1 simplex counts per dim", "[from_simplex_tree]") {
    auto r = from_simplex_tree(s1_tree());
    REQUIRE(r.fbd[0].idxs.size() == 3);   // 3 vertices
    REQUIRE(r.fbd[1].idxs.size() == 3);   // 3 edges
}

TEST_CASE("from_simplex_tree: S^1 absolute indices", "[from_simplex_tree]") {
    auto r = from_simplex_tree(s1_tree());
    REQUIRE(r.fbd[0].idxs == std::vector<Index>({0, 1, 2}));
    REQUIRE(r.fbd[1].idxs == std::vector<Index>({3, 4, 5}));
}

TEST_CASE("from_simplex_tree: S^1 filtration values", "[from_simplex_tree]") {
    auto r = from_simplex_tree(s1_tree());
    REQUIRE(r.filtration_values == std::vector<double>({0,1,2,3,4,5}));
}

TEST_CASE("from_simplex_tree: S^1 vertex tuples", "[from_simplex_tree]") {
    auto r = from_simplex_tree(s1_tree());
    REQUIRE(r.fbd[0].tups[0] == Simplex{0});
    REQUIRE(r.fbd[1].tups[0] == Simplex{0, 1});
    REQUIRE(r.fbd[1].tups[1] == Simplex{0, 2});
    REQUIRE(r.fbd[1].tups[2] == Simplex{1, 2});
}

TEST_CASE("from_simplex_tree: vertices are sorted ascending", "[from_simplex_tree]") {
    // Insert with reversed vertex order — should come out sorted.
    MockSimplexTree st;
    st.insert({2, 1, 0}, 1.0);
    auto r = from_simplex_tree(st);
    REQUIRE(r.fbd[2].tups[0] == Simplex{0, 1, 2});
}

// ── Tests: pipeline correctness through from_simplex_tree ─────────────────────

TEST_CASE("from_simplex_tree + pipeline: S^1 barcode", "[from_simplex_tree]") {
    auto r  = from_simplex_tree(s1_tree());
    auto rt = compute_reduced_triangular(r.fbd);
    auto br = compute_barcode_and_coho_reps(rt, &r.filtration_values);

    // H^0: vertex 0 is never killed — one essential bar.
    REQUIRE(br.barcode[0].size() == 1);
    REQUIRE(br.barcode[0][0][0] == -1);

    // H^1: two vertices are killed by edges (two finite bars) plus one essential
    // bar for the fundamental cycle.  Total: 3 bars, exactly one essential.
    REQUIRE(br.barcode[1].size() == 3);
    int n_essential = 0;
    for (const auto& bar : br.barcode[1])
        if (bar[0] == -1) ++n_essential;
    REQUIRE(n_essential == 1);
}

TEST_CASE("from_simplex_tree + pipeline: S^1 Steenrod barcode empty", "[from_simplex_tree]") {
    auto r   = from_simplex_tree(s1_tree());
    auto rt  = compute_reduced_triangular(r.fbd);
    auto br  = compute_barcode_and_coho_reps(rt, &r.filtration_values);
    auto spx = rt.spx2idx;
    auto st  = compute_steenrod_matrix(1, br.coho_reps, r.fbd, spx, 1);
    auto sb  = compute_steenrod_barcode(1, st, rt, br, &r.filtration_values);

    for (const auto& bars : sb)
        REQUIRE(bars.empty());
}

TEST_CASE("from_simplex_tree + pipeline: RP^2 Steenrod barcode", "[from_simplex_tree]") {
    // Ground truth: steenrod_barcode[2] has one essential bar with birth == 5.
    auto r   = from_simplex_tree(rp2_tree());
    auto rt  = compute_reduced_triangular(r.fbd);
    auto br  = compute_barcode_and_coho_reps(rt, &r.filtration_values);
    auto spx = rt.spx2idx;
    auto st  = compute_steenrod_matrix(1, br.coho_reps, r.fbd, spx, 1);
    auto sb  = compute_steenrod_barcode(1, st, rt, br, &r.filtration_values);

    REQUIRE(sb.size() == 3);
    REQUIRE(sb[2].size() == 1);
    REQUIRE(sb[2][0] == Bar{-1, 5});
}
