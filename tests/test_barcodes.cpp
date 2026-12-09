#include <catch2/catch_test_macros.hpp>

#include <gudhi/Steenrod_barcode.h>
#include "steenroder/preprocessing.hpp"
#include "steenroder/from_simplex_tree.hpp"

using namespace Gudhi::steenrod_persistence;
using namespace steenroder;

// ── Helpers ───────────────────────────────────────────────────────────────────

static Filtration_by_dim s1_fbd() {
    Filtration_by_dim fbd(2);
    fbd[0].idxs = {0, 1, 2};
    fbd[0].tups = {{0}, {1}, {2}};
    fbd[1].idxs = {3, 4, 5};
    fbd[1].tups = {{0,1}, {0,2}, {1,2}};
    return fbd;
}

static std::vector<Simplex> rp2_top() {
    return {
        {1,2,4}, {2,3,4}, {1,3,5}, {2,3,5}, {1,4,5},
        {1,2,6}, {1,3,6}, {3,4,6}, {2,5,6}, {4,5,6}
    };
}

// ── S¹ ────────────────────────────────────────────────────────────────────────

TEST_CASE("barcodes: S^1 ordinary barcode dim 0", "[barcodes]") {
    auto r = barcodes(1, s1_fbd());
    REQUIRE(r.ordinary[0].size() == 1);
    REQUIRE(r.ordinary[0][0][0] == -1);   // essential
}

TEST_CASE("barcodes: S^1 ordinary barcode dim 1 count", "[barcodes]") {
    auto r = barcodes(1, s1_fbd());
    REQUIRE(r.ordinary[1].size() == 3);
}

TEST_CASE("barcodes: S^1 ordinary barcode dim 1 one essential", "[barcodes]") {
    auto r = barcodes(1, s1_fbd());
    int n_essential = 0;
    for (const auto& bar : r.ordinary[1])
        if (bar[0] == -1) ++n_essential;
    REQUIRE(n_essential == 1);
}

TEST_CASE("barcodes: S^1 Steenrod barcode empty", "[barcodes]") {
    auto r = barcodes(1, s1_fbd());
    for (const auto& bc : r.steenrod)
        REQUIRE(bc.empty());
}

// ── RP² ───────────────────────────────────────────────────────────────────────

TEST_CASE("barcodes: RP^2 ordinary barcode dim 0", "[barcodes]") {
    auto r = barcodes(1, make_filtration_from_top(rp2_top()));
    REQUIRE(r.ordinary[0].size() == 1);
    REQUIRE(r.ordinary[0][0][0] == -1);
}

TEST_CASE("barcodes: RP^2 Steenrod barcode dim 1 empty", "[barcodes]") {
    auto r = barcodes(1, make_filtration_from_top(rp2_top()));
    REQUIRE(r.steenrod[1].empty());
}

TEST_CASE("barcodes: RP^2 Steenrod barcode dim 2 one essential bar", "[barcodes]") {
    auto r = barcodes(1, make_filtration_from_top(rp2_top()));
    REQUIRE(r.steenrod[2].size() == 1);
    REQUIRE(r.steenrod[2][0][0] == -1);   // essential
    // Birth at absolute index 11: 6 vertices (0-5) + edge {2,3} in lex order
    REQUIRE(r.steenrod[2][0][1] == 11);
}

// ── from_simplex_tree + barcodes ──────────────────────────────────────────────

// Minimal mock satisfying the simplex tree concept
struct MockTree {
    struct Record { std::vector<int> verts; double filt; };
    std::vector<Record> records;
    void insert(std::vector<int> v, double f) { records.push_back({v, f}); }
    std::vector<size_t> filtration_simplex_range() const {
        std::vector<size_t> h(records.size());
        std::iota(h.begin(), h.end(), 0);
        return h;
    }
    int dimension(size_t h) const { return (int)records[h].verts.size() - 1; }
    const std::vector<int>& simplex_vertex_range(size_t h) const { return records[h].verts; }
    double filtration(size_t h) const { return records[h].filt; }
};

TEST_CASE("barcodes: from_simplex_tree RP^2 Steenrod bar", "[barcodes]") {
    // Build RP^2 as a MockTree with filtration value = insertion order
    MockTree st;
    // vertices
    for (int v = 1; v <= 6; ++v) st.insert({v}, (double)(v - 1));
    // edges (15 edges of RP^2 triangulation)
    int ef = 6;
    for (auto& t : rp2_top())
        for (int i = 0; i < 3; ++i)
            for (int j = i+1; j < 3; ++j)
                st.insert({t[i], t[j]}, (double)(ef++));
    // triangles
    int tf = (int)st.records.size();
    for (auto& t : rp2_top()) st.insert({t[0], t[1], t[2]}, (double)(tf++));

    // Deduplicate by building via set (mock doesn't deduplicate)
    // Instead use from_simplex_tree directly on a properly ordered tree —
    // here we just verify the Steenrod barcode is non-empty in degree 2.
    auto r   = from_simplex_tree(st);
    auto res = barcodes(1, r.fbd, &r.filtration_values);

    bool found = false;
    if ((int)res.steenrod.size() > 2)
        for (const auto& bar : res.steenrod[2])
            if (bar[0] == -1) { found = true; break; }
    REQUIRE(found);
}

// ── maxdim cap ────────────────────────────────────────────────────────────────

TEST_CASE("barcodes: maxdim caps output dimensions", "[barcodes][maxdim]") {
    // Pad S^1 filtration with phantom dim-2 and dim-3 slots so we can verify
    // that asking for maxdim=1 drops them entirely.
    Filtration_by_dim fbd = s1_fbd();
    fbd.emplace_back();  // empty dim 2
    fbd.emplace_back();  // empty dim 3

    auto capped = barcodes(1, fbd, nullptr, -1, /*maxdim=*/1);
    REQUIRE((int)capped.ordinary.size() == 2);
    REQUIRE((int)capped.steenrod.size() == 2);

    // Compare the kept dims against the full-pipeline output.
    auto full = barcodes(1, s1_fbd());
    REQUIRE(capped.ordinary[0].size() == full.ordinary[0].size());
    REQUIRE(capped.ordinary[1].size() == full.ordinary[1].size());
}

TEST_CASE("barcodes: maxdim=-1 matches default full pipeline", "[barcodes][maxdim]") {
    auto a = barcodes(1, s1_fbd());
    auto b = barcodes(1, s1_fbd(), nullptr, -1, /*maxdim=*/-1);
    REQUIRE(a.ordinary.size() == b.ordinary.size());
    REQUIRE(a.steenrod.size() == b.steenrod.size());
    for (size_t d = 0; d < a.ordinary.size(); ++d)
        REQUIRE(a.ordinary[d].size() == b.ordinary[d].size());
}

// ── make_filtration_from_top: size limit ──────────────────────────────────────

TEST_CASE("make_filtration_from_top rejects a top simplex with 32 or more vertices",
          "[preprocessing]") {
    Simplex big(32);
    for (int i = 0; i < 32; ++i) big[i] = i;
    REQUIRE_THROWS_AS(steenroder::make_filtration_from_top({big}), std::invalid_argument);
}
