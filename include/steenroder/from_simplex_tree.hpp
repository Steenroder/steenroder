#pragma once

#include <algorithm>
#include <utility>
#include <vector>

#include <gudhi/Steenrod_types.h>
#include <gudhi/Steenrod_reduction.h>   // Filtration_by_dim

namespace steenroder {

// Standalone helper: the filtration types are the canonical ones of the GUDHI
// module (gudhi/Steenrod_types.h, gudhi/Steenrod_reduction.h).
using Gudhi::steenrod_persistence::Filtration_by_dim;
using Gudhi::steenrod_persistence::Index;
using Gudhi::steenrod_persistence::Simplex;

// ── SimplexTreeFiltration ─────────────────────────────────────────────────────

/// Result of converting a simplex tree to steenroder's internal format.
struct SimplexTreeFiltration {
    Filtration_by_dim   fbd;               ///< simplices grouped by dimension
    std::vector<double> filtration_values; ///< one value per absolute simplex index
};

// ── from_simplex_tree ─────────────────────────────────────────────────────────

/// Convert any simplex tree to a SimplexTreeFiltration.
///
/// Works with Gudhi::Simplex_tree<> or any type that satisfies the concept:
///
///   st.filtration_simplex_range()      → iterable of opaque simplex handles
///   st.dimension(sh)                   → int      (0 = vertex, 1 = edge, ...)
///   st.simplex_vertex_range(sh)        → iterable of vertex ids (any integer type)
///   st.filtration(sh)                  → arithmetic (filtration value)
///
/// Simplices are expected in non-decreasing filtration order (the invariant
/// maintained by Gudhi::Simplex_tree after calling initialize_filtration()).
/// Within the same filtration value, lower-dimensional simplices must come
/// first — this is Gudhi's default and the requirement for a valid filtration.
///
/// Vertex ids may be arbitrary integers; they are cast to Index (int32_t).
/// Vertices within each simplex are sorted ascending so the result matches
/// the convention used throughout steenroder.
template <typename SimplexTree>
SimplexTreeFiltration from_simplex_tree(const SimplexTree& st) {
    SimplexTreeFiltration out;
    out.filtration_values.reserve(1 << 12);   // grow as needed

    Index abs_idx = 0;

    for (auto sh : st.filtration_simplex_range()) {
        const int dim = static_cast<int>(st.dimension(sh));

        // Extend fbd if we see a new dimension.
        if (dim >= static_cast<int>(out.fbd.size()))
            out.fbd.resize(dim + 1);

        // Collect vertices and sort them ascending.
        Simplex spx;
        for (auto v : st.simplex_vertex_range(sh))
            spx.push_back(static_cast<Index>(v));
        std::sort(spx.begin(), spx.end());

        out.fbd[dim].idxs.push_back(abs_idx);
        out.fbd[dim].tups.push_back(std::move(spx));
        out.filtration_values.push_back(
            static_cast<double>(st.filtration(sh)));

        ++abs_idx;
    }

    return out;
}

} // namespace steenroder
