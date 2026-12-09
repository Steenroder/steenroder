#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gudhi/Steenrod_types.h>
#include <gudhi/Steenrod_reduction.h>   // Filtration_by_dim, Spx_to_idx

namespace steenroder {

// Standalone helper: the filtration types are the canonical ones of the GUDHI
// module (gudhi/Steenrod_types.h, gudhi/Steenrod_reduction.h).
using Gudhi::steenrod_persistence::Filtration_by_dim;
using Gudhi::steenrod_persistence::Index;
using Gudhi::steenrod_persistence::Simplex;

namespace detail {

inline std::string simplex_to_string(const Simplex& s) {
    std::string out = "(";
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (i > 0) out += ", ";
        out += std::to_string(s[i]);
    }
    return out + ")";
}

}  // namespace detail

// ── filtration_from_simplices ─────────────────────────────────────────────────

/// Validate a simplex-wise filtration and group it by dimension.
///
/// `simplices[i]` is the vertex list of the i-th simplex of the filtration, in
/// any vertex order.  `filtration_values`, when not null, holds one value per
/// simplex.
///
/// Throws std::invalid_argument, naming the offending position, unless:
///   - every simplex is non-empty and has pairwise distinct vertices;
///   - no simplex appears twice;
///   - every codimension-1 face of a simplex appears earlier in the list
///     (hence the list is closed under faces and faces precede cofaces);
///   - `filtration_values` has one entry per simplex, none of them NaN, and
///     is non-decreasing.
///
/// The returned Filtration_by_dim uses the positions in `simplices` as
/// absolute filtration indices and stores every simplex with its vertices
/// sorted in ascending order.
inline Filtration_by_dim filtration_from_simplices(
    std::vector<Simplex> simplices,
    const std::vector<double>* filtration_values = nullptr
) {
    using Gudhi::steenrod_persistence::Spx_to_idx;

    const std::size_t n = simplices.size();

    if (filtration_values != nullptr) {
        const std::vector<double>& fv = *filtration_values;
        if (fv.size() != n)
            throw std::invalid_argument(
                "filtration_values has " + std::to_string(fv.size()) +
                " entries but the filtration has " + std::to_string(n) + " simplices");
        for (std::size_t i = 0; i < n; ++i) {
            if (std::isnan(fv[i]))
                throw std::invalid_argument(
                    "filtration_values[" + std::to_string(i) + "] is NaN");
            if (i > 0 && fv[i] < fv[i - 1])
                throw std::invalid_argument(
                    "filtration_values must be non-decreasing, but entry " +
                    std::to_string(i) + " is smaller than entry " + std::to_string(i - 1));
        }
    }

    // Count the simplices of each dimension first, so that the tables below
    // are allocated once instead of growing (this matters on large inputs).
    std::vector<std::size_t> count;
    for (const Simplex& spx : simplices) {
        if (spx.empty()) continue;   // reported below, with its position
        if (spx.size() > count.size()) count.resize(spx.size(), 0);
        ++count[spx.size() - 1];
    }

    // Position of every simplex seen so far, per dimension.
    std::vector<Spx_to_idx> seen(count.size());
    Filtration_by_dim fbd(count.size());
    for (std::size_t d = 0; d < count.size(); ++d) {
        seen[d].reserve(count[d]);
        fbd[d].idxs.reserve(count[d]);
        fbd[d].tups.reserve(count[d]);
    }
    Simplex face;

    for (std::size_t i = 0; i < n; ++i) {
        Simplex& spx = simplices[i];
        if (spx.empty())
            throw std::invalid_argument(
                "simplex at position " + std::to_string(i) + " is empty");
        std::sort(spx.begin(), spx.end());
        if (std::adjacent_find(spx.begin(), spx.end()) != spx.end())
            throw std::invalid_argument(
                "simplex at position " + std::to_string(i) + " has a repeated vertex: " +
                detail::simplex_to_string(spx));

        const std::size_t dim = spx.size() - 1;

        const auto found = seen[dim].find(spx);
        if (found != seen[dim].end())
            throw std::invalid_argument(
                "simplex " + detail::simplex_to_string(spx) + " appears twice, at positions " +
                std::to_string(found->second) + " and " + std::to_string(i));

        // Every codimension-1 face must already be present.  By induction this
        // gives closure under all faces, with faces preceding cofaces.
        if (dim > 0) {
            for (std::size_t skip = 0; skip <= dim; ++skip) {
                face.clear();
                for (std::size_t j = 0; j <= dim; ++j)
                    if (j != skip) face.push_back(spx[j]);
                if (seen[dim - 1].find(face) == seen[dim - 1].end())
                    throw std::invalid_argument(
                        "simplex " + detail::simplex_to_string(spx) + " at position " +
                        std::to_string(i) + " comes before its face " +
                        detail::simplex_to_string(face) +
                        ", or that face is missing: the filtration must be closed under "
                        "faces, with faces preceding cofaces");
            }
        }

        seen[dim].emplace(spx, static_cast<Index>(i));
        fbd[dim].idxs.push_back(static_cast<Index>(i));
        fbd[dim].tups.push_back(std::move(spx));
    }
    return fbd;
}

} // namespace steenroder
