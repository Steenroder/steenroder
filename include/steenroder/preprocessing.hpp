#pragma once

#include <algorithm>
#include <bitset>
#include <set>
#include <stdexcept>
#include <vector>

#include <gudhi/Steenrod_types.h>
#include <gudhi/Steenrod_reduction.h>   // Filtration_by_dim

namespace steenroder {

// Standalone helper: the filtration types are the canonical ones of the GUDHI
// module (gudhi/Steenrod_types.h, gudhi/Steenrod_reduction.h).
using Gudhi::steenrod_persistence::Filtration_by_dim;
using Gudhi::steenrod_persistence::Index;
using Gudhi::steenrod_persistence::Simplex;

// ── make_filtration_from_top ──────────────────────────────────────────────────

/// Build a Filtration_by_dim from a list of top simplices.
///
/// All faces (non-empty subsets) of every top simplex are enumerated,
/// deduplicated, then sorted deterministically:
///   primary key   = dimension (ascending)
///   secondary key = lex order on vertex labels (ascending)
///
/// This mirrors sort_filtration_by_dim from preprocessing.py but uses a
/// deterministic ordering instead of random.shuffle.  Each simplex receives a
/// consecutive absolute filtration index (0, 1, 2, …) in that order.
///
/// Precondition: every simplex in top_simplices is sorted (ascending vertex ids).
/// Throws std::invalid_argument if a top simplex has 32 or more vertices.
inline Filtration_by_dim make_filtration_from_top(
    const std::vector<Simplex>& top_simplices
) {
    // ── 1. Collect all non-empty faces ────────────────────────────────────────
    // Use a set for automatic deduplication; Simplex (vector<int32_t>) compares
    // lexicographically, which is fine here — we sort by (size, lex) below.
    std::set<Simplex> face_set;

    for (const Simplex& top : top_simplices) {
        const int n = static_cast<int>(top.size());
        // The subsets are enumerated with a 32-bit mask.  (A simplex with 32
        // vertices already has more faces than Index can count.)
        if (n >= 32)
            throw std::invalid_argument(
                "make_filtration_from_top: a top simplex has 32 or more vertices");
        // Iterate over all 2^n - 1 non-empty subsets via bitmask.
        for (unsigned mask = 1u; mask < (1u << n); ++mask) {
            Simplex face;
            face.reserve(std::bitset<32>(mask).count());
            for (int i = 0; i < n; ++i)
                if (mask & (1u << i))
                    face.push_back(top[i]);
            // top is sorted and we iterate bits low-to-high → face is sorted.
            face_set.insert(face);
        }
    }

    // ── 2. Sort by (dim, lex) ─────────────────────────────────────────────────
    std::vector<Simplex> sorted_faces(face_set.begin(), face_set.end());
    std::stable_sort(sorted_faces.begin(), sorted_faces.end(),
        [](const Simplex& a, const Simplex& b) {
            if (a.size() != b.size()) return a.size() < b.size();
            return a < b;
        });

    // ── 3. Determine maxdim ───────────────────────────────────────────────────
    int maxdim = 0;
    for (const Simplex& s : sorted_faces)
        maxdim = std::max(maxdim, static_cast<int>(s.size()) - 1);

    // ── 4. Fill Filtration_by_dim ───────────────────────────────────────────────
    Filtration_by_dim fbd(maxdim + 1);
    Index abs_idx = 0;
    for (const Simplex& spx : sorted_faces) {
        const int dim = static_cast<int>(spx.size()) - 1;
        fbd[dim].idxs.push_back(abs_idx++);
        fbd[dim].tups.push_back(spx);
    }

    return fbd;
}

} // namespace steenroder
