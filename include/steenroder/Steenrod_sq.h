/*    This file is part of steenroder - https://github.com/Steenroder/steenroder - released under the MIT license.
 *    See the file LICENSE for details.
 *    Author(s):       Anibal M. Medina-Mardones
 *
 *    Copyright (C) 2026 Steenroder
 */

#ifndef STEENROD_SQ_H_
#define STEENROD_SQ_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <utility>
#include <vector>

#ifdef STEENRODER_USE_TBB
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#endif

#include <steenroder/Steenrod_types.h>
#include <steenroder/Steenrod_cocycles.h>
#include <steenroder/Steenrod_reduction.h>

namespace steenroder {

/** \brief Sq^k matrix by dimension.
 * \ingroup steenrod_persistence
 *
 * ``Steenrod_matrix[d][j]`` is a sorted column of relative (dim-``d``) indices
 * representing Sq^k applied to the ``j``-th cohomology representative in
 * degree ``d-k``. There is one entry per dimension of the complex; entries
 * ``0..k-1`` are empty padding (Sq^k has no source in those degrees).
 */
using Steenrod_matrix = std::vector<Matrix>;

/** \brief Decide whether the simplex pair ``(a, b)`` contributes to Sq^k.
 * \ingroup steenrod_persistence
 *
 * Preconditions (guaranteed by the caller):
 *   - ``a``, ``b``, ``u`` are sorted and ``u`` equals the sorted union of ``a`` and ``b``.
 *   - ``|u| == dim + k + 1`` (caller already checked).
 *   - ``u`` exists in the target dimension's simplex-index map (caller checked).
 */
inline bool stsq_parity(const Simplex& a, const Simplex& b, const Simplex& u) {
  // Asymmetric differences.
  Simplex a_bar;
  Simplex b_bar;
  a_bar.reserve(a.size());
  b_bar.reserve(b.size());
  std::set_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(a_bar));
  std::set_difference(b.begin(), b.end(), a.begin(), a.end(), std::back_inserter(b_bar));

  // u_bar = merge of two disjoint sorted ranges.
  Simplex u_bar;
  u_bar.reserve(a_bar.size() + b_bar.size());
  std::merge(a_bar.begin(), a_bar.end(), b_bar.begin(), b_bar.end(), std::back_inserter(u_bar));

  // All vertices in a_bar must share the same (pos_u + pos_bar) parity.
  int a_idx = -1;
  for (Index v : a_bar) {
    const int pos_u = static_cast<int>(std::lower_bound(u.begin(), u.end(), v) - u.begin());
    const int pos_bar = static_cast<int>(std::lower_bound(u_bar.begin(), u_bar.end(), v) - u_bar.begin());
    const int idx_v = (pos_u + pos_bar) & 1;
    if (a_idx < 0) {
      a_idx = idx_v;
    } else if (idx_v != a_idx) {
      return false;
    }
  }

  // All vertices in b_bar must have the complementary parity.
  const int b_expected = 1 - a_idx;
  for (Index v : b_bar) {
    const int pos_u = static_cast<int>(std::lower_bound(u.begin(), u.end(), v) - u.begin());
    const int pos_bar = static_cast<int>(std::lower_bound(u_bar.begin(), u_bar.end(), v) - u_bar.begin());
    const int idx_v = (pos_u + pos_bar) & 1;
    if (idx_v != b_expected) return false;
  }

  return true;
}

/** \brief Apply Sq^k to every cohomology representative in one dimension.
 * \ingroup steenrod_persistence
 *
 * @param[in] coho_reps_dim Cohomology representatives in this dimension.
 * @param[in] tups_dim      Vertex lists for every dim-simplex.
 * @param[in] spx2idx_dpk   Map from (dim+k)-simplex to its relative index.
 * @param[in] length        ``dim + k + 1``.
 * @param[in] n_jobs        Reserved; currently ignored.  The parallelism is
 *                          controlled by the TBB task_arena set up at the
 *                          top-level ``barcodes()`` entry.
 * @return One column per representative (sorted relative indices in dim+k).
 */
inline Matrix populate_steenrod_matrix_single_dim(const std::vector<CohoRep>& coho_reps_dim,
                                                  const std::vector<Simplex>& tups_dim,
                                                  const Spx_to_idx& spx2idx_dpk,
                                                  int length,
                                                  [[maybe_unused]] int n_jobs = -1) {
  const int n_reps = static_cast<int>(coho_reps_dim.size());
  Matrix result(n_reps);

  // Concurrency control happens at the top-level ``barcodes()`` entry via
  // ``tbb::task_arena`` (when TBB is enabled); ``n_jobs`` is ignored here.
  // Writes to ``result[idx]`` are slot-disjoint, so the loop is safe to
  // parallelise.
#ifdef STEENRODER_USE_TBB
  tbb::parallel_for(0, n_reps, [&](int idx) {
#else
  for (int idx = 0; idx < n_reps; ++idx) {
#endif
    const CohoRep& rep = coho_reps_dim[idx];

    // Gather actual simplex vertex lists for this representative.
    std::vector<Simplex> cocycle;
    cocycle.reserve(rep.size());
    for (Index rel : rep) cocycle.push_back(tups_dim[rel]);

    // Accumulate (dim+k)-relative indices in a flat vector; each occurrence
    // toggles GF(2) presence, reduced by run-length-mod-2 after sorting.
    std::vector<Index> flat_indices;
    Simplex u;
    u.reserve(length);

    const int nc = static_cast<int>(cocycle.size());
    for (int i = 0; i < nc; ++i) {
      for (int j = i + 1; j < nc; ++j) {
        u.clear();
        std::set_union(cocycle[i].begin(), cocycle[i].end(),
                       cocycle[j].begin(), cocycle[j].end(),
                       std::back_inserter(u));

        if (static_cast<int>(u.size()) != length) continue;

        auto it = spx2idx_dpk.find(u);
        if (it == spx2idx_dpk.end()) continue;
        if (!stsq_parity(cocycle[i], cocycle[j], u)) continue;

        flat_indices.push_back(it->second);
      }
    }

    // Reduce mod 2: keep indices appearing an odd number of times.
    std::sort(flat_indices.begin(), flat_indices.end());
    Column col;
    col.reserve(flat_indices.size());
    const std::size_t n_flat = flat_indices.size();
    for (std::size_t p = 0; p < n_flat;) {
      std::size_t q = p + 1;
      while (q < n_flat && flat_indices[q] == flat_indices[p]) ++q;
      if ((q - p) & 1) col.push_back(flat_indices[p]);
      p = q;
    }
    result[idx] = std::move(col);
#ifdef STEENRODER_USE_TBB
  });
#else
  }
#endif

  return result;
}

/** \brief How \ref compute_steenrod_matrix enumerates the pairs of simplices
 * that contribute to Sq^k.
 * \ingroup steenrod_persistence
 */
enum class Sq_loop {
  automatic,  /**< Per dimension, the cheaper of the two by an estimate of the work. */
  pairs,      /**< Loop over the pairs of simplices of every representative. */
  targets     /**< Loop over the (dim+k)-simplices and the pairs of faces of each. */
};

/** \brief The pairs of faces of a simplex with ``n`` vertices that contribute to Sq^k.
 * \ingroup steenrod_persistence
 *
 * A face of codimension ``k`` is given by the ``k`` positions it leaves out.
 * ``pairs`` lists the pairs of such faces ``(a, b)``, as indices into
 * ``faces``, whose union is the whole simplex and which pass the test of
 * \ref stsq_parity. The test depends on the positions only, so one table
 * serves every simplex of that size.
 */
struct Sq_face_pairs {
  std::vector<std::vector<int>> faces;      /**< Omitted positions of each codimension-k face, sorted. */
  std::vector<std::pair<int, int>> pairs;   /**< Contributing pairs of faces. */
};

/** \brief Build the table of \ref Sq_face_pairs.
 * \ingroup steenrod_persistence
 *
 * @param[in] n  Number of vertices of the simplex, ``dim + k + 1``.
 * @param[in] k  Steenrod square, ``1 <= k``.
 */
inline Sq_face_pairs make_sq_face_pairs(int n, int k) {
  Sq_face_pairs table;
  if (k < 1 || k > n) return table;

  // All k-subsets of the positions 0..n-1, in lexicographic order.
  std::vector<int> omitted(k);
  for (int i = 0; i < k; ++i) omitted[i] = i;
  while (true) {
    table.faces.push_back(omitted);
    int i = k - 1;
    while (i >= 0 && omitted[i] == n - k + i) --i;
    if (i < 0) break;
    ++omitted[i];
    for (int j = i + 1; j < k; ++j) omitted[j] = omitted[j - 1] + 1;
  }

  // Faces a = u \ R_a and b = u \ R_b have union u exactly when R_a and R_b
  // are disjoint; then a \ b = R_b and b \ a = R_a. In the merge of the two
  // sets, the vertices of each must share one parity of
  // (position in u) + (position in the merge), and the two parities differ.
  const int n_faces = static_cast<int>(table.faces.size());
  for (int fa = 0; fa < n_faces; ++fa) {
    for (int fb = fa + 1; fb < n_faces; ++fb) {
      const std::vector<int>& ra = table.faces[fa];
      const std::vector<int>& rb = table.faces[fb];
      int ia = 0, ib = 0, parity_a = -1, parity_b = -1;
      bool contributes = true;
      while (contributes && (ia < k || ib < k)) {
        const int pos_merge = ia + ib;
        if (ib == k || (ia < k && ra[ia] < rb[ib])) {
          const int parity = (ra[ia] + pos_merge) & 1;
          if (parity_a < 0) parity_a = parity;
          else if (parity != parity_a) contributes = false;
          ++ia;
        } else if (ia == k || rb[ib] < ra[ia]) {
          const int parity = (rb[ib] + pos_merge) & 1;
          if (parity_b < 0) parity_b = parity;
          else if (parity != parity_b) contributes = false;
          ++ib;
        } else {
          contributes = false;  // a common omitted position: the union is not u
        }
      }
      if (contributes && parity_a != parity_b) table.pairs.emplace_back(fa, fb);
    }
  }
  return table;
}

/** \brief Apply Sq^k to every cohomology representative in one dimension,
 * looping over the simplices of dimension ``dim + k``.
 * \ingroup steenrod_persistence
 *
 * Returns the same matrix as \ref populate_steenrod_matrix_single_dim. For
 * every (dim+k)-simplex ``u`` and every pair of faces ``(a, b)`` of ``u``
 * listed by \ref make_sq_face_pairs, ``u`` is added to the column of every
 * representative that contains both ``a`` and ``b``. The work is
 * proportional to the number of (dim+k)-simplices, whereas the loop over
 * pairs is quadratic in the size of the representatives.
 *
 * @param[in] coho_reps_dim Cohomology representatives in dimension ``dim``.
 * @param[in] tups_dpk      Vertex lists for every (dim+k)-simplex.
 * @param[in] spx2idx_dim   Map from dim-simplex to its relative index.
 * @param[in] n_simplices_dim Number of dim-simplices.
 * @param[in] dim           Dimension of the representatives.
 * @param[in] k             Steenrod square, ``k >= 1``.
 * @return One column per representative (sorted relative indices in dim+k).
 */
inline Matrix populate_steenrod_matrix_single_dim_by_targets(const std::vector<CohoRep>& coho_reps_dim,
                                                             const std::vector<Simplex>& tups_dpk,
                                                             const Spx_to_idx& spx2idx_dim,
                                                             std::size_t n_simplices_dim,
                                                             int dim,
                                                             int k) {
  const Index n_reps = static_cast<Index>(coho_reps_dim.size());
  Matrix result(n_reps);
  if (n_reps == 0 || tups_dpk.empty()) return result;

  // Transpose of the representatives: for every dim-simplex, the sorted list
  // of the representatives that contain it (compressed rows).
  std::vector<std::size_t> row_start(n_simplices_dim + 1, 0);
  for (const CohoRep& rep : coho_reps_dim)
    for (Index rel : rep) ++row_start[rel + 1];
  for (std::size_t i = 0; i < n_simplices_dim; ++i) row_start[i + 1] += row_start[i];
  std::vector<Index> rows(row_start[n_simplices_dim]);
  {
    std::vector<std::size_t> fill(row_start.begin(), row_start.end() - 1);
    for (Index j = 0; j < n_reps; ++j)
      for (Index rel : coho_reps_dim[j]) rows[fill[rel]++] = j;
  }

  const int n = dim + k + 1;
  const Sq_face_pairs table = make_sq_face_pairs(n, k);
  const int n_faces = static_cast<int>(table.faces.size());

  // The targets are cut into consecutive blocks. Each block lists its
  // contributions as (representative, target) entries, targets in increasing
  // order; the blocks are independent, so they can run in parallel.
  struct Entry {
    Index rep;
    Index target;
  };
  const std::size_t n_targets = tups_dpk.size();
  const std::size_t block_size = 4096;
  const std::size_t n_blocks = (n_targets + block_size - 1) / block_size;
  std::vector<std::vector<Entry>> entries(n_blocks);

  auto process_block = [&](std::size_t block) {
    std::vector<Entry>& out = entries[block];
    std::vector<Index> face_idx(n_faces);
    std::vector<Index> hits;
    Simplex face(dim + 1);
    const std::size_t end = std::min(n_targets, (block + 1) * block_size);
    for (std::size_t t = block * block_size; t < end; ++t) {
      const Simplex& u = tups_dpk[t];
      if (static_cast<int>(u.size()) != n) continue;

      // Relative index of every codimension-k face that lies in some
      // representative; -1 for the others.
      int n_used = 0;
      for (int f = 0; f < n_faces; ++f) {
        const std::vector<int>& omitted = table.faces[f];
        int w = 0, o = 0;
        for (int p = 0; p < n; ++p) {
          if (o < k && omitted[o] == p) ++o;
          else face[w++] = u[p];
        }
        const auto it = spx2idx_dim.find(face);
        Index idx = -1;
        if (it != spx2idx_dim.end() && row_start[it->second] != row_start[it->second + 1]) {
          idx = it->second;
          ++n_used;
        }
        face_idx[f] = idx;
      }
      if (n_used < 2) continue;

      // Representatives containing both faces of a contributing pair.
      hits.clear();
      for (const auto& pair : table.pairs) {
        const Index ia = face_idx[pair.first];
        const Index ib = face_idx[pair.second];
        if (ia < 0 || ib < 0) continue;
        std::set_intersection(rows.begin() + row_start[ia], rows.begin() + row_start[ia + 1],
                              rows.begin() + row_start[ib], rows.begin() + row_start[ib + 1],
                              std::back_inserter(hits));
      }

      // Reduce mod 2: keep representatives hit an odd number of times.
      std::sort(hits.begin(), hits.end());
      const std::size_t n_hits = hits.size();
      for (std::size_t p = 0; p < n_hits;) {
        std::size_t q = p + 1;
        while (q < n_hits && hits[q] == hits[p]) ++q;
        if ((q - p) & 1) out.push_back({hits[p], static_cast<Index>(t)});
        p = q;
      }
    }
  };

#ifdef STEENRODER_USE_TBB
  tbb::parallel_for(tbb::blocked_range<std::size_t>(0, n_blocks), [&](const tbb::blocked_range<std::size_t>& r) {
    for (std::size_t block = r.begin(); block != r.end(); ++block) process_block(block);
  });
#else
  for (std::size_t block = 0; block < n_blocks; ++block) process_block(block);
#endif

  // Blocks in order give every column its targets in increasing order.
  for (std::vector<Entry>& block_entries : entries) {
    for (const Entry& e : block_entries) result[e.rep].push_back(e.target);
    std::vector<Entry>().swap(block_entries);
  }
  return result;
}

/** \brief Whether the loop over targets is expected to be cheaper than the
 * loop over pairs, for one dimension.
 * \ingroup steenrod_persistence
 *
 * The loop over pairs forms every pair of simplices of every representative;
 * the loop over targets looks up every codimension-``k`` face of every
 * (dim+k)-simplex. The two counts are compared. The loop over targets is
 * not used when its table of face pairs would be large (high ``k`` in high
 * dimension).
 */
inline bool sq_loop_over_targets_is_cheaper(const std::vector<CohoRep>& coho_reps_dim,
                                            std::size_t n_targets,
                                            int dim,
                                            int k) {
  // Number of codimension-k faces of a (dim+k)-simplex, capped.
  const double max_faces = 512.0;
  double n_faces = 1.0;
  for (int i = 1; i <= k; ++i) {
    n_faces = n_faces * static_cast<double>(dim + i + 1) / static_cast<double>(i);
    if (n_faces > max_faces) return false;
  }
  double n_pairs = 0.0;
  for (const CohoRep& rep : coho_reps_dim) {
    const double size = static_cast<double>(rep.size());
    n_pairs += 0.5 * size * (size - 1.0);
  }
  return n_pairs > n_faces * static_cast<double>(n_targets);
}

/** \brief Compute the Sq^k Steenrod matrices across all dimensions.
 * \ingroup steenrod_persistence
 *
 * The result has one entry per dimension of ``coho_reps``. When ``k``
 * exceeds the top dimension every entry is empty: Sq^k then vanishes for
 * degree reasons, and nothing of size ``k`` is allocated.
 *
 * ``loop`` selects how the contributing pairs of simplices are enumerated
 * (see \ref Sq_loop); the result does not depend on it.
 */
inline Steenrod_matrix compute_steenrod_matrix(int k,
                                               const std::vector<std::vector<CohoRep>>& coho_reps,
                                               const Filtration_by_dim& filtration_by_dim,
                                               const std::vector<Spx_to_idx>& spx2idx,
                                               int n_jobs = -1,
                                               Sq_loop loop = Sq_loop::automatic) {
  const int n_dims = static_cast<int>(coho_reps.size());
  // Empty padding in degrees below k (in every degree when k > top dimension).
  Steenrod_matrix st_matrix(std::min(k, n_dims));

  for (int dim = 0; dim < n_dims - k; ++dim) {
    const int dim_plus_k = dim + k;
    const int length = dim_plus_k + 1;
    const std::vector<Simplex>& tups_dpk = filtration_by_dim[dim_plus_k].tups;
    const bool by_targets =
        loop == Sq_loop::targets ||
        (loop == Sq_loop::automatic && sq_loop_over_targets_is_cheaper(coho_reps[dim], tups_dpk.size(), dim, k));
    if (by_targets) {
      st_matrix.push_back(populate_steenrod_matrix_single_dim_by_targets(coho_reps[dim],
                                                                         tups_dpk,
                                                                         spx2idx[dim],
                                                                         filtration_by_dim[dim].tups.size(),
                                                                         dim,
                                                                         k));
    } else {
      st_matrix.push_back(populate_steenrod_matrix_single_dim(coho_reps[dim],
                                                              filtration_by_dim[dim].tups,
                                                              spx2idx[dim_plus_k],
                                                              length,
                                                              n_jobs));
    }
  }

  return st_matrix;
}

}  // namespace steenroder

#endif  // STEENROD_SQ_H_
