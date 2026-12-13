// bench_rips.cpp — Benchmark the algebraic pipeline on a pre-built Rips filtration.
//
// Reads the binary file produced by python/dump_rips.py, reconstructs the
// Filtration_by_dim, then times each stage of the Steenrod barcode pipeline.
//
// Usage:
//   ./benchmarks/bench_rips  [path/to/cyclooctane_klein_rips.bin]  [n_jobs]  [maxdim]
//
// maxdim (optional, -1 = full): cap the filtration at this cohomological
// degree before running the pipeline. Exercises the Phase 4 maxdim path.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <steenroder/Steenrod_types.h>
#include <steenroder/Steenrod_reduction.h>
#include <steenroder/Steenrod_cocycles.h>
#include <steenroder/Steenrod_sq.h>
#include <steenroder/Steenrod_barcode_impl.h>

using namespace steenroder;
using Clock = std::chrono::high_resolution_clock;

static double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ── Binary file reader ────────────────────────────────────────────────────────
// Format written by dump_rips.py (little-endian):
//   [n_simplices : uint32]
//   per simplex (16 bytes):
//     [n_verts   : uint32]
//     [v0 v1 v2 v3 : uint16 each]  (0xFFFF = unused)
//     [filt_val  : float32]

struct RipsFile {
    Filtration_by_dim          fbd;
    std::vector<double>      filtration_values; // one per absolute simplex index
};

static RipsFile load_rips(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("Cannot open: " + path);

    uint32_t n_total = 0;
    if (std::fread(&n_total, 4, 1, f) != 1)
        throw std::runtime_error("Bad header");

    std::cout << "  reading " << n_total << " simplices from " << path << "\n";

    // We don't know maxdim upfront; use a generous initial size.
    Filtration_by_dim fbd(5);
    std::vector<double> fv_all;
    fv_all.reserve(n_total);

    const uint16_t SENTINEL = 0xFFFF;

    // Per-simplex record buffer: uint32 + 4×uint16 + float32 = 16 bytes
    struct Record {
        uint32_t n_verts;
        uint16_t v[4];
        float    filt_val;
    } rec;
    static_assert(sizeof(rec) == 16, "Record must be 16 bytes");

    Index abs_idx = 0;
    for (uint32_t i = 0; i < n_total; ++i) {
        if (std::fread(&rec, 16, 1, f) != 1)
            throw std::runtime_error("Truncated file at simplex " + std::to_string(i));

        const int dim = static_cast<int>(rec.n_verts) - 1;
        if (dim >= static_cast<int>(fbd.size()))
            fbd.resize(dim + 1);

        Simplex spx;
        spx.reserve(rec.n_verts);
        for (uint32_t k = 0; k < rec.n_verts; ++k)
            spx.push_back(static_cast<Index>(rec.v[k]));

        fbd[dim].idxs.push_back(abs_idx);
        fbd[dim].tups.push_back(std::move(spx));
        fv_all.push_back(static_cast<double>(rec.filt_val));
        ++abs_idx;
    }
    std::fclose(f);

    // Trim trailing empty dims.
    while (!fbd.empty() && fbd.back().idxs.empty())
        fbd.pop_back();

    RipsFile out;
    out.fbd               = std::move(fbd);
    out.filtration_values = std::move(fv_all);
    return out;
}

// ── main ──────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    const std::string path      = (argc > 1) ? argv[1] : "cyclooctane_klein_rips.bin";
    const int         n_jobs    = (argc > 2) ? std::atoi(argv[2]) : 1;
    const int         maxdim_arg = (argc > 3) ? std::atoi(argv[3]) : -1;
    const int         k         = 1;

    std::cout << "steenroder C++ — cyclo-octane Rips benchmark\n";
    std::cout << "  k=" << k << "  n_jobs=" << n_jobs
              << "  maxdim_arg=" << maxdim_arg << "\n";
    std::cout << std::string(50, '-') << "\n";

    // ── Load ──────────────────────────────────────────────────────────────────
    auto t0  = Clock::now();
    auto rif = load_rips(path);
    double t_load = elapsed_ms(t0);

    // Optional maxdim truncation — exercises the Phase 4 pipeline cap.
    if (maxdim_arg >= 0 && maxdim_arg + 1 < (int)rif.fbd.size()) {
        rif.fbd.resize(maxdim_arg + 1);
        // filtration_values is indexed by absolute index; trim to the simplices
        // we keep so subsequent stages only index into valid entries.
        Index max_kept = -1;
        for (auto& d : rif.fbd)
            for (Index i : d.idxs)
                if (i > max_kept) max_kept = i;
        if ((int)rif.filtration_values.size() > max_kept + 1)
            rif.filtration_values.resize(max_kept + 1);
    }

    int n_simplices = 0;
    for (auto& d : rif.fbd) n_simplices += (int)d.idxs.size();
    int maxdim = (int)rif.fbd.size() - 1;

    std::cout << std::fixed << std::setprecision(1);
    std::cout << "  load            : " << t_load      << " ms\n";
    std::cout << "  simplices       : " << n_simplices << "\n";
    std::cout << "  maxdim          : " << maxdim      << "\n";
    for (int d = 0; d <= maxdim; ++d)
        std::cout << "    dim " << d << "         : " << rif.fbd[d].idxs.size() << "\n";

    std::cout << std::string(50, '-') << "\n";

    // ── Reduction ─────────────────────────────────────────────────────────────
    t0         = Clock::now();
    auto rt    = compute_reduced_triangular(rif.fbd);
    double t_red = elapsed_ms(t0);
    std::cout << "  reduction       : " << t_red << " ms\n";

    // ── Barcode + coho reps ───────────────────────────────────────────────────
    t0         = Clock::now();
    auto br    = compute_barcode_and_coho_reps(rt, &rif.filtration_values);
    double t_bar = elapsed_ms(t0);
    std::cout << "  barcode         : " << t_bar << " ms\n";

    int total_bars = 0;
    for (auto& bc : br.barcode) total_bars += (int)bc.size();
    std::cout << "    total bars    : " << total_bars << "\n";
    for (int d = 0; d <= maxdim; ++d)
        std::cout << "    dim " << d << "         : " << br.barcode[d].size() << " bars\n";

    // ── Steenrod matrix ───────────────────────────────────────────────────────
    t0         = Clock::now();
    auto spx2idx = rt.spx2idx;
    auto st    = compute_steenrod_matrix(k, br.coho_reps, rif.fbd, spx2idx, n_jobs);
    double t_stm = elapsed_ms(t0);
    std::cout << "  steenrod_matrix : " << t_stm << " ms\n";

    // ── Steenrod barcode ──────────────────────────────────────────────────────
    t0         = Clock::now();
    auto sb    = compute_steenrod_barcode(k, st, rt, br, &rif.filtration_values, n_jobs);
    double t_stb = elapsed_ms(t0);
    std::cout << "  steenrod_barcode: " << t_stb << " ms\n";

    double t_total = t_red + t_bar + t_stm + t_stb;
    std::cout << std::string(50, '-') << "\n";
    std::cout << "  TOTAL (excl load): " << t_total << " ms\n";

    // ── Results ───────────────────────────────────────────────────────────────
    std::cout << "\n  Steenrod barcode (Sq^" << k << ", non-empty dims):\n";
    bool any = false;
    for (int d = 0; d < (int)sb.size(); ++d) {
        if (!sb[d].empty()) {
            any = true;
            std::cout << "    dim " << d << " (" << sb[d].size() << " bars)\n";
        }
    }
    if (!any) std::cout << "    (all empty)\n";

    return 0;
}
