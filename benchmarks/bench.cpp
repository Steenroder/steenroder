// bench.cpp — Full pipeline benchmark for RP2, RP3, RP4, CP2
//
// Measures wall-clock time for each stage and the total pipeline.
// Uses a deterministic filtration: sorted by (dim, lex) — no random shuffle.
// The matching Python script (bench.py) uses the same ordering for a fair
// apples-to-apples timing comparison.

#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "steenroder/preprocessing.hpp"
#include <steenroder/Steenrod_reduction.h>
#include <steenroder/Steenrod_cocycles.h>
#include <steenroder/Steenrod_sq.h>
#include <steenroder/Steenrod_barcode_impl.h>

using namespace steenroder;
using namespace steenroder;
using Clock = std::chrono::high_resolution_clock;

static double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ── Dataset definitions ───────────────────────────────────────────────────────

static std::vector<Simplex> top_rp2() {
    return {
        {1,2,4},{2,3,4},{1,3,5},{2,3,5},{1,4,5},
        {1,2,6},{1,3,6},{3,4,6},{2,5,6},{4,5,6}
    };
}

static std::vector<Simplex> top_rp3() {
    return {
        {1,2,3,4},{1,2,3,5},{1,3,4,5},{1,2,4,6},{1,2,5,6},
        {1,4,5,6},{2,3,4,7},{2,3,5,8},{2,3,7,8},{2,4,6,9},
        {2,4,7,9},{2,5,6,10},{2,5,8,10},{2,6,9,10},{2,7,8,11},
        {2,7,9,11},{2,8,10,11},{2,9,10,11},{3,4,5,12},{3,4,7,12},
        {3,5,8,12},{9,10,11,12},{3,7,8,13},{6,9,10,13},{3,7,12,13},
        {3,8,12,13},{8,9,12,13},{7,10,12,13},{9,10,12,13},{4,5,6,14},
        {4,6,9,14},{5,6,10,14},{7,8,11,14},{4,5,12,14},{7,8,13,14},
        {6,9,13,14},{8,9,13,14},{6,10,13,14},{7,10,13,14},{4,7,9,15},
        {8,10,11,15},{4,7,12,15},{7,10,12,15},{10,11,12,15},{4,9,14,15},
        {8,9,14,15},{8,11,14,15},{4,12,14,15},{11,12,14,15},{5,8,10,16},
        {7,9,11,16},{5,8,12,16},{8,9,12,16},{9,11,12,16},{5,10,14,16},
        {7,10,14,16},{7,11,14,16},{5,12,14,16},{11,12,14,16},{7,9,15,16},
        {8,9,15,16},{7,10,15,16},{8,10,15,16}
    };
}

static std::vector<Simplex> top_rp4() {
    return {
        {1,2,4,5,11},{3,4,6,7,11},{1,3,8,9,11},{2,6,8,10,11},{5,7,9,10,11},
        {4,5,7,8,12},{2,4,6,9,12},{1,3,8,9,12},{2,3,5,10,12},{1,6,7,10,12},
        {2,4,5,11,12},{2,4,6,11,12},{4,5,7,11,12},{4,6,7,11,12},{2,5,10,11,12},
        {2,6,10,11,12},{5,7,10,11,12},{6,7,10,11,12},{3,5,6,8,13},{1,2,7,8,13},
        {2,4,6,9,13},{1,3,4,10,13},{5,7,9,10,13},{1,2,4,11,13},{1,3,4,11,13},
        {2,4,6,11,13},{3,4,6,11,13},{1,2,8,11,13},{1,3,8,11,13},{2,6,8,11,13},
        {3,6,8,11,13},{1,3,8,12,13},{3,5,8,12,13},{1,7,8,12,13},{5,7,8,12,13},
        {1,3,10,12,13},{3,5,10,12,13},{1,7,10,12,13},{5,7,10,12,13},{1,2,4,5,14},
        {3,5,6,8,14},{2,3,7,9,14},{1,6,7,10,14},{4,8,9,10,14},{3,6,7,11,14},
        {3,6,8,11,14},{3,7,9,11,14},{3,8,9,11,14},{6,7,10,11,14},{6,8,10,11,14},
        {7,9,10,11,14},{8,9,10,11,14},{2,3,5,12,14},{2,4,5,12,14},{3,5,8,12,14},
        {4,5,8,12,14},{2,3,9,12,14},{2,4,9,12,14},{3,8,9,12,14},{4,8,9,12,14},
        {1,2,4,13,14},{1,2,7,13,14},{2,4,9,13,14},{2,7,9,13,14},{1,4,10,13,14},
        {1,7,10,13,14},{4,9,10,13,14},{7,9,10,13,14},{3,4,6,7,15},{1,2,7,8,15},
        {1,5,6,9,15},{2,3,5,10,15},{4,8,9,10,15},{1,2,5,11,15},{1,2,8,11,15},
        {1,5,9,11,15},{1,8,9,11,15},{2,5,10,11,15},{2,8,10,11,15},{5,9,10,11,15},
        {8,9,10,11,15},{1,6,7,12,15},{4,6,7,12,15},{1,7,8,12,15},{4,7,8,12,15},
        {1,6,9,12,15},{4,6,9,12,15},{1,8,9,12,15},{4,8,9,12,15},{3,4,6,13,15},
        {3,5,6,13,15},{4,6,9,13,15},{5,6,9,13,15},{3,4,10,13,15},{3,5,10,13,15},
        {4,9,10,13,15},{5,9,10,13,15},{1,2,5,14,15},{2,3,5,14,15},{1,5,6,14,15},
        {3,5,6,14,15},{1,2,7,14,15},{2,3,7,14,15},{1,6,7,14,15},{3,6,7,14,15},
        {4,5,7,8,16},{1,5,6,9,16},{2,3,7,9,16},{1,3,4,10,16},{2,6,8,10,16},
        {1,3,4,11,16},{1,4,5,11,16},{3,4,7,11,16},{4,5,7,11,16},{1,3,9,11,16},
        {1,5,9,11,16},{3,7,9,11,16},{5,7,9,11,16},{1,3,9,12,16},{2,3,9,12,16},
        {1,6,9,12,16},{2,6,9,12,16},{1,3,10,12,16},{2,3,10,12,16},{1,6,10,12,16},
        {2,6,10,12,16},{2,6,8,13,16},{5,6,8,13,16},{2,7,8,13,16},{5,7,8,13,16},
        {2,6,9,13,16},{5,6,9,13,16},{2,7,9,13,16},{5,7,9,13,16},{1,4,5,14,16},
        {1,5,6,14,16},{4,5,8,14,16},{5,6,8,14,16},{1,4,10,14,16},{1,6,10,14,16},
        {4,8,10,14,16},{6,8,10,14,16},{2,3,7,15,16},{3,4,7,15,16},{2,7,8,15,16},
        {4,7,8,15,16},{2,3,10,15,16},{3,4,10,15,16},{2,8,10,15,16},{4,8,10,15,16}
    };
}

static std::vector<Simplex> top_cp2() {
    // CP2 top simplices from examples.py; unsorted tuples — sort each in-place.
    std::vector<Simplex> raw = {
        {1,2,4,5,6},{2,3,5,6,4},{3,1,6,4,5},
        {1,2,4,5,9},{2,3,5,6,7},{3,1,6,4,8},
        {2,3,6,4,9},{3,1,4,5,7},{1,2,5,6,8},
        {3,1,5,6,9},{1,2,6,4,7},{2,3,4,5,8},
        {4,5,7,8,9},{5,6,8,9,7},{6,4,9,7,8},
        {4,5,7,8,3},{5,6,8,9,1},{6,4,9,7,2},
        {5,6,9,7,3},{6,4,7,8,1},{4,5,8,9,2},
        {6,4,8,9,3},{4,5,9,7,1},{5,6,7,8,2},
        {7,8,1,2,3},{8,9,2,3,1},{9,7,3,1,2},
        {7,8,1,2,6},{8,9,2,3,4},{9,7,3,1,5},
        {8,9,3,1,6},{9,7,1,2,4},{7,8,2,3,5},
        {9,7,2,3,6},{7,8,3,1,4},{8,9,1,2,5}
    };
    for (Simplex& s : raw) std::sort(s.begin(), s.end());
    return raw;
}

// ── Benchmark one dataset ─────────────────────────────────────────────────────

struct BenchResult {
    int    n_simplices;
    int    maxdim;
    double t_preprocessing_ms;
    double t_reduction_ms;
    double t_barcode_ms;
    double t_steenrod_matrix_ms;
    double t_steenrod_barcode_ms;
    double t_total_ms;
    // Summary of non-empty Steenrod barcode entries
    int    n_steenrod_bars;
};

static BenchResult bench_one(const std::string& name,
                             const std::vector<Simplex>& top,
                             int k,
                             int n_jobs = 1)
{
    BenchResult res{};
    const auto t_start = Clock::now();

    // ── Preprocessing ─────────────────────────────────────────────────────────
    auto t0 = Clock::now();
    auto fbd = make_filtration_from_top(top);
    res.t_preprocessing_ms = elapsed_ms(t0);

    res.maxdim = static_cast<int>(fbd.size()) - 1;
    for (const auto& d : fbd) res.n_simplices += static_cast<int>(d.idxs.size());

    // ── Reduction ─────────────────────────────────────────────────────────────
    t0 = Clock::now();
    auto rt = compute_reduced_triangular(fbd);
    res.t_reduction_ms = elapsed_ms(t0);

    // ── Barcode + coho reps ───────────────────────────────────────────────────
    t0 = Clock::now();
    auto br = compute_barcode_and_coho_reps(rt);
    res.t_barcode_ms = elapsed_ms(t0);

    // ── Steenrod matrix ───────────────────────────────────────────────────────
    t0 = Clock::now();
    auto spx2idx = rt.spx2idx;
    auto st = compute_steenrod_matrix(k, br.coho_reps, fbd, spx2idx, n_jobs);
    res.t_steenrod_matrix_ms = elapsed_ms(t0);

    // ── Steenrod barcode ──────────────────────────────────────────────────────
    t0 = Clock::now();
    auto sb = compute_steenrod_barcode(k, st, rt, br, nullptr, n_jobs);
    res.t_steenrod_barcode_ms = elapsed_ms(t0);

    res.t_total_ms = elapsed_ms(t_start);

    for (const auto& bars : sb) res.n_steenrod_bars += static_cast<int>(bars.size());

    // ── Print ─────────────────────────────────────────────────────────────────
    std::cout << "\n── " << name << " (Sq^" << k
              << ", " << res.n_simplices << " simplices, maxdim=" << res.maxdim
              << ", n_jobs=" << n_jobs << ") ──\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  preprocessing   : " << res.t_preprocessing_ms   << " ms\n";
    std::cout << "  reduction       : " << res.t_reduction_ms        << " ms\n";
    std::cout << "  barcode         : " << res.t_barcode_ms          << " ms\n";
    std::cout << "  steenrod_matrix : " << res.t_steenrod_matrix_ms  << " ms\n";
    std::cout << "  steenrod_barcode: " << res.t_steenrod_barcode_ms << " ms\n";
    std::cout << "  TOTAL           : " << res.t_total_ms            << " ms\n";

    // Print non-empty Steenrod barcode dimensions
    std::cout << "  Steenrod barcode:\n";
    bool any = false;
    for (int d = 0; d < (int)sb.size(); ++d) {
        if (!sb[d].empty()) {
            any = true;
            std::cout << "    dim " << d << ": ";
            for (const auto& bar : sb[d])
                std::cout << "[" << bar[0] << "," << bar[1] << "] ";
            std::cout << "\n";
        }
    }
    if (!any) std::cout << "    (all empty)\n";

    return res;
}

// ── main ──────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    int n_jobs = 1;
    if (argc > 1) n_jobs = std::atoi(argv[1]);

    std::cout << "steenroder C++ benchmark  (n_jobs=" << n_jobs << ")\n";
    std::cout << "================================================\n";

    bench_one("RP2", top_rp2(), 1, n_jobs);
    bench_one("RP3", top_rp3(), 1, n_jobs);
    bench_one("RP4", top_rp4(), 1, n_jobs);
    bench_one("CP2", top_cp2(), 1, n_jobs);

    return 0;
}
