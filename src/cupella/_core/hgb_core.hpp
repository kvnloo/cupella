#pragma once
// Standalone C++20 Histogram Gradient Boosted Decision Tree (HistGBDT) for CUPELLA.
// Direct float32 indexed binning (zero float64 copy, zero dense gather copy),
// level-wise L1-resident 2-bank OpenMP histogramming with parent-child subtraction,
// exact 1t == Nt bit-for-bit determinism, and direct flat-array export for score_hgb_trees_indexed.

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
#ifdef __FAST_MATH__
#error "hgb_core.hpp requires ordered IEEE-754 arithmetic (no -ffast-math)"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && !defined(__SANITIZE_ADDRESS__)
#define CUPELLA_HGB_CLONES __attribute__((target_clones("default", "avx2"), noinline))
#else
#define CUPELLA_HGB_CLONES
#endif

namespace cupella {

struct HgbModel {
    std::vector<int32_t> tree_off;
    std::vector<int32_t> feat_idx;
    std::vector<double> thresh;
    std::vector<double> value;
    std::vector<int32_t> left;
    std::vector<int32_t> right;
    std::vector<uint8_t> is_leaf;
    std::vector<uint8_t> miss_left;
    double baseline = 0.0;
    int32_t n_trees = 0;
};

namespace hgb_detail {

using byte = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr int kMaxBins = 256;
constexpr int kMaxDepthHard = 6;
constexpr int kMaxLeavesHard = 63;
constexpr int kMaxNodesHard = 2 * kMaxLeavesHard - 1;
constexpr double kHessExtra = 1e-15;
constexpr double kMinHess = 1e-3;

static_assert(sizeof(double) == 8 && sizeof(float) == 4 && sizeof(std::size_t) == 8);
static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559);

inline u64 splitmix64_hgb(u64& x) noexcept {
    u64 z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

struct Bin {
    double g = 0.0;
    double h = 0.0;
    u32 n = 0;
    inline void add(float a, float b) noexcept { g += static_cast<double>(a); h += static_cast<double>(b); ++n; }
    inline void add(const Bin& o) noexcept { g += o.g; h += o.h; n += o.n; }
    inline void remove(const Bin& o) noexcept { g -= o.g; h -= o.h; n -= o.n; }
};

struct alignas(16) Duo { double g, h; };
struct alignas(64) Sums { Duo bank[2][kMaxBins]; };
struct alignas(64) Occupied { u32 bank[2][kMaxBins]; };
struct alignas(64) Marks { u32 count[kMaxBins]; };
struct Gradient { float g, h; };

template <bool First>
inline double sum128(const Bin* b) noexcept {
    auto v = [&](int i) noexcept { return First ? b[i].g : b[i].h; };
    double a[8];
    for (int j = 0; j < 8; ++j) a[j] = v(j);
    for (int k = 8; k < 128; k += 8) for (int j = 0; j < 8; ++j) a[j] += v(k + j);
    return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}
template <bool First>
inline double sum256(const Bin* b) noexcept {
    return sum128<First>(b) + sum128<First>(b + 128);
}

struct Split {
    double gain = -1.0;
    double g = 0.0;
    double h = 0.0;
    int col = -1;
    int bin = -1;
    int left = 0;
    uint8_t miss_left = 0;
};

struct Node {
    int pos = 0;
    int n = 0;
    int depth = 0;
    int table = 0;
    int child = -1;
    double g = 0.0;
    double h = 0.0;
    double value = 0.0;
    Split split;
};

inline double leaf_val(double g, double h, double l2) noexcept {
    return -g / ((h + l2) + kHessExtra);
}

inline double fast_exp_neg(double x) noexcept {
    if (x < -708.0) return 0.0;
    constexpr double INV_LN2 = 1.44269504088896340736;
    constexpr double LN2_HI  = 0.693147180559945309417232121458176568;
    constexpr double LN2_LO  = 2.31904681384629955841777101222481e-17;
    const double kd = std::rint(x * INV_LN2);
    const int64_t k = static_cast<int64_t>(kd);
    const double r = (x - kd * LN2_HI) - kd * LN2_LO;
    const double p = 1.0 + r * (1.0 + r * (0.5 + r * (1.66666666666666657e-1 + r * (4.16666666666666644e-2
                   + r * (8.33333333333333322e-3 + r * (1.38888888888888894e-3 + r * (1.98412698412698413e-4
                   + r * (2.48015873015873016e-5 + r * 2.75573192239858925e-6))))))));
    const u64 bits = static_cast<u64>(k + 1023) << 52;
    double scale;
    std::memcpy(&scale, &bits, sizeof(double));
    return p * scale;
}

inline bool logistic_deriv(float y, double raw, float& g_out, float& h_out) noexcept {
    if (!std::isfinite(raw)) return false;
    const double e = fast_exp_neg(-std::abs(raw));
    const double inv = 1.0 / (1.0 + e);
    const double p = (raw >= 0.0) ? inv : (e * inv);
    const double g = p - static_cast<double>(y);
    double h = p * (1.0 - p);
    if (h < 1e-16) h = 1e-16;
    g_out = static_cast<float>(g);
    h_out = static_cast<float>(h);
    return std::isfinite(g_out) && std::isfinite(h_out);
}

inline Split best_split_col(
    const Bin* b, int col, int n_bins, uint8_t has_nan,
    const Node& u, int min_leaf, double l2
) noexcept {
    const double now = u.g * u.value;
    Split top;
    // Direction 0: missing (bin 255) goes RIGHT (scan k = 0 .. n_bins - 2)
    {
        double gl = 0.0, hl = 0.0;
        int nl = 0;
        for (int k = 0; k < n_bins - 1; ++k) {
            nl += static_cast<int>(b[k].n);
            gl += b[k].g;
            hl += b[k].h;
            if (nl < min_leaf) continue;
            if (u.n - nl < min_leaf) break;
            if (hl < kMinHess) continue;
            const double hr = u.h - hl;
            if (hr < kMinHess) break;
            const double gr = u.g - gl;
            const double gain = (now - gl * leaf_val(gl, hl, l2)) - gr * leaf_val(gr, hr, l2);
            if (gain > top.gain && gain > 0.0) {
                top = Split{gain, gl, hl, col, k, nl, 0};
            }
        }
    }
    // Direction 1: if NaN exists in column (bin 255), also try sending missing LEFT
    if (has_nan && b[255].n > 0) {
        double gl = b[255].g, hl = b[255].h;
        int nl = static_cast<int>(b[255].n);
        for (int k = 0; k < n_bins - 1; ++k) {
            nl += static_cast<int>(b[k].n);
            gl += b[k].g;
            hl += b[k].h;
            if (nl < min_leaf) continue;
            if (u.n - nl < min_leaf) break;
            if (hl < kMinHess) continue;
            const double hr = u.h - hl;
            if (hr < kMinHess) break;
            const double gr = u.g - gl;
            const double gain = (now - gl * leaf_val(gl, hl, l2)) - gr * leaf_val(gr, hr, l2);
            if (gain > top.gain && gain > 0.0) {
                top = Split{gain, gl, hl, col, k, nl, 1};
            }
        }
    }
    return top;
}

inline int lower_bound_of(int n, int team, int t) noexcept {
    return static_cast<int>(u64(n / team) * u64(t) + u64(std::min(n % team, t)));
}

inline void sync_team() noexcept {
#ifdef _OPENMP
#pragma omp barrier
#endif
}

// Sorts floating-point numbers by their bits, eleven at a time.
inline void sort_floats(std::vector<float>& v) {
    constexpr int kBits = 11;
    constexpr u32 kSize = 1U << kBits;
    const size_t n = v.size();
    std::vector<u32> a(n), b(n);
    std::array<std::array<u32, kSize>, 3> count{};
    for (size_t i = 0; i < n; ++i) {
        const u32 x = std::bit_cast<u32>(v[i]), key = x ^ ((x >> 31) != 0 ? 0xFFFFFFFFU : 0x80000000U);
        a[i] = key;
        for (int p = 0; p < 3; ++p) ++count[static_cast<size_t>(p)][(key >> (p * kBits)) & (kSize - 1)];
    }
    for (int p = 0; p < 3; ++p) {
        u32 at = 0;
        for (u32& c : count[static_cast<size_t>(p)]) { const u32 m = c; c = at; at += m; }
        for (const u32 key : a) b[count[static_cast<size_t>(p)][(key >> (p * kBits)) & (kSize - 1)]++] = key;
        a.swap(b);
    }
    for (size_t i = 0; i < n; ++i) v[i] = std::bit_cast<float>(a[i] ^ ((a[i] >> 31) != 0 ? 0x80000000U : 0xFFFFFFFFU));
}

struct BinnedData {
    int n = 0;
    int d = 0;
    std::vector<byte> x_col;          // [d * n] column-major uint8
    std::vector<u32> n_bins;          // [d] number of finite bins in [1..255]
    std::vector<uint8_t> has_nan;     // [d] 1 if column has any non-finite value mapped to bin 255
    std::vector<double> thresholds;   // [d * kMaxBins] strictly ascending thresholds[col*256 + 0..n_bins-2]
};

inline float fetch_cell(
    const float* X_base, int64_t d_base,
    const float* X_dyn, int64_t d_dyn,
    int32_t row_idx, int32_t raw_col
) noexcept {
    if (raw_col < d_base) return X_base[static_cast<size_t>(row_idx) * static_cast<size_t>(d_base) + static_cast<size_t>(raw_col)];
    return X_dyn[static_cast<size_t>(row_idx) * static_cast<size_t>(d_dyn) + static_cast<size_t>(raw_col - d_base)];
}

// Direct float32 -> column-major uint8 quantile binning (zero float64 copy, zero dense gather copy, 1t == Nt exact!)
inline BinnedData bin_indexed_f32(
    const float* X_base, int64_t d_base,
    const float* X_dyn, int64_t d_dyn,
    const int32_t* idx, int32_t n_fit,
    const int32_t* col_map, int32_t d_use,
    u64 seed, int n_threads
) {
    BinnedData bd;
    bd.n = n_fit;
    bd.d = d_use;
    bd.x_col.resize(static_cast<size_t>(d_use) * static_cast<size_t>(n_fit));
    bd.n_bins.assign(static_cast<size_t>(d_use), 1U);
    bd.has_nan.assign(static_cast<size_t>(d_use), 0);
    bd.thresholds.assign(static_cast<size_t>(d_use) * kMaxBins, 0.0);

    // Deterministic sample indices (up to 200,000 rows, identical across thread counts!)
    constexpr int32_t kSubCap = 200000;
    std::vector<int32_t> samp_rows;
    if (n_fit <= kSubCap) {
        samp_rows.resize(static_cast<size_t>(n_fit));
        for (int32_t i = 0; i < n_fit; ++i) samp_rows[static_cast<size_t>(i)] = idx[i];
    } else {
        samp_rows.resize(static_cast<size_t>(kSubCap));
        // Deterministic reservoir-free stratified selection seeded by `seed`
        u64 st = seed ^ 0xD1B54A32D192ED03ULL;
        const double step = static_cast<double>(n_fit) / static_cast<double>(kSubCap);
        for (int32_t i = 0; i < kSubCap; ++i) {
            int32_t lo = static_cast<int32_t>(i * step);
            int32_t hi = std::min(n_fit, static_cast<int32_t>((i + 1) * step));
            int32_t span = std::max<int32_t>(1, hi - lo);
            int32_t pick = lo + static_cast<int32_t>(splitmix64_hgb(st) % static_cast<u64>(span));
            samp_rows[static_cast<size_t>(i)] = idx[pick];
        }
    }

    [[maybe_unused]] const int nt = std::max(1, n_threads);
    const size_t n_samp = samp_rows.size();
    // Phase 1a: Row-sequential tiled transpose of the <=200k sample rows into float32 column buffers
    // (eliminates strided 432-byte L1/L2 cache misses on X_base while keeping exact float ordering!).
    std::vector<float> samp_cols(static_cast<size_t>(d_use) * n_samp);
    constexpr size_t kTileR = 64;
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(static)
#endif
    for (int64_t t0 = 0; t0 < static_cast<int64_t>(n_samp); t0 += static_cast<int64_t>(kTileR)) {
        const size_t r_lo = static_cast<size_t>(t0);
        const size_t r_hi = std::min(n_samp, r_lo + kTileR);
        const size_t nr = r_hi - r_lo;
        for (size_t k = 0; k < nr; ++k) {
            const int32_t row = samp_rows[r_lo + k];
            const float* xb_r = X_base + static_cast<int64_t>(row) * d_base;
            const float* xd_r = (d_dyn > 0) ? (X_dyn + static_cast<int64_t>(row) * d_dyn) : nullptr;
            for (int32_t c = 0; c < d_use; ++c) {
                const int32_t rc = col_map[c];
                samp_cols[static_cast<size_t>(c) * n_samp + r_lo + k] = (rc < d_base) ? xb_r[rc] : xd_r[rc - d_base];
            }
        }
    }

    // Phase 1b: Column-parallel quantile thresholds (padded with +inf to 256 for branchless CMOV lookup)
    std::vector<double> th_pad(static_cast<size_t>(d_use) * 256, std::numeric_limits<double>::infinity());
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
#endif
    for (int32_t c = 0; c < d_use; ++c) {
        const float* sc_c = samp_cols.data() + static_cast<size_t>(c) * n_samp;
        std::vector<float> vals;
        vals.reserve(n_samp);
        for (size_t i = 0; i < n_samp; ++i) {
            float v = sc_c[i];
            if (std::isfinite(v)) vals.push_back(v);
        }
        double* th = bd.thresholds.data() + static_cast<size_t>(c) * kMaxBins;
        double* tp = th_pad.data() + static_cast<size_t>(c) * 256;
        int n_th = 0;
        if (vals.size() >= 2) {
            sort_floats(vals);
            std::vector<double> uniq;
            uniq.reserve(257);
            uniq.push_back(static_cast<double>(vals[0]));
            for (size_t i = 1; i < vals.size(); ++i) {
                double dv = static_cast<double>(vals[i]);
                if (dv > uniq.back()) {
                    uniq.push_back(dv);
                    if (uniq.size() > 255) break;
                }
            }
            if (uniq.size() <= 255) {
                for (size_t k = 0; k + 1 < uniq.size(); ++k) {
                    double mid = 0.5 * (uniq[k] + uniq[k + 1]);
                    if (std::isfinite(mid) && (n_th == 0 || mid > th[n_th - 1])) th[n_th++] = mid;
                }
            } else {
                const size_t nv = vals.size();
                for (int k = 1; k <= 254; ++k) {
                    double pos = (static_cast<double>(k) * static_cast<double>(nv - 1)) / 255.0;
                    size_t i0 = static_cast<size_t>(pos);
                    size_t i1 = std::min(nv - 1, i0 + 1);
                    double mid = 0.5 * (static_cast<double>(vals[i0]) + static_cast<double>(vals[i1]));
                    if (std::isfinite(mid) && (n_th == 0 || mid > th[n_th - 1])) th[n_th++] = mid;
                }
            }
        }
        bd.n_bins[static_cast<size_t>(c)] = static_cast<u32>(n_th + 1);
        for (int k = 0; k < n_th; ++k) tp[k] = th[k];
    }
    samp_cols.clear();
    samp_cols.shrink_to_fit();

    // Phase 2: Row-sequential L1-tiled branchless CMOV quantization (bit-exact to upper_bound, 0 strided reads on X_base!)
    std::vector<uint8_t> nan_flags(static_cast<size_t>(d_use), 0);
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
        std::vector<float> ftile(static_cast<size_t>(d_use) * kTileR);
        std::vector<uint8_t> loc_nan(static_cast<size_t>(d_use), 0);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int64_t t0 = 0; t0 < static_cast<int64_t>(n_fit); t0 += static_cast<int64_t>(kTileR)) {
            const size_t r_lo = static_cast<size_t>(t0);
            const size_t r_hi = std::min(static_cast<size_t>(n_fit), r_lo + kTileR);
            const size_t nr = r_hi - r_lo;
            for (size_t k = 0; k < nr; ++k) {
                const int32_t row = idx[r_lo + k];
                const float* xb_r = X_base + static_cast<int64_t>(row) * d_base;
                const float* xd_r = (d_dyn > 0) ? (X_dyn + static_cast<int64_t>(row) * d_dyn) : nullptr;
                for (int32_t c = 0; c < d_use; ++c) {
                    const int32_t rc = col_map[c];
                    ftile[static_cast<size_t>(c) * kTileR + k] = (rc < d_base) ? xb_r[rc] : xd_r[rc - d_base];
                }
            }
            for (int32_t c = 0; c < d_use; ++c) {
                const float* fv_c = ftile.data() + static_cast<size_t>(c) * kTileR;
                const double* tp = th_pad.data() + static_cast<size_t>(c) * 256;
                byte* dst = bd.x_col.data() + static_cast<size_t>(c) * static_cast<size_t>(n_fit) + r_lo;
                uint8_t any_n = 0;
                for (size_t k = 0; k < nr; ++k) {
                    const float v = fv_c[k];
                    if (!std::isfinite(v)) {
                        dst[k] = 255; any_n = 1;
                    } else {
                        const double dv = static_cast<double>(v);
                        int lo = 0;
                        lo += (dv > tp[lo + 128]) ? 128 : 0;
                        lo += (dv > tp[lo +  64]) ?  64 : 0;
                        lo += (dv > tp[lo +  32]) ?  32 : 0;
                        lo += (dv > tp[lo +  16]) ?  16 : 0;
                        lo += (dv > tp[lo +   8]) ?   8 : 0;
                        lo += (dv > tp[lo +   4]) ?   4 : 0;
                        lo += (dv > tp[lo +   2]) ?   2 : 0;
                        lo += (dv > tp[lo +   1]) ?   1 : 0;
                        lo += (dv > tp[lo]) ? 1 : 0;
                        dst[k] = static_cast<byte>(lo);
                    }
                }
                loc_nan[static_cast<size_t>(c)] |= any_n;
            }
        }
#ifdef _OPENMP
        #pragma omp critical
#endif
        {
            for (int32_t c = 0; c < d_use; ++c) nan_flags[static_cast<size_t>(c)] |= loc_nan[static_cast<size_t>(c)];
        }
    }
    for (int32_t c = 0; c < d_use; ++c) bd.has_nan[static_cast<size_t>(c)] = nan_flags[static_cast<size_t>(c)];
    return bd;
}

// First and second derivative of the objective with respect to the raw score of every row.
// `operator()(t, workers, raw, out)` fills the share of thread t and returns false on a non-finite score.
struct LogisticLoss {
    const float* labels;
    int n;
    inline bool operator()(int t, int workers, const double* raw, Gradient* out) const noexcept {
        const int end = lower_bound_of(n, workers, t + 1);
        for (int j = lower_bound_of(n, workers, t); j < end; ++j) {
            Gradient a{};
            if (!logistic_deriv(labels[j], raw[j], a.g, a.h)) return false;
            out[j] = a;
        }
        return true;
    }
};

// Level-wise parallel OpenMP tree grower (adapted from audited flat_team.cpp,
// generalized to any row-wise loss, l2, lr, depth <= 6, leaves == (1 << depth) - 1, min_samples_leaf,
// accepts granted OpenMP team size, handles NaN missing bin 255, and exports directly into HgbModel).
template <class Loss>
struct FlatForest {
    const BinnedData& bd;
    const int32_t* col_map;
    const Loss loss;
    const int n, d, depth_lim, max_leaves, min_leaf;
    const double lr, l2;
    const int n_internal;

    std::vector<double> raw;
    std::vector<Gradient> root, ordered;
    std::vector<Marks> fixed;
    std::vector<u32> order, buffer;
    std::vector<Bin> hist_all;

    struct alignas(64) Workspace {
        Split best[kMaxLeavesHard]{};
        int left[1 << (kMaxDepthHard - 2)]{};
    };
    struct Level {
        int ids[1 << (kMaxDepthHard - 2)]{};
        int size = 0;
    };

    std::vector<Workspace> lanes;
    std::array<Node, kMaxLeavesHard> slot{};
    std::array<Node, kMaxNodesHard> nodes{};
    std::array<int, kMaxLeavesHard> heap{}, leaves_arr{};
    std::array<int, kMaxNodesHard> where{};
    std::array<int, kMaxLeavesHard> updates{};
    std::array<Level, kMaxDepthHard> levels{};
    int stack = 0, done = 0, cut = 0, todo = 0;
    std::atomic<int> error{0};

    FlatForest(
        const BinnedData& b, const int32_t* cmap, const Loss& objective,
        double baseline, double learning_rate, double l2_reg,
        int max_depth, int max_leaf_nodes, int min_samples_leaf
    )
        : bd(b), col_map(cmap), loss(objective), n(b.n), d(b.d),
          depth_lim(max_depth), max_leaves(max_leaf_nodes), min_leaf(min_samples_leaf),
          lr(learning_rate), l2(l2_reg), n_internal((1 << max_depth) - 1),
          raw(static_cast<size_t>(b.n), baseline),
          root(static_cast<size_t>(b.n)), ordered(static_cast<size_t>(b.n)),
          fixed(static_cast<size_t>(b.d)),
          order(static_cast<size_t>(b.n)), buffer(static_cast<size_t>(b.n)),
          hist_all(static_cast<size_t>(n_internal) * static_cast<size_t>(kMaxBins) * static_cast<size_t>(b.d)) {}

    inline const byte* axis(int col) const noexcept { return bd.x_col.data() + static_cast<size_t>(col) * static_cast<size_t>(n); }
    inline Bin* base(int slot_id) noexcept { return hist_all.data() + static_cast<size_t>(slot_id) * static_cast<size_t>(d) * kMaxBins; }
    inline u32* block(int dp) noexcept { return (dp & 1) ? buffer.data() : order.data(); }
    inline void failed(int k) noexcept { error.store(k, std::memory_order_relaxed); }
    inline bool ok() const noexcept { return error.load(std::memory_order_relaxed) == 0; }

    inline bool higher(int a, int b) const noexcept { return nodes[a].split.gain > nodes[b].split.gain; }
    inline void rise(int i, int j) noexcept {
        while (i > 0) {
            int p = (i - 1) / 2;
            if (!higher(j, heap[p])) break;
            heap[i] = heap[p];
            i = p;
        }
        heap[i] = j;
    }
    inline int take() noexcept {
        int ans = heap[0], j = heap[--stack], i = 0;
        if (stack) {
            while (2 * i + 1 < stack) {
                int k = 2 * i + 1;
                if (k + 1 < stack && !higher(heap[k], heap[k + 1])) ++k;
                heap[i] = heap[k];
                i = k;
            }
            rise(i, j);
        }
        return ans;
    }
    inline void close_node(int j) noexcept { leaves_arr[done++] = j; }
    inline void accept(int ord) noexcept {
        if (nodes[ord].split.gain <= 0.0) close_node(ord);
        else rise(stack++, ord);
    }

    template <class F>
    inline void strips(int t, int workers, const F& fn) noexcept {
        int col = lower_bound_of(d, workers, t);
        const int hi = lower_bound_of(d, workers, t + 1);
        while (hi - col > 4 || hi - col == 3) { fn.template operator()<3>(col); col += 3; }
        while (hi - col >= 2) { fn.template operator()<2>(col); col += 2; }
        if (hi != col) fn.template operator()<1>(col);
    }

    template <int Width>
    inline void pack_counts(int a) noexcept {
        const byte* cols[Width];
        for (int i = 0; i < Width; ++i) cols[i] = axis(a + i);
        for (int b = 0; b < Width; ++b) {
            Marks m[4]{};
            const byte* col = cols[b];
            for (int i = 0; i < n; ++i) ++m[i & 3].count[col[i]];
            for (int j = 0; j < kMaxBins; ++j) {
                fixed[static_cast<size_t>(a + b)].count[j] =
                    m[0].count[j] + m[1].count[j] + m[2].count[j] + m[3].count[j];
            }
        }
    }

    inline void derivatives(int t, int workers) noexcept {
        const int end = lower_bound_of(n, workers, t + 1);
        for (int j = lower_bound_of(n, workers, t); j < end; ++j) order[static_cast<size_t>(j)] = static_cast<u32>(j);
        if (!loss(t, workers, raw.data(), root.data())) failed(11);
    }

    template <int Width, bool Parent>
    inline void histogram(int a, const Node& direct) noexcept {
        const byte* col[Width]{};
        for (int c = 0; c < Width; ++c) col[c] = axis(a + c);
        Sums red[Width]{};
        Occupied used[Parent ? Width : 1]{};
        const Gradient* point = (Parent ? ordered.data() : root.data()) + direct.pos;
        const u32* row = block(direct.depth) + direct.pos;
        auto add = [&](int i, int bank) noexcept {
            const auto h = point[i];
            const Duo v{static_cast<double>(h.g), static_cast<double>(h.h)};
            const u32 id = Parent ? row[i] : static_cast<u32>(i);
            for (int w = 0; w < Width; ++w) {
                const auto p = col[w][id];
                Duo& sum = red[w].bank[bank][p];
                sum.g += v.g; sum.h += v.h;
                if constexpr (Parent) ++used[w].bank[bank][p];
            }
        };
        int i = 0;
        for (; i < direct.n - direct.n % 4; i += 4) { add(i, 0); add(i + 1, 1); add(i + 2, 0); add(i + 3, 1); }
        for (; i < direct.n; ++i) add(i, 0);
        for (int w = 0; w < Width; ++w) {
            Bin* dst = base(direct.table) + static_cast<size_t>(a + w) * kMaxBins;
            for (int j = 0; j < kMaxBins; ++j) {
                const Duo l = red[w].bank[0][j], r = red[w].bank[1][j];
                const u32 cnt = Parent
                    ? (used[w].bank[0][j] + used[w].bank[1][j])
                    : fixed[static_cast<size_t>(a + w)].count[j];
                dst[j] = Bin{l.g + r.g, l.h + r.h, cnt};
            }
        }
    }

    inline void consider(int t, int node, int feature) noexcept {
        const auto& u = slot[static_cast<size_t>(node)];
        if (u.n < 2 * min_leaf) return;
        Split best = best_split_col(
            base(node) + static_cast<size_t>(feature) * kMaxBins,
            feature, static_cast<int>(bd.n_bins[static_cast<size_t>(feature)]),
            bd.has_nan[static_cast<size_t>(feature)], u, min_leaf, l2
        );
        Split& cur = lanes[static_cast<size_t>(t)].best[static_cast<size_t>(node)];
        if (best.gain > cur.gain) cur = best;
    }

    inline void root_work(int t, int workers) noexcept {
        if (!t) {
            slot[0] = Node{};
            slot[0].n = n;
            for (int d_i = 0; d_i < depth_lim - 1; ++d_i) levels[static_cast<size_t>(d_i)].size = 0;
        }
        for (int k = 0; k < n_internal; ++k) lanes[static_cast<size_t>(t)].best[static_cast<size_t>(k)] = Split{};
        sync_team();
        strips(t, workers, [&]<int K>(int a) { histogram<K, false>(a, slot[0]); });
        if (!t) {
            slot[0].g = sum256<true>(base(0));
            slot[0].h = sum256<false>(base(0));
            slot[0].value = leaf_val(slot[0].g, slot[0].h, l2);
        }
        sync_team();
        if (slot[0].h >= kMinHess) {
            int last = lower_bound_of(d, workers, t + 1);
            for (int col = lower_bound_of(d, workers, t); col < last; ++col) consider(t, 0, col);
        }
    }

    inline void expand(Node& a, Node& b, const Node& u) noexcept {
        const Split& s = u.split;
        a = Node{}; b = Node{};
        a.depth = b.depth = u.depth + 1;
        a.pos = u.pos; a.n = s.left;
        b.pos = a.pos + a.n; b.n = u.n - a.n;
        a.g = s.g; a.h = s.h;
        b.g = u.g - a.g; b.h = u.h - a.h;
        a.value = leaf_val(a.g, a.h, l2);
        b.value = leaf_val(b.g, b.h, l2);
    }

    inline void choose(int j, int workers) noexcept {
        Node& u = slot[static_cast<size_t>(j)];
        for (int w = 0; w < workers; ++w) {
            if (lanes[static_cast<size_t>(w)].best[static_cast<size_t>(j)].gain > u.split.gain) {
                u.split = lanes[static_cast<size_t>(w)].best[static_cast<size_t>(j)];
            }
        }
        const Split& s = u.split;
        if (s.gain <= 0.0) return;
        if (s.col < 0 || s.col >= d || s.bin < 0 || s.bin >= 254 || s.left < min_leaf || u.n - s.left < min_leaf) {
            failed(14); return;
        }
        if (u.depth == depth_lim - 1) return;
        auto& layer = levels[static_cast<size_t>(u.depth)];
        layer.ids[layer.size++] = j;
        const int first = 2 * j + 1;
        Node& a = slot[static_cast<size_t>(first)];
        Node& b = slot[static_cast<size_t>(first + 1)];
        expand(a, b, u);
        a.table = first; b.table = first + 1;
    }

    inline bool goes_right(byte bval, const Split& s) const noexcept {
        if (bval == 255) return s.miss_left == 0;
        return static_cast<int>(bval) > s.bin;
    }

    inline void route(int dp, int t, int workers) noexcept {
        const Level& layer = levels[static_cast<size_t>(dp)];
        u32* source = block(dp);
        for (int j = 0; j < layer.size; ++j) {
            const Node& v = slot[static_cast<size_t>(layer.ids[j])];
            const byte* f = axis(v.split.col);
            const int lo = v.pos + lower_bound_of(v.n, workers, t);
            const int hi = v.pos + lower_bound_of(v.n, workers, t + 1);
            int lower = 0;
            for (int i = lo; i < hi; ++i) {
                u32 id = source[i];
                const bool high = goes_right(f[id], v.split);
                source[i] = id | (u32(high) << 31);
                lower += !high;
            }
            lanes[static_cast<size_t>(t)].left[j] = lower;
        }
    }

    inline void scatter(int dp, int t, int workers) noexcept {
        const Level& layer = levels[static_cast<size_t>(dp)];
        const u32* source = block(dp);
        u32* target = block(dp + 1);
        for (int j = 0; j < layer.size; ++j) {
            const int q = layer.ids[j];
            const Node& v = slot[static_cast<size_t>(q)];
            const int left_cnt = v.split.left;
            const int lo = v.pos + lower_bound_of(v.n, workers, t);
            const int hi = v.pos + lower_bound_of(v.n, workers, t + 1);
            int pre = 0, sum = 0;
            for (int k = 0; k < workers; ++k) {
                const int h = lanes[static_cast<size_t>(k)].left[j];
                if (k < t) pre += h;
                sum += h;
            }
            if (sum != left_cnt) { failed(15); return; }
            const u32 light = u32(left_cnt >= v.n - left_cnt);
            int dst[2] = {v.pos + pre, lo - pre + left_cnt};
            for (int i = lo; i < hi; ++i) {
                const auto mark = source[i], id = mark & 0x7fffffffu, side = mark >> 31;
                const int pos = dst[side]++;
                target[pos] = id;
                if (side == light) ordered[static_cast<size_t>(pos)] = root[static_cast<size_t>(id)];
            }
        }
    }

    inline void hist_and_test(int dp, int t, int workers) noexcept {
        const auto& layer = levels[static_cast<size_t>(dp)];
        for (int i = 0; i < layer.size; ++i) {
            const int parent = layer.ids[i], l = 2 * parent + 1, r = l + 1;
            if (slot[static_cast<size_t>(l)].n < 2 * min_leaf && slot[static_cast<size_t>(r)].n < 2 * min_leaf) continue;
            const bool is_left = slot[static_cast<size_t>(l)].n < slot[static_cast<size_t>(r)].n;
            const int direct = is_left ? l : r, subtract = is_left ? r : l;
            strips(t, workers, [&]<int K>(int first) {
                histogram<K, true>(first, slot[static_cast<size_t>(direct)]);
                const auto begin = static_cast<size_t>(first) * kMaxBins;
                const Bin* a = base(parent) + begin;
                const Bin* b = base(direct) + begin;
                Bin* dst = base(subtract) + begin;
                for (int j = 0; j < K * kMaxBins; ++j) { dst[j] = a[j]; dst[j].remove(b[j]); }
                for (int j = 0; j < K; ++j) { consider(t, l, first + j); consider(t, r, first + j); }
            });
        }
    }

    // Export one materialized tree directly into HgbModel flat arrays (matching score_hgb_trees_indexed!)
    inline int export_preorder(int j, int32_t base_off, HgbModel& mdl) noexcept {
        const int32_t my_idx = static_cast<int32_t>(mdl.is_leaf.size()) - base_off;
        const Node& u = nodes[static_cast<size_t>(j)];
        if (u.child < 0) {
            mdl.feat_idx.push_back(-1);
            mdl.thresh.push_back(0.0);
            mdl.value.push_back(u.value);
            mdl.left.push_back(-1);
            mdl.right.push_back(-1);
            mdl.is_leaf.push_back(1);
            mdl.miss_left.push_back(0);
            return my_idx;
        }
        const Split& s = u.split;
        mdl.feat_idx.push_back(col_map[s.col]);
        mdl.thresh.push_back(bd.thresholds[static_cast<size_t>(s.col) * kMaxBins + static_cast<size_t>(s.bin)]);
        mdl.value.push_back(0.0);
        mdl.left.push_back(-1);
        mdl.right.push_back(-1);
        mdl.is_leaf.push_back(0);
        mdl.miss_left.push_back(s.miss_left);
        const int32_t l_idx = export_preorder(u.child, base_off, mdl);
        const int32_t r_idx = export_preorder(u.child + 1, base_off, mdl);
        mdl.left[static_cast<size_t>(base_off + my_idx)] = l_idx;
        mdl.right[static_cast<size_t>(base_off + my_idx)] = r_idx;
        return my_idx;
    }

    inline int materialize(HgbModel& mdl) noexcept {
        cut = done = stack = 0;
        where[0] = 0;
        nodes[0] = slot[0];
        accept(0);
        while (stack) {
            if (cut >= max_leaves - 1 || stack + done != cut + 1) return -2;
            int id = take();
            auto& v = nodes[static_cast<size_t>(id)];
            int parent = where[static_cast<size_t>(id)];
            int l = 2 * cut + 1, r = l + 1;
            v.child = l;
            ++cut;
            auto& a = nodes[static_cast<size_t>(l)];
            auto& b = nodes[static_cast<size_t>(r)];
            int dp = v.depth + 1;
            where[static_cast<size_t>(l)] = 2 * parent + 1;
            where[static_cast<size_t>(r)] = 2 * parent + 2;
            bool growth = dp < depth_lim;
            if (growth) {
                a = slot[static_cast<size_t>(where[static_cast<size_t>(l)])];
                b = slot[static_cast<size_t>(where[static_cast<size_t>(r)])];
            } else {
                expand(a, b, v);
            }
            if (cut + 1 == max_leaves || !growth) {
                close_node(l);
                close_node(r);
                if (cut + 1 == max_leaves) {
                    while (stack) close_node(heap[--stack]);
                }
            } else {
                if (a.n < 2 * min_leaf) close_node(l); else accept(l);
                if (b.n < 2 * min_leaf) close_node(r); else accept(r);
            }
        }
        if (done != cut + 1) return -4;
        for (int j = 0; j < done; ++j) nodes[static_cast<size_t>(leaves_arr[j])].value *= lr;
        int total = 0;
        todo = 0;
        for (int i = 0; i < 2 * cut + 1; ++i) {
            const Node& u = nodes[static_cast<size_t>(i)];
            if (u.depth == depth_lim || (u.child >= 0 && u.depth != depth_lim - 1)) continue;
            total += u.n;
            updates[static_cast<size_t>(todo++)] = i;
        }
        if (total != n) return -5;
        const int32_t base_off = static_cast<int32_t>(mdl.is_leaf.size());
        export_preorder(0, base_off, mdl);
        mdl.tree_off.push_back(static_cast<int32_t>(mdl.is_leaf.size()));
        ++mdl.n_trees;
        return static_cast<int>(mdl.is_leaf.size()) - static_cast<int>(base_off);
    }

    inline void update_raw(int t, int workers) noexcept {
        for (int j = 0; j < todo; ++j) {
            const auto& u = nodes[static_cast<size_t>(updates[static_cast<size_t>(j)])];
            const auto* ids = block(u.depth);
            const int end = u.pos + lower_bound_of(u.n, workers, t + 1);
            const int start = u.pos + lower_bound_of(u.n, workers, t);
            if (u.child < 0) {
                for (int i = start; i < end; ++i) raw[ids[i]] += u.value;
            } else {
                const byte* f = axis(u.split.col);
                double vals[2] = {nodes[static_cast<size_t>(u.child)].value, nodes[static_cast<size_t>(u.child + 1)].value};
                for (int i = start; i < end; ++i) {
                    const u32 id = ids[i];
                    raw[id] += vals[goes_right(f[id], u.split)];
                }
            }
        }
    }

    // Grow `n_add` trees continuing cleanly from current `raw` (supports both cold fit and warm chunking!)
    int grow_trees(int n_add, bool first_call, int req_threads, HgbModel& mdl) {
        [[maybe_unused]] const int req_nt = std::max(1, req_threads);
        lanes.resize(static_cast<size_t>(req_nt));
        error.store(0, std::memory_order_relaxed);
#ifdef _OPENMP
#pragma omp parallel num_threads(req_nt)
        {
            const int t = omp_get_thread_num();
            const int workers = omp_get_num_threads();
            if (std::fegetround() != FE_TONEAREST) failed(1);
            if (first_call) {
                strips(t, workers, [&]<int K>(int a) { pack_counts<K>(a); });
                sync_team();
            }
            for (int iter = 0; iter < n_add; ++iter) {
                derivatives(t, workers);
                sync_team(); if (!ok()) break;
                root_work(t, workers);
                sync_team(); if (!t) choose(0, workers);
                sync_team(); if (!ok()) break;
                for (int dp = 0; dp < depth_lim - 1; ++dp) {
                    const Level& layer = levels[static_cast<size_t>(dp)];
                    if (!layer.size) break;
                    route(dp, t, workers); sync_team();
                    scatter(dp, t, workers); sync_team(); if (!ok()) break;
                    hist_and_test(dp, t, workers); sync_team();
                    if (!t) {
                        for (int j = 0; j < layer.size; ++j) {
                            int child = layer.ids[j] * 2 + 1;
                            choose(child, workers);
                            choose(child + 1, workers);
                        }
                    }
                    sync_team(); if (!ok()) break;
                }
                if (!ok()) break;
                if (!t) {
                    if (materialize(mdl) <= 0) failed(12);
                }
                sync_team(); if (!ok()) break;
                update_raw(t, workers); sync_team();
            }
        }
#else
        if (std::fegetround() != FE_TONEAREST) return 1;
        if (first_call) strips(0, 1, [&]<int K>(int a) { pack_counts<K>(a); });
        for (int iter = 0; iter < n_add; ++iter) {
            derivatives(0, 1); if (!ok()) break;
            root_work(0, 1); choose(0, 1); if (!ok()) break;
            for (int dp = 0; dp < depth_lim - 1; ++dp) {
                const Level& layer = levels[static_cast<size_t>(dp)];
                if (!layer.size) break;
                route(dp, 0, 1); scatter(dp, 0, 1); if (!ok()) break;
                hist_and_test(dp, 0, 1);
                for (int j = 0; j < layer.size; ++j) {
                    int child = layer.ids[j] * 2 + 1;
                    choose(child, 1); choose(child + 1, 1);
                }
                if (!ok()) break;
            }
            if (!ok()) break;
            if (materialize(mdl) <= 0) { failed(12); break; }
            update_raw(0, 1);
        }
#endif
        return error.load(std::memory_order_relaxed);
    }
};

inline void validate_hgb_fit_params(
    const float* X_base, int64_t d_base, const float* X_dyn, int64_t d_dyn,
    const int32_t* col_map, int32_t d_use, bool need_rows,
    double lr, double l2_reg, int max_depth, int max_leaf_nodes, int min_samples_leaf, const char* fn
) {
    if (d_base < 0 || d_dyn < 0 || (need_rows && ((d_base > 0 && !X_base) || (d_dyn > 0 && !X_dyn))))
        throw std::invalid_argument(std::string(fn) + ": invalid feature matrix pointer/dimension");
    if (d_use < 1 || !col_map) throw std::invalid_argument(std::string(fn) + ": col_map must be non-empty");
    const int64_t d_tot = d_base + d_dyn;
    for (int32_t j = 0; j < d_use; ++j)
        if (col_map[j] < 0 || static_cast<int64_t>(col_map[j]) >= d_tot)
            throw std::invalid_argument(std::string(fn) + ": col_map index out of bounds");
    if (!std::isfinite(lr) || lr <= 0.0 || !std::isfinite(l2_reg) || l2_reg < 0.0)
        throw std::invalid_argument(std::string(fn) + ": lr must be finite > 0 and l2_reg finite >= 0");
    if (max_depth < 2 || max_depth > kMaxDepthHard || max_leaf_nodes != (1 << max_depth) - 1 || min_samples_leaf < 1)
        throw std::invalid_argument(std::string(fn) + ": invalid max_depth/max_leaf_nodes/min_samples_leaf");
}

inline void validate_finite_labels(const float* y, int32_t n, const char* fn) {
    if (n > 0 && !y) throw std::invalid_argument(std::string(fn) + ": null label pointer");
    for (int32_t i = 0; i < n; ++i)
        if (!std::isfinite(y[i])) throw std::invalid_argument(std::string(fn) + ": labels must be finite");
}

} // namespace hgb_detail

inline double compute_logistic_baseline(const float* y, int32_t n) noexcept {
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) s += static_cast<double>(y[i]);
    double p = s / std::max(1.0, static_cast<double>(n));
    p = std::clamp(p, 1e-15, 1.0 - 1e-15);
    return std::log(p / (1.0 - p));
}

// Cold fit directly from indexed float32 (X_base, X_dyn) with zero dense copy and zero float64 cast!
inline HgbModel fit_hgb_indexed_cpp(
    const float* X_base, int64_t d_base,
    const float* X_dyn, int64_t d_dyn,
    const int32_t* fit_idx, const float* y_fit, int32_t n_fit,
    const int32_t* col_map, int32_t d_use,
    int max_iter, double lr, double l2_reg,
    int max_depth, int max_leaf_nodes, int min_samples_leaf,
    uint64_t seed, int n_threads, const double* start = nullptr
) {
    if (n_fit < 2 || max_iter < 1 || !fit_idx) throw std::invalid_argument("Invalid HGB input dimensions");
    hgb_detail::validate_hgb_fit_params(X_base, d_base, X_dyn, d_dyn, col_map, d_use, true, lr, l2_reg, max_depth, max_leaf_nodes, min_samples_leaf, "fit_hgb_indexed_cpp");
    hgb_detail::validate_finite_labels(y_fit, n_fit, "fit_hgb_indexed_cpp");
    const double b0 = start ? 0.0 : compute_logistic_baseline(y_fit, n_fit);
    HgbModel mdl;
    mdl.baseline = b0;
    mdl.tree_off.reserve(static_cast<size_t>(max_iter) + 1);
    mdl.tree_off.push_back(0);
    auto bd = hgb_detail::bin_indexed_f32(X_base, d_base, X_dyn, d_dyn, fit_idx, n_fit, col_map, d_use, seed, n_threads);
    hgb_detail::FlatForest forest(bd, col_map, hgb_detail::LogisticLoss{y_fit, n_fit}, b0, lr, l2_reg, max_depth, max_leaf_nodes, min_samples_leaf);
    if (start) for (int32_t i = 0; i < n_fit; ++i) forest.raw[static_cast<size_t>(i)] = start[fit_idx[i]];
    int rc = forest.grow_trees(max_iter, true, n_threads, mdl);
    if (rc != 0) throw std::runtime_error("fit_hgb_indexed_cpp failed with rc=" + std::to_string(rc));
    return mdl;
}

// Incremental early-stopping fit directly in C++20 (bins once, grows step=50 trees up to cap=600,
// incrementally scores only new trees on iv_idx, applies exact paired-SE 2*SE criterion!)
inline int32_t fit_hgb_early_stop_indexed_cpp(
    const float* X_base, int64_t d_base,
    const float* X_dyn, int64_t d_dyn,
    const int32_t* it_idx, const float* y_it, int32_t n_it,
    const int32_t* iv_idx, const float* y_iv, int32_t n_iv,
    const int32_t* col_map, int32_t d_use,
    int step, int cap, double lr, double l2_reg,
    int max_depth, int max_leaf_nodes, int min_samples_leaf,
    uint64_t seed, int n_threads, const double* start = nullptr
) {
    if (step < 1 || cap < step || n_it < 0 || n_iv < 0 || (n_it > 0 && !it_idx) || (n_iv > 0 && !iv_idx))
        throw std::invalid_argument("fit_hgb_early_stop_indexed_cpp: invalid step/cap or sample index array");
    hgb_detail::validate_hgb_fit_params(X_base, d_base, X_dyn, d_dyn, col_map, d_use, (n_it >= 2 && n_iv >= 2), lr, l2_reg, max_depth, max_leaf_nodes, min_samples_leaf, "fit_hgb_early_stop_indexed_cpp");
    hgb_detail::validate_finite_labels(y_it, n_it, "fit_hgb_early_stop_indexed_cpp");
    hgb_detail::validate_finite_labels(y_iv, n_iv, "fit_hgb_early_stop_indexed_cpp");
    if (n_it < 2 || n_iv < 2) return step;
    const double b0 = start ? 0.0 : compute_logistic_baseline(y_it, n_it);
    HgbModel mdl;
    mdl.baseline = b0;
    mdl.tree_off.reserve(static_cast<size_t>(cap) + 1);
    mdl.tree_off.push_back(0);
    auto bd = hgb_detail::bin_indexed_f32(X_base, d_base, X_dyn, d_dyn, it_idx, n_it, col_map, d_use, seed, n_threads);
    hgb_detail::FlatForest forest(bd, col_map, hgb_detail::LogisticLoss{y_it, n_it}, b0, lr, l2_reg, max_depth, max_leaf_nodes, min_samples_leaf);

    std::vector<double> zv(static_cast<size_t>(n_iv), b0);
    if (start) {
        for (int32_t i = 0; i < n_it; ++i) forest.raw[static_cast<size_t>(i)] = start[it_idx[i]];
        for (int32_t i = 0; i < n_iv; ++i) zv[static_cast<size_t>(i)] = start[iv_idx[i]];
    }
    std::vector<int32_t> pos_loc, neg_loc;
    pos_loc.reserve(static_cast<size_t>(n_iv));
    neg_loc.reserve(static_cast<size_t>(n_iv));
    for (int32_t i = 0; i < n_iv; ++i) {
        if (y_iv[i] > 0.5f) pos_loc.push_back(i);
        else neg_loc.push_back(i);
    }
    std::vector<double> prev_lp, prev_ln;
    int32_t best_it = step;
    [[maybe_unused]] const int nt = std::max(1, n_threads);

    for (int it_cap = step; it_cap <= cap; it_cap += step) {
        const int prev_t = mdl.n_trees;
        int rc = forest.grow_trees(step, prev_t == 0, nt, mdl);
        if (rc != 0) throw std::runtime_error("fit_hgb_early_stop_indexed_cpp failed with rc=" + std::to_string(rc));

        // Incrementally add predictions of newly grown trees [prev_t .. mdl.n_trees) onto zv!
#ifdef _OPENMP
        #pragma omp parallel for num_threads(nt) schedule(static)
#endif
        for (int32_t i = 0; i < n_iv; ++i) {
            const int32_t ri = iv_idx[i];
            double acc = 0.0;
            for (int32_t t_i = prev_t; t_i < mdl.n_trees; ++t_i) {
                const int32_t base_o = mdl.tree_off[static_cast<size_t>(t_i)];
                int32_t nd = 0;
                while (!mdl.is_leaf[static_cast<size_t>(base_o + nd)]) {
                    const int32_t fi = mdl.feat_idx[static_cast<size_t>(base_o + nd)];
                    const float fv = hgb_detail::fetch_cell(X_base, d_base, X_dyn, d_dyn, ri, fi);
                    if (!std::isfinite(fv)) {
                        nd = mdl.miss_left[static_cast<size_t>(base_o + nd)]
                             ? mdl.left[static_cast<size_t>(base_o + nd)]
                             : mdl.right[static_cast<size_t>(base_o + nd)];
                    } else if (static_cast<double>(fv) <= mdl.thresh[static_cast<size_t>(base_o + nd)]) {
                        nd = mdl.left[static_cast<size_t>(base_o + nd)];
                    } else {
                        nd = mdl.right[static_cast<size_t>(base_o + nd)];
                    }
                }
                acc += mdl.value[static_cast<size_t>(base_o + nd)];
            }
            zv[static_cast<size_t>(i)] += acc;
        }

        std::vector<double> lp(pos_loc.size()), ln(neg_loc.size());
        for (size_t k = 0; k < pos_loc.size(); ++k) {
            double x = -zv[static_cast<size_t>(pos_loc[k])];
            lp[k] = (x > 0.0) ? (x + std::log1p(std::exp(-x))) : std::log1p(std::exp(x));
        }
        for (size_t k = 0; k < neg_loc.size(); ++k) {
            double x = zv[static_cast<size_t>(neg_loc[k])];
            ln[k] = (x > 0.0) ? (x + std::log1p(std::exp(-x))) : std::log1p(std::exp(x));
        }
        if (!prev_lp.empty()) {
            double mp = 0.0, mn = 0.0;
            for (size_t k = 0; k < lp.size(); ++k) mp += (prev_lp[k] - lp[k]);
            for (size_t k = 0; k < ln.size(); ++k) mn += (prev_ln[k] - ln[k]);
            mp /= std::max<size_t>(1, lp.size());
            mn /= std::max<size_t>(1, ln.size());
            double vp = 0.0, vn = 0.0;
            for (size_t k = 0; k < lp.size(); ++k) { double d1 = (prev_lp[k] - lp[k]) - mp; vp += d1 * d1; }
            for (size_t k = 0; k < ln.size(); ++k) { double d1 = (prev_ln[k] - ln[k]) - mn; vn += d1 * d1; }
            vp /= std::max<size_t>(1, lp.size());
            vn /= std::max<size_t>(1, ln.size());
            double dmean = 0.5 * (mp + mn);
            double dse = 0.5 * std::sqrt(vp / std::max<size_t>(1, lp.size()) + vn / std::max<size_t>(1, ln.size()));
            if (dmean < 2.0 * dse) break;
        }
        best_it = it_cap;
        prev_lp = std::move(lp);
        prev_ln = std::move(ln);
    }
    return best_it;
}

} // namespace cupella
