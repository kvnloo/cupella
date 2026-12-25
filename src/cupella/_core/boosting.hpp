#pragma once
// Trees on top of a simpler model.
//
// A model with few effects comes first, trees then explain what it cannot, and a block of trees is kept only while
// it lowers the deviance of held-out units beyond its own paired sampling error. Without evidence for trees the
// simple model stays.
#include "hgb_core.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cupella {

// Sends the rows of a node to its children: right where the rank lies above the cut and is not above `highest`.
CUPELLA_HGB_CLONES inline void split_rows(const uint8_t* __restrict rank, const uint8_t* __restrict own, uint8_t cut, uint8_t highest, int n,
                                          uint8_t* __restrict left, uint8_t* __restrict right) noexcept {
    for (int i = 0; i < n; ++i) {
        const uint8_t above = static_cast<uint8_t>(((rank[i] > cut) & (rank[i] <= highest)) ? 0xFF : 0);
        right[i] = static_cast<uint8_t>(own[i] & above);
        left[i] = static_cast<uint8_t>(own[i] & static_cast<uint8_t>(~above));
    }
}

// Evaluates a range of trees on short blocks of rows. A value is replaced by the number of split thresholds
// below it, nodes become byte masks over the block, and leaf values are added in tree order, so the sum equals
// the pointer walk bit for bit.
class ForestEvaluator {
public:
    static constexpr int kBlock = 512;
    static constexpr int kMissing = 255;     // rank of a non-finite value

    void prepare(const HgbModel& m, int first_tree, int n_columns) {
        columns_ = n_columns;
        thresholds_.assign(static_cast<size_t>(n_columns), {});
        nodes_.clear();
        tree_offset_.assign(1, 0);
        largest_tree_ = 0;
        const size_t from = static_cast<size_t>(m.tree_off[static_cast<size_t>(first_tree)]), to = m.value.size();
        for (size_t i = from; i < to; ++i) {
            if (m.is_leaf[i] == 0) thresholds_[static_cast<size_t>(m.feat_idx[i])].push_back(m.thresh[i]);
        }
        for (auto& t : thresholds_) {
            std::sort(t.begin(), t.end());
            t.erase(std::unique(t.begin(), t.end()), t.end());
            if (t.size() > kMissing - 1) throw std::runtime_error("ForestEvaluator: more than 254 distinct thresholds in one column");
        }
        for (int t = first_tree; t < m.n_trees; ++t) {
            int leaves = 0;
            for (int32_t j = m.tree_off[static_cast<size_t>(t)]; j < m.tree_off[static_cast<size_t>(t) + 1]; ++j) {
                const size_t i = static_cast<size_t>(j);
                Node v{};
                v.value = m.value[i];
                if (m.is_leaf[i] != 0) {
                    v.leaf = static_cast<int16_t>(leaves++);
                } else {
                    const auto& c = thresholds_[static_cast<size_t>(m.feat_idx[i])];
                    v.column = static_cast<int16_t>(m.feat_idx[i]);
                    v.cut = static_cast<uint8_t>(std::lower_bound(c.begin(), c.end(), m.thresh[i]) - c.begin());
                    v.missing_left = m.miss_left[i];
                    v.left = static_cast<int16_t>(m.left[i]);
                    v.right = static_cast<int16_t>(m.right[i]);
                }
                nodes_.push_back(v);
            }
            tree_offset_.push_back(nodes_.size());
            largest_tree_ = std::max(largest_tree_, static_cast<int>(tree_offset_.back() - tree_offset_[tree_offset_.size() - 2]));
        }
    }

    struct Scratch { std::vector<uint8_t> rank, mask; };

    // Adds the forest to out[0..n) for rows [n x columns], n <= kBlock.
    void add(const float* rows, int n, double* out, Scratch& s) const {
        s.rank.resize(static_cast<size_t>(columns_) * kBlock);
        s.mask.resize(static_cast<size_t>(std::max(1, largest_tree_)) * kBlock);
        for (int c = 0; c < columns_; ++c) {
            const auto& t = thresholds_[static_cast<size_t>(c)];
            if (t.empty()) continue;
            uint8_t* rank = s.rank.data() + static_cast<size_t>(c) * kBlock;
            for (int i = 0; i < n; ++i) {
                const double v = static_cast<double>(rows[static_cast<size_t>(i) * static_cast<size_t>(columns_) + static_cast<size_t>(c)]);
                const double* b = t.data();
                size_t len = t.size();
                while (len > 1) {
                    const size_t half = len / 2;
                    b += (b[half - 1] < v) ? half : 0;
                    len -= half;
                }
                rank[i] = static_cast<uint8_t>(std::isfinite(v) ? (b - t.data()) + (*b < v ? 1 : 0) : kMissing);
            }
        }
        std::array<uint8_t, kBlock> leaf{};
        std::array<double, 256> value{};
        for (size_t t = 0; t + 1 < tree_offset_.size(); ++t) {
            const Node* tree = nodes_.data() + tree_offset_[t];
            const int size = static_cast<int>(tree_offset_[t + 1] - tree_offset_[t]);
            std::memset(s.mask.data(), 0xFF, static_cast<size_t>(n));
            std::memset(leaf.data(), 0, static_cast<size_t>(n));
            for (int j = 0; j < size; ++j) {
                const Node& v = tree[j];
                const uint8_t* own = s.mask.data() + static_cast<size_t>(j) * kBlock;
                if (v.leaf >= 0) {
                    value[static_cast<size_t>(v.leaf)] = v.value;
                    const uint8_t id = static_cast<uint8_t>(v.leaf);
                    for (int i = 0; i < n; ++i) leaf[static_cast<size_t>(i)] = static_cast<uint8_t>(leaf[static_cast<size_t>(i)] | (own[i] & id));
                    continue;
                }
                const uint8_t* rank = s.rank.data() + static_cast<size_t>(v.column) * kBlock;
                uint8_t* l = s.mask.data() + static_cast<size_t>(v.left) * kBlock;
                uint8_t* r = s.mask.data() + static_cast<size_t>(v.right) * kBlock;
                const uint8_t highest = v.missing_left != 0 ? kMissing - 1 : kMissing;
                split_rows(rank, own, v.cut, highest, n, l, r);
            }
            for (int i = 0; i < n; ++i) out[i] += value[leaf[static_cast<size_t>(i)]];
        }
    }

private:
    struct Node {
        double value = 0.0;
        int16_t column = -1, left = -1, right = -1, leaf = -1;
        uint8_t cut = 0;
        uint8_t missing_left = 0;
    };
    int columns_ = 0;
    int largest_tree_ = 0;
    std::vector<std::vector<double>> thresholds_;
    std::vector<Node> nodes_;
    std::vector<size_t> tree_offset_;
};

struct BoostOptions {
    int step = 25;                  // trees per block
    int cap = 300;                  // compute limit; reported when reached
    double learning_rate = 0.3;
    double l2 = 10.0;
    int depth = 5;
    int min_leaf = 40;
    uint64_t seed = 7;
};

struct BoostReport {
    int n_trees = 0;
    bool cap_hit = false;
    double deviance_start = 0.0;    // mean held-out deviance of the simple model
    double deviance_end = 0.0;      // and with the trees kept
};

namespace boost_detail {

// Two-sided 5% point of Student's t (expansion in 1 / df; exact limit 1.96).
inline double student_t_975(int64_t df) noexcept {
    if (df < 1) return std::numeric_limits<double>::infinity();
    constexpr double z = 1.959963984540054;
    const double v = static_cast<double>(df), z2 = z * z;
    return z + z * ((z2 + 1.0) / (4.0 * v) + ((5.0 * z2 + 16.0) * z2 + 3.0) / (96.0 * v * v)
                    + (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) / (384.0 * v * v * v));
}

inline double mean_of(const std::vector<double>& v) noexcept {
    double s = 0.0;
    for (double x : v) s += x;
    return v.empty() ? 0.0 : s / static_cast<double>(v.size());
}

inline void truncate(HgbModel& m, int n_trees) {
    const size_t keep = static_cast<size_t>(m.tree_off[static_cast<size_t>(n_trees)]);
    m.tree_off.resize(static_cast<size_t>(n_trees) + 1);
    m.n_trees = n_trees;
    for (auto* a : {&m.feat_idx, &m.left, &m.right}) a->resize(keep);
    for (auto* a : {&m.thresh, &m.value}) a->resize(keep);
    for (auto* a : {&m.is_leaf, &m.miss_left}) a->resize(keep);
}

} // namespace boost_detail

// Adds trees to `rows` rows of a dense matrix [rows x columns].
inline void add_forest(const ForestEvaluator& forest, const float* x, int64_t rows, int columns, double* out, [[maybe_unused]] int n_threads) {
#ifdef _OPENMP
    #pragma omp parallel num_threads(std::max(1, n_threads))
#endif
    {
        ForestEvaluator::Scratch scratch;
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int64_t a = 0; a < rows; a += ForestEvaluator::kBlock) {
            forest.add(x + a * columns, static_cast<int>(std::min<int64_t>(ForestEvaluator::kBlock, rows - a)), out + a, scratch);
        }
    }
}

// Huber loss of a numeric target: quadratic up to `delta`, linear beyond, so single wrong targets have little weight.
struct HuberLoss {
    const double* target;
    double delta;
    int n;
    inline double operator()(double error) const noexcept {
        const double a = std::abs(error);
        return a <= delta ? 0.5 * a * a : delta * (a - 0.5 * delta);
    }
    inline bool operator()(int t, int workers, const double* raw, hgb_detail::Gradient* out) const noexcept {
        for (int j = hgb_detail::lower_bound_of(n, workers, t); j < hgb_detail::lower_bound_of(n, workers, t + 1); ++j) {
            const double e = raw[j] - target[j];
            if (!std::isfinite(e)) return false;
            out[j].g = static_cast<float>(std::clamp(e, -delta, delta));
            out[j].h = 1.0f;
        }
        return true;
    }
};

// Grows trees on the dense matrix `x` [start.size() x columns] from the scores `start`. `held_x` and `held_start`
// describe the held-out rows, and `deviances(scores)` returns the deviance of every held-out unit.
template <class Loss, class Deviances>
inline HgbModel boost_from(const std::vector<double>& start, const float* x, int columns, const Loss& loss,
                           const float* held_x, std::vector<double> held_start, const Deviances& deviances,
                           const BoostOptions& opt, int n_threads, BoostReport& report) {
    HgbModel trees;
    trees.tree_off.push_back(0);
    std::vector<double> before = deviances(held_start);
    report = BoostReport{};
    report.deviance_start = report.deviance_end = boost_detail::mean_of(before);
    const int32_t n = static_cast<int32_t>(start.size());
    if (n < 2 * opt.min_leaf || before.size() < 2) return trees;

    std::vector<int32_t> rows(static_cast<size_t>(n)), used(static_cast<size_t>(columns));
    for (int32_t i = 0; i < n; ++i) rows[static_cast<size_t>(i)] = i;
    for (int32_t c = 0; c < columns; ++c) used[static_cast<size_t>(c)] = c;
    const auto binned = hgb_detail::bin_indexed_f32(x, columns, nullptr, 0, rows.data(), n, used.data(), columns, opt.seed, n_threads);
    hgb_detail::FlatForest forest(binned, used.data(), loss, 0.0, opt.learning_rate, opt.l2, opt.depth, (1 << opt.depth) - 1, opt.min_leaf);
    forest.raw = start;
    const double critical = boost_detail::student_t_975(static_cast<int64_t>(before.size()) - 1);
    const double units = static_cast<double>(before.size());
    report.cap_hit = true;
    for (int grown = 0; grown < opt.cap; grown += opt.step) {
        const int rc = forest.grow_trees(opt.step, grown == 0, n_threads, trees);
        if (rc != 0) throw std::runtime_error("boost_from: tree growth failed with rc=" + std::to_string(rc));
        ForestEvaluator block;
        block.prepare(trees, grown, columns);
        add_forest(block, held_x, static_cast<int64_t>(held_start.size()), columns, held_start.data(), n_threads);
        std::vector<double> now = deviances(held_start);
        double gain = 0.0, spread = 0.0;
        for (size_t k = 0; k < now.size(); ++k) gain += before[k] - now[k];
        gain /= units;
        for (size_t k = 0; k < now.size(); ++k) { const double e = before[k] - now[k] - gain; spread += e * e; }
        if (!(gain > critical * std::sqrt(spread / (units - 1.0) / units))) { report.cap_hit = false; break; }
        report.n_trees = trees.n_trees;
        report.deviance_end = boost_detail::mean_of(now);
        before.swap(now);
    }
    boost_detail::truncate(trees, report.n_trees);
    return trees;
}

} // namespace cupella
