#pragma once
// Peaks of one fragment spectrum, made ready for the search.
#include "chemistry.hpp"
#include "mzml_reader.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace cupella {

// Calibrated fragment tolerance: max(da, ppm) around the shifted theoretical m/z.
struct FragmentTolerance {
    double ppm = 20.0;
    double da = 0.0;
    double shift_ppm = 0.0;
    double shift_da = 0.0;
    inline double centre(double mz) const noexcept { return mz * (1.0 + shift_ppm * 1e-6) + shift_da; }
    inline double half_width(double at) const noexcept { return std::max(da, at * ppm * 1e-6); }
};

struct Interval {
    double lo = 0.0;
    double hi = 0.0;
};

// What a precursor leaves in its fragment spectrum: itself with two isotopes, and its losses of water, ammonia and,
// where phosphopeptides are searched, phosphoric acid. Peaks there say nothing about the sequence.
inline void add_precursor_traces(double mz, int charge, bool phospho, const FragmentTolerance& tol, std::vector<Interval>& out) {
    const double width = tol.half_width(mz), isotope = std::max(0.01, 1.2 * width), loss = std::max(0.01, width);
    const auto add = [&](double at, double half) { out.push_back({at - half, at + half}); };
    add(mz, isotope);
    if (charge < 1 || charge > 8) return;
    add(mz + MASS_C13_DIFF / charge, isotope);
    add(mz + 2.0 * MASS_C13_DIFF / charge, isotope);
    add(mz - MASS_H2O / charge, loss);
    add(mz - MASS_NH3 / charge, loss);
    if (phospho) add(mz - MASS_H3PO4 / charge, loss);
}

// Peaks without the traces of precursors and without what earlier matches have claimed. Intensities are also given
// as square roots relative to the strongest peak within 100 Da, and the peaks that stand out from the noise are marked:
// at most so many per 100 Da that an ion meets one of them by chance in 10% of the cases.
struct CleanPeaks {
    static constexpr int kBins = 40;
    static constexpr double kBinWidth = 100.0;
    std::vector<double> mz;
    std::vector<float> intensity;
    std::vector<float> relative;                // square-root intensity over the highest one of its 100 Da
    std::vector<uint8_t> kept;
    double strongest = 0.0;                     // intensity
    double kept_current = 0.0;                  // summed intensity of the kept peaks
    int n_kept = 0;
    std::array<double, kBins> density{};        // kept peaks per Da, with a pseudo-count of a quarter
    std::array<double, kBins> mean_weight{};    // of the kept peaks, see `weight`

    static inline int bin(double at) noexcept {
        const double b = at * (1.0 / kBinWidth);
        return static_cast<int>(b > 0.0 ? std::min(b, static_cast<double>(kBins - 1)) : 0.0);
    }
    // Weight of a match by the intensity of its peak: 0.5 for the faintest, 1 for the strongest.
    inline double weight(double of) const noexcept { return 0.5 + 0.5 * std::sqrt(of) * inverse_root_; }
    inline double weight_of_root(double root) const noexcept { return 0.5 + 0.5 * (root * inverse_root_); }

    // False if too little is left to search.
    bool load(const SpectraRun& run, int64_t spectrum, const uint8_t* claimed, const std::vector<Interval>& hidden, const FragmentTolerance& tol) {
        const int64_t first = run.offsets[static_cast<size_t>(spectrum)], last = run.offsets[static_cast<size_t>(spectrum) + 1];
        mz.clear(); intensity.clear();
        strongest = kept_current = 0.0;
        n_kept = 0;
        if (last - first < 6) return false;
        const double* all = run.mz.data();
        hidden_.assign(static_cast<size_t>(last - first), 0);
        for (const Interval& r : hidden) {
            for (int64_t p = std::lower_bound(all + first, all + last, r.lo) - all; p < last && all[p] <= r.hi; ++p) hidden_[static_cast<size_t>(p - first)] = 1;
        }
        for (int64_t p = first; p < last; ++p) {
            const float v = run.intensity[static_cast<size_t>(p)];
            if (!(v > 0.0f && v < std::numeric_limits<float>::infinity()) || !(all[p] > 0.0 && all[p] < 1e6)) continue;
            if (hidden_[static_cast<size_t>(p - first)] != 0 || (claimed != nullptr && claimed[p] != 0)) continue;
            mz.push_back(all[p]);
            intensity.push_back(v);
            strongest = std::max(strongest, static_cast<double>(v));
        }
        const int n = static_cast<int>(mz.size());
        if (n < 5 || strongest <= 0.0) return false;
        inverse_root_ = 1.0 / std::sqrt(strongest);

        std::array<double, kBins> highest{};
        for (auto& m : members_) m.clear();
        for (int i = 0; i < n; ++i) {
            const size_t b = static_cast<size_t>(bin(mz[static_cast<size_t>(i)]));
            highest[b] = std::max(highest[b], std::sqrt(static_cast<double>(intensity[static_cast<size_t>(i)])));
            members_[b].push_back(i);
        }
        const double floor = 0.15 * std::sqrt(strongest);       // an almost empty window does not lift its noise to 1
        relative.resize(static_cast<size_t>(n));
        kept.assign(static_cast<size_t>(n), 0);
        for (size_t b = 0; b < members_.size(); ++b) {
            auto& m = members_[b];
            const double scale = 1.0 / std::max(highest[b], floor);
            for (int i : m) relative[static_cast<size_t>(i)] = static_cast<float>(std::sqrt(static_cast<double>(intensity[static_cast<size_t>(i)])) * scale);
            const double width = tol.half_width((static_cast<double>(b) + 0.5) * kBinWidth);
            const size_t most = static_cast<size_t>(std::max(4.0, std::floor(0.10 * kBinWidth / std::max(1e-6, 2.0 * width))));
            if (m.size() > most) {
                std::nth_element(m.begin(), m.begin() + static_cast<std::ptrdiff_t>(most), m.end(), [&](int a, int c) {
                    const float x = intensity[static_cast<size_t>(a)], y = intensity[static_cast<size_t>(c)];
                    return x != y ? x > y : a < c;
                });
                m.resize(most);
            }
            double sum = 0.0;
            for (int i : m) {
                kept[static_cast<size_t>(i)] = 1;
                sum += weight(static_cast<double>(intensity[static_cast<size_t>(i)]));
            }
            n_kept += static_cast<int>(m.size());
            density[b] = (static_cast<double>(m.size()) + 0.25) / kBinWidth;
            mean_weight[b] = m.empty() ? 0.5 : sum / static_cast<double>(m.size());
        }
        for (int i = 0; i < n; ++i) if (kept[static_cast<size_t>(i)] != 0) kept_current += static_cast<double>(intensity[static_cast<size_t>(i)]);
        return n_kept >= 4 && kept_current > 0.0;
    }

    // Probability that an ion at `at` meets a kept peak by chance.
    inline double chance(int bin_of, double half_width) const noexcept {
        const double expected = 2.0 * half_width * density[static_cast<size_t>(bin_of)];
        return std::clamp(-std::expm1(-std::min(expected, 50.0)), 1e-9, 0.999999);
    }

private:
    double inverse_root_ = 0.0;
    std::vector<uint8_t> hidden_;
    std::array<std::vector<int>, kBins> members_;
};

} // namespace cupella
