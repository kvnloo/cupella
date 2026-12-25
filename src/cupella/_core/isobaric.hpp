#pragma once
// Signals that tell whose the reporter ions of isobaric labels are: ions of a fragment spectrum at given places, and what the
// survey scans around it show of its isolation window.
#include "mzml_reader.hpp"
#include "unmix.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cupella {

// Summed intensity of spectrum spec[i] between lo and hi (n x ranges).
inline void intensity_between(const SpectraRun& run, int64_t n, const int32_t* spec, int64_t ranges, const double* lo, const double* hi, double* out,
                              [[maybe_unused]] int n_threads) {
#ifdef _OPENMP
    #pragma omp parallel for num_threads(std::max(1, n_threads)) schedule(static)
#endif
    for (int64_t i = 0; i < n; ++i) {
        const size_t s = static_cast<size_t>(spec[i]);
        const double *const mz = run.mz.data(), *const a = mz + run.offsets[s], *const b = mz + run.offsets[s + 1];
        for (int64_t k = i * ranges; k < (i + 1) * ranges; ++k) {
            double sum = 0.0;
            for (const double* p = std::lower_bound(a, b, lo[k]); p < b && *p <= hi[k]; ++p) {
                const double v = static_cast<double>(run.intensity[static_cast<size_t>(p - mz)]);
                if (std::isfinite(v) && v > 0.0) sum += v;
            }
            out[k] = sum;
        }
    }
}

// Three signals per spectrum in its isolation window, interpolated between the survey scans before and after it (n x 3, NaN without any): on the
// isotopes of its precursor (at least the threshold of the scan), all other, and what may hide below the threshold: as many peaks per Th as
// the scan has nearby, each as strong as the weakest of these.
inline void window_signals(const SpectraRun& run, int64_t n, const int32_t* spec, const double* mono, const int32_t* charge, double tol_ppm,
                           double default_half_width, double* out, [[maybe_unused]] int n_threads) {
    constexpr double kNear = 10.0;      // Th on either side of the window
    const auto before = unmix_detail::adjacent_survey(run), after = unmix_detail::adjacent_survey(run, true);
#ifdef _OPENMP
    #pragma omp parallel for num_threads(std::max(1, n_threads)) schedule(static)
#endif
    for (int64_t i = 0; i < n; ++i) {
        const size_t s = static_cast<size_t>(spec[i]);
        double sum[3] = {0.0, 0.0, 0.0}, weight = 0.0;
        for (const int32_t v : {before[s], after[s]}) {
            if (v < 0) continue;
            const unmix_detail::Window w(run, v, spec[i], default_half_width);
            double lo = run.iso_lower[s], hi = run.iso_upper[s];
            if (!std::isfinite(lo) || !std::isfinite(hi) || !(hi > lo)) {
                lo = run.precursor_mz[s] - default_half_width;
                hi = run.precursor_mz[s] + default_half_width;
            }
            double weakest = std::numeric_limits<double>::infinity(), peaks = 0.0;
            for (int64_t p = std::lower_bound(w.mz, w.mz + w.n, lo - kNear) - w.mz; p < w.n && w.mz[p] <= hi + kNear; ++p) {
                const double x = static_cast<double>(w.intensity[p]);
                if (!std::isfinite(x) || !(x > 0.0)) continue;
                weakest = std::min(weakest, x);
                peaks += 1.0;
            }
            if (!(peaks > 0.0)) continue;
            double own = 0.0;
            for (int64_t p = w.first; p < w.last; ++p) {
                const double x = static_cast<double>(w.intensity[p]), k = std::round((w.mz[p] - mono[i]) * charge[i] / MASS_C13_DIFF);
                if (k >= 0.0 && k <= 8.0 && std::isfinite(x) && x > 0.0 && std::abs(unmix_detail::isotope_mz(mono[i], static_cast<int>(k), charge[i]) - w.mz[p]) <= w.mz[p] * tol_ppm * 1e-6) own += x;
            }
            const double near = 1.0 / std::max(1e-3, std::abs(static_cast<double>(run.rt_min[static_cast<size_t>(v)]) - static_cast<double>(run.rt_min[s])));
            sum[0] += near * std::max(own, weakest);
            sum[1] += near * std::max(0.0, w.signal() - own);
            sum[2] += near * weakest * peaks * (hi - lo) / (hi - lo + 2.0 * kNear);
            weight += near;
        }
        for (int k = 0; k < 3; ++k) out[3 * i + k] = weight > 0.0 ? sum[k] / weight : std::numeric_limits<double>::quiet_NaN();
    }
}

} // namespace cupella
