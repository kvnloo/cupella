#pragma once
// Several peptides per fragment spectrum.
//
// The isolation window lets more than one precursor through. Once a match is confident, every peak its peptide can
// explain is claimed. Every further precursor that the preceding survey scan shows inside the window, with at least
// two isotopes, then becomes a new query against the peaks that are left. Claims use one score cut for targets and
// decoys alike, so the second search stays exchangeable between them.
#include "chemistry.hpp"
#include "dda_core.hpp"
#include "fragment_peaks.hpp"
#include "mzml_reader.hpp"
#include "spectrum_model.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cupella {

struct UnmixOptions {
    int min_charge = 2;
    int max_charge = 4;
    double default_half_width = 0.7;    // isolation half-width (Th) when the file does not state it
    bool phospho_losses = false;        // precursors may lose phosphoric acid
};

struct Unmixed {
    std::vector<DdaQuery> queries;
    std::vector<uint8_t> claimed;       // per peak of the run: explained by the confident peptide, or left by a further precursor
    std::vector<float> left;            // per spectrum: share of its ion current that the confident peptide does not explain
};

namespace unmix_detail {

// For every fragment spectrum the index of the preceding (or the following) survey scan at the same ion mobility voltage, or -1.
inline std::vector<int32_t> adjacent_survey(const SpectraRun& run, bool following = false) {
    std::vector<int32_t> survey(static_cast<size_t>(run.n_spectra), -1);
    std::vector<std::pair<float, int32_t>> last;            // by voltage
    for (int64_t i = 0; i < run.n_spectra; ++i) {
        const size_t s = static_cast<size_t>(following ? run.n_spectra - 1 - i : i);
        const float voltage = SurveyScans::voltage_of(run, s);
        auto at = std::find_if(last.begin(), last.end(), [&](const auto& l) { return SurveyScans::same(l.first, voltage); });
        if (run.ms_level[s] != 1) survey[s] = at == last.end() ? -1 : at->second;
        else if (at == last.end()) last.emplace_back(voltage, static_cast<int32_t>(s));
        else at->second = static_cast<int32_t>(s);
    }
    return survey;
}

// Survey peaks around one isolation window.
struct Window {
    const double* mz = nullptr;
    const float* intensity = nullptr;
    int64_t n = 0;          // peaks of the whole survey scan
    int64_t first = 0;      // window = [first, last)
    int64_t last = 0;

    Window(const SpectraRun& run, int32_t survey, int64_t spectrum, double default_half_width) {
        const size_t s = static_cast<size_t>(spectrum), v = static_cast<size_t>(survey);
        mz = run.mz.data() + run.offsets[v];
        intensity = run.intensity.data() + run.offsets[v];
        n = run.offsets[v + 1] - run.offsets[v];
        double lo = run.iso_lower[s], hi = run.iso_upper[s];
        if (!std::isfinite(lo) || !std::isfinite(hi) || !(hi > lo)) {
            lo = run.precursor_mz[s] - default_half_width;
            hi = run.precursor_mz[s] + default_half_width;
        }
        first = std::lower_bound(mz, mz + n, lo) - mz;
        last = std::upper_bound(mz, mz + n, hi) - mz;
    }
    inline int64_t strongest_near(double at, double tol_ppm) const noexcept {
        const double w = at * tol_ppm * 1e-6;
        int64_t best = -1;
        for (int64_t p = std::lower_bound(mz, mz + n, at - w) - mz; p < n && mz[p] <= at + w; ++p) {
            const float iv = intensity[p];
            if (!std::isfinite(iv) || !(iv > 0.0f)) continue;
            if (best < 0 || iv > intensity[best]) best = p;
        }
        return best;
    }
    inline double signal() const noexcept {
        double s = 0.0;
        for (int64_t p = first; p < last; ++p) {
            const double v = static_cast<double>(intensity[p]);
            if (std::isfinite(v) && v > 0.0) s += v;
        }
        return s;
    }
};

inline double isotope_mz(double mono, int k, int charge) noexcept { return mono + k * MASS_C13_DIFF / charge; }

// Monoisotopic m/z of the envelope that contains survey peak p: the start whose first three isotopes follow the
// averagine envelope best. It may lie outside the isolation window. The peak is taken for the most frequent isotope of
// its peptide or the one after it: with x heavy atoms expected at this mass, isotope floor(x) is the most frequent.
inline double monoisotopic_mz(const Window& w, int64_t p, int charge, double tol_ppm) noexcept {
    double best = -1.0, mono = w.mz[p];
    const int most_frequent = static_cast<int>((w.mz[p] - MASS_PROTON) * charge * (AVERAGINE_HEAVY / AVERAGINE_MASS));
    for (int k = 0; k <= most_frequent + 1; ++k) {
        const double start = isotope_mz(w.mz[p], -k, charge);
        const auto expected = averagine_envelope3((start - MASS_PROTON) * charge);
        double dot = 0.0, norm = 0.0;
        for (int j = 0; j < 3; ++j) {
            const int64_t q = w.strongest_near(isotope_mz(start, j, charge), tol_ppm);
            const double v = q >= 0 ? static_cast<double>(w.intensity[q]) : 0.0;
            dot += v * expected[static_cast<size_t>(j)];
            norm += v * v;
        }
        const double cosine = norm > 0.0 ? dot / std::sqrt(norm) : 0.0;
        if (cosine > best) {
            best = cosine;
            const int64_t q = w.strongest_near(start, tol_ppm);
            mono = q >= 0 ? w.mz[q] : start;
        }
    }
    return mono;
}

} // namespace unmix_detail

// Share of the survey signal inside the isolation window that lies on the isotopes of each given precursor.
inline void precursor_share_cpp(const SpectraRun& run, int64_t n, const int32_t* spec, const double* mono, const int32_t* charge,
                                double tol_ppm, double default_half_width, float* out, [[maybe_unused]] int n_threads) {
    const auto survey = unmix_detail::adjacent_survey(run);
#ifdef _OPENMP
    #pragma omp parallel for num_threads(std::max(1, n_threads)) schedule(static)
#endif
    for (int64_t i = 0; i < n; ++i) {
        out[i] = 0.0f;
        const int32_t v = survey[static_cast<size_t>(spec[i])];
        if (v < 0) continue;
        const unmix_detail::Window w(run, v, spec[i], default_half_width);
        double own = 0.0;
        for (int64_t p = w.first; p < w.last; ++p) {
            const double k = std::round((w.mz[p] - mono[i]) * charge[i] / MASS_C13_DIFF);
            if (k < 0.0 || k > 8.0) continue;
            const double iv = static_cast<double>(w.intensity[p]);
            if (std::isfinite(iv) && iv > 0.0 && std::abs(unmix_detail::isotope_mz(mono[i], static_cast<int>(k), charge[i]) - w.mz[p]) <= w.mz[p] * tol_ppm * 1e-6) own += iv;
        }
        const double all = w.signal();
        out[i] = all > 0.0 ? static_cast<float>(own / all) : 0.0f;
    }
}

// `confident`: at most one match per spectrum, whose peaks are claimed. Survey errors are given as shift and half-width.
inline Unmixed unmix_spectra(const SpectraRun& run, const MatchBatch& confident, const ResidueMasses& masses, const FragmentTolerance& tol,
                             double survey_shift_ppm, double survey_tol_ppm, const UnmixOptions& opt, [[maybe_unused]] int n_threads) {
    const int64_t n = run.n_spectra;
    std::vector<int32_t> match_of(static_cast<size_t>(n), -1);
    for (int64_t i = 0; i < confident.n; ++i) match_of[static_cast<size_t>(confident.spec[i])] = static_cast<int32_t>(i);
    const auto survey = unmix_detail::adjacent_survey(run);
    Unmixed u;
    u.claimed.assign(run.mz.size(), 0);
    u.left.assign(static_cast<size_t>(n), 1.0f);
    std::vector<std::vector<DdaQuery>> found(static_cast<size_t>(n));
#ifdef _OPENMP
    #pragma omp parallel num_threads(std::max(1, n_threads))
#endif
    {
        spectrum_model::Peptide p;
        std::vector<double> explained;
        std::vector<int64_t> order;
        std::vector<uint8_t> used;
        std::vector<Interval> traces;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 128)
#endif
        for (int64_t s = 0; s < n; ++s) {
            if (run.ms_level[static_cast<size_t>(s)] != 2) continue;
            const int32_t match = match_of[static_cast<size_t>(s)];
            const bool named = match >= 0 && p.load(confident, match, masses);
            if (named) {
                // Peaks of the confident peptide: b and y ions with two isotopes and the losses of water and
                // ammonia, and what is left of its precursor.
                explained.clear();
                spectrum_model::for_each_ion(p, [&](const spectrum_model::Ion& ion) {
                    for (double delta : {0.0, MASS_C13_DIFF, 2.0 * MASS_C13_DIFF, -MASS_H2O, -MASS_NH3}) explained.push_back(tol.centre(ion.at + delta / ion.charge));
                });
                for (int k = 0; k < 4; ++k) explained.push_back(tol.centre(unmix_detail::isotope_mz(p.precursor_mz + p.moved / p.charge, k, p.charge)));
                std::sort(explained.begin(), explained.end());
                double all = 0.0, free = 0.0;
                for (int64_t q = run.offsets[static_cast<size_t>(s)]; q < run.offsets[static_cast<size_t>(s) + 1]; ++q) {
                    const double m = run.mz[static_cast<size_t>(q)], v = static_cast<double>(run.intensity[static_cast<size_t>(q)]);
                    if (!std::isfinite(m) || !std::isfinite(v) || !(v > 0.0)) continue;
                    const double w = tol.half_width(m);
                    const auto e = std::lower_bound(explained.begin(), explained.end(), m - w);
                    all += v;
                    if (e != explained.end() && *e <= m + w) u.claimed[static_cast<size_t>(q)] = 1;
                    else free += v;
                }
                u.left[static_cast<size_t>(s)] = all > 0.0 ? static_cast<float>(free / all) : 0.0f;
            }

            const int32_t v = survey[static_cast<size_t>(s)];
            if (v < 0) continue;
            const unmix_detail::Window w(run, v, s, opt.default_half_width);
            if (w.last <= w.first) continue;
            order.clear();
            for (int64_t q = w.first; q < w.last; ++q) {
                if (std::isfinite(w.mz[q]) && std::isfinite(w.intensity[q]) && w.intensity[q] > 0.0f) order.push_back(q);
            }
            std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return w.intensity[a] != w.intensity[b] ? w.intensity[a] > w.intensity[b] : a < b; });
            used.assign(static_cast<size_t>(w.n), 0);
            const auto use_envelope = [&](double mono, int charge) {
                for (int k = -1; k <= 8; ++k) {
                    const int64_t q = w.strongest_near(unmix_detail::isotope_mz(mono, k, charge), survey_tol_ppm);
                    if (q >= 0) used[static_cast<size_t>(q)] = 1;
                }
            };
            if (named) use_envelope((p.precursor_mz + p.moved / p.charge) * (1.0 + survey_shift_ppm * 1e-6), p.charge);
            auto& list = found[static_cast<size_t>(s)];
            for (int64_t q : order) {
                if (used[static_cast<size_t>(q)] != 0) continue;
                const size_t before = list.size();
                for (int z = opt.min_charge; z <= opt.max_charge; ++z) {
                    // A charge needs a second isotope as its witness.
                    if (w.strongest_near(unmix_detail::isotope_mz(w.mz[q], 1, z), survey_tol_ppm) < 0 && w.strongest_near(unmix_detail::isotope_mz(w.mz[q], -1, z), survey_tol_ppm) < 0) continue;
                    const double mono = unmix_detail::monoisotopic_mz(w, q, z, survey_tol_ppm);
                    bool known = false;
                    for (const DdaQuery& e : list) known |= e.charge == z && std::abs(e.precursor_mz - mono) <= mono * survey_tol_ppm * 1e-6;
                    if (!known) list.push_back(DdaQuery{static_cast<int32_t>(s), z, mono});
                }
                for (size_t k = before; k < list.size(); ++k) use_envelope(list[k].precursor_mz, list[k].charge);
            }
            traces.clear();
            for (const DdaQuery& e : list) add_precursor_traces(e.precursor_mz, e.charge, opt.phospho_losses, tol, traces);
            const double *first = run.mz.data() + run.offsets[static_cast<size_t>(s)], *last = run.mz.data() + run.offsets[static_cast<size_t>(s) + 1];
            for (const Interval& r : traces)
                for (const double* q = std::lower_bound(first, last, r.lo); q != last && *q <= r.hi; ++q) u.claimed[static_cast<size_t>(q - run.mz.data())] = 1;
        }
    }
    size_t total = 0;
    for (const auto& f : found) total += f.size();
    u.queries.reserve(total);
    for (const auto& f : found) u.queries.insert(u.queries.end(), f.begin(), f.end());
    return u;
}

// One spectrum per entry of `spec`, holding only its unclaimed peaks (for site localisation of a further peptide).
inline SpectraRun unclaimed_spectra(const SpectraRun& run, const std::vector<int32_t>& spec, const uint8_t* claimed) {
    SpectraRun r;
    r.offsets.push_back(0);
    std::vector<int32_t> old_to_new(static_cast<size_t>(run.n_spectra), -1);
    for (size_t k = 0; k < spec.size(); ++k) {
        int32_t oi = spec[k];
        if (oi >= 0 && static_cast<int64_t>(oi) < run.n_spectra && old_to_new[static_cast<size_t>(oi)] < 0) {
            old_to_new[static_cast<size_t>(oi)] = static_cast<int32_t>(k);
        }
    }
    for (int32_t i : spec) {
        const size_t s = static_cast<size_t>(i);
        for (int64_t p = run.offsets[s]; p < run.offsets[s + 1]; ++p) {
            if (claimed[p] != 0) continue;
            r.mz.push_back(run.mz[static_cast<size_t>(p)]);
            r.intensity.push_back(run.intensity[static_cast<size_t>(p)]);
        }
        r.offsets.push_back(static_cast<int64_t>(r.mz.size()));
        r.scan_num.push_back(run.scan_num[s]);
        r.ms_level.push_back(run.ms_level[s]);
        r.rt_min.push_back(run.rt_min[s]);
        r.precursor_mz.push_back(run.precursor_mz[s]);
        r.iso_target.push_back(run.iso_target[s]);
        r.iso_lower.push_back(run.iso_lower[s]);
        r.iso_upper.push_back(run.iso_upper[s]);
        r.precursor_charge.push_back(run.precursor_charge[s]);
        if (!run.faims_cv.empty()) r.faims_cv.push_back(run.faims_cv[s]);
        int32_t orig_p = (s < run.parent_spec_idx.size()) ? run.parent_spec_idx[s] : -1;
        int32_t new_p = (orig_p >= 0 && static_cast<int64_t>(orig_p) < run.n_spectra) ? old_to_new[static_cast<size_t>(orig_p)] : -1;
        if (new_p == static_cast<int32_t>(r.n_spectra)) new_p = -1;
        r.parent_spec_idx.push_back(new_p);
        ++r.n_spectra;
    }
    return r;
}

} // namespace cupella
