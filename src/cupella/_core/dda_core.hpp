#pragma once
#include "chemistry.hpp"
#include "mzml_reader.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cupella {

struct PsmHit {
    int32_t spec_idx = -1;
    int32_t scan_num = 0;
    int32_t pf_idx = -1;
    int32_t pair_id = -1;
    int32_t decoy_rank = 0;
    int32_t orig_pep_id = -1;
    int32_t seq_idx = -1;
    int8_t  mod_pos[2] = {-1, -1};
    uint8_t mod_type[2] = {0, 0};
    uint8_t n_mods = 0;
    uint8_t missed = 0;
    int8_t  charge = 2;
    int8_t  isotope_err = 0;
    uint8_t rank = 0;           // 0 = best overall, 1.. = runner-ups
    float   rt_min = 0.0f;
    double  exp_mz = 0.0;
    double  calc_mass = 0.0;
    double  pre_ppm = 0.0;
    double  pre_da = 0.0;
    // Physics-grounded dimensionless features
    double  hyperscore = 0.0;
    double  poisson_ll = 0.0;
    double  xcorr = 0.0;
    double  xcorr_z = 0.0;
    double  delta_xcorr = 0.0;
    double  nl_xcorr = 0.0;
    double  comb_score = 0.0;
    double  delta_next = 0.0;
    double  delta_poisson = 0.0;
    double  matched_int_frac = 0.0;
    double  sqrt_cosine = 0.0;
    double  series_cont = 0.0;
    double  max_run = 0.0;
    double  n_b = 0.0;
    double  n_y = 0.0;
    double  n_b2 = 0.0;
    double  n_y2 = 0.0;
    double  n_theo = 0.0;
    double  frag_rms_err = 0.0; // normalized by tolerance (dimensionless in [0, 1])
    double  frag_mass_ll = 0.0; // continuous fragment-mass log-Bayes-factor sum
    double  frag_med_ppm = 0.0; // raw signed median residual ppm (for calibration)
    double  frag_med_da = 0.0;  // raw signed median residual Da (for ITMS calibration)
    double  frag_mad_ppm = 0.0; // individual-fragment median |err - med| ppm
    double  frag_mad_da = 0.0;  // individual-fragment median |err - med| Da
    double  ms1_iso_cos = 0.0;
    double  ms1_ppm = 0.0;
    double  ms1_log_int = 0.0;  // log1p(MS1 XIC integrated area in intensity*seconds)
    double  ms1_apex_dt = 0.0;  // |rt_apex - rt_ms2| in minutes
    // Per-spectrum null distribution moments (all candidates scored on this spectrum)
    double  spec_cand_count = 0.0;
    double  spec_score_mean = 0.0;
    double  spec_score_std = 0.0;
    double  spec_score_max2 = 0.0;
};

namespace detail {

// Binary search for highest-intensity peak within [target_mz - tol_da, target_mz + tol_da]
inline int64_t find_best_peak(
    const double* mz,
    const float* inten,
    int64_t lo,
    int64_t hi,
    double target_mz,
    double tol_da
) {
    if (lo >= hi) return -1;
    double left_mz = target_mz - tol_da;
    double right_mz = target_mz + tol_da;
    const double* it = std::lower_bound(mz + lo, mz + hi, left_mz);
    int64_t idx = it - mz;
    int64_t best = -1;
    float best_i = -1.0f;
    while (idx < hi && mz[idx] <= right_mz) {
        if (inten[idx] > best_i) {
            best_i = inten[idx];
            best = idx;
        }
        ++idx;
    }
    return best;
}

// O(1) cell-indexed peak lookup (1.0 Da cells over [0, IDX_SZ))
constexpr int DDA_IDX_SZ = 4096;

inline int clamp_bin(double val, int n_bins) noexcept {
    const double hi = static_cast<double>(n_bins - 1);
    const double clamped = (val > 0.0) ? ((val < hi) ? val : hi) : 0.0;
    return static_cast<int>(clamped);
}

inline int in_range_bin(double val, int n_bins) noexcept {
    if (!(val >= 0.0) || val >= static_cast<double>(n_bins)) return -1;
    return static_cast<int>(val);
}

inline int find_best_indexed(
    const double* mz,
    const float* val,
    const int32_t* cell_off,
    double target_mz,
    double tol_da
) {
    const double left_mz = target_mz - tol_da;
    const double right_mz = target_mz + tol_da;
    if (!(right_mz >= 0.0 && left_mz < static_cast<double>(DDA_IDX_SZ))) [[unlikely]] return -1;
    const int c_lo = (left_mz > 0.0) ? static_cast<int>(left_mz) : 0;
    const int c_hi = (right_mz < static_cast<double>(DDA_IDX_SZ)) ? static_cast<int>(right_mz) : (DDA_IDX_SZ - 1);
    int i_lo = cell_off[c_lo];
    int i_hi = cell_off[c_hi + 1];
    int best = -1;
    float best_v = -1.0f;
    for (int i = i_lo; i < i_hi; ++i) {
        double m = mz[i];
        if (m < left_mz) continue;
        if (m > right_mz) break;
        if (val[i] > best_v) {
            best_v = val[i];
            best = i;
        }
    }
    return best;
}

inline void build_cell_index(const double* mz, int n, int32_t* cell_off) {
    int p = 0;
    for (int c = 0; c < DDA_IDX_SZ; ++c) {
        cell_off[c] = p;
        double edge = static_cast<double>(c + 1);
        if (c == DDA_IDX_SZ - 1) {
            p = n;
        } else {
            while (p < n && mz[p] < edge) ++p;
        }
    }
    cell_off[DDA_IDX_SZ] = n;
}

// Integrate MS1 XIC peak area around MS2 retention time via local hill-climb + valley peak-following.
// Eliminates DDA trigger-shoulder intensity compression while avoiding jumping across valleys onto
// co-eluting isobaric interferences.
inline void integrate_ms1_xic(
    const SpectraRun& run,
    const std::vector<int32_t>& ms1_indices,
    const std::vector<float>& ms1_rts,
    int32_t nearest_pos,
    float rt_ms2,
    double mono_mz,
    int32_t charge,
    double neutral_mass,
    double pre_tol_ppm,
    double& out_cos,
    double& out_ppm,
    double& out_log_area,
    double& out_apex_dt
) {
    out_cos = 0.0;
    out_ppm = 0.0;
    out_log_area = 0.0;
    out_apex_dt = 0.0;
    const int n_ms1 = static_cast<int>(ms1_indices.size());
    if (n_ms1 == 0 || nearest_pos < 0 || nearest_pos >= n_ms1 || charge <= 0 || mono_mz <= 0.0) return;

    constexpr float WIN_HALF_MIN = 0.75f;
    constexpr int MAX_HALF_SCANS = 80;
    int j_lo = std::max(0, nearest_pos - MAX_HALF_SCANS);
    int j_hi = std::min(n_ms1 - 1, nearest_pos + MAX_HALF_SCANS);
    while (j_lo < nearest_pos && (rt_ms2 - ms1_rts[static_cast<size_t>(j_lo)]) > WIN_HALF_MIN) ++j_lo;
    while (j_hi > nearest_pos && (ms1_rts[static_cast<size_t>(j_hi)] - rt_ms2) > WIN_HALF_MIN) --j_hi;
    const int W = j_hi - j_lo + 1;
    if (W <= 0) return;
    const int c0 = nearest_pos - j_lo;

    constexpr int MAX_W = 2 * MAX_HALF_SCANS + 1;
    double m0[MAX_W], m1[MAX_W], m2[MAX_W], ppm0[MAX_W], sig[MAX_W], sm[MAX_W];
    float rts[MAX_W];

    auto theo = averagine_envelope3(neutral_mass);
    double theo1_ratio = theo[1] / std::max(1e-6, theo[0]);
    double step = MASS_C13_DIFF / static_cast<double>(charge);

    for (int i = 0; i < W; ++i) {
        int pos = j_lo + i;
        rts[i] = ms1_rts[static_cast<size_t>(pos)];
        int32_t sidx = ms1_indices[static_cast<size_t>(pos)];
        int64_t lo = run.offsets[static_cast<size_t>(sidx)];
        int64_t hi = run.offsets[static_cast<size_t>(sidx + 1)];
        double v0 = 0.0, v1 = 0.0, v2 = 0.0, ep = 0.0;
        if (lo < hi) {
            double tmz0 = mono_mz;
            double tol0 = std::max(0.002, tmz0 * pre_tol_ppm * 1e-6);
            int64_t p0 = find_best_peak(run.mz.data(), run.intensity.data(), lo, hi, tmz0, tol0);
            if (p0 >= 0) {
                v0 = static_cast<double>(run.intensity[static_cast<size_t>(p0)]);
                ep = 1e6 * (run.mz[static_cast<size_t>(p0)] - tmz0) / tmz0;
            }
            double tmz1 = mono_mz + step;
            double tol1 = std::max(0.002, tmz1 * pre_tol_ppm * 1e-6);
            int64_t p1 = find_best_peak(run.mz.data(), run.intensity.data(), lo, hi, tmz1, tol1);
            if (p1 >= 0) v1 = static_cast<double>(run.intensity[static_cast<size_t>(p1)]);
            double tmz2 = mono_mz + 2.0 * step;
            double tol2 = std::max(0.002, tmz2 * pre_tol_ppm * 1e-6);
            int64_t p2 = find_best_peak(run.mz.data(), run.intensity.data(), lo, hi, tmz2, tol2);
            if (p2 >= 0) v2 = static_cast<double>(run.intensity[static_cast<size_t>(p2)]);
        }
        m0[i] = v0; m1[i] = v1; m2[i] = v2; ppm0[i] = ep;
        // Averagine-bounded M0 + M1 suppresses co-eluting M+1 interference at low abundance
        double v1_eff = (v0 > 0.0) ? std::min(v1, v0 * theo1_ratio * 2.0) : 0.0;
        sig[i] = v0 + v1_eff;
    }

    // 3-point triangular smoothing [0.25, 0.5, 0.25] for stable apex/valley detection
    for (int i = 0; i < W; ++i) {
        double l = (i > 0) ? sig[i - 1] : sig[i];
        double r = (i + 1 < W) ? sig[i + 1] : sig[i];
        sm[i] = 0.25 * l + 0.5 * sig[i] + 0.25 * r;
    }

    // Seed apex search at c0 (or nearest nonzero scan within +-0.12 min if trigger fell in a 1-scan dropout)
    int seed = c0;
    if (sm[seed] <= 0.0) {
        double best_d = 1e9;
        for (int i = 0; i < W; ++i) {
            if (sm[i] > 0.0) {
                double d = std::abs(static_cast<double>(rts[i] - rt_ms2));
                if (d <= 0.12 && d < best_d) {
                    best_d = d;
                    seed = i;
                }
            }
        }
    }
    if (sm[seed] <= 0.0) {
        // Fallback: check if M+1 alone exists at nearest scan (for isotope cosine feature only)
        double sum_raw = m0[c0] + m1[c0] + m2[c0];
        if (sum_raw > 0.0) {
            double nobs = std::sqrt(m0[c0]*m0[c0] + m1[c0]*m1[c0] + m2[c0]*m2[c0]);
            if (nobs > 0.0) out_cos = (m0[c0]*theo[0] + m1[c0]*theo[1] + m2[c0]*theo[2]) / nobs;
        }
        return;
    }

    // Climb uphill both left and right from seed (up to +-0.30 min), allowing tiny <=10% jitter
    auto climb = [&](int dir) -> int {
        int cur = seed;
        int best = seed;
        double best_v = sm[seed];
        while (true) {
            int nxt = cur + dir;
            if (nxt < 0 || nxt >= W) break;
            if (std::abs(rts[nxt] - rt_ms2) > 0.30f) break;
            if (sm[nxt] <= 0.0) break;
            if (sm[nxt] >= best_v) {
                best_v = sm[nxt];
                best = nxt;
                cur = nxt;
            } else if (sm[nxt] >= 0.88 * best_v) {
                cur = nxt;
            } else {
                break;
            }
        }
        return best;
    };
    int a_l = climb(-1);
    int a_r = climb(+1);
    int apex = (sm[a_r] >= sm[a_l]) ? a_r : a_l;
    double apex_v = sm[apex];

    // Walk downhill left and right to chromatographic peak boundaries (valley or baseline)
    int pk_l = apex;
    double min_l = apex_v;
    int zeros_l = 0;
    for (int i = apex - 1; i >= 0; --i) {
        if (sig[i] <= 0.0) ++zeros_l; else zeros_l = 0;
        if (zeros_l >= 2) break;
        if (sm[i] < min_l) min_l = sm[i];
        if (sm[i] > 1.25 * min_l && min_l < 0.75 * apex_v) break;
        pk_l = i;
        if (sm[i] < 0.015 * apex_v) break;
    }
    int pk_r = apex;
    double min_r = apex_v;
    int zeros_r = 0;
    for (int i = apex + 1; i < W; ++i) {
        if (sig[i] <= 0.0) ++zeros_r; else zeros_r = 0;
        if (zeros_r >= 2) break;
        if (sm[i] < min_r) min_r = sm[i];
        if (sm[i] > 1.25 * min_r && min_r < 0.75 * apex_v) break;
        pk_r = i;
        if (sm[i] < 0.015 * apex_v) break;
    }

    // Trapezoidal area in intensity * seconds over [pk_l, pk_r]
    double area = 0.0;
    if (pk_l < pk_r) {
        for (int i = pk_l; i < pk_r; ++i) {
            double dt_s = std::max(0.0, static_cast<double>(rts[i + 1] - rts[i]) * 60.0);
            area += 0.5 * (sig[i] + sig[i + 1]) * dt_s;
        }
    }
    if (area <= 0.0) {
        double dt_s = 1.0;
        if (apex > 0 && apex + 1 < W) dt_s = 0.5 * static_cast<double>(rts[apex + 1] - rts[apex - 1]) * 60.0;
        else if (apex > 0) dt_s = static_cast<double>(rts[apex] - rts[apex - 1]) * 60.0;
        else if (apex + 1 < W) dt_s = static_cast<double>(rts[apex + 1] - rts[apex]) * 60.0;
        area = sig[apex] * std::max(0.05, dt_s);
    }
    out_log_area = std::log1p(std::max(0.0, area));
    out_apex_dt = std::abs(static_cast<double>(rts[apex] - rt_ms2));

    // Apex isotope cosine & M0 ppm averaged over [apex-1, apex+1] (restricted to [pk_l, pk_r])
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, wp = 0.0, sp = 0.0;
    int e_lo = std::max(pk_l, apex - 1);
    int e_hi = std::min(pk_r, apex + 1);
    for (int i = e_lo; i <= e_hi; ++i) {
        s0 += m0[i]; s1 += m1[i]; s2 += m2[i];
        if (m0[i] > 0.0) { sp += m0[i] * ppm0[i]; wp += m0[i]; }
    }
    if (wp > 0.0) out_ppm = sp / wp;
    double nobs = std::sqrt(s0*s0 + s1*s1 + s2*s2);
    if (nobs > 0.0) {
        out_cos = (s0*theo[0] + s1*theo[1] + s2*theo[2]) / nobs;
    }
}

// Strictly label-free deterministic tie-break hash (never touches decoy_rank, seq_idx, or pf_idx).
// Strict mathematical upper bound on ln(x) for finite x > 0:
// Writing x = m * 2^e with m in [1, 2), ln(m) <= m - 1 (exact concavity of ln).
// Adds a tiny +1e-5 guard against IEEE-754 float32 rounding. Zero branches, 4 integer ops.
inline double fast_log_ub(double x) {
    float xf = static_cast<float>(x);
    if (!(xf > 0.0f) || xf >= 1e30f) return std::log(std::max(1e-30, x));
    uint32_t bits = 0;
    std::memcpy(&bits, &xf, sizeof(bits));
    int e = static_cast<int>((bits >> 23) & 0xFFU) - 127;
    uint32_t mbits = (bits & 0x007FFFFFU) | 0x3F800000U;
    float m = 1.0f;
    std::memcpy(&m, &mbits, sizeof(m));
    return static_cast<double>(e) * 0.6931471805599453 + static_cast<double>(m - 1.0f) + 1e-5;
}

inline uint64_t label_free_cand_hash(
    const Peptidoform& pf,
    std::string_view seq,
    int8_t charge,
    int8_t iso_err
) {
    uint64_t h = fnv1a_64(seq);
    uint64_t p = static_cast<uint64_t>(static_cast<uint32_t>(pf.pair_id));
    uint64_t meta = static_cast<uint64_t>(static_cast<uint8_t>(charge))
                  | (static_cast<uint64_t>(static_cast<uint8_t>(iso_err)) << 8)
                  | (static_cast<uint64_t>(pf.n_mods) << 16)
                  | (static_cast<uint64_t>(pf.mod_type[0]) << 24)
                  | (static_cast<uint64_t>(static_cast<uint8_t>(pf.mod_pos[0])) << 32)
                  | (static_cast<uint64_t>(pf.mod_type[1]) << 40)
                  | (static_cast<uint64_t>(static_cast<uint8_t>(pf.mod_pos[1])) << 48);
    h ^= splitmix64(p);
    h ^= splitmix64(meta);
    return splitmix64(h);
}

} // namespace detail

// Score all MS2 spectra against DigestDB using exact precursor-mass binary search.
// Unified zero-tuning, resolution-agnostic pipeline:
//   1. Removes residual precursor (+M+1/+M+2) and primary H2O/NH3 neutral-loss peaks.
//   2. Computes continuous ±75 Da background-subtracted XCorr (xcorr, Bennett-Chernoff tail log-surprise xcorr_z)
//      on 100-Da-normalized sqrt-intensity peaks via O(1) prefix sums.
//   3. Applies occupancy-bounded per-100-Da denoising (2*tol*K/100 <= 0.10) for hyperscore & Poisson-LLR
//      (suppresses low-res ITMS baseline noise grass while retaining all peaks on high-res FTMS/TOF).
//   4. Combines fragment score with continuous Student-t precursor mass LL, fragment-mass Bayes factor,
//      and empirical isotope-error log-prior for top-K selection.
//   5. Integrates MS1 XIC peak area for retained hits.
// Disjoint-slice parallel over spectra: 1t == Nt byte-identical!
inline std::vector<PsmHit> search_dda(
    const SpectraRun& run,
    const DigestDB& db,
    double pre_tol_ppm,
    double pre_shift_ppm,
    double frag_tol_ppm,
    double frag_tol_da,
    double frag_shift_ppm,
    double frag_shift_da,
    int min_iso_err,
    int max_iso_err,
    int min_charge,
    int max_charge,
    int top_k_per_spec,
    bool static_carbam_c,
    bool include_phospho_nl,
    int n_threads = 0,
    double pre_sigma_ppm = 0.0,
    double frag_sigma_ppm = 0.0,
    double frag_sigma_da = 0.0,
    std::array<double, 4> iso_log_prior = {0.0, 0.0, 0.0, 0.0},
    int max_spectra = 0,
    bool compute_ms1 = true
) {
    (void)static_carbam_c;
    const auto& aa = db.aa_table;
    const double static_nterm_mass = db.static_nterm_mass;
    const double static_cterm_mass = db.static_cterm_mass;
    const auto& vm_mass = db.var_mod_mass;
    const int64_t n_spec = run.n_spectra;
    const int64_t n_pf = static_cast<int64_t>(db.peptidoforms.size());
    if (n_spec == 0 || n_pf == 0) return {};

    std::vector<int32_t> ms1_indices;
    std::vector<float> ms1_rts;
    std::vector<int32_t> all_ms2;
    for (int64_t i = 0; i < n_spec; ++i) {
        if (run.ms_level[static_cast<size_t>(i)] == 1) {
            ms1_indices.push_back(static_cast<int32_t>(i));
            ms1_rts.push_back(run.rt_min[static_cast<size_t>(i)]);
        } else if (run.ms_level[static_cast<size_t>(i)] == 2) {
            all_ms2.push_back(static_cast<int32_t>(i));
        }
    }
    if (all_ms2.empty()) return {};
    if (ms1_rts.size() > 1) {
        auto rt_less = [](float a, float b) noexcept {
            const bool na = std::isnan(a), nb = std::isnan(b);
            if (na != nb) return !na;
            return a < b;
        };
        if (!std::is_sorted(ms1_rts.begin(), ms1_rts.end(), rt_less)) {
            std::stable_sort(ms1_indices.begin(), ms1_indices.end(), [&](int32_t a, int32_t b) {
                return rt_less(run.rt_min[static_cast<size_t>(a)], run.rt_min[static_cast<size_t>(b)]);
            });
            for (size_t i = 0; i < ms1_indices.size(); ++i) {
                ms1_rts[i] = run.rt_min[static_cast<size_t>(ms1_indices[i])];
            }
        }
    }

    std::vector<int32_t> ms2_indices;
    if (max_spectra > 0 && static_cast<int64_t>(all_ms2.size()) > max_spectra) {
        size_t step = std::max<size_t>(1, all_ms2.size() / static_cast<size_t>(max_spectra));
        ms2_indices.reserve(all_ms2.size() / step + 1);
        for (size_t i = 0; i < all_ms2.size(); i += step) ms2_indices.push_back(all_ms2[i]);
    } else {
        ms2_indices.swap(all_ms2);
    }
    const int64_t n_ms2 = static_cast<int64_t>(ms2_indices.size());
    if (n_ms2 == 0) return {};

    const bool use_pre_ll = (pre_sigma_ppm > 0.0);
    const double pre_sig_eff = std::max(0.8, pre_sigma_ppm);
    const double inv_pre_sig_eff = 1.0 / pre_sig_eff;
    const bool use_frag_ll = (frag_sigma_ppm > 0.0 || frag_sigma_da > 0.0);
    constexpr double SQRT_2_OVER_PI = 0.7978845608028654;
    const double sh_scale = 1.0 + frag_shift_ppm * 1e-6;
    const double frag_ppm_scale = frag_tol_ppm * 1e-6;
    const bool tbl_shift_ok = (!db.has_neg_mod) && (std::abs(frag_shift_da) < 0.9 && std::abs(frag_shift_ppm) < 5000.0);

    // Precomputed lgamma(n+1) table and Student-t(df=4) precursor LL LUT
    static const std::array<double, 4097> log_cell_tbl = []() {
        std::array<double, 4097> t{};
        t[0] = 0.0;
        for (int i = 1; i <= 4096; ++i) t[static_cast<size_t>(i)] = std::log(static_cast<double>(i));
        return t;
    }();
    static const std::array<double, 4097> inv_cell_tbl = []() {
        std::array<double, 4097> t{};
        t[0] = 1.0;
        for (int i = 1; i <= 4096; ++i) t[static_cast<size_t>(i)] = 1.0 / static_cast<double>(i);
        return t;
    }();
    static const std::array<double, 128> lgamma_tbl = []() {
        std::array<double, 128> t{};
        for (int i = 0; i < 128; ++i) t[static_cast<size_t>(i)] = std::lgamma(static_cast<double>(i + 1));
        return t;
    }();
    static constexpr int PRE_LUT_N = 256;
    static constexpr double PRE_LUT_MAX = 12.0;
    static constexpr double PRE_LUT_SCALE = static_cast<double>(PRE_LUT_N - 1) / PRE_LUT_MAX;
    static const std::array<double, PRE_LUT_N> ll_pre_lut = []() {
        std::array<double, PRE_LUT_N> t{};
        for (int i = 0; i < PRE_LUT_N; ++i) {
            double pz = static_cast<double>(i) / PRE_LUT_SCALE;
            t[static_cast<size_t>(i)] = -2.5 * std::log1p(0.25 * pz * pz);
        }
        return t;
    }();

    // Fixed-point 1/2^19 Da tables for rank-0-exact L2-resident 1/128-Da (0.0078125 Da) packed upper-bound score table
    constexpr int TBL_SCALE = 128;
    constexpr int TBL_SHIFT = 12; // 128 * 2^12 = 524288 = 2^19
    constexpr double FP_SCALE = static_cast<double>(TBL_SCALE << TBL_SHIFT);
    constexpr int TBL_BITS = detail::DDA_IDX_SZ * TBL_SCALE; // 4096 * 128 = 524288 uint16_t (1 MB per thread)
    constexpr double W_QUANT = 32.0;                         // low byte: ceil((0.30*info*w_int + 0.35*fmass_ub) * 32)
    constexpr double INV_W_QUANT = 1.0 / W_QUANT;
    constexpr double Y_QUANT = 250.0;                        // high byte: ceil(cln_y * 250)
    constexpr double INV_Y_QUANT = 1.0 / Y_QUANT;

    uint32_t aa_fp[128] = {};
    uint32_t mod_fp[256] = {};
    uint32_t nterm_fp = 0U;
    uint32_t h_fp = 0U, h2_fp = 0U, h2o_h_fp = 0U;
    const double sh_fp_scale = sh_scale * FP_SCALE;
    const double y_fp_off = (MASS_PROTON * sh_scale + frag_shift_da) * FP_SCALE + 0.5;
    const double y2_fp_off = (2.0 * MASS_PROTON * sh_scale + 2.0 * frag_shift_da) * FP_SCALE + 0.5;
    if (tbl_shift_ok) {
        for (int c = 0; c < 128; ++c) {
            if (aa[static_cast<size_t>(c)] > 0.0) {
                aa_fp[c] = static_cast<uint32_t>(std::llround(aa[static_cast<size_t>(c)] * sh_scale * FP_SCALE));
            }
        }
        for (int m = 1; m < 256; ++m) {
            if (vm_mass[static_cast<size_t>(m)] > 0.0) {
                mod_fp[m] = static_cast<uint32_t>(std::llround(vm_mass[static_cast<size_t>(m)] * sh_scale * FP_SCALE));
            }
        }
        nterm_fp = static_cast<uint32_t>(std::llround(static_nterm_mass * sh_scale * FP_SCALE));
        h_fp = static_cast<uint32_t>(std::llround((MASS_PROTON * sh_scale + frag_shift_da) * FP_SCALE));
        h2_fp = static_cast<uint32_t>(std::llround((2.0 * MASS_PROTON * sh_scale + 2.0 * frag_shift_da) * FP_SCALE));
        h2o_h_fp = static_cast<uint32_t>(std::llround(((MASS_H2O + static_cterm_mass + MASS_PROTON) * sh_scale + frag_shift_da) * FP_SCALE));
    }

    const int64_t n_mbins = static_cast<int64_t>(DigestDB::MASS_BIN_HI - DigestDB::MASS_BIN_LO);
    const double* sm_data = db.sorted_masses.data();
    const PfFast* ff_data = db.pf_fast.data();
    const char* pf_chars = db.pf_seq_chars.data();
    const bool has_mbin = (static_cast<int64_t>(db.mass_bin_off.size()) == n_mbins + 1);
    const bool has_pffast = (static_cast<int64_t>(db.pf_fast.size()) == n_pf);

    std::vector<std::vector<PsmHit>> per_spec(static_cast<size_t>(n_ms2));

#ifdef _OPENMP
    int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
    #pragma omp parallel num_threads(nt)
#else
    (void)n_threads;
#endif
    {
        struct CandScore {
            int32_t pf_idx;
            int8_t charge;
            int8_t iso_err;
            double hyperscore;
            double poisson_ll;
            double xcorr;
            double xcorr_z;
            double nl_xcorr;
            double matched_int_frac;
            double sqrt_cosine;
            double series_cont;
            double max_run;
            double n_b, n_y, n_b2, n_y2, n_theo;
            double frag_rms_err;
            double frag_mass_ll;
            double pre_ppm;
            double pre_da;
            double comb;
        };
        struct Stage1Cand {
            int32_t pi;
            float ub;
            float approx;
            int8_t z;
            int8_t iso;
        };
        struct Span {
            int lo;
            int hi;
        };
        std::vector<CandScore> cands;
        cands.reserve(256);
        struct LowCand {
            int32_t pi;
            float approx;
            uint16_t sw;
            uint16_t sy;
            int8_t z;
            int8_t iso;
            uint8_t h_prim;
            uint8_t h_cln;
        };
        std::vector<Stage1Cand> s1_cands;
        s1_cands.reserve(2048);
        std::vector<LowCand> s1_low;
        s1_low.reserve(4096);
        std::vector<Span> touched;
        touched.reserve(1024);
        std::vector<uint16_t> tbl_wy;
        if (has_pffast && tbl_shift_ok) tbl_wy.assign(TBL_BITS, 0U);
        std::vector<float> den_int_sorted;
        den_int_sorted.reserve(512);
        std::vector<size_t> kept_idx;
        kept_idx.reserve(16);
        std::vector<double> b_mass;
        std::vector<double> err_ppm;
        std::vector<double> err_da;
        b_mass.reserve(64);
        err_ppm.reserve(128);
        err_da.reserve(128);

        // Thread-local per-spectrum cleaned/normalized & denoised peak buffers
        std::vector<double> cln_mz, den_mz;
        std::vector<float>  cln_int, cln_y, den_int, den_sq;
        std::vector<uint8_t> cln_is_den;
        cln_mz.reserve(1024); cln_int.reserve(1024); cln_y.reserve(1024); cln_is_den.reserve(1024);
        den_mz.reserve(512);  den_int.reserve(512);  den_sq.reserve(512);

        constexpr int N_BINS = 40;
        constexpr double BIN_W = 100.0;
        std::vector<int> bin_pks[N_BINS];
        for (int b = 0; b < N_BINS; ++b) bin_pks[b].reserve(64);
        double bin_max_sq[N_BINS];
        int32_t bin_cnt_den[N_BINS];
        double bin_mean_w[N_BINS];
        double bin_rho[N_BINS];
        double bin_log_base[N_BINS]; // -log(2 * frag_ppm_scale * bin_rho[b])
        double bin_info[N_BINS];
        double bin_miss_pen[N_BINS];
        double bin64_var_min[64];    // strict lower bound on per-ion cell variance in each 64-Da band
        const bool const_frag_tol = (frag_tol_ppm <= 0.0);

        int32_t cln_off[detail::DDA_IDX_SZ + 1];
        int32_t den_off[detail::DDA_IDX_SZ + 1];
        double pref_y[detail::DDA_IDX_SZ + 1];
        double pref_y2[detail::DDA_IDX_SZ + 1];
        double cell_y_avg[detail::DDA_IDX_SZ];
        double cell_y2_avg[detail::DDA_IDX_SZ];
        double null_frag_z[2][64];
        double log_top_int[65];

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 32)
#endif
        for (int64_t mi = 0; mi < n_ms2; ++mi) {
            int32_t sidx = ms2_indices[static_cast<size_t>(mi)];
            int64_t lo = run.offsets[static_cast<size_t>(sidx)];
            int64_t hi = run.offsets[static_cast<size_t>(sidx + 1)];
            if (hi - lo < 6) continue;
            double pmz = run.precursor_mz[static_cast<size_t>(sidx)];
            if (pmz <= 100.0) continue;

            int32_t obs_z = run.precursor_charge[static_cast<size_t>(sidx)];
            int z_lo = (obs_z >= min_charge && obs_z <= std::max(max_charge, 6)) ? obs_z : min_charge;
            int z_hi = (obs_z >= min_charge && obs_z <= std::max(max_charge, 6)) ? obs_z : max_charge;
            if (obs_z == 1 && min_charge == 1) { z_lo = 1; z_hi = 1; }

            // Step 1: Exclude residual precursor (+M+1/+M+2) and primary H2O/NH3 neutral-loss peaks
            double tol_pmz = std::max(frag_tol_da, pmz * frag_ppm_scale);
            double exc_iso = std::max(0.01, 1.2 * tol_pmz);
            double exc_nl  = std::max(0.01, tol_pmz);
            double exc_z = (obs_z >= 1 && obs_z <= 8) ? static_cast<double>(obs_z) : 0.0;

            cln_mz.clear(); cln_int.clear();
            double max_i_raw = 0.0;
            for (int64_t p = lo; p < hi; ++p) {
                float fi = run.intensity[static_cast<size_t>(p)];
                if (fi <= 0.0f) continue;
                double m = run.mz[static_cast<size_t>(p)];
                bool drop = (std::abs(m - pmz) <= exc_iso);
                if (!drop && exc_z > 0.0) {
                    if (std::abs(m - (pmz + MASS_C13_DIFF / exc_z)) <= exc_iso ||
                        std::abs(m - (pmz + 2.0 * MASS_C13_DIFF / exc_z)) <= exc_iso ||
                        std::abs(m - (pmz - MASS_H2O / exc_z)) <= exc_nl ||
                        std::abs(m - (pmz - MASS_NH3 / exc_z)) <= exc_nl) {
                        drop = true;
                    }
                    if (!drop && include_phospho_nl && std::abs(m - (pmz - MASS_H3PO4 / exc_z)) <= exc_nl) {
                        drop = true;
                    }
                }
                if (drop) continue;
                cln_mz.push_back(m);
                cln_int.push_back(fi);
                if (static_cast<double>(fi) > max_i_raw) max_i_raw = static_cast<double>(fi);
            }
            const int n_cln = static_cast<int>(cln_mz.size());
            if (n_cln < 5 || max_i_raw <= 0.0) continue;

            // Step 2: 100-Da window sqrt-intensity normalization (with soft floor against empty-bin noise inflation)
            for (int b = 0; b < N_BINS; ++b) {
                bin_pks[b].clear();
                bin_max_sq[b] = 0.0;
                bin_cnt_den[b] = 0;
                bin_mean_w[b] = 0.5;
            }
            cln_y.resize(static_cast<size_t>(n_cln));
            for (int i = 0; i < n_cln; ++i) {
                double sq = std::sqrt(static_cast<double>(cln_int[static_cast<size_t>(i)]));
                int b = detail::clamp_bin(cln_mz[static_cast<size_t>(i)] * (1.0 / BIN_W), N_BINS);
                if (sq > bin_max_sq[b]) bin_max_sq[b] = sq;
                bin_pks[b].push_back(i);
            }
            double sq_max = std::sqrt(max_i_raw);
            double sq_floor = 0.15 * sq_max;
            double bin_inv_denom[N_BINS];
            for (int b = 0; b < N_BINS; ++b) bin_inv_denom[b] = 1.0 / std::max(bin_max_sq[b], sq_floor);

            std::memset(pref_y, 0, sizeof(pref_y));
            std::memset(pref_y2, 0, sizeof(pref_y2));
            for (int i = 0; i < n_cln; ++i) {
                double cm = cln_mz[static_cast<size_t>(i)];
                int b = detail::clamp_bin(cm * (1.0 / BIN_W), N_BINS);
                double yv = std::sqrt(static_cast<double>(cln_int[static_cast<size_t>(i)])) * bin_inv_denom[b];
                cln_y[static_cast<size_t>(i)] = static_cast<float>(yv);
                int c = detail::clamp_bin(cm, detail::DDA_IDX_SZ);
                pref_y[c + 1] += yv;
                pref_y2[c + 1] += yv * yv;
            }
            for (int c = 1; c <= detail::DDA_IDX_SZ; ++c) {
                pref_y[c] += pref_y[c - 1];
                pref_y2[c] += pref_y2[c - 1];
            }
            double mz_lo = cln_mz.front();
            double mz_hi = cln_mz.back();
            int c_act_lo = detail::clamp_bin(mz_lo - 2.0, detail::DDA_IDX_SZ);
            int c_act_hi = detail::clamp_bin(mz_hi + 2.0, detail::DDA_IDX_SZ);
            for (int c = c_act_lo; c <= c_act_hi; ++c) {
                int w_lo = std::max(0, c - 75);
                int w_hi = std::min(detail::DDA_IDX_SZ, c + 76);
                double inv_span = 1.0 / static_cast<double>(std::max(1, w_hi - w_lo));
                cell_y_avg[c] = (pref_y[w_hi] - pref_y[w_lo]) * inv_span;
                cell_y2_avg[c] = (pref_y2[w_hi] - pref_y2[w_lo]) * inv_span;
            }
            detail::build_cell_index(cln_mz.data(), n_cln, cln_off);

            // Step 3: Occupancy-bounded per-100-Da denoising (2*tol_b*K_b/100 <= 0.10)
            cln_is_den.assign(static_cast<size_t>(n_cln), 0);
            double inv_sq_max = 1.0 / sq_max;
            for (int b = 0; b < N_BINS; ++b) {
                auto& bp = bin_pks[b];
                if (bp.empty()) continue;
                double mb = (static_cast<double>(b) + 0.5) * BIN_W;
                double tol_b = std::max(frag_tol_da, mb * frag_ppm_scale);
                int k_cap = static_cast<int>(std::floor((0.10 * BIN_W) / std::max(1e-6, 2.0 * tol_b)));
                if (k_cap < 4) k_cap = 4;
                if (static_cast<int>(bp.size()) > k_cap) {
                    std::nth_element(bp.begin(), bp.begin() + k_cap, bp.end(), [&](int a, int c_idx) {
                        if (cln_int[static_cast<size_t>(a)] != cln_int[static_cast<size_t>(c_idx)]) {
                            return cln_int[static_cast<size_t>(a)] > cln_int[static_cast<size_t>(c_idx)];
                        }
                        return a < c_idx;
                    });
                    bp.resize(static_cast<size_t>(k_cap));
                }
                double sum_w = 0.0;
                for (int idx : bp) {
                    cln_is_den[static_cast<size_t>(idx)] = 1;
                    sum_w += 0.5 + 0.5 * std::sqrt(static_cast<double>(cln_int[static_cast<size_t>(idx)])) * inv_sq_max;
                }
                bin_cnt_den[b] = static_cast<int32_t>(bp.size());
                bin_mean_w[b] = sum_w / static_cast<double>(bp.size());
            }
            den_mz.clear(); den_int.clear(); den_sq.clear();
            double tic_den = 0.0;
            for (int i = 0; i < n_cln; ++i) {
                if (cln_is_den[static_cast<size_t>(i)]) {
                    den_mz.push_back(cln_mz[static_cast<size_t>(i)]);
                    den_int.push_back(cln_int[static_cast<size_t>(i)]);
                    den_sq.push_back(std::sqrt(cln_int[static_cast<size_t>(i)]));
                    tic_den += static_cast<double>(cln_int[static_cast<size_t>(i)]);
                }
            }
            for (int b = 0; b < N_BINS; ++b) {
                bin_rho[b] = (static_cast<double>(bin_cnt_den[b]) + 0.25) / BIN_W;
                bin_log_base[b] = (!const_frag_tol) ? (-std::log(std::max(1e-30, 2.0 * frag_ppm_scale * bin_rho[b]))) : 0.0;
                if (const_frag_tol) {
                    double lam = 2.0 * frag_tol_da * bin_rho[b];
                    double ph = std::clamp(-std::expm1(-std::min(lam, 50.0)), 1e-9, 0.999999);
                    bin_info[b] = -std::log(ph);
                    bin_miss_pen[b] = bin_info[b] * ph * bin_mean_w[b];
                }
            }
            const int n_den = static_cast<int>(den_mz.size());
            if (n_den < 4 || tic_den <= 0.0) continue;
            const bool same_cln_den = (n_den == n_cln);
            const int32_t* den_off_ptr = cln_off;
            if (!same_cln_den) {
                detail::build_cell_index(den_mz.data(), n_den, den_off);
                den_off_ptr = den_off;
            }

            double inv_tic = 1.0 / tic_den;
            double inv_sq_norm = 1.0 / std::sqrt(tic_den);
            double inv_max_i = 1.0 / max_i_raw;
            double mz_lo_chk = mz_lo - 1.0;
            double mz_hi_chk = mz_hi + 1.0;

            // Rank-0-exact L2-resident packed (y_q << 8 | w_q) upper-bound lookup table (1/128-Da bins)
            const double max_tol_spec = std::max(frag_tol_da, mz_hi * frag_ppm_scale);
            const bool use_tbl = (!tbl_wy.empty() && max_tol_spec <= 0.15 && mz_hi < 4090.0 && mz_lo >= 0.0);
            double min_pk_var = 1e9;
            double max_w_peak = 0.0;
            double max_y_peak = 0.0;
            double fmass_ub_term = use_frag_ll ? (0.35 * 2.5) : 0.0;
            touched.clear();
            if (use_tbl) {
                uint16_t* tp = tbl_wy.data();
                const double* cmz_p = cln_mz.data();
                const float* ci_p = cln_int.data();
                const float* cy_p = cln_y.data();
                for (int i = 0; i < n_cln; ++i) {
                    double m = cmz_p[i];
                    double tol_i = std::max(frag_tol_da, m * frag_ppm_scale);
                    double pad = tol_i * 1.002 + 0.001;
                    double ml = std::max(0.0, m - pad);
                    double mr = m + pad;
                    if (ml * static_cast<double>(TBL_SCALE) >= static_cast<double>(TBL_BITS)) continue;
                    int b_lo = detail::clamp_bin(std::floor(ml * static_cast<double>(TBL_SCALE)), TBL_BITS);
                    int b_hi = detail::clamp_bin(std::floor(mr * static_cast<double>(TBL_SCALE)), TBL_BITS);
                    uint8_t y_q = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::ceil(static_cast<double>(cy_p[i]) * Y_QUANT)), 1, 255));
                    uint8_t w_q = 0U;
                    if (cln_is_den[static_cast<size_t>(i)]) {
                        int hb0 = detail::clamp_bin(ml * (1.0 / BIN_W), N_BINS);
                        int hb1 = detail::clamp_bin(mr * (1.0 / BIN_W), N_BINS);
                        double rho_min = std::min(bin_rho[hb0], bin_rho[hb1]);
                        double tol_lo = std::max(frag_tol_da, ml * frag_ppm_scale);
                        double lam_lo = 2.0 * tol_lo * rho_min;
                        double ph_lo = std::clamp(-std::expm1(-std::min(lam_lo, 50.0)), 1e-9, 0.999999);
                        double info_ub = -std::log(ph_lo) + 1e-3;
                        double w_int = 0.5 + 0.5 * std::sqrt(static_cast<double>(ci_p[i])) * inv_sq_max;
                        double vw = 0.30 * info_ub * w_int + fmass_ub_term;
                        w_q = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::ceil(vw * W_QUANT)), 1, 255));
                        double w_eff = static_cast<double>(w_q) * INV_W_QUANT;
                        if (w_eff > max_w_peak) max_w_peak = w_eff;
                    }
                    double y_eff = static_cast<double>(y_q) * INV_Y_QUANT;
                    if (y_eff > max_y_peak) max_y_peak = y_eff;
                    for (int b = b_lo; b <= b_hi; ++b) {
                        uint16_t cur = tp[b];
                        uint8_t nw = std::max<uint8_t>(static_cast<uint8_t>(cur & 0xFFU), w_q);
                        uint8_t ny = std::max<uint8_t>(static_cast<uint8_t>(cur >> 8), y_q);
                        tp[b] = static_cast<uint16_t>((static_cast<uint16_t>(ny) << 8) | nw);
                    }
                    touched.push_back(Span{b_lo, b_hi});

                    // Strict lower bound on per-ion XCorr variance for any ion landing near this peak
                    int cl = std::clamp(static_cast<int>(ml), c_act_lo, c_act_hi);
                    int ch = std::clamp(static_cast<int>(mr), c_act_lo, c_act_hi);
                    for (int cc = cl; cc <= ch; ++cc) {
                        double c_tol = std::max(frag_tol_da, std::max(static_cast<double>(cc), ml) * frag_ppm_scale);
                        double c_tt = 2.0 * c_tol;
                        int w_lo = std::max(0, cc - 75);
                        int w_hi = std::min(detail::DDA_IDX_SZ, cc + 76);
                        double span_w = static_cast<double>(std::max(1, w_hi - w_lo));
                        double bg_c = (c_tt >= span_w) ? (pref_y[w_hi] - pref_y[w_lo]) : (c_tt * cell_y_avg[cc]);
                        double m2_c = (c_tt >= span_w) ? (pref_y2[w_hi] - pref_y2[w_lo]) : (c_tt * cell_y2_avg[cc]);
                        double vc = std::max(1e-6, m2_c - bg_c * bg_c);
                        if (vc < min_pk_var) min_pk_var = vc;
                    }
                }
                if (min_pk_var > 1e8) min_pk_var = 1e-6;
                for (int b64 = 0; b64 < 64; ++b64) {
                    int c0 = b64 * 64;
                    int c1 = std::min(detail::DDA_IDX_SZ, c0 + 64);
                    // Only bands strictly inside [mz_lo - 1, mz_hi + 1] are guaranteed to pass check_ion's range guard
                    if (static_cast<double>(c0) < std::ceil(mz_lo) || static_cast<double>(c1 - 1) > std::floor(mz_hi)) {
                        bin64_var_min[b64] = 0.0;
                        continue;
                    }
                    double vm = 1e9;
                    for (int cc = c0; cc < c1; ++cc) {
                        double c_tol = std::max(frag_tol_da, static_cast<double>(cc) * frag_ppm_scale);
                        double c_tt = 2.0 * c_tol;
                        int w_lo = std::max(0, cc - 75);
                        int w_hi = std::min(detail::DDA_IDX_SZ, cc + 76);
                        double span_w = static_cast<double>(std::max(1, w_hi - w_lo));
                        double bg_c = (c_tt >= span_w) ? (pref_y[w_hi] - pref_y[w_lo]) : (c_tt * cell_y_avg[cc]);
                        double m2_c = (c_tt >= span_w) ? (pref_y2[w_hi] - pref_y2[w_lo]) : (c_tt * cell_y2_avg[cc]);
                        double vc = std::max(1e-6, m2_c - bg_c * bg_c);
                        if (vc < vm) vm = vc;
                    }
                    bin64_var_min[b64] = (vm > 1e8) ? 0.0 : vm;
                }

                // Prefix-sum of top-h denoised intensities for exact hyperscore intensity upper bound
                den_int_sorted = den_int;
                size_t k_sort = std::min<size_t>(64, den_int_sorted.size());
                std::partial_sort(den_int_sorted.begin(), den_int_sorted.begin() + static_cast<std::ptrdiff_t>(k_sort),
                                  den_int_sorted.end(), std::greater<float>());
                log_top_int[0] = 0.0;
                double acc_i = 0.0;
                for (size_t h = 1; h <= 64; ++h) {
                    if (h <= k_sort) acc_i += static_cast<double>(den_int_sorted[h - 1]);
                    double eff_i = (h == 64 && den_int_sorted.size() > 64) ? tic_den : acc_i;
                    log_top_int[h] = std::log(std::max(1e-12, 100.0 * eff_i * inv_max_i));
                }

                // Average per-ion null miss penalty / background for 0-hit / pruned null moments
                double sum_mp = 0.0, sum_bg = 0.0, sum_var = 0.0;
                int b_lo_act = detail::clamp_bin(mz_lo * (1.0 / BIN_W), N_BINS);
                int b_hi_act = detail::clamp_bin(mz_hi * (1.0 / BIN_W), N_BINS);
                int nb_act = 0;
                for (int b = b_lo_act; b <= b_hi_act; ++b) {
                    double mb = (static_cast<double>(b) + 0.5) * BIN_W;
                    double tol_mid = std::max(frag_tol_da, mb * frag_ppm_scale);
                    double lam_m = 2.0 * tol_mid * bin_rho[b];
                    double ph_m = std::clamp(-std::expm1(-std::min(lam_m, 50.0)), 1e-9, 0.999999);
                    sum_mp += (-std::log(ph_m)) * ph_m * bin_mean_w[b];
                    int cc = std::clamp(static_cast<int>(mb), c_act_lo, c_act_hi);
                    double bg_m = std::min(1.0, (2.0 * tol_mid) / 150.0) * (cell_y_avg[cc] * 150.0);
                    double m2_m = std::min(1.0, (2.0 * tol_mid) / 150.0) * (cell_y2_avg[cc] * 150.0);
                    sum_bg += bg_m;
                    sum_var += std::max(1e-6, m2_m - bg_m * bg_m);
                    ++nb_act;
                }
                double inv_nb = 1.0 / static_cast<double>(std::max(1, nb_act));
                double mean_mp = sum_mp * inv_nb;
                double mean_bg = sum_bg * inv_nb;
                double mean_var = sum_var * inv_nb;
                for (int L_i = 0; L_i < 64; ++L_i) {
                    int n1 = std::max(0, 2 * (L_i - 2) + 1);
                    int n2 = std::max(0, 4 * (L_i - 2) + 1);
                    null_frag_z[0][L_i] = -0.30 * (n1 * mean_mp) - 0.35 * ((n1 * mean_bg) / std::sqrt(std::max(1.0, n1 * mean_var)));
                    double s_bg2 = (n1 + 0.75 * (n2 - n1)) * mean_bg;
                    double s_v2 = std::max(1.0, (n1 + 0.5625 * (n2 - n1)) * mean_var);
                    null_frag_z[1][L_i] = -0.30 * (n2 * mean_mp) - 0.35 * (s_bg2 / std::sqrt(s_v2));
                }
            }

            cands.clear();
            s1_cands.clear();
            s1_low.clear();
            double sum_s = 0.0;
            double sum_s2 = 0.0;
            int64_t n_eval = 0;

            double corr_pmz = pmz / (1.0 + pre_shift_ppm * 1e-6);
            const uint16_t* tp_ro = tbl_wy.data();

            // Exact candidate scorer (identical math to reference search_dda, using precomputed per-spectrum tables)
            auto score_cand_exact = [&](int64_t pi, int z, int iso, double iso_prior) {
                const auto& pf = db.peptidoforms[static_cast<size_t>(pi)];
                const char* seq_p = has_pffast ? (pf_chars + ff_data[pi].seq_off) : db.seq_view(pf.seq_idx).data();
                const size_t L = has_pffast ? static_cast<size_t>(ff_data[pi].seq_len) : db.seq_view(pf.seq_idx).size();
                if (L < 3) return;

                double calc_m = pf.neutral_mass;
                double dz = static_cast<double>(z);
                double calc_mz = (calc_m + static_cast<double>(iso) * MASS_C13_DIFF) / dz + MASS_PROTON;
                double pre_da = (corr_pmz - calc_mz) * dz;
                double pre_ppm = 1e6 * (corr_pmz - calc_mz) / calc_mz;
                double ll_pre = 0.0;
                if (use_pre_ll) {
                    double pz = pre_ppm * inv_pre_sig_eff;
                    ll_pre = -2.5 * std::log1p(0.25 * pz * pz);
                }

                b_mass.resize(L);
                double acc = static_nterm_mass;
                uint8_t phos_st_prefix[128];
                uint8_t phos_st_cnt = 0;
                for (size_t k = 0; k < L; ++k) {
                    char ch = seq_p[k];
                    acc += aa[static_cast<unsigned char>(ch)];
                    for (uint8_t m = 0; m < pf.n_mods; ++m) {
                        if (pf.mod_pos[m] == static_cast<int8_t>(k)) {
                            acc += vm_mass[pf.mod_type[m]];
                            if (pf.mod_type[m] == 2 && (ch == 'S' || ch == 'T')) ++phos_st_cnt;
                        }
                    }
                    b_mass[k] = acc;
                    if (k < 128) phos_st_prefix[k] = phos_st_cnt;
                }
                double total_res = acc + static_cterm_mass;

                int n_b = 0, n_y = 0, n_b2 = 0, n_y2 = 0, n_theo = 0;
                double matched_i = 0.0;
                double matched_sq_i = 0.0;
                double pll = 0.0;
                double xc = 0.0;
                double xc_var = 0.0;
                double rms_sum = 0.0;
                double fmass_ll = 0.0;
                int rms_cnt = 0;
                int cur_b_run = 0, sum_b_run = 0, max_run = 0;
                int cur_y_run = 0, sum_y_run = 0;

                const double* cmz_p = cln_mz.data();
                const float* cy_p = cln_y.data();
                const double* dmz_p = den_mz.data();
                const float* di_p = den_int.data();
                const float* dsq_p = den_sq.data();

                auto check_ion = [&](double theo_mz, bool is_b, int fz, bool count_primary) {
                    if (theo_mz < mz_lo_chk || theo_mz > mz_hi_chk) return;
                    double shifted = theo_mz * sh_scale + frag_shift_da;
                    double tol = std::max(frag_tol_da, shifted * frag_ppm_scale);

                    int cc = std::clamp(detail::clamp_bin(shifted, detail::DDA_IDX_SZ), c_act_lo, c_act_hi);
                    double two_tol = 2.0 * tol;
                    int w_lo = std::max(0, cc - 75);
                    int w_hi = std::min(detail::DDA_IDX_SZ, cc + 76);
                    double bg, m2;
                    if (two_tol >= static_cast<double>(w_hi - w_lo)) {
                        bg = pref_y[w_hi] - pref_y[w_lo];
                        m2 = pref_y2[w_hi] - pref_y2[w_lo];
                    } else {
                        bg = two_tol * cell_y_avg[cc];
                        m2 = two_tol * cell_y2_avg[cc];
                    }

                    bool may_hit = true;
                    if (use_tbl && shifted >= 0.0 && shifted < 4096.0) {
                        int slot = static_cast<int>(shifted * static_cast<double>(TBL_SCALE));
                        may_hit = (tp_ro[slot] != 0U);
                    }

                    int pk_c = -1;
                    int pk = -1;
                    if (may_hit) {
                        if (same_cln_den && static_cast<int>((shifted - tol) * (1.0 / BIN_W)) == static_cast<int>((shifted + tol) * (1.0 / BIN_W))) {
                            pk_c = detail::find_best_indexed(cmz_p, cy_p, cln_off, shifted, tol);
                            pk = pk_c;
                        } else {
                            pk_c = detail::find_best_indexed(cmz_p, cy_p, cln_off, shifted, tol);
                            pk = detail::find_best_indexed(dmz_p, di_p, den_off_ptr, shifted, tol);
                        }
                    }

                    double y_obs = (pk_c >= 0) ? static_cast<double>(cy_p[pk_c]) : 0.0;
                    double ion_w = (fz == 1) ? 1.0 : 0.75;
                    xc += ion_w * (y_obs - bg);
                    xc_var += ion_w * ion_w * std::max(1e-6, m2 - bg * bg);

                    int b = detail::clamp_bin(shifted * (1.0 / BIN_W), N_BINS);
                    double info, miss_pen;
                    if (const_frag_tol) {
                        info = bin_info[b];
                        miss_pen = bin_miss_pen[b];
                    } else {
                        double lam = two_tol * bin_rho[b];
                        if (lam > 1e-8 && lam < 0.02 && shifted * frag_ppm_scale >= frag_tol_da && shifted >= 10.0 && shifted < 4096.0) {
                            int ci_s = static_cast<int>(shifted);
                            double d = (shifted - static_cast<double>(ci_s)) * inv_cell_tbl[static_cast<size_t>(ci_s)];
                            double log_sh = log_cell_tbl[static_cast<size_t>(ci_s)] + d * (1.0 - 0.5 * d);
                            double ph = lam * (1.0 - lam * (0.5 - lam * 0.16666666666666666));
                            info = bin_log_base[b] - log_sh + lam * (0.5 + lam * 0.041666666666666664);
                            miss_pen = info * ph * bin_mean_w[b];
                        } else {
                            double ph = std::clamp(-std::expm1(-std::min(lam, 50.0)), 1e-9, 0.999999);
                            info = -std::log(ph);
                            miss_pen = info * ph * bin_mean_w[b];
                        }
                    }
                    ++n_theo;

                    if (pk >= 0) {
                        double inten = static_cast<double>(di_p[pk]);
                        double sq_i = static_cast<double>(dsq_p[pk]);
                        double w_int = 0.5 + 0.5 * (sq_i * inv_sq_max);
                        pll += info * w_int - miss_pen;
                        matched_i += inten;
                        matched_sq_i += sq_i;
                        double dm_da = dmz_p[pk] - shifted;
                        double norm_e = dm_da / tol;
                        rms_sum += norm_e * norm_e;
                        ++rms_cnt;
                        if (use_frag_ll) {
                            double fsig = std::max(frag_sigma_da, shifted * frag_sigma_ppm * 1e-6);
                            fsig = std::max(fsig, 0.1 * tol);
                            double fz_e = dm_da / fsig;
                            double bf = std::log((SQRT_2_OVER_PI * tol) / fsig) - 2.5 * std::log1p(0.25 * fz_e * fz_e);
                            fmass_ll += std::clamp(bf, -2.5, 2.5);
                        }
                        if (count_primary) {
                            if (fz == 1) {
                                if (is_b) {
                                    ++n_b; ++cur_b_run;
                                    if (cur_b_run >= 2) ++sum_b_run;
                                    if (cur_b_run > max_run) max_run = cur_b_run;
                                } else {
                                    ++n_y; ++cur_y_run;
                                    if (cur_y_run >= 2) ++sum_y_run;
                                    if (cur_y_run > max_run) max_run = cur_y_run;
                                }
                            } else {
                                if (is_b) ++n_b2; else ++n_y2;
                            }
                        }
                    } else {
                        pll -= miss_pen;
                        if (count_primary && fz == 1) {
                            if (is_b) cur_b_run = 0; else cur_y_run = 0;
                        }
                    }
                };

                int max_fz = (z >= 3) ? 2 : 1;
                for (int fz = 1; fz <= max_fz; ++fz) {
                    double inv_fz = 1.0 / static_cast<double>(fz);
                    cur_b_run = 0;
                    for (size_t k = 1; k + 1 < L; ++k) {
                        double bm = b_mass[k];
                        check_ion((bm + fz * MASS_PROTON) * inv_fz, true, fz, true);
                        if (include_phospho_nl && fz == 1 && k < 128 && phos_st_prefix[k] > 0) {
                            check_ion((bm - MASS_H3PO4 + MASS_PROTON), true, 1, false);
                        }
                    }
                    cur_y_run = 0;
                    for (size_t k = 1; k + 1 < L; ++k) {
                        size_t cut = L - 1 - k;
                        double ym = (total_res - b_mass[cut - 1]) + MASS_H2O;
                        check_ion((ym + fz * MASS_PROTON) * inv_fz, false, fz, true);
                        if (include_phospho_nl && fz == 1 && cut - 1 < 128 && (phos_st_cnt > phos_st_prefix[cut - 1])) {
                            check_ion((ym - MASS_H3PO4 + MASS_PROTON), false, 1, false);
                        }
                    }
                }
                {
                    double y1 = aa[static_cast<unsigned char>(seq_p[L - 1])] + static_cterm_mass + MASS_H2O + MASS_PROTON;
                    check_ion(y1, false, 1, false);
                }

                int nb_tot = n_b + n_b2;
                int ny_tot = n_y + n_y2;
                int n_tot_hit = nb_tot + ny_tot;
                double hs = 0.0;
                if (n_tot_hit > 0) {
                    double scaled_i = std::max(1e-12, (matched_i * inv_max_i) * 100.0);
                    double lg_b = (nb_tot < 128) ? lgamma_tbl[static_cast<size_t>(nb_tot)] : std::lgamma(static_cast<double>(nb_tot) + 1.0);
                    double lg_y = (ny_tot < 128) ? lgamma_tbl[static_cast<size_t>(ny_tot)] : std::lgamma(static_cast<double>(ny_tot) + 1.0);
                    hs = lg_b + lg_y + std::log(scaled_i);
                }
                double xcorr_llr = 0.0;
                if (xc > 0.0) {
                    double v = std::max(1e-6, xc_var);
                    double u = xc / v;
                    double hu = (u < 1e-4) ? (0.5 * u * u) : ((1.0 + u) * std::log1p(u) - u);
                    xcorr_llr = v * hu;
                } else if (xc < 0.0) {
                    double v = std::max(1.0, xc_var);
                    xcorr_llr = xc / std::sqrt(v);
                }
                double comb = 0.50 * hs + 0.30 * pll + 0.35 * xcorr_llr + 0.35 * fmass_ll + ll_pre + iso_prior;
                sum_s += comb;
                sum_s2 += comb * comb;
                ++n_eval;

                if (n_tot_hit >= 2 || pll > 2.0 || xcorr_llr > 4.0) {
                    CandScore cs{};
                    cs.pf_idx = static_cast<int32_t>(pi);
                    cs.charge = static_cast<int8_t>(z);
                    cs.iso_err = static_cast<int8_t>(iso);
                    cs.hyperscore = hs;
                    cs.poisson_ll = pll;
                    cs.xcorr = xc;
                    cs.xcorr_z = xcorr_llr;
                    cs.nl_xcorr = 0.0;
                    cs.matched_int_frac = std::min(1.0, matched_i * inv_tic);
                    cs.sqrt_cosine = std::min(1.0, matched_sq_i * inv_sq_norm / std::sqrt(static_cast<double>(std::max(1, n_theo))));
                    cs.series_cont = static_cast<double>(sum_b_run + sum_y_run) / static_cast<double>(std::max<size_t>(1, 2 * (L - 2)));
                    cs.max_run = static_cast<double>(max_run);
                    cs.n_b = static_cast<double>(n_b);
                    cs.n_y = static_cast<double>(n_y);
                    cs.n_b2 = static_cast<double>(n_b2);
                    cs.n_y2 = static_cast<double>(n_y2);
                    cs.n_theo = static_cast<double>(n_theo);
                    cs.frag_rms_err = (rms_cnt > 0) ? std::sqrt(rms_sum / static_cast<double>(rms_cnt)) : 1.0;
                    cs.frag_mass_ll = fmass_ll;
                    cs.pre_da = pre_da;
                    cs.pre_ppm = pre_ppm;
                    cs.comb = comb;
                    cands.push_back(cs);
                }
            };

            auto accum_moment = [&](double val) {
                sum_s += val;
                sum_s2 += val * val;
                ++n_eval;
            };

            for (int z = z_lo; z <= z_hi; ++z) {
                double dz = static_cast<double>(z);
                double obs_neutral_0 = (corr_pmz - MASS_PROTON) * dz;
                double inv_z_corr_ppm = 1e6 / (dz * corr_pmz);
                const int z_cls = (z >= 3) ? 1 : 0;
                const double ion_w2_lb = (z >= 3) ? 0.5625 : 1.0;
                double mass_tol = std::max(0.002, (pmz * pre_tol_ppm * 1e-6) * dz);
                for (int iso = min_iso_err; iso <= max_iso_err; ++iso) {
                    double target_neutral = obs_neutral_0 - static_cast<double>(iso) * MASS_C13_DIFF;
                    if (target_neutral < 400.0) continue;
                    double iso_prior = 0.0;
                    if (iso >= -1 && iso <= 2) iso_prior = iso_log_prior[static_cast<size_t>(iso + 1)];
                    double m_lo = target_neutral - mass_tol;
                    double m_hi = target_neutral + mass_tol;
                    int64_t s_lo = 0, s_hi = n_pf;
                    if (has_mbin) {
                        int64_t bl = static_cast<int64_t>(std::floor(m_lo)) - DigestDB::MASS_BIN_LO;
                        int64_t bh = static_cast<int64_t>(std::floor(m_hi)) - DigestDB::MASS_BIN_LO + 1;
                        bl = std::clamp<int64_t>(bl, 0, n_mbins);
                        bh = std::clamp<int64_t>(bh, 0, n_mbins);
                        s_lo = db.mass_bin_off[static_cast<size_t>(bl)];
                        s_hi = db.mass_bin_off[static_cast<size_t>(bh)];
                    }
                    int64_t p_l = std::lower_bound(sm_data + s_lo, sm_data + s_hi, m_lo) - sm_data;
                    int64_t p_r = std::upper_bound(sm_data + p_l, sm_data + s_hi, m_hi) - sm_data;
                    if (p_l >= p_r) continue;

                    if (!use_tbl) {
                        for (int64_t pi = p_l; pi < p_r; ++pi) {
                            score_cand_exact(pi, z, iso, iso_prior);
                        }
                        continue;
                    }

                    // Stage 1: rank-0-exact packed uint16_t upper-bound scan over contiguous sorted-mass sequences
                    const bool check_z2 = (z >= 3);
                    for (int64_t pi = p_l; pi < p_r; ++pi) {
                        double calc_m = sm_data[pi];
                        const PfFast& ff = ff_data[pi];
                        const size_t L = static_cast<size_t>(ff.seq_len);
                        if (L < 3) continue;
                        if (calc_m >= 3800.0 || L >= 120 || (include_phospho_nl && ff.n_phos_st > 0)) {
                            score_cand_exact(pi, z, iso, iso_prior);
                            continue;
                        }
                        const char* sp = pf_chars + ff.seq_off;
                        uint32_t ty = static_cast<uint32_t>(calc_m * sh_fp_scale + y_fp_off);
                        const size_t Lm1 = L - 1;
                        const uint8_t nm = ff.n_mods;
                        const size_t mp0 = (nm >= 1) ? static_cast<size_t>(ff.mod_pos[0]) : 999U;
                        const uint32_t dm0 = (nm >= 1) ? mod_fp[ff.mod_type[0]] : 0U;
                        const size_t mp1 = (nm >= 2) ? static_cast<size_t>(ff.mod_pos[1]) : 999U;
                        const uint32_t dm1 = (nm >= 2) ? mod_fp[ff.mod_type[1]] : 0U;

                        uint32_t acc = nterm_fp + aa_fp[static_cast<unsigned char>(sp[0])];
                        if (nm > 0) {
                            if (mp0 == 0U) acc += dm0;
                            if (mp1 == 0U) acc += dm1;
                        }
                        uint32_t v0 = tp_ro[(ty - acc) >> TBL_SHIFT];
                        uint32_t sw = v0 & 0xFFU;
                        uint32_t sy = v0 >> 8;
                        uint32_t hb = 0U;
                        uint32_t hy = (sw != 0U) ? 1U : 0U;
                        uint32_t h_cln = (v0 != 0U) ? 1U : 0U;

                        if (!check_z2) {
                            if (nm == 0) {
                                for (size_t k = 1; k + 1 < Lm1; ++k) {
                                    acc += aa_fp[static_cast<unsigned char>(sp[k])];
                                    uint32_t vb = tp_ro[(acc + h_fp) >> TBL_SHIFT];
                                    uint32_t vy = tp_ro[(ty - acc) >> TBL_SHIFT];
                                    uint32_t wb = vb & 0xFFU, wy = vy & 0xFFU;
                                    sw += wb + wy;
                                    sy += (vb >> 8) + (vy >> 8);
                                    hb += (wb != 0U);
                                    hy += (wy != 0U);
                                    h_cln += (vb != 0U) + (vy != 0U);
                                }
                            } else {
                                for (size_t k = 1; k + 1 < Lm1; ++k) {
                                    acc += aa_fp[static_cast<unsigned char>(sp[k])];
                                    if (k == mp0) acc += dm0;
                                    if (k == mp1) acc += dm1;
                                    uint32_t vb = tp_ro[(acc + h_fp) >> TBL_SHIFT];
                                    uint32_t vy = tp_ro[(ty - acc) >> TBL_SHIFT];
                                    uint32_t wb = vb & 0xFFU, wy = vy & 0xFFU;
                                    sw += wb + wy;
                                    sy += (vb >> 8) + (vy >> 8);
                                    hb += (wb != 0U);
                                    hy += (wy != 0U);
                                    h_cln += (vb != 0U) + (vy != 0U);
                                }
                            }
                            acc += aa_fp[static_cast<unsigned char>(sp[L - 2])];
                            if (nm > 0) {
                                if (mp0 == L - 2) acc += dm0;
                                if (mp1 == L - 2) acc += dm1;
                            }
                            uint32_t vbl = tp_ro[(acc + h_fp) >> TBL_SHIFT];
                            uint32_t wbl = vbl & 0xFFU;
                            sw += wbl;
                            sy += (vbl >> 8);
                            hb += (wbl != 0U);
                            h_cln += (vbl != 0U);
                        } else {
                            uint32_t ty2 = static_cast<uint32_t>(calc_m * sh_fp_scale + y2_fp_off);
                            uint32_t v02 = tp_ro[(ty2 - acc) >> (TBL_SHIFT + 1)];
                            uint32_t w02 = v02 & 0xFFU;
                            sw += w02;
                            sy += (((v02 >> 8) * 3U + 3U) >> 2);
                            hy += (w02 != 0U);
                            h_cln += (v02 != 0U);
                            if (nm == 0) {
                                for (size_t k = 1; k + 1 < Lm1; ++k) {
                                    acc += aa_fp[static_cast<unsigned char>(sp[k])];
                                    uint32_t vb1 = tp_ro[(acc + h_fp) >> TBL_SHIFT];
                                    uint32_t vy1 = tp_ro[(ty - acc) >> TBL_SHIFT];
                                    uint32_t vb2 = tp_ro[(acc + h2_fp) >> (TBL_SHIFT + 1)];
                                    uint32_t vy2 = tp_ro[(ty2 - acc) >> (TBL_SHIFT + 1)];
                                    uint32_t wb1 = vb1 & 0xFFU, wy1 = vy1 & 0xFFU, wb2 = vb2 & 0xFFU, wy2 = vy2 & 0xFFU;
                                    sw += wb1 + wy1 + wb2 + wy2;
                                    sy += (vb1 >> 8) + (vy1 >> 8) + ((((vb2 >> 8) * 3U + 3U) >> 2) + (((vy2 >> 8) * 3U + 3U) >> 2));
                                    hb += (wb1 != 0U) + (wb2 != 0U);
                                    hy += (wy1 != 0U) + (wy2 != 0U);
                                    h_cln += (vb1 != 0U) + (vy1 != 0U) + (vb2 != 0U) + (vy2 != 0U);
                                }
                            } else {
                                for (size_t k = 1; k + 1 < Lm1; ++k) {
                                    acc += aa_fp[static_cast<unsigned char>(sp[k])];
                                    if (k == mp0) acc += dm0;
                                    if (k == mp1) acc += dm1;
                                    uint32_t vb1 = tp_ro[(acc + h_fp) >> TBL_SHIFT];
                                    uint32_t vy1 = tp_ro[(ty - acc) >> TBL_SHIFT];
                                    uint32_t vb2 = tp_ro[(acc + h2_fp) >> (TBL_SHIFT + 1)];
                                    uint32_t vy2 = tp_ro[(ty2 - acc) >> (TBL_SHIFT + 1)];
                                    uint32_t wb1 = vb1 & 0xFFU, wy1 = vy1 & 0xFFU, wb2 = vb2 & 0xFFU, wy2 = vy2 & 0xFFU;
                                    sw += wb1 + wy1 + wb2 + wy2;
                                    sy += (vb1 >> 8) + (vy1 >> 8) + ((((vb2 >> 8) * 3U + 3U) >> 2) + (((vy2 >> 8) * 3U + 3U) >> 2));
                                    hb += (wb1 != 0U) + (wb2 != 0U);
                                    hy += (wy1 != 0U) + (wy2 != 0U);
                                    h_cln += (vb1 != 0U) + (vy1 != 0U) + (vb2 != 0U) + (vy2 != 0U);
                                }
                            }
                            acc += aa_fp[static_cast<unsigned char>(sp[L - 2])];
                            if (nm > 0) {
                                if (mp0 == L - 2) acc += dm0;
                                if (mp1 == L - 2) acc += dm1;
                            }
                            uint32_t vb1 = tp_ro[(acc + h_fp) >> TBL_SHIFT];
                            uint32_t vb2 = tp_ro[(acc + h2_fp) >> (TBL_SHIFT + 1)];
                            uint32_t wb1 = vb1 & 0xFFU, wb2 = vb2 & 0xFFU;
                            sw += wb1 + wb2;
                            sy += (vb1 >> 8) + (((vb2 >> 8) * 3U + 3U) >> 2);
                            hb += (wb1 != 0U) + (wb2 != 0U);
                            h_cln += (vb1 != 0U) + (vb2 != 0U);
                        }
                        uint32_t vy_last = tp_ro[(aa_fp[static_cast<unsigned char>(sp[L - 1])] + h2o_h_fp) >> TBL_SHIFT];
                        if (vy_last != 0U) {
                            sw += (vy_last & 0xFFU);
                            sy += (vy_last >> 8);
                            ++h_cln;
                        }

                        double ll_pre_a = 0.0;
                        double ll_pre_ub = 0.0;
                        if (use_pre_ll) {
                            double ap_ppm = std::abs((target_neutral - calc_m) * inv_z_corr_ppm);
                            double pz = ap_ppm * inv_pre_sig_eff;
                            ll_pre_a = (pz < PRE_LUT_MAX) ? ll_pre_lut[static_cast<size_t>(pz * PRE_LUT_SCALE + 0.5)]
                                                          : (-2.5 * std::log1p(0.25 * pz * pz));
                            double pz_lo = std::max(0.0, (ap_ppm - 0.1) * inv_pre_sig_eff);
                            size_t li_lo = (pz_lo < PRE_LUT_MAX) ? static_cast<size_t>(pz_lo * PRE_LUT_SCALE) : (PRE_LUT_N - 1);
                            ll_pre_ub = (pz_lo < PRE_LUT_MAX) ? ll_pre_lut[li_lo] : (-2.5 * std::log1p(0.25 * pz_lo * pz_lo));
                        }
                        size_t Li = (L < 64) ? L : 63;
                        if (h_cln == 0U) {
                            accum_moment(null_frag_z[z_cls][Li] + ll_pre_a + iso_prior);
                            continue;
                        }
                        uint32_t h_prim = hb + hy;
                        if (h_prim <= 1U && h_cln <= 2U) {
                            double pf_l = static_cast<double>(sw) * INV_W_QUANT;
                            double xc_l = static_cast<double>(sy) * INV_Y_QUANT;
                            double hs_l = (h_prim > 0U) ? (0.50 * log_top_int[1]) : 0.0;
                            double ap_l = 0.45 * (hs_l + pf_l + xc_l) + null_frag_z[z_cls][Li] + ll_pre_a + iso_prior;
                            accum_moment(ap_l);
                            s1_low.push_back(LowCand{
                                static_cast<int32_t>(pi), static_cast<float>(ap_l),
                                static_cast<uint16_t>(sw), static_cast<uint16_t>(sy),
                                static_cast<int8_t>(z), static_cast<int8_t>(iso),
                                static_cast<uint8_t>(h_prim), static_cast<uint8_t>(h_cln)
                            });
                            continue;
                        }
                        size_t hbi = (hb < 128U) ? hb : 127U;
                        size_t hyi = (hy < 128U) ? hy : 127U;
                        size_t hti = (h_prim < 64U) ? h_prim : 64U;
                        double hs_ub = 0.50 * (lgamma_tbl[hbi] + lgamma_tbl[hyi] + log_top_int[hti]);
                        double pf_ub = static_cast<double>(sw) * INV_W_QUANT;
                        double xc_sum_ub = static_cast<double>(sy) * INV_Y_QUANT;
                        double v_lb = std::max(1e-6, ion_w2_lb * static_cast<double>(h_cln) * min_pk_var);
                        double u_ub = xc_sum_ub / v_lb;
                        double xc_ub = 0.35 * v_lb * ((1.0 + u_ub) * detail::fast_log_ub(1.0 + u_ub) - u_ub);
                        double ub = hs_ub + pf_ub + xc_ub + ll_pre_ub + iso_prior + 1e-4;
                        double approx = hs_ub + 0.70 * pf_ub + 0.85 * xc_sum_ub + null_frag_z[z_cls][Li] + ll_pre_a + iso_prior;
                        s1_cands.push_back(Stage1Cand{static_cast<int32_t>(pi), static_cast<float>(ub), static_cast<float>(approx),
                                                      static_cast<int8_t>(z), static_cast<int8_t>(iso)});
                    }
                }
            }

            // Stage 2: score top-K0 by approx score first, then exact branch-and-bound with bin64 variance tightening
            const size_t min_need = std::max<size_t>(16, static_cast<size_t>(top_k_per_spec) + 1);
            auto compute_cut = [&]() -> double {
                if (cands.size() < min_need) return -std::numeric_limits<double>::infinity();
                std::nth_element(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(min_need - 1), cands.end(),
                                 [](const CandScore& a, const CandScore& b) { return a.comb > b.comb; });
                double c_cut = cands[min_need - 1].comb;
                int32_t seen_s[32];
                int n_seen = 0;
                int need_d = std::min(top_k_per_spec, 32);
                for (size_t j = 0; j < min_need && n_seen < need_d; ++j) {
                    int32_t sj = db.peptidoforms[static_cast<size_t>(cands[j].pf_idx)].seq_idx;
                    bool dup = false;
                    for (int q = 0; q < n_seen; ++q) { if (seen_s[q] == sj) { dup = true; break; } }
                    if (!dup) seen_s[n_seen++] = sj;
                }
                return (n_seen >= need_d) ? c_cut : -std::numeric_limits<double>::infinity();
            };

            auto compute_tight_ub = [&](int32_t pi, int z, int iso, double ip) -> double {
                const PfFast& ff = ff_data[pi];
                const size_t L = static_cast<size_t>(ff.seq_len);
                const char* sp = pf_chars + ff.seq_off;
                double calc_m = sm_data[pi];
                double dz = static_cast<double>(z);
                uint32_t ty = static_cast<uint32_t>(calc_m * sh_fp_scale + y_fp_off);
                const uint8_t nm = ff.n_mods;
                const size_t mp0 = (nm >= 1) ? static_cast<size_t>(ff.mod_pos[0]) : 999U;
                const uint32_t dm0 = (nm >= 1) ? mod_fp[ff.mod_type[0]] : 0U;
                const size_t mp1 = (nm >= 2) ? static_cast<size_t>(ff.mod_pos[1]) : 999U;
                const uint32_t dm1 = (nm >= 2) ? mod_fp[ff.mod_type[1]] : 0U;
                uint32_t acc = nterm_fp + aa_fp[static_cast<unsigned char>(sp[0])];
                if (nm > 0) { if (mp0 == 0U) acc += dm0; if (mp1 == 0U) acc += dm1; }
                uint32_t v0 = tp_ro[(ty - acc) >> TBL_SHIFT];
                uint32_t sw = v0 & 0xFFU, sy = v0 >> 8, hb = 0U, hy = (sw != 0U) ? 1U : 0U, h_cln = (v0 != 0U) ? 1U : 0U;
                double v_sum = bin64_var_min[(ty - acc) >> 25];
                const bool cz2 = (z >= 3);
                uint32_t ty2 = cz2 ? static_cast<uint32_t>(calc_m * sh_fp_scale + y2_fp_off) : 0U;
                if (cz2) {
                    uint32_t v02 = tp_ro[(ty2 - acc) >> (TBL_SHIFT + 1)];
                    sw += v02 & 0xFFU; sy += ((v02 >> 8) * 3U + 3U) >> 2; hy += ((v02 & 0xFFU) != 0U); h_cln += (v02 != 0U);
                    v_sum += 0.5625 * bin64_var_min[(ty2 - acc) >> 26];
                }
                for (size_t k = 1; k + 1 < L - 1; ++k) {
                    acc += aa_fp[static_cast<unsigned char>(sp[k])];
                    if (nm > 0) { if (k == mp0) acc += dm0; if (k == mp1) acc += dm1; }
                    uint32_t ab = acc + h_fp, ay = ty - acc;
                    uint32_t vb = tp_ro[ab >> TBL_SHIFT], vy = tp_ro[ay >> TBL_SHIFT];
                    sw += (vb & 0xFFU) + (vy & 0xFFU);
                    sy += (vb >> 8) + (vy >> 8);
                    hb += ((vb & 0xFFU) != 0U); hy += ((vy & 0xFFU) != 0U);
                    h_cln += (vb != 0U) + (vy != 0U);
                    v_sum += bin64_var_min[ab >> 25] + bin64_var_min[ay >> 25];
                    if (cz2) {
                        uint32_t ab2 = acc + h2_fp, ay2 = ty2 - acc;
                        uint32_t vb2 = tp_ro[ab2 >> (TBL_SHIFT + 1)], vy2 = tp_ro[ay2 >> (TBL_SHIFT + 1)];
                        sw += (vb2 & 0xFFU) + (vy2 & 0xFFU);
                        sy += (((vb2 >> 8) * 3U + 3U) >> 2) + (((vy2 >> 8) * 3U + 3U) >> 2);
                        hb += ((vb2 & 0xFFU) != 0U); hy += ((vy2 & 0xFFU) != 0U);
                        h_cln += (vb2 != 0U) + (vy2 != 0U);
                        v_sum += 0.5625 * (bin64_var_min[ab2 >> 26] + bin64_var_min[ay2 >> 26]);
                    }
                }
                acc += aa_fp[static_cast<unsigned char>(sp[L - 2])];
                if (nm > 0) { if (L - 2 == mp0) acc += dm0; if (L - 2 == mp1) acc += dm1; }
                uint32_t ab = acc + h_fp;
                uint32_t vb = tp_ro[ab >> TBL_SHIFT];
                sw += vb & 0xFFU; sy += vb >> 8; hb += ((vb & 0xFFU) != 0U); h_cln += (vb != 0U);
                v_sum += bin64_var_min[ab >> 25];
                if (cz2) {
                    uint32_t ab2 = acc + h2_fp;
                    uint32_t vb2 = tp_ro[ab2 >> (TBL_SHIFT + 1)];
                    sw += vb2 & 0xFFU; sy += ((vb2 >> 8) * 3U + 3U) >> 2; hb += ((vb2 & 0xFFU) != 0U); h_cln += (vb2 != 0U);
                    v_sum += 0.5625 * bin64_var_min[ab2 >> 26];
                }
                uint32_t ay1 = aa_fp[static_cast<unsigned char>(sp[L - 1])] + h2o_h_fp;
                uint32_t vy1 = tp_ro[ay1 >> TBL_SHIFT];
                if (vy1 != 0U) { sw += vy1 & 0xFFU; sy += vy1 >> 8; ++h_cln; }
                v_sum += bin64_var_min[ay1 >> 25];
                double v_lb = std::max(v_sum, (cz2 ? 0.5625 : 1.0) * static_cast<double>(h_cln) * min_pk_var);
                v_lb = std::max(1e-6, v_lb);
                double xc_s = static_cast<double>(sy) * INV_Y_QUANT;
                double u = xc_s / v_lb;
                double xc_u = 0.35 * v_lb * ((1.0 + u) * detail::fast_log_ub(1.0 + u) - u);
                uint32_t hp = hb + hy;
                double hs_u = (hp > 0U) ? 0.50 * (lgamma_tbl[std::min<size_t>(127, hb)] + lgamma_tbl[std::min<size_t>(127, hy)] + log_top_int[std::min<size_t>(64, hp)]) : 0.0;
                double ll_p = 0.0;
                if (use_pre_ll) {
                    double calc_mz = (calc_m + static_cast<double>(iso) * MASS_C13_DIFF) / dz + MASS_PROTON;
                    double pz = (1e6 * (corr_pmz - calc_mz) / calc_mz) * inv_pre_sig_eff;
                    ll_p = -2.5 * std::log1p(0.25 * pz * pz);
                }
                return hs_u + static_cast<double>(sw) * INV_W_QUANT + xc_u + ll_p + ip + 1e-4;
            };

            if (!s1_cands.empty()) {
                auto s1_cmp = [](const Stage1Cand& a, const Stage1Cand& b) {
                    if (a.approx != b.approx) return a.approx > b.approx;
                    if (a.ub != b.ub) return a.ub > b.ub;
                    if (a.z != b.z) return a.z < b.z;
                    if (a.iso != b.iso) return a.iso < b.iso;
                    return a.pi < b.pi;
                };
                const size_t k0 = std::min<size_t>(48, s1_cands.size());
                if (s1_cands.size() > k0) {
                    std::partial_sort(s1_cands.begin(), s1_cands.begin() + static_cast<std::ptrdiff_t>(k0), s1_cands.end(), s1_cmp);
                } else {
                    std::sort(s1_cands.begin(), s1_cands.end(), s1_cmp);
                }
                for (size_t i = 0; i < k0; ++i) {
                    const Stage1Cand& sc = s1_cands[i];
                    double ip = (sc.iso >= -1 && sc.iso <= 2) ? iso_log_prior[static_cast<size_t>(sc.iso + 1)] : 0.0;
                    score_cand_exact(sc.pi, sc.z, sc.iso, ip);
                }
                if (s1_cands.size() > k0) {
                    double cut = compute_cut();
                    int scored_extra = 0;
                    for (size_t i = k0; i < s1_cands.size(); ++i) {
                        const Stage1Cand& sc = s1_cands[i];
                        if (static_cast<double>(sc.ub) >= cut) {
                            double ip = (sc.iso >= -1 && sc.iso <= 2) ? iso_log_prior[static_cast<size_t>(sc.iso + 1)] : 0.0;
                            if (compute_tight_ub(sc.pi, sc.z, sc.iso, ip) >= cut) {
                                score_cand_exact(sc.pi, sc.z, sc.iso, ip);
                                if ((++scored_extra & 15) == 0) cut = compute_cut();
                                continue;
                            }
                        }
                        accum_moment(static_cast<double>(sc.approx));
                    }
                }
            }
            if (!s1_low.empty()) {
                double cut = compute_cut();
                double max_ip = -1e9;
                for (int iso = min_iso_err; iso <= max_iso_err; ++iso) {
                    double ip = (iso >= -1 && iso <= 2) ? iso_log_prior[static_cast<size_t>(iso + 1)] : 0.0;
                    if (ip > max_ip) max_ip = ip;
                }
                if (max_ip < -1e8) max_ip = 0.0;
                double v_low = std::max(1e-6, 0.5625 * min_pk_var);
                double u_low = (2.0 * max_y_peak) / v_low;
                double max_low_ub = 0.50 * log_top_int[1] + 2.0 * max_w_peak + 0.35 * v_low * ((1.0 + u_low) * detail::fast_log_ub(1.0 + u_low) - u_low) + max_ip + 1e-4;
                if (max_low_ub >= cut) {
                    int scored_low = 0;
                    for (const LowCand& lc : s1_low) {
                        if (max_low_ub < cut) break;
                        double ip = (lc.iso >= -1 && lc.iso <= 2) ? iso_log_prior[static_cast<size_t>(lc.iso + 1)] : 0.0;
                        double pf_u = static_cast<double>(lc.sw) * INV_W_QUANT;
                        double xc_s = static_cast<double>(lc.sy) * INV_Y_QUANT;
                        double hs_u = (lc.h_prim > 0U) ? (0.50 * log_top_int[1]) : 0.0;
                        double v_lb = std::max(1e-6, (lc.z >= 3 ? 0.5625 : 1.0) * static_cast<double>(lc.h_cln) * min_pk_var);
                        double u = xc_s / v_lb;
                        double ll_pre_u = 0.0;
                        if (use_pre_ll) {
                            double dz = static_cast<double>(lc.z);
                            double tn = (corr_pmz - MASS_PROTON) * dz - static_cast<double>(lc.iso) * MASS_C13_DIFF;
                            double pz_l = std::max(0.0, (std::abs((tn - sm_data[lc.pi]) * (1e6 / (dz * corr_pmz))) - 0.1) * inv_pre_sig_eff);
                            ll_pre_u = (pz_l < PRE_LUT_MAX) ? ll_pre_lut[static_cast<size_t>(pz_l * PRE_LUT_SCALE)]
                                                            : (-2.5 * std::log1p(0.25 * pz_l * pz_l));
                        }
                        double ub_l = hs_u + pf_u + 0.35 * v_lb * ((1.0 + u) * detail::fast_log_ub(1.0 + u) - u) + ll_pre_u + ip + 1e-4;
                        if (ub_l >= cut && compute_tight_ub(lc.pi, lc.z, lc.iso, ip) >= cut) {
                            double ap_d = static_cast<double>(lc.approx);
                            sum_s -= ap_d;
                            sum_s2 -= ap_d * ap_d;
                            --n_eval;
                            score_cand_exact(lc.pi, lc.z, lc.iso, ip);
                            if ((++scored_low & 15) == 0) cut = compute_cut();
                        }
                    }
                }
            }

            // Sparse-clear touched spans of tbl_wy before moving to the next spectrum
            if (use_tbl) {
                uint16_t* tp = tbl_wy.data();
                for (const Span& sp : touched) {
                    std::memset(tp + sp.lo, 0, static_cast<size_t>(sp.hi - sp.lo + 1) * sizeof(uint16_t));
                }
            }

            if (cands.empty()) continue;
            auto cand_less = [&](const CandScore& a, const CandScore& b) {
                if (a.comb != b.comb) return a.comb > b.comb;
                if (a.xcorr_z != b.xcorr_z) return a.xcorr_z > b.xcorr_z;
                if (a.hyperscore != b.hyperscore) return a.hyperscore > b.hyperscore;
                if (a.poisson_ll != b.poisson_ll) return a.poisson_ll > b.poisson_ll;
                const auto& pa = db.peptidoforms[static_cast<size_t>(a.pf_idx)];
                const auto& pb = db.peptidoforms[static_cast<size_t>(b.pf_idx)];
                std::string_view sa = db.seq_view(pa.seq_idx);
                std::string_view sb = db.seq_view(pb.seq_idx);
                uint64_t ha = detail::label_free_cand_hash(pa, sa, a.charge, a.iso_err);
                uint64_t hb = detail::label_free_cand_hash(pb, sb, b.charge, b.iso_err);
                if (ha != hb) return ha < hb;
                if (sa != sb) return sa < sb;
                if (a.charge != b.charge) return a.charge < b.charge;
                if (a.iso_err != b.iso_err) return a.iso_err < b.iso_err;
                if (pa.n_mods != pb.n_mods) return pa.n_mods < pb.n_mods;
                if (pa.mod_type[0] != pb.mod_type[0]) return pa.mod_type[0] < pb.mod_type[0];
                if (pa.mod_pos[0] != pb.mod_pos[0]) return pa.mod_pos[0] < pb.mod_pos[0];
                if (pa.mod_type[1] != pb.mod_type[1]) return pa.mod_type[1] < pb.mod_type[1];
                if (pa.mod_pos[1] != pb.mod_pos[1]) return pa.mod_pos[1] < pb.mod_pos[1];
                if (pa.neutral_mass != pb.neutral_mass) return pa.neutral_mass < pb.neutral_mass;
                return pa.pair_id < pb.pair_id;
            };
            std::sort(cands.begin(), cands.end(), cand_less);

            double mean_s = (n_eval > 0) ? (sum_s / static_cast<double>(n_eval)) : 0.0;
            double var_s = (n_eval > 1) ? std::max(0.0, (sum_s2 - static_cast<double>(n_eval) * mean_s * mean_s) / static_cast<double>(n_eval - 1)) : 0.0;
            double std_s = std::sqrt(var_s);

            int32_t nearest_ms1_pos = -1;
            float rt_s = run.rt_min[static_cast<size_t>(sidx)];
            if (compute_ms1 && !ms1_rts.empty()) {
                auto it = std::lower_bound(ms1_rts.begin(), ms1_rts.end(), rt_s);
                if (it == ms1_rts.begin()) nearest_ms1_pos = 0;
                else if (it == ms1_rts.end()) nearest_ms1_pos = static_cast<int32_t>(ms1_rts.size() - 1);
                else {
                    size_t i1 = static_cast<size_t>(it - ms1_rts.begin());
                    size_t i0 = i1 - 1;
                    nearest_ms1_pos = static_cast<int32_t>((rt_s - ms1_rts[i0] <= ms1_rts[i1] - rt_s) ? i0 : i1);
                }
            }

            // Evaluate zero-mean background-subtracted CID neutral-loss (b/y - H2O, -NH3) + a2 XCorr
            // on the top 16 candidates (O(1) cost, symmetric across targets & paired decoys)
            constexpr double MASS_CO = 27.99491461957;
            auto eval_nl_ion = [&](double theo_mz, double& nl_s) {
                if (theo_mz < mz_lo_chk || theo_mz > mz_hi_chk) return;
                double shifted = theo_mz * sh_scale + frag_shift_da;
                double tol = std::max(frag_tol_da, shifted * frag_ppm_scale);
                int cc = std::clamp(detail::clamp_bin(shifted, detail::DDA_IDX_SZ), c_act_lo, c_act_hi);
                int w_lo = std::max(0, cc - 75);
                int w_hi = std::min(detail::DDA_IDX_SZ, cc + 76);
                double frac_w = std::min(1.0, (2.0 * tol) / static_cast<double>(std::max(1, w_hi - w_lo)));
                double bg = frac_w * (pref_y[w_hi] - pref_y[w_lo]);
                int pk_c = detail::find_best_indexed(cln_mz.data(), cln_y.data(), cln_off, shifted, tol);
                double y_obs = (pk_c >= 0) ? static_cast<double>(cln_y[static_cast<size_t>(pk_c)]) : 0.0;
                nl_s += (y_obs - bg);
            };
            size_t n_ref = std::min<size_t>(16, cands.size());
            for (size_t ri = 0; ri < n_ref; ++ri) {
                auto& cs = cands[ri];
                const auto& pf = db.peptidoforms[static_cast<size_t>(cs.pf_idx)];
                std::string_view seq = db.seq_view(pf.seq_idx);
                const size_t L = seq.size();
                if (L < 3) continue;
                b_mass.resize(L);
                double acc = static_nterm_mass;
                uint8_t h2o_pre[128], nh3_pre[128];
                uint8_t ch2o = 0, cnh3 = 0;
                for (size_t k = 0; k < L; ++k) {
                    char c = seq[k];
                    acc += aa[static_cast<unsigned char>(c)];
                    for (uint8_t m = 0; m < pf.n_mods; ++m) {
                        if (pf.mod_pos[m] == static_cast<int8_t>(k)) acc += vm_mass[pf.mod_type[m]];
                    }
                    b_mass[k] = acc;
                    if (c == 'S' || c == 'T' || c == 'E' || c == 'D') ++ch2o;
                    if (c == 'R' || c == 'K' || c == 'Q' || c == 'N') ++cnh3;
                    if (k < 128) { h2o_pre[k] = ch2o; nh3_pre[k] = cnh3; }
                }
                double tot_r = acc + static_cterm_mass;
                double nl_s = 0.0;
                if (L >= 3) eval_nl_ion(b_mass[1] - MASS_CO + MASS_PROTON, nl_s);
                for (size_t k = 1; k + 1 < L && k < 128; ++k) {
                    double bm = b_mass[k] + MASS_PROTON;
                    if (h2o_pre[k] > 0) eval_nl_ion(bm - MASS_H2O, nl_s);
                    if (nh3_pre[k] > 0) eval_nl_ion(bm - MASS_NH3, nl_s);
                    size_t cut = L - 1 - k;
                    double ym = (tot_r - b_mass[cut - 1]) + MASS_H2O + MASS_PROTON;
                    if (cut - 1 < 128) {
                        if (ch2o > h2o_pre[cut - 1]) eval_nl_ion(ym - MASS_H2O, nl_s);
                        if (cnh3 > nh3_pre[cut - 1]) eval_nl_ion(ym - MASS_NH3, nl_s);
                    }
                }
                cs.nl_xcorr = nl_s / std::sqrt(static_cast<double>(L));
                cs.comb += 0.6 * cs.nl_xcorr;
            }
            if (n_ref > 1) {
                std::sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(n_ref), cand_less);
            }

            // Retain up to top_k distinct sequences (so positional mod isomers don't crowd out distinct runner-ups)
            kept_idx.clear();
            for (size_t j = 0; j < cands.size() && static_cast<int>(kept_idx.size()) < top_k_per_spec; ++j) {
                int32_t s_j = db.peptidoforms[static_cast<size_t>(cands[j].pf_idx)].seq_idx;
                bool dup = false;
                for (size_t ki : kept_idx) {
                    if (db.peptidoforms[static_cast<size_t>(cands[ki].pf_idx)].seq_idx == s_j) { dup = true; break; }
                }
                if (!dup) kept_idx.push_back(j);
            }

            // Compute median/MAD fragment mass residuals strictly on retained top-K hits
            auto compute_frag_err_stats = [&](const Peptidoform& pf, int z, PsmHit& h) {
                std::string_view seq = db.seq_view(pf.seq_idx);
                const size_t L = seq.size();
                if (L < 3) return;
                b_mass.resize(L);
                double acc = static_nterm_mass;
                uint8_t phos_st_prefix[128];
                uint8_t phos_st_cnt = 0;
                for (size_t k = 0; k < L; ++k) {
                    char ch = seq[k];
                    acc += aa[static_cast<unsigned char>(ch)];
                    for (uint8_t m = 0; m < pf.n_mods; ++m) {
                        if (pf.mod_pos[m] == static_cast<int8_t>(k)) {
                            acc += vm_mass[pf.mod_type[m]];
                            if (pf.mod_type[m] == 2 && (ch == 'S' || ch == 'T')) ++phos_st_cnt;
                        }
                    }
                    b_mass[k] = acc;
                    if (k < 128) phos_st_prefix[k] = phos_st_cnt;
                }
                double tot_r = acc + static_cterm_mass;
                err_ppm.clear();
                err_da.clear();
                auto rec_ion = [&](double theo_mz) {
                    if (theo_mz < mz_lo_chk || theo_mz > mz_hi_chk) return;
                    double shifted = theo_mz * sh_scale + frag_shift_da;
                    double tol = std::max(frag_tol_da, shifted * frag_ppm_scale);
                    int pk = detail::find_best_indexed(den_mz.data(), den_int.data(), den_off_ptr, shifted, tol);
                    if (pk >= 0) {
                        double dm_da = den_mz[static_cast<size_t>(pk)] - shifted;
                        err_ppm.push_back(1e6 * dm_da / shifted);
                        err_da.push_back(dm_da);
                    }
                };
                int max_fz = (z >= 3) ? 2 : 1;
                for (int fz = 1; fz <= max_fz; ++fz) {
                    double inv_fz = 1.0 / static_cast<double>(fz);
                    for (size_t k = 1; k + 1 < L; ++k) {
                        double bm = b_mass[k];
                        rec_ion((bm + fz * MASS_PROTON) * inv_fz);
                        if (include_phospho_nl && fz == 1 && k < 128 && phos_st_prefix[k] > 0) {
                            rec_ion(bm - MASS_H3PO4 + MASS_PROTON);
                        }
                    }
                    for (size_t k = 1; k + 1 < L; ++k) {
                        size_t cut = L - 1 - k;
                        double ym = (tot_r - b_mass[cut - 1]) + MASS_H2O;
                        rec_ion((ym + fz * MASS_PROTON) * inv_fz);
                        if (include_phospho_nl && fz == 1 && cut - 1 < 128 && (phos_st_cnt > phos_st_prefix[cut - 1])) {
                            rec_ion(ym - MASS_H3PO4 + MASS_PROTON);
                        }
                    }
                }
                rec_ion(aa[static_cast<unsigned char>(seq[L - 1])] + static_cterm_mass + MASS_H2O + MASS_PROTON);
                if (!err_ppm.empty()) {
                    size_t mid = err_ppm.size() / 2;
                    std::nth_element(err_ppm.begin(), err_ppm.begin() + static_cast<std::ptrdiff_t>(mid), err_ppm.end());
                    h.frag_med_ppm = err_ppm[mid];
                    for (double& v : err_ppm) v = std::abs(v - h.frag_med_ppm);
                    std::nth_element(err_ppm.begin(), err_ppm.begin() + static_cast<std::ptrdiff_t>(mid), err_ppm.end());
                    h.frag_mad_ppm = 1.4826 * err_ppm[mid];
                    std::nth_element(err_da.begin(), err_da.begin() + static_cast<std::ptrdiff_t>(mid), err_da.end());
                    h.frag_med_da = err_da[mid];
                    for (double& v : err_da) v = std::abs(v - h.frag_med_da);
                    std::nth_element(err_da.begin(), err_da.begin() + static_cast<std::ptrdiff_t>(mid), err_da.end());
                    h.frag_mad_da = 1.4826 * err_da[mid];
                }
            };

            auto& out_vec = per_spec[static_cast<size_t>(mi)];
            out_vec.reserve(kept_idx.size());
            struct Ms1Cache { int8_t z; double mono_mz; double cos, ppm, log_int, dt; };
            Ms1Cache ms1_cache[8];
            int n_ms1_cache = 0;
            for (int r = 0; r < static_cast<int>(kept_idx.size()); ++r) {
                const size_t ci = kept_idx[static_cast<size_t>(r)];
                const auto& cs = cands[ci];
                const auto& pf = db.peptidoforms[static_cast<size_t>(cs.pf_idx)];
                double next_comb = 0.0;
                double next_pll = 0.0;
                double next_xc = 0.0;
                for (size_t j = 0; j < cands.size(); ++j) {
                    if (j == ci) continue;
                    const auto& o = db.peptidoforms[static_cast<size_t>(cands[j].pf_idx)];
                    if (o.seq_idx != pf.seq_idx) {
                        next_comb = cands[j].comb;
                        next_pll = cands[j].poisson_ll;
                        next_xc = cands[j].xcorr;
                        break;
                    }
                }
                PsmHit h{};
                h.spec_idx = sidx;
                h.scan_num = run.scan_num[static_cast<size_t>(sidx)];
                h.pf_idx = cs.pf_idx;
                h.pair_id = pf.pair_id;
                h.decoy_rank = pf.decoy_rank;
                h.orig_pep_id = pf.orig_pep_id;
                h.seq_idx = pf.seq_idx;
                h.mod_pos[0] = pf.mod_pos[0]; h.mod_pos[1] = pf.mod_pos[1];
                h.mod_type[0] = pf.mod_type[0]; h.mod_type[1] = pf.mod_type[1];
                h.n_mods = pf.n_mods;
                h.missed = pf.missed;
                h.charge = cs.charge;
                h.isotope_err = cs.iso_err;
                h.rank = static_cast<uint8_t>(r);
                h.rt_min = rt_s;
                h.exp_mz = pmz;
                h.calc_mass = pf.neutral_mass;
                h.pre_ppm = cs.pre_ppm;
                h.pre_da = cs.pre_da;
                h.hyperscore = cs.hyperscore;
                h.poisson_ll = cs.poisson_ll;
                h.xcorr = cs.xcorr;
                h.xcorr_z = cs.xcorr_z;
                h.delta_xcorr = (cs.xcorr - next_xc) / std::max(0.5, std::abs(cs.xcorr));
                h.nl_xcorr = cs.nl_xcorr;
                h.comb_score = cs.comb;
                h.delta_next = cs.comb - next_comb;
                h.delta_poisson = cs.poisson_ll - next_pll;
                h.matched_int_frac = cs.matched_int_frac;
                h.sqrt_cosine = cs.sqrt_cosine;
                h.series_cont = cs.series_cont;
                h.max_run = cs.max_run;
                h.n_b = cs.n_b;
                h.n_y = cs.n_y;
                h.n_b2 = cs.n_b2;
                h.n_y2 = cs.n_y2;
                h.n_theo = cs.n_theo;
                h.frag_rms_err = cs.frag_rms_err;
                h.frag_mass_ll = cs.frag_mass_ll;
                compute_frag_err_stats(pf, cs.charge, h);
                h.spec_cand_count = static_cast<double>(n_eval);
                h.spec_score_mean = mean_s;
                h.spec_score_std = std_s;
                h.spec_score_max2 = next_comb;
                if (compute_ms1 && nearest_ms1_pos >= 0) {
                    double mono_mz = ((pf.neutral_mass / static_cast<double>(cs.charge)) + MASS_PROTON) * (1.0 + pre_shift_ppm * 1e-6);
                    bool hit_c = false;
                    for (int k = 0; k < n_ms1_cache; ++k) {
                        if (ms1_cache[k].z == cs.charge && std::abs(ms1_cache[k].mono_mz - mono_mz) < 1e-6) {
                            h.ms1_iso_cos = ms1_cache[k].cos;
                            h.ms1_ppm = ms1_cache[k].ppm;
                            h.ms1_log_int = ms1_cache[k].log_int;
                            h.ms1_apex_dt = ms1_cache[k].dt;
                            hit_c = true;
                            break;
                        }
                    }
                    if (!hit_c) {
                        detail::integrate_ms1_xic(
                            run, ms1_indices, ms1_rts, nearest_ms1_pos, rt_s,
                            mono_mz, cs.charge, pf.neutral_mass,
                            std::max(10.0, pre_tol_ppm),
                            h.ms1_iso_cos, h.ms1_ppm, h.ms1_log_int, h.ms1_apex_dt
                        );
                        if (n_ms1_cache < 8) {
                            ms1_cache[n_ms1_cache++] = Ms1Cache{cs.charge, mono_mz, h.ms1_iso_cos, h.ms1_ppm, h.ms1_log_int, h.ms1_apex_dt};
                        }
                    }
                }
                out_vec.push_back(h);
            }
        }
    }

    size_t total = 0;
    for (const auto& v : per_spec) total += v.size();
    std::vector<PsmHit> hits;
    hits.reserve(total);
    for (const auto& v : per_spec) hits.insert(hits.end(), v.begin(), v.end());
    return hits;
}

// Compute MS1 XIC isotope cosine, apex ppm, log-area, and |rt_apex - rt_ms2| for selected DDA hits only.
// Disjoint-slice parallel over hits: 1t == Nt byte-identical.
inline void compute_dda_ms1_xic(
    const SpectraRun& run,
    const int32_t* spec_idx,
    const double* neutral_mass,
    const int8_t* charge,
    int64_t n_hits,
    double pre_shift_ppm,
    double pre_tol_ppm,
    double* out_cos,
    double* out_ppm,
    double* out_log_int,
    double* out_apex_dt,
    int n_threads = 0
) {
    for (int64_t i = 0; i < n_hits; ++i) {
        out_cos[i] = 0.0;
        out_ppm[i] = 0.0;
        out_log_int[i] = 0.0;
        out_apex_dt[i] = 0.0;
    }
    if (n_hits <= 0 || run.n_spectra <= 0) return;
    std::vector<int32_t> ms1_indices;
    std::vector<float> ms1_rts;
    for (int64_t i = 0; i < run.n_spectra; ++i) {
        if (run.ms_level[static_cast<size_t>(i)] == 1) {
            ms1_indices.push_back(static_cast<int32_t>(i));
            ms1_rts.push_back(run.rt_min[static_cast<size_t>(i)]);
        }
    }
    if (ms1_indices.empty()) return;
    if (ms1_rts.size() > 1) {
        auto rt_less = [](float a, float b) noexcept {
            const bool na = std::isnan(a), nb = std::isnan(b);
            if (na != nb) return !na;
            return a < b;
        };
        if (!std::is_sorted(ms1_rts.begin(), ms1_rts.end(), rt_less)) {
            std::stable_sort(ms1_indices.begin(), ms1_indices.end(), [&](int32_t a, int32_t b) {
                return rt_less(run.rt_min[static_cast<size_t>(a)], run.rt_min[static_cast<size_t>(b)]);
            });
            for (size_t i = 0; i < ms1_indices.size(); ++i) {
                ms1_rts[i] = run.rt_min[static_cast<size_t>(ms1_indices[i])];
            }
        }
    }
    const double tol_use = std::max(10.0, pre_tol_ppm);
    const double sh = 1.0 + pre_shift_ppm * 1e-6;
#ifdef _OPENMP
    int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 128)
#else
    (void)n_threads;
#endif
    for (int64_t i = 0; i < n_hits; ++i) {
        int32_t sidx = spec_idx[i];
        if (sidx < 0 || sidx >= run.n_spectra) continue;
        int32_t z = static_cast<int32_t>(charge[i]);
        if (z <= 0) continue;
        float rt_s = run.rt_min[static_cast<size_t>(sidx)];
        auto it = std::lower_bound(ms1_rts.begin(), ms1_rts.end(), rt_s);
        int32_t npos = 0;
        if (it == ms1_rts.end()) npos = static_cast<int32_t>(ms1_rts.size() - 1);
        else if (it != ms1_rts.begin()) {
            size_t i1 = static_cast<size_t>(it - ms1_rts.begin());
            npos = static_cast<int32_t>((rt_s - ms1_rts[i1 - 1] <= ms1_rts[i1] - rt_s) ? (i1 - 1) : i1);
        }
        double mono_mz = ((neutral_mass[i] / static_cast<double>(z)) + MASS_PROTON) * sh;
        detail::integrate_ms1_xic(
            run, ms1_indices, ms1_rts, npos, rt_s, mono_mz, z, neutral_mass[i], tol_use,
            out_cos[i], out_ppm[i], out_log_int[i], out_apex_dt[i]
        );
    }
}

} // namespace cupella
