#pragma once
#include "chemistry.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cupella {

struct BuiltDecoyLib {
    std::vector<double> prec_mz;
    std::vector<int32_t> charge;
    std::vector<double> irt;
    std::vector<int32_t> pair_id;
    std::vector<int32_t> decoy_rank;
    std::vector<int32_t> orig_tgt_idx; // index into input target list
    std::vector<std::string> pep_seq;
    std::vector<int64_t> frag_offsets;
    std::vector<double> frag_mz;
    std::vector<float> frag_int;
};

namespace detail_lib {

// 20 standard amino acids sorted strictly by monoisotopic residue mass (with static carbamidomethyl-C).
inline constexpr char AA20_BY_MASS[20] = {
    'G', 'A', 'S', 'P', 'V', 'T', 'I', 'L', 'N', 'D',
    'Q', 'K', 'E', 'M', 'H', 'F', 'R', 'C', 'Y', 'W'
};

inline int aa_to_idx20(char c) {
    static const std::array<int8_t, 128> lut = []() {
        std::array<int8_t, 128> t{};
        t.fill(-1);
        for (int i = 0; i < 20; ++i) t[static_cast<unsigned char>(AA20_BY_MASS[i])] = static_cast<int8_t>(i);
        return t;
    }();
    unsigned char uc = static_cast<unsigned char>(c);
    return (uc < 128) ? static_cast<int>(lut[uc]) : -1;
}

inline bool is_safe_mass_shift(double dm) {
    double a = std::abs(dm);
    if (a < 0.05) return false;                                // identical / I-L / Q-K
    if (std::abs(a - MASS_C13_DIFF) < 0.05) return false;      // 13C M+1 bleed-through
    if (std::abs(a - 2.0 * MASS_C13_DIFF) < 0.05) return false; // 13C M+2 bleed-through
    return true;
}

// Acklam's rational approximation to the standard normal inverse CDF (relative error < 1.15e-9).
inline double norm_ppf(double p) {
    p = std::clamp(p, 1e-12, 1.0 - 1e-12);
    static constexpr double a[6] = {
        -3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00
    };
    static constexpr double b[5] = {
        -5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01
    };
    static constexpr double c[6] = {
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00
    };
    static constexpr double d[4] = {
         7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
         3.754408661907416e+00
    };
    constexpr double plow = 0.02425;
    constexpr double phigh = 1.0 - plow;
    if (p < plow) {
        double q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    if (p <= phigh) {
        double q = p - 0.5;
        double r = q * q;
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
               (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    }
    double q = std::sqrt(-2.0 * std::log(1.0 - p));
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
}

inline double norm_cdf(double z) {
    return 0.5 * std::erfc(-z * 0.70710678118654752440);
}

// Empirical quantile-normal transform over the library target iRT distribution (strictly monotone,
// scale-invariant, handles arbitrary iRT units and sigmoid boundary saturation without clipping pile-up).
struct ProbitQuantileMap {
    static constexpr int M = 1024;
    static constexpr double Q_LO = 5e-4;
    static constexpr double Q_HI = 1.0 - 5e-4;
    std::array<double, M + 1> qv{};
    bool valid = false;

    void fit(std::vector<double>& vals) {
        valid = false;
        if (vals.size() < 200) return;
        std::sort(vals.begin(), vals.end());
        if (!((vals.back() - vals.front()) > 1e-6)) return;
        const double nm1 = static_cast<double>(vals.size() - 1);
        for (int k = 0; k <= M; ++k) {
            double q = Q_LO + (Q_HI - Q_LO) * (static_cast<double>(k) / static_cast<double>(M));
            double pos = q * nm1;
            size_t lo = static_cast<size_t>(pos);
            size_t hi = std::min(lo + 1, vals.size() - 1);
            double frac = pos - static_cast<double>(lo);
            qv[static_cast<size_t>(k)] = vals[lo] * (1.0 - frac) + vals[hi] * frac;
        }
        valid = (qv[M] - qv[0] > 1e-6);
    }

    double to_z(double y) const {
        if (y <= qv[0]) return norm_ppf(Q_LO);
        if (y >= qv[M]) return norm_ppf(Q_HI);
        auto it = std::upper_bound(qv.begin(), qv.end(), y);
        int hi = std::clamp(static_cast<int>(it - qv.begin()), 1, M);
        int lo = hi - 1;
        int t_lo = lo;
        while (t_lo > 0 && qv[static_cast<size_t>(t_lo)] == qv[static_cast<size_t>(lo)]
               && qv[static_cast<size_t>(lo)] == qv[static_cast<size_t>(hi)]) {
            --t_lo;
        }
        double denom = qv[static_cast<size_t>(hi)] - qv[static_cast<size_t>(lo)];
        double kf = (denom > 1e-15)
            ? (static_cast<double>(lo) + (y - qv[static_cast<size_t>(lo)]) / denom)
            : (0.5 * static_cast<double>(t_lo + hi));
        double q = Q_LO + (Q_HI - Q_LO) * (kf / static_cast<double>(M));
        return norm_ppf(q);
    }

    double from_z(double z) const {
        double q = std::clamp(norm_cdf(z), Q_LO, Q_HI);
        double pos = ((q - Q_LO) / (Q_HI - Q_LO)) * static_cast<double>(M);
        int lo = std::clamp(static_cast<int>(pos), 0, M - 1);
        int hi = lo + 1;
        double frac = pos - static_cast<double>(lo);
        return qv[static_cast<size_t>(lo)] * (1.0 - frac) + qv[static_cast<size_t>(hi)] * frac;
    }
};

// Solve a small dense linear system A * x = b (N x N) via Gaussian elimination with partial pivoting.
template <int N>
inline bool solve_linear_dense(std::vector<double>& aug, std::array<double, N>& x) {
    constexpr int C = N + 1;
    auto at = [&](int r, int c) -> double& { return aug[static_cast<size_t>(r) * C + static_cast<size_t>(c)]; };
    for (int col = 0; col < N; ++col) {
        int piv = col;
        double best = std::abs(at(col, col));
        for (int r = col + 1; r < N; ++r) {
            double v = std::abs(at(r, col));
            if (v > best) { best = v; piv = r; }
        }
        if (!(best > 1e-12)) return false;
        if (piv != col) {
            for (int c = col; c < C; ++c) std::swap(at(piv, c), at(col, c));
        }
        const double inv_p = 1.0 / at(col, col);
        for (int c = col; c < C; ++c) at(col, c) *= inv_p;
        for (int r = col + 1; r < N; ++r) {
            const double f = at(r, col);
            if (f == 0.0) continue;
            for (int c = col; c < C; ++c) at(r, c) -= f * at(col, c);
        }
    }
    for (int r = N - 1; r >= 0; --r) {
        double s = at(r, N);
        for (int c = r + 1; c < N; ++c) s -= at(r, c) * x[static_cast<size_t>(c)];
        x[static_cast<size_t>(r)] = s;
    }
    return true;
}

// Blind, scale-invariant, terminal-aware 124-parameter Ridge model in empirical quantile-normal
// (probit) iRT space: AA(20) + AA/L(20) + pos1(20) + posL2(20) + pos1/L(20) + posL2/L(20) + L + 1/L + z + 1.
// Fit single-threaded for bit-identical 1t == Nt parity. Propagates the differential shift across
// mutated terminal loci while preserving the target iRT marginal distribution and tail saturation.
struct ProbitIrtModel {
    static constexpr int D = 124;
    ProbitQuantileMap qmap;
    std::array<double, 20> w_aa{};
    std::array<double, 20> w_aaL{};
    std::array<double, 20> w_p1{};
    std::array<double, 20> w_pl2{};
    std::array<double, 20> w_p1L{};
    std::array<double, 20> w_pl2L{};
    bool valid = false;

    void fit(
        const std::vector<std::string>& tgt_seq,
        const int32_t* tgt_charge,
        const double* tgt_irt,
        const int64_t* tgt_foff
    ) {
        valid = false;
        w_aa.fill(0.0); w_aaL.fill(0.0);
        w_p1.fill(0.0); w_pl2.fill(0.0);
        w_p1L.fill(0.0); w_pl2L.fill(0.0);

        const int64_t n_tgt = static_cast<int64_t>(tgt_seq.size());
        const int64_t step = std::max<int64_t>(1, n_tgt / 120000);
        std::vector<int64_t> idxs;
        std::vector<double> vals;
        idxs.reserve(static_cast<size_t>(n_tgt / step + 16));
        vals.reserve(static_cast<size_t>(n_tgt / step + 16));
        for (int64_t i = 0; i < n_tgt; i += step) {
            const std::string& s = tgt_seq[static_cast<size_t>(i)];
            if (s.size() < 5 || (tgt_foff[i + 1] - tgt_foff[i]) < 3) continue;
            if (!std::isfinite(tgt_irt[i])) continue;
            idxs.push_back(i);
            vals.push_back(tgt_irt[i]);
        }
        qmap.fit(vals);
        if (!qmap.valid || idxs.size() < 200) return;

        constexpr int C = D + 1;
        std::vector<double> aug(static_cast<size_t>(D) * C, 0.0);
        auto at = [&](int r, int c) -> double& { return aug[static_cast<size_t>(r) * C + static_cast<size_t>(c)]; };

        std::array<double, 20> cnt{};
        int nz_idx[50];
        double nz_val[50];
        for (int64_t i : idxs) {
            const std::string& s = tgt_seq[static_cast<size_t>(i)];
            const size_t L = s.size();
            const double dL = static_cast<double>(L);
            const double invL = 1.0 / dL;
            const double y = qmap.to_z(tgt_irt[i]);
            cnt.fill(0.0);
            for (char ch : s) {
                int j = aa_to_idx20(ch);
                if (j >= 0) cnt[static_cast<size_t>(j)] += 1.0;
            }
            int m = 0;
            for (int j = 0; j < 20; ++j) {
                if (cnt[static_cast<size_t>(j)] > 0.0) {
                    nz_idx[m] = j; nz_val[m] = cnt[static_cast<size_t>(j)]; ++m;
                    nz_idx[m] = 20 + j; nz_val[m] = cnt[static_cast<size_t>(j)] * invL; ++m;
                }
            }
            int j1 = aa_to_idx20(s[1]);
            int jl2 = aa_to_idx20(s[L - 2]);
            if (j1 >= 0) {
                nz_idx[m] = 40 + j1; nz_val[m] = 1.0; ++m;
                nz_idx[m] = 80 + j1; nz_val[m] = invL; ++m;
            }
            if (jl2 >= 0) {
                nz_idx[m] = 60 + jl2; nz_val[m] = 1.0; ++m;
                nz_idx[m] = 100 + jl2; nz_val[m] = invL; ++m;
            }
            nz_idx[m] = 120; nz_val[m] = dL; ++m;
            nz_idx[m] = 121; nz_val[m] = invL; ++m;
            nz_idx[m] = 122; nz_val[m] = static_cast<double>(std::max<int32_t>(1, tgt_charge[i])); ++m;
            nz_idx[m] = 123; nz_val[m] = 1.0; ++m;

            for (int a = 0; a < m; ++a) {
                int ra = nz_idx[a];
                double va = nz_val[a];
                at(ra, D) += va * y;
                for (int b = a; b < m; ++b) {
                    int rb = nz_idx[b];
                    double vv = va * nz_val[b];
                    if (ra <= rb) at(ra, rb) += vv;
                    else at(rb, ra) += vv;
                }
            }
        }
        for (int r = 0; r < D; ++r) {
            for (int c = r + 1; c < D; ++c) at(c, r) = at(r, c);
        }
        const double lam = std::max(10.0, 1e-4 * static_cast<double>(idxs.size()));
        for (int j = 0; j < D - 1; ++j) at(j, j) += lam;
        at(D - 1, D - 1) += 1e-9;

        std::array<double, D> sol{};
        if (!solve_linear_dense<D>(aug, sol)) return;
        for (double v : sol) if (!std::isfinite(v)) return;
        for (int j = 0; j < 20; ++j) {
            w_aa[static_cast<size_t>(j)] = sol[static_cast<size_t>(j)];
            w_aaL[static_cast<size_t>(j)] = sol[static_cast<size_t>(20 + j)];
            w_p1[static_cast<size_t>(j)] = sol[static_cast<size_t>(40 + j)];
            w_pl2[static_cast<size_t>(j)] = sol[static_cast<size_t>(60 + j)];
            w_p1L[static_cast<size_t>(j)] = sol[static_cast<size_t>(80 + j)];
            w_pl2L[static_cast<size_t>(j)] = sol[static_cast<size_t>(100 + j)];
        }
        valid = true;
    }

    double predict_shifted(double tgt_irt, int o1, int n1, int o2, int n2, double invL) const {
        if (!valid || !std::isfinite(tgt_irt)) return tgt_irt;
        double dz = 0.0;
        if (o1 >= 0 && n1 >= 0) {
            dz += (w_aa[static_cast<size_t>(n1)] - w_aa[static_cast<size_t>(o1)])
                + (w_aaL[static_cast<size_t>(n1)] - w_aaL[static_cast<size_t>(o1)]) * invL
                + (w_p1[static_cast<size_t>(n1)] - w_p1[static_cast<size_t>(o1)])
                + (w_p1L[static_cast<size_t>(n1)] - w_p1L[static_cast<size_t>(o1)]) * invL;
        }
        if (o2 >= 0 && n2 >= 0) {
            dz += (w_aa[static_cast<size_t>(n2)] - w_aa[static_cast<size_t>(o2)])
                + (w_aaL[static_cast<size_t>(n2)] - w_aaL[static_cast<size_t>(o2)]) * invL
                + (w_pl2[static_cast<size_t>(n2)] - w_pl2[static_cast<size_t>(o2)])
                + (w_pl2L[static_cast<size_t>(n2)] - w_pl2L[static_cast<size_t>(o2)]) * invL;
        }
        return qmap.from_z(qmap.to_z(tgt_irt) + dz);
    }
};

// Exact p-stationary 20x20 Markov transition table via Sinkhorn-Knopp scaling on a safe-shift kernel.
// Guarantees sum_i p_i P(j|i) = p_j while forbidding identical / isobaric / 13C-bleed shifts.
struct StationaryKernel20 {
    std::array<std::array<double, 20>, 20> row_cdf{};
    std::array<uint8_t, 20> row_ok{};

    void build(const std::array<double, 20>& p_in, const std::array<std::array<double, 20>, 20>& K) {
        row_ok.fill(0);
        std::array<uint8_t, 20> act{};
        for (int i = 0; i < 20; ++i) act[static_cast<size_t>(i)] = (p_in[static_cast<size_t>(i)] > 1e-12) ? 1 : 0;
        for (int it = 0; it < 5; ++it) {
            for (int i = 0; i < 20; ++i) {
                if (!act[static_cast<size_t>(i)]) continue;
                double deg = 0.0;
                for (int j = 0; j < 20; ++j) if (act[static_cast<size_t>(j)]) deg += K[static_cast<size_t>(i)][static_cast<size_t>(j)];
                if (!(deg > 0.0)) act[static_cast<size_t>(i)] = 0;
            }
        }
        int n_act = 0;
        double psum = 0.0;
        for (int i = 0; i < 20; ++i) {
            if (act[static_cast<size_t>(i)]) { ++n_act; psum += p_in[static_cast<size_t>(i)]; }
        }
        if (n_act < 2 || !(psum > 0.0)) return;

        std::array<double, 20> pa{}, u{}, v{};
        for (int i = 0; i < 20; ++i) {
            pa[static_cast<size_t>(i)] = act[static_cast<size_t>(i)] ? (p_in[static_cast<size_t>(i)] / psum) : 0.0;
            u[static_cast<size_t>(i)] = 1.0;
            v[static_cast<size_t>(i)] = 1.0;
        }
        for (int it = 0; it < 60; ++it) {
            for (int i = 0; i < 20; ++i) {
                if (!act[static_cast<size_t>(i)]) { u[static_cast<size_t>(i)] = 0.0; continue; }
                double s = 0.0;
                for (int j = 0; j < 20; ++j) if (act[static_cast<size_t>(j)]) s += K[static_cast<size_t>(i)][static_cast<size_t>(j)] * v[static_cast<size_t>(j)];
                u[static_cast<size_t>(i)] = (s > 1e-30) ? (pa[static_cast<size_t>(i)] / s) : 0.0;
            }
            for (int j = 0; j < 20; ++j) {
                if (!act[static_cast<size_t>(j)]) { v[static_cast<size_t>(j)] = 0.0; continue; }
                double s = 0.0;
                for (int i = 0; i < 20; ++i) if (act[static_cast<size_t>(i)]) s += K[static_cast<size_t>(i)][static_cast<size_t>(j)] * u[static_cast<size_t>(i)];
                v[static_cast<size_t>(j)] = (s > 1e-30) ? (pa[static_cast<size_t>(j)] / s) : 0.0;
            }
        }
        for (int i = 0; i < 20; ++i) {
            if (!act[static_cast<size_t>(i)]) continue;
            double rs = 0.0;
            for (int j = 0; j < 20; ++j) {
                if (act[static_cast<size_t>(j)]) rs += u[static_cast<size_t>(i)] * K[static_cast<size_t>(i)][static_cast<size_t>(j)] * v[static_cast<size_t>(j)];
            }
            if (!(rs > 1e-30)) continue;
            double acc = 0.0;
            int last_nz = i;
            for (int j = 0; j < 20; ++j) {
                if (act[static_cast<size_t>(j)]) {
                    double pij = (u[static_cast<size_t>(i)] * K[static_cast<size_t>(i)][static_cast<size_t>(j)] * v[static_cast<size_t>(j)]) / rs;
                    if (pij > 0.0) last_nz = j;
                    acc += pij;
                }
                row_cdf[static_cast<size_t>(i)][static_cast<size_t>(j)] = acc;
            }
            if (last_nz != i && acc > 0.5) {
                row_cdf[static_cast<size_t>(i)][19] = 1.0;
                row_ok[static_cast<size_t>(i)] = 1;
            }
        }
    }

    int sample(int cur, double u01) const {
        if (cur < 0 || cur >= 20 || !row_ok[static_cast<size_t>(cur)]) return -1;
        double v = u01 - std::floor(u01);
        const auto& rc = row_cdf[static_cast<size_t>(cur)];
        auto it = std::upper_bound(rc.begin(), rc.end(), v);
        return (it == rc.end()) ? 19 : static_cast<int>(it - rc.begin());
    }
};

inline double ch2_fallback(double orig_m, int k, int64_t f, int64_t i, uint8_t fz, double mz_lo, double mz_hi) {
    constexpr double MASS_CH2 = 14.0156500642;
    double off = static_cast<double>(k + 1) * MASS_CH2 / static_cast<double>(std::max<uint8_t>(1, fz));
    double sgn = (((i + f + k) & 1) == 0) ? 1.0 : -1.0;
    double cand = orig_m + sgn * off;
    if (cand < mz_lo) cand = orig_m + off;
    if (cand > mz_hi) cand = orig_m - off;
    return cand;
}

inline int first_idx_ge(const double aa_m20[20], double thresh) {
    int c = 0;
    while (c < 20 && aa_m20[c] < thresh) ++c;
    return c;
}

} // namespace detail_lib

// Build target + m paired terminal-mutated decoy precursors using conditional Sinkhorn-Knopp
// p-stationary Markov transport at positions 1 and L-2 (disjoint slices, 1t == Nt, 100% blind
// to protein/species labels). Affinity scales (tau_m, tau_w) are derived directly as the mean
// m-th nearest safe-neighbor distance in residue mass and empirical probit hydrophobicity.
// Conditioning pos 1 on (b2_state, feasible cutoff) and pos L-2 on (y2_state, C-term, cutoff)
// removes boundary rejection depletion and preserves b2+/y2+ inclusion rates across targets and
// decoys. Each decoy's precursor m/z matches its mutated sequence and its iRT is shifted in
// empirical quantile-normal (probit) space by a terminal-aware 124-parameter Ridge model.
// ion_type_code: 0='b', 1='y', 2=other/shift.

// Project a target's modified sequence string onto its mutated decoy sequence (same length L;
// only positions 1 and L-2 mutate in expand_library_with_decoys_cpp). Preserves N-terminal and
// per-residue modification tags so decoy theoretical b/y ions match shifted library fragment m/z
// 100% symmetrically. Drops Carbamidomethyl/UniMod:4 when a mutated C becomes non-C (since
// AA20_BY_MASS already includes static carbamidomethyl-C mass in db/dy).
inline std::string project_mod_seq_to_decoy(
    std::string_view tgt_mseq,
    std::string_view dseq,
    int32_t decoy_rank
) {
    auto is_carbam_tag = [](std::string_view tag) noexcept -> bool {
        if (tag == "UniMod:4" || tag == "UNIMOD:4" || tag == "Carbamidomethyl") return true;
        if (!tag.empty() && (tag[0] == '+' || (tag[0] >= '0' && tag[0] <= '9'))) {
            char buf[48];
            size_t len = std::min(tag.size(), sizeof(buf) - 1);
            std::memcpy(buf, tag.data(), len);
            buf[len] = '\0';
            char* endp = nullptr;
            double v = std::strtod(buf, &endp);
            if (endp != buf && std::isfinite(v) && std::abs(v - 57.021463735) < 0.01) return true;
        }
        return false;
    };
    std::string out;
    out.reserve(tgt_mseq.size() + 16);
    out.append("DECOY_");
    out.append(std::to_string(decoy_rank));
    out.push_back('_');
    if (tgt_mseq.empty() || dseq.empty()) {
        out.append(dseq);
        return out;
    }
    const bool tgt_explicit_carbam = (tgt_mseq.find("UniMod:4") != std::string_view::npos ||
                                      tgt_mseq.find("UNIMOD:4") != std::string_view::npos ||
                                      tgt_mseq.find("Carbamidomethyl") != std::string_view::npos);
    size_t pos = 0;
    size_t res_idx = 0;
    const size_t n = tgt_mseq.size();
    while (pos < n) {
        char c = tgt_mseq[pos];
        if (c == '_' || c == '-') {
            out.push_back(c);
            ++pos;
            continue;
        }
        if (c == '(' || c == '[') {
            char close = (c == '(') ? ')' : ']';
            size_t end = tgt_mseq.find(close, pos + 1);
            if (end == std::string_view::npos) { out.append(tgt_mseq.substr(pos)); break; }
            out.append(tgt_mseq.substr(pos, end - pos + 1));
            pos = end + 1;
            continue;
        }
        if (detail_lib::aa_to_idx20(c) >= 0 && res_idx < dseq.size()) {
            char dc = dseq[res_idx];
            out.push_back(dc);
            ++pos;
            bool had_carbam = false;
            while (pos < n && (tgt_mseq[pos] == '(' || tgt_mseq[pos] == '[')) {
                char close = (tgt_mseq[pos] == '(') ? ')' : ']';
                size_t end = tgt_mseq.find(close, pos + 1);
                if (end == std::string_view::npos) { out.append(tgt_mseq.substr(pos)); pos = n; break; }
                std::string_view inner = tgt_mseq.substr(pos + 1, end - pos - 1);
                bool cb = is_carbam_tag(inner);
                if (cb) had_carbam = true;
                if (!(c == 'C' && dc != 'C' && cb)) {
                    out.append(tgt_mseq.substr(pos, end - pos + 1));
                }
                pos = end + 1;
            }
            if (c != 'C' && dc == 'C' && tgt_explicit_carbam && !had_carbam) {
                out.append("(UniMod:4)");
            }
            ++res_idx;
        } else {
            out.push_back(c);
            ++pos;
        }
    }
    if (res_idx != dseq.size()) {
        out.assign("DECOY_");
        out.append(std::to_string(decoy_rank));
        out.push_back('_');
        out.append(dseq);
    }
    return out;
}

inline BuiltDecoyLib expand_library_with_decoys(
    const std::vector<std::string>& tgt_seq,
    const double* tgt_pmz,
    const int32_t* tgt_charge,
    const double* tgt_irt,
    const int64_t* tgt_foff,
    const double* tgt_fmz,
    const float* tgt_fint,
    const uint8_t* tgt_ftype,
    const int16_t* tgt_fnum,
    const uint8_t* tgt_fz,
    int n_decoys_per_target,
    int n_threads = 0,
    uint64_t decoy_seed = 0ULL
) {
    using namespace detail_lib;
    const int64_t n_tgt = static_cast<int64_t>(tgt_seq.size());
    const auto& aa = aa_mass_table(true);

    double aa_m20[20];
    for (int i = 0; i < 20; ++i) aa_m20[i] = aa[static_cast<unsigned char>(AA20_BY_MASS[i])];

    std::unordered_set<std::string> forbidden_il;
    forbidden_il.reserve(static_cast<size_t>(n_tgt) * 2 + 16);

    double lib_mz_lo = 1e9, lib_mz_hi = 0.0;
    double lib_pmz_lo = 1e9, lib_pmz_hi = 0.0;
    for (int64_t i = 0; i < n_tgt; ++i) {
        const std::string& seq = tgt_seq[static_cast<size_t>(i)];
        forbidden_il.insert(normalize_il(seq));
        int64_t fo = tgt_foff[i], fe = tgt_foff[i + 1];
        if (seq.size() < 5 || (fe - fo) < 3) continue;
        if (tgt_pmz[i] < lib_pmz_lo) lib_pmz_lo = tgt_pmz[i];
        if (tgt_pmz[i] > lib_pmz_hi) lib_pmz_hi = tgt_pmz[i];
        for (int64_t f = fo; f < fe; ++f) {
            double m = tgt_fmz[f];
            if (m < lib_mz_lo) lib_mz_lo = m;
            if (m > lib_mz_hi) lib_mz_hi = m;
        }
    }
    if (lib_mz_lo > lib_mz_hi) { lib_mz_lo = 200.0; lib_mz_hi = 1800.0; }
    if (lib_pmz_lo > lib_pmz_hi) { lib_pmz_lo = 350.0; lib_pmz_hi = 1250.0; }
    const double mz_lo = std::clamp(lib_mz_lo - 1e-4, 50.0, 1000.0);
    const double mz_hi = std::clamp(lib_mz_hi + 1e-4, 400.0, 4000.0);

    // Measure empirical conditional terminal-AA marginals:
    // pos 1: (b2_st in {0: b2<mz_lo & !inlib, 1: b2>=mz_lo & !inlib, 2: inlib}, clo in 0..20)
    // pos L-2: (y2_st in {0: !inlib, 1: inlib}, cterm in {0: K, 1: R, 2: other})
    std::array<double, 20> cnt_p1_all{}, cnt_pl2_all{};
    cnt_p1_all.fill(0.5); cnt_pl2_all.fill(0.5);
    std::array<std::array<double, 20>, 3> cnt_p1_st{};
    for (auto& r : cnt_p1_st) r.fill(0.5);
    std::array<std::array<std::array<double, 20>, 21>, 3> cnt_p1_sub{};
    for (auto& a1 : cnt_p1_sub) for (auto& a2 : a1) a2.fill(0.0);

    std::array<std::array<double, 20>, 2> cnt_pl2_st{};
    for (auto& r : cnt_pl2_st) r.fill(0.5);
    std::array<std::array<std::array<double, 20>, 3>, 2> cnt_pl2_ct{};
    for (auto& a1 : cnt_pl2_ct) for (auto& a2 : a1) a2.fill(0.0);

    for (int64_t i = 0; i < n_tgt; ++i) {
        const std::string& seq = tgt_seq[static_cast<size_t>(i)];
        int64_t fo = tgt_foff[i], fe = tgt_foff[i + 1];
        const size_t L = seq.size();
        if (L < 5 || (fe - fo) < 3) continue;
        int i0 = aa_to_idx20(seq[0]);
        int i1 = aa_to_idx20(seq[1]);
        int il2 = aa_to_idx20(seq[L - 2]);
        int il1 = aa_to_idx20(seq[L - 1]);
        if (i0 < 0 || i1 < 0 || il2 < 0 || il1 < 0) continue;
        bool has_b2 = false, has_y2 = false;
        for (int64_t f = fo; f < fe; ++f) {
            if (tgt_ftype[f] == 0 && tgt_fnum[f] == 2 && tgt_fz[f] == 1) has_b2 = true;
            else if (tgt_ftype[f] == 1 && tgt_fnum[f] == 2 && tgt_fz[f] == 1) has_y2 = true;
        }
        double b2m = aa_m20[i0] + aa_m20[i1] + MASS_PROTON;
        int bs = has_b2 ? 2 : ((b2m >= mz_lo) ? 1 : 0);
        int clo = first_idx_ge(aa_m20, mz_lo - aa_m20[i0] - MASS_PROTON);
        cnt_p1_all[static_cast<size_t>(i1)] += 1.0;
        cnt_p1_st[static_cast<size_t>(bs)][static_cast<size_t>(i1)] += 1.0;
        cnt_p1_sub[static_cast<size_t>(bs)][static_cast<size_t>(clo)][static_cast<size_t>(i1)] += 1.0;

        int ys = has_y2 ? 1 : 0;
        int ct = (seq[L - 1] == 'K') ? 0 : ((seq[L - 1] == 'R') ? 1 : 2);
        cnt_pl2_all[static_cast<size_t>(il2)] += 1.0;
        cnt_pl2_st[static_cast<size_t>(ys)][static_cast<size_t>(il2)] += 1.0;
        cnt_pl2_ct[static_cast<size_t>(ys)][static_cast<size_t>(ct)][static_cast<size_t>(il2)] += 1.0;
    }

    ProbitIrtModel irt_mod;
    irt_mod.fit(tgt_seq, tgt_charge, tgt_irt, tgt_foff);

    // Derive characteristic (mass, probit-iRT) scales directly from the mean m-th nearest safe-neighbor distance.
    const int nn_k = std::clamp(n_decoys_per_target - 1, 0, 14);
    auto mean_knn_scale = [&](const auto& arr) -> double {
        double acc = 0.0;
        for (int i = 0; i < 20; ++i) {
            double ds[20];
            int nc = 0;
            for (int j = 0; j < 20; ++j) {
                if (is_safe_mass_shift(aa_m20[j] - aa_m20[i])) ds[nc++] = std::abs(arr[static_cast<size_t>(j)] - arr[static_cast<size_t>(i)]);
            }
            std::sort(ds, ds + nc);
            acc += ds[std::min(nn_k, nc - 1)];
        }
        return acc / 20.0;
    };
    std::array<double, 20> ma{};
    for (int i = 0; i < 20; ++i) ma[static_cast<size_t>(i)] = aa_m20[i];
    const double tau_m = std::max(1.0, mean_knn_scale(ma));
    const double tau_w = mean_knn_scale(irt_mod.w_aa);

    std::array<std::array<double, 20>, 20> K_loc{}, K_unif{};
    for (int i = 0; i < 20; ++i) {
        for (int j = 0; j < 20; ++j) {
            if (!is_safe_mass_shift(aa_m20[j] - aa_m20[i])) continue;
            K_unif[static_cast<size_t>(i)][static_cast<size_t>(j)] = 1.0;
            double dist = std::abs(aa_m20[j] - aa_m20[i]) / tau_m;
            if (tau_w > 1e-6) {
                dist += std::abs(irt_mod.w_aa[static_cast<size_t>(j)] - irt_mod.w_aa[static_cast<size_t>(i)]) / tau_w;
            }
            K_loc[static_cast<size_t>(i)][static_cast<size_t>(j)] = std::exp(-dist);
        }
    }

    StationaryKernel20 P1_fb, P2_fb, P1_unif, P2_unif;
    P1_fb.build(cnt_p1_all, K_loc);
    P2_fb.build(cnt_pl2_all, K_loc);
    P1_unif.build(cnt_p1_all, K_unif);
    P2_unif.build(cnt_pl2_all, K_unif);

    std::array<std::array<StationaryKernel20, 21>, 3> P1_tab{};
    for (int bs = 0; bs < 3; ++bs) {
        double st_tot = 0.0;
        for (int j = 0; j < 20; ++j) st_tot += cnt_p1_st[static_cast<size_t>(bs)][static_cast<size_t>(j)];
        for (int clo = 0; clo <= 20; ++clo) {
            std::array<double, 20> ps{};
            for (int j = 0; j < 20; ++j) {
                bool in_dom = (bs == 0) ? (j < clo) : (j >= clo);
                if (!in_dom) continue;
                double prior = 20.0 * (cnt_p1_st[static_cast<size_t>(bs)][static_cast<size_t>(j)] / std::max(1.0, st_tot));
                ps[static_cast<size_t>(j)] = cnt_p1_sub[static_cast<size_t>(bs)][static_cast<size_t>(clo)][static_cast<size_t>(j)] + prior;
            }
            P1_tab[static_cast<size_t>(bs)][static_cast<size_t>(clo)].build(ps, K_loc);
        }
    }

    std::array<std::array<std::array<StationaryKernel20, 21>, 3>, 2> P2_tab{};
    for (int ys = 0; ys < 2; ++ys) {
        double st_tot = 0.0;
        for (int j = 0; j < 20; ++j) st_tot += cnt_pl2_st[static_cast<size_t>(ys)][static_cast<size_t>(j)];
        for (int ct = 0; ct < 3; ++ct) {
            for (int yclo = 0; yclo <= 20; ++yclo) {
                std::array<double, 20> ps{};
                for (int j = 0; j < 20; ++j) {
                    if (ys == 1 && j < yclo) continue;
                    double prior = 20.0 * (cnt_pl2_st[static_cast<size_t>(ys)][static_cast<size_t>(j)] / std::max(1.0, st_tot));
                    ps[static_cast<size_t>(j)] = cnt_pl2_ct[static_cast<size_t>(ys)][static_cast<size_t>(ct)][static_cast<size_t>(j)] + prior;
                }
                P2_tab[static_cast<size_t>(ys)][static_cast<size_t>(ct)][static_cast<size_t>(yclo)].build(ps, K_loc);
            }
        }
    }

    struct OneSlot {
        bool valid = false;
        std::vector<std::string> seqs; // 1 + m
        std::vector<double> pmz;       // 1 + m (exact precursor m/z matching each mutated decoy)
        std::vector<double> irt;       // 1 + m (probit-shifted iRT matching each mutated decoy)
        std::vector<double> fmz;       // (1 + m) * nf
    };
    std::vector<OneSlot> slots(static_cast<size_t>(n_tgt));

#ifdef _OPENMP
    int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 256)
#else
    (void)n_threads;
#endif
    for (int64_t i = 0; i < n_tgt; ++i) {
        const std::string& seq = tgt_seq[static_cast<size_t>(i)];
        int64_t fo = tgt_foff[i], fe = tgt_foff[i + 1];
        int64_t nf = fe - fo;
        const size_t L = seq.size();
        if (L < 5 || nf < 3) continue;

        const int i0 = aa_to_idx20(seq[0]);
        const int i1 = aa_to_idx20(seq[1]);
        const int il2 = aa_to_idx20(seq[L - 2]);
        const int il1 = aa_to_idx20(seq[L - 1]);
        const bool term_ok = (i0 >= 0 && i1 >= 0 && il2 >= 0 && il1 >= 0);
        const double invL = 1.0 / static_cast<double>(L);

        bool has_b2 = false, has_y2 = false;
        if (term_ok) {
            for (int64_t f = fo; f < fe; ++f) {
                if (tgt_ftype[f] == 0 && tgt_fnum[f] == 2 && tgt_fz[f] == 1) has_b2 = true;
                else if (tgt_ftype[f] == 1 && tgt_fnum[f] == 2 && tgt_fz[f] == 1) has_y2 = true;
            }
        }
        const int bs = term_ok ? (has_b2 ? 2 : ((aa_m20[i0] + aa_m20[i1] + MASS_PROTON >= mz_lo) ? 1 : 0)) : 0;
        const int clo = term_ok ? first_idx_ge(aa_m20, mz_lo - aa_m20[i0] - MASS_PROTON) : 0;
        const int ys = has_y2 ? 1 : 0;
        const int ct = (seq[L - 1] == 'K') ? 0 : ((seq[L - 1] == 'R') ? 1 : 2);
        const int yclo = term_ok ? first_idx_ge(aa_m20, mz_lo - aa_m20[il1] - MASS_H2O - MASS_PROTON) : 0;

        const StationaryKernel20* k1_ptr = &P1_fb;
        if (term_ok && P1_tab[static_cast<size_t>(bs)][static_cast<size_t>(clo)].row_ok[static_cast<size_t>(i1)]) {
            k1_ptr = &P1_tab[static_cast<size_t>(bs)][static_cast<size_t>(clo)];
        }
        const StationaryKernel20* k2_ptr = &P2_fb;
        if (term_ok && P2_tab[static_cast<size_t>(ys)][static_cast<size_t>(ct)][static_cast<size_t>(yclo)].row_ok[static_cast<size_t>(il2)]) {
            k2_ptr = &P2_tab[static_cast<size_t>(ys)][static_cast<size_t>(ct)][static_cast<size_t>(yclo)];
        }

        std::string seq_il = normalize_il(seq);
        uint64_t rng = fnv1a_64(seq_il) ^ 0xA5A55A5A12345678ULL ^ decoy_seed;
        constexpr double INV_2_53 = 1.0 / 9007199254740992.0;
        const double u1 = static_cast<double>(splitmix64(rng) >> 11) * INV_2_53;
        const double u2 = static_cast<double>(splitmix64(rng) >> 11) * INV_2_53;

        OneSlot& sl = slots[static_cast<size_t>(i)];
        sl.valid = true;
        sl.seqs.reserve(static_cast<size_t>(1 + n_decoys_per_target));
        sl.seqs.push_back(seq);
        sl.pmz.reserve(static_cast<size_t>(1 + n_decoys_per_target));
        sl.pmz.push_back(tgt_pmz[i]);
        sl.irt.reserve(static_cast<size_t>(1 + n_decoys_per_target));
        sl.irt.push_back(tgt_irt[i]);
        sl.fmz.resize(static_cast<size_t>(1 + n_decoys_per_target) * static_cast<size_t>(nf));
        for (int64_t f = 0; f < nf; ++f) sl.fmz[static_cast<size_t>(f)] = tgt_fmz[fo + f];

        std::vector<std::string> used_il;
        used_il.reserve(static_cast<size_t>(n_decoys_per_target));
        std::vector<double> used_db, used_dy;
        used_db.reserve(static_cast<size_t>(n_decoys_per_target));
        used_dy.reserve(static_cast<size_t>(n_decoys_per_target));

        const double denom = static_cast<double>(std::max(1, n_decoys_per_target));
        for (int k = 0; k < n_decoys_per_target; ++k) {
            const double off_b1 = (static_cast<double>(k) + 0.5) / denom;
            const double off_b2 = (static_cast<double>(n_decoys_per_target - 1 - k) + 0.5) / denom;
            std::string best_dseq;
            double best_dpmz = tgt_pmz[i];
            double best_dirt = tgt_irt[i];
            std::vector<double> best_row(static_cast<size_t>(nf), 0.0);
            bool placed = false;

            if (term_ok) {
                for (int att = 0; att < 56; ++att) {
                    const StationaryKernel20* kp1 = (att < 28) ? k1_ptr : ((att < 40) ? &P1_fb : &P1_unif);
                    const StationaryKernel20* kp2 = (att < 28) ? k2_ptr : ((att < 40) ? &P2_fb : &P2_unif);
                    const double nudge = static_cast<double>(att) * 0.03225806451612903;
                    const int n1 = kp1->sample(i1, u1 + off_b1 + nudge);
                    const int nl2 = kp2->sample(il2, u2 + off_b2 + nudge * 1.618033988749895);
                    if (n1 < 0 || nl2 < 0) continue;

                    const double db = aa_m20[n1] - aa_m20[i1];
                    const double dy = aa_m20[nl2] - aa_m20[il2];
                    if (!is_safe_mass_shift(db) || !is_safe_mass_shift(dy)) continue;
                    const double cand_dpmz = tgt_pmz[i] + (db + dy) / static_cast<double>(std::max<int32_t>(1, tgt_charge[i]));
                    if (cand_dpmz < lib_pmz_lo || cand_dpmz > lib_pmz_hi) continue;

                    bool dup_shift = false;
                    for (double u : used_db) if (std::abs(db - u) < 0.05) { dup_shift = true; break; }
                    if (!dup_shift) {
                        for (double u : used_dy) if (std::abs(dy - u) < 0.05) { dup_shift = true; break; }
                    }
                    if (dup_shift && att < 24) continue;

                    std::string dseq = seq;
                    dseq[1] = AA20_BY_MASS[n1];
                    dseq[L - 2] = AA20_BY_MASS[nl2];
                    std::string dil = normalize_il(dseq);
                    if (dil == seq_il || forbidden_il.find(dil) != forbidden_il.end()) continue;
                    bool seen = false;
                    for (const auto& s_prev : used_il) if (s_prev == dil) { seen = true; break; }
                    if (seen) continue;

                    bool row_ok = true;
                    for (int64_t f = 0; f < nf; ++f) {
                        const double orig_m = tgt_fmz[fo + f];
                        const uint8_t ft = tgt_ftype[fo + f];
                        const int16_t fn = tgt_fnum[fo + f];
                        const uint8_t fz = std::max<uint8_t>(1, tgt_fz[fo + f]);
                        double dm_neutral = 0.0;
                        if (ft == 0 && fn >= 1 && static_cast<size_t>(fn) < L) {
                            if (fn == 1) {
                                double dm1 = orig_m + db / static_cast<double>(fz);
                                best_row[static_cast<size_t>(f)] = (dm1 >= mz_lo && dm1 <= mz_hi)
                                    ? dm1 : ch2_fallback(orig_m, k, f, i, fz, mz_lo, mz_hi);
                                continue;
                            }
                            dm_neutral += db;
                            if (static_cast<size_t>(fn) >= L - 1) dm_neutral += dy;
                        } else if (ft == 1 && fn >= 1 && static_cast<size_t>(fn) < L) {
                            if (fn == 1) {
                                double dm1 = orig_m + dy / static_cast<double>(fz);
                                best_row[static_cast<size_t>(f)] = (dm1 >= mz_lo && dm1 <= mz_hi)
                                    ? dm1 : ch2_fallback(orig_m, k, f, i, fz, mz_lo, mz_hi);
                                continue;
                            }
                            dm_neutral += dy;
                            if (static_cast<size_t>(fn) >= L - 1) dm_neutral += db;
                        } else {
                            best_row[static_cast<size_t>(f)] = ch2_fallback(orig_m, k, f, i, fz, mz_lo, mz_hi);
                            continue;
                        }
                        if (!is_safe_mass_shift(dm_neutral)) { row_ok = false; break; }
                        const double dm = orig_m + dm_neutral / static_cast<double>(fz);
                        if (dm < mz_lo || dm > mz_hi) { row_ok = false; break; }
                        best_row[static_cast<size_t>(f)] = dm;
                    }
                    if (row_ok) {
                        best_dseq = std::move(dseq);
                        best_dpmz = cand_dpmz;
                        best_dirt = irt_mod.predict_shifted(tgt_irt[i], i1, n1, il2, nl2, invL);
                        used_il.push_back(std::move(dil));
                        used_db.push_back(db);
                        used_dy.push_back(dy);
                        placed = true;
                        break;
                    }
                }
            }

            if (!placed) {
                // Degenerate/boundary fallback: keep target sequence/precursor conservatively + CH2 mass-defect-preserving shift
                best_dseq = seq;
                for (int64_t f = 0; f < nf; ++f) {
                    best_row[static_cast<size_t>(f)] = ch2_fallback(
                        tgt_fmz[fo + f], k, f, i, tgt_fz[fo + f], mz_lo, mz_hi
                    );
                }
            }

            sl.seqs.push_back(std::move(best_dseq));
            sl.pmz.push_back(best_dpmz);
            sl.irt.push_back(best_dirt);
            size_t base = static_cast<size_t>(1 + k) * static_cast<size_t>(nf);
            for (int64_t f = 0; f < nf; ++f) sl.fmz[base + static_cast<size_t>(f)] = best_row[static_cast<size_t>(f)];
        }
    }

    BuiltDecoyLib out;
    int64_t n_valid = 0, n_frag_tot = 0;
    for (int64_t i = 0; i < n_tgt; ++i) {
        if (slots[static_cast<size_t>(i)].valid) {
            ++n_valid;
            n_frag_tot += (tgt_foff[i + 1] - tgt_foff[i]) * (1 + n_decoys_per_target);
        }
    }
    int64_t n_out = n_valid * (1 + n_decoys_per_target);
    out.prec_mz.reserve(static_cast<size_t>(n_out));
    out.charge.reserve(static_cast<size_t>(n_out));
    out.irt.reserve(static_cast<size_t>(n_out));
    out.pair_id.reserve(static_cast<size_t>(n_out));
    out.decoy_rank.reserve(static_cast<size_t>(n_out));
    out.orig_tgt_idx.reserve(static_cast<size_t>(n_out));
    out.pep_seq.reserve(static_cast<size_t>(n_out));
    out.frag_offsets.reserve(static_cast<size_t>(n_out + 1));
    out.frag_offsets.push_back(0);
    out.frag_mz.reserve(static_cast<size_t>(n_frag_tot));
    out.frag_int.reserve(static_cast<size_t>(n_frag_tot));

    int32_t pid = 0;
    for (int64_t i = 0; i < n_tgt; ++i) {
        auto& sl = slots[static_cast<size_t>(i)];
        if (!sl.valid) continue;
        int64_t fo = tgt_foff[i], nf = tgt_foff[i + 1] - fo;
        for (int dr = 0; dr <= n_decoys_per_target; ++dr) {
            out.prec_mz.push_back(sl.pmz[static_cast<size_t>(dr)]);
            out.charge.push_back(tgt_charge[i]);
            out.irt.push_back(sl.irt[static_cast<size_t>(dr)]);
            out.pair_id.push_back(pid);
            out.decoy_rank.push_back(dr);
            out.orig_tgt_idx.push_back(static_cast<int32_t>(i));
            out.pep_seq.push_back(std::move(sl.seqs[static_cast<size_t>(dr)]));
            size_t base = static_cast<size_t>(dr) * static_cast<size_t>(nf);
            for (int64_t f = 0; f < nf; ++f) {
                out.frag_mz.push_back(sl.fmz[base + static_cast<size_t>(f)]);
                out.frag_int.push_back(tgt_fint[fo + f]);
            }
            out.frag_offsets.push_back(static_cast<int64_t>(out.frag_mz.size()));
        }
        ++pid;
    }
    return out;
}

} // namespace cupella
