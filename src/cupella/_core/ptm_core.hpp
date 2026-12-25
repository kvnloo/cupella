#pragma once
#include "chemistry.hpp"
#include "dda_core.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace cupella {

// Lawson-Hanson NNLS: dense and sparse storage use the same active-set
// decisions, elimination, stopping conditions and column iteration order.
struct NnlsScratch {
    std::vector<uint8_t> passive;
    std::vector<double> w, s, G, sp;
    std::vector<int> active;

    template<class Columns>
    void solve(const Columns& columns, int n, std::vector<double>& x,
               bool& converged, int& n_iter) {
        x.assign(static_cast<size_t>(n), 0.0);
        converged = true;
        n_iter = 0;
        if (n <= 0) return;
        passive.assign(static_cast<size_t>(n), 0);
        w.resize(static_cast<size_t>(n));
        s.resize(static_cast<size_t>(n));
        const int max_iter = std::max(30, 5 * n);
        const double tol = 1e-12;

        auto solve_normal = [&](const std::vector<int>& P, std::vector<double>& sol) -> bool {
            int k = static_cast<int>(P.size());
            if (k == 0) return true;
            // Normal equations G = A_P^T A_P, rhs = A_P^T b, Cholesky/Gaussian elimination with partial pivoting
            G.resize(static_cast<size_t>(k) * static_cast<size_t>(k + 1));
            for (int i = 0; i < k; ++i) {
                int ci = P[static_cast<size_t>(i)];
                const double rb = columns.rhs(ci);
                G[static_cast<size_t>(i * (k + 1) + k)] = rb;
                for (int j = i; j < k; ++j) {
                    int cj = P[static_cast<size_t>(j)];
                    const double g = columns.dot(ci, cj);
                    G[static_cast<size_t>(i * (k + 1) + j)] = g;
                    G[static_cast<size_t>(j * (k + 1) + i)] = g;
                }
                G[static_cast<size_t>(i * (k + 1) + i)] += 1e-18;
            }
            for (int i = 0; i < k; ++i) {
                int piv = i;
                double best = std::abs(G[static_cast<size_t>(i * (k + 1) + i)]);
                for (int r = i + 1; r < k; ++r) {
                    double v = std::abs(G[static_cast<size_t>(r * (k + 1) + i)]);
                    if (v > best) { best = v; piv = r; }
                }
                if (best <= 1e-30) return false;
                if (piv != i) {
                    for (int c = i; c <= k; ++c) {
                        std::swap(G[static_cast<size_t>(i * (k + 1) + c)], G[static_cast<size_t>(piv * (k + 1) + c)]);
                    }
                }
                double diag = G[static_cast<size_t>(i * (k + 1) + i)];
                for (int r = i + 1; r < k; ++r) {
                    double fac = G[static_cast<size_t>(r * (k + 1) + i)] / diag;
                    for (int c = i; c <= k; ++c) {
                        G[static_cast<size_t>(r * (k + 1) + c)] -= fac * G[static_cast<size_t>(i * (k + 1) + c)];
                    }
                }
            }
            sol.assign(static_cast<size_t>(k), 0.0);
            for (int i = k - 1; i >= 0; --i) {
                double sum = G[static_cast<size_t>(i * (k + 1) + k)];
                for (int c = i + 1; c < k; ++c) sum -= G[static_cast<size_t>(i * (k + 1) + c)] * sol[static_cast<size_t>(c)];
                sol[static_cast<size_t>(i)] = sum / G[static_cast<size_t>(i * (k + 1) + i)];
            }
            return true;
        };

        for (int outer = 0; outer < max_iter; ++outer) {
            ++n_iter;
            columns.project(x, passive, w);
            int best_j = -1;
            double best_w = tol;
            for (int c = 0; c < n; ++c) {
                if (passive[static_cast<size_t>(c)]) continue;
                const double wc = w[static_cast<size_t>(c)];
                if (wc > best_w) { best_w = wc; best_j = c; }
            }
            if (best_j < 0) return; // KKT optimal
            passive[static_cast<size_t>(best_j)] = 1;

            for (int inner = 0; inner < max_iter; ++inner) {
                active.clear();
                for (int c = 0; c < n; ++c) if (passive[static_cast<size_t>(c)]) active.push_back(c);
                if (!solve_normal(active, sp)) {
                    passive[static_cast<size_t>(best_j)] = 0;
                    break;
                }
                std::fill(s.begin(), s.end(), 0.0);
                double min_sp = 1.0;
                for (size_t i = 0; i < active.size(); ++i) {
                    s[static_cast<size_t>(active[i])] = sp[i];
                    if (sp[i] < min_sp) min_sp = sp[i];
                }
                if (min_sp > 0.0) {
                    x = s;
                    break;
                }
                double alpha = 2.0;
                for (int c : active) {
                    if (s[static_cast<size_t>(c)] <= 0.0) {
                        double denom = x[static_cast<size_t>(c)] - s[static_cast<size_t>(c)];
                        if (denom > 0.0) {
                            double a = x[static_cast<size_t>(c)] / denom;
                            if (a < alpha) alpha = a;
                        }
                    }
                }
                for (int c : active) {
                    x[static_cast<size_t>(c)] += alpha * (s[static_cast<size_t>(c)] - x[static_cast<size_t>(c)]);
                    if (x[static_cast<size_t>(c)] <= 1e-15) {
                        x[static_cast<size_t>(c)] = 0.0;
                        passive[static_cast<size_t>(c)] = 0;
                    }
                }
            }
        }
        converged = false;
    }
};

inline void nnls_lawson_hanson(
    const double* A, int m, int n, const double* b,
    std::vector<double>& x, bool& converged, int& n_iter
) {
    if (m <= 0 || n <= 0) {
        x.assign(static_cast<size_t>(std::max(0, n)), 0.0);
        converged = true;
        n_iter = 0;
        return;
    }
    struct Dense {
        const double* a;
        const double* y;
        double* r;
        int rows, cols;
        double rhs(int i) const noexcept {
            double v = 0.0;
            for (int k = 0; k < rows; ++k) v += a[k * cols + i] * y[k];
            return v;
        }
        double dot(int i, int j) const noexcept {
            double v = 0.0;
            for (int k = 0; k < rows; ++k) v += a[k * cols + i] * a[k * cols + j];
            return v;
        }
        void project(const std::vector<double>& z, const std::vector<uint8_t>& active,
                     std::vector<double>& w) const noexcept {
            for (int i = 0; i < rows; ++i) {
                double ax = 0.0;
                for (int j = 0; j < cols; ++j) ax += a[i * cols + j] * z[static_cast<size_t>(j)];
                r[i] = y[i] - ax;
            }
            for (int j = 0; j < cols; ++j) {
                if (active[static_cast<size_t>(j)]) continue;
                double v = 0.0;
                for (int i = 0; i < rows; ++i) v += a[i * cols + j] * r[i];
                w[static_cast<size_t>(j)] = v;
            }
        }
    };
    std::vector<double> residual(static_cast<size_t>(m));
    NnlsScratch{}.solve(Dense{A, b, residual.data(), m, n}, n, x, converged, n_iter);
}

// Chromatographic XIC co-elution filter for DIA-PTM localization:
// Builds a consensus backbone elution trace strictly from shared (non-site-determining) b/y ions
// outside [min_cand_pos, max_cand_pos] across neighboring scans in the same isolation window,
// then weights every apex peak continuously by clip(corr(frag_xic, consensus_xic) / r_delta(C), 0, 1).
// Strictly isomer-blind (symmetric across S/T/Y and pAla decoys) and 1t == Nt deterministic.
inline SpectraRun build_xic_filtered_dia_ptm_run(
    const SpectraRun& run,
    const std::vector<int32_t>& req_spec_idx,
    const std::vector<std::string>& req_seqs,
    const std::vector<int32_t>& req_charges,
    const std::vector<int32_t>& req_k_phospho,
    const std::vector<std::vector<int32_t>>& req_fpos,
    const std::vector<std::vector<double>>& req_fmass,
    const std::vector<int32_t>& req_win_idx,
    const std::vector<std::vector<int32_t>>& win_scans_list,
    double tol_ppm,
    double shift_ppm,
    int half_w_scans,
    bool include_pala,
    bool static_carbam_c,
    int n_threads
) {
    const size_t n_req = req_spec_idx.size();
    const int hw = std::clamp(half_w_scans, 2, 5);
    const auto& aa = aa_mass_table(static_carbam_c);

    // Build O(1) map: spec_idx -> (window_id, pos_in_window)
    std::vector<int32_t> spec_win(static_cast<size_t>(std::max<int64_t>(0, run.n_spectra)), -1);
    std::vector<int32_t> spec_wpos(static_cast<size_t>(std::max<int64_t>(0, run.n_spectra)), -1);
    for (size_t wi = 0; wi < win_scans_list.size(); ++wi) {
        const auto& ws = win_scans_list[wi];
        for (size_t pi = 0; pi < ws.size(); ++pi) {
            int32_t s = ws[pi];
            if (s >= 0 && static_cast<size_t>(s) < spec_win.size()) {
                spec_win[static_cast<size_t>(s)] = static_cast<int32_t>(wi);
                spec_wpos[static_cast<size_t>(s)] = static_cast<int32_t>(pi);
            }
        }
    }

    auto max_peak_in_tol = [&](int32_t sidx, double target_mz, bool apply_shift) noexcept -> double {
        const int64_t lo = run.offsets[static_cast<size_t>(sidx)];
        const int64_t hi = run.offsets[static_cast<size_t>(sidx + 1)];
        if (lo >= hi) return 0.0;
        const double cen = apply_shift ? (target_mz * (1.0 + shift_ppm * 1e-6)) : target_mz;
        const double dm = std::max(0.0015, cen * tol_ppm * 1e-6);
        const double* mzp = run.mz.data();
        const float* inp = run.intensity.data();
        auto it = std::lower_bound(mzp + lo, mzp + hi, cen - dm);
        double best = 0.0;
        while (it < mzp + hi && *it <= cen + dm) {
            double v = static_cast<double>(inp[it - mzp]);
            if (v > best) best = v;
            ++it;
        }
        return best;
    };

    std::vector<std::vector<double>> out_mz(n_req);
    std::vector<std::vector<float>> out_in(n_req);
    [[maybe_unused]] const int nt = std::max(1, n_threads);
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 32)
#endif
    for (size_t ri = 0; ri < n_req; ++ri) {
        const int32_t s_ap = req_spec_idx[ri];
        if (s_ap < 0 || s_ap >= run.n_spectra) continue;
        const int64_t lo_ap = run.offsets[static_cast<size_t>(s_ap)];
        const int64_t hi_ap = run.offsets[static_cast<size_t>(s_ap + 1)];
        if (lo_ap >= hi_ap) continue;

        auto copy_raw = [&]() {
            const size_t np = static_cast<size_t>(hi_ap - lo_ap);
            out_mz[ri].assign(run.mz.data() + lo_ap, run.mz.data() + hi_ap);
            out_in[ri].assign(run.intensity.data() + lo_ap, run.intensity.data() + hi_ap);
            (void)np;
        };

        int32_t wi = (ri < req_win_idx.size() && req_win_idx[ri] >= 0 &&
                      static_cast<size_t>(req_win_idx[ri]) < win_scans_list.size())
                         ? req_win_idx[ri]
                         : spec_win[static_cast<size_t>(s_ap)];
        int32_t wp = -1;
        if (wi >= 0) {
            const auto& ws_c = win_scans_list[static_cast<size_t>(wi)];
            auto it_p = std::lower_bound(ws_c.begin(), ws_c.end(), s_ap);
            if (it_p != ws_c.end() && *it_p == s_ap) {
                wp = static_cast<int32_t>(it_p - ws_c.begin());
            } else {
                auto it_lin = std::find(ws_c.begin(), ws_c.end(), s_ap);
                if (it_lin != ws_c.end()) wp = static_cast<int32_t>(it_lin - ws_c.begin());
            }
        }
        if (wp < 0) {
            wi = spec_win[static_cast<size_t>(s_ap)];
            wp = (wi >= 0) ? spec_wpos[static_cast<size_t>(s_ap)] : -1;
        }
        if (wi < 0 || wp < 0) { copy_raw(); continue; }
        const auto& ws = win_scans_list[static_cast<size_t>(wi)];
        const int32_t w_lo = std::max<int32_t>(0, wp - hw);
        const int32_t w_hi = std::min<int32_t>(static_cast<int32_t>(ws.size()), wp + hw + 1);
        const int32_t W = w_hi - w_lo;
        if (W < 5) { copy_raw(); continue; }

        // Compute strictly isomer-blind shared backbone ion m/z values (outside [min_cand, max_cand])
        const std::string& seq = req_seqs[ri];
        const size_t L = seq.size();
        if (L < 3) { copy_raw(); continue; }
        int32_t min_c = static_cast<int32_t>(L), max_c = -1;
        for (size_t i = 0; i < L; ++i) {
            char c = seq[i];
            if (c == 'S' || c == 'T' || c == 'Y' || (include_pala && c == 'A')) {
                min_c = std::min<int32_t>(min_c, static_cast<int32_t>(i));
                max_c = std::max<int32_t>(max_c, static_cast<int32_t>(i));
            }
        }
        if (max_c <= min_c) { copy_raw(); continue; }

        std::vector<double> pref(L, 0.0);
        double tot_m = 0.0;
        for (size_t i = 0; i < L; ++i) {
            unsigned char c = static_cast<unsigned char>(seq[i]);
            double rm = (c < 128 && aa[c] > 0.0) ? aa[c] : 0.0;
            for (size_t k = 0; k < req_fpos[ri].size() && k < req_fmass[ri].size(); ++k) {
                if (req_fpos[ri][k] == static_cast<int32_t>(i)) rm += req_fmass[ri][k];
            }
            tot_m += rm;
            pref[i] = tot_m;
        }
        const double kp_m = static_cast<double>(std::max<int32_t>(0, req_k_phospho[ri])) * 79.966331;
        const int max_fz = (req_charges[ri] >= 3) ? 2 : 1;
        std::vector<double> shared_mzs;
        shared_mzs.reserve(4 * L);
        for (size_t cut = 1; cut < L; ++cut) {
            const int32_t ci = static_cast<int32_t>(cut);
            // cut sits strictly before min_c: b_cut has 0 phospho, y_(L-cut) has all k_phospho
            // cut sits strictly after max_c: b_cut has all k_phospho, y_(L-cut) has 0 phospho
            double b_add = -1.0, y_add = -1.0;
            if (ci <= min_c) { b_add = 0.0; y_add = kp_m; }
            else if (ci > max_c) { b_add = kp_m; y_add = 0.0; }
            if (b_add < 0.0) continue;
            const double bm = pref[cut - 1] + b_add;
            const double ym = (tot_m - pref[cut - 1]) + 18.01056468370 + y_add;
            for (int fz = 1; fz <= max_fz; ++fz) {
                double mzb = (bm + fz * 1.007276466621) / fz;
                double mzy = (ym + fz * 1.007276466621) / fz;
                if (mzb >= 150.0 && mzb <= 2000.0) shared_mzs.push_back(mzb);
                if (mzy >= 150.0 && mzy <= 2000.0) shared_mzs.push_back(mzy);
            }
        }
        if (shared_mzs.size() < 2) { copy_raw(); continue; }

        // Build consensus elution trace C[0..W-1] from shared backbone ions
        std::array<double, 16> C{};
        double c_sum = 0.0;
        for (int32_t k = 0; k < W; ++k) {
            const int32_t sk = ws[static_cast<size_t>(w_lo + k)];
            double s_v = 0.0;
            for (double tmz : shared_mzs) s_v += max_peak_in_tol(sk, tmz, true);
            C[static_cast<size_t>(k)] = s_v;
            c_sum += s_v;
        }
        const double c_mean = c_sum / static_cast<double>(W);
        double c_var = 0.0;
        for (int32_t k = 0; k < W; ++k) {
            double dc = C[static_cast<size_t>(k)] - c_mean;
            C[static_cast<size_t>(k)] = dc;
            c_var += dc * dc;
        }
        const int32_t ap_k = wp - w_lo;
        if (c_var <= 1e-12 || ap_k < 0 || ap_k >= W || C[static_cast<size_t>(ap_k)] <= 0.0) { copy_raw(); continue; }
        const double inv_c_norm = 1.0 / std::sqrt(c_var);
        // Exact Pearson correlation of an ideal detector-threshold-censored apex-only spike with C:
        // r_delta = C[ap_k] / sqrt(c_var * (W - 1) / W). Normalizing r by r_delta preserves 100% of
        // low-SNR threshold-censored true site ions (r == r_delta -> w = 1.0) and full co-eluting ions
        // (r >= r_delta -> w = 1.0) while rejecting flat background (r = 0) and out-of-phase chimeras (r <= 0).
        const double r_delta = C[static_cast<size_t>(ap_k)] * inv_c_norm *
                               std::sqrt(static_cast<double>(W) / static_cast<double>(W - 1));
        const double inv_r_delta = (r_delta > 1e-9) ? (1.0 / r_delta) : 1.0;

        // Continuously weight every peak in apex scan s_ap by clip(corr(F, C) / r_delta(C), 0, 1)!
        // Because run.mz is sorted ascending per scan and tol_ppm * 1e-6 < 1, pmz - dm(pmz) is
        // monotonically non-decreasing: maintain one O(N) forward cursor per neighboring scan (bit-exact!).
        const int64_t np_ap = hi_ap - lo_ap;
        out_mz[ri].reserve(static_cast<size_t>(np_ap));
        out_in[ri].reserve(static_cast<size_t>(np_ap));
        std::array<int64_t, 16> sk_lo{}, sk_hi{};
        for (int32_t k = 0; k < W; ++k) {
            const int32_t sk = ws[static_cast<size_t>(w_lo + k)];
            sk_lo[static_cast<size_t>(k)] = run.offsets[static_cast<size_t>(sk)];
            sk_hi[static_cast<size_t>(k)] = run.offsets[static_cast<size_t>(sk + 1)];
        }
        const double* mzp_all = run.mz.data();
        const float* inp_all = run.intensity.data();
        const double tol_frac = tol_ppm * 1e-6;
        for (int64_t p = lo_ap; p < hi_ap; ++p) {
            const double pmz = mzp_all[p];
            const float pin = inp_all[p];
            if (pin <= 0.0f) continue;
            const double dm = std::max(0.0015, pmz * tol_frac);
            const double q_lo = pmz - dm;
            const double q_hi = pmz + dm;
            std::array<double, 16> F{};
            double f_sum = 0.0;
            for (int32_t k = 0; k < W; ++k) {
                double fv = 0.0;
                if (k == ap_k) {
                    fv = static_cast<double>(pin);
                } else {
                    int64_t cur = sk_lo[static_cast<size_t>(k)];
                    const int64_t end = sk_hi[static_cast<size_t>(k)];
                    while (cur < end && mzp_all[cur] < q_lo) ++cur;
                    sk_lo[static_cast<size_t>(k)] = cur;
                    for (int64_t q = cur; q < end && mzp_all[q] <= q_hi; ++q) {
                        double v = static_cast<double>(inp_all[q]);
                        if (v > fv) fv = v;
                    }
                }
                F[static_cast<size_t>(k)] = fv;
                f_sum += fv;
            }
            const double f_mean = f_sum / static_cast<double>(W);
            double f_var = 0.0, cov = 0.0;
            for (int32_t k = 0; k < W; ++k) {
                double df = F[static_cast<size_t>(k)] - f_mean;
                f_var += df * df;
                cov += df * C[static_cast<size_t>(k)];
            }
            if (f_var <= 1e-12 || cov <= 0.0) continue;
            double r = cov * inv_c_norm / std::sqrt(f_var);
            if (r > 0.0) {
                double w = std::min(1.0, r * inv_r_delta);
                float win_f = static_cast<float>(static_cast<double>(pin) * w);
                if (win_f > 0.0f) {
                    out_mz[ri].push_back(pmz);
                    out_in[ri].push_back(win_f);
                }
            }
        }
        // If XIC filtering removed all peaks (e.g. degenerate edge case), fall back to raw apex
        if (out_mz[ri].empty()) copy_raw();
    }

    SpectraRun out;
    out.n_spectra = static_cast<int64_t>(n_req);
    out.offsets.resize(n_req + 1, 0);
    out.scan_num.resize(n_req, 0);
    out.ms_level.assign(n_req, 2);
    out.rt_min.resize(n_req, 0.0f);
    out.precursor_mz.resize(n_req, 0.0);
    out.iso_target.resize(n_req, 0.0);
    out.iso_lower.resize(n_req, 0.0);
    out.iso_upper.resize(n_req, 0.0);
    out.precursor_charge.resize(n_req, 0);
    out.parent_spec_idx.assign(n_req, -1);
    size_t tot_p = 0;
    for (size_t i = 0; i < n_req; ++i) tot_p += out_mz[i].size();
    out.mz.reserve(tot_p);
    out.intensity.reserve(tot_p);
    for (size_t i = 0; i < n_req; ++i) {
        out.offsets[i] = static_cast<int64_t>(out.mz.size());
        out.mz.insert(out.mz.end(), out_mz[i].begin(), out_mz[i].end());
        out.intensity.insert(out.intensity.end(), out_in[i].begin(), out_in[i].end());
        const int32_t s = req_spec_idx[i];
        if (s >= 0 && s < run.n_spectra) {
            out.scan_num[i] = run.scan_num[static_cast<size_t>(s)];
            out.rt_min[i] = run.rt_min[static_cast<size_t>(s)];
            out.precursor_mz[i] = run.precursor_mz[static_cast<size_t>(s)];
            out.iso_target[i] = run.iso_target[static_cast<size_t>(s)];
            out.iso_lower[i] = run.iso_lower[static_cast<size_t>(s)];
            out.iso_upper[i] = run.iso_upper[static_cast<size_t>(s)];
            out.precursor_charge[i] = run.precursor_charge[static_cast<size_t>(s)];
        }
    }
    out.offsets[n_req] = static_cast<int64_t>(out.mz.size());
    return out;
}

} // namespace cupella
