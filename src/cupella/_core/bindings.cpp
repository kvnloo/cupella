#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "mzml_reader.hpp"
#include "chemistry.hpp"
#include "dda_core.hpp"
#include "dia_core.hpp"
#include "hgb_core.hpp"
#include "ptm_core.hpp"
#include "lib_core.hpp"
#include <cstring>
#include <cctype>
#include <charconv>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#ifdef __unix__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;
using namespace cupella;

template <typename T> using ArrC = py::array_t<T, py::array::c_style | py::array::forcecast>;
struct HgbMat { const float *xb, *xd; int64_t d_b, d_d, n_rows; };

static HgbMat validate_hgb_matrices(const ArrC<float>& X_base, const ArrC<float>& X_dyn, const char* fn) {
    if (X_base.ndim() != 2) throw std::invalid_argument(std::string(fn) + ": X_base must be 2D");
    const int64_t n_rows = static_cast<int64_t>(X_base.shape(0)), d_b = static_cast<int64_t>(X_base.shape(1));
    int64_t d_d = 0;
    if (X_dyn.ndim() == 2) {
        d_d = static_cast<int64_t>(X_dyn.shape(1));
        if (d_d > 0 && static_cast<int64_t>(X_dyn.shape(0)) != n_rows)
            throw std::invalid_argument(std::string(fn) + ": X_dyn row count must match X_base");
    } else if (!(X_dyn.ndim() == 1 && X_dyn.size() == 0)) {
        throw std::invalid_argument(std::string(fn) + ": X_dyn must be 2D or empty");
    }
    return {(d_b > 0) ? X_base.data() : nullptr, (d_d > 0) ? X_dyn.data() : nullptr, d_b, d_d, n_rows};
}

static void validate_hgb_row_idx(const ArrC<int32_t>& idx, int64_t n_rows, bool i32_len, const char* name, const char* fn) {
    if (idx.ndim() != 1) throw std::invalid_argument(std::string(fn) + ": " + name + " must be 1D");
    const int64_t n = static_cast<int64_t>(idx.size());
    if (i32_len && n > std::numeric_limits<int32_t>::max())
        throw std::invalid_argument(std::string(fn) + ": " + name + " exceeds int32 length");
    const int32_t* p = idx.data();
    for (int64_t i = 0; i < n; ++i)
        if (p[i] < 0 || static_cast<int64_t>(p[i]) >= n_rows)
            throw std::invalid_argument(std::string(fn) + ": " + name + " row index out of bounds");
}

static void validate_hgb_1d_len(const py::array& a, int64_t expected, const char* name, const char* fn) {
    if (a.ndim() != 1 || static_cast<int64_t>(a.size()) != expected)
        throw std::invalid_argument(std::string(fn) + ": " + name + " must be 1D with matching length");
}

static void validate_hgb_trees(
    const ArrC<int32_t>& tree_off, const ArrC<int32_t>& feat_idx, const ArrC<double>& thresh,
    const ArrC<double>& value, const ArrC<int32_t>& left, const ArrC<int32_t>& right,
    const ArrC<uint8_t>& is_leaf, const ArrC<uint8_t>& miss_left, int64_t d_tot, const char* fn
) {
    if (tree_off.ndim() != 1 || tree_off.size() < 1)
        throw std::invalid_argument(std::string(fn) + ": tree_off must be a non-empty 1D array");
    const int64_t n_nodes = static_cast<int64_t>(feat_idx.size());
    validate_hgb_1d_len(feat_idx, n_nodes, "feat_idx", fn);
    validate_hgb_1d_len(thresh, n_nodes, "thresh", fn);
    validate_hgb_1d_len(value, n_nodes, "value", fn);
    validate_hgb_1d_len(left, n_nodes, "left", fn);
    validate_hgb_1d_len(right, n_nodes, "right", fn);
    validate_hgb_1d_len(is_leaf, n_nodes, "is_leaf", fn);
    validate_hgb_1d_len(miss_left, n_nodes, "miss_left", fn);
    const int32_t* toff = tree_off.data();
    const int64_t n_trees = static_cast<int64_t>(tree_off.size()) - 1;
    if (toff[0] != 0 || static_cast<int64_t>(toff[n_trees]) > n_nodes)
        throw std::invalid_argument(std::string(fn) + ": malformed tree_off bounds");
    const int32_t *fi = feat_idx.data(), *lf = left.data(), *rt = right.data();
    const uint8_t* il = is_leaf.data();
    for (int64_t t = 0; t < n_trees; ++t) {
        const int32_t base = toff[t], end = toff[t + 1];
        if (end <= base || static_cast<int64_t>(end) > n_nodes)
            throw std::invalid_argument(std::string(fn) + ": tree_off must be strictly increasing within node arrays");
        const int32_t tlen = end - base;
        bool preorder = true;
        for (int32_t u = 0; u < tlen; ++u) {
            if (il[base + u] != 0) continue;
            const int32_t f = fi[base + u], lc = lf[base + u], rc = rt[base + u];
            if (f < 0 || static_cast<int64_t>(f) >= d_tot)
                throw std::invalid_argument(std::string(fn) + ": internal node feat_idx out of bounds");
            if (lc < 0 || lc >= tlen || rc < 0 || rc >= tlen)
                throw std::invalid_argument(std::string(fn) + ": internal node child index out of bounds");
            if (lc <= u || rc <= u) preorder = false;
        }
        if (!preorder) {
            std::vector<uint8_t> color(static_cast<size_t>(tlen), 0);
            std::vector<std::pair<int32_t, uint8_t>> stk;
            stk.reserve(static_cast<size_t>(tlen));
            stk.emplace_back(0, uint8_t{0});
            color[0] = 1;
            while (!stk.empty()) {
                const int32_t u = stk.back().first;
                const uint8_t st = stk.back().second;
                if (il[base + u] != 0 || st == 2) { color[static_cast<size_t>(u)] = 2; stk.pop_back(); continue; }
                stk.back().second = static_cast<uint8_t>(st + 1);
                const int32_t nxt = (st == 0) ? lf[base + u] : rt[base + u];
                if (color[static_cast<size_t>(nxt)] == 1)
                    throw std::invalid_argument(std::string(fn) + ": cycle detected in tree topology");
                if (color[static_cast<size_t>(nxt)] == 0) { color[static_cast<size_t>(nxt)] = 1; stk.emplace_back(nxt, uint8_t{0}); }
            }
        }
    }
}

template <typename T>
static py::array_t<T> vec_to_np(const std::vector<T>& v) {
    py::array_t<T> arr(static_cast<py::ssize_t>(v.size()));
    if (!v.empty()) {
        std::memcpy(arr.mutable_data(), v.data(), v.size() * sizeof(T));
    }
    return arr;
}

static py::dict run_to_dict(const SpectraRun& r) {
    py::dict d;
    d["n_spectra"] = r.n_spectra;
    d["offsets"] = vec_to_np(r.offsets);
    d["mz"] = vec_to_np(r.mz);
    d["intensity"] = vec_to_np(r.intensity);
    d["scan_num"] = vec_to_np(r.scan_num);
    d["ms_level"] = vec_to_np(r.ms_level);
    d["rt_min"] = vec_to_np(r.rt_min);
    d["precursor_mz"] = vec_to_np(r.precursor_mz);
    d["iso_target"] = vec_to_np(r.iso_target);
    d["iso_lower"] = vec_to_np(r.iso_lower);
    d["iso_upper"] = vec_to_np(r.iso_upper);
    d["precursor_charge"] = vec_to_np(r.precursor_charge);
    return d;
}

static SpectraRun build_run_from_arrays(
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> offsets,
    py::array_t<double, py::array::c_style | py::array::forcecast> mz,
    py::array_t<float, py::array::c_style | py::array::forcecast> intensity,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> scan_num,
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> ms_level,
    py::array_t<float, py::array::c_style | py::array::forcecast> rt_min,
    py::array_t<double, py::array::c_style | py::array::forcecast> precursor_mz,
    py::array_t<double, py::array::c_style | py::array::forcecast> iso_lower,
    py::array_t<double, py::array::c_style | py::array::forcecast> iso_upper,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> precursor_charge
) {
    SpectraRun r;
    r.n_spectra = static_cast<int64_t>(ms_level.size());
    if (offsets.size() != r.n_spectra + 1) throw std::runtime_error("offsets length must equal n_spectra + 1");
    r.offsets.assign(offsets.data(), offsets.data() + offsets.size());
    r.mz.assign(mz.data(), mz.data() + mz.size());
    r.intensity.assign(intensity.data(), intensity.data() + intensity.size());
    for (int64_t s = 0; s < r.n_spectra; ++s) {
        const int64_t lo = r.offsets[static_cast<size_t>(s)];
        const int64_t hi = r.offsets[static_cast<size_t>(s + 1)];
        bool sorted = true;
        for (int64_t k = lo + 1; k < hi; ++k) {
            if (r.mz[static_cast<size_t>(k)] < r.mz[static_cast<size_t>(k - 1)]) { sorted = false; break; }
        }
        if (!sorted) {
            std::vector<int64_t> ord(static_cast<size_t>(hi - lo));
            std::iota(ord.begin(), ord.end(), lo);
            std::sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) {
                return r.mz[static_cast<size_t>(a)] < r.mz[static_cast<size_t>(b)];
            });
            std::vector<double> tmz(ord.size());
            std::vector<float> tin(ord.size());
            for (size_t k = 0; k < ord.size(); ++k) {
                tmz[k] = r.mz[static_cast<size_t>(ord[k])];
                tin[k] = r.intensity[static_cast<size_t>(ord[k])];
            }
            std::copy(tmz.begin(), tmz.end(), r.mz.begin() + lo);
            std::copy(tin.begin(), tin.end(), r.intensity.begin() + lo);
        }
    }
    r.scan_num.assign(scan_num.data(), scan_num.data() + scan_num.size());
    r.ms_level.assign(ms_level.data(), ms_level.data() + ms_level.size());
    r.rt_min.assign(rt_min.data(), rt_min.data() + rt_min.size());
    r.precursor_mz.assign(precursor_mz.data(), precursor_mz.data() + precursor_mz.size());
    r.iso_target.assign(r.n_spectra, 0.0);
    r.iso_lower.assign(iso_lower.data(), iso_lower.data() + iso_lower.size());
    r.iso_upper.assign(iso_upper.data(), iso_upper.data() + iso_upper.size());
    r.precursor_charge.assign(precursor_charge.data(), precursor_charge.data() + precursor_charge.size());
    canonicalize_run_order(r);
    return r;
}

static py::dict hits_to_dict(const std::vector<PsmHit>& hits) {
    const size_t n = hits.size();
    py::array_t<int32_t> spec_idx(n), scan_num(n), pf_idx(n), pair_id(n), decoy_rank(n), orig_pep_id(n), seq_idx(n);
    py::array_t<int8_t> mod_pos0(n), mod_pos1(n), charge(n), iso_err(n);
    py::array_t<uint8_t> mod_type0(n), mod_type1(n), n_mods(n), missed(n), rank(n);
    py::array_t<float> rt_min(n);
    py::array_t<double> exp_mz(n), calc_mass(n), pre_ppm(n), pre_da(n);
    py::array_t<double> hyperscore(n), poisson_ll(n), xcorr(n), xcorr_z(n), delta_xcorr(n), nl_xcorr(n), comb_score(n), delta_next(n), delta_poisson(n);
    py::array_t<double> matched_int_frac(n), sqrt_cosine(n), series_cont(n), max_run(n);
    py::array_t<double> n_b(n), n_y(n), n_b2(n), n_y2(n), n_theo(n), frag_rms_err(n), frag_mass_ll(n), frag_med_ppm(n), frag_med_da(n), frag_mad_ppm(n), frag_mad_da(n);
    py::array_t<double> ms1_iso_cos(n), ms1_ppm(n), ms1_log_int(n), ms1_apex_dt(n);
    py::array_t<double> spec_cand_count(n), spec_score_mean(n), spec_score_std(n), spec_score_max2(n);

    for (size_t i = 0; i < n; ++i) {
        const auto& h = hits[i];
        spec_idx.mutable_at(i) = h.spec_idx;
        scan_num.mutable_at(i) = h.scan_num;
        pf_idx.mutable_at(i) = h.pf_idx;
        pair_id.mutable_at(i) = h.pair_id;
        decoy_rank.mutable_at(i) = h.decoy_rank;
        orig_pep_id.mutable_at(i) = h.orig_pep_id;
        seq_idx.mutable_at(i) = h.seq_idx;
        mod_pos0.mutable_at(i) = h.mod_pos[0];
        mod_pos1.mutable_at(i) = h.mod_pos[1];
        mod_type0.mutable_at(i) = h.mod_type[0];
        mod_type1.mutable_at(i) = h.mod_type[1];
        n_mods.mutable_at(i) = h.n_mods;
        missed.mutable_at(i) = h.missed;
        charge.mutable_at(i) = h.charge;
        iso_err.mutable_at(i) = h.isotope_err;
        rank.mutable_at(i) = h.rank;
        rt_min.mutable_at(i) = h.rt_min;
        exp_mz.mutable_at(i) = h.exp_mz;
        calc_mass.mutable_at(i) = h.calc_mass;
        pre_ppm.mutable_at(i) = h.pre_ppm;
        pre_da.mutable_at(i) = h.pre_da;
        hyperscore.mutable_at(i) = h.hyperscore;
        poisson_ll.mutable_at(i) = h.poisson_ll;
        xcorr.mutable_at(i) = h.xcorr;
        xcorr_z.mutable_at(i) = h.xcorr_z;
        delta_xcorr.mutable_at(i) = h.delta_xcorr;
        nl_xcorr.mutable_at(i) = h.nl_xcorr;
        comb_score.mutable_at(i) = h.comb_score;
        delta_next.mutable_at(i) = h.delta_next;
        delta_poisson.mutable_at(i) = h.delta_poisson;
        matched_int_frac.mutable_at(i) = h.matched_int_frac;
        sqrt_cosine.mutable_at(i) = h.sqrt_cosine;
        series_cont.mutable_at(i) = h.series_cont;
        max_run.mutable_at(i) = h.max_run;
        n_b.mutable_at(i) = h.n_b;
        n_y.mutable_at(i) = h.n_y;
        n_b2.mutable_at(i) = h.n_b2;
        n_y2.mutable_at(i) = h.n_y2;
        n_theo.mutable_at(i) = h.n_theo;
        frag_rms_err.mutable_at(i) = h.frag_rms_err;
        frag_mass_ll.mutable_at(i) = h.frag_mass_ll;
        frag_med_ppm.mutable_at(i) = h.frag_med_ppm;
        frag_mad_ppm.mutable_at(i) = h.frag_mad_ppm;
        frag_med_da.mutable_at(i) = h.frag_med_da;
        frag_mad_da.mutable_at(i) = h.frag_mad_da;
        ms1_iso_cos.mutable_at(i) = h.ms1_iso_cos;
        ms1_ppm.mutable_at(i) = h.ms1_ppm;
        ms1_log_int.mutable_at(i) = h.ms1_log_int;
        ms1_apex_dt.mutable_at(i) = h.ms1_apex_dt;
        spec_cand_count.mutable_at(i) = h.spec_cand_count;
        spec_score_mean.mutable_at(i) = h.spec_score_mean;
        spec_score_std.mutable_at(i) = h.spec_score_std;
        spec_score_max2.mutable_at(i) = h.spec_score_max2;
    }
    py::dict d;
    d["spec_idx"] = spec_idx; d["scan_num"] = scan_num; d["pf_idx"] = pf_idx;
    d["pair_id"] = pair_id; d["decoy_rank"] = decoy_rank; d["orig_pep_id"] = orig_pep_id;
    d["seq_idx"] = seq_idx; d["mod_pos0"] = mod_pos0; d["mod_pos1"] = mod_pos1;
    d["mod_type0"] = mod_type0; d["mod_type1"] = mod_type1; d["n_mods"] = n_mods;
    d["missed"] = missed; d["charge"] = charge; d["isotope_err"] = iso_err;
    d["rank"] = rank; d["rt_min"] = rt_min; d["exp_mz"] = exp_mz; d["calc_mass"] = calc_mass;
    d["pre_ppm"] = pre_ppm; d["pre_da"] = pre_da; d["hyperscore"] = hyperscore;
    d["poisson_ll"] = poisson_ll; d["xcorr"] = xcorr; d["xcorr_z"] = xcorr_z;
    d["delta_xcorr"] = delta_xcorr; d["nl_xcorr"] = nl_xcorr; d["comb_score"] = comb_score;
    d["delta_next"] = delta_next; d["delta_poisson"] = delta_poisson;
    d["matched_int_frac"] = matched_int_frac; d["sqrt_cosine"] = sqrt_cosine;
    d["series_cont"] = series_cont; d["max_run"] = max_run;
    d["n_b"] = n_b; d["n_y"] = n_y; d["n_b2"] = n_b2; d["n_y2"] = n_y2; d["n_theo"] = n_theo;
    d["frag_rms_err"] = frag_rms_err; d["frag_mass_ll"] = frag_mass_ll;
    d["frag_med_ppm"] = frag_med_ppm; d["frag_mad_ppm"] = frag_mad_ppm; d["frag_med_da"] = frag_med_da; d["frag_mad_da"] = frag_mad_da;
    d["ms1_iso_cos"] = ms1_iso_cos; d["ms1_ppm"] = ms1_ppm; d["ms1_log_int"] = ms1_log_int; d["ms1_apex_dt"] = ms1_apex_dt;
    d["spec_cand_count"] = spec_cand_count; d["spec_score_mean"] = spec_score_mean;
    d["spec_score_std"] = spec_score_std; d["spec_score_max2"] = spec_score_max2;
    return d;
}

static py::dict dia_hits_to_dict(const std::vector<DiaPeakHit>& hits) {
    const size_t n = hits.size();
    const py::ssize_t sn = static_cast<py::ssize_t>(n);
    py::array_t<int32_t> prec_idx(sn), peak_rank(sn), apex_scan_idx(sn);
    py::array_t<float> rt_apex(sn), fwhm_scans(sn);
    py::array_t<uint8_t> is_staggered(sn);
    auto mkd = [&]() { return py::array_t<double>(sn); };
    auto lib_cos = mkd(), lib_nsa = mkd(), lib_cos_demux = mkd(), lib_cos_lin_demux = mkd();
    auto lib_cos_log_demux = mkd(), lib_pearson_demux = mkd(), lib_cos_no_top1 = mkd();
    auto lib_cos_clipped = mkd(), lib_spearman = mkd(), lib_cos_coel = mkd();
    auto n_frag_matched = mkd(), n_frag_demux = mkd(), n_frag_apex_both = mkd(), frac_frag_demux = mkd();
    auto matched_lib_frac_raw = mkd(), matched_lib_frac_demux = mkd(), n_top3_demux = mkd(), top_frag_rank_match = mkd();
    auto stag_area_ratio = mkd(), stag_med_ratio = mkd(), stag_spec_cos = mkd();
    auto stag_log_ratio_mad = mkd(), stag_trace_corr = mkd(), stag_demux_frac = mkd();
    auto coelute_med = mkd(), coelute_mean = mkd(), coel_p_wmean = mkd(), coel_p_med = mkd();
    auto coel_p_top3 = mkd(), coel_p_raw_wmean = mkd(), coel_gauss_corr = mkd(), coel_peak_sym = mkd();
    auto apex_snr = mkd(), frag_bg_snr = mkd(), delta_apex_sm = mkd();
    auto poisson_ll = mkd(), idf_ll_raw = mkd(), idf_ll_demux = mkd(), idf_ll_w = mkd();
    auto frag_rms_err = mkd(), frag_w_abs_ppm = mkd(), frag_med_ppm = mkd(), frag_mad_ppm = mkd(), frag_ppm_trace_std = mkd();
    auto ms1_iso_cos = mkd(), ms1_ms2_coelute = mkd(), ms1_iso_coelute = mkd(), ms1_m1_frac = mkd();
    auto ms1_ppm = mkd(), ms1_area = mkd(), ms1_bg_snr = mkd(), xic_area = mkd(), rank_score = mkd();
    auto xby_n_hit = mkd(), xby_frac = mkd(), xby_n_both = mkd(), xby_idf_ll = mkd(), xby_hyperscore = mkd(), xby_series_cont = mkd();
    auto xby_coel_p = mkd(), xby_gauss_corr = mkd(), xby_ppm_rms = mkd(), xby_int_frac = mkd();
    auto lib_int_frac = mkd(), lib_log_ratio_mad = mkd(), frag_rt_disp = mkd(), ms1_ms2_rt_diff = mkd(), ms1_ms2_area_ratio = mkd();
    auto nnls_frac = mkd(), nnls_cos = mkd(), nnls_interf_frac = mkd(), nnls_r2_gain = mkd(), nnls_n_comp = mkd();
    py::array_t<double> frag_areas({sn, py::ssize_t(12)});

    int32_t* p_pi = prec_idx.mutable_data(); int32_t* p_pr = peak_rank.mutable_data(); int32_t* p_as = apex_scan_idx.mutable_data();
    float* p_rt = rt_apex.mutable_data(); float* p_fw = fwhm_scans.mutable_data();
    uint8_t* p_is = is_staggered.mutable_data();
    double* p_fa = frag_areas.mutable_data();

#define P(name) double* p_##name = name.mutable_data()
    P(lib_cos); P(lib_nsa); P(lib_cos_demux); P(lib_cos_lin_demux);
    P(lib_cos_log_demux); P(lib_pearson_demux); P(lib_cos_no_top1);
    P(lib_cos_clipped); P(lib_spearman); P(lib_cos_coel);
    P(n_frag_matched); P(n_frag_demux); P(n_frag_apex_both); P(frac_frag_demux);
    P(matched_lib_frac_raw); P(matched_lib_frac_demux); P(n_top3_demux); P(top_frag_rank_match);
    P(stag_area_ratio); P(stag_med_ratio); P(stag_spec_cos);
    P(stag_log_ratio_mad); P(stag_trace_corr); P(stag_demux_frac);
    P(coelute_med); P(coelute_mean); P(coel_p_wmean); P(coel_p_med);
    P(coel_p_top3); P(coel_p_raw_wmean); P(coel_gauss_corr); P(coel_peak_sym);
    P(apex_snr); P(frag_bg_snr); P(delta_apex_sm);
    P(poisson_ll); P(idf_ll_raw); P(idf_ll_demux); P(idf_ll_w);
    P(frag_rms_err); P(frag_w_abs_ppm); P(frag_med_ppm); P(frag_mad_ppm); P(frag_ppm_trace_std);
    P(ms1_iso_cos); P(ms1_ms2_coelute); P(ms1_iso_coelute); P(ms1_m1_frac);
    P(ms1_ppm); P(ms1_area); P(ms1_bg_snr); P(xic_area); P(rank_score);
    P(xby_n_hit); P(xby_frac); P(xby_n_both); P(xby_idf_ll); P(xby_hyperscore); P(xby_series_cont);
    P(xby_coel_p); P(xby_gauss_corr); P(xby_ppm_rms); P(xby_int_frac);
    P(lib_int_frac); P(lib_log_ratio_mad); P(frag_rt_disp); P(ms1_ms2_rt_diff); P(ms1_ms2_area_ratio);
    P(nnls_frac); P(nnls_cos); P(nnls_interf_frac); P(nnls_r2_gain); P(nnls_n_comp);
#undef P

    for (size_t i = 0; i < n; ++i) {
        const auto& h = hits[i];
        p_pi[i] = h.prec_idx; p_pr[i] = h.peak_rank; p_as[i] = h.apex_scan_idx;
        p_rt[i] = h.rt_apex; p_fw[i] = h.fwhm_scans; p_is[i] = h.is_staggered;
#define C(name) p_##name[i] = h.name
        C(lib_cos); C(lib_nsa); C(lib_cos_demux); C(lib_cos_lin_demux);
        C(lib_cos_log_demux); C(lib_pearson_demux); C(lib_cos_no_top1);
        C(lib_cos_clipped); C(lib_spearman); C(lib_cos_coel);
        C(n_frag_matched); C(n_frag_demux); C(n_frag_apex_both); C(frac_frag_demux);
        C(matched_lib_frac_raw); C(matched_lib_frac_demux); C(n_top3_demux); C(top_frag_rank_match);
        C(stag_area_ratio); C(stag_med_ratio); C(stag_spec_cos);
        C(stag_log_ratio_mad); C(stag_trace_corr); C(stag_demux_frac);
        C(coelute_med); C(coelute_mean); C(coel_p_wmean); C(coel_p_med);
        C(coel_p_top3); C(coel_p_raw_wmean); C(coel_gauss_corr); C(coel_peak_sym);
        C(apex_snr); C(frag_bg_snr); C(delta_apex_sm);
        C(poisson_ll); C(idf_ll_raw); C(idf_ll_demux); C(idf_ll_w);
        C(frag_rms_err); C(frag_w_abs_ppm); C(frag_med_ppm); C(frag_mad_ppm); C(frag_ppm_trace_std);
        C(ms1_iso_cos); C(ms1_ms2_coelute); C(ms1_iso_coelute); C(ms1_m1_frac);
        C(ms1_ppm); C(ms1_area); C(ms1_bg_snr); C(xic_area); C(rank_score);
        C(xby_n_hit); C(xby_frac); C(xby_n_both); C(xby_idf_ll); C(xby_hyperscore); C(xby_series_cont);
        C(xby_coel_p); C(xby_gauss_corr); C(xby_ppm_rms); C(xby_int_frac);
        C(lib_int_frac); C(lib_log_ratio_mad); C(frag_rt_disp); C(ms1_ms2_rt_diff); C(ms1_ms2_area_ratio);
        C(nnls_frac); C(nnls_cos); C(nnls_interf_frac); C(nnls_r2_gain); C(nnls_n_comp);
#undef C
        for (int fi = 0; fi < 12; ++fi) p_fa[i * 12 + fi] = static_cast<double>(h.frag_areas[fi]);
    }
    py::dict d;
    d["prec_idx"] = prec_idx; d["peak_rank"] = peak_rank; d["apex_scan_idx"] = apex_scan_idx;
    d["rt_apex"] = rt_apex; d["fwhm_scans"] = fwhm_scans; d["is_staggered"] = is_staggered;
#define S(name) d[#name] = name
    S(lib_cos); S(lib_nsa); S(lib_cos_demux); S(lib_cos_lin_demux);
    S(lib_cos_log_demux); S(lib_pearson_demux); S(lib_cos_no_top1);
    S(lib_cos_clipped); S(lib_spearman); S(lib_cos_coel);
    S(n_frag_matched); S(n_frag_demux); S(n_frag_apex_both); S(frac_frag_demux);
    S(matched_lib_frac_raw); S(matched_lib_frac_demux); S(n_top3_demux); S(top_frag_rank_match);
    S(stag_area_ratio); S(stag_med_ratio); S(stag_spec_cos);
    S(stag_log_ratio_mad); S(stag_trace_corr); S(stag_demux_frac);
    S(coelute_med); S(coelute_mean); S(coel_p_wmean); S(coel_p_med);
    S(coel_p_top3); S(coel_p_raw_wmean); S(coel_gauss_corr); S(coel_peak_sym);
    S(apex_snr); S(frag_bg_snr); S(delta_apex_sm);
    S(poisson_ll); S(idf_ll_raw); S(idf_ll_demux); S(idf_ll_w);
    S(frag_rms_err); S(frag_w_abs_ppm); S(frag_med_ppm); S(frag_mad_ppm); S(frag_ppm_trace_std);
    S(ms1_iso_cos); S(ms1_ms2_coelute); S(ms1_iso_coelute); S(ms1_m1_frac);
    S(ms1_ppm); S(ms1_area); S(ms1_bg_snr); S(xic_area); S(rank_score);
    S(xby_n_hit); S(xby_frac); S(xby_n_both); S(xby_idf_ll); S(xby_hyperscore); S(xby_series_cont);
    S(xby_coel_p); S(xby_gauss_corr); S(xby_ppm_rms); S(xby_int_frac);
    S(lib_int_frac); S(lib_log_ratio_mad); S(frag_rt_disp); S(ms1_ms2_rt_diff); S(ms1_ms2_area_ratio);
    S(nnls_frac); S(nnls_cos); S(nnls_interf_frac); S(nnls_r2_gain); S(nnls_n_comp);
#undef S
    d["frag_areas"] = frag_areas;
    return d;
}

static const char* kDiaPackedFeatNames[] = {
    "lib_cos", "lib_nsa", "lib_cos_demux", "lib_cos_lin_demux",
    "lib_cos_log_demux", "lib_pearson_demux", "lib_cos_no_top1",
    "lib_cos_clipped", "lib_spearman", "lib_cos_coel",
    "n_frag_matched", "n_frag_demux", "n_frag_apex_both", "frac_frag_demux",
    "matched_lib_frac_raw", "matched_lib_frac_demux", "n_top3_demux", "top_frag_rank_match",
    "stag_area_ratio", "stag_med_ratio", "stag_spec_cos",
    "stag_log_ratio_mad", "stag_trace_corr", "stag_demux_frac",
    "coelute_med", "coelute_mean", "coel_p_wmean", "coel_p_med",
    "coel_p_top3", "coel_p_raw_wmean", "coel_gauss_corr", "coel_peak_sym",
    "apex_snr", "frag_bg_snr", "delta_apex_sm",
    "poisson_ll", "idf_ll_raw", "idf_ll_demux", "idf_ll_w",
    "frag_rms_err", "frag_w_abs_ppm", "frag_abs_med_ppm", "frag_norm_mad_ppm", "frag_ppm_trace_std",
    "ms1_iso_cos", "ms1_ms2_coelute", "ms1_iso_coelute", "ms1_m1_frac",
    "abs_ms1_z", "ms1_bg_snr", "log_xic_area", "log_ms1_area",
    "xby_n_hit", "xby_frac", "xby_n_both", "xby_idf_ll", "xby_hyperscore", "xby_series_cont",
    "xby_coel_p", "xby_gauss_corr", "xby_ppm_rms", "xby_int_frac",
    "lib_int_frac", "lib_log_ratio_mad", "frag_rt_disp", "ms1_ms2_rt_diff", "ms1_ms2_area_ratio",
    "nnls_frac", "nnls_cos", "nnls_interf_frac", "nnls_r2_gain", "nnls_n_comp",
    "all_lib_cos_demux", "all_lib_cos_lin_demux", "all_lib_cos_log_demux",
    "all_n_matched", "all_n_demux", "all_matched_lib_frac_demux",
    "all_idf_dem", "all_idf_w", "all_coel_p_wmean", "all_frag_bg_snr", "all_w_abs_ppm",
    "sec_n_demux", "sec_n_both", "sec_idf_dem", "sec_idf_w", "sec_coel_p", "sec_w_abs_ppm",
    "ms1_ppm_trace_std", "ms1_iso_m1_err", "ms1_m0_frac_scans", "ms1_m1_frac_scans", "coel_apex_spec_cos",
    "comp_n_unshared", "comp_frac_unshared", "comp_n_shared_stronger", "comp_score_gap",
    "frag_mass_ll", "all_frag_mass_ll", "frag_tight_frac",
    "rdev_max_exc", "rdev_min_def", "rdev_frac_exc2", "rdev_skew",
    "sa_gap", "sa_is_dom", "sa_log_cnt"
};
static constexpr py::ssize_t kDiaPackedNFeat = 108;
static_assert(sizeof(kDiaPackedFeatNames) / sizeof(kDiaPackedFeatNames[0]) == kDiaPackedNFeat, "feat count mismatch");
static_assert(kDiaPackedNFeat == kDiaPackedNFeatCore, "core feat count mismatch");


static py::dict packed_chunks_to_dict(std::vector<PackedDiaHits>& chunks, int n_threads) {
    const size_t ns = chunks.size();
    std::vector<size_t> off(ns + 1, 0);
    for (size_t i = 0; i < ns; ++i) off[i + 1] = off[i] + chunks[i].n;
    const size_t tot = off[ns];
    const py::ssize_t sn = static_cast<py::ssize_t>(tot);
    py::array_t<int32_t> prec_idx(sn), peak_rank(sn), apex_scan_idx(sn);
    py::array_t<float> rt_apex(sn), fwhm_scans(sn);
    py::array_t<uint8_t> is_staggered(sn);
    py::array_t<double> rank_score(sn);
    py::array_t<float> frag_med_ppm(sn), frag_mad_ppm(sn), ms1_ppm(sn), ms1_area(sn), xic_area(sn);
    py::array_t<float> frag_areas({sn, py::ssize_t(12)});
    py::array_t<float> X_base({sn, kDiaPackedNFeat});

    if (tot > 0) {
        int32_t* p_pi = prec_idx.mutable_data();
        int32_t* p_pr = peak_rank.mutable_data();
        int32_t* p_as = apex_scan_idx.mutable_data();
        float* p_rt = rt_apex.mutable_data();
        float* p_fw = fwhm_scans.mutable_data();
        uint8_t* p_is = is_staggered.mutable_data();
        double* p_rs = rank_score.mutable_data();
        float* p_fmp = frag_med_ppm.mutable_data();
        float* p_fma = frag_mad_ppm.mutable_data();
        float* p_mp = ms1_ppm.mutable_data();
        float* p_ma = ms1_area.mutable_data();
        float* p_xa = xic_area.mutable_data();
        float* p_fa = frag_areas.mutable_data();
        float* p_X = X_base.mutable_data();
        const size_t nf_col = static_cast<size_t>(kDiaPackedNFeat);
        int nt = n_threads;
#ifdef _OPENMP
        if (nt <= 0) nt = omp_get_max_threads();
        #pragma omp parallel for num_threads(nt) schedule(dynamic, 1) if(nt > 1 && tot >= 32768)
#else
        (void)n_threads; (void)nt;
#endif
        for (int64_t ii = 0; ii < static_cast<int64_t>(ns); ++ii) {
            size_t i = static_cast<size_t>(ii);
            auto& c = chunks[i];
            if (c.n == 0) continue;
            size_t o = off[i];
            std::memcpy(p_pi + o, c.prec_idx.data(), c.n * sizeof(int32_t));
            std::memcpy(p_pr + o, c.peak_rank.data(), c.n * sizeof(int32_t));
            std::memcpy(p_as + o, c.apex_scan_idx.data(), c.n * sizeof(int32_t));
            std::memcpy(p_rt + o, c.rt_apex.data(), c.n * sizeof(float));
            std::memcpy(p_fw + o, c.fwhm_scans.data(), c.n * sizeof(float));
            std::memcpy(p_is + o, c.is_staggered.data(), c.n * sizeof(uint8_t));
            std::memcpy(p_rs + o, c.rank_score.data(), c.n * sizeof(double));
            std::memcpy(p_fmp + o, c.frag_med_ppm.data(), c.n * sizeof(float));
            std::memcpy(p_fma + o, c.frag_mad_ppm.data(), c.n * sizeof(float));
            std::memcpy(p_mp + o, c.ms1_ppm.data(), c.n * sizeof(float));
            std::memcpy(p_ma + o, c.ms1_area.data(), c.n * sizeof(float));
            std::memcpy(p_xa + o, c.xic_area.data(), c.n * sizeof(float));
            std::memcpy(p_fa + o * 12, c.frag_areas.data(), c.n * 12 * sizeof(float));
            std::memcpy(p_X + o * nf_col, c.X_base.data(), c.n * nf_col * sizeof(float));
            // Offsets are fixed; this worker has finished the only read of its chunk.
            c = PackedDiaHits{};
        }
    }
    py::dict d;
    d["prec_idx"] = prec_idx; d["peak_rank"] = peak_rank; d["apex_scan_idx"] = apex_scan_idx;
    d["rt_apex"] = rt_apex; d["fwhm_scans"] = fwhm_scans; d["is_staggered"] = is_staggered;
    d["rank_score"] = rank_score;
    d["frag_med_ppm"] = frag_med_ppm; d["frag_mad_ppm"] = frag_mad_ppm;
    d["ms1_ppm"] = ms1_ppm; d["ms1_area"] = ms1_area; d["xic_area"] = xic_area;
    d["frag_areas"] = frag_areas;
    d["X_base"] = X_base;
    return d;
}

namespace {

inline std::string_view trim_sv(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\r')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

inline bool parse_double_sv(std::string_view sv, double& out) noexcept {
    sv = trim_sv(sv);
    if (sv.empty()) return false;
    const char* b = sv.data();
    const char* e = b + sv.size();
    auto r = std::from_chars(b, e, out);
    return (r.ec == std::errc() && r.ptr == e && std::isfinite(out));
}

inline bool parse_int_sv(std::string_view sv, int32_t& out) noexcept {
    sv = trim_sv(sv);
    if (sv.empty()) return false;
    const char* b = sv.data();
    const char* e = b + sv.size();
    constexpr int64_t kI32Min = static_cast<int64_t>(std::numeric_limits<int32_t>::min());
    constexpr int64_t kI32Max = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    int64_t v = 0;
    auto r = std::from_chars(b, e, v);
    if (r.ec == std::errc() && r.ptr == e) {
        if (v < kI32Min || v > kI32Max) return false;
        out = static_cast<int32_t>(v);
        return true;
    }
    double dv = 0.0;
    auto r2 = std::from_chars(b, e, dv);
    if (r2.ec == std::errc() && r2.ptr == e && std::isfinite(dv) && std::floor(dv) == dv) {
        if (dv < static_cast<double>(kI32Min) || dv > static_cast<double>(kI32Max)) return false;
        out = static_cast<int32_t>(dv);
        return true;
    }
    return false;
}

inline std::string strip_mod_seq_sv(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    int b_depth = 0, p_depth = 0;
    for (char c : sv) {
        if (c == '[') { ++b_depth; continue; }
        if (c == ']' && b_depth > 0) { --b_depth; continue; }
        if (c == '(') { ++p_depth; continue; }
        if (c == ')' && p_depth > 0) { --p_depth; continue; }
        if (b_depth > 0 || p_depth > 0 || c == '_') continue;
        out.push_back(c);
    }
    return out;
}

struct SvChargeKey {
    std::string_view mseq;
    int32_t z;
    bool operator==(const SvChargeKey& o) const noexcept { return z == o.z && mseq == o.mseq; }
};

struct SvChargeHash {
    size_t operator()(const SvChargeKey& k) const noexcept {
        size_t h = std::hash<std::string_view>{}(k.mseq);
        return h ^ (static_cast<size_t>(k.z) * 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2));
    }
};

struct ParsedFrag {
    double fmz;
    double fint_sort;
    uint8_t ftype;
    int16_t fnum;
    uint8_t fz;
};

struct ParsedRun {
    std::string_view mseq;
    std::string_view strip;
    std::string_view prot;
    double pmz = 0.0;
    double irt = 0.0;
    int32_t z = 0;
    bool has_strip = false;
    bool has_prot = false;
    uint32_t frag_start = 0;
    uint32_t frag_count = 0;
    uint16_t chunk_id = 0;
    bool sorted = true;
};

struct MmapGuard {
    const char* ptr = nullptr;
    size_t len = 0;
    int fd = -1;
    ~MmapGuard() {
#ifdef __unix__
        if (ptr && len > 0) ::munmap(const_cast<char*>(ptr), len);
        if (fd >= 0) ::close(fd);
#endif
    }
};

// Pure C++20 mmap parallel TSV library loader + decoy expansion.
// Returns py::none() when file contains quotes or unexpected formatting so Python falls back cleanly.
static py::object load_tsv_library_mmap_cpp(
    const std::string& path,
    int n_decoys_per_target,
    int max_frags_per_prec,
    int n_threads,
    uint64_t decoy_seed = 0ULL
) {
#ifndef __unix__
    (void)decoy_seed; (void)path; (void)n_decoys_per_target; (void)max_frags_per_prec; (void)n_threads;
    return py::none();
#else
    MmapGuard mg;
    mg.fd = ::open(path.c_str(), O_RDONLY);
    if (mg.fd < 0) throw std::runtime_error("Spectral library not found: " + path);
    struct stat st{};
    if (::fstat(mg.fd, &st) != 0) throw std::runtime_error("Cannot stat spectral library: " + path);
    mg.len = static_cast<size_t>(st.st_size);
    if (mg.len == 0) return py::none();
    void* mp = ::mmap(nullptr, mg.len, PROT_READ, MAP_PRIVATE, mg.fd, 0);
    if (mp == MAP_FAILED) return py::none();
    mg.ptr = static_cast<const char*>(mp);
    ::madvise(mp, mg.len, MADV_SEQUENTIAL);

    // Quick header parse
    const char* data = mg.ptr;
    const size_t fsize = mg.len;
    size_t h_end = 0;
    while (h_end < fsize && data[h_end] != '\n') ++h_end;
    std::string_view hdr(data, h_end);
    if (!hdr.empty() && hdr.back() == '\r') hdr.remove_suffix(1);
    if (hdr.find('"') != std::string_view::npos) return py::none();

    std::unordered_map<std::string, int> col_map;
    std::vector<std::string> hdr_cols;
    {
        size_t pos = 0;
        int ci = 0;
        while (true) {
            size_t tab = hdr.find('\t', pos);
            std::string_view tok = (tab == std::string_view::npos) ? hdr.substr(pos) : hdr.substr(pos, tab - pos);
            std::string orig(tok);
            std::string low = orig;
            for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            col_map[low] = ci; // keep LAST occurrence to match Python dict comprehension
            hdr_cols.push_back(std::move(orig));
            ++ci;
            if (tab == std::string_view::npos) break;
            pos = tab + 1;
        }
    }
    auto pick_opt = [&](std::initializer_list<const char*> opts) -> int {
        for (const char* o : opts) {
            auto it = col_map.find(o);
            if (it != col_map.end()) return it->second;
        }
        return -1;
    };
    const int c_pmz = pick_opt({"precursormz", "precursor_mz"});
    const int c_fmz = pick_opt({"productmz", "fragmentmz", "product_mz", "fragment_mz"});
    const int c_fint = pick_opt({"libraryintensity", "relativeintensity", "library_intensity", "fragment_intensity"});
    const int c_z = pick_opt({"precursorcharge", "precursor_charge", "charge"});
    const int c_mseq = pick_opt({"modifiedpeptidesequence", "modifiedpeptide", "modified.sequence", "modified_sequence", "peptidesequence", "sequence"});
    if (c_pmz < 0 || c_fmz < 0 || c_fint < 0 || c_z < 0 || c_mseq < 0) return py::none();
    const int c_strip = pick_opt({"strippedpeptide", "peptidesequence"});
    const int c_irt = pick_opt({"normalizedretentiontime", "tr_recalibrated", "irt", "rt"});
    const int c_prot = pick_opt({"proteinid", "proteinname", "protein.ids", "uniprotid", "proteins", "protein"});
    const int c_decoy = pick_opt({"decoy"});
    const int c_ftype = pick_opt({"fragmenttype", "fragmentiontype", "fragment_type"});
    const int c_fnum = pick_opt({"fragmentseriesnumber", "fragmentnumber", "fragment_number"});
    const int c_fz = pick_opt({"fragmentcharge", "fragment_charge"});
    int max_col = std::max({c_pmz, c_fmz, c_fint, c_z, c_mseq, c_strip, c_irt, c_prot, c_decoy, c_ftype, c_fnum, c_fz});

    const size_t body_start = (h_end < fsize) ? (h_end + 1) : fsize;
    if (body_start >= fsize || max_frags_per_prec <= 0) {
        return py::none();
    }

    int nt = n_threads;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
#else
    (void)n_threads;
    nt = 1;
#endif
    const int n_chunks = (fsize - body_start >= 1024 * 1024) ? std::clamp(nt, 1, 64) : 1;
    std::vector<size_t> c_off(static_cast<size_t>(n_chunks + 1), body_start);
    c_off[static_cast<size_t>(n_chunks)] = fsize;
    for (int k = 1; k < n_chunks; ++k) {
        size_t pos = body_start + ((fsize - body_start) * static_cast<size_t>(k)) / static_cast<size_t>(n_chunks);
        while (pos < fsize && data[pos] != '\n') ++pos;
        if (pos < fsize) ++pos;
        c_off[static_cast<size_t>(k)] = pos;
    }

    std::vector<std::vector<ParsedRun>> ch_runs(static_cast<size_t>(n_chunks));
    std::vector<std::vector<ParsedFrag>> ch_frags(static_cast<size_t>(n_chunks));
    std::vector<uint8_t> ch_fail(static_cast<size_t>(n_chunks), 0);

    bool need_fallback = false;
    {
        py::gil_scoped_release rel;
#ifdef _OPENMP
        #pragma omp parallel for num_threads(n_chunks) schedule(static) if(n_chunks > 1)
#endif
        for (int ck = 0; ck < n_chunks; ++ck) {
            size_t p = c_off[static_cast<size_t>(ck)];
            size_t pend = c_off[static_cast<size_t>(ck + 1)];
            if (p >= pend) continue;
            auto& runs = ch_runs[static_cast<size_t>(ck)];
            auto& frags = ch_frags[static_cast<size_t>(ck)];
            size_t est_rows = (pend - p) / 160 + 16;
            frags.reserve(est_rows);
            runs.reserve(est_rows / 8 + 16);
            std::vector<std::string_view> fields(static_cast<size_t>(max_col + 1));

            while (p < pend) {
                const char* ls = data + p;
                const char* nl = static_cast<const char*>(std::memchr(ls, '\n', pend - p));
                size_t llen = nl ? static_cast<size_t>(nl - ls) : (pend - p);
                p += nl ? (llen + 1) : llen;
                if (llen > 0 && ls[llen - 1] == '\r') --llen;
                if (llen == 0) continue;
                // Fall back to Python parser on non-ASCII bytes so invalid UTF-8 raises UnicodeDecodeError cleanly
                {
                    bool non_ascii = false;
                    for (size_t bi = 0; bi < llen; ++bi) {
                        if (static_cast<unsigned char>(ls[bi]) >= 0x80U) { non_ascii = true; break; }
                    }
                    if (non_ascii) { ch_fail[static_cast<size_t>(ck)] = 1; break; }
                }

                // Split up to max_col
                int fc = 0;
                const char* cur = ls;
                const char* lend = ls + llen;
                while (cur <= lend && fc <= max_col) {
                    const char* tb = static_cast<const char*>(std::memchr(cur, '\t', static_cast<size_t>(lend - cur)));
                    size_t fl = tb ? static_cast<size_t>(tb - cur) : static_cast<size_t>(lend - cur);
                    if (fl > 0 && cur[0] == '"') { ch_fail[static_cast<size_t>(ck)] = 1; break; }
                    fields[static_cast<size_t>(fc++)] = std::string_view(cur, fl);
                    if (!tb) break;
                    cur = tb + 1;
                }
                if (ch_fail[static_cast<size_t>(ck)]) break;
                if (fc <= max_col) { ch_fail[static_cast<size_t>(ck)] = 1; break; }

                if (c_decoy >= 0) {
                    int32_t dv = 0;
                    if (!parse_int_sv(fields[static_cast<size_t>(c_decoy)], dv)) {
                        ch_fail[static_cast<size_t>(ck)] = 1; break;
                    }
                    if (dv != 0) continue;
                }
                std::string_view mseq = fields[static_cast<size_t>(c_mseq)];
                int32_t z = 0;
                double fmz = 0.0, fint_s = 0.0;
                if (!parse_int_sv(fields[static_cast<size_t>(c_z)], z) ||
                    !parse_double_sv(fields[static_cast<size_t>(c_fmz)], fmz) ||
                    !parse_double_sv(fields[static_cast<size_t>(c_fint)], fint_s)) {
                    ch_fail[static_cast<size_t>(ck)] = 1; break;
                }
                uint8_t ftype = 2;
                if (c_ftype >= 0) {
                    auto ft = fields[static_cast<size_t>(c_ftype)];
                    if (!ft.empty()) {
                        char c0 = ft[0];
                        if (c0 == 'b' || c0 == 'B') ftype = 0;
                        else if (c0 == 'y' || c0 == 'Y') ftype = 1;
                    }
                }
                int16_t fnum = 0;
                if (c_fnum >= 0) {
                    int32_t fnv = 0;
                    if (!parse_int_sv(fields[static_cast<size_t>(c_fnum)], fnv) ||
                        fnv < static_cast<int32_t>(std::numeric_limits<int16_t>::min()) ||
                        fnv > static_cast<int32_t>(std::numeric_limits<int16_t>::max())) {
                        ch_fail[static_cast<size_t>(ck)] = 1; break;
                    }
                    fnum = static_cast<int16_t>(fnv);
                }
                uint8_t fz = 1;
                if (c_fz >= 0) {
                    int32_t fzv = 1;
                    if (!parse_int_sv(fields[static_cast<size_t>(c_fz)], fzv) ||
                        fzv > static_cast<int32_t>(std::numeric_limits<uint8_t>::max())) {
                        ch_fail[static_cast<size_t>(ck)] = 1; break;
                    }
                    fz = static_cast<uint8_t>(std::max<int32_t>(1, fzv));
                }

                if (!runs.empty() && runs.back().z == z && runs.back().mseq == mseq) {
                    auto& prev = frags.back();
                    if (!(prev.fint_sort > fint_s || (prev.fint_sort == fint_s && prev.fmz <= fmz))) {
                        runs.back().sorted = false;
                    }
                    frags.push_back(ParsedFrag{fmz, fint_s, ftype, fnum, fz});
                    runs.back().frag_count += 1;
                } else {
                    double pmz = 0.0, irt = 0.0;
                    if (!parse_double_sv(fields[static_cast<size_t>(c_pmz)], pmz)) {
                        ch_fail[static_cast<size_t>(ck)] = 1; break;
                    }
                    if (c_irt >= 0 && !parse_double_sv(fields[static_cast<size_t>(c_irt)], irt)) {
                        ch_fail[static_cast<size_t>(ck)] = 1; break;
                    }
                    ParsedRun rr;
                    rr.mseq = mseq;
                    rr.z = z;
                    rr.pmz = pmz;
                    rr.irt = irt;
                    if (c_strip >= 0) { rr.strip = fields[static_cast<size_t>(c_strip)]; rr.has_strip = true; }
                    if (c_prot >= 0) { rr.prot = fields[static_cast<size_t>(c_prot)]; rr.has_prot = true; }
                    rr.frag_start = static_cast<uint32_t>(frags.size());
                    rr.frag_count = 1;
                    rr.chunk_id = static_cast<uint16_t>(ck);
                    rr.sorted = true;
                    frags.push_back(ParsedFrag{fmz, fint_s, ftype, fnum, fz});
                    runs.push_back(rr);
                }
            }
        }
        for (int ck = 0; ck < n_chunks; ++ck) {
            if (ch_fail[static_cast<size_t>(ck)]) { need_fallback = true; break; }
        }
    }
    if (need_fallback) return py::none();

    // Merge all runs across chunks (deduplicating split boundary runs & any interleaved runs)
    BuiltDecoyLib built;
    std::vector<std::string> tgt_mseq, tgt_prot;
    bool empty_after_decoy = false;
    {
        py::gil_scoped_release rel;
        size_t tot_runs = 0;
        for (int ck = 0; ck < n_chunks; ++ck) tot_runs += ch_runs[static_cast<size_t>(ck)].size();
        if (tot_runs == 0) {
            empty_after_decoy = true;
        } else {
            struct Group {
                ParsedRun head;
                std::vector<std::pair<uint16_t, std::pair<uint32_t, uint32_t>>> extra;
                bool all_sorted = true;
            };
            std::vector<Group> groups;
            groups.reserve(tot_runs);
            std::unordered_map<SvChargeKey, size_t, SvChargeHash> gmap;
            gmap.reserve(tot_runs * 2 + 16);

            for (int ck = 0; ck < n_chunks; ++ck) {
                for (const auto& rr : ch_runs[static_cast<size_t>(ck)]) {
                    SvChargeKey key{rr.mseq, rr.z};
                    auto [it, ins] = gmap.emplace(key, groups.size());
                    if (ins) {
                        groups.push_back(Group{rr, {}, rr.sorted});
                    } else {
                        auto& g = groups[it->second];
                        g.extra.emplace_back(rr.chunk_id, std::make_pair(rr.frag_start, rr.frag_count));
                        g.all_sorted = false;
                    }
                }
            }
            const size_t ng = groups.size();
            // Sort canonically by f"{mseq}_{z}" (exact match to library.py!)
            auto cmp_key = [&](size_t a, size_t b) {
                const auto& ga = groups[a].head;
                const auto& gb = groups[b].head;
                if (ga.mseq == gb.mseq) {
                    char ba[24], bb[24];
                    auto ra = std::to_chars(ba, ba + 24, ga.z);
                    auto rb = std::to_chars(bb, bb + 24, gb.z);
                    return std::string_view(ba, static_cast<size_t>(ra.ptr - ba)) < std::string_view(bb, static_cast<size_t>(rb.ptr - bb));
                }
                // Compare ga.mseq + "_" + str(ga.z) vs gb.mseq + "_" + str(gb.z)
                const size_t na = ga.mseq.size(), nb = gb.mseq.size();
                const size_t nm = std::min(na, nb);
                int c = std::memcmp(ga.mseq.data(), gb.mseq.data(), nm);
                if (c != 0) return c < 0;
                char sa[32], sb[32];
                sa[0] = '_'; sb[0] = '_';
                auto ra = std::to_chars(sa + 1, sa + 32, ga.z);
                auto rb = std::to_chars(sb + 1, sb + 32, gb.z);
                std::string_view ta(sa, static_cast<size_t>(ra.ptr - sa));
                std::string_view tb(sb, static_cast<size_t>(rb.ptr - sb));
                auto get_ch = [](std::string_view m, std::string_view t, size_t idx) noexcept -> unsigned char {
                    return static_cast<unsigned char>(idx < m.size() ? m[idx] : t[idx - m.size()]);
                };
                const size_t la = na + ta.size(), lb = nb + tb.size();
                for (size_t i = nm; i < std::min(la, lb); ++i) {
                    unsigned char ca = get_ch(ga.mseq, ta, i);
                    unsigned char cb = get_ch(gb.mseq, tb, i);
                    if (ca != cb) return ca < cb;
                }
                return la < lb;
            };
            std::vector<size_t> g_ord(ng);
            for (size_t i = 0; i < ng; ++i) g_ord[i] = i;
            std::sort(g_ord.begin(), g_ord.end(), cmp_key);

            std::vector<std::string> tgt_seq(ng);
            tgt_mseq.resize(ng);
            tgt_prot.resize(ng);
            std::vector<double> tgt_pmz(ng), tgt_irt(ng);
            std::vector<int32_t> tgt_z(ng);
            std::vector<int64_t> tgt_foff(ng + 1, 0);
            for (size_t i = 0; i < ng; ++i) {
                const auto& g = groups[g_ord[i]];
                size_t cnt = g.head.frag_count;
                for (const auto& ex : g.extra) cnt += ex.second.second;
                tgt_foff[i + 1] = tgt_foff[i] + static_cast<int64_t>(std::min<size_t>(cnt, static_cast<size_t>(max_frags_per_prec)));
            }
            const size_t tot_f = static_cast<size_t>(tgt_foff[ng]);
            std::vector<double> tgt_fmz(tot_f);
            std::vector<float> tgt_fint(tot_f);
            std::vector<uint8_t> tgt_ftype(tot_f);
            std::vector<int16_t> tgt_fnum(tot_f);
            std::vector<uint8_t> tgt_fz(tot_f);

#ifdef _OPENMP
            #pragma omp parallel num_threads(nt) if(nt > 1 && ng >= 4096)
#endif
            {
                std::vector<ParsedFrag> scratch;
                scratch.reserve(32);
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int64_t ii = 0; ii < static_cast<int64_t>(ng); ++ii) {
                    size_t i = static_cast<size_t>(ii);
                    const auto& g = groups[g_ord[i]];
                    const auto& h = g.head;
                    tgt_mseq[i].assign(h.mseq.data(), h.mseq.size());
                    if (h.has_strip) tgt_seq[i].assign(h.strip.data(), h.strip.size());
                    else tgt_seq[i] = strip_mod_seq_sv(h.mseq);
                    if (h.has_prot) tgt_prot[i].assign(h.prot.data(), h.prot.size());
                    else tgt_prot[i] = "UNKNOWN";
                    tgt_pmz[i] = h.pmz;
                    tgt_z[i] = h.z;
                    tgt_irt[i] = h.irt;

                    size_t dst = static_cast<size_t>(tgt_foff[i]);
                    size_t keep = static_cast<size_t>(tgt_foff[i + 1] - tgt_foff[i]);
                    const ParsedFrag* src_p = nullptr;
                    if (g.extra.empty() && g.all_sorted) {
                        src_p = ch_frags[h.chunk_id].data() + h.frag_start;
                    } else {
                        scratch.clear();
                        const auto& vf0 = ch_frags[h.chunk_id];
                        scratch.insert(scratch.end(), vf0.begin() + h.frag_start, vf0.begin() + h.frag_start + h.frag_count);
                        for (const auto& ex : g.extra) {
                            const auto& vfe = ch_frags[ex.first];
                            scratch.insert(scratch.end(), vfe.begin() + ex.second.first, vfe.begin() + ex.second.first + ex.second.second);
                        }
                        std::stable_sort(scratch.begin(), scratch.end(), [](const ParsedFrag& a, const ParsedFrag& b) {
                            if (a.fint_sort != b.fint_sort) return a.fint_sort > b.fint_sort;
                            return a.fmz < b.fmz;
                        });
                        src_p = scratch.data();
                    }
                    for (size_t k = 0; k < keep; ++k) {
                        tgt_fmz[dst + k] = src_p[k].fmz;
                        tgt_fint[dst + k] = std::max(0.0f, static_cast<float>(src_p[k].fint_sort));
                        tgt_ftype[dst + k] = src_p[k].ftype;
                        tgt_fnum[dst + k] = src_p[k].fnum;
                        tgt_fz[dst + k] = src_p[k].fz;
                    }
                }
            }
            built = expand_library_with_decoys(
                tgt_seq, tgt_pmz.data(), tgt_z.data(), tgt_irt.data(),
                tgt_foff.data(), tgt_fmz.data(), tgt_fint.data(),
                tgt_ftype.data(), tgt_fnum.data(), tgt_fz.data(),
                n_decoys_per_target, nt, decoy_seed
            );
        }
    }
    if (empty_after_decoy) {
        py::dict d;
        d["empty"] = true;
        return d;
    }

    // Build Python string lists directly with CPython C API (with NULL checks & cleanup on error)
    const size_t n_tgt_u = tgt_mseq.size();
    std::vector<PyObject*> py_tm(n_tgt_u, nullptr), py_tp(n_tgt_u, nullptr);
    PyObject* l_pseq = nullptr;
    PyObject* l_mseq = nullptr;
    PyObject* l_prot = nullptr;
    auto cleanup_and_throw = [&]() {
        for (size_t k = 0; k < n_tgt_u; ++k) { Py_XDECREF(py_tm[k]); Py_XDECREF(py_tp[k]); }
        Py_XDECREF(l_pseq); Py_XDECREF(l_mseq); Py_XDECREF(l_prot);
        throw py::error_already_set();
    };
    for (size_t i = 0; i < n_tgt_u; ++i) {
        py_tm[i] = PyUnicode_FromStringAndSize(tgt_mseq[i].data(), static_cast<Py_ssize_t>(tgt_mseq[i].size()));
        if (!py_tm[i]) cleanup_and_throw();
        py_tp[i] = PyUnicode_FromStringAndSize(tgt_prot[i].data(), static_cast<Py_ssize_t>(tgt_prot[i].size()));
        if (!py_tp[i]) cleanup_and_throw();
    }
    const size_t n_out = built.pep_seq.size();
    l_pseq = PyList_New(static_cast<Py_ssize_t>(n_out));
    l_mseq = PyList_New(static_cast<Py_ssize_t>(n_out));
    l_prot = PyList_New(static_cast<Py_ssize_t>(n_out));
    if (!l_pseq || !l_mseq || !l_prot) cleanup_and_throw();
    std::string tmp_s;
    tmp_s.reserve(256);
    for (size_t i = 0; i < n_out; ++i) {
        const std::string& ps = built.pep_seq[i];
        PyObject* op = PyUnicode_FromStringAndSize(ps.data(), static_cast<Py_ssize_t>(ps.size()));
        if (!op) cleanup_and_throw();
        PyList_SET_ITEM(l_pseq, static_cast<Py_ssize_t>(i), op);
        const int32_t dr = built.decoy_rank[i];
        const size_t oi = static_cast<size_t>(built.orig_tgt_idx[i]);
        if (dr == 0) {
            Py_INCREF(py_tm[oi]);
            Py_INCREF(py_tp[oi]);
            PyList_SET_ITEM(l_mseq, static_cast<Py_ssize_t>(i), py_tm[oi]);
            PyList_SET_ITEM(l_prot, static_cast<Py_ssize_t>(i), py_tp[oi]);
        } else {
            char hdr_buf[24];
            auto r = std::to_chars(hdr_buf, hdr_buf + 24, dr);
            size_t hl = static_cast<size_t>(r.ptr - hdr_buf);
            tmp_s.assign("DECOY_", 6);
            tmp_s.append(hdr_buf, hl);
            tmp_s.push_back('_');
            tmp_s.append(ps);
            PyObject* om = PyUnicode_FromStringAndSize(tmp_s.data(), static_cast<Py_ssize_t>(tmp_s.size()));
            if (!om) cleanup_and_throw();
            PyList_SET_ITEM(l_mseq, static_cast<Py_ssize_t>(i), om);
            tmp_s.assign("DECOY_", 6);
            tmp_s.append(hdr_buf, hl);
            tmp_s.push_back('|');
            tmp_s.append(tgt_prot[oi]);
            PyObject* opr = PyUnicode_FromStringAndSize(tmp_s.data(), static_cast<Py_ssize_t>(tmp_s.size()));
            if (!opr) cleanup_and_throw();
            PyList_SET_ITEM(l_prot, static_cast<Py_ssize_t>(i), opr);
        }
    }
    for (size_t i = 0; i < n_tgt_u; ++i) {
        Py_DECREF(py_tm[i]);
        Py_DECREF(py_tp[i]);
    }

    py::dict d;
    d["empty"] = false;
    d["prec_mz"] = vec_to_np(built.prec_mz);
    d["charge"] = vec_to_np(built.charge);
    d["irt"] = vec_to_np(built.irt);
    d["pair_id"] = vec_to_np(built.pair_id);
    d["decoy_rank"] = vec_to_np(built.decoy_rank);
    d["pep_seq"] = py::reinterpret_steal<py::list>(l_pseq);
    d["mod_seq"] = py::reinterpret_steal<py::list>(l_mseq);
    d["proteins"] = py::reinterpret_steal<py::list>(l_prot);
    d["frag_offsets"] = vec_to_np(built.frag_offsets);
    d["frag_mz"] = vec_to_np(built.frag_mz);
    d["frag_int"] = vec_to_np(built.frag_int);
    return d;
#endif
}

} // namespace

PYBIND11_MODULE(_cupella_ext, m) {
    m.doc() = "CUPELLA C++20 core extension (OpenMP-optional, deterministic)";

    m.def("has_openmp", []() {
#ifdef _OPENMP
        return true;
#else
        return false;
#endif
    });

    py::class_<SpectraRun>(m, "SpectraRun")
        .def_readonly("n_spectra", &SpectraRun::n_spectra)
        .def("n_peaks", [](const SpectraRun& r) { return static_cast<int64_t>(r.mz.size()); })
        .def("to_dict", &run_to_dict)
        .def("metadata", [](const SpectraRun& r) {
            py::dict d;
            d["n_spectra"] = r.n_spectra;
            d["n_peaks"] = static_cast<int64_t>(r.mz.size());
            d["offsets"] = vec_to_np(r.offsets);
            d["scan_num"] = vec_to_np(r.scan_num);
            d["ms_level"] = vec_to_np(r.ms_level);
            d["rt_min"] = vec_to_np(r.rt_min);
            d["precursor_mz"] = vec_to_np(r.precursor_mz);
            d["iso_target"] = vec_to_np(r.iso_target);
            d["iso_lower"] = vec_to_np(r.iso_lower);
            d["iso_upper"] = vec_to_np(r.iso_upper);
            d["precursor_charge"] = vec_to_np(r.precursor_charge);
            return d;
        })
        .def("spectrum_peaks", [](const SpectraRun& r, int64_t idx) {
            if (idx < 0 || idx >= r.n_spectra) throw std::out_of_range("spectrum index out of range");
            int64_t lo = r.offsets[static_cast<size_t>(idx)];
            int64_t hi = r.offsets[static_cast<size_t>(idx + 1)];
            size_t n = static_cast<size_t>(hi - lo);
            py::array_t<double> amz(n);
            py::array_t<float> ai(n);
            if (n > 0) {
                std::memcpy(amz.mutable_data(), r.mz.data() + lo, n * sizeof(double));
                std::memcpy(ai.mutable_data(), r.intensity.data() + lo, n * sizeof(float));
            }
            return py::make_tuple(amz, ai);
        });

    m.def("read_mzml", &read_mzml, py::arg("path"), py::arg("n_threads") = 0,
          py::call_guard<py::gil_scoped_release>());
    m.def("read_mgf", &read_mgf, py::arg("path"),
          py::call_guard<py::gil_scoped_release>());
    m.def("from_arrays", &build_run_from_arrays);

    py::class_<DigestDB>(m, "DigestDB")
        .def_readonly("n_pairs", &DigestDB::n_pairs)
        .def_readonly("n_decoys_per_target", &DigestDB::n_decoys_per_target)
        .def_readonly("protein_names", &DigestDB::protein_names)
        .def_readonly("target_peps_il", &DigestDB::target_peps_il)
        .def("n_sequences", [](const DigestDB& db) { return static_cast<int64_t>(db.n_sequences()); })
        .def("n_peptidoforms", [](const DigestDB& db) { return static_cast<int64_t>(db.peptidoforms.size()); })
        .def("get_sequences", [](const DigestDB& db, const std::vector<int32_t>& ids) {
            const size_t ns = db.n_sequences();
            std::vector<std::string> out;
            out.reserve(ids.size());
            for (int32_t id : ids) {
                if (id < 0 || static_cast<size_t>(id) >= ns) throw std::out_of_range("seq_idx out of range");
                out.emplace_back(db.seq_view(id));
            }
            return out;
        })
        .def("get_target_peps_il", [](const DigestDB& db, const std::vector<int32_t>& ids) {
            std::vector<std::string> out;
            out.reserve(ids.size());
            for (int32_t id : ids) out.push_back(db.target_peps_il.at(static_cast<size_t>(id)));
            return out;
        })
        .def("all_sequences", [](const DigestDB& db) {
            const size_t ns = db.n_sequences();
            std::vector<std::string> out;
            out.reserve(ns);
            for (size_t i = 0; i < ns; ++i) out.emplace_back(db.seq_view(static_cast<int32_t>(i)));
            return out;
        })
        .def("pep_prot_csr", [](const DigestDB& db) {
            return py::make_tuple(vec_to_np(db.pep_prot_offsets), vec_to_np(db.pep_prot_ids));
        })
        .def("sorted_masses", [](const DigestDB& db) { return vec_to_np(db.sorted_masses); })
        .def("peptidoform_summary", [](const DigestDB& db) {
            size_t n = db.peptidoforms.size();
            py::array_t<int32_t> sidx(n), pid(n), dr(n), op(n);
            py::array_t<double> nm(n);
            py::array_t<uint8_t> nmc(n);
            for (size_t i = 0; i < n; ++i) {
                sidx.mutable_at(i) = db.peptidoforms[i].seq_idx;
                pid.mutable_at(i) = db.peptidoforms[i].pair_id;
                dr.mutable_at(i) = db.peptidoforms[i].decoy_rank;
                op.mutable_at(i) = db.peptidoforms[i].orig_pep_id;
                nm.mutable_at(i) = db.peptidoforms[i].neutral_mass;
                nmc.mutable_at(i) = db.peptidoforms[i].missed;
            }
            return py::make_tuple(sidx, pid, dr, op, nm, nmc);
        });

    m.def("build_digest_db", [](
              const std::vector<std::string>& prot_names,
              const std::vector<std::string>& prot_seqs,
              int min_len, int max_len, int max_missed, int n_decoys_per_target,
              bool var_ox_m, bool var_phospho_sty, bool var_pala,
              int max_var_mods, bool static_carbam_c, bool tryptic_digest, int n_threads,
              const std::vector<std::tuple<int, std::string, double>>& custom_var_mods,
              const std::vector<std::pair<std::string, double>>& custom_static_mods,
              int enzyme_code,
              int ext_shard_idx,
              int ext_n_shards
          ) {
              (void)tryptic_digest;
              return build_digest_db(prot_names, prot_seqs, min_len, max_len, max_missed,
                                     n_decoys_per_target, var_ox_m, var_phospho_sty, var_pala,
                                     max_var_mods, static_carbam_c, n_threads,
                                     custom_var_mods, custom_static_mods, enzyme_code,
                                     ext_shard_idx, ext_n_shards);
          },
          py::arg("prot_names"), py::arg("prot_seqs"),
          py::arg("min_len"), py::arg("max_len"), py::arg("max_missed"),
          py::arg("n_decoys_per_target"),
          py::arg("var_ox_m"), py::arg("var_phospho_sty"), py::arg("var_pala"),
          py::arg("max_var_mods"), py::arg("static_carbam_c"), py::arg("tryptic_digest") = true,
          py::arg("n_threads") = 0,
          py::arg("custom_var_mods") = std::vector<std::tuple<int, std::string, double>>{},
          py::arg("custom_static_mods") = std::vector<std::pair<std::string, double>>{},
          py::arg("enzyme_code") = 0,
          py::arg("ext_shard_idx") = 0,
          py::arg("ext_n_shards") = 1,
          py::call_guard<py::gil_scoped_release>());

    m.def("extract_tmt_reporters_cpp", [](
              const SpectraRun& run,
              py::array_t<int32_t, py::array::c_style | py::array::forcecast> spec_indices,
              py::array_t<double, py::array::c_style | py::array::forcecast> rep_mzs,
              double tol_ppm,
              double tol_da_cap,
              int n_threads
          ) {
              const py::ssize_t n_h = spec_indices.size();
              const py::ssize_t n_ch = rep_mzs.size();
              py::array_t<double> out({n_h, n_ch});
              double* op = out.mutable_data();
              const int32_t* sp = spec_indices.data();
              const double* rmz = rep_mzs.data();
              const double* mz = run.mz.data();
              const float* inten = run.intensity.data();
              const int64_t* off = run.offsets.data();
              const int64_t n_spec = run.n_spectra;
              {
                  py::gil_scoped_release rel;
#ifdef _OPENMP
                  int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
                  #pragma omp parallel for num_threads(nt) schedule(static) if(nt > 1 && n_h > 256)
#else
                  (void)n_threads;
#endif
                  for (py::ssize_t i = 0; i < n_h; ++i) {
                      double* row = op + i * n_ch;
                      const int32_t si = sp[i];
                      if (si < 0 || si >= n_spec) {
                          for (py::ssize_t c = 0; c < n_ch; ++c) row[c] = 0.0;
                          continue;
                      }
                      const int64_t lo = off[si];
                      const int64_t hi = off[si + 1];
                      for (py::ssize_t c = 0; c < n_ch; ++c) {
                          const double target = rmz[c];
                          const double tol = std::min(tol_da_cap, target * tol_ppm * 1e-6);
                          const double* it = std::lower_bound(mz + lo, mz + hi, target - tol);
                          double sum_i = 0.0;
                          for (; it < mz + hi && *it <= target + tol; ++it) {
                              sum_i += static_cast<double>(inten[it - mz]);
                          }
                          row[c] = sum_i;
                      }
                  }
              }
              return out;
          },
          py::arg("run"), py::arg("spec_indices"), py::arg("rep_mzs"),
          py::arg("tol_ppm") = 20.0, py::arg("tol_da_cap") = 0.0025, py::arg("n_threads") = 0);
    m.def("analytical_irt", &analytical_irt);
    m.def("featurize_peptides_rt", [](const std::vector<std::string>& seqs, int n_threads) {
        py::ssize_t n = static_cast<py::ssize_t>(seqs.size());
        py::array_t<double> arr({n, py::ssize_t(257)});
        if (n > 0) {
            double* ptr = arr.mutable_data();
            py::gil_scoped_release rel;
            featurize_peptides_rt_seq(seqs, ptr, n_threads);
        }
        return arr;
    }, py::arg("seqs"), py::arg("n_threads") = 0);
    m.def("averagine_envelope3", &averagine_envelope3);

    m.def("search_dda", [](
        const SpectraRun& run, const DigestDB& db,
        double pre_tol_ppm, double pre_shift_ppm,
        double frag_tol_ppm, double frag_tol_da,
        double frag_shift_ppm, double frag_shift_da,
        int min_iso_err, int max_iso_err,
        int min_charge, int max_charge,
        int top_k_per_spec, bool static_carbam_c, bool include_phospho_nl, int n_threads,
        double pre_sigma_ppm, double frag_sigma_ppm, double frag_sigma_da,
        std::array<double, 4> iso_log_prior, int max_spectra, bool compute_ms1
    ) {
        std::vector<PsmHit> hits;
        {
            py::gil_scoped_release rel;
            hits = search_dda(run, db, pre_tol_ppm, pre_shift_ppm, frag_tol_ppm, frag_tol_da,
                              frag_shift_ppm, frag_shift_da, min_iso_err, max_iso_err,
                              min_charge, max_charge, top_k_per_spec, static_carbam_c,
                              include_phospho_nl, n_threads,
                              pre_sigma_ppm, frag_sigma_ppm, frag_sigma_da,
                              iso_log_prior, max_spectra, compute_ms1);
        }
        return hits_to_dict(hits);
    },
    py::arg("run"), py::arg("db"),
    py::arg("pre_tol_ppm"), py::arg("pre_shift_ppm"),
    py::arg("frag_tol_ppm"), py::arg("frag_tol_da"),
    py::arg("frag_shift_ppm"), py::arg("frag_shift_da"),
    py::arg("min_iso_err"), py::arg("max_iso_err"),
    py::arg("min_charge"), py::arg("max_charge"),
    py::arg("top_k_per_spec"), py::arg("static_carbam_c"), py::arg("include_phospho_nl"),
    py::arg("n_threads") = 0,
    py::arg("pre_sigma_ppm") = 0.0, py::arg("frag_sigma_ppm") = 0.0, py::arg("frag_sigma_da") = 0.0,
    py::arg("iso_log_prior") = std::array<double, 4>{0.0, 0.0, 0.0, 0.0},
    py::arg("max_spectra") = 0, py::arg("compute_ms1") = true);

    m.def("compute_dda_ms1_xic", [](
        const SpectraRun& run,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> spec_idx,
        py::array_t<double, py::array::c_style | py::array::forcecast> neutral_mass,
        py::array_t<int8_t, py::array::c_style | py::array::forcecast> charge,
        double pre_shift_ppm, double pre_tol_ppm, int n_threads
    ) {
        py::ssize_t n = spec_idx.size();
        if (neutral_mass.size() != n || charge.size() != n) {
            throw std::invalid_argument("compute_dda_ms1_xic array length mismatch");
        }
        py::array_t<double> cos_a(n), ppm_a(n), log_a(n), dt_a(n);
        {
            py::gil_scoped_release rel;
            compute_dda_ms1_xic(
                run, spec_idx.data(), neutral_mass.data(), charge.data(), static_cast<int64_t>(n),
                pre_shift_ppm, pre_tol_ppm,
                cos_a.mutable_data(), ppm_a.mutable_data(), log_a.mutable_data(), dt_a.mutable_data(),
                n_threads
            );
        }
        return py::make_tuple(cos_a, ppm_a, log_a, dt_a);
    }, py::arg("run"), py::arg("spec_idx"), py::arg("neutral_mass"), py::arg("charge"),
       py::arg("pre_shift_ppm"), py::arg("pre_tol_ppm"), py::arg("n_threads") = 0);

    m.def("score_dia_window", [](
        const SpectraRun& run,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> win_scans,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> ms1_scans,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> prec_global_idx,
        py::array_t<double, py::array::c_style | py::array::forcecast> prec_mz,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> prec_charge,
        py::array_t<float, py::array::c_style | py::array::forcecast> rt_lo,
        py::array_t<float, py::array::c_style | py::array::forcecast> rt_hi,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> frag_offsets,
        py::array_t<double, py::array::c_style | py::array::forcecast> frag_mz,
        py::array_t<float, py::array::c_style | py::array::forcecast> frag_int,
        double ms2_tol_ppm, double ms2_shift_ppm,
        double ms1_tol_ppm, double ms1_shift_ppm,
        double sigma_scans, int top_p, int n_threads
    ) {
        std::vector<DiaPeakHit> hits;
        {
            py::gil_scoped_release rel;
            hits = score_dia_window(
                run,
                win_scans.data(), static_cast<int64_t>(win_scans.size()),
                ms1_scans.data(), static_cast<int64_t>(ms1_scans.size()),
                static_cast<int64_t>(prec_mz.size()),
                prec_global_idx.data(), prec_mz.data(), prec_charge.data(),
                rt_lo.data(), rt_hi.data(),
                frag_offsets.data(), frag_mz.data(), frag_int.data(),
                ms2_tol_ppm, ms2_shift_ppm, ms1_tol_ppm, ms1_shift_ppm,
                sigma_scans, top_p, n_threads
            );
        }
        return dia_hits_to_dict(hits);
    }, py::arg("run"), py::arg("win_scans"), py::arg("ms1_scans"),
       py::arg("prec_global_idx"), py::arg("prec_mz"), py::arg("prec_charge"),
       py::arg("rt_lo"), py::arg("rt_hi"),
       py::arg("frag_offsets"), py::arg("frag_mz"), py::arg("frag_int"),
       py::arg("ms2_tol_ppm"), py::arg("ms2_shift_ppm"),
       py::arg("ms1_tol_ppm"), py::arg("ms1_shift_ppm"),
       py::arg("sigma_scans"), py::arg("top_p"), py::arg("n_threads") = 0);

    py::class_<MzInvertedIndex>(m, "DiaMs1Index")
        .def_readonly("n_scans", &MzInvertedIndex::n_scans);

    m.def("build_ms1_index", [](
        const SpectraRun& run,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> ms1_scans
    ) {
        py::gil_scoped_release rel;
        return build_ms1_inverted_index(run, ms1_scans.data(), static_cast<int64_t>(ms1_scans.size()));
    });

    m.def("dia_packed_feature_names", []() {
        py::list out;
        for (py::ssize_t i = 0; i < kDiaPackedNFeat; ++i) out.append(std::string(kDiaPackedFeatNames[i]));
        return out;
    });

    m.def("fit_l2_logistic_irls_indexed", [](
        py::array_t<float, py::array::c_style | py::array::forcecast> X_base,
        py::array_t<float, py::array::c_style | py::array::forcecast> X_dyn,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> idx,
        py::array_t<float, py::array::c_style | py::array::forcecast> y,
        py::array_t<double, py::array::c_style | py::array::forcecast> mu,
        py::array_t<double, py::array::c_style | py::array::forcecast> inv_sd,
        double lam,
        py::array_t<double, py::array::c_style | py::array::forcecast> theta0,
        int max_iter, int n_threads, double neg_weight
    ) {
        int64_t d_b = (X_base.ndim() == 2) ? static_cast<int64_t>(X_base.shape(1)) : 0;
        int64_t d_d = (X_dyn.ndim() == 2) ? static_cast<int64_t>(X_dyn.shape(1)) : 0;
        const float* xd = (d_d > 0) ? X_dyn.data() : nullptr;
        const double* t0 = (theta0.size() == d_b + d_d + 1) ? theta0.data() : nullptr;
        IrlsResult res;
        {
            py::gil_scoped_release rel;
            res = fit_l2_logistic_irls_indexed(
                X_base.data(), d_b, xd, d_d,
                idx.data(), static_cast<int64_t>(idx.size()),
                y.data(), mu.data(), inv_sd.data(), lam, t0, max_iter, n_threads, neg_weight
            );
        }
        return py::make_tuple(vec_to_np(res.theta), res.converged, res.n_iter);
    }, py::arg("X_base"), py::arg("X_dyn"), py::arg("idx"), py::arg("y"),
       py::arg("mu"), py::arg("inv_sd"), py::arg("lam"), py::arg("theta0"),
       py::arg("max_iter"), py::arg("n_threads"), py::arg("neg_weight") = 1.0);

    m.def("score_linear_indexed", [](
        py::array_t<float, py::array::c_style | py::array::forcecast> X_base,
        py::array_t<float, py::array::c_style | py::array::forcecast> X_dyn,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> idx,
        py::array_t<double, py::array::c_style | py::array::forcecast> mu,
        py::array_t<double, py::array::c_style | py::array::forcecast> inv_sd,
        py::array_t<double, py::array::c_style | py::array::forcecast> theta,
        int n_threads
    ) {
        int64_t d_b = (X_base.ndim() == 2) ? static_cast<int64_t>(X_base.shape(1)) : 0;
        int64_t d_d = (X_dyn.ndim() == 2) ? static_cast<int64_t>(X_dyn.shape(1)) : 0;
        const float* xd = (d_d > 0) ? X_dyn.data() : nullptr;
        std::vector<double> out;
        {
            py::gil_scoped_release rel;
            out = score_linear_indexed(
                X_base.data(), d_b, xd, d_d,
                idx.data(), static_cast<int64_t>(idx.size()),
                mu.data(), inv_sd.data(), theta.data(), n_threads
            );
        }
        return vec_to_np(out);
    });



    m.def("compute_pair_rt_features", [](
        const std::vector<std::string>& seqs,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> charge,
        py::array_t<double, py::array::c_style | py::array::forcecast> irt
    ) {
        std::vector<double> flat;
        {
            py::gil_scoped_release rel;
            flat = compute_pair_rt_features(seqs, charge.data(), irt.data());
        }
        py::array_t<double> arr({static_cast<py::ssize_t>(seqs.size()), py::ssize_t(26)});
        if (!flat.empty()) std::memcpy(arr.mutable_data(), flat.data(), flat.size() * sizeof(double));
        return arr;
    });


    m.def("build_xic_filtered_dia_ptm_run", [](
        const SpectraRun& run,
        const std::vector<int32_t>& req_spec_idx,
        const std::vector<std::string>& req_seqs,
        const std::vector<int32_t>& req_charges,
        const std::vector<int32_t>& req_k_phospho,
        const std::vector<std::vector<int32_t>>& req_fpos,
        const std::vector<std::vector<double>>& req_fmass,
        const std::vector<int32_t>& req_win_idx,
        const std::vector<std::vector<int32_t>>& win_scans_list,
        double tol_ppm, double shift_ppm, int half_w_scans,
        bool include_pala, bool static_carbam_c, int n_threads
    ) {
        py::gil_scoped_release rel;
        return build_xic_filtered_dia_ptm_run(
            run, req_spec_idx, req_seqs, req_charges, req_k_phospho,
            req_fpos, req_fmass, req_win_idx, win_scans_list, tol_ppm, shift_ppm,
            half_w_scans, include_pala, static_carbam_c, n_threads
        );
    });

    m.def("score_ptm_isomers", [](
        const SpectraRun& run, int32_t spec_idx, const std::string& seq,
        const std::vector<int32_t>& candidate_sites, int k_mods, double mod_mass,
        bool include_nl_h3po4, int precursor_charge,
        double frag_tol_ppm, double frag_tol_da,
        double frag_shift_ppm, double frag_shift_da,
        bool static_carbam_c,
        const std::vector<int32_t>& fixed_var_pos,
        const std::vector<double>& fixed_var_mass
    ) {
        auto res = score_ptm_isomers(run, spec_idx, seq, candidate_sites, k_mods, mod_mass,
                                     include_nl_h3po4, precursor_charge, frag_tol_ppm, frag_tol_da,
                                     frag_shift_ppm, frag_shift_da, static_carbam_c,
                                     fixed_var_pos, fixed_var_mass);
        py::list out;
        for (const auto& r : res) {
            py::dict d;
            d["sites"] = r.sites;
            d["ll_total"] = r.ll_total;
            d["ll_site_det"] = r.ll_site_det;
            d["n_det_matched"] = r.n_det_matched;
            d["n_det_total"] = r.n_det_total;
            d["det_int_sum"] = r.det_int_sum;
            out.append(d);
        }
        return out;
    });

    py::class_<PtmFragModel>(m, "PtmFragModel")
        .def(py::init<>())
        .def("to_dict", [](const PtmFragModel& fm) {
            py::dict d;
            d["pi"] = std::vector<double>(fm.pi, fm.pi + 8);
            d["mu"] = std::vector<double>(fm.mu, fm.mu + 8);
            d["sd"] = std::vector<double>(fm.sd, fm.sd + 8);
            return d;
        });

    m.def("estimate_ptm_frag_model", &estimate_ptm_frag_model);

    m.def("score_ptm_isomers_bayes", [](
        const SpectraRun& run, int32_t spec_idx, const std::string& seq,
        const std::vector<int32_t>& candidate_sites, int k_mods, double mod_mass,
        bool include_nl_h3po4, int precursor_charge,
        double frag_tol_ppm, double frag_tol_da,
        double frag_shift_ppm, double frag_shift_da,
        bool static_carbam_c,
        const std::vector<int32_t>& fixed_var_pos,
        const std::vector<double>& fixed_var_mass,
        const PtmFragModel& model
    ) {
        auto res = score_ptm_isomers_bayes(run, spec_idx, seq, candidate_sites, k_mods, mod_mass,
                                           include_nl_h3po4, precursor_charge, frag_tol_ppm, frag_tol_da,
                                           frag_shift_ppm, frag_shift_da, static_carbam_c,
                                           fixed_var_pos, fixed_var_mass, model);
        py::list out;
        for (const auto& r : res) {
            py::dict d;
            d["sites"] = r.sites;
            d["ll_total"] = r.ll_total;
            d["ll_site_det"] = r.ll_site_det;
            d["n_det_matched"] = r.n_det_matched;
            d["n_det_total"] = r.n_det_total;
            d["det_int_sum"] = r.det_int_sum;
            out.append(d);
        }
        return out;
    });


    m.def("expand_library_with_decoys", [](
        const std::vector<std::string>& tgt_seq,
        py::array_t<double, py::array::c_style | py::array::forcecast> tgt_pmz,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> tgt_charge,
        py::array_t<double, py::array::c_style | py::array::forcecast> tgt_irt,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> tgt_foff,
        py::array_t<double, py::array::c_style | py::array::forcecast> tgt_fmz,
        py::array_t<float, py::array::c_style | py::array::forcecast> tgt_fint,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> tgt_ftype,
        py::array_t<int16_t, py::array::c_style | py::array::forcecast> tgt_fnum,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> tgt_fz,
        int n_decoys_per_target, int n_threads, uint64_t decoy_seed
    ) {
        BuiltDecoyLib res;
        {
            py::gil_scoped_release rel;
            res = expand_library_with_decoys(
                tgt_seq, tgt_pmz.data(), tgt_charge.data(), tgt_irt.data(),
                tgt_foff.data(), tgt_fmz.data(), tgt_fint.data(),
                tgt_ftype.data(), tgt_fnum.data(), tgt_fz.data(),
                n_decoys_per_target, n_threads, decoy_seed
            );
        }
        py::dict d;
        d["prec_mz"] = vec_to_np(res.prec_mz);
        d["charge"] = vec_to_np(res.charge);
        d["irt"] = vec_to_np(res.irt);
        d["pair_id"] = vec_to_np(res.pair_id);
        d["decoy_rank"] = vec_to_np(res.decoy_rank);
        d["orig_tgt_idx"] = vec_to_np(res.orig_tgt_idx);
        d["pep_seq"] = res.pep_seq;
        d["frag_offsets"] = vec_to_np(res.frag_offsets);
        d["frag_mz"] = vec_to_np(res.frag_mz);
        d["frag_int"] = vec_to_np(res.frag_int);
        return d;
    }, py::arg("tgt_seq"), py::arg("tgt_pmz"), py::arg("tgt_charge"), py::arg("tgt_irt"), py::arg("tgt_foff"), py::arg("tgt_fmz"), py::arg("tgt_fint"), py::arg("tgt_ftype"), py::arg("tgt_fnum"), py::arg("tgt_fz"), py::arg("n_decoys_per_target"), py::arg("n_threads") = 0, py::arg("decoy_seed") = uint64_t{0});


    m.def("compete_dia_fragments", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> scores,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> prec_idx,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> pair_id,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> decoy_rank,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> run_idx,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> strip_idx,
        py::array_t<float, py::array::c_style | py::array::forcecast> rt_apex,
        py::array frag_areas,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> foff_lib,
        py::array_t<double, py::array::c_style | py::array::forcecast> fmz_lib,
        py::array_t<double, py::array::c_style | py::array::forcecast> run_ms2_tol_ppm,
        py::array_t<double, py::array::c_style | py::array::forcecast> run_rt_tol_min,
        double sc_cut, double floor_sc, double max_sc, int min_unclaimed, int n_threads
    ) {
        if (frag_areas.ndim() != 2) throw std::runtime_error("frag_areas must be 2D");
        int64_t n = scores.size();
        int n_cols = static_cast<int>(frag_areas.shape(1));
        int n_runs = static_cast<int>(run_ms2_tol_ppm.size());
        std::vector<double> out;
        if (frag_areas.dtype().is(py::dtype::of<float>())) {
            auto fa32 = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(frag_areas);
            py::gil_scoped_release rel;
            out = compete_dia_fragments_cpp<float>(
                scores.data(), prec_idx.data(), pair_id.data(), decoy_rank.data(),
                run_idx.data(), strip_idx.data(), rt_apex.data(), fa32.data(),
                n, n_cols, foff_lib.data(), fmz_lib.data(),
                run_ms2_tol_ppm.data(), run_rt_tol_min.data(), n_runs,
                sc_cut, floor_sc, max_sc, min_unclaimed, n_threads
            );
        } else {
            auto fa64 = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(frag_areas);
            py::gil_scoped_release rel;
            out = compete_dia_fragments_cpp<double>(
                scores.data(), prec_idx.data(), pair_id.data(), decoy_rank.data(),
                run_idx.data(), strip_idx.data(), rt_apex.data(), fa64.data(),
                n, n_cols, foff_lib.data(), fmz_lib.data(),
                run_ms2_tol_ppm.data(), run_rt_tol_min.data(), n_runs,
                sc_cut, floor_sc, max_sc, min_unclaimed, n_threads
            );
        }
        return vec_to_np(out);
    });

    m.def("load_tsv_library_mmap", &load_tsv_library_mmap_cpp,
          py::arg("path"), py::arg("n_decoys_per_target") = 3,
          py::arg("max_frags_per_prec") = 12, py::arg("n_threads") = 0, py::arg("decoy_seed") = uint64_t{0});

    py::class_<DiaRunIndex>(m, "DiaRunIndex")
        .def("n_strips", [](const DiaRunIndex& r) { return static_cast<int64_t>(r.strips.size()); })
        .def("n_ms1", [](const DiaRunIndex& r) { return r.ms1_idx.n_scans; });

    m.def("build_dia_run_index", [](
        const SpectraRun& run,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> ms1_scans,
        const py::list& strip_scans_list,
        const py::list& strip_parity_list,
        int n_threads
    ) {
        const size_t ns = strip_scans_list.size();
        std::vector<py::array_t<int32_t, py::array::c_style | py::array::forcecast>> sc_hold;
        std::vector<py::array_t<int8_t, py::array::c_style | py::array::forcecast>> pa_hold;
        std::vector<const int32_t*> sc_ptrs(ns);
        std::vector<int64_t> sc_lens(ns);
        std::vector<const int8_t*> pa_ptrs(ns, nullptr);
        sc_hold.reserve(ns); pa_hold.reserve(ns);
        for (size_t i = 0; i < ns; ++i) {
            sc_hold.push_back(strip_scans_list[i].cast<py::array_t<int32_t, py::array::c_style | py::array::forcecast>>());
            sc_ptrs[i] = sc_hold.back().data();
            sc_lens[i] = static_cast<int64_t>(sc_hold.back().size());
            if (i < strip_parity_list.size() && !strip_parity_list[i].is_none()) {
                pa_hold.push_back(strip_parity_list[i].cast<py::array_t<int8_t, py::array::c_style | py::array::forcecast>>());
                if (pa_hold.back().size() == sc_hold.back().size()) pa_ptrs[i] = pa_hold.back().data();
            }
        }
        py::gil_scoped_release rel;
        return build_dia_run_index(run, ms1_scans.data(), static_cast<int64_t>(ms1_scans.size()),
                                   sc_ptrs, sc_lens, pa_ptrs, n_threads);
    }, py::arg("run"), py::arg("ms1_scans"), py::arg("strip_scans_list"),
       py::arg("strip_parity_list"), py::arg("n_threads") = 0);

    m.def("score_dia_all_strips_packed", [](
        const DiaRunIndex& ridx,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> strip_prec_off,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> strip_prec_ids,
        py::array_t<double, py::array::c_style | py::array::forcecast> lib_prec_mz,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> lib_prec_charge,
        py::array_t<float, py::array::c_style | py::array::forcecast> lib_rt_lo,
        py::array_t<float, py::array::c_style | py::array::forcecast> lib_rt_hi,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> lib_frag_off,
        py::array_t<double, py::array::c_style | py::array::forcecast> lib_frag_mz,
        py::array_t<float, py::array::c_style | py::array::forcecast> lib_frag_int,
        double ms2_tol_ppm, double ms2_shift_ppm,
        double ms1_tol_ppm, double ms1_shift_ppm,
        double sigma_scans, int top_p, int n_threads, double raw_pick_mix,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> lib_pair_id,
        py::bytes seq_buf,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> seq_off,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> lib_use_xby,
        bool run_nnls,
        py::array_t<float, py::array::c_style | py::array::forcecast> lib_pred_rt,
        double rt_sigma, int min_frag_hits, double ms1_sig_ppm, double ms2_sig_ppm
    ) {
        const int64_t n_lib = static_cast<int64_t>(lib_prec_mz.size());
        const int32_t* ppid = (lib_pair_id.size() == n_lib) ? lib_pair_id.data() : nullptr;
        const float* pprt = (lib_pred_rt.size() == n_lib) ? lib_pred_rt.data() : nullptr;
        char* sbuf_raw = nullptr; py::ssize_t sbuf_len = 0;
        PYBIND11_BYTES_AS_STRING_AND_SIZE(seq_buf.ptr(), &sbuf_raw, &sbuf_len);
        const char* sbuf = (seq_off.size() > 1 && sbuf_len > 0) ? sbuf_raw : nullptr;
        const int32_t* soff = (sbuf != nullptr) ? seq_off.data() : nullptr;
        const uint8_t* ux = (lib_use_xby.size() == n_lib && sbuf != nullptr) ? lib_use_xby.data() : nullptr;
        std::vector<PackedDiaHits> chunks;
        {
            py::gil_scoped_release rel;
            chunks = score_dia_all_strips_packed(
                ridx, strip_prec_off.data(), strip_prec_ids.data(),
                lib_prec_mz.data(), lib_prec_charge.data(),
                lib_rt_lo.data(), lib_rt_hi.data(),
                lib_frag_off.data(), lib_frag_mz.data(), lib_frag_int.data(),
                ms2_tol_ppm, ms2_shift_ppm, ms1_tol_ppm, ms1_shift_ppm,
                sigma_scans, top_p, n_threads, raw_pick_mix,
                ppid, sbuf, soff, ux, run_nnls, pprt, rt_sigma,
                min_frag_hits, ms1_sig_ppm, ms2_sig_ppm
            );
        }
        return packed_chunks_to_dict(chunks, n_threads);
    });

    m.def("predict_dia_rt", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> irt,
        py::array_t<double, py::array::c_style | py::array::forcecast> xk,
        py::array_t<double, py::array::c_style | py::array::forcecast> yk,
        py::object feats_obj, py::object mu_obj, py::object inv_sd_obj, py::object beta_obj,
        double bias, double rt_min, double rt_max, int n_threads
    ) {
        py::array_t<double, py::array::c_style | py::array::forcecast> fa, ma, isa, ba;
        const double* fp = nullptr; const double* mp = nullptr; const double* isp = nullptr; const double* bp = nullptr;
        int64_t df = 0;
        if (!feats_obj.is_none() && !beta_obj.is_none() && !mu_obj.is_none() && !inv_sd_obj.is_none()) {
            fa = feats_obj.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
            ma = mu_obj.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
            isa = inv_sd_obj.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
            ba = beta_obj.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
            if (fa.ndim() == 2 && fa.shape(1) == ba.size()) {
                fp = fa.data(); mp = ma.data(); isp = isa.data(); bp = ba.data(); df = static_cast<int64_t>(fa.shape(1));
            }
        }
        std::vector<double> out;
        {
            py::gil_scoped_release rel;
            out = predict_dia_rt_cpp(
                irt.data(), static_cast<int64_t>(irt.size()),
                xk.data(), yk.data(), static_cast<int64_t>(xk.size()),
                fp, df, mp, isp, bp, bias, rt_min, rt_max, n_threads
            );
        }
        return vec_to_np(out);
    });


    m.def("fit_hgb_indexed_cpp", [](
        py::array_t<float, py::array::c_style | py::array::forcecast> X_base,
        py::array_t<float, py::array::c_style | py::array::forcecast> X_dyn,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> fit_idx,
        py::array_t<float, py::array::c_style | py::array::forcecast> y_fit,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> col_map,
        int max_iter, double lr, double l2_reg,
        int max_depth, int max_leaf_nodes, int min_samples_leaf,
        uint64_t seed, int n_threads
    ) {
        const auto mv = validate_hgb_matrices(X_base, X_dyn, "fit_hgb_indexed_cpp");
        validate_hgb_row_idx(fit_idx, mv.n_rows, true, "fit_idx", "fit_hgb_indexed_cpp");
        validate_hgb_1d_len(y_fit, static_cast<int64_t>(fit_idx.size()), "y_fit", "fit_hgb_indexed_cpp");
        if (col_map.ndim() != 1 || col_map.size() > std::numeric_limits<int32_t>::max())
            throw std::invalid_argument("fit_hgb_indexed_cpp: col_map must be 1D");
        HgbModel mdl;
        {
            py::gil_scoped_release rel;
            mdl = fit_hgb_indexed_cpp(
                mv.xb, mv.d_b, mv.xd, mv.d_d,
                fit_idx.data(), y_fit.data(), static_cast<int32_t>(fit_idx.size()),
                col_map.data(), static_cast<int32_t>(col_map.size()),
                max_iter, lr, l2_reg, max_depth, max_leaf_nodes, min_samples_leaf, seed, n_threads
            );
        }
        return py::make_tuple(
            vec_to_np(mdl.tree_off), vec_to_np(mdl.feat_idx), vec_to_np(mdl.thresh),
            vec_to_np(mdl.value), vec_to_np(mdl.left), vec_to_np(mdl.right),
            vec_to_np(mdl.is_leaf), vec_to_np(mdl.miss_left), mdl.baseline
        );
    });

    m.def("fit_hgb_early_stop_indexed_cpp", [](
        py::array_t<float, py::array::c_style | py::array::forcecast> X_base,
        py::array_t<float, py::array::c_style | py::array::forcecast> X_dyn,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> it_idx,
        py::array_t<float, py::array::c_style | py::array::forcecast> y_it,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> iv_idx,
        py::array_t<float, py::array::c_style | py::array::forcecast> y_iv,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> col_map,
        int step, int cap, double lr, double l2_reg,
        int max_depth, int max_leaf_nodes, int min_samples_leaf,
        uint64_t seed, int n_threads
    ) {
        const auto mv = validate_hgb_matrices(X_base, X_dyn, "fit_hgb_early_stop_indexed_cpp");
        validate_hgb_row_idx(it_idx, mv.n_rows, true, "it_idx", "fit_hgb_early_stop_indexed_cpp");
        validate_hgb_1d_len(y_it, static_cast<int64_t>(it_idx.size()), "y_it", "fit_hgb_early_stop_indexed_cpp");
        validate_hgb_row_idx(iv_idx, mv.n_rows, true, "iv_idx", "fit_hgb_early_stop_indexed_cpp");
        validate_hgb_1d_len(y_iv, static_cast<int64_t>(iv_idx.size()), "y_iv", "fit_hgb_early_stop_indexed_cpp");
        if (col_map.ndim() != 1 || col_map.size() > std::numeric_limits<int32_t>::max())
            throw std::invalid_argument("fit_hgb_early_stop_indexed_cpp: col_map must be 1D");
        int32_t best_it = step;
        {
            py::gil_scoped_release rel;
            best_it = fit_hgb_early_stop_indexed_cpp(
                mv.xb, mv.d_b, mv.xd, mv.d_d,
                it_idx.data(), y_it.data(), static_cast<int32_t>(it_idx.size()),
                iv_idx.data(), y_iv.data(), static_cast<int32_t>(iv_idx.size()),
                col_map.data(), static_cast<int32_t>(col_map.size()),
                step, cap, lr, l2_reg, max_depth, max_leaf_nodes, min_samples_leaf, seed, n_threads
            );
        }
        return best_it;
    });

    m.def("score_hgb_trees_indexed", [](
        py::array_t<float, py::array::c_style | py::array::forcecast> X_base,
        py::array_t<float, py::array::c_style | py::array::forcecast> X_dyn,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> idx,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> tree_off,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> feat_idx,
        py::array_t<double, py::array::c_style | py::array::forcecast> thresh,
        py::array_t<double, py::array::c_style | py::array::forcecast> value,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> left,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> right,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> is_leaf,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> miss_left,
        double baseline, int n_threads
    ) {
        const auto mv = validate_hgb_matrices(X_base, X_dyn, "score_hgb_trees_indexed");
        validate_hgb_row_idx(idx, mv.n_rows, false, "idx", "score_hgb_trees_indexed");
        validate_hgb_trees(tree_off, feat_idx, thresh, value, left, right, is_leaf, miss_left, mv.d_b + mv.d_d, "score_hgb_trees_indexed");
        int64_t n_trees = static_cast<int64_t>(tree_off.size()) - 1;
        std::vector<double> out;
        {
            py::gil_scoped_release rel;
            out = score_hgb_trees_indexed(
                mv.xb, mv.d_b, mv.xd, mv.d_d, idx.data(), static_cast<int64_t>(idx.size()),
                tree_off.data(), n_trees, feat_idx.data(), thresh.data(), value.data(),
                left.data(), right.data(), is_leaf.data(), miss_left.data(), baseline, n_threads
            );
        }
        return vec_to_np(out);
    });

    m.def("best_peak_contiguous", [](
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> indices,
        py::array_t<double, py::array::c_style | py::array::forcecast> scores,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> peak_rank,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> entity_key
    ) {
        std::vector<int32_t> out;
        {
            py::gil_scoped_release rel;
            out = best_peak_contiguous_cpp(
                indices.data(), static_cast<int64_t>(indices.size()),
                scores.data(), peak_rank.data(), entity_key.data()
            );
        }
        return vec_to_np(out);
    });

    m.def("multi_knockoff_paired_dense", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> scores,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> is_target,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> pair_id,
        int64_t n_pairs_u, int m_dec
    ) {
        std::pair<std::vector<double>, std::vector<uint8_t>> res;
        {
            py::gil_scoped_release rel;
            res = multi_knockoff_paired_dense_cpp(
                scores.data(), is_target.data(), pair_id.data(),
                static_cast<int64_t>(scores.size()), n_pairs_u, m_dec
            );
        }
        py::array_t<bool> win(static_cast<py::ssize_t>(res.second.size()));
        if (!res.second.empty()) std::memcpy(win.mutable_data(), res.second.data(), res.second.size());
        return py::make_tuple(vec_to_np(res.first), win);
    });

    m.def("collapse_and_mk_q_dense", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> scores,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> is_target,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> pair_id,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> entity_key,
        int64_t n_entities, int64_t n_pairs_u, int m_dec
    ) {
        std::pair<std::vector<double>, std::vector<uint8_t>> res;
        {
            py::gil_scoped_release rel;
            res = collapse_and_mk_q_dense_cpp(
                scores.data(), is_target.data(), pair_id.data(), entity_key.data(),
                static_cast<int64_t>(scores.size()), n_entities, n_pairs_u, m_dec
            );
        }
        py::array_t<bool> bm(static_cast<py::ssize_t>(res.second.size()));
        if (!res.second.empty()) std::memcpy(bm.mutable_data(), res.second.data(), res.second.size());
        return py::make_tuple(vec_to_np(res.first), bm);
    });

    m.def("fill_dia_dyn_1run", [](
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> idx,
        py::array_t<double, py::array::c_style | py::array::forcecast> rt_apex,
        py::array_t<double, py::array::c_style | py::array::forcecast> fwhm_scans,
        py::array_t<int64_t, py::array::c_style | py::array::forcecast> rt_idx_src,
        py::array_t<double, py::array::c_style | py::array::forcecast> pred_by_key,
        double sigma_rt, bool rt_valid, double inv_fwhm_med,
        py::array_t<float, py::array::c_style> X_dyn,
        py::object rt_z_out_obj, int n_threads
    ) {
        int64_t d_dyn = (X_dyn.ndim() == 2) ? static_cast<int64_t>(X_dyn.shape(1)) : 0;
        double* rzp = nullptr;
        py::array_t<double, py::array::c_style> rza;
        if (!rt_z_out_obj.is_none()) {
            rza = rt_z_out_obj.cast<py::array_t<double, py::array::c_style>>();
            rzp = rza.mutable_data();
        }
        float* xdp = X_dyn.mutable_data();
        py::gil_scoped_release rel;
        fill_dia_dyn_1run_cpp(
            idx.data(), static_cast<int64_t>(idx.size()),
            rt_apex.data(), fwhm_scans.data(), rt_idx_src.data(),
            rt_valid ? pred_by_key.data() : nullptr,
            sigma_rt, rt_valid, inv_fwhm_med, xdp, d_dyn, rzp, n_threads
        );
    });


    m.def("build_dia_il_prot_csr", [](
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> uniq_pids,
        py::array_t<int32_t, py::array::c_style | py::array::forcecast> t_lib_idx,
        const py::list& pair_seqs,
        const py::list& prot_lib
    ) {
        const int64_t n_up = static_cast<int64_t>(uniq_pids.size());
        const int32_t* up = uniq_pids.data();
        const int32_t* tli = t_lib_idx.data();
        PyObject* ps_ptr = pair_seqs.ptr();
        PyObject* pl_ptr = prot_lib.ptr();
        // Copy only strings referenced by uniq_pids into compact flat vectors
        std::vector<std::string> sub_seq(static_cast<size_t>(n_up));
        std::vector<std::string> sub_prot(static_cast<size_t>(n_up));
        std::vector<int32_t> ident(static_cast<size_t>(n_up));
        for (int64_t ui = 0; ui < n_up; ++ui) {
            int32_t pv = up[ui];
            int32_t ti = tli[pv];
            Py_ssize_t l1 = 0, l2 = 0;
            const char* s1 = PyUnicode_AsUTF8AndSize(PyList_GET_ITEM(ps_ptr, pv), &l1);
            const char* s2 = PyUnicode_AsUTF8AndSize(PyList_GET_ITEM(pl_ptr, ti), &l2);
            sub_seq[static_cast<size_t>(ui)].assign(s1 ? s1 : "", s1 ? static_cast<size_t>(l1) : 0);
            sub_prot[static_cast<size_t>(ui)].assign(s2 ? s2 : "", s2 ? static_cast<size_t>(l2) : 0);
            ident[static_cast<size_t>(ui)] = static_cast<int32_t>(ui);
        }
        DiaIlProtCsr csr;
        {
            py::gil_scoped_release rel;
            csr = build_dia_il_prot_csr_cpp(ident.data(), n_up, ident.data(), sub_seq, sub_prot);
        }
        return py::make_tuple(vec_to_np(csr.uniq_il_for_pid), csr.all_prots, vec_to_np(csr.off_p), vec_to_np(csr.ids_p));
    });

    m.def("interference_weighted_precursor_quant_batch", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> F_batch,
        int n_threads
    ) {
        if (F_batch.ndim() != 3) throw std::runtime_error("F_batch must be 3D (n_prec, n_runs, n_frags)");
        int64_t npq = static_cast<int64_t>(F_batch.shape(0));
        int64_t nr = static_cast<int64_t>(F_batch.shape(1));
        int64_t nf = static_cast<int64_t>(F_batch.shape(2));
        std::vector<double> flat;
        {
            py::gil_scoped_release rel;
            flat = interference_weighted_precursor_quant_batch_cpp(F_batch.data(), npq, nr, nf, n_threads);
        }
        py::array_t<double> arr({static_cast<py::ssize_t>(npq), static_cast<py::ssize_t>(nr)});
        if (!flat.empty()) std::memcpy(arr.mutable_data(), flat.data(), flat.size() * sizeof(double));
        return arr;
    }, py::arg("F_batch"), py::arg("n_threads") = 0);

    m.def("nnls", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> A,
        py::array_t<double, py::array::c_style | py::array::forcecast> b
    ) {
        if (A.ndim() != 2 || b.ndim() != 1) throw std::runtime_error("A must be 2D and b 1D");
        int m_rows = static_cast<int>(A.shape(0));
        int n_cols = static_cast<int>(A.shape(1));
        if (b.shape(0) != m_rows) throw std::runtime_error("A/b row count mismatch");
        std::vector<double> x;
        bool conv = false;
        int n_iter = 0;
        nnls_lawson_hanson(A.data(), m_rows, n_cols, b.data(), x, conv, n_iter);
        return py::make_tuple(vec_to_np(x), conv, n_iter);
    });
}
