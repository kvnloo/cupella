#pragma once
// Analytical, singly charged HCD fragments for a digest without variable modifications.
// Each charge of a target and all its mass-matched decoys use the same ion identities.
#include "chemistry.hpp"
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace cupella::analytical {

struct Ion {
    int number = 0;
    bool y = false;
    double intensity = 0;

    double mz(std::string_view seq) const {
        const auto& aa = aa_mass_table();
        // Sum each ion in sequence order. Suffix subtraction would round differently.
        const auto residues = y ? seq.substr(seq.size() - number) : seq.substr(0, number);
        double mass = 0;
        for (unsigned char c : residues) mass += aa[c];
        if (y) mass += MASS_H2O;
        return mass + MASS_PROTON;
    }
};

struct Pattern {
    std::array<Ion, 8> ions{};
    size_t count = 0;

    explicit Pattern(std::string_view seq) {
        auto add = [&](Ion ion) {
            const double mz = ion.mz(seq);
            if (mz < 200.0 || mz > 1800.0) return;
            // Keep the strongest eight in descending order; ties retain generation order.
            size_t at = count;
            while (at && ions[at - 1].intensity < ion.intensity) {
                if (at < ions.size()) ions[at] = ions[at - 1];
                --at;
            }
            if (at < ions.size()) ions[at] = ion;
            if (count < ions.size()) ++count;
        };
        const int length = static_cast<int>(seq.size());
        for (int n = 3; n < std::min(length, 9); ++n) {
            double w = 1.0 - 0.08 * std::abs(n - 5);
            if (seq[length - n] == 'P') w *= 1.6;
            add({n, true, w});
        }
        for (int n = 2; n < std::min(length - 1, 5); ++n) add({n, false, 0.55 - 0.06 * n});
    }
};

struct Group {
    int32_t family;
    int32_t z;
    double mz;
    int64_t first_fragment;
};

struct Plan {
    std::vector<Group> groups;
    int64_t n_frag = 0;
};

inline Plan plan(const DigestDB& db, double lo, double hi, const std::vector<int32_t>& charges, std::optional<int64_t> limit) {
    // The database is in mass order, but the output contract is (pair, input charge, rank).
    // Unmodified forms of a family are consecutive in the sequence arena, starting at its target.
    std::vector<size_t> targets(db.n_pairs, db.forms.size());
    for (size_t form_i = 0; form_i < db.forms.size(); ++form_i) {
        const Peptidoform p = db.peptidoform(form_i);
        if (p.n_mods) throw std::invalid_argument("analytical library requires an unmodified digest");
        if (!p.decoy_rank) targets[p.pair_id] = form_i;
    }
    const int64_t ranks = static_cast<int64_t>(db.n_decoys_per_target) + 1;
    Plan out;
    for (const auto i : targets) {
        if (i == db.forms.size()) continue;  // no forms in the digest's mass range
        const auto t = db.peptidoform(i);
        const Pattern pattern(db.seq_view(t.seq_idx));
        for (const int32_t z : charges) {
            if (z == 0) throw std::domain_error("float division by zero");
            const double mz = (t.neutral_mass + z * MASS_PROTON) / z;
            if (mz < lo || mz > hi || pattern.count < 4) continue;
            if (out.groups.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max()) / ranks)
                throw std::overflow_error("analytical library exceeds int32 precursor indexing");
            out.groups.push_back({t.pair_id, z, mz, out.n_frag});
            out.n_frag += static_cast<int64_t>(pattern.count) * ranks;
            if (limit && static_cast<int64_t>(out.groups.size()) >= *limit) return out;
        }
        if (limit && *limit <= 0) break;
    }
    return out;
}

inline void fill(const DigestDB& db, const Plan& plan, double* mz, int32_t* charge, double* irt,
                 int32_t* pair, int32_t* rank, int64_t* offsets, double* frag_mz, float* frag_int) {
    const int32_t ranks = db.n_decoys_per_target + 1;
    const auto groups = static_cast<int32_t>(plan.groups.size());
    offsets[groups * ranks] = plan.n_frag;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int32_t i = 0; i < groups; ++i) {
        const auto& g = plan.groups[i];
        const int32_t seq_id = g.family * ranks;
        const auto target = db.seq_view(seq_id);
        const Pattern pattern(target);
        const double time = analytical_irt(target);
        for (int32_t j = 0; j < ranks; ++j) {
            const int32_t row = i * ranks + j;
            mz[row] = g.mz;
            charge[row] = g.z;
            irt[row] = time;
            pair[row] = i;
            rank[row] = j;
            const auto seq = db.seq_view(seq_id + j);
            int64_t f = g.first_fragment + j * static_cast<int64_t>(pattern.count);
            offsets[row] = f;
            for (size_t k = 0; k < pattern.count; ++k, ++f) {
                frag_mz[f] = pattern.ions[k].mz(seq);
                frag_int[f] = static_cast<float>(pattern.ions[k].intensity);
            }
        }
    }
}

} // namespace cupella::analytical
