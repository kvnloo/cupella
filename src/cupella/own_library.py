"""A spectral library that a DIA run makes for itself.

1. A DIA spectrum is a fragment spectrum with a wide isolation window. Every isotope envelope that the survey scan shows
   inside the window is therefore searched against the whole spectrum, with the scores and the error control of DDA.
2. The peptides found at 1% error train two models of this run: retention time and fragment spectrum. Both are
   cross-fitted by peptide family, so what they say about a peptide never rests on that peptide.
3. Every target and paired decoy enters the library with its own predicted retention time and its twelve strongest
   predicted fragment ions, plus the direct-search evidence won near its apex.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from . import _cupella_ext as ext
from .calibration import MassCalibration, OofRtModel, calibrate_dda_mass, estimate_precursor_tolerance, fit_error_core
from .fdr import assign_group_folds, sequence_cv_group_ids
from .library import MASS_PROTON, SpectralLibrary
from .mixture import model_folds

N_IONS = 12                     # per library entry (matches 12-ion DIA SIMD layout)
_MIN_LIBRARY_IONS = 4           # minimum in-range predicted ions required for every member of a target-decoy group
_CALIBRATION_SPECTRA = 1_000    # evenly spaced MS2 spectra sampled for initial mass calibration
_BLOCK = 65_536                 # rows per retention-time prediction block; limits temporary memory


def no_matches() -> Any:
    return ext.MatchTable([], [], [], np.zeros((0, 2), dtype=np.int16), np.zeros((0, 2)))


def unmodified(sequences: list[str], charge: np.ndarray, spectrum: np.ndarray | None = None) -> Any:
    n = len(sequences)
    return ext.MatchTable((np.zeros(n, dtype=np.int32) if spectrum is None else spectrum).tolist(), sequences, charge.tolist(), np.full((n, 2), -1, dtype=np.int16), np.zeros((n, 2)))


def mixture_calibration(
    run: Any, db: Any, masses: Any, mod_masses: np.ndarray, hits: dict[str, Any], cal: MassCalibration, wide_precursor: float, wide_ppm: float, wide_da: float,
) -> MassCalibration:
    """Mass errors of the confident matches of a wide search, true errors separated from chance matches.

    Every b and y ion of a confident match picks the strongest peak inside the wide window; many of these peaks are there
    by chance. `fit_error_core` splits the errors into a normal core and a uniform background."""
    target, score = hits["decoy_rank"] == 0, hits["comb_score"]
    if cal.n_anchors < 15 or int((~target).sum()) < 10:
        return cal
    best = hits["rank"] == 0
    dec_scores = score[best & ~target]
    if dec_scores.size == 0:
        return cal
    anchor = best & target & (score >= np.percentile(dec_scores, 99.0))
    own = anchor & (hits["isotope_err"] == 0)
    if int(own.sum()) >= 20:
        shift, sigma, _ = fit_error_core(hits["pre_ppm"][own], wide_precursor)
        sig_use = max(0.5, sigma)
        tol_use = estimate_precursor_tolerance(hits, shift, sig_use, wide_precursor)
        cal = dataclasses.replace(cal, pre_shift_ppm=shift, pre_sigma_ppm=sig_use, pre_tol_ppm=tol_use)
    code = np.column_stack([hits["mod_type0"], hits["mod_type1"]])[anchor].astype(np.int64)
    pos = np.where(code > 0, np.column_stack([hits["mod_pos0"], hits["mod_pos1"]])[anchor].astype(np.int64), -1)
    anch_seqs = [hits["_hit_seq"][i] for i in np.flatnonzero(anchor).tolist()] if "_hit_seq" in hits else db.get_sequences(hits["seq_idx"][anchor].tolist())
    table = ext.MatchTable(hits["spec_idx"][anchor].tolist(), anch_seqs, hits["charge"][anchor].tolist(), pos.astype(np.int16), mod_masses[code])
    at, error = ext.fragment_mass_errors(run, table, masses, wide_ppm, wide_da)
    if wide_ppm > 0.0:
        shift, sigma, _ = fit_error_core(1e6 * error / at, wide_ppm)
        return dataclasses.replace(cal, frag_shift_ppm=shift, frag_sigma_ppm=max(1.0, sigma), frag_tol_ppm=float(np.clip(4.5 * sigma, 10.0, 45.0)))
    shift, sigma, _ = fit_error_core(error, wide_da)
    return dataclasses.replace(cal, frag_shift_da=shift, frag_sigma_da=max(0.08, sigma), frag_tol_da=float(np.clip(3.5 * sigma, 0.30, 0.65)))


def calibrate_direct(run: Any, database: Any, high_resolution: bool, spacing: float, fragment_spectra: np.ndarray, n_threads: int) -> MassCalibration:
    """Mass errors from a wide search of the isotope envelopes in evenly spaced fragment spectra."""
    db0 = database.open_shard(0)
    wide_precursor, wide_ppm, wide_da = 20.0, (40.0 if high_resolution else 0.0), (0.002 if high_resolution else 0.55)
    tol = ext.FragmentTolerance(wide_ppm, wide_da, 0.0, 0.0)
    spec, charge, mz = ext.unmix_spectra(run, no_matches(), database.residue_masses, tol, 0.0, wide_precursor, database.phospho, n_threads).queries()
    pick = np.isin(spec, fragment_spectra[np.unique(np.linspace(0, fragment_spectra.size - 1, _CALIBRATION_SPECTRA).astype(np.int64))])
    queries = ext.Unmixed(run, spec[pick].tolist(), charge[pick].tolist(), mz[pick].tolist())
    settings = ext.SearchSettings(wide_precursor, 0.0, wide_ppm, wide_da, 0.0, 0.0, -1, 2, 2, 4, database.phospho)
    hits = database._on_every_part(
        lambda db: ext.full_search(run, db, settings, queries, ext.rough_search(run, db, settings, queries, n_threads), 0, len(queries), 1, n_threads)
    )
    cal = calibrate_dda_mass(hits, high_resolution, spacing, wide_precursor=wide_precursor)
    return mixture_calibration(run, db0, database.residue_masses, database.mod_masses, hits, cal, wide_precursor, wide_ppm, wide_da)


def elution_width(profile: np.ndarray) -> float:
    """Standard deviation, in spectra, of the mean elution peak in `profile` (peptides x neighbouring spectra)."""
    mean = np.median(profile, axis=0)
    mean = np.maximum(0.0, mean - np.min(mean))
    if not mean.max() > 0.0:
        return 1.0
    t, top = np.arange(mean.size), int(np.argmax(mean))
    half = 0.5 * mean[top]
    left = np.flatnonzero(mean[:top] < half)
    right = np.flatnonzero(mean[top:] < half)
    a = float(np.interp(half, [mean[left[-1]], mean[left[-1] + 1]], [t[left[-1]], t[left[-1] + 1]])) if left.size else 0.0
    b = float(np.interp(-half, [-mean[top + right[0] - 1], -mean[top + right[0]]], [t[top + right[0] - 1], t[top + right[0]]])) if right.size else float(mean.size - 1)
    return max(0.6, (b - a) / 2.3548)


def mod_signature(kind: np.ndarray) -> np.ndarray:
    """Order-independent 16-bit signature of up to two modification type codes per peptidoform (0 means unmodified)."""
    k0 = np.minimum(kind[:, 0], kind[:, 1]).astype(np.int64)
    k1 = np.maximum(kind[:, 0], kind[:, 1]).astype(np.int64)
    return (k0 << 8) | k1


def form_signatures(pair: np.ndarray, kind: np.ndarray) -> np.ndarray:
    """Unique 64-bit key per (pair_id, modification composition)."""
    return (pair.astype(np.int64) << 16) | mod_signature(kind)


def _format_mod_seq(seq: str, pos_row: np.ndarray, kind_row: np.ndarray, mod_masses: np.ndarray) -> str:
    s = seq
    for p, k in sorted(((int(x), int(c)) for x, c in zip(pos_row, kind_row) if c > 0 and x >= 0), reverse=True):
        tag = "(UniMod:35)" if k == 1 else "(UniMod:21)" if k in (2, 3) else f"({float(mod_masses[k]):+.6f})"
        s = s[:p + 1] + tag + s[p + 1:]
    return s


def complete_groups(db: Any, m: int, wanted: np.ndarray | None = None) -> np.ndarray:
    """Peptidoforms of the database as groups x (target, decoys).

    A target and its decoys have the same residues, hence equally many forms for every modification composition; the
    k-th form of the target goes with the k-th form of every decoy. `wanted` restricts the groups to `form_signatures`."""
    _, pair, rank, _, _, _ = db.peptidoform_summary()
    pos, kind = db.peptidoform_modifications()
    key = form_signatures(pair, kind)
    rows = np.arange(pair.size) if wanted is None else np.flatnonzero(np.isin(key, wanted))
    rows = rows[np.lexsort((pos[rows, 1], pos[rows, 0], rank[rows], key[rows]))]
    if rows.size == 0:
        return np.zeros((0, m + 1), dtype=np.int64)
    member = key[rows] * (m + 1) + rank[rows]
    first = np.flatnonzero(np.concatenate(([True], member[1:] != member[:-1])))
    size = np.diff(np.concatenate((first, [rows.size])))
    block = np.flatnonzero(np.concatenate(([True], key[rows[first[1:]]] != key[rows[first[:-1]]])))
    n_members = np.diff(np.concatenate((block, [first.size])))
    block = block[n_members == m + 1]
    sizes = size[block[:, None] + np.arange(m + 1)]
    block = block[(sizes == sizes[:, :1]).all(axis=1)]
    forms = size[block]
    of = np.repeat(np.arange(block.size), forms)
    k = np.arange(of.size) - np.repeat(np.concatenate(([0], np.cumsum(forms)))[:-1], forms)
    return rows[first[block[of][:, None] + np.arange(m + 1)] + k[:, None]]


def peptidoform_strata(semi: np.ndarray, kind: np.ndarray) -> np.ndarray:
    """Pair-symmetric structural stratum `(semi << 24) | var_mod_bitmask` (`Phospho` 2 and `pAla` 3 share bit 1)."""
    s32 = semi.astype(np.int32)
    eff = np.where(kind == 3, 2, kind).astype(np.int32)
    b0 = np.where(eff[:, 0] > 0, np.left_shift(1, np.minimum(eff[:, 0] - 1, 22)), 0)
    b1 = np.where(eff[:, 1] > 0, np.left_shift(1, np.minimum(eff[:, 1] - 1, 22)), 0)
    return ((s32 << 24) | b0 | b1).astype(np.int32)


def form_keys(pair: np.ndarray, rank: np.ndarray, pos: np.ndarray, kind: np.ndarray, charge: np.ndarray, size: int) -> np.ndarray:
    """One integer per (member of a pair, modifications, charge). `pos` and `kind` are rows x 2; kind 0: none."""
    z64 = charge.astype(np.int64)
    if z64.size and bool(np.any((z64 < 0) | (z64 >= 8))):
        raise ValueError("form_keys: charge must lie in [0, 7]")
    key = pair.astype(np.int64) * size + rank.astype(np.int64)
    if key.size and bool(np.any((key < 0) | (key >= (1 << 30)))):
        raise ValueError("form_keys: pair * size + rank exceeds 30-bit capacity")
    for k in (0, 1):
        used = kind[:, k] > 0
        key = (key << 15) | np.where(used, (pos[:, k].astype(np.int64) + 1) << 8 | kind[:, k].astype(np.int64), 0)
    return (key << 3) | z64


class DirectEvidence:
    """Envelopes that library entries won in the direct search, sorted by entry and time.

    `columns` gives four direct-search measures for candidate peaks of entries (best score won near the apex,
    log(1 + number won there), best score won elsewhere, and best score that any form or charge of the same sequence
    won near the apex) plus any pair-symmetric form indicators (`form_meta`)."""

    TICKS = 10_000.0                # per minute
    _MAX_TICK = (1 << 26) - 1

    def __init__(
        self, keys: np.ndarray, member: np.ndarray, won_key: np.ndarray, won_member: np.ndarray,
        minute: np.ndarray, score: np.ndarray, form_meta: np.ndarray | None = None,
    ) -> None:
        self.form_meta = form_meta
        self.nothing = float(score.min()) if score.size else 0.0
        order = np.argsort(keys, kind="stable")
        at = np.minimum(np.searchsorted(keys[order], won_key), max(0, keys.size - 1))
        entry = order[at] if keys.size else np.zeros(won_key.size, dtype=np.int64)
        known = keys[entry] == won_key if keys.size else np.zeros(won_key.size, dtype=bool)
        self.entry = self._sorted(entry[known], minute[known], score[known])
        # Share Stage-1 wins across charge states of the exact same peptidoform (keys >> 3),
        # never leaking an unmodified peptide's Stage-1 score onto a differently modified form.
        fnz = keys.astype(np.int64) >> 3
        u_fnz, fnz_inv = np.unique(fnz, return_inverse=True)
        w_fnz = won_key.astype(np.int64) >> 3
        at_f = np.minimum(np.searchsorted(u_fnz, w_fnz), max(0, u_fnz.size - 1))
        known_f = (u_fnz[at_f] == w_fnz) if u_fnz.size else np.zeros(w_fnz.size, dtype=bool)
        self.member_of = fnz_inv.astype(np.int64)
        self.member = self._sorted(at_f[known_f].astype(np.int64), minute[known_f], score[known_f])

    def _ticks(self, minute: np.ndarray) -> np.ndarray:
        return np.clip(np.rint(np.nan_to_num(minute, nan=0.0) * self.TICKS).astype(np.int64), 0, self._MAX_TICK)

    def _sorted(self, owner: np.ndarray, minute: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        code = (owner.astype(np.int64) << 26) | self._ticks(minute)
        order = np.argsort(code, kind="stable")
        return code[order], score[order].astype(np.float32)

    def _near(self, table: tuple[np.ndarray, np.ndarray], owner: np.ndarray, minute: np.ndarray, width: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        code, score = table
        base = owner.astype(np.int64) << 26
        lo = np.searchsorted(code, base | self._ticks(minute - width), side="left")
        hi = np.searchsorted(code, base | self._ticks(minute + width), side="right")
        best = np.full(owner.size, self.nothing, dtype=np.float32)
        rows = np.flatnonzero(hi > lo)
        if rows.size:
            n = (hi - lo)[rows]
            start = np.cumsum(n) - n
            best[rows] = np.maximum.reduceat(score[np.repeat(lo[rows] - start, n) + np.arange(int(n.sum()))], start)
        return best, lo, hi

    def columns(self, entry: np.ndarray, minute: np.ndarray, width: np.ndarray) -> np.ndarray:
        out = np.empty((entry.size, 4), dtype=np.float32)
        out[:, 0], lo, hi = self._near(self.entry, entry, minute, width)
        out[:, 1] = np.log1p(hi - lo)
        code, score = self.entry
        a, b = np.searchsorted(code, entry.astype(np.int64) << 26, side="left"), np.searchsorted(code, (entry.astype(np.int64) + 1) << 26, side="left")
        away = np.full(entry.size, self.nothing, dtype=np.float32)
        for left, right in ((a, lo), (hi, b)):
            rows = np.flatnonzero(right > left)
            if rows.size:
                n = (right - left)[rows]
                start = np.cumsum(n) - n
                away[rows] = np.maximum(away[rows], np.maximum.reduceat(score[np.repeat(left[rows] - start, n) + np.arange(int(n.sum()))], start))
        out[:, 2] = away
        out[:, 3] = self._near(self.member, self.member_of[entry], minute, width)[0]
        if self.form_meta is not None:
            out = np.column_stack([out, self.form_meta[entry]])
        return out


def predicted_library(
    db: Any, groups: np.ndarray, charge_allowed: np.ndarray, models: Any, masses: Any, mod_masses: np.ndarray, retention: OofRtModel, precursor_range: tuple[float, float],
    fragment_range: tuple[float, float], n_threads: int, won: dict[Any, tuple[np.ndarray, ...]] | None = None,
    phos_codes: Any = (2, 3), global_pairs: np.ndarray | None = None,
) -> SpectralLibrary:
    """The given groups (target, decoys) of peptidoforms as the run would show them. `charge_allowed[i, z]`: group i enters
    with charge z, if that precursor lies inside the isolation windows."""
    size = groups.shape[1]
    seq_idx, _, _, peptide, mass, _ = db.peptidoform_summary()
    pos, kind = db.peptidoform_modifications()
    charges = np.arange(charge_allowed.shape[1])
    target_mz = (mass[groups[:, 0]][:, None] + charges * MASS_PROTON) / np.maximum(1, charges)
    row, z = np.nonzero(charge_allowed & (target_mz >= precursor_range[0]) & (target_mz <= precursor_range[1]))
    charge, mz, member = z.astype(np.int32), target_mz[row, z], groups[row]

    def forms(rows: np.ndarray, sequences: list[str], z_: np.ndarray) -> Any:
        return ext.MatchTable(np.zeros(rows.size, dtype=np.int32).tolist(), sequences, z_.tolist(), pos[rows].astype(np.int16), mod_masses[kind[rows].astype(np.int64)])

    target = member[:, 0]
    family = sequence_cv_group_ids(db.get_target_peps_il(peptide[target].tolist()))
    entry = member.ravel()
    all_seq = db.get_sequences(seq_idx[entry].tolist())
    all_charge = np.repeat(charge, size)
    share, codes = models.predict_strongest(forms(entry, all_seq, all_charge), np.repeat(model_folds(family), size), *fragment_range, N_IONS, n_threads)
    seen = codes > 0
    enough = (seen.sum(axis=1).reshape(-1, size) >= _MIN_LIBRARY_IONS).all(axis=1)
    if not enough.all():
        of_entry = np.repeat(enough, size)
        entry, all_charge, share, codes, seen = entry[of_entry], all_charge[of_entry], share[of_entry], codes[of_entry], seen[of_entry]
        all_seq = [s for s, k in zip(all_seq, of_entry.tolist()) if k]
        mz, target, family = mz[enough], target[enough], family[enough]
    n = target.size
    shares = share / np.maximum(1e-30, share.max(axis=1, keepdims=True)) if entry.size else share
    ion_mz = ext.ions_of_codes(forms(entry, all_seq, all_charge), masses, codes, n_threads)

    folds_e = np.repeat(assign_group_folds(family), size)
    times = np.zeros(entry.size, dtype=np.float64)
    ox_e = (kind[entry] == 1).sum(axis=1).astype(np.int32)
    ph_e = np.isin(kind[entry], phos_codes).sum(axis=1).astype(np.int32)
    sidx_e = seq_idx[entry]
    for a in range(0, entry.size, _BLOCK):
        part = slice(a, min(a + _BLOCK, entry.size))
        u_si, inv_si = np.unique(sidx_e[part], return_inverse=True)
        u_seqs = db.get_sequences(u_si.tolist())
        u_irts = np.asarray(ext.analytical_irts(u_seqs))
        idx_part = u_irts[inv_si]
        times[part] = retention.predict(
            ext.featurize_peptides_rt(u_seqs, n_threads), ext.terminal_hydrophobicity(u_seqs), inv_si, idx_part,
            ox_e[part], ph_e[part], all_charge[part], folds_e[part], n_threads, sequences=u_seqs,
        ) if retention.valid else idx_part

    offset, protein = db.pep_prot_csr()
    protein_names = db.protein_names
    label = {p: ";".join(protein_names[x] for x in protein[offset[p]:offset[p + 1]].tolist()) for p in np.unique(peptide[target]).tolist()}
    ranks = np.tile(np.arange(size, dtype=np.int32), n)
    named = list(all_seq)
    for i in np.flatnonzero((kind[entry] > 0).any(axis=1)).tolist():
        named[i] = _format_mod_seq(all_seq[i], pos[entry[i]], kind[entry[i]], mod_masses)
    t_semi_u8 = np.asarray(db.peptidoform_semi(), dtype=np.uint8)[target]
    t_strat = peptidoform_strata(t_semi_u8, kind[target])
    library = SpectralLibrary(
        n_prec=entry.size, n_decoys_per_target=size - 1, precursor_mz=np.repeat(mz, size), charge=all_charge, irt=times,
        pair_id=np.repeat(np.arange(n, dtype=np.int32), size), decoy_rank=ranks, pep_seq=all_seq,
        mod_seq=[s if k == 0 else f"DECOY_{k}_{s}" for s, k in zip(named, ranks.tolist())],
        proteins=[label[p] if k == 0 else f"DECOY_{k}|{label[p]}" for p, k in zip(np.repeat(peptide[target], size).tolist(), ranks.tolist())],
        frag_offsets=np.concatenate(([0], np.cumsum(seen.sum(axis=1)))).astype(np.int64), frag_mz=ion_mz[seen].astype(np.float64), frag_int=shares[seen].astype(np.float32),
        stratum=np.repeat(t_strat, size),
        frag_code=codes[seen].astype(np.int32),
    )
    if won is not None or global_pairs is not None:
        _, pair, rank, _, _, _ = db.peptidoform_summary()
        eff_pair = pair[entry] if global_pairs is None else global_pairs[pair[entry]]
        member_id = eff_pair.astype(np.int64) * size + rank[entry]
        keys = form_keys(eff_pair, rank[entry], pos[entry], kind[entry], all_charge, size)
        t_mc = np.asarray(db.peptidoform_missed(), dtype=np.float32)[target]
        t_nm = (kind[target] > 0).sum(axis=1).astype(np.float32)
        t_sm = t_semi_u8.astype(np.float32)
        form_meta = np.column_stack([np.repeat(t_mc, size), np.repeat(t_nm, size), np.repeat(t_sm, size)]).astype(np.float32)
        if won is not None:
            library.direct = {run: DirectEvidence(keys, member_id, *w, form_meta) for run, w in won.items()}
        if global_pairs is not None:
            library._shard_direct = (keys, member_id, form_meta)  # type: ignore[attr-defined]
    return library


def join_libraries(parts: list[SpectralLibrary], n_decoys: int, won: dict[Any, tuple[np.ndarray, ...]] | None = None) -> SpectralLibrary:
    """Concatenate per-shard SpectralLibrary chunks into one unified library."""
    parts = [p for p in parts if p.n_prec > 0]
    if not parts:
        return SpectralLibrary(0, n_decoys, np.zeros(0), np.zeros(0, np.int32), np.zeros(0), np.zeros(0, np.int32),
                               np.zeros(0, np.int32), [], [], [], np.zeros(1, np.int64), np.zeros(0), np.zeros(0, np.float32))
    pair_ids, foffs = [], [np.zeros(1, dtype=np.int64)]
    pair_base, frag_base = 0, 0
    for p in parts:
        pair_ids.append(p.pair_id + np.int32(pair_base))
        pair_base += int(p.pair_id.max()) + 1
        foffs.append(p.frag_offsets[1:] + frag_base)
        frag_base += int(p.frag_offsets[-1])
    lib = SpectralLibrary(
        n_prec=sum(p.n_prec for p in parts),
        n_decoys_per_target=n_decoys,
        precursor_mz=np.concatenate([p.precursor_mz for p in parts]),
        charge=np.concatenate([p.charge for p in parts]),
        irt=np.concatenate([p.irt for p in parts]),
        pair_id=np.concatenate(pair_ids),
        decoy_rank=np.concatenate([p.decoy_rank for p in parts]),
        pep_seq=[s for p in parts for s in p.pep_seq],
        mod_seq=[s for p in parts for s in p.mod_seq],
        proteins=[s for p in parts for s in p.proteins],
        frag_offsets=np.concatenate(foffs),
        frag_mz=np.concatenate([p.frag_mz for p in parts]),
        frag_int=np.concatenate([p.frag_int for p in parts]),
        stratum=np.concatenate([p.stratum for p in parts]) if all(p.stratum is not None for p in parts) else None,
        frag_code=np.concatenate([p.frag_code for p in parts]) if all(p.frag_code is not None for p in parts) else None,
    )
    if won is not None:
        sd = [getattr(p, "_shard_direct") for p in parts]
        all_keys = np.concatenate([x[0] for x in sd])
        all_mem = np.concatenate([x[1] for x in sd])
        all_fm = np.concatenate([x[2] for x in sd])
        lib.direct = {run: DirectEvidence(all_keys, all_mem, *w, all_fm) for run, w in won.items()}
    return lib
