"""Plain executable float64 twin reference for CUPELLA core equations.

Intentionally slow, loop-oriented, and free of acceleration indexes or C++ bindings so
differential tests can verify fast kernels directly against the mathematical spec.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Sequence

import numpy as np

MASS_PROTON = 1.007276466621
MASS_H2O = 18.01056468403
MASS_C13_DIFF = 1.00335483507
MASS_CARBAM = 57.02146372057
MASS_PHOSPHO = 79.96633089
MASS_H3PO4 = 97.97689557

AA = {
    "G": 57.02146372057, "A": 71.03711378471, "S": 87.03202840427,
    "P": 97.05276384885, "V": 99.06841391299, "T": 101.04767846841,
    "C": 103.00918478471 + MASS_CARBAM, "I": 113.08406397713,
    "L": 113.08406397713, "N": 114.04292744114, "D": 115.02694302383,
    "Q": 128.05857750528, "K": 128.09496301400, "E": 129.04259308797,
    "M": 131.04048491299, "H": 137.05891185750, "F": 147.06841391299,
    "R": 156.10111102360, "Y": 163.06332853255, "W": 186.07931294986,
}


def ref_averagine3(neutral_mass: float) -> tuple[float, float, float]:
    units = max(0.0, neutral_mass) / 111.1254
    lam = units * (4.9384 * 0.010815 + 1.3577 * 0.00368 + 7.7583 * 0.000115 + 0.0417 * 0.0076)
    p0 = math.exp(-lam)
    p1 = p0 * lam
    p2 = p0 * (0.5 * lam * lam + units * (1.4773 * 0.00205 + 0.0417 * 0.0429))
    n = math.sqrt(p0 * p0 + p1 * p1 + p2 * p2)
    return (1.0, 0.0, 0.0) if n <= 0 else (p0 / n, p1 / n, p2 / n)


def _find_best(mz: Sequence[float], inten: Sequence[float], target: float, tol: float) -> int:
    best = -1
    bi = -1.0
    for i, (m, v) in enumerate(zip(mz, inten)):
        if target - tol <= m <= target + tol and v > bi:
            bi = float(v)
            best = i
    return best


def ref_score_psm(
    mz: Sequence[float],
    inten: Sequence[float],
    seq: str,
    charge: int,
    frag_tol_ppm: float = 20.0,
    frag_tol_da: float = 0.0015,
    frag_shift_ppm: float = 0.0,
    frag_shift_da: float = 0.0,
    mods: dict[int, float] | None = None,
) -> dict[str, float]:
    """Exact local-density Poisson log-likelihood and hyperscore (unindexed brute force)."""
    L = len(seq)
    bins = [0] * 40
    for m in mz:
        b = int(m / 100.0)
        if 0 <= b < 40:
            bins[b] += 1
    max_i = max(inten)
    tic = sum(inten)
    mz_lo, mz_hi = min(mz), max(mz)
    pref = []
    acc = 0.0
    for i, c in enumerate(seq):
        acc += AA[c] + (mods.get(i, 0.0) if mods else 0.0)
        pref.append(acc)
    tot = acc
    n_b = n_y = n_theo = 0
    matched_i = pll = 0.0

    def check(tmz: float, is_b: bool, count_run: bool) -> None:
        nonlocal n_b, n_y, n_theo, matched_i, pll
        if tmz < mz_lo - 1.0 or tmz > mz_hi + 1.0:
            return
        sh = tmz * (1.0 + frag_shift_ppm * 1e-6) + frag_shift_da
        tol = max(frag_tol_da, sh * frag_tol_ppm * 1e-6)
        b = max(0, min(39, int(sh / 100.0)))
        lam = 2.0 * tol * (bins[b] + 0.5) / 100.0
        p_hit = max(1e-9, min(0.999999, -math.expm1(-min(lam, 50.0))))
        n_theo += 1
        pk = _find_best(mz, inten, sh, tol)
        if pk >= 0:
            vi = float(inten[pk])
            pll += -math.log(p_hit) * (0.5 + 0.5 * math.sqrt(vi / max_i))
            matched_i += vi
            if count_run:
                if is_b:
                    n_b += 1
                else:
                    n_y += 1
        else:
            pll += 0.25 * math.log(1.0 - p_hit)

    max_fz = 2 if charge >= 3 else 1
    for fz in range(1, max_fz + 1):
        for k in range(1, L - 1):
            check((pref[k] + fz * MASS_PROTON) / fz, True, fz == 1)
        for k in range(1, L - 1):
            cut = L - 1 - k
            ym = (tot - pref[cut - 1]) + MASS_H2O
            check((ym + fz * MASS_PROTON) / fz, False, fz == 1)
    check(AA[seq[-1]] + (mods.get(L - 1, 0.0) if mods else 0.0) + MASS_H2O + MASS_PROTON, False, False)
    hs = 0.0
    if n_b + n_y > 0:
        hs = math.lgamma(n_b + 1.0) + math.lgamma(n_y + 1.0) + math.log(max(1e-12, (matched_i / max_i) * 100.0))
    return {"hyperscore": hs, "poisson_ll": pll, "n_b": float(n_b), "n_y": float(n_y), "matched_int_frac": min(1.0, matched_i / tic)}


def ref_multi_knockoff_q(scores: Sequence[float], is_target: Sequence[bool], pair_ids: Sequence[int], m: int) -> list[float]:
    """Reference Barber-Candes / Gimenez-Zou paired Multi-Knockoff+ q-values."""
    groups: dict[int, list[int]] = {}
    for i, pid in enumerate(pair_ids):
        groups.setdefault(int(pid), []).append(i)
    winners = []
    for pid, idxs in groups.items():
        ts = [i for i in idxs if is_target[i]]
        ds = [i for i in idxs if not is_target[i]]
        bt = max(ts, key=lambda i: scores[i]) if ts else None
        bd = max(ds, key=lambda i: scores[i]) if ds else None
        if bt is not None and bd is not None:
            if scores[bt] > scores[bd]:
                winners.append((bt, float(scores[bt]), True, pid))
            elif scores[bd] > scores[bt]:
                winners.append((bd, float(scores[bd]), False, pid))
        elif bt is not None:
            winners.append((bt, float(scores[bt]), True, pid))
        elif bd is not None:
            winners.append((bd, float(scores[bd]), False, pid))
    winners.sort(key=lambda x: (-x[1], 1 if x[2] else 0, x[3]))
    t_cum = d_cum = 0
    fdrs = []
    for _, _, ist, _ in winners:
        if ist:
            t_cum += 1
        else:
            d_cum += 1
        fdrs.append((1.0 + d_cum) / (m * t_cum) if t_cum >= 1 else 1.0)
    run_min = 1.0
    qs = [1.0] * len(scores)
    for (idx, _, _, _), fv in zip(reversed(winners), reversed(fdrs)):
        run_min = min(run_min, fv)
        qs[idx] = run_min
    return qs


def ref_nnls(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Reference NNLS via scipy.optimize.nnls."""
    from scipy.optimize import nnls
    x, _ = nnls(np.asarray(A, dtype=np.float64), np.asarray(b, dtype=np.float64))
    return x


def ref_entrapment_fdp(n_target: int, n_entrap: int, r_ratio: float) -> tuple[float, float]:
    """Wen et al. (Nature Methods 2025) combined and lower-bound entrapment FDP."""
    denom = max(1, n_target + n_entrap)
    comb = (n_entrap * (1.0 + 1.0 / r_ratio)) / denom
    low = n_entrap / denom
    return comb, low


def ref_bennett_chernoff(xcorr: float, var: float, peak_max: float = 1.0) -> float:
    """Exact Bennett-Chernoff tail log-surprise in nats: (var/M^2)*((1+u)*log(1+u)-u), u=x*M/var."""
    if xcorr <= 0.0 or var <= 1e-18 or peak_max <= 1e-18:
        return 0.0
    m2 = peak_max * peak_max
    u = xcorr * peak_max / var
    return (var / m2) * ((1.0 + u) * math.log1p(u) - u)


def ref_laplace_bayes_pg(bfs: Sequence[float], k_razor: int) -> float:
    """Exact Beta(1, 1) Laplace-Bayes marginal log-Bayes-factor via 8-pt Gauss-Legendre quadrature."""
    from scipy.special import roots_jacobi
    gl_x, gl_w = roots_jacobi(8, 0.0, 0.0)
    nodes = [0.5 * (1.0 + float(x)) for x in gl_x]
    ws = [float(w) for w in gl_w]
    sw = sum(ws)
    log_w = [math.log(w / sw) for w in ws]
    n_unobs = max(0, int(k_razor) - len(bfs))
    lls = []
    for lw, th in zip(log_w, nodes):
        acc = lw + n_unobs * math.log(1.0 - th)
        for bf in bfs:
            acc += math.log((1.0 - th) + th * float(bf))
        lls.append(acc)
    mx = max(lls)
    return mx + math.log(sum(math.exp(v - mx) for v in lls))
