#!/usr/bin/env python3
"""
Exact 1D Positive-Convolution Dickman-Poisson Sieve Evaluator for Song-Yue arXiv:2612.03693.

Implements:
  - Exact parser for all 1,452 dyadic coefficients (93_proof_c.tex) and G_h bands.
  - 4th-order Dickman recursion (60_proof.tex, Lemma fourth-order-dickman-cell-integration)
    with 5-point intra-cell Simpson quadrature for g(t), g(t)^2 * rho_D(t/c).
  - Positive-only exact convolutions (np.convolve + binary exponentiation), eliminating the
    float64 FFT noise floor across 10^20 cancellation.
  - Exact fractional-overlap interpolation for J_0, J_+, T_step, and inner signals f_j,
    plus right-edge tail kernel K_38 per 60_proof.tex (line 854).
  - Exact reverse-mode analytic gradient wrt all 1,452 energy-preconditioned variables.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

N_FINE = 393216
K_SHIFTS = 38
S_MAX = 1379373467.0 / 1312494500.0
RHO_STAR = 2624989.0 / 1e7
KAPPA_BAR = 46653544162031.0 / 5e17  # 9.3307088324062e-5
DELTA_FINE = 1379373467.0 / 1966080000000000.0
Y_MAX = 0.2758746934
V_DEL = 1.6238421666689e-5
H5_REF = 0.000166736357104  # Song-Yue case 5 excluded-root credit (94_proof_d.tex L3979)

X_RADII_26 = [
    0.253, 360868 * DELTA_FINE, 0.2534, 361508 * DELTA_FINE, 0.2539,
    362148 * DELTA_FINE, 0.2542, 362788 * DELTA_FINE, 363044 * DELTA_FINE, 0.255,
    363812 * DELTA_FINE, 364196 * DELTA_FINE, 364580 * DELTA_FINE, 0.256,
    365220 * DELTA_FINE, 365604 * DELTA_FINE, 365988 * DELTA_FINE, 0.257,
    366628 * DELTA_FINE, 367012 * DELTA_FINE, 367396 * DELTA_FINE, 0.258,
    368036 * DELTA_FINE, 368420 * DELTA_FINE, 368804 * DELTA_FINE, 0.259,
]

SIGNATURES: list[tuple[int, ...]] = [
    (), (2,), (3,), (4,), (2, 2), (5,), (2, 3), (6,), (2, 4), (3, 3),
    (2, 2, 2), (7,), (2, 5), (3, 4), (2, 2, 3), (8,), (2, 6), (3, 5),
    (4, 4), (2, 2, 4), (2, 3, 3), (2, 2, 2, 2),
]

KNOT_SPECS = [
    (3 / 20, 4), (1 / 4, 1), (7 / 20, 1), (9 / 20, 1), (11 / 20, 1), (13 / 20, 1),
    (3 / 4, 1), (33 / 40, 1), (7 / 8, 1), (37 / 40, 1),
    (324809441462533 / 344528493755500, 4), (49 / 50, 1),
    (16262888471886818524688913778251703267 / 16161921199408696007503616565983946000, 4),
    (S_MAX, 4),
]

KNOTS = np.array([val for val, mult in KNOT_SPECS for _ in range(mult)], dtype=np.float64)


def eval_bspline_basis(u: np.ndarray) -> np.ndarray:
    """Evaluate all 22 cubic B-splines B_{j,3}(u) -> shape (22, len(u))."""
    n_knots = len(KNOTS)
    B = np.zeros((n_knots - 1, len(u)), dtype=np.float64)
    for i in range(n_knots - 1):
        if KNOTS[i + 1] > KNOTS[i]:
            B[i] = ((u >= KNOTS[i]) & (u < KNOTS[i + 1])).astype(np.float64)
    for p in range(1, 4):
        n_cur = n_knots - 1 - p
        B_next = np.zeros((n_cur, len(u)), dtype=np.float64)
        for i in range(n_cur):
            d1 = KNOTS[i + p] - KNOTS[i]
            if d1 > 0:
                B_next[i] += ((u - KNOTS[i]) / d1) * B[i]
            d2 = KNOTS[i + p + 1] - KNOTS[i + 1]
            if d2 > 0:
                B_next[i] += ((KNOTS[i + p + 1] - u) / d2) * B[i + 1]
        B = B_next
    return B


def parse_frozen_dyadics(tex_dir: Path) -> np.ndarray:
    """Parse all 1,452 dyadic coefficients from 93_proof_c.tex -> shape (3, 22, 22)."""
    text = (Path(tex_dir) / "93_proof_c.tex").read_text(encoding="utf-8")
    i0 = text.index(r"\label{lem:reorg_dyadics_0}")
    i1 = text.index(r"\label{app:38-band-weights}")
    chunk = text[i0:i1]
    coeffs = np.zeros((3, 22, 22), dtype=np.float64)
    pat = re.compile(
        r"^\s*(\d+)\s*&\s*(\d+)\s*&\s*(-?\d+)\s*&\s*(-?\d+)\s*&\s*(-?\d+)\s*&\s*(-?\d+)\s*&\s*(-?\d+)\s*&\s*(-?\d+)\s*\\\\",
        re.MULTILINE,
    )
    count = 0
    for m in pat.finditer(chunk):
        s, j = int(m.group(1)), int(m.group(2))
        vals = [int(m.group(k)) for k in range(3, 9)]
        for a in range(3):
            coeffs[a, s, j] = math.ldexp(float(vals[2 * a]), vals[2 * a + 1])
        count += 1
    assert count == 484, f"Expected 484 rows (1452 coeffs), got {count}"
    return coeffs


def parse_Gh_bands(tex_dir: Path) -> list[tuple[int, int, float, float, float]]:
    """Parse hereditary perturbation G_h band table from 93_proof_c.tex."""
    text = (Path(tex_dir) / "93_proof_c.tex").read_text(encoding="utf-8")
    i0 = text.index("The second table specifies the hereditary perturbation")
    i1 = text.index(r"\end{longtable}", i0)
    chunk = text[i0:i1]
    pat = re.compile(r"^\s*(\d+)\s*&\s*(\d+)\s*&\s*(-?\d+)\s*&\s*(-?\d+)\s*&\s*(-?\d+)\s*\\\\", re.MULTILINE)
    bands = [
        (int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5)))
        for m in pat.finditer(chunk)
    ]
    assert len(bands) > 50, f"Expected >50 bands for G_h, got {len(bands)}"
    return bands


def build_dickman_table(u_max: float = 3.2, steps_per_unit: int = 10000) -> tuple[np.ndarray, float]:
    """4th-order Dickman recursion (60_proof.tex L156-175)."""
    m = steps_per_unit
    n = int(math.ceil(u_max * m))
    r = np.ones(n + 1, dtype=np.float64)
    for j in range(m, n):
        a_j = (6 * j - 1) / (12.0 * j * j)
        b_j = (6 * j + 7) / (12.0 * (j + 1) * (j + 1))
        eta = 0.0 if j < 2 * m else (1.0 / 12.0) * (1.0 / ((j + 1) * (j + 1 - m)) - 1.0 / (j * (j - m)))
        r[j + 1] = max(0.0, r[j] - (a_j * r[j - m] + b_j * r[j + 1 - m] + eta))
    return r, 1.0 / m


def g_factor(t: np.ndarray) -> np.ndarray:
    c = 2659.0 / 25000.0
    return c / (1.0 + t / 100.0) + (1.0 - c) / (1.0 + 709.0 * t / 4.0)


def cell_moments_simpson(M: int, cap_norm: float, rho_tab: np.ndarray, du: float, max_e: int = 16):
    """5-point Simpson intra-cell quadrature for g(t)^2 * rho_D(t/c) * t^e and g(t) * rho_D(t/c) * t^e."""
    h = S_MAX / M
    offsets = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    weights = np.array([1.0, 4.0, 2.0, 4.0, 1.0], dtype=np.float64) / 12.0
    t_pts = (np.arange(M, dtype=np.float64)[:, None] + offsets[None, :]) * h
    g_pts = g_factor(t_pts)
    g2_pts = g_pts ** 2
    idx_f = (t_pts / cap_norm) / du
    idx0 = np.minimum(len(rho_tab) - 2, idx_f.astype(np.int64))
    frac = idx_f - idx0
    rho_pts = (1.0 - frac) * rho_tab[idx0] + frac * rho_tab[idx0 + 1]

    w2_base = g2_pts * rho_pts
    w1_base = g_pts * rho_pts
    w2_e = np.empty((max_e + 1, M), dtype=np.float64)
    w1_e = np.empty((min(max_e, 8) + 1, M), dtype=np.float64)
    tp = np.ones_like(t_pts)
    for e in range(max_e + 1):
        w2_e[e] = (w2_base * tp) @ weights
        if e <= 8:
            w1_e[e] = (w1_base * tp) @ weights
        tp = tp * t_pts

    phi_pts = (t_pts / (t_pts + 0.04)) ** 2
    w2_phi = (w2_base * phi_pts) @ weights
    w2_phi2 = (w2_base * (phi_pts ** 2)) @ weights
    w2_t2phi = (w2_base * (t_pts ** 2) * phi_pts) @ weights
    w1_phi = (w1_base * phi_pts) @ weights
    w2_ephi = np.empty((9, M), dtype=np.float64)
    tp = np.ones_like(t_pts)
    for e in range(9):
        w2_ephi[e] = (w2_base * tp * phi_pts) @ weights
        tp = tp * t_pts
    Z_exact = float(np.sum(g2_pts @ weights))
    return w2_e, w1_e, w2_phi, w2_phi2, w2_t2phi, w1_phi, w2_ephi, Z_exact


def compute_partition_multiplicities(sigs: list[tuple[int, ...]]):
    """Exact set-partition multiplicities m(sigma1 U sigma2, theta) across all 22x22 pairs."""
    memo: dict[tuple[int, ...], dict[tuple[int, ...], int]] = {}

    def _all_block_sum_counts(elems: tuple[int, ...]) -> dict[tuple[int, ...], int]:
        if elems in memo:
            return memo[elems]
        states: dict[tuple[int, ...], int] = {(): 1}
        for x in elems:
            nxt: dict[tuple[int, ...], int] = defaultdict(int)
            for blocks, cnt in states.items():
                nxt[tuple(sorted(blocks + (x,)))] += cnt
                for idx in range(len(blocks)):
                    lst = list(blocks)
                    lst[idx] += x
                    nxt[tuple(sorted(lst))] += cnt
            states = nxt
        res = dict(states)
        memo[elems] = res
        return res

    theta_set = set()
    raw_map: dict[tuple[int, int], dict[tuple[int, ...], int]] = {}
    for s1 in range(len(sigs)):
        for s2 in range(s1, len(sigs)):
            d = _all_block_sum_counts(tuple(sorted(sigs[s1] + sigs[s2])))
            raw_map[(s1, s2)] = d
            if s1 != s2:
                raw_map[(s2, s1)] = d
            theta_set.update(d.keys())

    theta_list = sorted(theta_set, key=lambda th: (len(th), sum(th), th))
    theta_to_idx = {th: i for i, th in enumerate(theta_list)}
    pair_to_theta = {k: [(theta_to_idx[th], mult) for th, mult in d.items()] for k, d in raw_map.items()}
    return theta_list, pair_to_theta


def submultiset_splits(sigma: tuple[int, ...]) -> list[tuple[tuple[int, ...], int, int]]:
    """Return (tau = sigma \\ alpha, e = sum(alpha), b(sigma, alpha)) for all submultisets alpha."""
    cnt = Counter(sigma)
    keys = sorted(cnt.keys())
    raw = []

    def rec(idx: int, alpha_list: list[int], tau_list: list[int], mult: int):
        if idx == len(keys):
            raw.append((tuple(sorted(tau_list)), sum(alpha_list), mult))
            return
        val = keys[idx]
        c = cnt[val]
        for take in range(c + 1):
            rec(idx + 1, alpha_list + [val] * take, tau_list + [val] * (c - take), mult * math.comb(c, take))

    rec(0, [], [], 1)
    agg: dict[tuple[tuple[int, ...], int], int] = defaultdict(int)
    for tau, e, mult in raw:
        agg[(tau, e)] += mult
    return [(tau, e, mult) for (tau, e), mult in agg.items()]


class ExactDickmanEngine:
    """
    Exact 1D positive-convolution evaluator + analytic reverse-mode gradient for all 1,452 F params.
    Uses fractional cell-overlap interpolation on J_0, J_+, T_step, and right-edge K_38 (60_proof.tex:854).
    """

    def __init__(self, k_dim: int = 38, M: int = 512):
        self.k_dim = k_dim
        self.km1 = k_dim - 1
        self.M = M
        self.n = M
        self.h = S_MAX / M

        self.rho_tab, self.du = build_dickman_table()
        self.theta_list, self.pair_to_theta = compute_partition_multiplicities(SIGNATURES)
        self.sig_to_idx = {s: i for i, s in enumerate(SIGNATURES)}
        self.splits = [submultiset_splits(s) for s in SIGNATURES]

        self.comp_caps = [141720, 177528, 246256]
        self.norm_caps = [141720, 177528, 186253, 196608, 246256]
        self.all_caps = [140306, 141720, 141724, 177528, 177542, 179967, 186253, 186491, 196608, 246256]
        self.M_caps = len(self.all_caps)

        self.mom = {}
        Z_exact = None
        for c in self.all_caps:
            w2_e, w1_e, w2_phi, w2_phi2, w2_t2phi, w1_phi, w2_ephi, Z_c = cell_moments_simpson(
                self.n, (c / N_FINE) * S_MAX, self.rho_tab, self.du, max_e=16
            )
            Z_exact = Z_c
            self.mom[c] = {
                "w2_e": w2_e / Z_c, "w1_e": w1_e / Z_c,
                "w2_phi": w2_phi / Z_c, "w2_phi2": w2_phi2 / Z_c,
                "w2_t2phi": w2_t2phi / Z_c, "w1_phi": w1_phi / Z_c, "w2_ephi": w2_ephi / Z_c,
            }
        self.H_norm = self.h * Z_exact

        offsets = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
        weights = np.array([1.0, 4.0, 2.0, 4.0, 1.0], dtype=np.float64) / 12.0
        t_pts = (np.arange(self.n, dtype=np.float64)[:, None] + offsets[None, :]) * self.h
        g2_pts = g_factor(t_pts) ** 2
        self.mean_off = float(np.sum((g2_pts * offsets[None, :]) @ weights) / np.sum(g2_pts @ weights))

        self.u_rk = (np.arange(self.n, dtype=np.float64) + self.k_dim * self.mean_off) * self.h
        self.B_spl = eval_bspline_basis(np.minimum(self.u_rk, S_MAX))
        self.scale_sig = np.array([self.k_dim ** (sum(s) - len(s)) for s in SIGNATURES], dtype=np.float64)

        u_352 = (352699.0 / N_FINE) * S_MAX
        u_376 = (376451.0 / N_FINE) * S_MAX
        u_393 = (393178.0 / N_FINE) * S_MAX
        self.c_out = np.full(self.n, 246256, dtype=np.int64)
        self.c_out[(self.u_rk >= u_352) & (self.u_rk < u_376)] = 196608
        self.c_out[(self.u_rk >= u_376) & (self.u_rk <= u_393)] = 186253
        self.c_out[self.u_rk > u_393] = 0

        self.mask_norm = np.zeros((5, 3, self.n), dtype=np.float64)
        for ic, c in enumerate(self.norm_caps):
            for a in range(3):
                self.mask_norm[ic, a] = (np.minimum(self.comp_caps[a], self.c_out) == c).astype(np.float64)

        self.fall_k = np.array([math.perm(self.k_dim, len(th)) for th in self.theta_list], dtype=np.float64)
        self.fall_km1 = np.array([math.perm(self.km1, len(th)) for th in self.theta_list], dtype=np.float64)
        self.B_k = self._build_B(self.norm_caps, self.k_dim)
        self.B_km1 = self._build_B(self.all_caps, self.km1)

        K_k_c = np.zeros((5, 22, 22, self.n), dtype=np.float64)
        for ic, c in enumerate(self.norm_caps):
            Bc = self.B_k[c]
            for s1 in range(22):
                for s2 in range(s1, 22):
                    acc = np.zeros(self.n, dtype=np.float64)
                    for ti, mult in self.pair_to_theta[(s1, s2)]:
                        acc += (self.fall_k[ti] * mult) * Bc[ti]
                    K_k_c[ic, s1, s2] = acc
                    K_k_c[ic, s2, s1] = acc

        self.K_I = np.zeros((3, 3, 22, 22, self.n), dtype=np.float64)
        for a in range(3):
            for b in range(3):
                eff_c = np.minimum(min(self.comp_caps[a], self.comp_caps[b]), self.c_out)
                for ic, c in enumerate(self.norm_caps):
                    mk = eff_c == c
                    if np.any(mk):
                        self.K_I[a, b, :, :, mk] = K_k_c[ic, :, :, mk]

        self.K_dB = np.zeros((self.M_caps, 22, 22, self.n), dtype=np.float64)
        for i, ci in enumerate(self.all_caps):
            dB = self.B_km1[ci] if i == 0 else (self.B_km1[ci] - self.B_km1[self.all_caps[i - 1]])
            for s1 in range(22):
                for s2 in range(s1, 22):
                    acc = np.zeros(self.n, dtype=np.float64)
                    for ti, mult in self.pair_to_theta[(s1, s2)]:
                        acc += (self.fall_km1[ti] * mult) * dB[ti]
                    self.K_dB[i, s1, s2] = acc
                    self.K_dB[i, s2, s1] = acc

        diag_K = np.diagonal(np.diagonal(self.K_I, axis1=0, axis2=1), axis1=0, axis2=1)
        diag_E = np.maximum(np.einsum("jr,ras->asj", self.B_spl ** 2, diag_K), 1e-300)
        self.diag_scale = 1.0 / np.sqrt(diag_E)

        self.use_mat = self.n <= 512
        self.split_entries = [
            (s, self.sig_to_idx[tau], e, float(bm))
            for s in range(22)
            for tau, e, bm in self.splits[s]
        ]
        if self.use_mat:
            idx_r = np.arange(self.n)
            diff = idx_r[None, :] - idx_r[:, None]
            valid = (diff >= 0) & (diff < self.n)
            diff_clip = np.where(valid, diff, 0)
            self.T_corr = np.zeros((5, 9, self.n, self.n), dtype=np.float64)
            for ic, c in enumerate(self.norm_caps):
                w1 = self.mom[c]["w1_e"]
                for e in range(9):
                    self.T_corr[ic, e] = np.where(valid, w1[e, diff_clip], 0.0)

        self.layer_from_norm = np.zeros((self.M_caps, 5), dtype=np.float64)
        for i, ci in enumerate(self.all_caps):
            for ic, q in enumerate(self.norm_caps):
                if q >= ci:
                    self.layer_from_norm[i, ic] = 1.0

        self.y_phys = RHO_STAR * (np.arange(self.n, dtype=np.float64) + self.km1 * self.mean_off) * self.h
        self.dy_phys = RHO_STAR * self.h
        self.y_lo_cell = self.y_phys - 0.5 * self.dy_phys
        self.y_hi_cell = self.y_phys + 0.5 * self.dy_phys
        self.y_359898 = 359898.0 * DELTA_FINE

        # Right-edge physical tail kernel K_38 per 60_proof.tex L854 (cell upper physical edge y_hi_cell)
        lam0, a0, t0_k, eta0 = 8639.0 / 50000.0, 41361.0 / 100000.0, 19.0 / 50.0, 1.0 / 10000.0
        d_s = (a0 - 2.0 * lam0) / 1024.0
        s_l = 2.0 * lam0 + np.arange(1, 1025, dtype=np.float64) * d_s
        beta_k = (12.0 * d_s / 5.0) * np.maximum(0.0, s_l - t0_k) / (0.4 - t0_k) * np.log((s_l - lam0) / lam0) / s_l
        pos = beta_k > 0
        s_l, beta_k = s_l[pos], beta_k[pos]
        q_right = np.minimum(Y_MAX, self.y_hi_cell)
        denom_k = np.maximum(1e-6, np.minimum(lam0 - eta0, 0.5 * (1.0 - s_l[None, :]) - q_right[:, None] - eta0))
        self.K38 = np.sum(beta_k[None, :] / denom_k, axis=1)

        # Fractional-overlap region masks W_J0, W_Jp, W_Tstep (eliminates hard integer slicing drift!)
        self.W_J0 = np.zeros((self.M_caps, self.n), dtype=np.float64)
        self.W_Jp = np.zeros((self.M_caps, self.n), dtype=np.float64)
        self.W_Tstep = np.zeros((self.M_caps, self.n), dtype=np.float64)
        y_fmax = 393178.0 * DELTA_FINE
        for i, ci in enumerate(self.all_caps):
            y_b = (355049.0 if ci <= 140306 else (343165.0 if ci <= 177542 else 334255.0)) * DELTA_FINE
            y_e = (359898.0 if ci <= 141724 else (343171.0 if ci <= 179967 else 336276.0)) * DELTA_FINE
            y_sub = (371673.0 if ci <= 186491 else 352700.0) * DELTA_FINE
            y_s = max(y_e, y_sub)
            self.W_J0[i] = self.interval_overlap_weights(0.0, y_b)
            self.W_Jp[i] = self.interval_overlap_weights(y_b, y_e)
            self.W_Tstep[i] = self.interval_overlap_weights(y_s, y_fmax) * self.K38

    def r_from_fine(self, r_fine: int, dd: int) -> int:
        u_phys = (r_fine + 0.5 * dd) * (S_MAX / N_FINE)
        return max(0, min(self.n, int(round(u_phys / self.h - dd * self.mean_off))))

    def _poly_mul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.convolve(a, b)[: self.n]

    def _poly_pow(self, base: np.ndarray, exp: int) -> np.ndarray:
        res = np.zeros(self.n, dtype=np.float64)
        res[0] = 1.0
        cur = base
        e = exp
        while e > 0:
            if e & 1:
                res = self._poly_mul(res, cur)
            e >>= 1
            if e > 0:
                cur = self._poly_mul(cur, cur)
        return res

    def _build_B(self, caps: list[int], dd: int) -> dict[int, np.ndarray]:
        res = {}
        max_len = max(len(th) for th in self.theta_list)
        for c in caps:
            Ae = self.mom[c]["w2_e"]
            p0 = {}
            cur = self._poly_pow(Ae[0], dd - max_len)
            for k in range(max_len, -1, -1):
                p0[k] = cur
                if k > 0:
                    cur = self._poly_mul(cur, Ae[0])
            memo = {}

            def get_th(th):
                if th not in memo:
                    memo[th] = Ae[th[0]] if len(th) == 1 else self._poly_mul(get_th(th[:-1]), Ae[th[-1]])
                return memo[th]

            Ba = np.empty((len(self.theta_list), self.n), dtype=np.float64)
            for ti, th in enumerate(self.theta_list):
                Ba[ti] = p0[0] if not th else self._poly_mul(p0[len(th)], get_th(th))
            res[c] = Ba
        return res

    def interval_overlap_weights(self, L: float, R: float) -> np.ndarray:
        if L >= R - 1e-12:
            return np.zeros(self.n, dtype=np.float64)
        return np.maximum(0.0, np.minimum(self.y_hi_cell, R) - np.maximum(self.y_lo_cell, L)) / self.dy_phys

    def forward_dens(self, c_scaled: np.ndarray):
        f_as = np.einsum("asj,jr->asr", c_scaled, self.B_spl)
        Kf = np.einsum("abstr,btr->asr", self.K_I, f_as)
        I_norm = float(np.sum(f_as * Kf))

        F_te = np.zeros((5, 22, 9, self.n), dtype=np.float64)
        f_ms = np.einsum("car,asr->csr", self.mask_norm, f_as)
        for s, tau_i, e, bm in self.split_entries:
            F_te[:, tau_i, e, :] += bm * f_ms[:, s, :]

        if self.use_mat:
            C_ctau = np.einsum("ctej,ceij->cti", F_te, self.T_corr)
        else:
            C_ctau = np.zeros((5, 22, self.n), dtype=np.float64)
            for ic, c in enumerate(self.norm_caps):
                w1 = self.mom[c]["w1_e"]
                for tau_i in range(22):
                    for e in range(9):
                        arr = F_te[ic, tau_i, e]
                        if np.any(arr):
                            C_ctau[ic, tau_i] += np.correlate(arr, w1[e], mode="full")[self.n - 1 : 2 * self.n - 1]

        H_layer = np.einsum("ic,csr->isr", self.layer_from_norm, C_ctau)
        KH = np.einsum("istr,itr->isr", self.K_dB, H_layer)
        dens_unnorm = np.sum(H_layer * KH, axis=1)
        pref = (self.k_dim * self.H_norm) / I_norm
        dens_layer = pref * dens_unnorm
        return I_norm, dens_layer, (f_as, Kf, H_layer, KH, dens_unnorm, I_norm, pref)

    def backward_dens(self, grad_dens_layer: np.ndarray, cache) -> np.ndarray:
        f_as, Kf, H_layer, KH, dens_unnorm, I_norm, pref = cache
        grad_I = -float(np.sum(grad_dens_layer * (pref * dens_unnorm))) / I_norm
        grad_H = 2.0 * (pref * grad_dens_layer)[:, None, :] * KH
        grad_C = np.einsum("ic,isr->csr", self.layer_from_norm, grad_H)

        if self.use_mat:
            grad_Fte = np.einsum("cti,ceij->ctej", grad_C, self.T_corr)
        else:
            grad_Fte = np.zeros((5, 22, 9, self.n), dtype=np.float64)
            for ic, c in enumerate(self.norm_caps):
                w1 = self.mom[c]["w1_e"]
                for tau_i in range(22):
                    g = grad_C[ic, tau_i]
                    if np.any(g):
                        for e in range(9):
                            grad_Fte[ic, tau_i, e] = np.convolve(g, w1[e])[: self.n]

        grad_f_ms = np.zeros((5, 22, self.n), dtype=np.float64)
        for s, tau_i, e, bm in self.split_entries:
            grad_f_ms[:, s, :] += bm * grad_Fte[:, tau_i, e, :]

        grad_f_as = np.einsum("car,csr->asr", self.mask_norm, grad_f_ms) + (2.0 * grad_I) * Kf
        return np.einsum("asr,jr->asj", grad_f_as, self.B_spl)


def verify_song_yue_176(tex_dir: Path, M: int = 1024) -> dict:
    """Fast independent calibration of Song-Yue's frozen F_38 and hereditary G_h against 60_proof & 94_proof_d."""
    eng = ExactDickmanEngine(k_dim=38, M=M)
    coeffs = parse_frozen_dyadics(tex_dir)
    gh_bands = parse_Gh_bands(tex_dir)
    c_sc = coeffs * eng.scale_sig[None, :, None]
    I_norm, dl, cache = eng.forward_dens(c_sc)

    J0 = float(np.sum(eng.W_J0 * dl))
    Jp = float(np.sum(eng.W_Jp * dl))
    Ts = float(np.sum(eng.W_Tstep * dl))
    q_star = RHO_STAR * (J0 + (math.sqrt(Jp) - math.sqrt(KAPPA_BAR * Ts)) ** 2)

    # Fractional inner signal f_j checks
    f_141 = dl[0] + dl[1]
    f_1 = float(np.sum(eng.interval_overlap_weights(eng.y_359898, X_RADII_26[0]) * f_141))
    f_10 = float(np.sum(eng.interval_overlap_weights(eng.y_359898, X_RADII_26[9]) * f_141))
    f_26 = float(np.sum(eng.interval_overlap_weights(eng.y_359898, X_RADII_26[25]) * f_141))

    # G_h ordinary moments c_o, d_o and erased moments c, d
    n = eng.n
    a_gh = np.zeros(n, dtype=np.float64)
    b_gh = np.zeros(n, dtype=np.float64)
    c_gh = np.zeros(n, dtype=np.float64)
    for l_f, u_f, av, bv, cv in gh_bands:
        lc, uc = eng.r_from_fine(l_f, 38), eng.r_from_fine(u_f, 38)
        a_gh[lc:uc] = av / 2048.0
        b_gh[lc:uc] = bv / 2048.0
        c_gh[lc:uc] = cv / 2048.0

    m140 = eng.mom[140306]
    A0 = m140["w2_e"][0]
    A2, A4 = m140["w2_e"][2], m140["w2_e"][4]
    Aphi, Aphi2, At2phi = m140["w2_phi"], m140["w2_phi2"], m140["w2_t2phi"]
    p35 = eng._poly_pow(A0, 35)
    p36 = eng._poly_mul(p35, A0)
    p37 = eng._poly_mul(p36, A0)
    p38 = eng._poly_mul(p37, A0)

    I_Gh = float(np.sum(
        (a_gh ** 2) * p38
        + 2.0 * a_gh * b_gh * (38.0 * eng._poly_mul(p37, A2))
        + 2.0 * a_gh * c_gh * (38.0 * eng._poly_mul(p37, Aphi))
        + (b_gh ** 2) * (38.0 * eng._poly_mul(p37, A4) + 38.0 * 37.0 * eng._poly_mul(p36, eng._poly_mul(A2, A2)))
        + 2.0 * b_gh * c_gh * (38.0 * eng._poly_mul(p37, At2phi) + 38.0 * 37.0 * eng._poly_mul(p36, eng._poly_mul(A2, Aphi)))
        + (c_gh ** 2) * (38.0 * eng._poly_mul(p37, Aphi2) + 38.0 * 37.0 * eng._poly_mul(p36, eng._poly_mul(Aphi, Aphi)))
    ))
    d_o = I_Gh / I_norm

    w1_0, w1_2, w1_p = m140["w1_e"][0], m140["w1_e"][2], m140["w1_phi"]
    Cg0 = (
        np.correlate(a_gh, w1_0, mode="full")[n - 1 : 2 * n - 1]
        + np.correlate(b_gh, w1_2, mode="full")[n - 1 : 2 * n - 1]
        + np.correlate(c_gh, w1_p, mode="full")[n - 1 : 2 * n - 1]
    )
    Cg2 = np.correlate(b_gh, w1_0, mode="full")[n - 1 : 2 * n - 1]
    Cgp = np.correlate(c_gh, w1_0, mode="full")[n - 1 : 2 * n - 1]
    g_dens = (38.0 * eng.H_norm / I_norm) * (
        (Cg0 ** 2) * p37
        + 2.0 * Cg0 * Cg2 * (37.0 * eng._poly_mul(p36, A2))
        + 2.0 * Cg0 * Cgp * (37.0 * eng._poly_mul(p36, Aphi))
        + (Cg2 ** 2) * (37.0 * eng._poly_mul(p36, A4) + 37.0 * 36.0 * eng._poly_mul(p35, eng._poly_mul(A2, A2)))
        + 2.0 * Cg2 * Cgp * (37.0 * eng._poly_mul(p36, At2phi) + 37.0 * 36.0 * eng._poly_mul(p35, eng._poly_mul(A2, Aphi)))
        + (Cgp ** 2) * (37.0 * eng._poly_mul(p36, Aphi2) + 37.0 * 36.0 * eng._poly_mul(p35, eng._poly_mul(Aphi, Aphi)))
    )
    d_prime = RHO_STAR * float(np.sum(eng.interval_overlap_weights(0.0, eng.y_359898) * g_dens))

    return {
        "M_grid": M,
        "I_38_over_N_plain": {"calc": I_norm, "pub": 4.7986596e-11, "rel_err_pct": round(100.0 * (I_norm / 4.7986596e-11 - 1.0), 3)},
        "J_0_over_I_38": {"calc": round(J0, 7), "pub": 3.7614618, "rel_err_pct": round(100.0 * (J0 / 3.7614618 - 1.0), 3)},
        "J_plus_over_I_38": {"calc": round(Jp, 7), "pub": 0.0269290, "rel_err_pct": round(100.0 * (Jp / 0.0269290 - 1.0), 3)},
        "T_step_over_I_38": {"calc": round(Ts, 7), "pub": 0.0345864, "rel_err_pct": round(100.0 * (Ts / 0.0345864 - 1.0), 3)},
        "q_star_step": {"calc": round(q_star, 7), "pub": 0.9942945, "diff": round(q_star - 0.9942945, 7)},
        "d_o": {"calc": round(d_o, 7), "pub": 0.0028586, "rel_err_pct": round(100.0 * (d_o / 0.0028586 - 1.0), 3)},
        "d_prime": {"calc": round(d_prime, 7), "pub": 0.0022212, "rel_err_pct": round(100.0 * (d_prime / 0.0022212 - 1.0), 3)},
        "inner_f": {
            "f_1": {"calc": round(f_1, 7), "pub": 0.0031640, "ratio": round(f_1 / 0.0031640, 4)},
            "f_10": {"calc": round(f_10, 7), "pub": 0.0147633, "ratio": round(f_10 / 0.0147633, 4)},
            "f_26": {"calc": round(f_26, 7), "pub": 0.0324562, "ratio": round(f_26 / 0.0324562, 4)},
        },
    }
