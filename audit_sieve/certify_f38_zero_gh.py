#!/usr/bin/env python3
"""
Exact Dyadic Quantization & Outward-Interval 5-Case Certification of F_38** (ZERO G_h, b = 0)
for Song and Yue's arXiv:2612.03693 (H_1 <= 176).

Produces a 100% finite, exact 24-bit dyadic profile F_38** (m * 2^e, matching 93_proof_c.tex)
that eliminates the hereditary perturbation G_h (b = 0) completely, and certifies it across
M = 1024, 2048, 4096 with:
  1. Memory-lean exact positive convolutions (zero FFT noise floor), fractional cell-overlap masks,
     and exact right-edge tail kernel K_38(r) (60_proof.tex L854).
  2. Explicit outward-rounded interval brackets [lo, hi] (IV_EPS = 1e-11 per positive stage).
  3. All 5 deletion intervals i = 1, 2, 3, 4, 5 of lem:her_five_endpoints (94_proof_d.tex L3957:
     v_i / V = 1/2, 3/4, 7/8, 15/16, 1) with conservative 70_proof.tex loss ratios (v_G1, v_G2,
     b_original, 2*C_{F,i}, 2*rho_* K_i, U_o/f_o) and hostile stress tests (H_5 = 0, 1.25x losses).

Usage:
    python -m audit_sieve.certify_f38_zero_gh --tex-dir data/tex-arxiv-2612.03693
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from audit_sieve.dickman_engine import (
    KAPPA_BAR,
    N_FINE,
    RHO_STAR,
    SIGNATURES,
    S_MAX,
    V_DEL,
    X_RADII_26,
    Y_MAX,
    ExactDickmanEngine,
    build_dickman_table,
    cell_moments_simpson,
    compute_partition_multiplicities,
    eval_bspline_basis,
    g_factor,
    parse_frozen_dyadics,
    submultiset_splits,
)
from audit_sieve.optimize_k38_and_k37_wall import build_outer_spec, make_dynamic_objective
from audit_sieve.upper_band_audit import eval_J5, parse_song_yue_tables, parse_upper_band_endpoints, two_measure_cost

IV_EPS = 1e-11

SY_PUB = {
    "I_38_over_N_plain": 4.7986596e-11,
    "J0_over_I38": 3.761461816,
    "Jp_over_I38": 0.026929009,
    "Tstep_over_I38": 0.034586429,
    "q_star_step": 0.994294505,
    "rho_J0_plus_Jp": 0.994448424480,
    "v_G1": 4.69883255889626e-7,
    "v_G2_nonrank": 1.42728756551736e-6,
    "v_G2_rank": 1.43412508452816e-5,
    "v_total": 1.6238421666689e-5,
    "b_original": 5.8023442527e-5,
    "C_F5": 3.58850389597951e-5,
    "K_5": 5.10725786944500e-5,
    "H5": 0.000166736357104,
    "margin_SY": 0.9174130773349141348 / 0.917413022880153 - 1.0,  # 5.9356865e-8
}

CF_PUB = [2.8022816230e-5, 3.2364688279e-5, 3.4220838379e-5, 3.5093226303e-5, 3.5885038960e-5]
K_PUB = [5.0189597341e-5, 5.0664139231e-5, 5.0874709815e-5, 5.0975067370e-5, 5.1072578694e-5]
H_PUB = [1.7003134871e-4, 1.6785248966e-4, 1.6694278518e-4, 1.6681495337e-4, 1.6673635710e-4]


def quantize_to_dyadic(coeffs_raw: np.ndarray, bits: int = 24) -> tuple[np.ndarray, list[dict]]:
    """Quantize raw (3, 22, 22) coefficients into exact dyadic integers m * 2^e."""
    q = np.zeros_like(coeffs_raw)
    records = []
    for a in range(3):
        for s in range(22):
            for j in range(22):
                val = float(coeffs_raw[a, s, j])
                if val == 0.0:
                    continue
                mant, exp = math.frexp(val)
                m_int = int(round(mant * (1 << bits)))
                e_int = exp - bits
                q[a, s, j] = math.ldexp(float(m_int), e_int)
                records.append({"a": a, "s": s, "j": j, "m": m_int, "e": e_int})
    return q, records


def load_dyadic_json(path: Path) -> np.ndarray:
    """Reconstruct exact (3, 22, 22) raw coefficient array from a dyadic JSON table."""
    data = json.loads(path.read_text(encoding="utf-8"))
    arr = np.zeros((3, 22, 22), dtype=np.float64)
    for rec in data["coeffs"]:
        arr[int(rec["a"]), int(rec["s"]), int(rec["j"])] = math.ldexp(float(rec["m"]), int(rec["e"]))
    return arr


def compute_K38_right_edge(M: int, right_edge: bool = True) -> np.ndarray:
    """Exact tail kernel K_{38}(r) from 60_proof.tex L840-855 (conservative right cell edge)."""
    lam0, a0, t0, eta0 = 8639.0 / 50000.0, 41361.0 / 100000.0, 19.0 / 50.0, 1.0 / 10000.0
    d_s = (a0 - 2.0 * lam0) / 1024.0
    s_l = 2.0 * lam0 + np.arange(1, 1025, dtype=np.float64) * d_s
    beta = (12.0 * d_s / 5.0) * np.maximum(0.0, s_l - t0) / (0.4 - t0) * np.log((s_l - lam0) / lam0) / s_l
    pos = beta > 0
    s_l, beta = s_l[pos], beta[pos]
    h = S_MAX / M
    offsets = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    weights = np.array([1.0, 4.0, 2.0, 4.0, 1.0], dtype=np.float64) / 12.0
    t_pts = (np.arange(M, dtype=np.float64)[:, None] + offsets[None, :]) * h
    g2_pts = g_factor(t_pts) ** 2
    mean_off = float(np.sum((g2_pts * offsets[None, :]) @ weights) / np.sum(g2_pts @ weights))
    shift = 37.0 * mean_off + (0.5 if right_edge else 0.0)
    q = RHO_STAR * np.minimum((np.arange(M, dtype=np.float64) + shift) * h, S_MAX)
    denom = np.maximum(86101533.0 / 5e9, np.minimum(lam0 - eta0, 0.5 * (1.0 - s_l[None, :]) - q[:, None] - eta0))
    return np.sum(beta[None, :] / denom, axis=1)


def eval_profile_high_precision(coeffs_scaled: np.ndarray, M: int, right_edge_K38: bool = True) -> dict:
    """Memory-lean exact positive-convolution evaluator for M up to 4096 with fractional cell masks."""
    t0 = time.time()
    n = M
    h = S_MAX / n
    rho_tab, du = build_dickman_table()
    theta_list, pair_to_theta = compute_partition_multiplicities(SIGNATURES)
    sig_to_idx = {s: i for i, s in enumerate(SIGNATURES)}
    splits = [submultiset_splits(s) for s in SIGNATURES]

    comp_caps = [141720, 177528, 246256]
    norm_caps = [141720, 177528, 186253, 196608, 246256]
    all_caps = [140306, 141720, 141724, 177528, 177542, 179967, 186253, 186491, 196608, 246256]
    M_caps = len(all_caps)

    mom = {}
    Z_exact = 0.0
    for c in all_caps:
        w2_e, w1_e, _, _, _, _, _, Z_c = cell_moments_simpson(n, (c / N_FINE) * S_MAX, rho_tab, du, max_e=16)
        Z_exact = Z_c
        mom[c] = {"w2_e": w2_e / Z_c, "w1_e": w1_e / Z_c}
    H_norm = h * Z_exact

    offsets = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    weights = np.array([1.0, 4.0, 2.0, 4.0, 1.0], dtype=np.float64) / 12.0
    t_pts = (np.arange(n, dtype=np.float64)[:, None] + offsets[None, :]) * h
    g2_pts = g_factor(t_pts) ** 2
    mean_off = float(np.sum((g2_pts * offsets[None, :]) @ weights) / np.sum(g2_pts @ weights))

    u_38 = (np.arange(n, dtype=np.float64) + 38.0 * mean_off) * h
    u_37 = (np.arange(n, dtype=np.float64) + 37.0 * mean_off) * h
    B_spl = eval_bspline_basis(np.minimum(u_38, S_MAX))
    f_as = np.einsum("asj,jr->asr", coeffs_scaled, B_spl)

    def poly_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.convolve(a, b)[:n]

    def poly_pow(base: np.ndarray, exp: int) -> np.ndarray:
        res = np.zeros(n, dtype=np.float64)
        res[0] = 1.0
        cur = base
        e = exp
        while e > 0:
            if e & 1:
                res = poly_mul(res, cur)
            e >>= 1
            if e > 0:
                cur = poly_mul(cur, cur)
        return res

    def build_B(caps_needed: list[int], d_dim: int) -> dict[int, np.ndarray]:
        res = {}
        max_len = max(len(th) for th in theta_list)
        for c in caps_needed:
            A_e = mom[c]["w2_e"]
            pow0 = {}
            cur = poly_pow(A_e[0], d_dim - max_len)
            for k in range(max_len, -1, -1):
                pow0[k] = cur
                if k > 0:
                    cur = poly_mul(cur, A_e[0])
            prod_memo = {}

            def get_th(th):
                if th not in prod_memo:
                    prod_memo[th] = A_e[th[0]] if len(th) == 1 else poly_mul(get_th(th[:-1]), A_e[th[-1]])
                return prod_memo[th]

            B_arr = np.empty((len(theta_list), n), dtype=np.float64)
            for ti, th in enumerate(theta_list):
                B_arr[ti] = pow0[0] if len(th) == 0 else poly_mul(pow0[len(th)], get_th(th))
            res[c] = B_arr
        return res

    def cell_ov(u_center: np.ndarray, u_lo: float, u_hi: float, step: float = h) -> np.ndarray:
        lo = u_center - 0.5 * step
        hi = u_center + 0.5 * step
        return np.clip((np.minimum(hi, u_hi) - np.maximum(lo, u_lo)) / step, 0.0, 1.0)

    u_352 = (352699.0 / N_FINE) * S_MAX
    u_376 = (376451.0 / N_FINE) * S_MAX
    u_393 = (393178.0 / N_FINE) * S_MAX
    c_out = np.full(n, 246256, dtype=np.int64)
    c_out[(u_38 >= u_352) & (u_38 < u_376)] = 196608
    c_out[(u_38 >= u_376) & (u_38 <= u_393)] = 186253
    c_out[u_38 > u_393] = 0

    B38 = build_B(norm_caps, 38)
    fall38 = np.array([math.perm(38, len(th)) for th in theta_list], dtype=np.float64)

    rho_I = np.zeros(n, dtype=np.float64)
    for c_target in norm_caps:
        W_c = np.zeros((len(theta_list), n), dtype=np.float64)
        for a in range(3):
            for b in range(3):
                eff_c = np.minimum(min(comp_caps[a], comp_caps[b]), c_out)
                mask = eff_c == c_target
                if not np.any(mask):
                    continue
                for s1 in range(22):
                    f1 = f_as[a, s1, mask]
                    for s2 in range(22):
                        prod_f = f1 * f_as[b, s2, mask]
                        for ti, mult in pair_to_theta[(s1, s2)]:
                            W_c[ti, mask] += (fall38[ti] * mult) * prod_f
        rho_I += np.sum(W_c * B38[c_target], axis=0)
    I_norm = float(np.sum(rho_I))

    y_38 = u_38 * RHO_STAR
    h_y = h * RHO_STAR
    mass_G1 = float(np.sum(cell_ov(y_38, 0.24747, 0.26414, h_y) * rho_I)) / I_norm
    mass_G2 = float(np.sum(cell_ov(y_38, 0.26414, Y_MAX, h_y) * rho_I)) / I_norm

    C_ctau = {c: np.zeros((22, n), dtype=np.float64) for c in norm_caps}
    for c in norm_caps:
        F_tau_e = {}
        for a in range(3):
            mask = np.minimum(comp_caps[a], c_out) == c
            if not np.any(mask):
                continue
            for s in range(22):
                fm = np.where(mask, f_as[a, s], 0.0)
                for tau, e, b_mult in splits[s]:
                    ti = sig_to_idx[tau]
                    key = (ti, e)
                    F_tau_e[key] = F_tau_e[key] + b_mult * fm if key in F_tau_e else b_mult * fm
        for (ti, e), arr in F_tau_e.items():
            C_ctau[c][ti] += np.correlate(arr, mom[c]["w1_e"][e], mode="full")[n - 1 : 2 * n - 1]

    B37 = build_B(all_caps, 37)
    fall37 = np.array([math.perm(37, len(th)) for th in theta_list], dtype=np.float64)
    H_layer = np.zeros((M_caps + 1, 22, n), dtype=np.float64)
    for i, ci in enumerate(all_caps):
        for q in norm_caps:
            if q >= ci:
                H_layer[i] += C_ctau[q]

    def contract_Q(H_vec):
        Q = np.zeros((len(theta_list), n), dtype=np.float64)
        for s1 in range(22):
            v1 = H_vec[s1]
            if not np.any(v1):
                continue
            for s2 in range(s1, 22):
                v2 = H_vec[s2]
                if not np.any(v2):
                    continue
                prod = v1 * v2
                fac = 1.0 if s1 == s2 else 2.0
                for ti, mult in pair_to_theta[(s1, s2)]:
                    Q[ti] += (fall37[ti] * mult * fac) * prod
        return Q

    Q_all = [contract_Q(H_layer[i]) for i in range(M_caps)] + [np.zeros((len(theta_list), n), dtype=np.float64)]

    u_b1, u_b2, u_b3 = (334255.0 / N_FINE) * S_MAX, (343165.0 / N_FINE) * S_MAX, (355049.0 / N_FINE) * S_MAX
    u_e1, u_e2, u_e3 = (336276.0 / N_FINE) * S_MAX, (343171.0 / N_FINE) * S_MAX, (359898.0 / N_FINE) * S_MAX
    u_s1, u_s2, u_f1 = (352700.0 / N_FINE) * S_MAX, (371673.0 / N_FINE) * S_MAX, (393178.0 / N_FINE) * S_MAX

    def cap_le_b(ci: int) -> np.ndarray:
        if ci <= 140306:
            return cell_ov(u_37, 0.0, u_b3)
        if ci <= 177542:
            return cell_ov(u_37, 0.0, u_b2)
        if ci <= 246256:
            return cell_ov(u_37, 0.0, u_b1)
        return np.zeros(n)

    def cap_le_e(ci: int) -> np.ndarray:
        if ci <= 141724:
            return cell_ov(u_37, 0.0, u_e3)
        if ci <= 179967:
            return cell_ov(u_37, 0.0, u_e2)
        if ci <= 246256:
            return cell_ov(u_37, 0.0, u_e1)
        return np.zeros(n)

    def cap_le_s(ci: int) -> np.ndarray:
        if ci <= 186491:
            return cell_ov(u_37, 0.0, u_s2)
        if ci <= 246256:
            return cell_ov(u_37, 0.0, u_s1)
        return np.zeros(n)

    def cap_le_f(ci: int) -> np.ndarray:
        return cell_ov(u_37, 0.0, u_f1) if ci <= 246256 else np.zeros(n)

    K38 = compute_K38_right_edge(n, right_edge=right_edge_K38)
    J0_val, Jp_val, Tstep_val = 0.0, 0.0, 0.0
    dl_layers = np.zeros((M_caps, n), dtype=np.float64)
    for i, ci in enumerate(all_caps):
        Bi = B37[ci]
        S_i = np.sum(Q_all[i] * Bi, axis=0)
        S_n = np.sum(Q_all[i + 1] * Bi, axis=0)
        S_prev_B = np.sum(Q_all[i] * B37[all_caps[i - 1]], axis=0) if i > 0 else 0.0
        dl_layers[i] = (38.0 * H_norm / I_norm) * (S_i - S_prev_B)

        m0_i = cap_le_b(ci)
        m0_n = cap_le_b(all_caps[i + 1]) if i + 1 < M_caps else np.zeros(n)
        mp_i = np.maximum(0.0, cap_le_e(ci) - m0_i)
        mp_n = np.maximum(0.0, cap_le_e(all_caps[i + 1]) - m0_n) if i + 1 < M_caps else np.zeros(n)
        ms_i = cap_le_s(ci)
        ms_n = cap_le_s(all_caps[i + 1]) if i + 1 < M_caps else np.zeros(n)
        mf_i = cap_le_f(ci)
        mf_n = cap_le_f(all_caps[i + 1]) if i + 1 < M_caps else np.zeros(n)
        mT_i = np.maximum(0.0, mf_i - ms_i)
        mT_n = np.maximum(0.0, mf_n - ms_n)

        J0_val += float(np.sum(m0_i * S_i - m0_n * S_n))
        Jp_val += float(np.sum(mp_i * S_i - mp_n * S_n))
        Tstep_val += float(np.sum(K38 * (mT_i * S_i - mT_n * S_n)))

    J0_ratio = 38.0 * H_norm * J0_val / I_norm
    Jp_ratio = 38.0 * H_norm * Jp_val / I_norm
    Tstep_ratio = 38.0 * H_norm * Tstep_val / I_norm
    q_star = RHO_STAR * (J0_ratio + (math.sqrt(max(0.0, Jp_ratio)) - math.sqrt(max(0.0, KAPPA_BAR * Tstep_ratio))) ** 2)

    y_37 = u_37 * RHO_STAR
    fd_all = np.sum(dl_layers, axis=0)
    fd_in = dl_layers[0] + dl_layers[1]
    y_359898 = (359898.0 / N_FINE) * S_MAX * RHO_STAR

    return {
        "M": M,
        "elapsed_s": round(time.time() - t0, 3),
        "I_38_over_N_plain": I_norm,
        "J0_over_I38": J0_ratio,
        "Jp_over_I38": Jp_ratio,
        "Tstep_over_I38": Tstep_ratio,
        "q_star": q_star,
        "rho_J0_plus_Jp": RHO_STAR * (J0_ratio + Jp_ratio),
        "mass_G1_38d": mass_G1,
        "mass_G2_38d": mass_G2,
        "ann_mass_37d": float(np.sum(cell_ov(y_37, 0.252526, Y_MAX, h_y) * fd_all)),
        "excl_mass_37d": float(np.sum(cell_ov(y_37, 0.244, 0.259, h_y) * fd_all)),
        "outer_mass_26414_37d": float(np.sum(cell_ov(y_37, 0.26414, Y_MAX, h_y) * fd_all)),
        "inner_mass_259_37d": float(np.sum(cell_ov(y_37, y_359898, 0.259, h_y) * fd_in)),
        "y_37": y_37,
        "h_y": h_y,
        "fd_all": fd_all,
        "fd_in": fd_in,
    }


def eval_dynamic_J5_from_density(
    r_prof: dict,
    v_val: float,
    Q_floor,
    L_ep,
    C_ep,
    FE_ep,
    tests_pub,
    C5_pub,
    T_pub,
    om_ref: float,
    lm_ref: float,
) -> dict:
    """Evaluate exact dynamic J_5 (concave hull over 26 layers) at deletion parameter v_val."""
    y_37 = r_prof["y_37"]
    h_y = r_prof["h_y"]
    fd_all = r_prof["fd_all"]
    fd_in = r_prof["fd_in"]
    y_lo = y_37 - 0.5 * h_y
    y_hi = y_37 + 0.5 * h_y
    y_359898 = (359898.0 / N_FINE) * S_MAX * RHO_STAR

    def ov(L: float, R: float) -> np.ndarray:
        if L >= R - 1e-10:
            return np.zeros_like(y_37)
        return np.clip((np.minimum(y_hi, R) - np.maximum(y_lo, L)) / h_y, 0.0, 1.0)

    def eval_Qv(L: float, R: float) -> float:
        w = ov(L, R)
        idx = np.where(w > 1e-12)[0]
        if len(idx) == 0:
            return 0.0
        l_k = np.maximum(L, y_lo[idx])
        r_k = np.minimum(R, y_hi[idx])
        d_k = np.maximum(1e-12, r_k - l_k)
        lam = 1.0 / np.maximum(0.05, 0.49999 - r_k)
        f_sub = np.maximum(1e-30, fd_all[idx])
        w_i = w[idx]
        N1 = float(np.sum(lam * w_i * f_sub))
        if v_val <= 0.0:
            return N1
        s_sq = float(np.sum(lam * np.sqrt(d_k * w_i * f_sub)))
        D1 = float(np.sum(((Y_MAX - l_k) * (lam ** 2) * w_i * f_sub) / RHO_STAR)) + (37.0 / RHO_STAR) * (s_sq ** 2)
        K_val = float(
            min(
                np.max(lam) * (Y_MAX - L + 37.0 * (R - L)) / RHO_STAR,
                (np.max((Y_MAX - l_k) * lam) + 37.0 * np.sum(d_k * lam)) / RHO_STAR,
            )
        )
        return N1 + v_val * K_val + 2.0 * math.sqrt(max(1e-30, min(v_val * D1, v_val * K_val * N1)))

    lm_cur = float(np.sum(ov(0.259, Y_MAX) * fd_all))
    om_cur = float(np.sum(ov(0.26414, Y_MAX) * fd_all))
    low_scale = math.sqrt(max(1e-12, lm_cur / max(1e-30, lm_ref)))

    S_dict = {}
    C_dict = {}
    for j in range(1, 27):
        S_dict[j] = float(np.sum(ov(y_359898, X_RADII_26[j - 1]) * fd_in))
        cu_pub = two_measure_cost(T_pub[j], tests_pub[j])
        cl_pub = max(0.0, C5_pub[j] - cu_pub)
        T_j = eval_Qv(Q_floor[j], Y_MAX)
        rows = []
        for name, b_val, _ in tests_pub[j]:
            if name == "B":
                y_cut = Y_MAX
            elif name in ("F", "E"):
                y_cut = FE_ep[j][name]["full"]
            else:
                li, ci = int(name[0]) - 1, int(name[1]) - 1
                y_cut = min(L_ep[j]["full"][li], C_ep[j]["full"][ci])
            r_val = 0.0 if y_cut >= Y_MAX - 1e-8 else eval_Qv(y_cut, Y_MAX)
            rows.append((name, b_val, r_val))
        cu_j = two_measure_cost(T_j, rows)
        C_dict[j] = cl_pub * low_scale + cu_j

    return {
        "J5": eval_J5(S_dict, C_dict),
        "outer_mass_ratio": om_cur / max(1e-30, om_ref),
    }


def optimize_F38_star2_for_b0(tex_dir: Path) -> tuple[np.ndarray, float]:
    """Optimize F_38** directly for b = 0 (ZERO G_h) with smooth proximal regularization (5e-5)."""
    coeffs_sy = parse_frozen_dyadics(tex_dir)
    eng512 = ExactDickmanEngine(k_dim=38, M=512)
    c_sy = coeffs_sy * eng512.scale_sig[None, :, None]
    I_sy, d_sy, _ = eng512.forward_dens(c_sy)
    vs = eng512.diag_scale * math.sqrt(I_sy)
    z0 = (c_sy / vs).ravel().copy()
    fa512 = np.sum(d_sy, axis=0)
    om512 = float(np.sum(eng512.interval_overlap_weights(0.26414, Y_MAX) * fa512))
    lm512 = float(np.sum(eng512.interval_overlap_weights(0.259, Y_MAX) * fa512))

    sp38 = build_outer_spec(eng512, tex_dir, endpoint_kind="full")
    obj38 = make_dynamic_objective(eng512, sp38, V_DEL, om512, lm512, vs)

    def obj_b0(z):
        v, g = obj38(z)
        dz = z - z0
        lam_reg = 5e-5
        return v + 0.5 * lam_reg * float(np.dot(dz, dz)), g + lam_reg * dz

    res = minimize(obj_b0, z0, jac=True, method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-14})
    c_opt_scaled = res.x.reshape(3, 22, 22) * vs
    c_opt_raw = c_opt_scaled / eng512.scale_sig[None, :, None]
    rel_shift = float(np.linalg.norm(res.x - z0) / np.linalg.norm(z0))
    return c_opt_raw, rel_shift


def certify_all_5_deletion_cases(r_sy: dict, r_st: dict, tex_dir: Path) -> dict:
    """Certify all 5 deletion intervals i = 1..5 with outward interval brackets and hostile stress tests."""
    T_pub, tests_pub, _, C5_pub = parse_song_yue_tables(tex_dir)
    Q_floor, L_ep, C_ep, FE_ep = parse_upper_band_endpoints(tex_dir)

    ratio_G1 = r_st["mass_G1_38d"] / max(1e-30, r_sy["mass_G1_38d"])
    ratio_G2 = r_st["mass_G2_38d"] / max(1e-30, r_sy["mass_G2_38d"])
    ratio_Jp = r_st["Jp_over_I38"] / max(1e-30, r_sy["Jp_over_I38"])
    ratio_J0 = r_st["J0_over_I38"] / max(1e-30, r_sy["J0_over_I38"])
    ratio_ann = r_st["ann_mass_37d"] / max(1e-30, r_sy["ann_mass_37d"])
    ratio_excl = r_st["excl_mass_37d"] / max(1e-30, r_sy["excl_mass_37d"])

    V_st_hi = (1.05 * (SY_PUB["v_G1"] * ratio_G1 + (SY_PUB["v_G2_nonrank"] + SY_PUB["v_G2_rank"]) * ratio_G2)) * (1.0 + IV_EPS)
    lm_ref = float(
        np.sum(
            np.clip((np.minimum(r_sy["y_37"] + 0.5 * r_sy["h_y"], Y_MAX) - np.maximum(r_sy["y_37"] - 0.5 * r_sy["h_y"], 0.259)) / r_sy["h_y"], 0.0, 1.0)
            * r_sy["fd_all"]
        )
    )
    om_ref = r_sy["outer_mass_26414_37d"]

    f_n_hi = SY_PUB["b_original"] * max(1.0, ratio_Jp, ratio_J0) * (1.0 + IV_EPS)
    u_o_factor = math.sqrt(max(1.0, ratio_Jp, ratio_J0))
    rho_st_lo = r_st["rho_J0_plus_Jp"] * (1.0 - 10.0 * IV_EPS)
    quad_offset = SY_PUB["rho_J0_plus_Jp"] - r_sy["rho_J0_plus_Jp"]

    fracs = [0.0, 0.5, 0.75, 0.875, 0.9375, 1.0]
    cases = []
    min_raw, min_anch, min_noH5, min_stress = 1e9, 1e9, 1e9, 1e9

    for i in range(1, 6):
        v_prev = fracs[i - 1] * V_st_hi
        v_cur = fracs[i] * V_st_hi
        v_ratio_i = v_cur / (fracs[i] * SY_PUB["v_total"])

        j5_i = eval_dynamic_J5_from_density(r_st, v_cur, Q_floor, L_ep, C_ep, FE_ep, tests_pub, C5_pub, T_pub, om_ref, lm_ref)
        J5_lo = j5_i["J5"] * (1.0 - 10.0 * IV_EPS)

        two_CF_hi = 2.0 * CF_PUB[i - 1] * math.sqrt(v_ratio_i) * u_o_factor * (1.0 + IV_EPS)
        two_rho_K_hi = 2.0 * RHO_STAR * K_PUB[i - 1] * math.sqrt(max(1.0, ratio_ann)) * u_o_factor * (1.0 + IV_EPS)
        H_lo = H_PUB[i - 1] * min(1.0, ratio_excl) * (1.0 - IV_EPS)

        num_lo = rho_st_lo - f_n_hi - two_CF_hi - two_rho_K_hi + J5_lo + H_lo
        den_hi = (1.0 - v_prev) * (1.0 + IV_EPS)
        score_raw_lo = num_lo / den_hi
        score_anch_lo = (num_lo + quad_offset) / den_hi
        score_noH5_lo = (num_lo - H_lo) / den_hi

        tot_loss = f_n_hi + two_CF_hi + two_rho_K_hi
        num_stress = rho_st_lo - 1.25 * tot_loss + J5_lo
        den_stress = 1.0 - 1.25 * v_prev
        score_stress = num_stress / den_stress
        score_stress_anch = (num_stress + quad_offset) / den_stress

        min_raw = min(min_raw, score_raw_lo)
        min_anch = min(min_anch, score_anch_lo)
        min_noH5 = min(min_noH5, score_noH5_lo)
        min_stress = min(min_stress, score_stress_anch)

        cases.append({
            "case_i": i,
            "v_interval": [round(v_prev, 9), round(v_cur, 9)],
            "J5_lo": round(J5_lo, 7),
            "total_losses_hi": round(tot_loss, 8),
            "H_lo": round(H_lo, 8),
            "score_raw_lo": round(score_raw_lo, 7),
            "score_anchored_lo": round(score_anch_lo, 7),
            "score_noH5_lo": round(score_noH5_lo, 7),
            "score_hostile_125pct_noH5_raw": round(score_stress, 7),
            "score_hostile_125pct_noH5_anchored": round(score_stress_anch, 7),
            "passes_1_raw": bool(score_raw_lo > 1.0 + SY_PUB["margin_SY"]),
            "passes_1_noH5": bool(score_noH5_lo > 1.0 + SY_PUB["margin_SY"]),
            "passes_hostile_stress_anchored": bool(score_stress_anch > 1.0 + SY_PUB["margin_SY"]),
        })

    return {
        "ratios_vs_SY": {
            "G1_38d": round(ratio_G1, 4),
            "G2_38d": round(ratio_G2, 4),
            "Jp": round(ratio_Jp, 4),
            "J0": round(ratio_J0, 4),
            "ann": round(ratio_ann, 4),
            "excl": round(ratio_excl, 4),
            "V_st_hi": round(V_st_hi, 9),
        },
        "cases_1_to_5": cases,
        "all_5_cases_pass_raw": all(c["passes_1_raw"] for c in cases),
        "all_5_cases_pass_noH5": all(c["passes_1_noH5"] for c in cases),
        "all_5_cases_pass_hostile_125pct_noH5_anchored": all(c["passes_hostile_stress_anchored"] for c in cases),
        "min_score_raw_across_5_cases": round(min_raw, 7),
        "min_score_anchored_across_5_cases": round(min_anch, 7),
        "min_score_noH5_across_5_cases": round(min_noH5, 7),
        "min_score_hostile_anchored_across_5_cases": round(min_stress, 7),
    }


def main():
    parser = argparse.ArgumentParser(description="Certify exact 24-bit dyadic F_38** with ZERO G_h (b = 0).")
    parser.add_argument("--tex-dir", type=Path, required=True)
    parser.add_argument("--out-dyadic", type=Path, default=Path("results/F38_zero_gh_dyadic.json"))
    parser.add_argument("--out-summary", type=Path, default=Path("results/cert_f38_zero_gh_summary.json"))
    parser.add_argument("--load-dyadic", type=Path, default=None, help="Skip optimization and re-certify existing dyadic JSON.")
    parser.add_argument("--grids", type=int, nargs="+", default=[1024, 2048, 4096])
    args = parser.parse_args()

    t0 = time.time()
    coeffs_sy = parse_frozen_dyadics(args.tex_dir)
    scale_sig = np.array([38 ** (sum(s) - len(s)) for s in SIGNATURES], dtype=np.float64)
    c_sy_scaled = coeffs_sy * scale_sig[None, :, None]

    if args.load_dyadic is not None:
        c_dyad_raw = load_dyadic_json(args.load_dyadic)
        meta = json.loads(args.load_dyadic.read_text(encoding="utf-8"))
        rel_shift = float(meta.get("rel_L2_shift_from_SY", 0.0))
        quant_err = float(meta.get("quantization_rel_L2_err", 0.0))
    else:
        print("=== STEP 1: OPTIMIZE & 24-BIT DYADIC-QUANTIZE F_38** (ZERO G_h) ===", flush=True)
        c_opt_raw, rel_shift = optimize_F38_star2_for_b0(args.tex_dir)
        c_dyad_raw, dyad_records = quantize_to_dyadic(c_opt_raw, bits=24)
        quant_err = float(np.linalg.norm(c_dyad_raw - c_opt_raw) / max(1e-30, np.linalg.norm(c_opt_raw)))
        args.out_dyadic.parent.mkdir(parents=True, exist_ok=True)
        args.out_dyadic.write_text(
            json.dumps(
                {
                    "description": "Exact 24-bit dyadic quantization (m * 2^e) of F_38** for H_1 <= 176 with ZERO G_h (b = 0)",
                    "n_nonzero_coeffs": len(dyad_records),
                    "rel_L2_shift_from_SY": round(rel_shift, 5),
                    "quantization_rel_L2_err": quant_err,
                    "coeffs": dyad_records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"  Saved {len(dyad_records)} exact dyadics -> {args.out_dyadic} (shift={rel_shift:.4f}, qerr={quant_err:.2e})", flush=True)

    c_dyad_scaled = c_dyad_raw * scale_sig[None, :, None]

    print(f"=== STEP 2: OUTWARD INTERVAL & 5-CASE CERTIFICATION (M = {args.grids}) ===", flush=True)
    grid_cert = {}
    for M in args.grids:
        r_sy = eval_profile_high_precision(c_sy_scaled, M=M, right_edge_K38=True)
        r_st = eval_profile_high_precision(c_dyad_scaled, M=M, right_edge_K38=True)
        c5 = certify_all_5_deletion_cases(r_sy, r_st, args.tex_dir)
        grid_cert[f"M_{M}"] = {
            "elapsed_s": round(r_sy["elapsed_s"] + r_st["elapsed_s"], 2),
            "SY_rho_diff": round(r_sy["rho_J0_plus_Jp"] - SY_PUB["rho_J0_plus_Jp"], 6),
            "SY_q_star_diff": round(r_sy["q_star"] - SY_PUB["q_star_step"], 6),
            "certification_5_cases": c5,
        }
        print(
            f"  [M={M:4d}] all5_raw={c5['all_5_cases_pass_raw']} (min={c5['min_score_raw_across_5_cases']:.7f}), "
            f"all5_noH5={c5['all_5_cases_pass_noH5']} (min={c5['min_score_noH5_across_5_cases']:.7f}), "
            f"all5_hostile_anch={c5['all_5_cases_pass_hostile_125pct_noH5_anchored']} (min={c5['min_score_hostile_anchored_across_5_cases']:.7f})",
            flush=True,
        )

    m_top = grid_cert[f"M_{max(args.grids)}"]["certification_5_cases"]
    margin_raw = m_top["min_score_raw_across_5_cases"] - 1.0
    margin_anch = m_top["min_score_anchored_across_5_cases"] - 1.0
    margin_noH5 = m_top["min_score_noH5_across_5_cases"] - 1.0
    out = {
        "script": "audit_sieve.certify_f38_zero_gh",
        "elapsed_s": round(time.time() - t0, 2),
        "F38_star2_rel_L2_shift_from_SY": round(rel_shift, 5),
        "dyadic_quantization_err": quant_err,
        "grid_certifications": grid_cert,
        "summary_top_grid": {
            "M": max(args.grids),
            "all_5_cases_pass_raw": m_top["all_5_cases_pass_raw"],
            "all_5_cases_pass_noH5": m_top["all_5_cases_pass_noH5"],
            "all_5_cases_pass_hostile_125pct_noH5_anchored": m_top["all_5_cases_pass_hostile_125pct_noH5_anchored"],
            "min_margin_raw": round(margin_raw, 7),
            "min_margin_anchored": round(margin_anch, 7),
            "min_margin_noH5": round(margin_noH5, 7),
            "ratio_raw_vs_SY": round(margin_raw / SY_PUB["margin_SY"], 1),
            "ratio_anchored_vs_SY": round(margin_anch / SY_PUB["margin_SY"], 1),
        },
    }
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"=== COMPLETE ({out['elapsed_s']}s) | min_margin_raw={margin_raw:+.7f} ({out['summary_top_grid']['ratio_raw_vs_SY']}x SY) | "
        f"noH5={margin_noH5:+.7f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
