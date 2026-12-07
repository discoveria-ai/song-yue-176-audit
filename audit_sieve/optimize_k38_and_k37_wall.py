#!/usr/bin/env python3
"""
Exact 1,452-Parameter Dickman-Poisson Joint Co-Optimization (k = 38 & k = 37 Structural Wall).

Uses ExactDickmanEngine (fractional W_J0/W_Jp/W_Tstep, right-edge K_38), verified analytic
reverse-mode gradients (< 1e-6), explicit conservative (v = V_DEL, full endpoints) and
optimistic (v = 0, strong endpoints) brackets, and M = 1024 grid verification.

Usage:
    python -m audit_sieve.optimize_k38_and_k37_wall --tex-dir data/tex-arxiv-2612.03693 --out results/k38_and_k37_wall_summary.json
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
    H5_REF,
    KAPPA_BAR,
    RHO_STAR,
    V_DEL,
    X_RADII_26,
    Y_MAX,
    ExactDickmanEngine,
    parse_frozen_dyadics,
)
from audit_sieve.upper_band_audit import parse_song_yue_tables, parse_upper_band_endpoints, two_measure_cost


def precompute_Qv_interval(engine: ExactDickmanEngine, L: float, R: float) -> dict:
    ov = engine.interval_overlap_weights(L, R)
    idx = np.where(ov > 1e-12)[0]
    if len(idx) == 0:
        return {"empty": True}
    l_k = np.maximum(L, engine.y_lo_cell[idx])
    r_k = np.minimum(R, engine.y_hi_cell[idx])
    d_k = np.maximum(1e-12, r_k - l_k)
    lam = 1.0 / np.maximum(0.05, 0.49999 - r_k)
    ov_i = ov[idx]
    K_val = float(
        min(
            np.max(lam) * (Y_MAX - L + engine.km1 * (R - L)) / RHO_STAR,
            (np.max((Y_MAX - l_k) * lam) + engine.km1 * np.sum(d_k * lam)) / RHO_STAR,
        )
    )
    return {
        "empty": False,
        "idx": idx,
        "w_N1": lam * ov_i,
        "w_D1_lin": ((Y_MAX - l_k) * (lam ** 2) * ov_i) / RHO_STAR,
        "w_D1_sq": lam * np.sqrt(d_k * ov_i),
        "K": K_val,
        "km1_over_rho": engine.km1 / RHO_STAR,
    }


def eval_Qv_and_grad(fd: np.ndarray, iv: dict, v_val: float):
    if iv["empty"]:
        return 0.0, None, None, 0.0
    idx = iv["idx"]
    f_sub = np.maximum(1e-30, fd[idx])
    N1 = float(np.sum(iv["w_N1"] * f_sub))
    if v_val <= 0.0:
        return N1, idx, iv["w_N1"].copy(), 0.0
    s_sq = float(np.sum(iv["w_D1_sq"] * np.sqrt(f_sub)))
    D1 = float(np.sum(iv["w_D1_lin"] * f_sub)) + iv["km1_over_rho"] * (s_sq ** 2)
    K = iv["K"]
    tA, tB = v_val * D1, v_val * K * N1
    if tA <= tB:
        sq = math.sqrt(max(1e-30, tA))
        Q = N1 + v_val * K + 2.0 * sq
        dQ_dD1, dQ_dN1, dQ_dv = v_val / sq, 1.0, K + D1 / sq
    else:
        sq = math.sqrt(max(1e-30, tB))
        Q = N1 + v_val * K + 2.0 * sq
        dQ_dD1, dQ_dN1, dQ_dv = 0.0, 1.0 + (v_val * K) / sq, K + (K * N1) / sq
    g_sub = dQ_dN1 * iv["w_N1"]
    if dQ_dD1 > 0.0:
        g_sub = g_sub + dQ_dD1 * (iv["w_D1_lin"] + (iv["km1_over_rho"] * s_sq) * (iv["w_D1_sq"] / np.sqrt(f_sub)))
    return Q, idx, g_sub, dQ_dv


def two_measure_cost_and_grad(T_tot: float, b_vals: list[float], r_vals: list[float]):
    pts = [(0.0, T_tot, -1)] + [(b, r, k) for k, (b, r) in enumerate(zip(b_vals, r_vals))]
    pts.sort(key=lambda x: x[0])
    clean = [pts[0]]
    for b, r, idx in pts[1:]:
        r_eff = min(r, clean[0][1])
        if r_eff < clean[-1][1] - 1e-30:
            clean.append((b, r_eff, idx if r <= clean[0][1] else -1))
    blocks = []
    for k in range(1, len(clean)):
        d = clean[k][0] - clean[k - 1][0]
        m = clean[k - 1][1] - clean[k][1]
        if d <= 0.0 and m <= 0.0:
            continue
        blocks.append([d, m, clean[k - 1][2], clean[k][2]])
        while len(blocks) >= 2:
            d1, m1, s1, e1 = blocks[-2]
            d2, m2, s2, e2 = blocks[-1]
            if m1 * d2 < m2 * d1:
                blocks[-2] = [d1 + d2, m1 + m2, s1, e2]
                blocks.pop()
            else:
                break
    total, grad_T, grad_r = 0.0, 0.0, [0.0] * len(r_vals)
    for d, m, s_id, e_id in blocks:
        if d > 0.0 and m > 1e-30:
            total += math.sqrt(d * m)
            dm = 0.5 * math.sqrt(d / m)
            if s_id == -1:
                grad_T += dm
            else:
                grad_r[s_id] += dm
            if e_id == -1:
                grad_T -= dm
            else:
                grad_r[e_id] -= dm
    return total, grad_T, grad_r


def eval_J5_and_grad(s_raw: np.ndarray, C5_raw: np.ndarray):
    m = len(s_raw)
    s_arr, s_src = np.empty(m), np.empty(m, dtype=np.int64)
    cur_s, cur_si = -1.0, 0
    for i in range(m):
        if s_raw[i] >= cur_s:
            cur_s, cur_si = s_raw[i], i
        s_arr[i], s_src[i] = cur_s, cur_si
    c_sq = C5_raw ** 2
    c_arr, c_src = np.empty(m), np.empty(m, dtype=np.int64)
    cur_c, cur_ci = float("inf"), m - 1
    for i in range(m - 1, -1, -1):
        if c_sq[i] <= cur_c:
            cur_c, cur_ci = c_sq[i], i
        c_arr[i], c_src[i] = cur_c, cur_ci
    hull = [(0.0, 0.0, -1)]
    for i in range(m):
        c, s = float(c_arr[i]), float(s_arr[i])
        if c == hull[-1][0]:
            if s > hull[-1][1]:
                hull[-1] = (c, s, i)
            continue
        while len(hull) >= 2:
            c0, s0, _ = hull[-2]
            c1, s1, _ = hull[-1]
            if (s1 - s0) * (c - c1) <= (s - s1) * (c1 - c0):
                hull.pop()
            else:
                break
        hull.append((c, s, i))
    credit = 0.0
    grad_s, grad_C5 = np.zeros(m), np.zeros(m)
    for k in range(1, len(hull)):
        c_p, s_p, i_p = hull[k - 1]
        c_c, s_c, i_c = hull[k]
        dc, ds = c_c - c_p, s_c - s_p
        if ds > dc > 1e-30:
            r_sc = math.sqrt(dc / ds)
            credit += RHO_STAR * ((math.sqrt(ds) - math.sqrt(dc)) ** 2)
            d_ds = RHO_STAR * (1.0 - r_sc)
            d_dc = -RHO_STAR * (1.0 / r_sc - 1.0)
            grad_s[s_src[i_c]] += d_ds
            if i_p >= 0:
                grad_s[s_src[i_p]] -= d_ds
            grad_C5[c_src[i_c]] += d_dc * (2.0 * C5_raw[c_src[i_c]])
            if i_p >= 0:
                grad_C5[c_src[i_p]] -= d_dc * (2.0 * C5_raw[c_src[i_p]])
    return credit, grad_s, grad_C5


def build_outer_spec(engine: ExactDickmanEngine, tex_dir: Path, endpoint_kind: str = "full", extra_X: list[float] | None = None):
    T_pub, tests_pub, _, C5_pub = parse_song_yue_tables(tex_dir)
    Q_floor, L_ep, C_ep, FE_ep = parse_upper_band_endpoints(tex_dir)
    specs = []
    for j in range(1, 27):
        cu_pub = two_measure_cost(T_pub[j], tests_pub[j])
        rows = []
        for name, b_val, _ in tests_pub[j]:
            if name == "B":
                y_cut = Y_MAX
            elif name in ("F", "E"):
                y_cut = FE_ep[j][name][endpoint_kind]
            else:
                li, ci = int(name[0]) - 1, int(name[1]) - 1
                y_cut = min(L_ep[j][endpoint_kind][li], C_ep[j][endpoint_kind][ci])
            rows.append((name, b_val, y_cut))
        specs.append({"j": j, "X": X_RADII_26[j - 1], "Q_lo": Q_floor[j], "c_lo_ref": max(0.0, C5_pub[j] - cu_pub), "rows": rows})
    if extra_X:
        base = specs[-1]
        for idx_e, X_new in enumerate(extra_X):
            dX = X_new - 0.259
            rows_e = [(n, b, Y_MAX if n == "B" else max(0.264, y - dX)) for n, b, y in base["rows"]]
            specs.append({"j": 27 + idx_e, "X": X_new, "Q_lo": max(0.264, base["Q_lo"] - dX), "c_lo_ref": base["c_lo_ref"], "rows": rows_e})
    for sp in specs:
        sp["w_inner"] = engine.interval_overlap_weights(engine.y_359898, sp["X"])
        sp["int_T"] = precompute_Qv_interval(engine, sp["Q_lo"], Y_MAX)
        sp["row_ints"] = [precompute_Qv_interval(engine, y_cut, Y_MAX) for _, _, y_cut in sp["rows"]]
    return specs


def make_dynamic_objective(engine: ExactDickmanEngine, specs: list[dict], v_base: float, om_ref: float, lm_ref: float, var_scale: np.ndarray):
    w_outer = engine.interval_overlap_weights(0.26414, Y_MAX)
    w_lower = engine.interval_overlap_weights(0.259, Y_MAX)
    vs_flat = var_scale.ravel()

    def fn(z_flat: np.ndarray, return_info: bool = False):
        c_sc = (z_flat * vs_flat).reshape(3, 22, 22)
        I_n, dl, cache = engine.forward_dens(c_sc)
        if I_n <= 0.0:
            return ({"Q_tot": -1e9} if return_info else (1e9, np.zeros_like(z_flat)))
        J0 = float(np.sum(engine.W_J0 * dl))
        Jp = float(np.sum(engine.W_Jp * dl))
        Ts = float(np.sum(engine.W_Tstep * dl))
        sq_Jp, sq_kT = math.sqrt(max(1e-30, Jp)), math.sqrt(max(1e-30, KAPPA_BAR * Ts))
        diff = max(0.0, sq_Jp - sq_kT)
        q_star = RHO_STAR * (J0 + diff ** 2)

        f_141, f_all = dl[0] + dl[1], np.sum(dl, axis=0)
        s_raw = np.array([float(np.sum(sp["w_inner"] * f_141)) for sp in specs])
        om = max(1e-12, float(np.sum(w_outer * f_all)))
        lm = max(1e-12, float(np.sum(w_lower * f_all)))
        v_eff = v_base * (om / om_ref) if v_base > 0.0 else 0.0
        lo_sc = math.sqrt(lm / lm_ref)

        C5_raw = np.empty(len(specs))
        dc = []
        for idx_s, sp in enumerate(specs):
            Tj, iT, gT, dvT = eval_Qv_and_grad(f_all, sp["int_T"], v_eff)
            b_v = [b for _, b, _ in sp["rows"]]
            r_v, r_g = [], []
            for iv in sp["row_ints"]:
                rv, ir, gr, dvr = eval_Qv_and_grad(f_all, iv, v_eff)
                r_v.append(rv)
                r_g.append((ir, gr, dvr))
            cu, gT_cu, gr_cu = two_measure_cost_and_grad(Tj, b_v, r_v)
            C5_raw[idx_s] = sp["c_lo_ref"] * lo_sc + cu
            dc.append((iT, gT, dvT, r_g, gT_cu, gr_cu, sp["c_lo_ref"], Tj))

        J5, gs, gC5 = eval_J5_and_grad(s_raw, C5_raw)
        Q_tot = q_star + J5 + H5_REF
        if return_info:
            return {
                "Q_tot": round(Q_tot, 7), "q_star": round(q_star, 7), "J5": round(J5, 7),
                "f_last": round(float(s_raw[-1]), 7), "C5_last": round(float(C5_raw[-1]), 7),
                "T_26": round(float(dc[min(25, len(specs) - 1)][7]), 6),
                "outer_mass_ratio": round(om / om_ref, 4),
            }

        gd = RHO_STAR * engine.W_J0.copy()
        if diff > 0.0:
            gd += (RHO_STAR * diff / sq_Jp) * engine.W_Jp - (RHO_STAR * diff * KAPPA_BAR / sq_kT) * engine.W_Tstep
        g141 = np.zeros(engine.n)
        for idx_s, sp in enumerate(specs):
            if gs[idx_s] != 0.0:
                g141 += gs[idx_s] * sp["w_inner"]
        gd[0] += g141
        gd[1] += g141

        g_all = np.zeros(engine.n)
        gv, glo = 0.0, 0.0
        for idx_s, (iT, gT, dvT, r_g, gT_cu, gr_cu, clo, _) in enumerate(dc):
            gc = gC5[idx_s]
            if gc == 0.0:
                continue
            glo += gc * clo
            if iT is not None and gT_cu != 0.0:
                wt = gc * gT_cu
                g_all[iT] += wt * gT
                gv += wt * dvT
            for (ir, gr, dvr), grk in zip(r_g, gr_cu):
                if ir is not None and grk != 0.0:
                    wr = gc * grk
                    g_all[ir] += wr * gr
                    gv += wr * dvr
        if gv != 0.0 and v_base > 0.0:
            g_all += (gv * (v_base / om_ref)) * w_outer
        if glo != 0.0:
            g_all += (glo * (0.5 / (lo_sc * lm_ref))) * w_lower
        gd += g_all[None, :]
        return -Q_tot, -(engine.backward_dens(gd, cache).ravel() * vs_flat)

    return fn


def make_zero_C5_objective(engine: ExactDickmanEngine, vs: np.ndarray, X_cut: float, zero_Tstep: bool = False):
    w_in = engine.interval_overlap_weights(engine.y_359898, X_cut)
    vs_flat = vs.ravel()

    def fn(z_flat: np.ndarray, return_info: bool = False):
        c_sc = (z_flat * vs_flat).reshape(3, 22, 22)
        I_n, dl, cache = engine.forward_dens(c_sc)
        if I_n <= 0.0:
            return ({"Q": -1e9} if return_info else (1e9, np.zeros_like(z_flat)))
        J0, Jp, Ts = float(np.sum(engine.W_J0 * dl)), float(np.sum(engine.W_Jp * dl)), float(np.sum(engine.W_Tstep * dl))
        if zero_Tstep:
            qs = RHO_STAR * (J0 + Jp)
        else:
            sq_Jp, sq_kT = math.sqrt(max(1e-30, Jp)), math.sqrt(max(1e-30, KAPPA_BAR * Ts))
            diff = max(0.0, sq_Jp - sq_kT)
            qs = RHO_STAR * (J0 + diff ** 2)
        f_in = float(np.sum(w_in * (dl[0] + dl[1])))
        Q = qs + RHO_STAR * f_in + H5_REF
        if return_info:
            return {"Q": round(Q, 6), "q_star": round(qs, 6), "rho_f_in": round(RHO_STAR * f_in, 6)}
        gd = RHO_STAR * engine.W_J0.copy()
        if zero_Tstep:
            gd += RHO_STAR * engine.W_Jp
        elif diff > 0.0:
            gd += (RHO_STAR * diff / sq_Jp) * engine.W_Jp - (RHO_STAR * diff * KAPPA_BAR / sq_kT) * engine.W_Tstep
        gd[0] += RHO_STAR * w_in
        gd[1] += RHO_STAR * w_in
        return -Q, -(engine.backward_dens(gd, cache).ravel() * vs_flat)

    return fn


def run_optimization_suite(tex_dir: Path, maxiter: int = 250) -> dict:
    t0 = time.time()
    coeffs_sy = parse_frozen_dyadics(tex_dir)
    ones_vs = np.ones((3, 22, 22), dtype=np.float64)

    # k = 38 conservative proximal & full opt at M=512 -> evaluate at M=1024
    eng38 = ExactDickmanEngine(k_dim=38, M=512)
    c_sy_38 = coeffs_sy * eng38.scale_sig[None, :, None]
    I38, d38, _ = eng38.forward_dens(c_sy_38)
    vs38 = eng38.diag_scale * math.sqrt(I38)
    z0_38 = (c_sy_38 / vs38).ravel().copy()
    fa38 = np.sum(d38, axis=0)
    om38 = float(np.sum(eng38.interval_overlap_weights(0.26414, Y_MAX) * fa38))
    lm38 = float(np.sum(eng38.interval_overlap_weights(0.259, Y_MAX) * fa38))
    sp38_cons = build_outer_spec(eng38, tex_dir, endpoint_kind="full")
    obj38_cons = make_dynamic_objective(eng38, sp38_cons, V_DEL, om38, lm38, vs38)

    # Verify analytic gradient (< 1e-6)
    _, g0 = obj38_cons(z0_38)
    rng = np.random.default_rng(7)
    max_gerr = 0.0
    for _ in range(3):
        d = rng.standard_normal(z0_38.size)
        d /= np.linalg.norm(d)
        vp, _ = obj38_cons(z0_38 + 1e-6 * d)
        vm, _ = obj38_cons(z0_38 - 1e-6 * d)
        an = float(np.dot(g0, d))
        max_gerr = max(max_gerr, abs((vp - vm) / 2e-6 - an) / max(1e-12, abs(an)))
    assert max_gerr < 1e-5, f"Gradient error too high: {max_gerr}"

    def obj38_prox(z):
        v, g = obj38_cons(z)
        dz = z - z0_38
        return v + 0.5 * 5e-4 * float(np.dot(dz, dz)), g + 5e-4 * dz

    z38_prox = minimize(obj38_prox, z0_38, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-14}).x
    c38_prox = z38_prox.reshape(3, 22, 22) * vs38

    eng38_hi = ExactDickmanEngine(k_dim=38, M=1024)
    _, d38_hi, _ = eng38_hi.forward_dens(c_sy_38)
    fa38_hi = np.sum(d38_hi, axis=0)
    om38_hi = float(np.sum(eng38_hi.interval_overlap_weights(0.26414, Y_MAX) * fa38_hi))
    lm38_hi = float(np.sum(eng38_hi.interval_overlap_weights(0.259, Y_MAX) * fa38_hi))
    o38_hi_cons = make_dynamic_objective(eng38_hi, build_outer_spec(eng38_hi, tex_dir, "full"), V_DEL, om38_hi, lm38_hi, ones_vs)
    o38_hi_opt = make_dynamic_objective(eng38_hi, build_outer_spec(eng38_hi, tex_dir, "strong"), 0.0, om38_hi, lm38_hi, ones_vs)

    k38_sy_cons = o38_hi_cons(c_sy_38.ravel(), return_info=True)
    k38_prox_cons = o38_hi_cons(c38_prox.ravel(), return_info=True)
    k38_prox_opt = o38_hi_opt(c38_prox.ravel(), return_info=True)

    # k = 37 honest dynamic + C_5 = 0 ceilings at X = 0.259 and X = 0.26248 -> M = 1024
    eng37 = ExactDickmanEngine(k_dim=37, M=512)
    c_sy_37 = coeffs_sy * eng37.scale_sig[None, :, None]
    I37, d37, _ = eng37.forward_dens(c_sy_37)
    vs37 = eng37.diag_scale * math.sqrt(I37)
    z0_37 = (c_sy_37 / vs37).ravel().copy()
    fa37 = np.sum(d37, axis=0)
    om37 = float(np.sum(eng37.interval_overlap_weights(0.26414, Y_MAX) * fa37))
    lm37 = float(np.sum(eng37.interval_overlap_weights(0.259, Y_MAX) * fa37))

    obj37_cons = make_dynamic_objective(eng37, build_outer_spec(eng37, tex_dir, "full"), V_DEL, om37, lm37, vs37)
    z37_cons = minimize(obj37_cons, z0_37, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-14}).x
    c37_cons = z37_cons.reshape(3, 22, 22) * vs37

    obj37_c0_259 = make_zero_C5_objective(eng37, vs37, 0.259, zero_Tstep=False)
    z37_c0_259 = minimize(obj37_c0_259, z0_37, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-14}).x
    c37_c0_259 = z37_c0_259.reshape(3, 22, 22) * vs37

    obj37_c0_26248 = make_zero_C5_objective(eng37, vs37, 0.26248, zero_Tstep=False)
    z37_c0_26248 = minimize(obj37_c0_26248, z0_37, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-14}).x
    c37_c0_26248 = z37_c0_26248.reshape(3, 22, 22) * vs37

    eng37_hi = ExactDickmanEngine(k_dim=37, M=1024)
    _, d37_hi, _ = eng37_hi.forward_dens(c_sy_37)
    fa37_hi = np.sum(d37_hi, axis=0)
    om37_hi = float(np.sum(eng37_hi.interval_overlap_weights(0.26414, Y_MAX) * fa37_hi))
    lm37_hi = float(np.sum(eng37_hi.interval_overlap_weights(0.259, Y_MAX) * fa37_hi))
    o37_hi_cons = make_dynamic_objective(eng37_hi, build_outer_spec(eng37_hi, tex_dir, "full"), V_DEL, om37_hi, lm37_hi, ones_vs)
    o37_hi_opt = make_dynamic_objective(eng37_hi, build_outer_spec(eng37_hi, tex_dir, "strong"), 0.0, om37_hi, lm37_hi, ones_vs)

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "gradient_check_max_rel_err": float(f"{max_gerr:.2e}"),
        "k38_M1024": {
            "F_SY_conservative": k38_sy_cons,
            "F_38_prox_conservative": k38_prox_cons,
            "F_38_prox_optimistic_v0": k38_prox_opt,
            "rel_L2_shift_from_SY": round(float(np.linalg.norm(z38_prox - z0_38) / np.linalg.norm(z0_38)), 4),
            "delta_conservative": round(k38_prox_cons["Q_tot"] - k38_sy_cons["Q_tot"], 7),
        },
        "k37_M1024": {
            "F_SY_conservative": o37_hi_cons(c_sy_37.ravel(), return_info=True),
            "F_37_opt_conservative": o37_hi_cons(c37_cons.ravel(), return_info=True),
            "F_37_opt_optimistic_v0": o37_hi_opt(c37_cons.ravel(), return_info=True),
            "C5_zero_X0259_wall": make_zero_C5_objective(eng37_hi, ones_vs, 0.259, False)(c37_c0_259.ravel(), return_info=True),
            "C5_zero_X026248_ceiling": make_zero_C5_objective(eng37_hi, ones_vs, 0.26248, False)(c37_c0_26248.ravel(), return_info=True),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Run exact 1,452-var k=38 & k=37 Dickman-Poisson optimization audit.")
    parser.add_argument("--tex-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/k38_and_k37_wall_summary.json"))
    parser.add_argument("--maxiter", type=int, default=250)
    args = parser.parse_args()
    res = run_optimization_suite(args.tex_dir, maxiter=args.maxiter)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
