#!/usr/bin/env python3
"""
Exact Upper-Band Price-Ladder Dissection, 31-Row Moving-Row Calibration,
and L(b) / Forward E' Boundary Audit for Song-Yue arXiv:2612.03693.

Reproduces:
  1. Exact two-measure Cauchy-Schwarz upper-band costs C_upper and J_5 = 0.00557949
     from 94_proof_d.tex (Lemma app:hereditary:price-assembly).
  2. Exact counterfactual attribution of J_5 across the L(b) -> F -> E -> B ladder.
  3. Exact calibration of the 31-row moving-row table (80_proof.tex L2762-2780) to
     -23/3,600,000 on row 19 (L2903).
  4. Exact hard-wall proof for L(b) (M = 2a - 1 + 0.2535 = 0.1103 => t <= 0.532036,
     80_proof.tex L2697-2699) and refutation of Forward E' at t = 0.5340, d = 6.4e-5
     (fails 80_proof.tex L2650 and L2655 against 1 - 4a/3 > 0.4184 at L2016).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

from audit_sieve.dickman_engine import RHO_STAR, Y_MAX

# Exact 31-row affine moving-row table (n, nA, nB, nC, nD, nE) from 80_proof.tex L2762-2780
MOVING_ROWS_31 = [
    (2, -2, 1, 3, 1, 0),
    (2, -2, 2, 3, 0, 0),
    (12, -7, 5, 11, 2, 0),
    (6, -3, 2, 5, 0, 0),
    (12, -7, 4, 12, 0, 0),
    (24, -13, 9, 22, 0, 0),
    (36, -20, 11, 38, -6, 0),
    (36, -17, 8, 36, -12, 0),
    (252, -140, 92, 259, -35, 7),
    (252, -119, 71, 245, -77, 7),
    (12, -7, 7, 11, 1, 0),
    (12, -6, 6, 10, -1, 0),
    (12, -7, 6, 12, -1, 0),
    (24, -13, 13, 22, -2, 0),
    (36, -20, 17, 38, -9, 0),
    (36, -17, 14, 36, -15, 0),
    (252, -140, 134, 259, -56, 7),
    (252, -119, 113, 245, -98, 7),
    (12, -7, 5, 11, 2, -2),
    (36, -20, 11, 38, -6, 6),
    (36, -17, 8, 36, -12, 12),
    (252, -140, 92, 259, -35, 42),
    (252, -119, 71, 245, -77, 84),
    (12, -7, 7, 11, 1, -1),
    (12, -6, 6, 10, -1, 1),
    (12, -7, 6, 12, -1, 1),
    (24, -13, 13, 22, -2, 2),
    (36, -20, 17, 38, -9, 9),
    (36, -17, 14, 36, -15, 15),
    (252, -140, 134, 259, -56, 63),
    (252, -119, 113, 245, -98, 105),
]


def parse_song_yue_tables(tex_dir: Path):
    """Parse T_j, (j, test, b, r), S_j, and C_{5,j} from 94_proof_d.tex."""
    lines = (Path(tex_dir) / "94_proof_d.tex").read_text(encoding="utf-8").splitlines()
    T = {}
    for line in lines[2650:2665]:
        for j_s, val_s in re.findall(r"(\d+)\s*&\s*(\d{15,})", line):
            T[int(j_s)] = int(val_s) * 1e-24

    tests = {j: [] for j in range(1, 27)}
    for line in lines[2665:2846]:
        m = re.match(r"^\s*(\d+)\s*&\s*([A-Z0-9]+)\s*&\s*(\d+)\s*&\s*(\d+)\s*\\\\", line)
        if m:
            tests[int(m.group(1))].append((m.group(2), int(m.group(3)) * 1e-24, int(m.group(4)) * 1e-24))

    S = {}
    for line in lines[4034:4050]:
        for j_s, val_s in re.findall(r"(\d+)\s*&\s*\$[^$]+\$\s*&\s*(\d{15,})", line):
            S[int(j_s)] = int(val_s) * 1e-22

    C5 = {}
    for line in lines[4055:4092]:
        m = re.match(r"^\s*(\d+)\s*&\s*(\d+)\s*&\s*(\d+)\s*&\s*(\d+)\s*&\s*(\d+)\s*&\s*(\d+)\s*\\\\", line)
        if m:
            C5[int(m.group(1))] = int(m.group(6)) * 1e-15

    assert len(T) == 26 and len(S) == 26 and len(C5) == 26
    return T, tests, S, C5


def parse_upper_band_endpoints(tex_dir: Path):
    """Parse exact outer endpoints Q_j, L_1..L_4, C_1..C_5, F, E from 80_proof.tex."""
    lines = (Path(tex_dir) / "80_proof.tex").read_text(encoding="utf-8").splitlines()

    def parse_ep(tok: str) -> float:
        tok = tok.strip()
        return Y_MAX if tok in ("*", "$*$") else int(tok) * 1e-6

    Q_floor = {}
    for line in lines[2217:2244]:
        parts = [p.strip() for p in line.replace("\\\\", "").split("&")]
        if len(parts) >= 3 and parts[0].isdigit():
            Q_floor[int(parts[0])] = int(parts[2]) * 1e-6

    L_ep = {j: {} for j in range(1, 27)}
    C_ep = {j: {} for j in range(1, 27)}
    for line in lines[2255:2334]:
        parts = [p.strip() for p in line.replace("\\\\", "").split("&")]
        if len(parts) == 11 and parts[0].isdigit() and parts[1] in ("full", "weak", "strong"):
            j, mode = int(parts[0]), parts[1]
            L_ep[j][mode] = [parse_ep(parts[k]) for k in range(2, 6)]
            C_ep[j][mode] = [parse_ep(parts[k]) for k in range(6, 11)]

    FE_ep = {j: {} for j in range(1, 27)}
    for line in lines[2350:2372]:
        parts = [p.strip() for p in line.replace("\\\\", "").split("&")]
        if len(parts) == 5 and parts[0].isdigit() and parts[1] in ("F", "E"):
            FE_ep[int(parts[0])][parts[1]] = {
                "full": parse_ep(parts[2]), "weak": parse_ep(parts[3]), "strong": parse_ep(parts[4])
            }
    return Q_floor, L_ep, C_ep, FE_ep


def two_measure_cost(T_tot: float, rows: list[tuple[str, float, float]]) -> float:
    """Exact two-measure Cauchy-Schwarz pooled-block upper bound (94_proof_d.tex L3546)."""
    pts = [(0.0, T_tot)]
    for _, b, r in rows:
        pts.append((b, min(r, T_tot)))
    pts.sort(key=lambda x: x[0])
    clean = [pts[0]]
    for b, r in pts[1:]:
        if r < clean[-1][1] - 1e-30:
            clean.append((b, r))
    blocks = []
    for k in range(1, len(clean)):
        d = clean[k][0] - clean[k - 1][0]
        m = clean[k - 1][1] - clean[k][1]
        if d <= 0.0 and m <= 0.0:
            continue
        blocks.append([d, m])
        while len(blocks) >= 2:
            d1, m1 = blocks[-2]
            d2, m2 = blocks[-1]
            if m1 * d2 < m2 * d1:
                blocks[-2] = [d1 + d2, m1 + m2]
                blocks.pop()
            else:
                break
    return sum(math.sqrt(max(0.0, d * m)) for d, m in blocks)


def eval_J5(S_dict: dict[int, float], C_dict: dict[int, float]) -> float:
    """Exact upper-concave-hull credit J_5 from S_j and C_j."""
    js = sorted(S_dict.keys())
    s_arr, cur_s = [], 0.0
    for j in js:
        cur_s = max(cur_s, S_dict[j])
        s_arr.append(cur_s)
    c_arr = [0.0] * len(js)
    cur_c = float("inf")
    for idx in range(len(js) - 1, -1, -1):
        cur_c = min(cur_c, C_dict[js[idx]] ** 2)
        c_arr[idx] = cur_c
    hull = [(0.0, 0.0)]
    for c, s in zip(c_arr, s_arr):
        if c == hull[-1][0]:
            hull[-1] = (c, max(hull[-1][1], s))
            continue
        while len(hull) >= 2:
            c0, s0 = hull[-2]
            c1, s1 = hull[-1]
            if (s1 - s0) * (c - c1) <= (s - s1) * (c1 - c0):
                hull.pop()
            else:
                break
        hull.append((c, s))
    return sum(
        RHO_STAR * ((math.sqrt(hull[i][1] - hull[i - 1][1]) - math.sqrt(hull[i][0] - hull[i - 1][0])) ** 2)
        for i in range(1, len(hull))
        if (hull[i][1] - hull[i - 1][1]) > (hull[i][0] - hull[i - 1][0]) > 0
    )


def run_upper_band_audit(tex_dir: Path) -> dict:
    """Run exact J_5 attribution, 31-row moving-row calibration, and L(b) / Forward E' wall checks."""
    T, tests, S, C5 = parse_song_yue_tables(tex_dir)
    J5_base = eval_J5(S, C5)
    C_lower = {j: C5[j] - two_measure_cost(T[j], tests[j]) for j in range(1, 27)}

    def eval_mod(mod_fn):
        C_new = {j: C_lower[j] + two_measure_cost(T[j], mod_fn(j, tests[j])) for j in range(1, 27)}
        val = eval_J5(S, C_new)
        return {"J5": round(val, 8), "delta_J5": round(val - J5_base, 8), "C5_26": round(C_new[26], 6)}

    # Counterfactuals on frozen (F, G_h)
    cf = {
        "baseline_J5_exact": round(J5_base, 8),
        "upper_fraction_j26_pct": round(100.0 * (C5[26] - C_lower[26]) / C5[26], 2),
        "eliminate_Balanced_B_via_E": eval_mod(
            lambda j, rows: [(n, b, 0.0 if n == "E" else r) for n, b, r in rows if n != "B"]
        ),
        "eliminate_E_and_B_via_F": eval_mod(
            lambda j, rows: [(n, b, 0.0 if n == "F" else r) for n, b, r in rows if n not in ("E", "B")]
        ),
        "zero_all_upper_band_cost_ceiling": {
            "J5": round(eval_J5(S, C_lower), 8),
            "delta_J5": round(eval_J5(S, C_lower) - J5_base, 8),
        },
    }

    # Exact 31-row moving-row calibration at 80_proof.tex L2730: z=0.532, ell=0.26742, g=0.428325, v=0.2636, d=0.0001
    z_cal, ell_cal, g_cal, v_cal, d_cal = 0.532, 0.26742, 0.428325, 0.2636, 0.0001
    m_cal = ell_cal - 1.0 + 2.0 * g_cal
    vals_31 = [
        max((nA + nB * m_cal + nC * z_cal + nD * v_cal + nE * dp) / denom for dp in (0.0, d_cal))
        for denom, nA, nB, nC, nD, nE in MOVING_ROWS_31
    ]
    worst_idx = max(range(len(vals_31)), key=lambda i: vals_31[i])
    worst_val = vals_31[worst_idx]
    expected_cal = -23.0 / 3600000.0

    # Exact L(b) wall from 80_proof.tex L2697-2699: a=0.4284, M=2a-1+0.2535=0.1103 => 8-5M-14t > 0 => t < 0.5320357
    a_Lb = 0.4284
    M_Lb = 2.0 * a_Lb - 1.0 + 0.2535
    t_Lb_hard_cap = (8.0 - 5.0 * M_Lb) / 14.0

    # Exact Forward E' refutation at t=0.5340, a=0.4361, I=0.3691, d=0.000064 (80_proof.tex L2016, L2650, L2655)
    t_ep, a_ep, I_ep, d_sy = 0.5340, 0.4361, 0.3691, 0.000064
    w_ep = (t_ep - 0.5) / 2.0
    m_L2650 = (I_ep - 0.25 - 7.0 * w_ep) - 2.0 * d_sy
    m_L2655 = (5.0 * a_ep - 1.5 - 40.0 * w_ep) / 16.0 - d_sy
    a_max_L2016 = 0.75 * (1.0 - 0.4184)  # 0.43620
    t_max_at_d_sy = 0.5 + (5.0 * a_max_L2016 - 1.5 - 16.0 * d_sy) / 20.0

    return {
        "counterfactual_J5_attribution": cf,
        "moving_rows_31_calibration": {
            "row_count": len(MOVING_ROWS_31),
            "binding_row_1based": worst_idx + 1,
            "computed_power": round(worst_val, 10),
            "published_exact": round(expected_cal, 10),
            "exact_match": abs(worst_val - expected_cal) < 1e-12,
        },
        "Lb_hard_wall_L2697": {
            "a": a_Lb,
            "M_exact": round(M_Lb, 6),
            "t_hard_cap": round(t_Lb_hard_cap, 6),
        },
        "Forward_E_prime_refutation_at_d_64e6": {
            "params": {"t": t_ep, "a": a_ep, "I": I_ep, "d": d_sy},
            "L2650_margin_2d_lt_I_m025_m7w": round(m_L2650, 7),
            "L2655_margin_5a_m15_m40w_over16_gt_d": round(m_L2655, 8),
            "L2016_a_upper_bound": round(a_max_L2016, 6),
            "t_max_feasible_at_d_64e6": round(t_max_at_d_sy, 7),
            "verdict": "INFEASIBLE_AT_SY_WIDTH",
        },
    }
