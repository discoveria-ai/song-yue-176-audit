#!/usr/bin/env python3
"""T5 / V3 couche 2 : réassemblage EXACT (Fractions) depuis les intermédiaires imprimés.

Étiquette : "réassemblage exact depuis intermédiaires imprimés" (PAS "régénéré depuis les définitions").
Source : 94_proof_d.tex (TeX arXiv:2612.03693), lem:her_nested_credit_endpoints, lem:her_signed_annulus,
         lem:her_base_square, lem:her_five_endpoints.
Usage : python T5_layer2_reassembly.py <dossier_tex>
"""
import sys, re
from fractions import Fraction as Fr
from math import isqrt

TEX = sys.argv[1].rstrip("/") + "/94_proof_d.tex"
L = open(TEX, encoding="utf8").read().split("\n")


def rows(a, b, ncols):
    """lignes a..b (1-indexées incluses) de forme 'j & n1 & n2 ...' -> liste de listes d'int."""
    out = []
    for ln in L[a - 1:b]:
        nums = re.findall(r"-?\d+", ln.split("\\\\")[0].replace("$", ""))
        if len(nums) >= ncols:
            out.append([int(x) for x in nums[:ncols]])
    return out


def ceil_sqrt_grid(y, den=10**18):
    """s(y) = 10^-18 * ceil(10^18 sqrt y), y Fraction >= 0, exact."""
    if y <= 0:
        return Fr(0)
    # smallest integer k with k^2 >= y*den^2
    t = y * den * den
    k = isqrt(t.numerator // t.denominator)
    while Fr(k * k) < t:
        k += 1
    while k > 0 and Fr((k - 1) ** 2) >= t:
        k -= 1
    return Fr(k, den)


rho = Fr(2624989, 10**7)
b = Fr(93, 100)
V = Fr("0.000016238421666689")
n_i = [8, 12, 14, 15, 16]
v = [Fr(n * 1, 16) * V for n in n_i]       # v_1..v_5
v_prev = [Fr(0)] + v[:-1]                   # v_0..v_4

# ---------- 2a : crédits J_i et H_i (formule hull) ----------
def hull_credit(S, C):
    """S[j], C[j] Fractions (j=0..n-1). Renvoie J = rho * sum(...), non arrondi, formule de lem:her_nested_credit_endpoints."""
    n = len(S)
    s = []
    m = Fr(-1)
    for x in S:
        m = max(m, x)
        s.append(m)
    c = [None] * n
    m = None
    for j in range(n - 1, -1, -1):
        sq = C[j] ** 2
        m = sq if m is None else min(m, sq)
        c[j] = m
    pts = [(Fr(0), Fr(0), -1)] + [(c[j], s[j], j) for j in range(n)]
    # égalité d'abscisse : garder le dernier
    dedup = []
    for p in pts:
        if dedup and dedup[-1][0] == p[0]:
            dedup[-1] = p
        else:
            dedup.append(p)
    # enveloppe concave supérieure (chaîne monotone)
    hullp = []
    for p in dedup:
        while len(hullp) >= 2:
            (x1, y1, _), (x2, y2, _) = hullp[-2], hullp[-1]
            if (y2 - y1) * (p[0] - x1) <= (p[1] - y1) * (x2 - x1):
                hullp.pop()   # le point du milieu est sous ou sur la corde
            else:
                break
        hullp.append(p)
    w = [Fr(0)] * (n + 1)
    for a, bb in zip(hullp[:-1], hullp[1:]):
        d = (bb[1] - a[1]) / (bb[0] - a[0])
        # k = plus grand entier avec B k^2 <= 10^8 A
        A, B = d.numerator, d.denominator
        k = isqrt(10**8 * A // B)
        while B * (k + 1) ** 2 <= 10**8 * A:
            k += 1
        while B * k * k > 10**8 * A:
            k -= 1
        wj = Fr(max(k - 10**4, 0), 10**4)
        for j in range(a[2] + 1, bb[2] + 1):
            w[j] = wj
    t = [wj / (1 + wj) for wj in w]
    tot = Fr(0)
    for j in range(n):
        tot += (t[j] - t[j + 1]) * s[j] - (w[j] - w[j + 1]) * c[j]
    return rho * tot, len(hullp) - 1


def floor_unit(x, u):
    """floor(x / u) pour Fractions."""
    q = x / u
    return q.numerator // q.denominator


report = []
ok_all = True

# S_j : lignes 4036-4048, deux blocs (j, X, S, j, X, S)
raw = []
for ln in L[4035:4048]:
    cells = [c for c in ln.replace("\\\\", "").split("&")]
    if len(cells) == 6:
        raw.append(cells)
S_in = {}
for cells in raw:
    S_in[int(cells[0])] = int(re.findall(r"\d+", cells[2])[-1])
    S_in[int(cells[3])] = int(re.findall(r"\d+", cells[5])[-1])
assert sorted(S_in) == list(range(1, 27)), sorted(S_in)
S_in_f = [Fr(S_in[j], 10**22) for j in range(1, 27)]
Cin = {}
for r in rows(4058, 4070, 6) + rows(4078, 4091, 6):
    Cin[r[0]] = r[1:6]
assert sorted(Cin) == list(range(1, 27))

# S^h, C^h : excluded-root
Sh = {r[0]: r[1:6] for r in rows(4117, 4132, 6)}
Ch = {r[0]: r[1:6] for r in rows(4140, 4155, 6)}
assert sorted(Sh) == list(range(1, 17)) and sorted(Ch) == list(range(1, 17))

printed = {r[0]: (r[1], r[2]) for r in rows(3996, 4000, 3)}
print("== 2a : crédits J_i (26 tests internes) et H_i (16 racines exclues) ==")
print("  i | J_i recalculé(1e-18) | imprimé | écart | H_i recalculé(1e-15) | imprimé | écart")
J_re, H_re = {}, {}
for i in range(1, 6):
    Jv, nseg = hull_credit(S_in_f, [Fr(Cin[j][i - 1], 10**15) for j in range(1, 27)])
    Hv, nseg2 = hull_credit([Fr(Sh[j][i - 1], 10**22) for j in range(1, 17)],
                            [Fr(Ch[j][i - 1], 10**18) for j in range(1, 17)])
    Jint = floor_unit(Jv, Fr(1, 10**18))
    Hint = floor_unit(Hv, Fr(1, 10**15))
    J_re[i], H_re[i] = Jint, Hint
    dJ = Jint - printed[i][0]
    dH = Hint - printed[i][1]
    print(f"  {i} | {Jint} | {printed[i][0]} | {dJ:+d} | {Hint} | {printed[i][1]} | {dH:+d}   (segments hull: {nseg},{nseg2})")
    ok_all &= (dJ == 0 and dH == 0)

# ---------- 2b : p0_i, A_i, D_i ----------
# constantes en 1e-24
def U24(x):
    return Fr(x, 10**24)

c_lo = U24(-45437678264780900000000)
d_lo = U24(2221166098935580000000)
cp = U24(642732186397733476217)
A_g_t = U24(4330375290317357000000)
c_o = U24(-45725921114296500000000)
d_o = U24(2858629491915820000000)
g = U24(193125219761527292)
f_g = U24(54439916431238522346)
g_o = U24(181932946510236705)
g_n = U24(452804311758783793)
t_c = U24(97680186585622368000000)
k_c = U24(7384023917927689000000)
k_F = U24(18803933982473644288062)
k_G = U24(820619573646711392702)
LY = Fr("1.83798368")
Lam = Fr("3.926265")
J0m, Jpm, Jpp = Fr("3.761461815464"), Fr("0.026929008632"), Fr("0.026929008664")

f_o = 135 * sum(Fr(x) for x in ["0.000000001134642", "0.000000708892632", "0.000000016685877962",
                                "0.000001823079606", "0.000006100355868", "0.000000074498543486"])
f_n = sum(Fr(x) for x in ["0.000000085274201", "0.000006533876105", "0.000007879338714",
                          "0.000016646529423", "0.000000421836289093", "0.000013299308095601"])
CF = {1: 28022816230219132471, 2: 32364688279389911276, 3: 34220838379480567365, 4: 35093226302751332113, 5: 35885038959795105983}
CG = {1: 10357117702397961581, 2: 10681558382449560190, 3: 10819274751024944790, 4: 10883862280109025525, 5: 10946033765466909352}
XT_low = {1: 140755313164151445647, 2: 142918345320620491537, 3: 143867896993591309559, 4: 144318259894140794363, 5: 144754505263583615917}
K_up = {1: 50189597341127000000, 2: 50664139231452000000, 3: 50874709815216000000, 4: 50975067369519000000, 5: 51072578694450000000}

N0 = rho * (J0m + Jpm) + 2 * b * c_lo + b * b * d_lo
U_n = ceil_sqrt_grid(f_n) + b * ceil_sqrt_grid(g_n)
U_o = ceil_sqrt_grid(f_o) + b * ceil_sqrt_grid(g_o)
A_g = ceil_sqrt_grid(cp * 0 + Fr(A_g_t))     # A_g = s(d_+) ; la table donne directement A_g (voir note)
# NB : le TeX définit A_g := s(d_+) et la table donne "A_g" = 4,330375290317357e-3 déjà arrondi : on prend la valeur imprimée.
A_g = A_g_t
s_g = ceil_sqrt_grid(g)

p0 = {}
Dv = {}
Ai = {}
print("\n== 2b : p_{0,i}, A_i, D_i recalculés depuis les constantes imprimées (1e-24) ==")
pr = {r[0]: r[1:4] for r in rows(3967, 3971, 4)}
for i in range(1, 6):
    vi = v[i - 1]
    s_vi = ceil_sqrt_grid(vi)
    X_i = k_c * 0 + (k_c)  # placeholder, remplacé juste dessous
    # X_i = k (t + s(L(Y)) s(v_i)) avec k = 'k' imprimé, t imprimé
    X_i = k_c * (t_c + ceil_sqrt_grid(LY) * s_vi)
    T_i = ceil_sqrt_grid((ceil_sqrt_grid(Jpp) + b * A_g) ** 2 + U_o ** 2 / rho) + ceil_sqrt_grid(Lam) * (s_vi + b * s_g)
    p0_i = N0 - U_n ** 2 - 2 * (U24(CF[i]) + b * U24(CG[i]) + b * s_g * (k_F + b * k_G)) - 2 * rho * X_i * T_i
    A_i = 2 * rho * (U24(XT_low[i]) - U24(K_up[i]))
    sg_fg = ceil_sqrt_grid(g * f_g)
    corr = 2 * b * (c_o + sg_fg) + b * b * d_o
    D_i = Fr(-((-(10**15) * (1 - v_prev[i - 1] + corr)).__floordiv__(1)), 10**15) if False else None
    x = (1 - v_prev[i - 1] + corr) * 10**15
    D_i = Fr(-(-x.numerator // x.denominator), 10**15)
    p0[i], Ai[i], Dv[i] = p0_i, A_i, D_i
    p0_int = floor_unit(p0_i, Fr(1, 10**19))
    A_int = floor_unit(A_i, Fr(1, 10**19))
    D_int = floor_unit(D_i, Fr(1, 10**15))
    print(f"  i={i}: p0 recalculé={p0_int} imprimé={pr[i][0]} écart={p0_int - pr[i][0]:+d} (1e-19)")
    print(f"       A  recalculé={A_int} imprimé={pr[i][1]} écart={A_int - pr[i][1]:+d} (1e-19)")
    print(f"       D  recalculé={D_int} imprimé={pr[i][2]} écart={D_int - pr[i][2]:+d} (1e-15)")
    ok_all &= (p0_int == pr[i][0] and A_int == pr[i][1] and D_int == pr[i][2])
    print(f"       s(g f_g) = {float(sg_fg):.18f}  correction = {float(corr):.21f}")

# ---------- 2c : assemblage final avec les J,H recalculés ----------
print("\n== 2c : quotient final avec J_i, H_i recalculés et p0_i, A_i, D_i recalculés ==")
best = None
for i in range(1, 6):
    # unités : N = p0 + A + J + H en valeur exacte, D arrondi 1e-15 (déjà exact)
    N = floor_unit(p0[i], Fr(1, 10**19)) * Fr(1, 10**19) + floor_unit(Ai[i], Fr(1, 10**19)) * Fr(1, 10**19) \
        + J_re[i] * Fr(1, 10**18) + H_re[i] * Fr(1, 10**15)
    q = N / Dv[i]
    print(f"  i={i}: N={float(N):.18f} D={float(Dv[i]):.15f} N/D-1={float(q - 1):.9e}")
    best = q if best is None or q < best else best
print(f"  min = {float(best - 1):.9e} ; papier : 5.9356864e-08 ; strict > : {best - 1 > Fr('0.000000059356864')}")
print("\nTOUT CONFORME (exact aux entiers imprimés) :", ok_all)
