# T5 couche 3 (partie locale, bornée) : inventaire exact des constantes publiées du profil gelé.
# Usage : python -I -X utf8 T5_layer3_inventory.py <dossier_tex>
import re, sys, os
from fractions import Fraction as F

d = sys.argv[1]
src = open(os.path.join(d, "93_proof_c.tex"), encoding="utf8").read()
row = re.compile(r"^(\d+) & (\d+) & (-?\d+) & (-?\d+) & (-?\d+) & (-?\d+) & (-?\d+) & (-?\d+) \\\\$", re.M)
rows = [tuple(map(int, m.groups())) for m in row.finditer(src)]
print("lignes dyadiques (s,j,m1,e1,m2,e2,m3,e3) :", len(rows), "(attendu 22 x 22 = 484)")
keys = {(r[0], r[1]) for r in rows}
print("couples (s,j) distincts :", len(keys), "; s in", min(r[0] for r in rows), "..", max(r[0] for r in rows),
      "; j in", min(r[1] for r in rows), "..", max(r[1] for r in rows))
complete = all((s, j) in keys for s in range(22) for j in range(22))
print("grille complète 22x22 :", complete, "; coefficients =", 3 * len(rows), "(attendu 1452)")
nz = sum(1 for r in rows for k in (2, 4, 6) if r[k] != 0)
print("coefficients non nuls :", nz)
# mantisses : tailles (bits) et exposants
mx = max(abs(r[k]) for r in rows for k in (2, 4, 6))
print("mantisse max : %d (%d bits) ; exposant min/max : %d / %d" % (
    mx, mx.bit_length(), min(r[k] for r in rows for k in (3, 5, 7)), max(r[k] for r in rows for k in (3, 5, 7))))
# 1er exemple cité par le papier : -1206650870225987 * 2^-45
r0 = [r for r in rows if r[0] == 0 and r[1] == 0][0]
print("exemple (0,0) m1,e1 =", r0[2], r0[3], "-> conforme au texte du lemme :", (r0[2], r0[3]) == (-1206650870225987, -45))

# Paramètres du profil gelé
N = 393216
S = F(1379373467, 1312494500)
h = S / N
rho = F(2624989, 10**7)
print("N =", N, "= 3*2^17 :", N == 3 * 2**17, "; h = S/N =", float(h))
l38 = F(3155293372280045, 288230376151711744)
print("l38 =", float(l38), "(dyadique 2^-58 :", 288230376151711744 == 2**58, ")")
# epsilon des cellules de Dickman : (1+eps)^38 - 1 < 117/1e17
eps = F(7315561, 238486908250530580736630)
b = (1 + eps) ** 38 - 1
print("eps =", float(eps), "; (1+eps)^38-1 =", float(b), "; < 117/1e17 :", b < F(117, 10**17))
# g(t) = (2659/25000)/(1+t/100) + (1-2659/25000)/(1+709t/4) : g(0)=1
g = lambda t: F(2659, 25000) / (1 + t / 100) + (1 - F(2659, 25000)) / (1 + F(709, 4) * t)
print("g(0) =", g(F(0)), "; g(1) =", float(g(F(1))))
# caps effectifs en h : 141720h, 177528h, 246256h ; en physique (x rho) pour comparaison à 0.49999
for c in (140306, 141720, 177528, 186253, 196608, 246256):
    print("cap %d : cap*h = %.9f ; cap*Delta (physique) = %.9f" % (c, float(c * h), float(c * h * rho)))
# fenêtres de shell : r_max cohérent avec n = N - 38 = 393178
print("n = N-38 =", N - 38, "; r_max outer 393177 = n-1 :", 393177 == N - 38 - 1)
# dénombrements de signatures
sig = [(), (2,), (3,), (4,), (2, 2), (5,), (2, 3), (6,), (2, 4), (3, 3), (2, 2, 2), (7,), (2, 5), (3, 4), (2, 2, 3),
       (8,), (2, 6), (3, 5), (4, 4), (2, 2, 4), (2, 3, 3), (2, 2, 2, 2)]
print("signatures :", len(sig), "; somme(e)-|sigma| max :", max(sum(s) - len(s) for s in sig))
# sous-multi-ensembles avec multiplicités (papier : 75 termes, 52 paires (tau,e), 22 signatures)
from itertools import product
from collections import Counter
from math import comb
terms = 0
pairs = set()
for s in sig:
    cs = Counter(s)
    keysl = sorted(cs)
    for ms in product(*[range(cs[k] + 1) for k in keysl]):
        alpha = tuple(k for k, m in zip(keysl, ms) for _ in range(m))
        tau = tuple(sorted((cs - Counter(alpha)).elements()))
        terms += 1
        pairs.add((tau, sum(alpha)))
print("termes de scission (sigma,alpha) :", terms, "(papier : 75) ; paires (tau,e) :", len(pairs), "(papier : 52) ;",
      "tau distincts :", len({p[0] for p in pairs}), "(papier : 22) ; exposants e :", sorted({p[1] for p in pairs}),
      "(papier 0,2..8)")
