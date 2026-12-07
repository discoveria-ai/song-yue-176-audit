# T5 couche 3, étape Dickman : masses de cellules par récurrence dirigée d'ordre 4, grille 2^-96, entiers exacts.
# Source : Lemme fourth-order-dickman-cell-integration (60_proof.tex l.156-254) et common-cap-norm-stability (l.289-335).
# Usage : python -I -X utf8 T5_layer3_dickman.py <out_dir> [cap ...]   (sans cap : les 10 caps du papier)
import sys, os, time, pickle
from fractions import Fraction as F
import numpy as np

K = 1 << 96
n = 393178
CAPS = [140306, 141720, 141724, 177528, 177542, 179967, 186253, 186491, 196608, 246256]


def cdiv(a, b):  # plafond, b > 0
    return -((-a) // b)


def dickman_cap(m):
    t0 = time.time()
    assert n < 3 * m
    L = [K] * (n + 1)
    U = [K] * (n + 1)
    err = cdiv(K, 30 * m ** 5)
    for j in range(m, n):
        an, ad = 6 * j - 1, 12 * j * j
        bn, bd = 6 * j + 7, 12 * (j + 1) ** 2
        if j >= 2 * m:
            eta = F(1, 12) * (F(1, (j + 1) * (j + 1 - m)) - F(1, j * (j - m)))
            eu = -((-eta.numerator * K) // eta.denominator)
            el = (eta.numerator * K) // eta.denominator
        else:
            eu = el = 0
        cup = cdiv(an * U[j - m], ad) + cdiv(bn * U[j + 1 - m], bd) + eu
        clo = (an * L[j - m]) // ad + (bn * L[j + 1 - m]) // bd + el
        L[j + 1] = max(0, L[j] - cup - err)
        U[j + 1] = min(K, U[j], U[j] - clo)
    # masses de cellules normalisées a_{m,j}
    lo = [K] * n
    up = [K] * n
    e4 = cdiv(K, 120 * m ** 4)
    for j in range(m, n):
        l = (L[j] + L[j + 1]) // 2 + (L[j + 1 - m]) // (12 * (j + 1)) - cdiv(U[j - m], 12 * j)
        u = cdiv(U[j] + U[j + 1], 2) + cdiv(U[j + 1 - m], 12 * (j + 1)) - (L[j - m]) // (12 * j) + e4
        lo[j] = max(0, min(K, l))
        up[j] = max(0, min(K, u))
    return L, U, lo, up, time.time() - t0


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    caps = [int(x) for x in sys.argv[2:]] or CAPS
    res = {}
    for m in caps:
        L, U, lo, up, dt = dickman_cap(m)
        res[m] = (lo, up)
        w = max(((up[j] - lo[j]) / lo[j]) for j in range(n) if lo[j] > 0)
        print("cap %d : %.1f s ; rho_D(%.4f) in [%.12e , %.12e] ; masse cellule j=n-1 in [%.12e , %.12e] ; largeur rel max %.3e"
              % (m, dt, n / m, L[n] / K, U[n] / K, lo[n - 1] / K, up[n - 1] / K, w), flush=True)
    pickle.dump(res, open(os.path.join(out, "dickman_cells.pkl"), "wb"))
    if len(caps) == len(CAPS):
        cs = sorted(caps)
        pos = zero = bad = 0
        eps = F(0)
        R = np.zeros((len(cs), n))
        for j in range(n):
            prevL, prevU = 0, 0
            for b, m in enumerate(cs):
                lo, up = res[m][0][j], res[m][1][j]
                r = max(0, lo - prevU)
                v = up - prevL
                if r > 0:
                    pos += 1
                    e = F(v - r, r)
                    if e > eps:
                        eps = e
                elif v == 0:
                    zero += 1
                else:
                    bad += 1
                R[b, j] = r / K
                prevL, prevU = lo, up
        print("atomes positifs :", pos, "(papier 2403641) ; nuls :", zero, "(papier 1528139) ; ni l'un ni l'autre :", bad)
        print("eps max mesuré = %.6e (papier : %.6e)" % (float(eps), 7315561 / 238486908250530580736630))
        np.save(os.path.join(out, "atoms_r.npy"), R)
