# T5 couche 3, étape norme en haute précision (arb 256 bits, python-flint) : I_lambda/(hZ)^38.
# La norme est un résultat de cancellation (~1e20) : le float64 ne suffit pas (voir T5_layer3_norm.out).
# Poids W exacts (fmpq_poly par segment, degré <= 6), polynômes A_{c,e} et produits en arb_poly, contraction par moments.
# Usage : python -I -X utf8 T5_layer3_hp.py <dossier_tex> <dossier_dickman> <cap> <theta_lo> <theta_hi> <out.json>
#   cap in {141720,177528,186253,196608,246256} ; theta_lo:theta_hi = tranche de la liste triée des 230 theta.
import sys, os, re, time, json, pickle
from fractions import Fraction as F
from collections import Counter
from flint import arb, arb_poly, arb_mat, fmpq, fmpq_poly, ctx

T0 = time.time()
texdir, ddir, CAP, TLO, THI, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
PREC = int(sys.argv[7]) if len(sys.argv) > 7 else 128
ctx.prec = PREC
N = 393216
n = N - 38
S = F(1379373467, 1312494500)
SIG = [(), (2,), (3,), (4,), (2, 2), (5,), (2, 3), (6,), (2, 4), (3, 3), (2, 2, 2), (7,), (2, 5), (3, 4), (2, 2, 3),
       (8,), (2, 6), (3, 5), (4, 4), (2, 2, 4), (2, 3, 3), (2, 2, 2, 2)]
COMP = [141720, 177528, 246256]
ALL_CAPS = [140306, 141720, 141724, 177528, 177542, 179967, 186253, 186491, 196608, 246256]
OUTER = [(0, 352699, 246256), (352699, 376451, 196608), (376451, n, 186253)]


def log(msg):
    print("[%6.1fs] %s" % (time.time() - T0, msg), flush=True)


def q_(x):  # Fraction -> fmpq
    return fmpq(x.numerator, x.denominator)


# --- dyadiques exacts ---
src = open(os.path.join(texdir, "93_proof_c.tex"), encoding="utf8").read()
row = re.compile(r"^(\d+) & (\d+) & (-?\d+) & (-?\d+) & (-?\d+) & (-?\d+) & (-?\d+) & (-?\d+) \\\\$", re.M)
V = {}
for m_ in row.finditer(src):
    s, j, m1, e1, m2, e2, m3, e3 = map(int, m_.groups())
    for a, (mm, ee) in enumerate(((m1, e1), (m2, e2), (m3, e3))):
        V[(a, s, j)] = F(mm) * F(2) ** ee
assert len(V) == 1452

# --- partitions d'ensembles ---
pcache = {}


def partsums(tup):
    key = tuple(sorted(tup))
    if key in pcache:
        return pcache[key]
    res = Counter()
    k = len(key)

    def rec(i, blocks):
        if i == k:
            res[tuple(sorted(blocks))] += 1
            return
        for b in range(len(blocks)):
            blocks[b] += key[i]
            rec(i + 1, blocks)
            blocks[b] -= key[i]
        blocks.append(key[i])
        rec(i + 1, blocks)
        blocks.pop()

    rec(0, [])
    pcache[key] = res
    return res


thetas = set()
for s in range(22):
    for t in range(22):
        thetas.update(partsums(SIG[s] + SIG[t]))
thetas = sorted(thetas)
assert len(thetas) == 230
mythetas = thetas[TLO:THI]
log("cap %d ; theta %d..%d sur 230" % (CAP, TLO, THI))

# --- segments : points de rupture exacts ---
kn = [F(3, 20)] * 4 + [F(1, 4), F(7, 20), F(9, 20), F(11, 20), F(13, 20), F(3, 4), F(33, 40), F(7, 8), F(37, 40)] + \
     [F(324809441462533, 344528493755500)] * 4 + [F(49, 50)] + \
     [F(16262888471886818524688913778251703267, 16161921199408696007503616565983946000)] * 4 + [S] * 4
h = S / N
import math
bps = {0, n, 352699, 376451}
for k in set(kn):
    r = math.ceil(k / h - 19)
    if 0 <= r <= n:
        bps.add(r)
bps = sorted(bps)
segs = list(zip(bps[:-1], bps[1:]))
log("segments : %d" % len(segs))


def bpoly(i, p, e):
    """B_{i,p} sur l'intervalle de nœuds e, polynôme en u (liste de Fractions, bas -> haut)."""
    if p == 0:
        return [F(1)] if i == e else [F(0)]
    res = [F(0)] * (p + 1)
    d1 = kn[i + p] - kn[i]
    d2 = kn[i + p + 1] - kn[i + 1]
    if d1 != 0:
        a = bpoly(i, p - 1, e)
        # (u - s_i)/d1 * a
        for k, c in enumerate(a):
            res[k + 1] += c / d1
            res[k] += -kn[i] * c / d1
    if d2 != 0:
        b = bpoly(i + 1, p - 1, e)
        for k, c in enumerate(b):
            res[k + 1] += -c / d2
            res[k] += kn[i + p + 1] * c / d2
    return res


def seg_fpolys(lo, hi):
    """pour le segment [lo,hi) : f_{a,s} comme fmpq_poly en x = r - lo ; None si nul."""
    mid = F(lo + hi, 2) + 19
    um = mid * h
    e = None
    for k in range(25):
        if kn[k] <= um < kn[k + 1]:
            e = k
    if e is None:
        return None
    # u = h (x + lo + 19)
    ulin = fmpq_poly([q_(h * (lo + 19)), q_(h)])
    Bp = {}
    for j in range(22):
        cp = bpoly(j, 3, e)
        if all(c == 0 for c in cp):
            continue
        poly = fmpq_poly([q_(c) for c in cp])
        Bp[j] = poly(ulin)
    fp = {}
    for a in range(3):
        for s, sg in enumerate(SIG):
            sc = F(38) ** (sum(sg) - len(sg))
            tot = fmpq_poly([0])
            for j, bj in Bp.items():
                tot = tot + bj * q_(V[(a, s, j)] * sc)
            fp[(a, s)] = tot
    return fp


# --- Dickman exact -> atomes -> R_c ---
res = pickle.load(open(os.path.join(ddir, "dickman_cells.pkl"), "rb"))
K = 1 << 96
cs = sorted(ALL_CAPS)
rb = [[0] * n for _ in cs]
for j in range(n):
    pl, pu = 0, 0
    for b, m in enumerate(cs):
        lo_, up_ = res[m][0][j], res[m][1][j]
        rb[b][j] = max(0, lo_ - pu)
        pl, pu = lo_, up_
RC = [0] * n
upto = ALL_CAPS.index(CAP)
for j in range(n):
    RC[j] = sum(rb[b][j] for b in range(upto + 1))
del rb
log("R_c(j) exacts (entiers 2^-96) prêts")

# --- g, t, Z ---
hA = arb(S.numerator) / (arb(S.denominator) * N)
a1 = arb(2659) / 25000
a2 = 1 - a1
tl = []
g2 = []
Z = arb(0)
for j in range(n):
    t = (2 * j + 1) * hA / 2
    g = a1 / (1 + t / 100) + a2 / (1 + 709 * t / 4)
    gg = g * g
    tl.append(t)
    g2.append(gg)
    Z += gg
log("Z = %s" % Z.str(30))
base = [g2[j] * arb(RC[j]) / arb(K) / Z for j in range(n)]
needed = sorted({e for th in mythetas for e in th})
A = {0: arb_poly(base)}
cur = base
emax = max(needed) if needed else 0
for e in range(1, emax + 1):
    cur = [cur[j] * tl[j] for j in range(n)]
    if e in needed:
        A[e] = arb_poly(cur)
del cur, base
log("A_{c,e} construits : e = %s" % needed)


def trunc(p):
    c = p.coeffs()[:n]
    return arb_poly(c)


# puissances de A0 (exponentiation binaire, mémoïsée)
pwm = {1: A[0]}


def power(k):
    if k in pwm:
        return pwm[k]
    if k % 2 == 0:
        h2 = power(k // 2)
        r_ = trunc(h2 * h2)
    else:
        r_ = trunc(power(k - 1) * A[0])
    pwm[k] = r_
    log("A0^%d" % k)
    return r_


kmin = 38 - max((len(t) for t in mythetas), default=0)
for k_ in range(kmin, 39):
    power(k_)
pw = pwm
log("puissances A0^k, k=%d..38 prêtes" % kmin)

# --- poids exacts par segment pour ce cap, par theta ---
segfp = []
for (lo, hi) in segs:
    segfp.append(seg_fpolys(lo, hi))
# matrices de poids x^k
Wm = []
for (lo, hi) in segs:
    L = hi - lo
    Wm.append(arb_mat(L, 7, [arb((r) ** k) for r in range(L) for k in range(7)]))
log("matrices de moments prêtes")


def theta_weights(th):
    """liste par segment de fmpq_poly W_{CAP,th}(x)."""
    fall = 1
    for i in range(len(th)):
        fall *= 38 - i
    out = []
    for si, (lo, hi) in enumerate(segs):
        fp = segfp[si]
        if fp is None:
            out.append(None)
            continue
        co = [c for (l_, h_, c) in OUTER if l_ <= lo < h_]
        assert len(co) == 1
        co = co[0]
        acc = fmpq_poly([0])
        for a in range(3):
            for b in range(3):
                if min(COMP[a], COMP[b], co) != CAP:
                    continue
                for s in range(22):
                    for t in range(22):
                        ps = partsums(SIG[s] + SIG[t])
                        mlt = ps.get(th, 0)
                        if mlt:
                            acc = acc + fp[(a, s)] * fp[(b, t)] * (fall * mlt)
        out.append(acc)
    return out


total = arb(0)
abssum = arb(0)
# DFS : produits Q(theta) par préfixes
stack = []  # liste de (valeur_e, poly)
nconv = 0
details = {}
for idx, th in enumerate(mythetas):
    # préfixe commun
    p = 0
    while p < len(stack) and p < len(th) and stack[p][0] == th[p]:
        p += 1
    stack = stack[:p]
    for i in range(p, len(th)):
        if i == 0:
            stack.append((th[0], A[th[0]]))
        else:
            stack.append((th[i], trunc(stack[-1][1] * A[th[i]])))
            nconv += 1
    if len(th) == 0:
        Pth = pw[38]
    else:
        Q = stack[-1][1]
        k = 38 - len(th)
        Pth = trunc(Q * pw[k])
        nconv += 1
    Pl = Pth.coeffs()
    Pl = Pl + [arb(0)] * (n - len(Pl))
    ws = theta_weights(th)
    acc = arb(0)
    for si, (lo, hi) in enumerate(segs):
        if ws[si] is None:
            continue
        co = ws[si].coeffs()
        if all(c == 0 for c in co):
            continue
        row_ = arb_mat(1, hi - lo, Pl[lo:hi])
        mom = row_ * Wm[si]
        for k, c in enumerate(co):
            acc += arb(c.p) / arb(c.q) * mom[0, k]
    total += acc
    details[str(th)] = acc.str(25)
    log("theta %3d/%d %s : contrib %s ; conv cumulées %d" % (TLO + idx, 230, th, acc.str(12), nconv))

log("TOTAL tranche : %s (rayon %s)" % (total.str(30), total.rad().str(5)))
json.dump({"cap": CAP, "lo": TLO, "hi": THI, "sum_mid": total.mid().str(60, radius=False), "rad": total.rad().str(5),
           "prec": PREC, "nconv": nconv, "secs": time.time() - T0}, open(OUT, "w"))
