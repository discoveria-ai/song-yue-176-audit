"""V8 - exact recheck of lem:her_width_verification (Song-Yue, 80_proof.tex l.2462-2781).

Reads the width schedules straight from the TeX source, rebuilds W_k(h) for
h = 500048 + 50 n (0 <= n <= 702), and replays every explicit inequality of
the lemma in exact rational arithmetic.

Usage: python -I -X utf8 -u width_check.py <texsrc_dir>
"""
import re
import sys
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

D = F  # Fraction('.4284') parses decimal strings exactly
HALF, QUART = F(1, 2), F(1, 4)
E10, R8, R = F(1, 10**10), F(1, 10**8), F(3, 10**8)
NMAX = 702


# ---------------------------------------------------------------- parsing
def block(lines, start_pat, end_pat, after=0):
    for i in range(after, len(lines)):
        if start_pat in lines[i]:
            for j in range(i + 1, len(lines)):
                if end_pat in lines[j]:
                    return i, lines[i + 1:j]
    raise SystemExit(f"block not found: {start_pat}")


def parse(tex_dir):
    lines = (Path(tex_dir) / "80_proof.tex").read_text(encoding="utf-8").splitlines()
    anchor = next(i for i, l in enumerate(lines) if "\\subsection{Integer width schedules}" in l)
    i1, law_lines = block(lines, "\\begin{longtable}{r|rrrrrrr}", "\\end{longtable}", anchor)
    laws = {}
    for l in law_lines:
        m = re.findall(r"\$([A-Z])(?:\((\.\d+)\))?\$\s*&\s*(\d+)\s*&\s*(\d+)\s*&\s*(\d+)", l)
        for name, par, s1, s2, s3 in m:
            laws[(name, par or None)] = (int(s1), int(s2), int(s3))
    i2, seq_lines = block(lines, "\\begin{longtable}{r|rrrrrrrrrrr}", "\\end{longtable}", i1)
    seqs = {}
    for l in seq_lines:
        nums = re.findall(r"-?\d+", l.split("\\\\")[0]) if "&" in l and "$" not in l else []
        if len(nums) != 12:
            continue
        for half in (nums[:6], nums[6:]):
            s, j, v, p, dd, e = map(int, half)
            seqs.setdefault(s, []).append((j, v, p, dd, e))
    _, mov_lines = block(lines, "\\begin{array}{r|rrrrr@{\\qquad}r|rrrrr}", "\\end{array}", i2)
    mov = []
    for l in mov_lines:
        if "&" not in l or "nA" in l:
            continue
        nums = list(map(int, re.findall(r"-?\d+", l.split("\\\\")[0])))
        for k in range(0, len(nums), 6):
            mov.append(tuple(nums[k:k + 6]))
    return laws, seqs, mov


def width(seq, n):
    j, v, p, dd, e = [row for row in seq if row[0] <= n][-1]
    return v + (p * (n - j) + e) // dd  # floor division = floor for negatives


# ---------------------------------------------------------------- algebra
def B1(a, w): return (1 - 54 * w - 5 * (HALF - a)) / 15
def B2(a, w): return (1 - 56 * w - 4 * (HALF - a)) / 16
def Bk(k, a, w): return B1(a, w) if k == 1 else B2(a, w)
def Ble(k, a, w): return B1(a, w) if k == 1 else max(B1(a, w), B2(a, w))
def J(w): return (1 - 68 * w) / 14


def U(a, H, w):
    return min((a - 12 * w) / 6, (1 - 2 * H - 4 * w) / 2, (a - 16 * w) / 7,
               (5 * a - F(3, 2) - 40 * w) / 16, a - QUART - 4 * w, (a - 8 * w) / 2,
               (2 * a - HALF - 16 * w) / 6)


def V(s, t):
    return min(-4 * (36 * t - 14 - 11 * s) / 87, (s + 2 - 4 * t) / 3, (24 * s - 20 * t) / 22)


class Cond:
    def __init__(self):
        self.items = []

    def gt(self, lhs, rhs, label):
        self.items.append((lhs - rhs, True, label))

    def ge(self, lhs, rhs, label):
        self.items.append((lhs - rhs, False, label))

    def ok(self):
        return all((m > 0) if strict else (m >= 0) for m, strict, _ in self.items)

    def worst(self):
        return min(self.items, key=lambda it: it[0])


def eight_sharp(c, ae, w, d, x45, x90):
    for lab, val in [("(a-e-12w)/6", (ae - 12 * w) / 6), ("(1-.90-4w)/2", (1 - x90 - 4 * w) / 2),
                     ("(a-e-16w)/7", (ae - 16 * w) / 7), ("(5(a-e)-1.5-40w)/16", (5 * ae - F(3, 2) - 40 * w) / 16),
                     ("(.45-.25-14w)/4", (x45 - QUART - 14 * w) / 4), ("(1-64w)/16", (1 - 64 * w) / 16),
                     ("(2-112w)/41", (2 - 112 * w) / 41), ("(a-e-8w)/2", (ae - 8 * w) / 2)]:
        c.gt(val, d, "d<" + lab)


# ---------------------------------------------------------------- row tests
def test_G(k, t, w, d, h):
    c = Cond()
    if k == 1:
        c.gt(1, 108 * w + 30 * d, "108w+30d<1")
    elif k == 2:
        c.gt(3, 280 * w + 80 * d, "280w+80d<3")
    else:
        c.gt(3, 240 * w + 80 * d, "240w+80d<3")
    return [("G", c)]


def test_C(a, k, t, w, d, h):
    H = D(".4284")
    c = Cond()
    c.gt(min(J(w), Ble(k, a - R, w)), d + R, "d+r<min(J,B<=k(a-r))")
    alts = [("bilin", c)]
    if k == 3:
        c = Cond()
        c.gt(HALF - 2 * w, H + R, ".5-2w>H+r")
        c.gt(U(a - R, H, w), d + R, "d+r<U(a-r,H)")
        alts.append(("incid", c))
    return alts


def sharp_cond(k, t, w, d):
    a, cc, I = D(".41361"), D(".41364"), D(".34941")
    s, b = HALF - cc - E10, max(w, D(".01"))
    c = Cond()
    c.gt(J(w), d, "d<J")
    c.gt(QUART + w, d, "d<.25+w")
    c.gt(F(1, 12), w, "w<1/12")
    c.gt(s, F(1, 30) + 56 * b / 15 + 4 * d / 15, "s>1/30+56b/15+4d/15")
    c.gt(108 * b + 2 * d, 1, "108b+2d>1")
    c.gt(I - E10 - QUART - 7 * w, 2 * d, "2d<I-e-.25-7w")
    c.gt(1 - a, t, "t<1-a")
    if k in (1, 2):
        c.gt(Bk(k, a - E10, w), d, "d<B_k(a-e)")
    else:
        c.gt(HALF - 2 * w, D(".45"), ".5-2w>.45")
        eight_sharp(c, a - E10, w, d, D(".45"), D(".90"))
    return c


def test_S(k, t, w, d, h):
    return [("sharp", sharp_cond(k, t, w, d))]


def a_common(c, w, d, I, M, tp):
    c.gt(J(w), d, "d<J")
    c.gt(QUART + w, d, "d<.25+w")
    c.gt((I - E10 - QUART - 7 * w) / 2, d, "d<(I-e-.25-7w)/2")
    c.gt((8 - 5 * M - 14 * tp) / 2, d, "d<(8-5M-14t')/2")


def test_A(k, t, w, d, h):
    alts = []
    c = sharp_cond(k, t, w, d)
    c.ge(D(".529"), t, "t<=.529")
    alts.append(("sharp", c))
    tp = max(D(".52"), t)
    for a_s in (".405", ".408", ".411", ".4125", ".41361", ".4145", ".4155", ".4165"):
        a, I = D(a_s), D(".359")
        M = 1 - 3 * (1 - a) / 2
        c = Cond()
        a_common(c, w, d, I, M, tp)
        ae = a - E10
        if k in (1, 2):
            c.gt(Bk(k, ae, w), d, "d<B_k(a-e)")
        else:
            for lab, val in [("(a-e-12w)/6", (ae - 12 * w) / 6), ("(a-e-16w)/7", (ae - 16 * w) / 7),
                             ("(5(a-e)-1.5-40w)/16", (5 * ae - F(3, 2) - 40 * w) / 16),
                             ("(1-64w)/16", (1 - 64 * w) / 16), ("(2-112w)/41", (2 - 112 * w) / 41),
                             ("(a-e-8w)/2", (ae - 8 * w) / 2), ("(.25-16w)/5", (QUART - 16 * w) / 5),
                             (".5-2w-a-e", HALF - 2 * w - a - E10)]:
                c.gt(val, d, "d<" + lab)
        alts.append(("alt a=" + a_s, c))
    a, I = D(".4165"), D(".353")
    M = 1 - 3 * (1 - a) / 2
    c = Cond()
    a_common(c, w, d, I, M, tp)
    if k in (1, 2):
        c.gt(Bk(k, a - E10, w), d, "d<B_k(a-e) [assumed]")
    else:
        c.gt(HALF - 2 * w, D(".457"), ".5-2w>.457")
        eight_sharp(c, a - E10, w, d, D(".457"), D(".914"))
    alts.append(("further a=.4165", c))
    return alts


def test_B(k, t, w, d, h):
    a = D(".49")
    c = Cond()
    c.ge(D(".5384"), t, "t<=.5384")
    c.gt(min(J(w), Ble(k, a, w)), d, "d<min(J,B<=k(a))")
    alts = [("bilin", c)]
    if k == 3:
        c = Cond()
        c.ge(D(".5384"), t, "t<=.5384")
        c.gt(min(D(".01"), V(a, t)), d, "d<min(.01,V(a))")
        alts.append(("V(a)", c))
        c = Cond()
        c.ge(D(".5335"), t, "t<=.5335")
        c.gt(D(".0001"), d, "d<.0001")
        alts.append(("floor .0001", c))
    return alts


FE = {"F": (D(".4322"), D(".3657"), D(".533"), D(".466"), [".4661", ".4665", ".4677", ".469"]),
      "E": (D(".4346"), D(".3678"), D(".5336"), D(".46575"),
            [".4661", ".4665", ".4677", ".469", ".4658", ".4659"])}


def fwd_first(c, a, t, w, d, H, vh):
    ae = a - E10
    for lab, val in [("(a-e-12w)/6", (ae - 12 * w) / 6), ("(a-e-16w)/7", (ae - 16 * w) / 7),
                     ("(5(a-e)-1.5-40w)/16", (5 * ae - F(3, 2) - 40 * w) / 16),
                     ("a-e-.25-4w", ae - QUART - 4 * w), ("(a-e-8w)/2", (ae - 8 * w) / 2),
                     ("1-t-H-e", 1 - t - H - E10), ("V_H", vh)]:
        c.gt(val, d, "d<" + lab)


def make_test_FE(name):
    a, I, tmax, thr, hs = FE[name]

    def base(c, t, w, d):
        c.ge(tmax, t, "t<=tmax")
        c.gt(I - QUART - 7 * w - E10, 2 * d, "2d<I-.25-7w-e")

    def test(k, t, w, d, h):
        alts = []
        if k in (1, 2):
            c = Cond()
            base(c, t, w, d)
            c.gt(min(J(w), Bk(k, a - E10, w)), d, "d<min(J,B_k(a-e))")
            return [("bilin", c)]
        c = Cond()
        base(c, t, w, d)
        c.gt(min(J(w), Ble(3, a - R8, w)), d, "d<min(J,B<=3(a-1e-8))")
        alts.append(("elem", c))
        for hl, H in [(x, D(x)) for x in hs] + [("(31+57t)/131", (31 + 57 * t) / 131)]:
            vh = V(H - E10, t)
            if H > E10 + thr:
                vh = max(D(".0001"), vh)
            c = Cond()
            base(c, t, w, d)
            fwd_first(c, a, t, w, d, H, vh)
            alts.append((f"first H={hl}", c))
        if t >= D(".5289"):
            H = D(".4635")
            c = Cond()
            base(c, t, w, d)
            c.ge(min((I - QUART - 7 * w) / 2, 1 - t - H, U(a - R, H, w)), d + R, "d+r<=min(...)")
            alts.append(("second H=.4635", c))
        return alts
    return test


L_A, L_I = D(".4284"), D(".3624")
L_M = 2 * L_A - 1 + D(".2535")
MOV = []
LOCAL_USE = Counter()


def local_test(ell, d, h):
    """Moving-row local test (l.2740-2781): seek v in [.25,.275] for both ends and d' in {0,d}."""
    t0 = max(HALF, F(h - 51, 10**6) - F(1, 10**7))
    t1 = min(D(".532"), F(h, 10**6) + F(1, 10**7))
    gs = [L_A]
    g2 = (F(3, 2) + 40 * (t1 - HALF) / 2) / 5 + D(".0000003") + 16 * d / 5
    if g2 < L_A:
        gs.append(g2)
    eps = F(1, 10**6)
    best = None
    for g in gs:
        m = ell - 1 + 2 * g
        lo, lo_s, hi, hi_s = D(".25"), False, D(".275"), False
        feasible, why = True, ""
        for z in (t0, t1):
            bound = z - 6 * m / 7  # z - v > 6m/7
            if bound < hi or (bound == hi and not hi_s):
                hi, hi_s = bound, True
            for dp in (F(0), d):
                for (n, nA, nB, nC, nD, nE) in MOV:
                    rhs = -eps * n - nA - nB * m - nC * z - nE * dp  # need nD*v < rhs
                    if nD > 0:
                        b = rhs / nD
                        if b < hi or (b == hi and not hi_s):
                            hi, hi_s = b, True
                    elif nD < 0:
                        b = rhs / nD
                        if b > lo or (b == lo and not lo_s):
                            lo, lo_s = b, True
                    elif not rhs > 0:
                        feasible, why = False, f"const row {n},{nA},{nB},{nC},{nE}"
            if g < L_A:
                w = (z - HALF) / 2
                for mg in (g - 12 * w - 6 * d, 1 - 2 * L_A - 4 * w - 2 * d, g - 16 * w - 7 * d,
                           5 * g - F(3, 2) - 40 * w - 16 * d, g - QUART - 4 * w - d, g - 8 * w - 2 * d,
                           2 * g - HALF - 16 * w - 6 * d, HALF - (z - HALF) - L_A):
                    if not mg > eps:
                        feasible, why = False, "incidence margin"
        nonempty = lo < hi or (lo == hi and not lo_s and not hi_s)
        if feasible and nonempty:
            return True, (g, lo, hi)
        best = why or f"empty v-interval [{float(lo):.6f},{float(hi):.6f}]"
    return False, best


def make_test_L(ell):
    def init(c, t, w, d):
        c.ge(D(".532"), t, "t<=.532")
        c.gt(min((L_I - QUART - 7 * w - E10) / 2, (8 - 5 * L_M - 14 * max(t, D(".52"))) / 2), d, "initial")

    def test(k, t, w, d, h):
        if k in (1, 2):
            c = Cond()
            init(c, t, w, d)
            c.gt(min(J(w), Bk(k, L_A - E10, w)), d, "d<min(J,B_k(a-e))")
            return [("init+bilin", c)]
        in_table = ell == D(".26742") and d <= (D(".5323") - t if t <= D(".53185") else D(".0001"))
        if in_table:
            loc_ok, loc_lab = True, "table rows 2,5,6 (not replayed)"
            LOCAL_USE["L(.26742) table"] += 1
        else:
            loc_ok, info = local_test(ell, d, h)
            loc_lab = "local test" if loc_ok else f"local test FAILS: {info}"
            LOCAL_USE[f"L({ell}) local {'ok' if loc_ok else 'FAIL'}"] += 1
        alts = []
        c = Cond()
        init(c, t, w, d)
        H = D(".4677")
        fwd_first(c, L_A, t, w, d, H, max(V(H - E10, t), D(".0001")))
        c.items.append((F(1) if loc_ok else F(-1), True, loc_lab))
        alts.append(("first H=.4677", c))
        if D(".5289") <= t <= D(".532"):
            c = Cond()
            init(c, t, w, d)
            H = D(".4635")
            c.ge(min((L_I - QUART - 7 * w) / 2, 1 - t - H, U(L_A - R, H, w)), d + R, "d+r<=min(...)")
            c.ge((8 - 5 * L_M - 14 * t) / 2, d + R, "d+r<=(8-5M-14t)/2")
            c.items.append((F(1) if loc_ok else F(-1), True, loc_lab))
            alts.append(("second H=.4635", c))
        return alts
    return test


# ---------------------------------------------------------------- driver
def level(h):
    t = max(D(".500001"), F(h, 10**6)) + F(1, 10**7)
    return t, (t - HALF) / 2


def main():
    laws, seqs, mov = parse(sys.argv[1])
    MOV.extend(mov)
    print(f"parsed: {len(laws)} law rows, {len(seqs)} sequences "
          f"({sum(len(v) for v in seqs.values())} lines), {len(mov)} moving-row powers")
    assert len(laws) == 22 and len(seqs) == 57 and len(mov) == 31, "unexpected table sizes"
    neg = [(s, n) for s in seqs for n in range(NMAX + 1) if width(seqs[s], n) < 0]
    print("negative widths:", neg[:5] if neg else "none")

    tests = {}
    for (name, par), ss in laws.items():
        if name == "C":
            fn = (lambda a: (lambda k, t, w, d, h: test_C(a, k, t, w, d, h)))(D(par))
        elif name == "L":
            fn = make_test_L(D(par))
        elif name in ("F", "E"):
            fn = make_test_FE(name)
        else:
            fn = {"G": test_G, "S": test_S, "A": test_A, "B": test_B}[name]
        tests[(name, par)] = (ss, fn)

    failures, summary = [], []
    extra = {"fe_elem_fail_margin": None, "last_pos": {}, "L12": [], "L26742": []}
    for (name, par), (ss, fn) in tests.items():
        label = name + (f"({par})" if par else "")
        for k in (1, 2, 3):
            s = ss[k - 1]
            npos, npass, used, minslack = 0, 0, Counter(), None
            for n in range(NMAX + 1):
                W = width(seqs[s], n)
                if W <= 0:
                    continue
                h = 500048 + 50 * n
                t, w = level(h)
                d = F(W, 10**6)
                npos += 1
                extra["last_pos"][(label, k)] = (n, t, W)
                alts = fn(k, t, w, d, h)
                passing = [(nm, c) for nm, c in alts if c.ok()]
                if passing:
                    npass += 1
                    nm, c = max(passing, key=lambda x: x[1].worst()[0])
                    used[nm] += 1
                    sl = c.worst()[0]
                    if minslack is None or sl < minslack[0]:
                        minslack = (sl, n, c.worst()[2], nm)
                else:
                    nm, c = max(alts, key=lambda x: x[1].worst()[0])
                    failures.append((label, k, s, n, float(t), W, nm, c.worst()[2], float(c.worst()[0])))
                if name in ("F", "E") and k == 3:
                    a = FE[name][0]
                    elem = [c for nm2, c in alts if nm2 == "elem"][0]
                    if not elem.ok():
                        mg = 2 * (a - R8) - HALF - 16 * w - 6 * d
                        cur = extra["fe_elem_fail_margin"]
                        if cur is None or mg < cur[0]:
                            extra["fe_elem_fail_margin"] = (mg, label, n)
                if name == "L" and k in (1, 2):
                    s0 = HALF - D(".4284")
                    extra["L12"].append((16 * d <= 1 - 56 * w - 4 * s0 and t <= F(2299, 4375), label, k, n))
                if name == "L" and par == ".26742" and k == 3:
                    okw = d <= (D(".5323") - t if t <= D(".53185") else D(".0001"))
                    extra["L26742"].append((okw, n, float(t), W))
            summary.append((label, k, s, npos, npass, dict(used), minslack))

    print("\nrow        k  seq  positive  pass  min slack (x1e-6)  at n  binding test  [alternatives used]")
    for label, k, s, npos, npass, used, ms in summary:
        msx = f"{float(ms[0]) * 1e6:12.4f}  {ms[1]:4d}  {ms[2]}" if ms else "            -"
        print(f"{label:10s} {k}  {s:3d}  {npos:8d}  {npass:4d}  {msx}  {used}")
    print(f"\nTOTAL positive cells: {sum(x[3] for x in summary)}, passing: {sum(x[4] for x in summary)}, "
          f"failing: {len(failures)}")
    for f_ in failures[:60]:
        print("FAIL", f_)

    print("\n-- claims checked --")
    for key in (("F", 3), ("E", 3), ("B", 3)):
        n, t, W = extra["last_pos"][key]
        print(f"last positive {key}: n={n} t={t} ({float(t)}) d={W}/1e6")
    n, t, W = extra["last_pos"][("B", 3)]
    expo = (36 * t - 14 - 11 * D(".49")) / 7 + 87 * F(W, 10**6) / 28
    print(f"balanced last entry exponent (36t-14-11a)/7+87d/28 = {expo} (claim -383/140000000 -> {expo == F(-383, 140000000)})")
    fm = extra["fe_elem_fail_margin"]
    if fm:
        print(f"F/E order 3, elementary alternative fails: min 2(a-1e-8)-.5-16w-6d = {fm[0]} = {float(fm[0]):.10f} "
              f"at {fm[1]} n={fm[2]}; claim >= 5001559/50000000 -> {fm[0] >= F(5001559, 50000000)}")
    bad12 = [x for x in extra["L12"] if not x[0]]
    print(f"L orders 1,2: 16d<=1-56w-4s0 and t<=2299/4375 on all {len(extra['L12'])} positive cells -> "
          f"{'OK' if not bad12 else bad12[:5]}")
    print("L order-3 moving-row coverage:", dict(LOCAL_USE))
    bad26 = [x for x in extra["L26742"] if not x[0]]
    print(f"L(.26742) order 3: width <= .5323-z (z<=.53185) / <= .0001 on {len(extra['L26742'])} cells -> "
          f"{'OK' if not bad26 else bad26[:5]}")


if __name__ == "__main__":
    main()
