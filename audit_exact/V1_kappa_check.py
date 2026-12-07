"""V1 — independent enclosure of kappa, arXiv:2612.03693 Lemma mmc:rational / mmc:deficit
(92_proof_b.tex l.1158-1280).

Claim: kappa := 24 * int_{P_a} d a1..d a4 / (a1 a2 a3 a4 a5),
P_a = {a1 > a2 > a3 > a4 > a5 > 0, a5 = 1 - (a1+..+a4), a1 + a2 < a}, a = 41361/100000,
and 93307088324061e-18 < kappa < 46653544162031 / (5e17).

Exact reduction used here (derived by hand, checked numerically by method C):
  c := 1 - a1 - a2 (= a3 + a4 + a5), R := c - a3 (= a4 + a5).
  Since a3 < a2 < a/2 < (1-a)/2 < c/2, the a4-range is (R/2, a3), non-empty iff a3 > c/3:
      int_{R/2}^{a3} d a4 / (a4 (R - a4)) = ln(a3 / (c - 2 a3)) / R.
  With a3 = c u:  int_{c/3}^{a2} ln(a3/(c-2a3)) / (a3 (c-a3)) d a3 = H(a2/c) / c,
      H(v) := int_{1/3}^{v} ln(u/(1-2u)) / (u (1-u)) du = Phi(v) - Phi(1/3),
      Phi(u) = ln(u)^2/2 + Li2(1-u) + Li2(2u) + ln(2-2u)^2/2 + Li2(1/(2-2u)).
  The a3-range is non-empty iff a2 > c/3, i.e. a1 + 4 a2 > 1. Hence
      kappa = 24 * iint_T H(a2/c) / (a1 a2 c) d a1 d a2,
      T = {a1 > a2, a1 + a2 < a, a1 + 4 a2 > 1}, a2 in [(1-a)/3, a/2], break at a2 = 1/5.

Methods:
  A  certified: python-flint (Arb) nested acb.integral on the 2D form, closed-form H.
  B  mpmath 40 digits on the 2D form (closed-form H); Phi checked against direct quadrature of H.
  C  scipy nquad on the ORIGINAL 4D integrand (checks the reduction), double precision.
Runs as 1 process at below-normal priority; memory is negligible.

    python -I -X utf8 kappa_check.py
"""
import ctypes
import sys
import time
from fractions import Fraction

A_NUM, A_DEN = 41361, 100000
LO = Fraction(93307088324061, 10**18)
HI = Fraction(46653544162031, 5 * 10**17)


def low_priority():
    if sys.platform == "win32":
        try:
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)  # BELOW_NORMAL_PRIORITY_CLASS
        except Exception:
            pass


def method_a(prec=128):
    from flint import acb, arb, ctx
    ctx.prec = prec
    a = arb(A_NUM) / A_DEN
    one = acb(1)
    nan = acb(arb("nan"))

    # sanity: Li2(1/2) = pi^2/12 - ln(2)^2/2
    li2_half = acb(0.5).polylog(2)
    ref = arb.pi() ** 2 / 12 - arb(2).log() ** 2 / 2
    assert abs(float(li2_half.real.mid()) - float(ref.mid())) < 1e-15, "polylog API"

    def phi(u, analytic):
        z1, z2, z3 = one - u, 2 * u, one / (2 - 2 * u)
        if analytic:
            # Li2 cut is [1, +inf), log cut is (-inf, 0]: refuse balls that may touch them
            for z in (z1, z2, z3):
                if not (z.real < 1):
                    return nan
            for w in (u, 2 - 2 * u):
                if not (w.real > 0):
                    return nan
        return (u.log() ** 2 / 2 + z1.polylog(2) + z2.polylog(2)
                + (2 - 2 * u).log() ** 2 / 2 + z3.polylog(2))

    phi_third = phi(acb(1) / 3, False)

    def inner(a2, analytic):
        # analytic in a2 only where every log / Li2 argument stays off its cut: keep a2 near the real
        # segment [0.195, 0.207]; then v = a2/c has Re v in (0.3, 0.36) and all cuts are far away
        if analytic and not (a2.real > 0.19 and a2.real < 0.21 and abs(a2.imag) < 0.005):
            return nan
        lo =(1 - 4 * a2) if piece[0] == 0 else a2
        hi = a - a2
        width = hi - lo

        def f(s, an):
            a1 = lo + width * s
            c = 1 - a1 - a2
            v = a2 / c
            p = phi(v, an)
            if not p.is_finite():
                return nan
            return (p - phi_third) / (a1 * a2 * c) * width

        return acb.integral(f, 0, 1, rel_tol=arb(2) ** -(prec - 30))

    total = acb(0)
    piece = [0]
    bounds = [((1 - a) / 3, arb(1) / 5), (arb(1) / 5, a / 2)]
    for i, (b0, b1) in enumerate(bounds):
        piece[0] = i
        total += acb.integral(inner, acb(b0), acb(b1), rel_tol=arb(2) ** -(prec - 40))
    kappa = 24 * total
    return kappa


def method_b(dps=40):
    import mpmath as mp
    mp.mp.dps = dps
    a = mp.mpf(A_NUM) / A_DEN

    def H(v):
        return mp.quad(lambda u: mp.log(u / (1 - 2 * u)) / (u * (1 - u)), [mp.mpf(1) / 3, v])

    def phi(u):
        return (mp.log(u) ** 2 / 2 + mp.polylog(2, 1 - u) + mp.polylog(2, 2 * u)
                + mp.log(2 - 2 * u) ** 2 / 2 + mp.polylog(2, 1 / (2 - 2 * u)))

    # closed form vs quadrature for H at a few points
    worst = mp.mpf(0)
    for v in (mp.mpf("0.34"), mp.mpf("0.345"), mp.mpf("0.3527")):
        worst = max(worst, abs(H(v) - (phi(v) - phi(mp.mpf(1) / 3))))

    phi_third = phi(mp.mpf(1) / 3)

    def g(a2, a1):
        c = 1 - a1 - a2
        return (phi(a2 / c) - phi_third) / (a1 * a2 * c)

    p1 = mp.quad(lambda a2: mp.quad(lambda a1: g(a2, a1), [1 - 4 * a2, a - a2]),
                 [(1 - a) / 3, mp.mpf(1) / 5])
    p2 = mp.quad(lambda a2: mp.quad(lambda a1: g(a2, a1), [a2, a - a2]),
                 [mp.mpf(1) / 5, a / 2])
    return 24 * (p1 + p2), worst


def method_c():
    from scipy import integrate
    a = A_NUM / A_DEN

    def f(a4, a3, a2, a1):
        a5 = 1 - a1 - a2 - a3 - a4
        return 1.0 / (a1 * a2 * a3 * a4 * a5)

    # ordered region: a1 > a2 > a3 > a4 > a5 > 0, a1 + a2 < a  (a5 > 0 and a5 < a4 give the a4 range)
    def r_a4(a3, a2, a1):
        rest = 1 - a1 - a2 - a3
        return [max(rest / 2, 0.0), max(min(a3, rest), max(rest / 2, 0.0))]

    def r_a3(a2, a1):
        c = 1 - a1 - a2
        return [max(c / 3, 0.0), max(a2, c / 3)]

    def r_a2(a1):
        return [max((1 - a1) / 4, 0.0), max(min(a1, a - a1), (1 - a1) / 4)]

    val, err = integrate.nquad(f, [r_a4, r_a3, r_a2, [0.2, a - (1 - a) / 3]],
                               opts={"epsabs": 0, "epsrel": 1e-9, "limit": 100})
    return 24 * val, 24 * err


def main():
    low_priority()
    t0 = time.time()
    print("claimed enclosure:", float(LO), "< kappa <", float(HI),
          " width/rel =", float((HI - LO) / LO))
    ka = method_a()
    t1 = time.time()
    m, e = ka.real.mid().man_exp()
    mid = Fraction(int(m)) * Fraction(2) ** int(e)
    r, er = ka.real.rad().man_exp()
    rad = Fraction(int(r)) * Fraction(2) ** int(er)
    print("A radius (abs):", float(rad), " imag part:", ka.imag.str(5))
    print(f"A (Arb, certified): {ka.real.str(30)}   [{t1 - t0:.1f} s]")
    lo_a, hi_a = mid - rad, mid + rad
    inside = LO < lo_a and hi_a < HI
    disjoint = hi_a <= LO or lo_a >= HI
    print("A ball inside claimed enclosure:", inside, " disjoint:", disjoint)
    print("A distance to claimed bounds (rel):", float((lo_a - LO) / LO), float((HI - hi_a) / HI))
    kb, worst = method_b()
    t2 = time.time()
    print(f"B (mpmath 40 dps): {kb}   closed-form check max|dH| = {float(worst):.2e}   [{t2 - t1:.1f} s]")
    print("B - A (rel):", float((Fraction(str(kb)) - mid) / mid))
    kc, ec = method_c()
    t3 = time.time()
    print(f"C (scipy 4D direct): {kc!r} +- {ec:.1e}   [{t3 - t2:.1f} s]")
    print("C - A (rel):", float((Fraction(kc) - mid) / mid))


if __name__ == "__main__":
    main()
