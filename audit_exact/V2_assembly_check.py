"""V2 — exact re-addition of the final assembly of arXiv:2612.03693.

Sources (TeX source, V0):
  94_proof_d.tex lem:her_five_endpoints (p0, A, D tables; ordinary correction -0.082571753599534899)
  94_proof_d.tex lem:her_nested_credit_endpoints (J, H tables)
  40_proof.tex lem:hereditary:direct:bounds (5 numerators and denominators) and Thm 4.1 (ratio bound).
Checks, in exact Fractions:
  1. N_i = p0_i + A_i + J_i + H_i  >=  stated numerator (stated = N_i rounded down to 1e-18);
  2. D_i = ceil_{1e-15}(1 - v_{i-1} + corr) equals the stated denominator, v_j = n_j V / 16;
  3. min_i N_i / D_i > 1.000000059356864 and which interval is the minimum.

    python -I -X utf8 assembly_check.py
"""
from fractions import Fraction as Fr
import math

V = Fr("0.000016238421666689")
N_END = [0, 8, 12, 14, 15, 16]          # v_i = n_i V / 16, i = 0..5
CORR = Fr("-0.082571753599534899")
CORR_EXACT = Fr("-0.082571753599534899702")
P0 = [9116365875675627517, 9116261647766760386, 9116216978114910111, 9116195964633083831, 9116176681711723122]
A = [475468015625130, 484332552375600, 488212186836352, 490049707204028, 491828053485566]
DTAB = [917428246400466, 917420127189632, 917416067584216, 917414037781507, 917413022880153]
J = [5579662513408078, 5579569883098013, 5579528713631295, 5579509081710748, 5579490001289266]
H = [170031348708, 167852489662, 166942785178, 166814953369, 166736357104]
NUM40 = ["0.917433828231241342", "0.917422020404673611", "0.917416990528983941",
         "0.917414925469108533", "0.917413077334914134"]
DEN40 = ["0.917428246400466", "0.917420127189632", "0.917416067584216",
         "0.917414037781507", "0.917413022880153"]
CLAIM = Fr("1.000000059356864")


def ceil_to(x, unit):
    return Fr(math.ceil(x / unit)) * unit


def main():
    ok = True
    print("correction: stated", float(CORR), "exact", float(CORR_EXACT),
          "stated >= exact (conservative for an upper bound):", CORR >= CORR_EXACT)
    ok &= CORR >= CORR_EXACT
    ratios = []
    for i in range(5):
        n = Fr(P0[i], 10**19) + Fr(A[i], 10**19) + Fr(J[i], 10**18) + Fr(H[i], 10**15)
        stated_n = Fr(NUM40[i])
        floor18 = Fr(math.floor(n * 10**18), 10**18)
        v_prev = N_END[i] * V / 16
        d = ceil_to(1 - v_prev + CORR, Fr(1, 10**15))
        stated_d = Fr(DEN40[i])
        tab_d = Fr(DTAB[i], 10**15)
        r = stated_n / stated_d
        ratios.append(r)
        c1 = stated_n <= n and stated_n == floor18
        c2 = d == stated_d == tab_d
        ok &= c1 and c2
        print(f"i={i+1} N={float(n):.18f} floor={floor18 == stated_n} N>=stated={stated_n <= n} "
              f"D_recomputed==stated==table={c2}  ratio-1={float(r - 1):.6e}")
    m = min(ratios)
    imin = ratios.index(m) + 1
    print(f"min ratio at i={imin}: ratio-1 = {float(m - 1):.15e}; > claim {float(CLAIM - 1):.15e}: {m > CLAIM}")
    ok &= m > CLAIM
    print("ALL CHECKS:", "OK" if ok else "FAIL")


if __name__ == "__main__":
    main()
