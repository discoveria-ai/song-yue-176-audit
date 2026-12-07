"""Check the 38-tuple of arXiv:2612.03693 Theorem 4.1 (page 37).

Prints size, diameter, and for each prime p <= k the residues it omits,
then compares with the omitted residues claimed in the paper.
Also reports the final quotient margin of Theorem 4.1 and Lemma 4.2.
"""
from fractions import Fraction

TUPLE = [0, 6, 8, 14, 18, 20, 24, 30, 36, 38, 44, 50, 56, 60, 66, 74, 78, 84, 86,
         90, 98, 104, 108, 116, 120, 126, 128, 134, 140, 144, 146, 150, 156, 164,
         168, 170, 174, 176]
CLAIMED = [1, 1, 2, 5, 4, 2, 12, 15, 22, 13, 3, 3]  # primes 2..37 in order


def primes_upto(n):
    return [p for p in range(2, n + 1) if all(p % q for q in range(2, int(p ** 0.5) + 1))]


def main():
    k = len(TUPLE)
    print("k =", k, "distinct =", len(set(TUPLE)), "diameter =", max(TUPLE) - min(TUPLE))
    ok = True
    for p, claim in zip(primes_upto(k), CLAIMED):
        used = {h % p for h in TUPLE}
        free = sorted(set(range(p)) - used)
        flag = claim in free
        ok &= bool(free) and flag
        print(f"p={p:2d} omitted={free} claimed={claim} {'OK' if flag else 'MISMATCH'}")
    print("admissible (p <= k) and claims match:", ok)
    num = Fraction("0.917413077334914134")
    den = Fraction("0.917413022880153")
    ratio = num / den
    print("worst-interval ratio p/d =", float(ratio), " margin =", float(ratio - 1))
    print("claimed lower bound 1.000000059356864 holds:", ratio >= Fraction("1.000000059356864"))
    print("absolute gap num-den =", float(num - den))


if __name__ == "__main__":
    main()
