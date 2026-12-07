# T5 couche 3 : agrégation des tranches JSON de T5_layer3_hp.py.
# Usage : python -I -X utf8 T5_layer3_hp_aggregate.py <dossier_json>
# Vérifie : 5 caps x 230 theta couverts sans trou ni recouvrement ; somme arb ; comparaison à l'intervalle publié.
import sys, json, glob, os
from flint import arb, ctx

ctx.prec = 256
NTHETA = 230
CAPS = [141720, 177528, 186253, 196608, 246256]
LO = arb("4.7986595980624831e-11")
HI = arb("4.7986595980624888e-11")

d = sys.argv[1]
if os.path.isfile(d):  # fichier unique (liste de tranches), ex. T5_layer3_norm_slices.json
    runs = json.load(open(d, encoding="utf8"))
else:
    runs = [json.load(open(f, encoding="utf8")) for f in sorted(glob.glob(os.path.join(d, "*.json")))]
runs = [r for r in runs if "cap" in r and "sum_mid" in r]
tot = arb(0)
ok = True
per_cap = {}
for c in CAPS:
    segs = sorted((r["lo"], r["hi"], r) for r in runs if r["cap"] == c)
    pos = 0
    capsum = arb(0)
    for lo, hi, r in segs:
        if lo != pos:
            print("cap", c, ": trou ou recouvrement a theta", pos, "vs", lo)
            ok = False
        pos = hi
        capsum += arb(arb(r["sum_mid"]).mid(), arb(r["rad"]).mid())  # milieu + rayon enregistré
    covered = pos
    print("cap %d : theta couverts 0..%d / %d, somme = %s" % (c, covered, NTHETA, capsum.str(20)))
    if covered != NTHETA:
        ok = False
    per_cap[c] = capsum
    tot += capsum
print("TOTAL I_38/(hZ)^38 =", tot.str(25))
print("cible publiée       = [%s ; %s]" % (LO.str(20), HI.str(20)))
print("couverture complète :", ok)
if ok:
    inside = (tot.mid() >= LO.mid()) and (tot.mid() <= HI.mid())
    rel = abs(tot.mid() - (LO.mid() + HI.mid()) / 2) / ((LO.mid() + HI.mid()) / 2)
    print("milieu dans l'intervalle publié :", inside, "| écart relatif au centre :", rel.str(5))
