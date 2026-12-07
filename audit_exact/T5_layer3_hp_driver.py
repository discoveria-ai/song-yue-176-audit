# T5 couche 3 : pilote de tranches pour T5_layer3_hp.py (file d'attente, W workers en parallèle).
# Usage : python -I -X utf8 T5_layer3_hp_driver.py <dossier_tex> <dossier_dickman> <dossier_sortie> <workers> <taille_tranche> [prec]
# Chaque tranche = 1 exécution < 10 min, ~1,2 Go RAM. Reprend là où il s'est arrêté (saute les JSON existants).
import sys, os, subprocess, time
from concurrent.futures import ThreadPoolExecutor

tex, dick, out, workers, size = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
prec = sys.argv[6] if len(sys.argv) > 6 else "128"
CAPS = [141720, 177528, 186253, 196608, 246256]
NTHETA = 230
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(out, exist_ok=True)
jobs = []
for c in CAPS:
    for lo in range(0, NTHETA, size):
        hi = min(lo + size, NTHETA)
        jobs.append((c, lo, hi))


def run(job):
    c, lo, hi = job
    js = os.path.join(out, "c%d_%d_%d.json" % (c, lo, hi))
    if os.path.exists(js):
        return job, "déjà fait"
    t0 = time.time()
    with open(js[:-5] + ".log", "w", encoding="utf8") as lg:
        p = subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(here, "T5_layer3_hp.py"),
                            tex, dick, str(c), str(lo), str(hi), js, prec], stdout=lg, stderr=subprocess.STDOUT)
    print("FIN cap %d theta %d..%d code %d en %.0f s" % (c, lo, hi, p.returncode, time.time() - t0), flush=True)
    return job, p.returncode


with ThreadPoolExecutor(workers) as ex:
    res = list(ex.map(run, jobs))
print("TERMINÉ : %d tranches" % len(res), flush=True)
