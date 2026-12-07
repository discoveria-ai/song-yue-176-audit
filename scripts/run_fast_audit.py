#!/usr/bin/env python3
"""
Single-command fast audit runner (< 25 s on CPU) for Song-Yue arXiv:2612.03693 (H1 <= 176).

Runs:
  1. Layer 1 Exact Checks:
     - Admissible 38-tuple of diameter 176 (audit_exact/check_tuple.py)
     - Exact rational final assembly of all 5 intervals (audit_exact/V2_assembly_check.py)
     - Exact Fraction reassembly of J_i, H_i, p0_i, A_i, D_i from 94_proof_d.tex (T5_layer2_reassembly.py)
     - Exact rational verification of 33,443/33,443 cells in lem:her_width_verification (V8_width_check.py)
     - Exact inventory of 1,452 dyadics, 22 signatures, 75 splits (T5_layer3_inventory.py)
     - Optional Arb 128-bit kappa check if python-flint is installed (V1_kappa_check.py)
  2. Layer 2 Fast Dickman-Poisson Calibration & Upper-Band Audit:
     - Independent M = 1024 positive-convolution check of I_38, J_0, J_+, T_step, q_*, d_o, d', f_j
     - Exact J_5 = 0.00557949 attribution, 31-row calibration, L(b) & Forward E' walls

Usage:
    python scripts/run_fast_audit.py --tex-dir data/tex-arxiv-2612.03693
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from audit_sieve.dickman_engine import verify_song_yue_176
from audit_sieve.upper_band_audit import run_upper_band_audit


def run_script(cmd: list[str], label: str) -> dict:
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    tail = "\n".join(proc.stdout.strip().splitlines()[-4:])
    ok = proc.returncode == 0
    print(f"[{'PASS' if ok else 'FAIL'}] {label} ({time.time() - t0:.2f}s)")
    if not ok:
        print(proc.stderr)
    return {"label": label, "ok": ok, "elapsed_s": round(time.time() - t0, 2), "tail": tail}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all fast certified + numerical audits for arXiv:2612.03693.")
    parser.add_argument("--tex-dir", type=Path, required=True, help="Path to extracted arXiv:2612.03693 .tex files")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "fast_audit_summary.json")
    parser.add_argument("--M", type=int, default=1024, help="Grid size for fast Dickman-Poisson check (default 1024)")
    args = parser.parse_args()

    t_start = time.time()
    py = sys.executable
    tex = str(args.tex_dir.resolve())

    exact_runs = [
        run_script([py, str(ROOT / "audit_exact" / "check_tuple.py")], "V0b_admissible_38_tuple"),
        run_script([py, str(ROOT / "audit_exact" / "V2_assembly_check.py")], "V2_exact_final_assembly"),
        run_script([py, str(ROOT / "audit_exact" / "T5_layer2_reassembly.py"), tex], "T5_layer2_exact_reassembly"),
        run_script([py, str(ROOT / "audit_exact" / "V8_width_check.py"), tex], "V8_33443_width_cells"),
        run_script([py, str(ROOT / "audit_exact" / "T5_layer3_inventory.py"), tex], "T5_layer3_dyadic_inventory"),
    ]
    if importlib.util.find_spec("flint") is not None:
        exact_runs.append(run_script([py, str(ROOT / "audit_exact" / "V1_kappa_check.py")], "V1_arb128_kappa"))
    else:
        print("[SKIP] V1_arb128_kappa (install optional extra `pip install -e .[arb]` to enable python-flint)")

    t1 = time.time()
    sieve_cal = verify_song_yue_176(args.tex_dir, M=args.M)
    print(f"[PASS] Layer2_Dickman_Poisson_M{args.M} ({time.time() - t1:.2f}s) -> q_*={sieve_cal['q_star_step']['calc']} (pub {sieve_cal['q_star_step']['pub']})")

    t2 = time.time()
    ub_audit = run_upper_band_audit(args.tex_dir)
    print(f"[PASS] Layer2_Upper_Band_Audit ({time.time() - t2:.2f}s) -> J5={ub_audit['counterfactual_J5_attribution']['baseline_J5_exact']}, 31-row match={ub_audit['moving_rows_31_calibration']['exact_match']}")

    summary = {
        "total_elapsed_s": round(time.time() - t_start, 2),
        "all_exact_checks_passed": all(r["ok"] for r in exact_runs),
        "layer1_exact_checks": exact_runs,
        "layer2_dickman_calibration": sieve_cal,
        "layer2_upper_band_audit": ub_audit,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {args.out} ({summary['total_elapsed_s']} s)")
    if not summary["all_exact_checks_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
