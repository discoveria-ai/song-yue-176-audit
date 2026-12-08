"""Automated verification tests for song-yue-176-audit."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from audit_sieve.dickman_engine import ExactDickmanEngine, V_DEL, Y_MAX, parse_frozen_dyadics, verify_song_yue_176
from audit_sieve.optimize_k38_and_k37_wall import build_outer_spec, make_dynamic_objective
from audit_sieve.upper_band_audit import run_upper_band_audit


def _find_tex_dir() -> Path | None:
    env_p = os.environ.get("SY176_TEX_DIR")
    if env_p and Path(env_p).is_dir():
        return Path(env_p)
    default_local = ROOT / "data" / "tex-arxiv-2612.03693"
    if default_local.is_dir():
        return default_local
    return None


def test_exact_admissible_38_tuple():
    proc = subprocess.run([sys.executable, str(ROOT / "audit_exact" / "check_tuple.py")], capture_output=True, text=True)
    assert proc.returncode == 0


def test_exact_v2_final_assembly():
    proc = subprocess.run([sys.executable, str(ROOT / "audit_exact" / "V2_assembly_check.py")], capture_output=True, text=True)
    assert proc.returncode == 0
    assert "ALL CHECKS: OK" in proc.stdout


@pytest.mark.skipif(_find_tex_dir() is None, reason="Set SY176_TEX_DIR or run scripts/fetch_arxiv_tex.py first")
def test_tex_backed_audits_and_gradient():
    tex_dir = _find_tex_dir()
    assert tex_dir is not None

    # 1. Upper-band ladder & 31-row moving-row exact match
    ub = run_upper_band_audit(tex_dir)
    assert abs(ub["counterfactual_J5_attribution"]["baseline_J5_exact"] - 0.00557949) < 1e-7
    assert ub["moving_rows_31_calibration"]["exact_match"] is True
    assert ub["Forward_E_prime_refutation_at_d_64e6"]["L2650_margin_2d_lt_I_m025_m7w"] < 0
    assert ub["Forward_E_prime_refutation_at_d_64e6"]["L2655_margin_5a_m15_m40w_over16_gt_d"] < 0

    # 2. Fast Dickman-Poisson calibration (M = 512)
    cal = verify_song_yue_176(tex_dir, M=512)
    assert abs(cal["q_star_step"]["diff"]) < 0.003
    assert abs(cal["J_0_over_I_38"]["rel_err_pct"]) < 1.0

    # 3. Analytic reverse-mode gradient check (< 1e-6)
    eng = ExactDickmanEngine(k_dim=38, M=256)
    c_sc = parse_frozen_dyadics(tex_dir) * eng.scale_sig[None, :, None]
    I_n, dl, _ = eng.forward_dens(c_sc)
    vs = eng.diag_scale * np.sqrt(I_n)
    z0 = (c_sc / vs).ravel()
    fa = np.sum(dl, axis=0)
    om = float(np.sum(eng.interval_overlap_weights(0.26414, Y_MAX) * fa))
    lm = float(np.sum(eng.interval_overlap_weights(0.259, Y_MAX) * fa))
    obj = make_dynamic_objective(eng, build_outer_spec(eng, tex_dir, "full"), V_DEL, om, lm, vs)
    _, g0 = obj(z0)
    rng = np.random.default_rng(0)
    d = rng.standard_normal(z0.size)
    d /= np.linalg.norm(d)
    vp, _ = obj(z0 + 1e-6 * d)
    vm, _ = obj(z0 - 1e-6 * d)
    an = float(np.dot(g0, d))
    assert abs((vp - vm) / 2e-6 - an) / max(1e-12, abs(an)) < 1e-5


def test_f38_zero_gh_dyadic_artifact_and_summary():
    import json
    from audit_sieve.certify_f38_zero_gh import load_dyadic_json

    dyad_path = ROOT / "results" / "F38_zero_gh_dyadic.json"
    sum_path = ROOT / "results" / "cert_f38_zero_gh_summary.json"
    assert dyad_path.is_file() and sum_path.is_file()

    arr = load_dyadic_json(dyad_path)
    assert arr.shape == (3, 22, 22)
    assert int(np.count_nonzero(arr)) == 1452

    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    top = summary["summary_top_grid"]
    assert top["M"] == 4096
    assert top["all_5_cases_pass_raw"] is True
    assert top["min_margin_raw"] > 1e-4
    assert top["ratio_raw_vs_SY"] > 1500.0
