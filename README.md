# song-yue-176-audit

**Purpose**: Independent exact, 128-bit Arb, and fast Dickman–Poisson audit of Song and Yue's `arXiv:2612.03693` on `H_1 <= 176`. Includes a structural obstruction audit of `k = 37`, corresponding to `H_1 <= 168`, inside their `D^(3)` framework.

**Status**: `v1.0.0`, tested on Python 3.13 with NumPy, SciPy, and optional `python-flint`. Zero third-party LaTeX files are redistributed. Author: Antoine Olivier, [ORCID 0009-0009-9710-3682](https://orcid.org/0009-0009-9710-3682), [DiscoverIA](https://discoveria.ai), independent researcher.

> **Diátaxis mode**: Reference and Quickstart entry point. Read [AUDIT_REPORT.md](AUDIT_REPORT.md) for full mathematical derivations, limitations, and open dependencies.

---

## Quickstart

Requires Python 3.10+. Install `.[arb]` to include the 128-bit Arb `kappa` check via `python-flint`.

```bash
pip install -e ".[dev]"
python scripts/fetch_arxiv_tex.py --out data/tex-arxiv-2612.03693
python scripts/run_fast_audit.py --tex-dir data/tex-arxiv-2612.03693
```

**Expected output**, taking ~7 s without Arb or ~90 s with `python-flint`:

```text
[PASS] V0b_admissible_38_tuple (0.20s)
[PASS] V2_exact_final_assembly (0.19s)
[PASS] T5_layer2_exact_reassembly (0.20s)
[PASS] V8_33443_width_cells (4.21s)
[PASS] T5_layer3_dyadic_inventory (0.20s)
[PASS] V1_arb128_kappa (83.89s)
[PASS] Layer2_Dickman_Poisson_M1024 (0.78s) -> q_*=0.994165 (pub 0.9942945)
[PASS] Layer2_Upper_Band_Audit (0.00s) -> J5=0.00557949, 31-row match=True
```

Run the automated `pytest` suite, taking ~2.3 s:

```bash
pytest -v
```

---

## Verification Ledger

`arXiv:2612.03693`, dated Dec 2, 2026, announces `H_1 <= 176` with relative margin `5.94e-8` and publishes no code. Our audited TeX bundle SHA-256 is `e5ad4758f47ff25f7e5785b2f1a0d23b9672af69fd43bb150ad061bdadde3b20`. Every row below states its exact verification tier.

| Component | Tier | Audited Result | Script |
|---|---|---|---|
| Admissible 38-tuple, diameter 176 | `CERTIFIED_EXACT` | Pass for every prime `p <= 37` | `audit_exact/check_tuple.py` |
| Deficit integral `kappa` at `a = 0.41361` | `CERTIFIED_ARB_128` | `9.330708832406119917e-5 ± 3e-35` | `audit_exact/V1_kappa_check.py` |
| Final 5-interval assembly, `Thm 4.1` | `CERTIFIED_EXACT` | `10/10` credits, min `1 + 5.93568652e-8` | `audit_exact/T5_layer2_reassembly.py` |
| Width schedules, `lem:her_width_verification` | `CERTIFIED_EXACT` | `33,443 / 33,443` cells pass | `audit_exact/V8_width_check.py` |
| Dickman cell masses, `10` caps, `2^-96` | `CERTIFIED_EXACT` | `2,403,641` positive atoms, 0 diff | `audit_exact/T5_layer3_dickman.py` |
| 38D norm `I_38 / (hZ)^38`, `1,150` terms | `CERTIFIED_ARB_128` | `4.798659598062483107549320e-11 ± 3.5e-36` | `audit_exact/T5_layer3_hp.py` |
| Erased forms `J_0, J_+, T_step, q_*, G_h` | `FAST_NUMERICAL` | `q_*` `-0.013%`, `J_0` `-0.015%` in `0.78 s` | `audit_sieve/dickman_engine.py` |
| Upper-band `J_5` and 31-row table | `CERTIFIED_EXACT` | `J_5 = 0.00557949`, row 19 exact | `audit_sieve/upper_band_audit.py` |
| `k = 37`, `H_1 <= 168`, inside `D^(3)` | `OBSTRUCTED_NUMERICAL` | `0.9935` real; `0.9981 < 1` at `C_5 = 0` | `audit_sieve/optimize_k38_and_k37_wall.py` |
| `k = 38` co-optimized `F_38*` | `FAST_NUMERICAL` | `+0.00101` raw conservative, `-14.8%` `T_26` | `audit_sieve/optimize_k38_and_k37_wall.py` |
| `k = 38` dyadic `F_38**` (**zero `G_h`**) | `INTERVAL_NUMERICAL_M4096` | `5/5` deletion cases pass raw (`min 1.0001150`, `1,937×` SY margin) | `audit_sieve/certify_f38_zero_gh.py` |

### What Remains Unverified in `arXiv:2612.03693`

1. **128-bit Arb certification of the `6,780` erased convolutions**: Our fast evaluator checks `J_0/I`, `J_+/I`, `T_step/I`, `G_h`, and `f_j` to `0.01%–1.8%`. However, a relative shift of `5.5e-8` in `J_0/I` would erase the published `5.94e-8` margin. Full Arb certification takes ~16 CPU-hours and remains open.
2. **External dependency `LocalFourierHypothesis`**: Song and Yue inherit Sharifi's Type III Proposition 3.1. Sharifi's public Lean repository, `romyar1/prime-gaps-lean` commit `b77bf175`, declares this proposition as an unproved input.

---

## Reproducing Heavy Runs

Re-run the 1,452-variable `k = 38` and `k = 37` optimization suite, taking ~2.5 min on CPU. Precomputed output lives in [results/k38_and_k37_wall_summary.json](results/k38_and_k37_wall_summary.json).

```bash
python -m audit_sieve.optimize_k38_and_k37_wall --tex-dir data/tex-arxiv-2612.03693 --out results/k38_and_k37_wall_summary.json
```

Re-run the 24-bit dyadic `F_38**` zero-`G_h` 5-case certification (`M = 1024, 2048, 4096`, taking ~3 min on CPU; precomputed artifacts live in [results/F38_zero_gh_dyadic.json](results/F38_zero_gh_dyadic.json) and [results/cert_f38_zero_gh_summary.json](results/cert_f38_zero_gh_summary.json)):

```bash
python -m audit_sieve.certify_f38_zero_gh --tex-dir data/tex-arxiv-2612.03693 --load-dyadic results/F38_zero_gh_dyadic.json
```

Re-run the full 128-bit Arb certification of `I_38`, taking ~1 h 50 min on 3 CPU workers. Precomputed output lives in [results/norm_I38_arb128_summary.json](results/norm_I38_arb128_summary.json).

```bash
python audit_exact/T5_layer3_dickman.py data/dickman_out
python audit_exact/T5_layer3_hp_driver.py data/tex-arxiv-2612.03693 data/dickman_out data/norm_slices 3 25 128
python audit_exact/T5_layer3_hp_aggregate.py data/norm_slices
```

---

## Repository Layout

| Path | Contents |
|---|---|
| `audit_exact/` | Exact rational `Fraction` and 128-bit Arb `python-flint` scripts |
| `audit_sieve/` | Fast positive-convolution Dickman–Poisson engine, price ladder, and 1,452-var optimizer |
| `scripts/` | arXiv TeX fetcher with SHA-256 verification and single-command fast audit runner |
| `results/` | Verified JSON summaries produced from the audited 21-file TeX bundle |
| `tests/` | Automated `pytest` suite covering exact checks, calibration, and analytic gradients |

## License and Citation

Released under the MIT License in [LICENSE](LICENSE). See [CITATION.cff](CITATION.cff) for machine-readable academic citation metadata.
