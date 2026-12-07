# Technical Audit Report — Song–Yue `arXiv:2612.03693` and the `k = 37` Structural Wall

> **Diátaxis mode**: Explanation and Technical Reference.
> **Author**: Antoine Olivier, [ORCID 0009-0009-9710-3682](https://orcid.org/0009-0009-9710-3682), [DiscoverIA](https://discoveria.ai), independent researcher.
> **Audited TeX bundle**: 21 `.tex` files from `arXiv:2612.03693`, SHA-256 `e5ad4758f47ff25f7e5785b2f1a0d23b9672af69fd43bb150ad061bdadde3b20`.

---

## 1. Executive Summary

1. **No numerical bug found in the audited layers.** Every exact rational check, all `33,443` width cells, and the 128-bit Arb deficit integral `kappa` match the paper. So do the `10`-cap Dickman atom counts and the full 38D Arb norm `I_38 / (hZ)^38`, matching to `22` significant digits after `10^20` cancellation.
2. **Fast independent check of erased and hereditary forms.** Our positive-only 1D convolution engine uses fractional boundary overlap and right-edge `K_38` evaluation per `60_proof.tex` line `854`. At `M = 1024` in `0.78 s`, it reproduces `q_*^step` to `-0.013%`, `J_0/I_38` to `-0.015%`, and `J_+/I_38` to `+0.27%`.
3. **`k = 37` is structurally obstructed inside Song–Yue's `D^(3)` framework.** Optimizing all `1,452` spline coefficients with exact reverse-mode gradients reaches `0.9935` conservatively and `0.9939` at `v = 0`. Even setting five-prime exterior cost `C_5 = 0` through `X = 0.259` stops at `0.9981 < 1.000`.
4. **Co-optimizing `F_38` against `J_5` uncovers uncertified headroom on `k = 38`.** A gentle `2.21%` L2 shift raises the conservative `M = 1024` score by `+0.00101` while lowering `T_26` by `-14.8%`. Re-certifying `70_proof.tex` deletion covers on this shifted profile remains open.
5. **Two gaps remain open in `arXiv:2612.03693`.** First, `J_0/I_38` and the `6,780` erased convolutions still lack published 128-bit interval certificates below `5.5e-8`. Second, the sharp line inherits Sharifi's `LocalFourierHypothesis`, left unproved in Sharifi's Lean formalization.

---

## 2. Layer 1 — Certified Exact and 128-Bit Arb Checks

### 2.1 Tuple Admissibility, Deficit `kappa`, and Final Assembly

- **38-tuple**: `audit_exact/check_tuple.py` verifies `38` distinct shifts spanning `[0, 176]`, omitting at least one residue modulo every prime `p <= 37`.
- **Deficit integral `kappa`**: `audit_exact/V1_kappa_check.py` reduces the 4D ordered five-prime simplex at `a = 41361/100000` to an exact 2D dilogarithmic integral. Evaluation via `python-flint` at 128-bit precision yields `9.330708832406119917e-5 ± 3e-35`, cross-checked by 40-digit `mpmath` and 4D `scipy.integrate.nquad`.
- **Final 5-interval assembly**: `audit_exact/V2_assembly_check.py` and `T5_layer2_reassembly.py` replay all `26` inner tests and `16` excluded-root tests in exact `Fraction` arithmetic from `94_proof_d.tex`. They match `10/10` credits, `15/15` endpoints, and minimum quotient `1 + 5.935686520e-8 > 1 + 5.9356864e-8` at interval `i = 5`.

### 2.2 Width Schedules

`audit_exact/V8_width_check.py` parses all integer width schedules from `80_proof.tex`, lines `2462-2781`. It checks every bilinear, smooth, incidence, and three-factor inequality of `lem:her_width_verification` in exact `Fraction` arithmetic. All `33,443` cells pass, with margins between `1.4e-9` and `6.8e-5`.

### 2.3 Exact 10-Cap Dickman Masses and 128-Bit Arb Norm `I_38`

- **Dickman recursion**: `audit_exact/T5_layer3_dickman.py` replays the 4th-order directed integer recursion on the `2^-96` grid across all `10` caps in `17.7 s`. Atom counts match the paper exactly: `2,403,641` positive, `1,528,139` zero, and `0` indeterminate.
- **Why float64 FFT fails on `I_38`**: The signed weights `W_{c,\theta}` undergo `~10^20` cancellation, turning `2.8e13` terms into `4.8e-11`. Direct float64 FFT returns `~10^10` noise.
- **Certified 128-bit Arb norm**: `audit_exact/T5_layer3_hp.py` builds exact `fmpq_poly` spline pieces and evaluates all `1,150` terms via `2,270` `arb_poly` convolutions across `50` slices. The certified ball `4.798659598062483107549320e-11 ± 3.49e-36` lands inside `[4.7986595980624831e-11, 4.7986595980624888e-11]`, matching `22` significant digits.

---

## 3. Layer 2 — Fast Evaluator and Price-Ladder Audit

### 3.1 Positive-Only Convolution Engine

`audit_sieve/dickman_engine.py` evaluates erased 37D forms, `G_h`, and 1,452-variable gradients in under one second. It uses positive-only `np.convolve`, 5-point Simpson quadrature, fractional boundary overlaps, and right-edge `K_38` evaluation per `60_proof.tex` line `854`.

| Quantity at `M = 1024`, `0.78 s` | Computed | Published | Error |
|---|---|---|---|
| `I_38 / N_plain` | `4.7493e-11` | `4.7987e-11` | `-1.03%` |
| `J_0 / I_38` | `3.760902` | `3.761462` | `-0.015%` |
| `J_+ / I_38` | `0.027001` | `0.026929` | `+0.269%` |
| `T_step / I_38` | `0.035214` | `0.034586` | `+1.814%` |
| `q_*^step` | `0.994165` | `0.994295` | `-0.000130` |
| `d_o`, `G_h` ordinary norm | `0.002851` | `0.002859` | `-0.254%` |
| `d'`, `G_h` erased norm | `0.002214` | `0.002221` | `-0.328%` |
| `f_26` at `X = 0.259` | `0.032740` | `0.032456` | `+0.87%` |

### 3.2 Upper-Band Price Ladder and Boundary Refutations

- **Exact attribution of `J_5 = 0.00557949`**: Upper-band dual prices contribute `94.2%–99.3%` of `C_{5,j}`, reaching `99.27%` at `j = 26`. Eliminating `Balanced B` via `Forward E` adds only `+8.59e-5`. Eliminating both `E` and `B` via `Forward F` adds `+1.71e-4`.
- **31-row moving-row table**: `audit_sieve/upper_band_audit.py` replays `80_proof.tex` lines `2762-2780`. Row `19` binds at exactly `-23 / 3,600,000`.
- **Hard wall on `L(b)`**: In `80_proof.tex` lines `2697-2699`, `a = 0.4284` fixes `M = 2a - 1 + 0.2535 = 0.1103`. Thus `8 - 5M - 14t > 0` caps `L(b)` at `t <= 0.532036` regardless of `b`.
- **Refutation of `Forward E'` at `t = 0.5340`**: At width `d = 6.4e-5` and `a = 0.4361, I = 0.3691`, both `2d < I - 0.25 - 7w` at `L2650` and `(5a - 1.5 - 40w)/16 > d` at `L2655` fail. Combined with `1 - 4a/3 > 0.4184` at `L2016`, `t = 0.5340` is infeasible at Song–Yue's width.

---

## 4. Exact 1,452-Variable Co-Optimization

`audit_sieve/optimize_k38_and_k37_wall.py` uses energy-preconditioned coordinates and exact reverse-mode analytic gradients, verified against finite differences to `4.12e-8`. It optimizes all `1,452` coefficients against dynamic `Q_v(F)` outer costs from `94_proof_d.tex` lines `2026-2044`, evaluated at `M = 1024`.

| Regime at `M = 1024`, all `1,452` params | `Q_tot` | `q_*^step` | `J_5` or `rho*f` |
|---|---|---|---|
| `k = 38` Song–Yue frozen, conservative `v = V_DEL` | `0.998937` | `0.994165` | `0.004605` |
| `k = 38` `F_38` proximal, `2.21%` shift, conservative | `0.999947` | `0.992925` | `0.006855` |
| `k = 38` `F_38` proximal, optimistic `v = 0` | `1.000354` | `0.992925` | `0.007262` |
| `k = 37` Song–Yue frozen, conservative | `0.991838` | `0.987182` | `0.004490` |
| `k = 37` optimized `F_37`, conservative | `0.993528` | `0.986478` | `0.006883` |
| `k = 37` optimized `F_37`, optimistic `v = 0` | `0.993941` | `0.986478` | `0.007297` |
| `k = 37` absolute wall `C_5 = 0`, `X = 0.259` | `0.998105` | `0.985643` | `0.012295` |
| `k = 37` absolute ceiling `C_5 = 0`, `X = 0.26248` | `1.002514` | `0.983626` | `0.018721` |

### Key Conclusions and Honest Limitations

1. **Why `k = 37` fails inside Song–Yue's `D^(3)` architecture**: Even with `C_5 = 0` up to `X = 0.259`, the 1,452-variable optimum stops at `0.998105 < 1.000`. Crossing `1.000` requires pushing `X` to `0.26248`, where `C_5 = 0` reaches `1.002514`, while slashing real `D^(3)` exterior prices by over `75%`. Hostile review bounded all non-number-theoretic tweaks far below the `-0.0065` deficit: `S_MAX` scaling `0`, `Y_MAX` widening `< 0.0005`, cap shifts `< 0.0005`, extra signatures `< 0.0005`, and `g(t)` tuning `< 0.001`.
2. **Qualifications on `k = 38` headroom**: `F_38` proximal boosts `f_26` by `+29%` while reducing `T_26` by `-14.8%`. Unmodeled `70_proof.tex` deletion covers, including `G_1`, `b_original = 5.8e-5`, `C_F = 3.6e-5`, `f_n = 4.5e-5`, `2 rho K = 2.7e-5`, and `K'_X \ J_X` failures, must be recomputed before formal certification. Estimated net headroom after those losses is `+0.00065` to `+0.00085`.

---

## 5. Open Verification Frontier

1. **128-bit Arb erasure script**: Extend `audit_exact/T5_layer3_hp.py` to the `6,780` erased convolutions to certify `J_0/I_38` and `J_+/I_38` below `10^-9`.
2. **Discharge `LocalFourierHypothesis`**: Formalize an independent proof of the 2D Fourier bound for the 4-cycle Kloosterman correlation, closing the last unproved Lean input in the `182 -> 176` lineage.
