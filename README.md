# BaryonY — Entanglement Tomography of Baryonic Y-Junction Flux Tubes in (2+1)D SU(3) Yang-Mills Theory

Complete theoretical derivation, SymPy symbolic verification, zero-dependency numerical tomography engine, Peschel vibrational entanglement solver, and high-precision phase diagrams for **PHYS-2026-001** (*Entanglement Tomography of Baryonic Y-Junction Flux Tubes vs. Diquark and Delta Strings in (2+1)D SU(3) Yang-Mills Theory*, extending Amorosso, Syritsyn & Venugopalan 2026).

> **Full Solution Report:** See [`REPORT.md`](REPORT.md) for the complete Chinese/bilingual scientific report, executive resolution table, analytical proofs, T1–T5 verification ledger, Proposition 2 & 3 numerical tables, and all 5 publication-grade figures.

---

## Headline Resolution Verdict

**Positive Resolution (肯定解决):** Under the lattice-calibrated parameters $\xi_0\sqrt{\sigma_0} = 0.185 \pm 0.006$ and $M_J/\sqrt{\sigma_0} = 0.1355 \pm 0.0036$, within the allowed tomography window $\ell_*(R) \in (2\xi_0, R/2)$ ($\ell_* \to (R/2)^-$), **internal color entanglement entropy alone** under the primary literal 4-case crossing rule (`prompt_4case`) decisively exceeds the Proposition 2 threshold $2\ln 3 + 0.15\ln 3 = 2.362017\text{ nats}$ at physical baryon scales $R\sqrt{\sigma_0} \le 2.5$ ($\lesssim 1.12\text{ fm}$):

- **$P_{\text{fix}}(\xi)$:** $R_{\text{crit}}\sqrt{\sigma_0} = \mathbf{2.08 \pm 0.02}$ ($0.93 \pm 0.01\text{ fm}$); at $R = 2.50$, $\tilde{S}_{\text{int}} = 2.5717 \pm 0.0012_{\text{num}} \pm 0.0085_{\text{param}}$ (**$+173.4\sigma_{\text{num}}$** above $2.15\ln 3$).
- **$P_{\text{exp}}(\xi)$:** $R_{\text{crit}}\sqrt{\sigma_0} = \mathbf{2.22 \pm 0.02}$ ($0.99 \pm 0.01\text{ fm}$); at $R = 2.50$, $\tilde{S}_{\text{int}} = 2.4881 \pm 0.0018_{\text{num}} \pm 0.0110_{\text{param}}$ (**$+71.4\sigma_{\text{num}}$** above $2.15\ln 3$).
- **Peschel Vibrational Reinforcement:** Star-graph vibrational entropy adds a strictly positive Y-vs-QD contrast $\Delta\tilde{S}_{\text{vib}}^{(1)} = +0.879\text{ nats}$ ($q=2$: $+0.510\text{ nats}$), lifting total Model-Y vs. Model-QD separation at $R = 2.50$ to $\Delta\tilde{S}_{\text{tot}}^{(1)} = +1.229 \pm 0.002$ ($+654\sigma_{\text{num}}$).
- **Diquark Collapse Phase Boundary (Prop. 3):** Quantum broadening + finite $\xi_0$ trigger premature topological collapse strictly before classical Steiner degeneracies ($d_{\text{crit}}^{\text{dq}} > 0$ and $d_{\text{crit}}^{\text{obt}} < 2\sqrt{3}H$), with a universal $H$-independent window-pinching asymptote $d_{\text{crit}}^{(A)} \approx 3.18 / 3.39$ and genuine arm-pair merging collapse under maximal non-quark-touching probes ($d_{\text{crit}}^{(B)} = 0.425$ `fix` / $0.774$ `exp` at $H = 3.0$).

![2D Spatial Entanglement Tomography Comparison](figures/fig_tomo2d_comparison.png)

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| [`REPORT.md`](REPORT.md) | Complete final report with proofs, T1–T5 verification ledger, error budgets, and embedded figures |
| [`theory/`](theory/) | Proposition 1 analytical proofs ([`analytical_report.md`](theory/analytical_report.md)), SymPy + 50-digit `mpmath` verifier ([`verify_analytics.py`](theory/verify_analytics.py)), and [`sympy_verification.json`](theory/sympy_verification.json) |
| [`tomography/`](tomography/) | Core (2+1)D EST + finite-radius tomography engine (`geometry.py`, `est_propagator.py`, analytical `exact_arcs` in `crossing.py`, scrambled Sobol RQMC in `mc_sampler.py`) and T1–T5 benchmark suite (`verify_suite.py`, `verification_results.json`) |
| [`vibrational/`](vibrational/) | Discretized star-graph & single-string Peschel Gaussian covariance solver (`peschel_star.py`, `run_vibrational_study.py`, `vibrational_results.json`) |
| [`experiments/prop2/`](experiments/prop2/) | Proposition 2 $R_{\text{crit}}$ campaign (`run_prop2.py`, `prop2_results.json`, `prop2_summary.md`) |
| [`experiments/prop3/`](experiments/prop3/) | Proposition 3 isosceles diquark & obtuse collapse phase diagram (`run_prop3.py`, `prop3_results.json`, `prop3_summary.md`) |
| [`experiments/tomo2d/`](experiments/tomo2d/) | High-resolution 2D tomography maps, 1D axial profiles, and plotting scripts (`run_tomo2d.py`, `plot_tomo2d.py`, `plot_prop2_prop3.py`, `tomo2d_results.json`) |
| [`figures/`](figures/) | 5 publication-grade 300-DPI figures (`fig_prop2_rcrit_and_sensitivity.png`, `fig_prop3_diquark_collapse.png`, `fig_tomo2d_comparison.png`, `fig_tomo1d_profiles.png`, `fig_tomo2d_probe_tradeoff.png`) |

---

## Quickstart & Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run SymPy + mpmath analytical verification (Proposition 1, T1, T2)
python theory/verify_analytics.py

# 2. Run mandatory numerical verification suite (T1–T5)
python tomography/verify_suite.py

# 3. Run Peschel star-graph vibrational entanglement study
python vibrational/run_vibrational_study.py

# 4. Regenerate all 5 publication-grade figures from saved JSON datasets
python experiments/tomo2d/plot_tomo2d.py
python experiments/tomo2d/plot_prop2_prop3.py
```
