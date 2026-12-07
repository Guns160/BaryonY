# Proposition 2 Numerical Campaign Summary — PHYS-2026-001

**Critical Baryon Scale $R_{\text{crit}}\sqrt{\sigma_0}$, Optimal Probe Radius $\ell_*(R)$, Uncertainty Budget, and Model-Y / Model-QD / Model-$\Delta$ Discrimination on $T_{\text{sym}}(R)$**

- **Script:** `/home/antigravity/phys_2026_001/experiments/prop2/run_prop2.py`
- **Dataset:** `/home/antigravity/phys_2026_001/experiments/prop2/prop2_results.json` (1.00 MB)
- **Baseline Physical Parameters:** $\sigma_0 = 1$, $M_J/\sqrt{\sigma_0} = 0.1355 \pm 0.0036$, $\xi_0\sqrt{\sigma_0} = 0.185 \pm 0.006$, $\Lambda_{\text{UV}} = \xi_0^{-1} \approx 5.4054\sqrt{\sigma_0}$, Peschel UV spacing $a = \xi_0 = 0.185$.
- **Reference Thresholds:** $\ln 3 = 1.098612$, $2\ln 3 = 2.197225$, $2.15\ln 3 = 2.362017$, $3\ln 3 = 3.295837$.
- **Strict Tomography Window:** $2\xi_0 < \ell < R/2 \iff R > R_{\text{win}} = 4\xi_0 = 0.740$.

---

## 1. Executive Verdict on Proposition 2

Proposition 2 is **decisively confirmed** under the primary crossing convention (`prompt_4case`, literal Section 2.4 rule) and under full multi-arm Donnelly edge-mode counting (`exact_donnelly`), for both fixed-radius $P_{\text{fix}}(\xi)$ and exponential i.i.d. $P_{\text{exp}}(\xi)$ ensembles, and is dramatically strengthened when Peschel vibrational entanglement is included:

1. **Critical Scale $R_{\text{crit}}\sqrt{\sigma_0}$ (`prompt_4case`, PRIMARY, internal-only, $\ell_* = 0.495 R$, $N = 65{,}536$ RQMC):**
   - **Crossing $2\ln 3 = 2.197225$:**
     - $P_{\text{fix}}(\xi)$: $R_{\text{crit}} = \mathbf{1.750 \pm 0.003\,(\text{num}) \pm 0.016\,(\xi_0) \pm 0.004\,(M_J)} = \mathbf{1.750 \pm 0.017}$
     - $P_{\text{exp}}(\xi)$: $R_{\text{crit}} = \mathbf{1.862 \pm 0.003\,(\text{num}) \pm 0.027\,(\xi_0) \pm 0.003\,(M_J)} = \mathbf{1.862 \pm 0.028}$
   - **Crossing $2.15\ln 3 = 2.362017$ (strict Proposition 2 threshold):**
     - $P_{\text{fix}}(\xi)$: $R_{\text{crit}} = \mathbf{2.081 \pm 0.003\,(\text{num}) \pm 0.019\,(\xi_0)^* \pm 0.002\,(M_J)}$ (raw `mode_sum` band $\pm 0.010$; see Sec. 5.1 on the $N_{\max}=3\to 4$ integer mode step at $R=2.100$)
     - $P_{\text{exp}}(\xi)$: $R_{\text{crit}} = \mathbf{2.219 \pm 0.004\,(\text{num}) \pm 0.023\,(\xi_0) \pm 0.003\,(M_J)} = \mathbf{2.219 \pm 0.024}$
   - Both $P_{\text{fix}}$ and $P_{\text{exp}}$ satisfy $R_{\text{crit}}\sqrt{\sigma_0} < 2.5$ well outside all parameter and numerical error bands ($>11\sigma_{\text{tot}}$ below $R=2.5$ for $P_{\text{exp}}$!).

2. **Margin at $R\sqrt{\sigma_0} = 2.50$ ($\ell_* = 1.2375$, $N = 65{,}536$ RQMC):**
   - `prompt_4case` ($P_{\text{fix}}$): $\tilde{S}_{\text{int}} = 2.57170 \pm 0.00121\,(\text{num}) \pm 0.0085\,(\text{param})$ — **$+173.4\sigma_{\text{num}}$ above $2.15\ln 3$** and **$+309.6\sigma_{\text{num}}$ above $2\ln 3$**.
   - `prompt_4case` ($P_{\text{exp}}$): $\tilde{S}_{\text{int}} = 2.48807 \pm 0.00177\,(\text{num}) \pm 0.0110\,(\text{param})$ — **$+71.4\sigma_{\text{num}}$ above $2.15\ln 3$** and **$+164.7\sigma_{\text{num}}$ above $2\ln 3$**.
   - `exact_donnelly`: $2.98134 \pm 0.00252$ (`fix`, **$+245.8\sigma_{\text{num}}$** above $2.15\ln 3$) and $2.92764 \pm 0.00330$ (`exp`, **$+171.3\sigma_{\text{num}}$**).
   - `strict_core_zero` (strictest conservative lower bound, forcing Regime B $\to 0$): $2.32605 \pm 0.00304$ (`fix`, $+42.3\sigma$ above $2\ln 3$, crosses $2.15\ln 3$ at $R_{\text{crit}} = 2.635$) and $2.05054 \pm 0.00571$ (`exp`, crosses $2\ln 3$ at $2.876$ and $2.15\ln 3$ at $3.244$).

3. **Total $\text{FTE}^2 = \tilde{S}_{\text{int}} + \tilde{S}_{\text{vib}}^{(q)}$ and Model-Y vs Model-QD Separation:**
   - Because the 3-arm star graph has 3 boundary cuts vs 2 for a single string ($c_{\text{eff}} = 3/2$ vs $1$), Peschel vibrational entropy ($a = \xi_0 = 0.185$) adds a large **positive** differential $\Delta\tilde{S}_{\text{vib}}^{(1)} = \tilde{S}_{\text{vib},Y}^{(1)} - \tilde{S}_{\text{vib},QD}^{(1)} = +0.8793$ ($q=1$) and $+0.5096$ ($q=2$) at $R = 2.50$.
   - Consequently, at $R = 2.50$, the total Model-Y vs Model-QD separation $\Delta\tilde{S}_{\text{tot}}^{(1)} = \tilde{S}_{\text{tot},Y}^{(1)} - \tilde{S}_{\text{tot},QD}^{(1)}$ is **$+1.2660 \pm 0.0013$ (`fix`, $+966\sigma_{\text{num}}$)** and **$+1.2291 \pm 0.0019$ (`exp`, $+654\sigma_{\text{num}}$)** under `prompt_4case`, and stays strongly positive even under `strict_core_zero` ($+1.0204$ `fix`, $+0.7916$ `exp`, $+138\sigma_{\text{num}}$)!

4. **Model-$\Delta$ Soft-String Overlap vs Cavity Hollowing:**
   - Because Model-$\Delta$ edge strings carry half tension $\sigma_\Delta = 0.5\sigma_0$ (wider by $\sqrt{2}$), at physical baryon scales $R \in [0.8, 6.0]$ a large central disk ($\ell/R = 0.45\text{–}0.495$) leaves a tiny gap $(0.5 - \ell/R)R \ll w_\Delta(R)$ to all three edges, causing **all three soft edges to pile up in the center** ($\tilde{S}_\Delta(0,0) > \tilde{S}_\Delta(-R/2,0)$).
   - True central cavity hollowing ($\tilde{S}_\Delta(0,0) < \tilde{S}_\Delta(-R/2,0)$) occurs at:
     - $\ell/R = 0.35$: $R_{\Delta,\text{hollow}} = \mathbf{8.476 \pm 0.013}$ (`fix`) / $\mathbf{8.594 \pm 0.011}$ (`exp`) ($\text{gap}/w_\Delta \approx 1.06\text{–}1.07$).
     - $\ell/R = 0.45$: $R_{\Delta,\text{hollow}} = \mathbf{39.279 \pm 0.034}$ (`fix`) / $\mathbf{39.761 \pm 0.076}$ (`exp`) ($\text{gap}/w_\Delta \approx 1.42\text{–}1.43$).
   - The hollowing scale is **strictly identical** for `fundamental` and `half_weight` color conventions (exact factor-of-2 scaling).

---

## 2. Simultaneous Three-Convention Evaluation Architecture

All three Model-Y internal-entropy conventions are extracted simultaneously per sample on the exact same CRN scrambled-Sobol ensembles (`method="exact_arcs"`):

| Convention | Regime A ($r_J + \max_m \xi_m < \ell$) | Regime B ($r_J < \ell \le r_J + \max_m \xi_m$) | Regime C ($r_J \ge \ell$) | Physical Role |
|---|---|---|---|---|
| `prompt_4case` **(PRIMARY)** | $3\ln 3$ (0 overlaps), $2\ln 3$ (1 overlap), $0$ ($\ge 2$ overlaps) | $2\ln 3$ if $\ge 2$ merged boundary arcs, else $0$ | Capped at $2\ln 3$ ($\min(s_{\text{raw}}, 2\ln 3)$) | Literal Section 2.4 4-case crossing rule |
| `exact_donnelly` | Same as above | Same as above | Full multi-arm Donnelly count ($2\ln 3, 3\ln 3, 4\ln 3$) | Uncapped exact edge-mode count |
| `strict_core_zero` | Same as above | Forced to $0$ (`strict_core_shell_zero=True`) | Capped at $2\ln 3$ | Strictest conservative lower bound |

Across all 34 $(R, P_\xi)$ points and all 3 conventions, $\tilde{S}_{\text{int}}(R, \ell)$ is **strictly monotonically increasing** in $\ell/R$ throughout $(2\xi_0/R, 0.495]$; hence the optimal probe radius in the strict window is always at the upper boundary $\ell_*(R) = 0.495 R \to (R/2)^-$.

### Probe Radius Optimization Profile at $R = 2.50$ ($N = 32{,}768$)

| $\ell/R$ | $\ell$ | `p4` (`fix`) | `ed` (`fix`) | `sc0` (`fix`) | $P(A/B/C)$ (`fix`) | `p4` (`exp`) | `ed` (`exp`) | `sc0` (`exp`) | $P(A/B/C)$ (`exp`) |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| 0.250 | 0.6250 | 1.7013 $\pm$ 0.0055 | 1.8521 | 1.5233 | 0.103 / 0.094 / 0.803 | 1.6511 $\pm$ 0.0042 | 1.8726 | 1.4421 | 0.063 / 0.134 / 0.803 |
| 0.350 | 0.8750 | 2.1744 $\pm$ 0.0026 | 2.4865 | 1.9268 | 0.235 / 0.117 / 0.648 | 2.1033 $\pm$ 0.0034 | 2.4780 | 1.7523 | 0.164 / 0.185 / 0.650 |
| 0.420 | 1.0500 | 2.3904 $\pm$ 0.0025 | 2.7775 | 2.1311 | 0.345 / 0.120 / 0.535 | 2.3115 $\pm$ 0.0031 | 2.7491 | 1.9003 | 0.260 / 0.202 / 0.538 |
| 0.460 | 1.1500 | 2.4898 $\pm$ 0.0024 | 2.8966 | 2.2394 | 0.411 / 0.115 / 0.474 | 2.4108 $\pm$ 0.0017 | 2.8561 | 1.9729 | 0.316 / 0.210 / 0.474 |
| 0.485 | 1.2125 | 2.5479 $\pm$ 0.0019 | 2.9541 | 2.3017 | 0.450 / 0.112 / 0.437 | 2.4670 $\pm$ 0.0020 | 2.9059 | 2.0203 | 0.353 / 0.212 / 0.434 |
| **0.495** | **1.2375** | **2.5708 $\pm$ 0.0018** | **2.9782** | **2.3291** | **0.467 / 0.110 / 0.423** | **2.4885 $\pm$ 0.0022** | **2.9232** | **2.0396** | **0.368 / 0.213 / 0.419** |

---

## 3. Section (a): Main Symmetric Scan $T_{\text{sym}}(R)$ ($R \in [0.6, 6.0]$)

$N = 32{,}768$ ($m=11, B=16$) for $R \le 4.0$; $N = 16{,}384$ ($m=10, B=16$) for $R \in \{5.0, 6.0\}$. At $R = 0.60$, $R/2 = 0.300 \le 2\xi_0 = 0.370$ (**strict tomography window closed**; values at $\ell = 0.495R = 0.297$ are reported for continuous reference). Model-$\Delta$ `half_weight` is identically $0.5 \times$ `fundamental`.

### Table 3A: $P_{\text{fix}}(\xi) = \delta(\xi - \xi_0)$ at $\ell_* = 0.495 R$

| $R\sqrt{\sigma_0}$ | $\ell_*$ | $\sigma_{J,x}$ | $\sigma_{|\vec{\eta}_J|}$ | `p4` $\tilde{S}_{\text{int}}$ | `ed` $\tilde{S}_{\text{int}}$ | `sc0` $\tilde{S}_{\text{int}}$ | QD $(0,0)$ | $\Delta_{\text{fund}}(0,0)$ | $\Delta_{\text{fund}}$ edge | $\tilde{S}_{\text{vib},Y}^{(1)}$ | $\tilde{S}_{\text{vib},Y}^{(2)}$ | $\Delta\tilde{S}_{\text{tot,p4}}^{(1)}$ | $\Delta\tilde{S}_{\text{tot,p4}}^{(2)}$ | $P(A/B/C)$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.60* | 0.297 | 0.7771 | 1.0990 | 0.6326 $\pm$ 0.0055 | 0.6363 | 0.5824 | 0.6091 | 1.3564 | 1.0730 | 0.4547 | 0.2034 | +0.3416 | +0.1680 | 0.011/0.060/0.929 |
| 0.80 | 0.396 | 0.8114 | 1.1476 | 1.0493 $\pm$ 0.0036 | 1.0842 | 0.9404 | 0.9759 | 1.9240 | 1.6957 | 0.6793 | 0.3387 | +0.5603 | +0.3220 | 0.035/0.077/0.889 |
| 1.00 | 0.495 | 0.8377 | 1.1847 | 1.4911 $\pm$ 0.0046 | 1.5903 | 1.3363 | 1.5272 | 2.3340 | 2.2115 | 0.7027 | 0.3488 | +0.4524 | +0.2096 | 0.067/0.093/0.840 |
| 1.20 | 0.594 | 0.8589 | 1.2146 | 1.7358 $\pm$ 0.0048 | 1.9021 | 1.5401 | 1.7119 | 2.6663 | 2.5560 | 0.8569 | 0.4492 | +0.6194 | +0.3407 | 0.106/0.105/0.789 |
| 1.40 | 0.693 | 0.8765 | 1.2396 | 1.9337 $\pm$ 0.0039 | 2.1560 | 1.7071 | 1.9428 | 3.0344 | 2.8053 | 0.9861 | 0.5338 | +0.7094 | +0.3884 | 0.154/0.114/0.732 |
| 1.60 | 0.792 | 0.8917 | 1.2610 | 2.1004 $\pm$ 0.0026 | 2.4225 | 1.8514 | 2.0224 | 3.3967 | 3.0936 | 0.9951 | 0.5381 | +0.7698 | +0.4566 | 0.208/0.118/0.673 |
| 1.80 | 0.891 | 0.9049 | 1.2797 | 2.2298 $\pm$ 0.0027 | 2.5887 | 1.9731 | 2.1090 | 3.6377 | 3.1974 | 1.0894 | 0.6034 | +0.8781 | +0.5456 | 0.263/0.120/0.617 |
| 2.00 | 0.990 | 0.9167 | 1.2963 | 2.3462 $\pm$ 0.0027 | 2.7198 | 2.0792 | 2.1399 | 3.9907 | 3.4029 | 1.0960 | 0.6066 | +0.9654 | +0.6310 | 0.320/0.123/0.557 |
| 2.20 | 1.089 | 0.9272 | 1.3112 | 2.4236 $\pm$ 0.0022 | 2.8599 | 2.1599 | 2.1721 | 4.2713 | 3.5709 | 1.1748 | 0.6622 | +1.0655 | +0.7155 | 0.377/0.121/0.502 |
| 2.40 | 1.188 | 0.9367 | 1.3247 | 2.5219 $\pm$ 0.0027 | 2.9359 | 2.2606 | 2.1816 | 4.3786 | 3.5664 | 1.1800 | 0.6646 | +1.1554 | +0.8040 | 0.435/0.119/0.445 |
| **2.50** | **1.238** | **0.9412** | **1.3310** | **2.5708 $\pm$ 0.0018** | **2.9782** | **2.3291** | **2.1849** | **4.4181** | **3.5549** | **1.2475** | **0.7127** | **+1.2652** | **+0.8955** | **0.467/0.110/0.423** |
| 2.75 | 1.361 | 0.9515 | 1.3457 | 2.6519 $\pm$ 0.0020 | 3.0649 | 2.4219 | 2.1926 | 4.6333 | 3.6226 | 1.2518 | 0.7148 | +1.3223 | +0.9567 | 0.534/0.105/0.361 |
| 3.00 | 1.485 | 0.9609 | 1.3589 | 2.7553 $\pm$ 0.0019 | 3.1167 | 2.5387 | 2.1953 | 4.8193 | 3.6535 | 1.3112 | 0.7576 | +1.4644 | +1.0876 | 0.600/0.099/0.301 |
| 3.50 | 1.732 | 0.9773 | 1.3821 | 2.9113 $\pm$ 0.0020 | 3.1929 | 2.7440 | 2.1970 | 4.9768 | 3.5694 | 1.3705 | 0.7988 | +1.6565 | +1.2680 | 0.716/0.076/0.208 |
| 4.00 | 1.980 | 0.9914 | 1.4020 | 3.0352 $\pm$ 0.0013 | 3.2370 | 2.9080 | 2.1972 | 5.1670 | 3.5209 | 1.4640 | 0.8663 | +1.8549 | +1.4459 | 0.804/0.058/0.138 |
| 5.00 | 2.475 | 1.0145 | 1.4347 | 3.1947 $\pm$ 0.0013 | 3.2762 | 3.1334 | 2.1972 | 5.3529 | 3.2665 | 1.5469 | 0.9254 | +2.0556 | +1.6348 | 0.922/0.028/0.050 |
| 6.00 | 2.970 | 1.0331 | 1.4610 | 3.2651 $\pm$ 0.0010 | 3.2913 | 3.2452 | 2.1972 | 5.4626 | 3.0414 | 1.6461 | 0.9978 | +2.1932 | +1.7546 | 0.976/0.009/0.015 |

### Table 3B: $P_{\text{exp}}(\xi) = \xi_0^{-1} e^{-\xi/\xi_0}$ (i.i.d. $\{\xi_m\}$) at $\ell_* = 0.495 R$

| $R\sqrt{\sigma_0}$ | $\ell_*$ | $\sigma_{J,x}$ | $\sigma_{|\vec{\eta}_J|}$ | `p4` $\tilde{S}_{\text{int}}$ | `ed` $\tilde{S}_{\text{int}}$ | `sc0` $\tilde{S}_{\text{int}}$ | QD $(0,0)$ | $\Delta_{\text{fund}}(0,0)$ | $\Delta_{\text{fund}}$ edge | $\tilde{S}_{\text{vib},Y}^{(1)}$ | $\tilde{S}_{\text{vib},Y}^{(2)}$ | $\Delta\tilde{S}_{\text{tot,p4}}^{(1)}$ | $\Delta\tilde{S}_{\text{tot,p4}}^{(2)}$ | $P(A/B/C)$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.60* | 0.297 | 0.7771 | 1.0990 | 0.8201 $\pm$ 0.0055 | 0.8712 | 0.7740 | 0.8640 | 1.9250 | 1.7769 | 0.4547 | 0.2034 | +0.2742 | +0.1007 | 0.007/0.063/0.930 |
| 0.80 | 0.396 | 0.8114 | 1.1476 | 1.1149 $\pm$ 0.0035 | 1.2121 | 1.0143 | 1.1142 | 2.2547 | 2.0282 | 0.6793 | 0.3387 | +0.4876 | +0.2493 | 0.019/0.094/0.887 |
| 1.00 | 0.495 | 0.8377 | 1.1847 | 1.4941 $\pm$ 0.0053 | 1.6970 | 1.3369 | 1.4722 | 2.7745 | 2.5280 | 0.7027 | 0.3488 | +0.5105 | +0.2677 | 0.039/0.122/0.839 |
| 1.20 | 0.594 | 0.8589 | 1.2146 | 1.6977 $\pm$ 0.0052 | 1.9463 | 1.4777 | 1.6456 | 3.0966 | 2.8419 | 0.8569 | 0.4492 | +0.6476 | +0.3689 | 0.065/0.147/0.788 |
| 1.40 | 0.693 | 0.8765 | 1.2396 | 1.8793 $\pm$ 0.0035 | 2.1814 | 1.5973 | 1.8113 | 3.2805 | 2.9386 | 0.9861 | 0.5338 | +0.7864 | +0.4654 | 0.102/0.166/0.732 |
| 1.60 | 0.792 | 0.8917 | 1.2610 | 2.0346 $\pm$ 0.0049 | 2.4266 | 1.7004 | 1.9111 | 3.5518 | 3.1809 | 0.9951 | 0.5381 | +0.8153 | +0.5021 | 0.142/0.183/0.675 |
| 1.80 | 0.891 | 0.9049 | 1.2797 | 2.1530 $\pm$ 0.0038 | 2.5682 | 1.7712 | 1.9972 | 3.6745 | 3.2251 | 1.0894 | 0.6034 | +0.9131 | +0.5806 | 0.186/0.198/0.616 |
| 2.00 | 0.990 | 0.9167 | 1.2963 | 2.2705 $\pm$ 0.0029 | 2.7042 | 1.8615 | 2.0571 | 3.9364 | 3.3938 | 1.0960 | 0.6066 | +0.9725 | +0.6381 | 0.236/0.204/0.560 |
| 2.20 | 1.089 | 0.9272 | 1.3112 | 2.3476 $\pm$ 0.0022 | 2.8224 | 1.9211 | 2.0957 | 4.1404 | 3.5178 | 1.1748 | 0.6622 | +1.0659 | +0.7159 | 0.288/0.208/0.504 |
| 2.40 | 1.188 | 0.9367 | 1.3247 | 2.4463 $\pm$ 0.0023 | 2.8969 | 2.0115 | 2.1300 | 4.2363 | 3.5139 | 1.1800 | 0.6646 | +1.1315 | +0.7801 | 0.345/0.207/0.448 |
| **2.50** | **1.238** | **0.9412** | **1.3310** | **2.4885 $\pm$ 0.0022** | **2.9232** | **2.0396** | **2.1377** | **4.2671** | **3.4965** | **1.2475** | **0.7127** | **+1.2302** | **+0.8604** | **0.368/0.213/0.419** |
| 2.75 | 1.361 | 0.9515 | 1.3457 | 2.5742 $\pm$ 0.0023 | 3.0097 | 2.1419 | 2.1599 | 4.4423 | 3.5521 | 1.2518 | 0.7148 | +1.2773 | +0.9116 | 0.440/0.202/0.358 |
| 3.00 | 1.485 | 0.9609 | 1.3589 | 2.6726 $\pm$ 0.0025 | 3.0554 | 2.2582 | 2.1721 | 4.6040 | 3.5917 | 1.3112 | 0.7576 | +1.4050 | +1.0282 | 0.505/0.191/0.304 |
| 3.50 | 1.732 | 0.9773 | 1.3821 | 2.8322 $\pm$ 0.0016 | 3.1265 | 2.4790 | 2.1872 | 4.7731 | 3.5303 | 1.3705 | 0.7988 | +1.5872 | +1.1987 | 0.631/0.162/0.207 |
| 4.00 | 1.980 | 0.9914 | 1.4020 | 2.9683 $\pm$ 0.0018 | 3.1827 | 2.6886 | 2.1932 | 4.9642 | 3.4880 | 1.4640 | 0.8663 | +1.7919 | +1.3830 | 0.736/0.128/0.137 |
| 5.00 | 2.475 | 1.0145 | 1.4347 | 3.1541 $\pm$ 0.0013 | 3.2419 | 3.0092 | 2.1966 | 5.1742 | 3.2960 | 1.5469 | 0.9254 | +2.0157 | +1.5949 | 0.883/0.066/0.051 |
| 6.00 | 2.970 | 1.0331 | 1.4610 | 3.2449 $\pm$ 0.0010 | 3.2732 | 3.1829 | 2.1972 | 5.3150 | 3.0581 | 1.6461 | 0.9978 | +2.1731 | +1.7345 | 0.957/0.028/0.015 |

*Note: At $R=0.60$, the strict tomography window $(2\xi_0, R/2) = (0.370, 0.300)$ is closed. For Model-QD, $\tilde{S}_{\text{vib},QD}^{(1)}$ increases smoothly from $0.1366$ ($R=0.6$) to $0.3682$ ($R=2.5$) to $0.5207$ ($R=6.0$); $\tilde{S}_{\text{vib},QD}^{(2)}$ increases from $0.0588$ to $0.2032$ to $0.3110$. Model-$\Delta$ vibrational entropy at $(0,0)$ is identically $0$ for all $\ell < R/2$ (no equilibrium edge nodes inside $V$).*

---

## 4. Section (b): High-Precision $R_{\text{crit}}$ Bracketing & $R = 2.50$ Benchmark ($N = 65{,}536$)

### Table 4A: High-Precision $R = 2.50$ Benchmark ($\ell_* = 1.2375$, $N = 65{,}536$, $m=12, B=16$)

At $R = 2.50$: $\tilde{S}_{\text{vib},Y}^{(1)} = 1.24750$, $\tilde{S}_{\text{vib},Y}^{(2)} = 0.71275$, $\tilde{S}_{\text{vib},QD}^{(1)} = 0.36821$, $\tilde{S}_{\text{vib},QD}^{(2)} = 0.20319$.
Model-QD internal entropy at $(0,0)$: $2.18502 \pm 0.00051$ (`fix`), $2.13825 \pm 0.00065$ (`exp`).
Regime probabilities: `fix` $P(A/B/C) = 0.4662 / 0.1122 / 0.4216$; `exp` $P(A/B/C) = 0.3703 / 0.2076 / 0.4221$.

| Dist | Convention | $\tilde{S}_{\text{int}}$ | vs $2\ln 3$ | vs $2.15\ln 3$ | $\tilde{S}_{\text{tot}}^{(1)}$ | $\Delta\tilde{S}_{\text{tot}}^{(1)}$ (Y$-$QD) | $\tilde{S}_{\text{tot}}^{(2)}$ | $\Delta\tilde{S}_{\text{tot}}^{(2)}$ (Y$-$QD) | Channels $P(0 / 2 / 3 / 4^+\ln 3)$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `fix` | `prompt_4case` | **2.57170 $\pm$ 0.00121** | **$+309.6\sigma$** | **$+173.4\sigma$** | 3.81920 | $+1.26600$ ($+966\sigma$) | 3.28445 | $+0.89624$ ($+684\sigma$) | 0.0111 / 0.6259 / 0.3630 / 0.0000 |
| `fix` | `exact_donnelly` | **2.98134 $\pm$ 0.00252** | **$+311.2\sigma$** | **$+245.8\sigma$** | 4.22883 | $+1.67563$ ($+652\sigma$) | 3.69408 | $+1.30587$ ($+508\sigma$) | 0.0111 / 0.3561 / 0.5305 / 0.1023 |
| `fix` | `strict_core_zero` | **2.32605 $\pm$ 0.00304** | **$+42.3\sigma$** | $-11.8\sigma$ | 3.57355 | $+1.02035$ ($+331\sigma$) | 3.03880 | $+0.65059$ ($+211\sigma$) | 0.1229 / 0.5141 / 0.3630 / 0.0000 |
| `exp` | `prompt_4case` | **2.48807 $\pm$ 0.00177** | **$+164.7\sigma$** | **$+71.4\sigma$** | 3.73557 | $+1.22914$ ($+654\sigma$) | 3.20082 | $+0.85938$ ($+457\sigma$) | 0.0191 / 0.6780 / 0.3029 / 0.0000 |
| `exp` | `exact_donnelly` | **2.92764 $\pm$ 0.00330** | **$+221.2\sigma$** | **$+171.3\sigma$** | 4.17514 | $+1.66871$ ($+496\sigma$) | 3.64039 | $+1.29895$ ($+386\sigma$) | 0.0191 / 0.4180 / 0.4296 / 0.1333 |
| `exp` | `strict_core_zero` | **2.05054 $\pm$ 0.00571** | $-25.7\sigma$ | $-54.5\sigma$ | 3.29804 | $+0.79161$ ($+138\sigma$) | 2.76329 | $+0.42185$ ($+73\sigma$) | 0.2182 / 0.4789 / 0.3029 / 0.0000 |

### Table 4B: High-Precision $R_{\text{crit}}\sqrt{\sigma_0}$ Across All Conventions, Distributions & Observables ($N = 65{,}536$)

| Dist | Convention | Observable | $R_{\text{crit}}(2\ln 3)$ | Bracket $[R_{\text{lo}}, R_{\text{hi}}]$ | $R_{\text{crit}}(2.15\ln 3)$ | Bracket $[R_{\text{lo}}, R_{\text{hi}}]$ |
|---|---|---|---:|---|---:|---|
| `fix` | `prompt_4case` | `internal` | **1.7499 $\pm$ 0.0027** | $[1.7437, 1.7500]$ | **2.0810 $\pm$ 0.0030** | $[2.0750, 2.0812]$ |
| `fix` | `prompt_4case` | `total_q1` | 1.0047 $\pm$ 0.0007 | $[1.0000, 1.0063]$ | 1.0185 $\pm$ 0.0001† | $[1.0125, 1.0187]$ |
| `fix` | `prompt_4case` | `total_q2` | 1.2063 $\pm$ 0.0030 | $[1.2062, 1.2125]$ | 1.3708 $\pm$ 0.0009 | $[1.3687, 1.3750]$ |
| `fix` | `exact_donnelly` | `internal` | **1.4325 $\pm$ 0.0007** | $[1.4312, 1.4375]$ | **1.5384 $\pm$ 0.0032** | $[1.5375, 1.5438]$ |
| `fix` | `exact_donnelly` | `total_q1` | 0.9507 $\pm$ 0.0017 | $[0.9500, 0.9563]$ | 1.0145 $\pm$ 0.0001† | $[1.0125, 1.0187]$ |
| `fix` | `exact_donnelly` | `total_q2` | 1.0954 $\pm$ 0.0017 | $[1.0938, 1.1000]$ | 1.2058 $\pm$ 0.0021† | $[1.2000, 1.2062]$ |
| `fix` | `strict_core_zero` | `internal` | **2.2689 $\pm$ 0.0091** | $[2.2687, 2.2750]$ | **2.6350 $\pm$ 0.0307*** | $[2.6328, 2.6406]$ |
| `fix` | `strict_core_zero` | `total_q1` | 1.0184 $\pm$ 0.0001† | $[1.0125, 1.0187]$ | 1.1637 $\pm$ 0.0018 | $[1.1625, 1.1688]$ |
| `fix` | `strict_core_zero` | `total_q2` | 1.3849 $\pm$ 0.0002† | $[1.3813, 1.3875]$ | 1.5688 $\pm$ 0.0017† | $[1.5688, 1.5750]$ |
| `exp` | `prompt_4case` | `internal` | **1.8621 $\pm$ 0.0029** | $[1.8563, 1.8625]$ | **2.2192 $\pm$ 0.0040** | $[2.2188, 2.2250]$ |
| `exp` | `prompt_4case` | `total_q1` | 1.0049 $\pm$ 0.0017 | $[1.0000, 1.0063]$ | 1.0185 $\pm$ 0.0002† | $[1.0125, 1.0187]$ |
| `exp` | `prompt_4case` | `total_q2` | 1.2498 $\pm$ 0.0047 | $[1.2437, 1.2500]$ | 1.3852 $\pm$ 0.0001† | $[1.3813, 1.3875]$ |
| `exp` | `exact_donnelly` | `internal` | **1.4201 $\pm$ 0.0024** | $[1.4188, 1.4250]$ | **1.5257 $\pm$ 0.0007** | $[1.5250, 1.5312]$ |
| `exp` | `exact_donnelly` | `total_q1` | 0.8749 $\pm$ 0.0001 | $[0.8688, 0.8750]$ | 0.9807 $\pm$ 0.0015 | $[0.9750, 0.9812]$ |
| `exp` | `exact_donnelly` | `total_q2` | 1.0441 $\pm$ 0.0021 | $[1.0438, 1.0500]$ | 1.1666 $\pm$ 0.0020 | $[1.1625, 1.1688]$ |
| `exp` | `strict_core_zero` | `internal` | **2.8759 $\pm$ 0.0092** | $[2.8750, 2.8828]$ | **3.2444 $\pm$ 0.0063** | $[3.2422, 3.2500]$ |
| `exp` | `strict_core_zero` | `total_q1` | 1.0184 $\pm$ 0.0002† | $[1.0125, 1.0187]$ | 1.2320 $\pm$ 0.0040 | $[1.2313, 1.2375]$ |
| `exp` | `strict_core_zero` | `total_q2` | 1.5101 $\pm$ 0.0093 | $[1.5063, 1.5125]$ | 1.7624 $\pm$ 0.0003† | $[1.7563, 1.7625]$ |

*Notes: † Marks crossings that coincide with a discrete Peschel lattice-link increment $N_{\text{arm}} = \text{round}(R/a)$ at $R_{\text{step}} = (n + 0.5)\xi_0 \in \{1.0175, 1.2025, 1.3875, 1.5725, 1.7575\}$. \*\*For `fix | strict_core_zero | internal | 2.15ln3`, the crossing bracket $[2.6328, 2.6406]$ sits just above the `mode_sum` integer cutoff step $N_{\max}=4\to 5$ at $R = 4.5\pi\xi_0 = 2.615$, inflating the wider-secant slope error estimate while the exact bracket half-width is only $\pm 0.0039$.*

---

## 5. Section (c): Parameter Sensitivity & Error-Propagation Study

### 5.1 Error Bands for $\xi_0 = 0.185 \pm 0.006$ and $M_J = 0.1355 \pm 0.0036$ ($N = 65{,}536$ CRN)

Evaluated with common Sobol seeds across $\xi_0 \in \{0.179, 0.185, 0.191\}$ (with $\Lambda_{\text{UV}} = 1/\xi_0$) and $M_J \in \{0.1319, 0.1355, 0.1391\}$:

| Dist | Convention | Observable | Central | $\xi_0 = 0.179$ | $\xi_0 = 0.191$ | $\pm\Delta_{\xi_0}$ | $M_J = 0.1319$ | $M_J = 0.1391$ | $\pm\Delta_{M_J}$ | $\pm\sigma_{\text{num}}$ | **Total Quad $\pm\sigma_{\text{tot}}$** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fix` | `prompt_4case` | $\tilde{S}_{\text{int}}(2.5)$ | 2.57170 | 2.58064 | 2.56399 | 0.00832 | 2.57021 | 2.57341 | 0.00160 | 0.00121 | **$\pm 0.00856$** |
| `fix` | `prompt_4case` | $R_{\text{crit}}(2\ln 3)$ | 1.7499 | 1.7343 | 1.7662 | 0.0160 | 1.7528 | 1.7458 | 0.0035 | 0.0027 | **$\pm 0.0166$** |
| `fix` | `prompt_4case` | $R_{\text{crit}}(2.15\ln 3)$ | 2.0810 | 2.0621 | 2.0433* | 0.0094* | 2.0852 | 2.0805 | 0.0023 | 0.0030 | **$\pm 0.0101$** ($\pm 0.019^*$ fixed-$N_{\max}$) |
| `fix` | `exact_donnelly` | $R_{\text{crit}}(2.15\ln 3)$ | 1.5384 | 1.5068 | 1.5663 | 0.0298 | 1.5374 | 1.5349 | 0.0013 | 0.0032 | **$\pm 0.0300$** |
| `fix` | `strict_core_zero` | $R_{\text{crit}}(2\ln 3)$ | 2.2689 | 2.2303 | 2.3017 | 0.0357 | 2.2719 | 2.2665 | 0.0027 | 0.0091 | **$\pm 0.0369$** |
| `exp` | `prompt_4case` | $\tilde{S}_{\text{int}}(2.5)$ | 2.48807 | 2.49843 | 2.47647 | 0.01098 | 2.49396 | 2.49263 | 0.00066 | 0.00177 | **$\pm 0.01114$** |
| `exp` | `prompt_4case` | $R_{\text{crit}}(2\ln 3)$ | 1.8621 | 1.8436 | 1.8984 | 0.0274 | 1.8738 | 1.8672 | 0.0033 | 0.0029 | **$\pm 0.0278$** |
| `exp` | `prompt_4case` | $R_{\text{crit}}(2.15\ln 3)$ | 2.2192 | 2.1970 | 2.2435 | 0.0233 | 2.2223 | 2.2166 | 0.0029 | 0.0040 | **$\pm 0.0238$** |
| `exp` | `exact_donnelly` | $R_{\text{crit}}(2.15\ln 3)$ | 1.5257 | 1.4870 | 1.5521 | 0.0325 | 1.5201 | 1.5244 | 0.0021 | 0.0007 | **$\pm 0.0326$** |
| `exp` | `strict_core_zero` | $R_{\text{crit}}(2\ln 3)$ | 2.8759 | 2.8245 | 2.9128 | 0.0442 | 2.8652 | 2.8606 | 0.0023 | 0.0092 | **$\pm 0.0452$** |
| `exp` | `strict_core_zero` | $R_{\text{crit}}(2.15\ln 3)$ | 3.2444 | 3.1886 | 3.2596 | 0.0355 | 3.2581 | 3.2493 | 0.0044 | 0.0063 | **$\pm 0.0364$** |

**Key Takeaways from the Error Budget:**
- **Uncertainty dominance:** The $\pm 3.2\%$ intrinsic width uncertainty ($\xi_0 = 0.185 \pm 0.006$) accounts for $>95\%$ of the total uncertainty on both $R_{\text{crit}}$ ($\pm 0.016\text{–}0.028$ for `prompt_4case`) and $\tilde{S}_{\text{int}}(2.5)$ ($\pm 0.008\text{–}0.011$), whereas the junction-mass uncertainty ($M_J = 0.1355 \pm 0.0036$) is an order of magnitude smaller ($\pm 0.002\text{–}0.004$ on $R_{\text{crit}}$), comparable to the $N=65{,}536$ RQMC statistical floor.
- **\*Finite-mode `mode_sum` step diagnostic:** Under `dirichlet_mode="mode_sum"`, the Dirichlet mode count $N_{\max}(R) = \text{round}(R/(\pi\xi_0))$ increments at $R_{\text{step}}(N) = (N + \tfrac{1}{2})\pi\xi_0$. For $P_{\text{fix}}$ near $R_{\text{crit}}(2.15\ln 3) = 2.081$, $R_{\text{step}}(3\to 4)$ sits at $1.968$ ($\xi_0=0.179$, so $N_{\max}=4$), $2.034$ ($\xi_0=0.185$, $N_{\max}=4$), and $2.100$ ($\xi_0=0.191$, so $N_{\max}=3$ below $2.100$!), creating a slight downward step at $\xi_0=0.191$ (`2.0433`). Using the fixed-$N_{\max}=4$ lower half-difference (`2.0810 - 2.0621 = 0.0189`) gives the smooth physical derivative $\partial R_{\text{crit}}/\partial \xi_0 \approx +3.15$ (matching $P_{\text{exp}}$'s $+3.88$ where all three $\xi_0$ sit cleanly inside $N_{\max}=4$). At $R = 2.50$, all three $\xi_0$ have $N_{\max}=4$, yielding strictly monotonic $\tilde{S}_{\text{int}}(2.5)$.

### 5.2 Massless Junction $M_J = 0$ Benchmark ($\Lambda_{\text{UV}} \in \{0.5, 1.0, 2.0\}\,\xi_0^{-1}$)

$R=2.50$ evaluated at $N=65{,}536$; $R_{\text{crit}}$ bracketed to $\pm 0.01$ at $N=32{,}768$ ($\ell_* = 0.495 R$).

| $\Lambda_{\text{UV}} \cdot \xi_0$ | $\Lambda_{\text{UV}}$ | Dist | $\sigma_{J,x}(2.5)$ | `p4` $\tilde{S}(2.5)$ | `p4` $R_{\text{crit}}(2\ln 3)$ | `p4` $R_{\text{crit}}(2.15\ln 3)$ | `ed` $R_{\text{crit}}(2.15\ln 3)$ | `sc0` $R_{\text{crit}}(2\ln 3)$ | `sc0` $R_{\text{crit}}(2.15\ln 3)$ |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 2.7027 | `fix` | 0.7610 | 2.7959 | 1.5797 | 1.7805 | 1.6416 | 1.9802 | 2.2209 |
| 0.5 | 2.7027 | `exp` | 0.7610 | 2.6653 | 1.7320 | 1.9658 | 1.7373 | 2.5420 | 2.8059 |
| 1.0 | 5.4054 | `fix` | 0.8522 | 2.6506 | 1.6664 | 1.9136 | 1.5636 | 2.1664 | 2.4371 |
| 1.0 | 5.4054 | `exp` | 0.8522 | 2.5520 | 1.8031 | 2.1155 | 1.5980 | 2.7517 | 3.0692 |
| 2.0 | 10.8108 | `fix` | 0.9345 | 2.3865 | 1.9752 | 2.3689 | 1.5166 | 2.6002 | 2.9279 |
| 2.0 | 10.8108 | `exp` | 0.9345 | 2.3643 | 2.0298 | 2.5000 | 1.4881 | 3.0918 | 3.4269 |
| *Massive $M_J=0.1355$* | *$\infty$ (UV-fin.)* | `fix` | *0.9412* | *2.5717* | *1.7499* | *2.0810* | *1.5384* | *2.2689* | *2.6350* |
| *Massive $M_J=0.1355$* | *$\infty$ (UV-fin.)* | `exp` | *0.9412* | *2.4881* | *1.8621* | *2.2192* | *1.5257* | *2.8759* | *3.2444* |

**Physical Interpretation:** In the massless limit $M_J = 0$, the junction variance diverges logarithmically with the hard UV cutoff $\Lambda_{\text{UV}}$ ($\sigma_{J,x}(2.5)$ rises from $0.7610 \to 0.8522 \to 0.9345$), driving `prompt_4case` $R_{\text{crit}}(2.15\ln 3)$ monotonically upward across a wide $\sim 0.55$ band ($1.78 \to 2.37$ `fix`; $1.97 \to 2.50$ `exp`). By contrast, the finite physical junction mass $M_J = 0.1355$ naturally regulates the junction propagator at $\omega_* = \frac{3\sigma_0}{2 M_J} \approx 11.07 \approx 2.05\,\xi_0^{-1}$ with a soft Lorentzian roll-off, yielding a cutoff-independent $R_{\text{crit}}$ nestled cleanly between the massless $\Lambda_{\text{UV}} = \xi_0^{-1}$ and $2\xi_0^{-1}$ benchmarks! Note also the opposite trend under `exact_donnelly`: higher $\Lambda_{\text{UV}}$ increases arm roughness and Regime-C double-arm crossings, slightly *lowering* `exact_donnelly` $R_{\text{crit}}$ from $1.737 \to 1.488$.

### 5.3 Shared-$\xi$ vs i.i.d.-$\xi$ Sensitivity Check ($P_{\text{exp}}$, $N = 65{,}536$, $\ell_* = 0.495 R$)

| $R$ | Convention | i.i.d. $\{\xi_m\}$ | Shared $\xi$ | Shift (shared $-$ i.i.d.) | Rel. Diff |
|---:|---|---:|---:|---:|---:|
| 2.0 | `prompt_4case` | 2.27189 $\pm$ 0.00252 | 2.28584 $\pm$ 0.00149 | $+0.01395$ | $+0.61\%$ |
| 2.0 | `exact_donnelly` | 2.69642 $\pm$ 0.00312 | 2.77426 $\pm$ 0.00339 | $+0.07783$ | $+2.89\%$ |
| 2.0 | `strict_core_zero` | 1.86635 $\pm$ 0.00477 | 2.08337 $\pm$ 0.00238 | $+0.21702$ | $+11.63\%$ |
| 2.5 | `prompt_4case` | 2.49119 $\pm$ 0.00120 | 2.52785 $\pm$ 0.00173 | $+0.03666$ | $+1.47\%$ |
| 2.5 | `exact_donnelly` | 2.93343 $\pm$ 0.00225 | 3.01228 $\pm$ 0.00244 | $+0.07886$ | $+2.69\%$ |
| 2.5 | `strict_core_zero` | 2.05038 $\pm$ 0.00280 | 2.31257 $\pm$ 0.00238 | $+0.26220$ | $+12.79\%$ |
| 3.0 | `prompt_4case` | 2.67344 $\pm$ 0.00173 | 2.72264 $\pm$ 0.00169 | $+0.04920$ | $+1.84\%$ |
| 3.0 | `exact_donnelly` | 3.05401 $\pm$ 0.00228 | 3.13338 $\pm$ 0.00193 | $+0.07938$ | $+2.60\%$ |
| 3.0 | `strict_core_zero` | 2.26223 $\pm$ 0.00365 | 2.51783 $\pm$ 0.00305 | $+0.25559$ | $+11.30\%$ |

**Mechanism:** Regime A requires $r_J + \max(\xi_1, \xi_2, \xi_3) < \ell$. For three i.i.d. $\text{Exp}(\xi_0)$ radii, $\mathbb{E}[\max_m \xi_m] = H_3 \xi_0 = \frac{11}{6}\xi_0 = 1.833\xi_0$, whereas for a single shared $\xi$ it is only $\xi_0$. Thus i.i.d. sampling expands the Regime-B core-shell zone by $+83\%$. Under `prompt_4case` (PRIMARY), Regime B still contributes $2\ln 3$ whenever $\ge 2$ arcs resolve, keeping the i.i.d.-vs-shared sensitivity tiny ($< 1.9\%$, confirming i.i.d. is the slightly more conservative physical choice). Under `strict_core_zero`, zeroing Regime B amplifies the extreme-value shift to $+11.3\text{–}12.8\%$.

---

## 6. Section (d): Model-$\Delta$ Cavity-Hollowing Scale $R_{\Delta,\text{hollow}}$

In Model-$\Delta$, three independent edge strings of tension $\sigma_\Delta = 0.5\sigma_0$ lie at classical distance $r_{\text{in}} = R/2$ from $(0,0)$. For a centered probe of radius $\ell = f R$, the geometric clearance to all three edges is $\text{gap}(R) = (0.5 - f) R$, while the edge midpoint RMS width $w_\Delta(R) \propto \sqrt{\ln(\sqrt{3} R \Lambda_{\text{UV}})}$ grows logarithmically. Evaluated with polyline-converged discretization ($ds \le 0.14$, verified against $M=511$ to $<0.02\%$):

| Fixed $\ell/R$ | Dist | $R_{\Delta,\text{hollow}}\sqrt{\sigma_0}$ | Bracket $[R_{\text{lo}}, R_{\text{hi}}]$ | $\text{gap} = (0.5 - \ell/R)R$ | $w_\Delta(L_{\text{edge}}/2)$ | $\text{gap} / w_\Delta$ | `half_weight` Scale |
|---:|---|---:|---|---:|---:|---:|---|
| **0.35** | `fix` | **$8.476 \pm 0.013$** | $[8.469, 8.500]$ | 1.271 | 1.201 | 1.059 | Identical (exact $0.5\times$) |
| **0.35** | `exp` | **$8.594 \pm 0.011$** | $[8.593, 8.625]$ | 1.289 | 1.201 | 1.074 | Identical (exact $0.5\times$) |
| **0.45** | `fix` | **$39.279 \pm 0.034$** | $[39.188, 39.375]$ | 1.964 | 1.387 | 1.416 | Identical (exact $0.5\times$) |
| **0.45** | `exp` | **$39.761 \pm 0.076$** | $[39.750, 39.938]$ | 1.988 | 1.387 | 1.434 | Identical (exact $0.5\times$) |

**Physical Significance for Baryon Tomography:**
- For $R < R_{\Delta,\text{hollow}}$, all three soft $\sigma_\Delta = 0.5\sigma_0$ edges fluctuate simultaneously into $B_\ell(0)$, producing a **central soft-string overlap peak** ($\tilde{S}_\Delta(0,0) > \tilde{S}_\Delta(-R/2,0)$) that reaches $4.27\text{–}4.42$ (`fundamental`) or $2.13\text{–}2.21$ (`half_weight`) at $R=2.5, \ell=0.495R$.
- Only once the clearance exceeds $\text{gap} \gtrsim (1.06\text{–}1.43)\,w_\Delta(R)$ does the central region hollow out below the edge-midpoint value ($\to 0$ asymptotically while edge midpoint saturates at $2\ln 3$ `fundamental` / $\ln 3$ `half_weight`).
- Consequently, distinguishing Model-Y from Model-$\Delta$ at physical baryon scales ($R \approx 2.5\text{–}4.0$) requires either:
  1. Using a **smaller probe ratio** ($\ell/R \lesssim 0.25\text{–}0.30$ at $R \ge 4.0$, matching `tomo2d_viz`'s onset at $R=4.0, \ell/R=0.2875$ and deep $-48\%$ cavity at $R=6.0, \ell/R=0.25$), **and/or**
  2. Combining **internal + vibrational** tomography ($\tilde{S}_{\text{vib},\Delta}(0,0) = 0$ classically vs $\tilde{S}_{\text{vib},Y}^{(1)}(0,0) = 1.248$ at $R=2.5$), **and/or**
  3. Using the **half-weight** convention ($\tilde{S}_{\Delta,\text{half}}(0,0) = 2.13\text{–}2.21 < \tilde{S}_{Y,\text{p4}}(0,0) = 2.49\text{–}2.57$ already at $R=2.5$!).
