# Proposition 3 Numerical Campaign Summary: Diquark & Obtuse Collapse Phase Boundaries $d_{\mathrm{crit}}(H, \xi_0)$

**Project:** PHYS-2026-001 — Baryonic Y-Junction Flux Tube Entanglement Tomography in (2+1)D SU(3) Yang-Mills Theory  
**Code & Data:** [`run_prop3.py`](file:///home/antigravity/phys_2026_001/experiments/prop3/run_prop3.py), [`prop3_results.json`](file:///home/antigravity/phys_2026_001/experiments/prop3/prop3_results.json)  
**Defaults:** $\sigma_0 = 1$, $M_J/\sqrt{\sigma_0} = 0.1355$, $\xi_0\sqrt{\sigma_0} = 0.185 \pm 0.006$, $\Lambda_{\mathrm{UV}} = \xi_0^{-1} \approx 5.4054\sqrt{\sigma_0}$, `dirichlet_mode="mode_sum"`, `method="exact_arcs"`.  
**Reference Entropy Thresholds:** $2\ln 3 = 2.197225$ (Model-QD ceiling), $2.15\ln 3 = 2.362016$ (Prop. 2 strong-resolution margin), $3\ln 3 = 3.295837$ (rigid Y-junction plateau).

---

## 1. Geometry, Protocols, and Crossing Conventions

On the isosceles three-quark configuration $T_{\mathrm{iso}}(H, d)$ with $Q_{1,2} = (0, \pm d/2)$, $Q_3 = (H, 0)$, and base midpoint $\vec{x}_{12} = (0,0)$:

- **Exact Fermat–Steiner junction:** $\vec{x}_J^* = \left(\frac{d}{2\sqrt{3}}, 0\right)$, arm lengths $L_1 = L_2 = L_b = \frac{d}{\sqrt{3}}$ and $L_3 = H - \frac{d}{2\sqrt{3}}$.
- **Classical geometric landmarks:**
  - $d_{\mathrm{Steiner}}^{\mathrm{collapse}} = 0$ ($L_b \to 0$, exact diquark / Model-QD limit of length $H$),
  - $d_{\mathrm{eq}} = \frac{2H}{\sqrt{3}} \approx 1.15470\,H$ (equilateral triangle with circumradius $R_{\mathrm{eq}} = \frac{2}{3}H$ and $L_1=L_2=L_3=R_{\mathrm{eq}}$),
  - $d = \sqrt{3}\,H \approx 1.73205\,H$ (upper end of acute scan, $L_b = H, L_3 = H/2, \theta_3 = 81.79^\circ$),
  - $d_{\mathrm{Steiner}}^{\mathrm{obtuse}} = 2\sqrt{3}\,H \approx 3.46410\,H$ ($\theta_3 = 120^\circ, L_3 \to 0$, Steiner point hits $Q_3$).
- **Two probe-radius protocols (both keeping all 3 quarks strictly outside $B_\ell(x_0, 0)$):**
  1. **Protocol A (Strict Tomography Window):** fixed $\ell_*(H, d) = 0.48\min_m L_m = 0.48\min\!\left(\frac{d}{\sqrt{3}}, H - \frac{d}{2\sqrt{3}}\right)$, strictly obeying $0 < \ell < \frac{1}{2}\min_m|\vec{x}_m - \vec{x}_J^*|$; optimize $x_0$ along the symmetry axis.
  2. **Protocol B (Maximal Non-Quark-Touching Disk / Fixed Physical Probe):** optimize BOTH $x_0$ along the symmetry axis AND $\ell \le \min\!\left(0.32\,H,\; \min_m|\vec{x}_m - (x_0,0)| - 10^{-3}\right)$, where $0.32\,H = 0.48\,R_{\mathrm{eq}}$ coincides with Protocol A at $d = d_{\mathrm{eq}}$.
- **Three simultaneous Model-Y crossing conventions** evaluated on the exact same CRN scrambled Sobol RQMC ensembles ($N = 8{,}192 = 8\times 2^{10}$ for broad scans; $N = 32{,}768 = 16\times 2^{11}$ for all onset altitudes, phase boundaries $d_{\mathrm{crit}}$, $\xi_0$ uncertainty propagation, and $M_J = 0$ checks):
  1. **`prompt_4case` (PRIMARY):** Regime A ($r_J + \xi_{\max} < \ell \to \le 3\ln 3$), Regime B ($r_J < \ell \le r_J + \xi_{\max} \to 2\ln 3$ if $\ge 2$ boundary arcs), Regime C ($r_J \ge \ell$) capped at $2\ln 3$.
  2. **`exact_donnelly`:** full multi-arm edge-mode count in Regime C (uncapped).
  3. **`strict_core_zero`:** Regime B $\to 0$ and Regime C capped at $2\ln 3$.

---

## 2. Headline Scientific Findings

1. **Finite Onset Altitude $H_{\min}(\xi_0)$ — Complete Phase Island in $(H, d)$:** Because $R_{\mathrm{eq}} = \frac{2}{3}H$, small altitudes ($H = 1.5$ for all conventions; $H = 2.0, 2.5$ under `prompt_4case` and `strict_core_zero`) sit below the Proposition-2 critical equilateral radius $R_{\mathrm{crit}}$, so $\max_{x_0}\tilde{S}_{\mathrm{internal}} < 2\ln 3$ for **all** $d$ (entire line in the collapsed/unresolved phase). Above $H_{\min}$, a closed two-sided Y-junction phase island opens around $d_{\mathrm{eq}}$, bounded below by diquark collapse $d_{\mathrm{crit}}^{\mathrm{dq}} > 0$ and above by obtuse $120^\circ$ collapse $d_{\mathrm{crit}}^{\mathrm{obt}} < 2\sqrt{3}\,H$.
2. **Protocol A Obeys an $H$-Independent Universal Collapse Asymptote ($L_{\min}^{\mathrm{crit}} \approx \text{const}$):** Under Protocol A, window pinching ($\ell_* = 0.48\min_m L_m$) dominates collapse and pushes $d_{\mathrm{crit}}^{(A)}$ far above $d_{\mathrm{Steiner}}^{\mathrm{collapse}} = 0$ (and far below $d_{\mathrm{Steiner}}^{\mathrm{obtuse}} = 2\sqrt{3}H$), deep inside the valid EST regime ($L_{\min}/\xi_0 \approx 7.8\text{–}12.9 \gg 1$). Strikingly, $d_{\mathrm{crit}}^{(A,\mathrm{dq})}$ is **nearly independent of $H$** for all $H > H_{\min}$:
   - `prompt_4case` ($2\ln 3$): $d_{\mathrm{crit}}^{(A,\mathrm{dq})} = 3.167 \to 3.181 \to 3.179$ (`fix`, $L_{\min}/\xi_0 \approx 9.9$) and $3.382 \to 3.393 \to 3.400$ (`exp`, $L_{\min}/\xi_0 \approx 10.6$) across $H = 3.0, 3.75, 4.5$!
   - **Analytical origin:** $K_\parallel(\omega) = M_J\omega^2 + \frac{3}{2}\sigma_0\omega\coth(\omega L_b)$ is *strictly independent of $H$*, $K_\perp(\omega)$ depends on $L_3$ only via an exponentially small IR correction once $L_3 \gg L_b$, and $\ell_* = 0.48\,d/\sqrt{3}$ depends solely on $d$. Moreover, on the obtuse side, collapse occurs at the exact same critical short-arm length $L_3(d_{\mathrm{crit}}^{\mathrm{obt}}) \approx L_b(d_{\mathrm{crit}}^{\mathrm{dq}})$ (matching to $< 1\%$ at $H = 3.0$!).
3. **Protocol B Eliminates Window Pinching, Reveals Junction-Stiffening Enhancement, and Isolates Genuine Arm-Pair Merging:** Allowing the disk to shift toward $Q_3$ at full radius $\ell = 0.32\,H$ rescues the Y-junction signal down to **$4.4\times\text{–}15\times$ smaller $d$** than Protocol A (and out to $d/H \approx 2.7\text{–}3.3$ on the obtuse side, approaching $2\sqrt{3}H = 3.464 H$):
   - At $H = 3.0$ (`prompt_4case`, $2\ln 3$): $d_{\mathrm{crit}}^{(B,\mathrm{dq})} = 0.4249 \pm 0.0034$ (`fix`, $L_{\min}/\xi_0 = 1.33$) and $0.7736 \pm 0.0054$ (`exp`, $L_{\min}/\xi_0 = 2.41$) — both **strictly inside the valid EST regime** ($L_{\min} > \xi_0$), proving that **arm-1/arm-2 boundary merging ($f_{\mathrm{merge}|A}$ jumping from $23\% \to 71\%$) + forced leftward-edge crowding still drive diquark collapse at a finite $d_{\mathrm{crit}}^{(B)} \sim (2.3\text{–}4.2)\,\xi_0 > 0$ even without window pinching!**
   - At intermediate $d/H \approx 0.45\text{–}0.65$, shortening $L_b = d/\sqrt{3}$ **stiffens** $K_\parallel(0) = \frac{3\sqrt{3}\sigma_0}{2d}$ and suppresses junction jitter ($\sigma_{J,x}$ drops from $0.917 \to 0.808$ at $H=3.0$) *before* arm-pair merging dominates, producing a genuine **stiffening peak** above the equilateral value ($+0.066$ at $H=2.5$ `fix`, $+0.044$ at $H=3.0$ `exp`).
   - At larger $H \ge 3.75$ ($R_{\mathrm{eq}} \ge 2.5$), Protocol B's $2\ln 3$ crossing under `prompt_4case` is pushed down to $d_{\mathrm{crit}}^{(B)} = 0.24\text{–}0.25$ ($L_{\min}/\xi_0 \approx 0.75 < 1$, sub-EST core-overlap scale), whereas the strong-resolution $2.15\ln 3$ crossing remains cleanly in the EST regime at $d = 0.690 \pm 0.005$ (`fix`, $L_{\min}/\xi_0 = 2.15$) and $0.939 \pm 0.004$ (`exp`, $L_{\min}/\xi_0 = 2.93$).
4. **Independent Vibrational Confirmation of Diquark Collapse:** Exact Peschel Gaussian star-graph entropy along $H = 2.5$ (Protocol B) shows $\Delta\tilde{S}^{(1)}_{\mathrm{vib}} = \tilde{S}^{(1)}_{\mathrm{vib},Y} - \tilde{S}^{(1)}_{\mathrm{vib},QD}$ collapsing smoothly from $+0.634$ near $d_{\mathrm{eq}}$ ($d=2.50$) down to $+0.056$ ($d=1.62$), $+0.013$ ($d=0.75$), and $-0.015$ ($d=0.30$), independently mirroring the topological diquark collapse as $d \to 0$.

---

## 3. Part 1: Exact Equilateral Onset Altitudes $H_{\min}(\xi_0)$ ($N = 32{,}768$)

Evaluated at $d = d_{\mathrm{eq}} = 2H/\sqrt{3}$, $x_0 = H/3$, $\ell = 0.32\,H = 0.48\,R_{\mathrm{eq}}$ ($M_J = 0.1355, \xi_0 = 0.185$):

| Distribution | Convention | $H_{\min}(2\ln 3)$ | $R_{\mathrm{eq},\min}(2\ln 3)$ | $H_{\min}(2.15\ln 3)$ | $R_{\mathrm{eq},\min}(2.15\ln 3)$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| $P_{\mathrm{fix}}(\xi)$ | `prompt_4case` (PRIMARY) | $2.713 \pm 0.006$ | $1.809$ | $3.189 \pm 0.007$ | $2.126$ |
| $P_{\mathrm{fix}}(\xi)$ | `exact_donnelly` | $2.178 \pm 0.004$ | $1.452$ | $2.400 \pm 0.005$ | $1.600$ |
| $P_{\mathrm{fix}}(\xi)$ | `strict_core_zero` | $3.494 \pm 0.015$ | $2.329$ | $4.029 \pm 0.015$ | $2.686$ |
| $P_{\mathrm{exp}}(\xi)$ | `prompt_4case` (PRIMARY) | $2.913 \pm 0.005$ | $1.942$ | $3.436 \pm 0.006$ | $2.291$ |
| $P_{\mathrm{exp}}(\xi)$ | `exact_donnelly` | $2.154 \pm 0.004$ | $1.436$ | $2.376 \pm 0.006$ | $1.584$ |
| $P_{\mathrm{exp}}(\xi)$ | `strict_core_zero` | $4.422 \pm 0.015$ | $2.948$ | $> 4.50$ | $> 3.00$ |

**Sub-threshold peak verification ($N = 32{,}768$) at $H \in \{1.5, 2.0, 2.5\}$:**
- **$H = 1.50$ ($R_{\mathrm{eq}}=1.00$):** All 3 conventions remain strictly below $2\ln 3$ for all $d$ under both protocols. Protocol B peak: `prompt_4case` $= 1.5257 \pm 0.0042$ (`fix`), $1.5431 \pm 0.0033$ (`exp`); `exact_donnelly` $= 1.5941$ (`fix`), $1.7963$ (`exp`); $d=0$ Model-QD $= 1.4748$ (`fix`), $1.4024$ (`exp`).
- **$H = 2.00$ ($R_{\mathrm{eq}}=1.33$):** `prompt_4case` peak $= 1.8899 \pm 0.0036$ (`fix`), $1.8673 \pm 0.0031$ (`exp`) — strictly $< 2\ln 3$ everywhere. Under `exact_donnelly` Protocol B (`exp`), junction stiffening lifts the $d = 0.90$ peak to $2.2365 \pm 0.0057 > 2\ln 3$ (creating a small stiffening island with $d_{\mathrm{crit}}^{\mathrm{dq}} = 0.7577 \pm 0.0024$).
- **$H = 2.50$ ($R_{\mathrm{eq}}=1.67$):**
  - `prompt_4case` equilateral peak $= 2.1055 \pm 0.0029$ (`fix`), $2.0457 \pm 0.0032$ (`exp`). Even at the Protocol B stiffening peak ($d = 1.125 = 0.45\,H$), `prompt_4case` reaches $2.1712 \pm 0.0029$ (`fix`, still $8.9\sigma$ below $2\ln 3$) and $2.1047 \pm 0.0043$ (`exp`, $21.6\sigma$ below $2\ln 3$).
  - `exact_donnelly` cleanly exceeds BOTH $2\ln 3$ and $2.15\ln 3$ (peak $2.4977 \pm 0.0047$ `fix`, $2.5615 \pm 0.0057$ `exp`), yielding complete two-sided phase boundaries!

---

## 4. Part 3: High-Precision Phase Boundary Tables $d_{\mathrm{crit}}(H, \xi_0)$ ($N = 32{,}768$)

### 4.1 Primary Threshold: $\max_{x_0}\tilde{S}_{\mathrm{internal}} = 2\ln 3 = 2.197225$

*(Classical landmarks: $d_{\mathrm{Steiner}}^{\mathrm{collapse}} = 0$; $d_{\mathrm{eq}}/H = 1.1547$; $d_{\mathrm{Steiner}}^{\mathrm{obtuse}}/H = 3.4641$. Obtuse branch scanned for $H \in \{2.50, 3.00, 3.75\}$.)*

| $H\sqrt{\sigma_0}$ ($R_{\mathrm{eq}}$) | Dist. | Proto. | Convention | $d_{\mathrm{crit}}^{\mathrm{dq}} \pm \sigma_{\mathrm{num}}$ | $d_{\mathrm{crit}}^{\mathrm{dq}}/H$ | $L_{\min}^{\mathrm{dq}}/\xi_0$ | $d_{\mathrm{crit}}^{\mathrm{obt}} \pm \sigma_{\mathrm{num}}$ | $d_{\mathrm{crit}}^{\mathrm{obt}}/H$ | $L_{\min}^{\mathrm{obt}}/\xi_0$ |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **2.00** (1.33) | `exp` | B | `exact_donnelly` | $0.7577 \pm 0.0024$ | 0.379 | 2.36 | — | — | — |
| **2.50** (1.67) | `fix` | **A** | `exact_donnelly` | $2.5248 \pm 0.0013$ | 1.010 | **7.88** | $3.4860 \pm 0.0225$ | 1.394 | **8.07** |
| **2.50** (1.67) | `fix` | **B** | `exact_donnelly` | $0.3689 \pm 0.0004$ | 0.148 | **1.15** | $7.7905 \pm 0.0078$ | 3.116 | **1.36** |
| **2.50** (1.67) | `exp` | **A** | `exact_donnelly` | $2.5115 \pm 0.0008$ | 1.005 | **7.84** | $3.4621 \pm 0.0025$ | 1.385 | **8.11** |
| **2.50** (1.67) | `exp` | **B** | `exact_donnelly` | $0.0221 \pm 0.0005$ | 0.009 | 0.07* | $7.8339 \pm 0.0155$ | 3.134 | **1.29** |
| **3.00** (2.00) | `fix` | **A** | **`prompt_4case`** | **$3.1670 \pm 0.0019$** | **1.056** | **9.88** | **$4.0488 \pm 0.0114$** | **1.350** | **9.90** |
| **3.00** (2.00) | `fix` | **B** | **`prompt_4case`** | **$0.4249 \pm 0.0034$** | **0.142** | **1.33** | **$8.7934 \pm 0.0019$** | **2.931** | **2.49** |
| **3.00** (2.00) | `fix` | **A** | `exact_donnelly` | $2.5408 \pm 0.0023$ | 0.847 | 7.93 | $5.1489 \pm 0.0033$ | 1.716 | 8.18 |
| **3.00** (2.00) | `exp` | **A** | **`prompt_4case`** | **$3.3815 \pm 0.0015$** | **1.127** | **10.55** | **$3.6325 \pm 0.0040$** | **1.211** | **10.55** |
| **3.00** (2.00) | `exp` | **B** | **`prompt_4case`** | **$0.7736 \pm 0.0054$** | **0.258** | **2.41** | **$8.0920 \pm 0.0158$** | **2.697** | **3.59** |
| **3.00** (2.00) | `exp` | **A** | `exact_donnelly` | $2.5208 \pm 0.0011$ | 0.840 | 7.87 | $5.0801 \pm 0.0058$ | 1.693 | 8.29 |
| **3.75** (2.50) | `fix` | **A** | **`prompt_4case`** | **$3.1806 \pm 0.0016$** | **0.848** | **9.93** | **$6.4826 \pm 0.0045$** | **1.729** | **10.15** |
| **3.75** (2.50) | `fix` | **B** | **`prompt_4case`** | **$0.2388 \pm 0.0008$** | **0.064** | 0.75* | **$12.3972 \pm 0.0053$** | **3.306** | 0.93* |
| **3.75** (2.50) | `fix` | **A** | `exact_donnelly` | $2.5511 \pm 0.0036$ | 0.680 | 7.96 | $7.6805 \pm 0.0060$ | 2.048 | 8.29 |
| **3.75** (2.50) | `fix` | **A** | `strict_core_zero` | $4.0359 \pm 0.0023$ | 1.076 | 12.60 | $4.7528 \pm 0.0027$ | 1.267 | 12.85 |
| **3.75** (2.50) | `fix` | **B** | `strict_core_zero` | $1.0388 \pm 0.0004$ | 0.277 | 3.24 | $10.8491 \pm 0.0130$ | 2.893 | 3.34 |
| **3.75** (2.50) | `exp` | **A** | **`prompt_4case`** | **$3.3934 \pm 0.0005$** | **0.905** | **10.59** | **$6.0303 \pm 0.0030$** | **1.608** | **10.86** |
| **3.75** (2.50) | `exp` | **B** | **`prompt_4case`** | **$0.2459 \pm 0.0012$** | **0.066** | 0.77* | **$12.1020 \pm 0.0118$** | **3.227** | **1.39** |
| **3.75** (2.50) | `exp` | **A** | `exact_donnelly` | $2.5326 \pm 0.0014$ | 0.675 | 7.90 | $7.5902 \pm 0.0016$ | 2.024 | 8.43 |
| **4.50** (3.00) | `fix` | **A** | **`prompt_4case`** | **$3.1787 \pm 0.0025$** | **0.706** | **9.92** | — | — | — |
| **4.50** (3.00) | `fix` | **B** | **`prompt_4case`** | **$0.1107 \pm 0.0002$** | **0.025** | 0.35* | — | — | — |
| **4.50** (3.00) | `fix` | **A** | `exact_donnelly` | $2.5806 \pm 0.0037$ | 0.573 | 8.05 | — | — | — |
| **4.50** (3.00) | `fix` | **A** | `strict_core_zero` | $4.1251 \pm 0.0021$ | 0.917 | 12.87 | — | — | — |
| **4.50** (3.00) | `fix` | **B** | `strict_core_zero` | $0.7957 \pm 0.0051$ | 0.177 | 2.48 | — | — | — |
| **4.50** (3.00) | `exp` | **A** | **`prompt_4case`** | **$3.3996 \pm 0.0038$** | **0.755** | **10.61** | — | — | — |
| **4.50** (3.00) | `exp` | **B** | **`prompt_4case`** | **$0.0158 \pm 0.0015$** | **0.004** | 0.05* | — | — | — |
| **4.50** (3.00) | `exp` | **A** | `exact_donnelly` | $2.6044 \pm 0.0009$ | 0.579 | 8.13 | — | — | — |
| **4.50** (3.00) | `exp` | **B** | `strict_core_zero` | $1.9454 \pm 0.0140$ | 0.432 | 6.07 | — | — | — |

*\*Asterisk marks sub-EST core-overlap crossings ($L_{\min} < \xi_0$) where $H$ is large enough that Protocol B sustains $>2\ln 3$ until the two base quarks physically merge inside a single intrinsic tube width.*

### 4.2 Strong-Resolution Threshold: $\max_{x_0}\tilde{S}_{\mathrm{internal}} = 2.15\ln 3 = 2.362016$

| $H\sqrt{\sigma_0}$ | Dist. | Proto. | Convention | $d_{\mathrm{crit}}^{\mathrm{dq}} \pm \sigma_{\mathrm{num}}$ | $L_{\min}^{\mathrm{dq}}/\xi_0$ | $d_{\mathrm{crit}}^{\mathrm{obt}} \pm \sigma_{\mathrm{num}}$ | $L_{\min}^{\mathrm{obt}}/\xi_0$ |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **2.50** | `fix` | A | `exact_donnelly` | $2.7775 \pm 0.0034$ | 8.67 | $3.0389 \pm 0.0022$ | 8.77 |
| **2.50** | `exp` | A | `exact_donnelly` | $2.7489 \pm 0.0045$ | 8.58 | $3.0452 \pm 0.0023$ | 8.76 |
| **2.50** | `exp` | B | `exact_donnelly` | $0.3921 \pm 0.0054$ | 1.22 | — | — |
| **3.00** | `fix` | B | `prompt_4case` | $1.3287 \pm 0.0020$ | 4.15 | $1.5290 \pm 0.0014$ (stiff. island) | 4.77 |
| **3.00** | `fix` | A | `exact_donnelly` | $2.8813 \pm 0.0006$ | 8.99 | $4.6676 \pm 0.0054$ | 8.93 |
| **3.00** | `exp` | A | `exact_donnelly` | $2.7959 \pm 0.0031$ | 8.73 | $4.6388 \pm 0.0061$ | 8.98 |
| **3.00** | `fix` | B | `exact_donnelly` | $0.3712 \pm 0.0005$ | 1.16 | $9.6778 \pm 0.0081$ | 1.11 |
| **3.00** | `exp` | B | `exact_donnelly` | $0.0723 \pm 0.0009$ | 0.23 | $9.6659 \pm 0.0112$ | 1.13 |
| **3.75** | `fix` | **A** | **`prompt_4case`** | **$3.7540 \pm 0.0018$** | **11.72** | **$5.4610 \pm 0.0037$** | **11.75** |
| **3.75** | `fix` | **B** | **`prompt_4case`** | **$0.6903 \pm 0.0049$** | **2.15** | **$11.4176 \pm 0.0095$** | **2.45** |
| **3.75** | `exp` | **A** | **`prompt_4case`** | **$4.0190 \pm 0.0012$** | **12.54** | **$4.9270 \pm 0.0064$** | **12.58** |
| **3.75** | `exp` | **B** | **`prompt_4case`** | **$0.9387 \pm 0.0044$** | **2.93** | **$10.8475 \pm 0.0142$** | **3.34** |
| **4.50** | `fix` | **A** | **`prompt_4case`** | **$3.7708 \pm 0.0018$** | **11.77** | — | — |
| **4.50** | `fix` | **B** | **`prompt_4case`** | **$0.5525 \pm 0.0024$** | **1.72** | — | — |
| **4.50** | `exp` | **A** | **`prompt_4case`** | **$4.0494 \pm 0.0134$** | **12.64** | — | — |
| **4.50** | `exp` | **B** | **`prompt_4case`** | **$0.6292 \pm 0.0020$** | **1.96** | — | — |

---

## 5. Physical Mechanism Breakdown ($H = 3.00$, $P_{\mathrm{exp}}$, `prompt_4case`)

Comparing Protocol A vs Protocol B at identical $(H, d)$ cleanly separates the three competing physical mechanisms: **window pinching** (loss of $P_A$ as $\ell_* \to 0$), **arm-1/arm-2 boundary merging** ($f_{\mathrm{merge}|A} \equiv P(s < 3\ln 3 \mid \text{Regime A})$), and **anisotropic junction jitter** ($\sigma_{J,x}, \sigma_{J,y}$):

| $d$ ($d/H$) | $\sigma_{J,x}, \sigma_{J,y}$ | Proto A $\ell_*$ | Proto A $\tilde{S}$ | A: $P_A$ | A: $f_{\mathrm{merge}|A}$ | Proto B $(x_0^*, \ell^*)$ | Proto B $\tilde{S}$ | B: $P_A$ | B: $f_{\mathrm{merge}|A}$ | B: $P(A\land 3\ln 3)$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.15 (0.05) | 0.544, 0.641 | 0.04 | 0.134 | 0.00 | — | (1.05, 0.96) | 2.103 | 0.14 | **0.71** | 0.04 |
| 0.36 (0.12) | 0.648, 0.741 | 0.10 | 0.287 | 0.00 | 0.50 | (0.94, 0.96) | 2.138 | 0.18 | **0.58** | 0.08 |
| 0.60 (0.20) | 0.710, 0.797 | 0.17 | 0.443 | 0.00 | 0.75 | (0.91, 0.96) | 2.173 | 0.19 | **0.43** | 0.11 |
| 0.90 (0.30) | 0.760, 0.838 | 0.25 | 0.664 | 0.00 | 0.63 | (0.85, 0.96) | **2.225** | 0.22 | 0.33 | 0.15 |
| 1.35 (0.45) | 0.808, 0.874 | 0.37 | 1.044 | 0.02 | 0.47 | (0.68, 0.96) | **2.286** | 0.24 | **0.23** | **0.19** |
| 1.95 (0.65) | 0.851, 0.899 | 0.54 | 1.553 | 0.05 | 0.46 | (0.56, 0.96) | 2.273 | 0.24 | 0.28 | 0.17 |
| 3.46 (1.15, eq) | 0.917, 0.917 | 0.96 | **2.242** | 0.22 | 0.26 | (1.00, 0.96) | 2.242 | 0.22 | 0.26 | 0.17 |
| 6.15 (2.05) | 0.979, 0.885 | 0.59 | 1.599 | 0.05 | 0.50 | (2.04, 0.96) | 2.220 | 0.21 | 0.29 | 0.15 |
| 8.25 (2.75) | 1.010, 0.811 | 0.30 | 0.950 | 0.00 | 0.62 | (2.04, 0.96) | 2.184 | 0.21 | 0.26 | 0.16 |
| 9.60 (3.20) | 1.025, 0.693 | 0.11 | 0.284 | 0.00 | — | (2.04, 0.96) | 2.007 | 0.20 | 0.32 | 0.14 |

**Three distinct collapse regimes:**
1. **Protocol A (Window Pinching):** As $d$ moves away from $d_{\mathrm{eq}}$ in either direction, $\ell_* = 0.48 L_{\min}$ shrinks linearly, causing $P_A = P(r_J + \xi_{\max} < \ell_*)$ to collapse from $22\% \to 10\% \to 0\%$ while simultaneously raising $f_{\mathrm{merge}|A}$ from $26\% \to 48\%$. This drives collapse at $d_{\mathrm{crit}}^{(A,\mathrm{dq})} = 3.382$ and $d_{\mathrm{crit}}^{(A,\mathrm{obt})} = 3.633$.
2. **Protocol B Diquark Side (Arm-1/Arm-2 Merging + Edge Crowding):** Keeping $\ell = 0.96$ fixed preserves $P_A \approx 22\text{–}24\%$ down to $d \approx 0.90$, and junction stiffening ($\sigma_{J,x}: 0.917 \to 0.808$) temporarily boosts $\tilde{S}$ to $2.286$ at $d = 1.35$. Below $d \approx 0.90$, however, avoiding $Q_{1,2}$ forces $x_0^* \to \sqrt{\ell^2 - d^2/4}$ while arms 1 & 2 exit the left rim of $\partial V$ within separation $\le d$, driving $f_{\mathrm{merge}|A}$ sharply from $23\% \to 43\% \to 58\% \to 71\%$ and cutting $P(A \land 3\ln 3)$ from $19\% \to 4\%$, crossing $2\ln 3$ at $d_{\mathrm{crit}}^{(B,\mathrm{dq})} = 0.7736$.
3. **Protocol B Obtuse Side (Longitudinal Soft-Mode Delocalization):** As $d \to 2\sqrt{3}H$, $K_\perp(0) \sim \sigma_0/L_3 \to \infty$ pins transverse jitter ($\sigma_{J,y}: 0.917 \to 0.693$), whereas $K_\parallel(0) \to \frac{3\sigma_0}{4H}$ remains soft and longitudinal jitter **grows** ($\sigma_{J,x}: 0.917 \to 1.025$) even as $x_J^*$ approaches $Q_3$! Because the probe cannot pass $x_0^* = H - \ell = 2.04$, longitudinal fluctuations sweep $\vec{x}_J$ out the right rim past $Q_3$, driving $\tilde{S}$ below $2\ln 3$ at $d_{\mathrm{crit}}^{(B,\mathrm{obt})} = 8.092$ ($2.70\,H$, well before $3.464\,H$).

---

## 6. Part 4: $\xi_0 = 0.185 \pm 0.006$ Uncertainty Propagation & $M_J = 0$ Benchmark ($N = 32{,}768$)

### 6.1 Flux-Tube Width Uncertainty $\xi_0 \in \{0.179, 0.185, 0.191\}$ ($\Lambda_{\mathrm{UV}} = 1/\xi_0$)

| $H$ | Dist. | Proto. | Convention | $d_{\mathrm{crit}}^{\mathrm{dq}}(0.185) \pm \sigma_{\mathrm{num}}$ | $\pm \Delta_{\xi_0}$ | $[d_{\mathrm{crit}}(0.179),\; d_{\mathrm{crit}}(0.191)]$ |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **2.50** | `fix` | A | `exact_donnelly` | $2.5248 \pm 0.0013$ | $\pm 0.0516$ | $[2.4908,\; 2.5940]$ |
| **2.50** | `fix` | B | `exact_donnelly` | $0.3689 \pm 0.0004$ | $\pm 0.0317$ | $[0.3347,\; 0.3982]$ |
| **2.50** | `exp` | A | `exact_donnelly` | $2.5115 \pm 0.0008$ | $\pm 0.0799$ | $[2.4344,\; 2.5942]$ |
| **3.00** | `fix` | **A** | **`prompt_4case`** | **$3.1670 \pm 0.0019$** | **$\pm 0.0337$** | **$[3.1336,\; 3.2009]$** |
| **3.00** | `fix` | **B** | **`prompt_4case`** | **$0.4249 \pm 0.0034$** | **$\pm 0.0289$** | **$[0.3984,\; 0.4562]$** |
| **3.00** | `fix` | A | `exact_donnelly` | $2.5408 \pm 0.0023$ | $\pm 0.0705$ | $[2.5099,\; 2.6509]$ |
| **3.00** | `exp` | **A** | **`prompt_4case`** | **$3.3815 \pm 0.0015$** | **$\pm 0.0585$** | **$[3.2990,\; 3.4159]$** |
| **3.00** | `exp` | **B** | **`prompt_4case`** | **$0.7736 \pm 0.0054$** | **$\pm 0.0949$** | **$[0.6556,\; 0.8453]$** |
| **3.00** | `exp` | A | `exact_donnelly` | $2.5208 \pm 0.0011$ | $\pm 0.0766$ | $[2.4501,\; 2.6032]$ |

*(At $H = 2.50$, the `prompt_4case` equilateral peak shifts from $2.1187 \to 2.1055 \to 2.0905$ (`fix`) and $2.0626 \to 2.0457 \to 2.0296$ (`exp`) across $\xi_0 \in \{0.179, 0.185, 0.191\}$, remaining strictly below $2\ln 3$ throughout the entire $\xi_0$ error band.)*

### 6.2 Massless Junction Benchmark ($M_J = 0$, $\Lambda_{\mathrm{UV}} = 1/\xi_0 = 5.4054$)

Because the massive junction's effective UV cutoff is $\Lambda_{\mathrm{eff}} = \frac{3\sigma_0}{2 M_J} \approx 11.07 > \Lambda_{\mathrm{UV}} = 5.4054$, setting $M_J = 0$ with cutoff $\Lambda_{\mathrm{UV}} = \xi_0^{-1}$ **reduces** equilateral junction jitter ($\sigma_J$: $0.8963 \to 0.8001$ at $H=2.5$; $0.9171 \to 0.8240$ at $H=3.0$). This raises `prompt_4case` peaks (pushing $d_{\mathrm{crit}}^{\mathrm{dq}}$ downward) while mildly suppressing Regime-C double-arm crossings in `exact_donnelly`:

| $H$ | Dist. | Proto. | Convention | $d_{\mathrm{crit}}^{\mathrm{dq}}(M_J=0) \pm \sigma_{\mathrm{num}}$ | $d_{\mathrm{crit}}^{\mathrm{dq}}(M_J=0.1355)$ | Shift $\Delta d_{\mathrm{crit}}$ |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **2.50** | `fix` | B | **`prompt_4case`** | **$0.9873 \pm 0.0042$** ($L_{\min}/\xi_0=3.08$) | N/A ($<2\ln 3$) | Opens stiffening island! |
| **2.50** | `fix` | A | `exact_donnelly` | $2.5514 \pm 0.0026$ | $2.5248 \pm 0.0013$ | $+0.0266$ |
| **2.50** | `fix` | B | `exact_donnelly` | $0.3699 \pm 0.0005$ | $0.3689 \pm 0.0004$ | $+0.0010$ |
| **2.50** | `exp` | A | `exact_donnelly` | $2.6307 \pm 0.0029$ | $2.5115 \pm 0.0008$ | $+0.1192$ |
| **2.50** | `exp` | B | `exact_donnelly` | $0.0840 \pm 0.0030$ | $0.0221 \pm 0.0005$ | $+0.0619$ |
| **3.00** | `fix` | **A** | **`prompt_4case`** | **$3.0198 \pm 0.0024$** | $3.1670 \pm 0.0019$ | $-0.1472$ |
| **3.00** | `fix` | **B** | **`prompt_4case`** | **$0.3736 \pm 0.0024$** | $0.4249 \pm 0.0034$ | $-0.0513$ |
| **3.00** | `exp` | **A** | **`prompt_4case`** | **$3.2626 \pm 0.0066$** | $3.3815 \pm 0.0015$ | $-0.1189$ |
| **3.00** | `exp` | **B** | **`prompt_4case`** | **$0.5929 \pm 0.0025$** | $0.7736 \pm 0.0054$ | $-0.1807$ |
| **3.00** | `fix` | A | `exact_donnelly` | $2.5673 \pm 0.0054$ | $2.5408 \pm 0.0023$ | $+0.0265$ |
| **3.00** | `exp` | A | `exact_donnelly` | $2.6117 \pm 0.0041$ | $2.5208 \pm 0.0011$ | $+0.0909$ |

---

## 7. Peschel Vibrational Entropy & Total FTE$^2$ along $H = 2.50$

Using [`peschel_star.py`](file:///home/antigravity/phys_2026_001/vibrational/peschel_star.py) ($a = \xi_0 = 0.185, M_J = 0.1355$) evaluated at the optimal `prompt_4case` ($P_{\mathrm{exp}}$) probes along $T_{\mathrm{iso}}(2.50, d)$:

| $d$ ($d/H$) | Proto B $\tilde{S}_{\mathrm{int}}$ (`p4`) | Proto B $\tilde{S}^{(1)}_{\mathrm{vib},Y}$ | Proto B $\tilde{S}^{(1)}_{\mathrm{vib},QD}$ | $\Delta\tilde{S}^{(1)}_{\mathrm{vib}}$ | $\tilde{S}^{(1)}_{\mathrm{tot},Y}$ | $\Delta\tilde{S}^{(2)}_{\mathrm{vib}}$ ($q=2$) | Proto A $\tilde{S}^{(1)}_{\mathrm{vib},Y}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $0$ (Model-QD) | 1.888 | — | 0.463 | 0.000 | 2.350 | 0.000 | 0.000 |
| 0.30 (0.12) | 2.002 | 0.311 | 0.326 | **$-0.015$** | 2.314 | $-0.010$ | 0.000 |
| 0.75 (0.30) | 2.051 | 0.339 | 0.326 | **$+0.013$** | 2.390 | $+0.009$ | 0.000 |
| 1.12 (0.45) | 2.108 | 0.367 | 0.335 | **$+0.032$** | 2.475 | $+0.022$ | 0.832 |
| 1.62 (0.65) | 2.094 | 0.390 | 0.335 | **$+0.056$** | 2.484 | $+0.039$ | 0.866 |
| 2.12 (0.85) | 2.052 | 0.836 | 0.335 | **$+0.501$** | 2.888 | $+0.254$ | 0.973 |
| 2.50 (1.00) | 2.048 | 0.968 | 0.335 | **$+0.634$** | 3.017 | $+0.341$ | 1.041 |
| 2.89 (1.15, eq) | 2.008 | 1.008 | 0.463 | **$+0.545$** | 3.016 | $+0.325$ | 0.995 |
| 3.50 (1.40) | 2.041 | 1.068 | 0.434 | **$+0.634$** | 3.109 | $+0.377$ | 1.138 |
| 6.00 (2.40) | 2.052 | 0.970 | 0.326 | **$+0.644$** | 3.022 | $+0.405$ | 0.317 |
| 8.00 (3.20) | 1.853 | 1.008 | 0.326 | **$+0.682$** | 2.861 | $+0.439$ | 0.162 |

- **Vibrational diquark collapse:** Under Protocol B, as $d$ drops from $2.50 \to 1.62 \to 0.75 \to 0.30$, shifting the probe right to avoid $Q_{1,2}$ pulls both short arms completely inside $B_\ell(x_0)$ so only arm 3 crosses $\partial V$ — reducing the vibrational cut count from 3 to 1 (matching Model-QD) and collapsing $\Delta\tilde{S}^{(1)}_{\mathrm{vib}}$ from $+0.634 \to +0.056 \to +0.013 \to -0.015$ (and $\Delta\tilde{S}^{(2)}_{\mathrm{vib}}$ from $+0.341 \to +0.039 \to +0.009 \to -0.010$).
- **Total FTE$^2$ boost:** Adding the strictly positive vibrational excess $\Delta\tilde{S}^{(q)}_{\mathrm{vib}} \approx +0.55\text{–}0.68$ ($q=1$) / $+0.33\text{–}0.38$ ($q=2$) near $d_{\mathrm{eq}}$ strongly reinforces the Y-vs-QD separation even at $H = 2.50$ ($\tilde{S}^{(1)}_{\mathrm{tot},Y} \approx 3.02\text{–}3.11$ vs Model-QD $2.35\text{–}2.47$).
