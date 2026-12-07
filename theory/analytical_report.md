# Analytical Derivations & Symbolic Verification Report (PHYS-2026-001)

**Title:** Baryonic Y-Junction Flux Tube Entanglement Tomography in $(2+1)$D $SU(3)$ Yang–Mills Theory  
**Verification Script:** [`verify_analytics.py`](file:///home/antigravity/phys_2026_001/theory/verify_analytics.py)  
**Structured Results:** [`sympy_verification.json`](file:///home/antigravity/phys_2026_001/theory/sympy_verification.json)  
**Status:** **100% PASS** on all symbolic (SymPy 1.14) and high-precision numerical (NumPy/SciPy/mpmath 50-digit) checks.

---

## Executive Summary of Exact Results

| Claim / Identity | Exact Analytical Result | Verification Status & Precision |
| :--- | :--- | :--- |
| Baryon singlet $\|\psi_B\rangle$ & $SU(3)$ invariance | $\|\psi_B\rangle = \frac{1}{\sqrt{6}}\sum_{a,b,c}\epsilon_{abc}\|a\rangle_1\|b\rangle_2\|c\rangle_3$, $T_{\text{tot}}^a\|\psi_B\rangle = 0$ | Symbolic exact (`0` residual for all 8 Gell-Mann generators) |
| Pairwise baryon vs meson Casimir | $\langle T_i\cdot T_j\rangle_B = -\frac{2}{3} = \frac{1}{2}\langle T_1\cdot T_2\rangle_M$, $C_F = \frac{4}{3}$ | Symbolic exact |
| Clebsch–Gordan $\mathbf{3}\otimes\mathbf{3} = \bar{\mathbf{3}}_A \oplus \mathbf{6}_S$ | $C_2(\bar{\mathbf{3}}_A)=\frac{4}{3}$, $C_2(\mathbf{6}_S)=\frac{10}{3}$, $w_{\mathbf{6}_S} = 0$, $w_{\bar{\mathbf{3}}_A} = 1$ | Symbolic exact ($9\times 9$ unitary $U_{\text{CG}}$) |
| Edge-mode spectra ($F_{\text{eff}} = 3,2,1$ & 2-cut) | $F_{\text{eff}}=3$: $\rho_V = \frac{1}{27}I_{27}$, $S^{(q)}=3\ln 3$; $F_{\text{eff}}=2$ & 2-cut: $\rho_V = \frac{1}{9}I_9$, $S^{(q)}=2\ln 3$; $F_{\text{eff}}=1$: $\rho_V=[1]$, $S^{(q)}=0$ | Symbolic exact for general $q \ge 1$ and $q=1,\dots,5$ replica traces |
| Effective inverse propagator $K(\omega)$ | $K(\omega) = M_J \omega^2 I_2 + \sigma_0 \sum_{m=1}^3 \omega\coth(\omega L_m)(\hat{n}_m\otimes\hat{n}_m)$ | Symbolic exact (splitting, EL eq., cross-term $= 0$, on-shell action) |
| IR/UV convergence of $\Sigma_J$ ($M_J > 0$) | $\det K(0) = \frac{3\sigma_0^2}{4}\frac{L_1+L_2+L_3}{L_1 L_2 L_3} > 0$; $K(\omega)^{-1} = \frac{1}{M_J\omega^2}I_2 - \frac{3\sigma_0}{2 M_J^2|\omega|^3}I_2 + O(\omega^{-4})$ | Symbolic exact; quad error $\le 5.78\times 10^{-14}$ |
| **T1** Static Hessian identity | $\frac{1}{2}\vec{\eta}_J^T K(0)\vec{\eta}_J = \sigma_0 \cdot \text{[2nd-order Taylor term of }\sum_m\|\vec{x}_m - (\vec{x}_J^*+\vec{\eta}_J)\|]$ | Symbolic exact for arbitrary $(L_1,L_2,L_3,\theta_0)$; max numerical rel. err. $2.23\times 10^{-16}$ across 7 triangles |
| **T2** Symmetric $M_J=0$ junction broadening | $\langle\eta_{J,x}^2\rangle(R) = \frac{2}{3\pi\sigma_0}\left[\ln(\Lambda R) + \ln\!\left(\frac{4 e^{\gamma_E}}{\pi}\right)\right] + \frac{2}{3\pi\sigma_0}\frac{e^{-2\Lambda R}}{\Lambda R} + \dots$ | Symbolic Mellin proof; 50-digit err. $0.0$; slope ratio to meson $= 4/3$ |
| $T_{\text{iso}}(H, d)$ Fermat–Steiner geometry | $L_1=L_2=\frac{d}{\sqrt{3}}$, $L_3 = H - \frac{d}{2\sqrt{3}}$; equil. $d=\frac{2H}{\sqrt{3}}$; $120^\circ$ deg. $d=2\sqrt{3}H$; $K(\omega)$ strictly diagonal | Symbolic exact |

---

## Part (a): $SU(3)$ Gauge Edge-Mode Decomposition & $q$-Replica Polyakov-Loop Proof

### 1. Color-Singlet Baryon State and Pairwise Casimir Identity

In $(2+1)$D $SU(3)$ Yang–Mills theory, three static fundamental quarks at $\vec{x}_1, \vec{x}_2, \vec{x}_3$ are joined at the Y-junction $\vec{x}_J$ by three fundamental ($\mathbf{3}$) Wilson lines contracted with the unique $SU(3)$-invariant totally antisymmetric Levi-Civita tensor $\epsilon_{a_1 a_2 a_3}$:
$$|\psi_B\rangle = \frac{1}{\sqrt{6}} \sum_{a,b,c=1}^{3} \epsilon_{abc}\, |a\rangle_1 \otimes |b\rangle_2 \otimes |c\rangle_3 \in \mathbf{3}\otimes\mathbf{3}\otimes\mathbf{3}.$$

Direct symbolic evaluation in $\mathbb{C}^{27}$ using the eight $3\times 3$ Gell-Mann generators $T^a = \lambda^a/2$ ($a = 1,\dots,8$) confirms:
1. Normalization: $\langle\psi_B|\psi_B\rangle = \frac{1}{6}\sum_{a,b,c} |\epsilon_{abc}|^2 = \frac{6}{6} = 1$.
2. Exact global $SU(3)$ invariance: $(T_1^a + T_2^a + T_3^a)|\psi_B\rangle = 0$ for all $a = 1,\dots,8$, equivalently $(g\otimes g\otimes g)|\psi_B\rangle = \det(g)|\psi_B\rangle = |\psi_B\rangle$ for all $g\in SU(3)$.
3. Quadratic Casimir and pairwise color correlation:
   $$\sum_{a=1}^8 (T^a)^2 = C_F I_3 = \frac{4}{3} I_3, \qquad \langle\psi_B|\sum_{a=1}^8 T_i^a T_j^a|\psi_B\rangle = -\frac{1}{2} C_F = -\frac{2}{3} = \frac{1}{2}\langle\psi_M|\sum_{a=1}^8 T_1^a T_2^a|\psi_M\rangle \quad (i\neq j).$$
   This factor of $1/2$ is the exact algebraic origin of the Model-$\Delta$ effective tension $\sigma_\Delta = \frac{1}{2}\sigma_0$.

### 2. Extended Hilbert Space & Boundary Link Splitting Across $\partial V$

Following the lattice gauge theory extended Hilbert space construction (Donnelly 2012; Ghosh–Soni–Trivedi 2015; Amorosso–Syritsyn–Venugopalan 2024/2025), the physical gauge-invariant Hilbert space $\mathcal{H}_{\text{phys}}$ is embedded into $\mathcal{H}_{\text{ext}} = \mathcal{H}_V \otimes \mathcal{H}_{\bar V}$ by splitting each flux-tube link $\ell$ crossing $\partial V$ carrying irreducible representation $R$ (dimension $d_R$) into two half-links $\ell_V \subset V$ and $\ell_{\bar V} \subset \bar V$:
$$|R; a, b\rangle_\ell \;\longmapsto\; \frac{1}{\sqrt{d_R}} \sum_{c=1}^{d_R} |R; a, c\rangle_{\ell_V} \otimes |R; c, b\rangle_{\ell_{\bar V}},$$
reflecting the Peter–Weyl multiplication law $D^{(R)}_{ab}(U_{\ell_V} U_{\ell_{\bar V}}) = \sum_{c=1}^{d_R} D^{(R)}_{ac}(U_{\ell_V}) D^{(R)}_{cb}(U_{\ell_{\bar V}})$ with normalized wavefunctions $\psi_{R,ab}(U) = \sqrt{d_R}\, D^{(R)}_{ab}(U)$.

Below we construct the exact reduced density matrix $\rho_V = \mathrm{Tr}_{\bar V}(|\Psi_{\text{ext}}\rangle\langle\Psi_{\text{ext}}|)$ and Rényi spectrum $S^{(q)}(\rho_V) = \frac{1}{1-q}\ln\mathrm{Tr}(\rho_V^q)$ for all four topological boundary-crossing sectors of Proposition 1.

#### Case 1: $F_{\text{eff}} = 3$ (Three Disjoint Fundamental Strands Exiting $\partial V$)
With the Y-junction inside $V$, all three static quarks in $\bar V$, and the three arms crossing $\partial V$ through three pairwise disjoint boundary arcs, each arm $m\in\{1,2,3\}$ carries an independent fundamental ($\mathbf{3}$, $d_{\mathbf{3}}=3$) edge-mode index $c_m \in \{1,2,3\}$. Contracting the interior junction indices with $\epsilon_{a_1 a_2 a_3}$ defines $3^3 = 27$ interior basis states:
$$|c_1, c_2, c_3\rangle_V = \frac{1}{\sqrt{6}} \sum_{a_1,a_2,a_3=1}^{3} \epsilon_{a_1 a_2 a_3}\, |\mathbf{3}; a_1, c_1\rangle_{1,V}\, |\mathbf{3}; a_2, c_2\rangle_{2,V}\, |\mathbf{3}; a_3, c_3\rangle_{3,V}.$$
Their Gram matrix is strictly orthonormal:
$$\langle c'_1, c'_2, c'_3 | c_1, c_2, c_3 \rangle_V = \frac{1}{6}\sum_{a_1,a_2,a_3} \epsilon_{a_1 a_2 a_3}^2\, \delta_{c'_1 c_1}\delta_{c'_2 c_2}\delta_{c'_3 c_3} = \delta_{c'_1 c_1}\delta_{c'_2 c_2}\delta_{c'_3 c_3}.$$
The exterior half-links terminate on the static quarks in $\bar V$ to form $27$ orthonormal exterior states $|c_1,c_2,c_3\rangle_{\bar V}$, yielding the exact maximally entangled edge-mode state:
$$|\Psi_B^{(F_{\text{eff}}=3)}\rangle = \frac{1}{3^{3/2}} \sum_{c_1,c_2,c_3=1}^{3} |c_1,c_2,c_3\rangle_V \otimes |c_1,c_2,c_3\rangle_{\bar V}.$$
Tracing out $\mathcal{H}_{\bar V}$ gives:
$$\rho_V^{(3)} = \frac{1}{27} I_{27}, \qquad \mathrm{spec}\!\left(\rho_V^{(3)}\right) = \left\{\frac{1}{27} \text{ (mult. }27\text{)}\right\}, \qquad S^{(q)}\!\left(\rho_V^{(3)}\right) = \ln 27 = 3\ln 3 \approx 3.29583687 \quad \forall\, q \ge 1.$$

#### Case 2: $F_{\text{eff}} = 2$ (Arms 1 & 2 Overlap on $\partial V$, Disjoint from Arm 3)
When arms $1$ and $2$ overlap within a single connected boundary patch $p_{12} \subset \partial V$ (disjoint from arm $3$'s exit patch $p_3$), their two fundamental Wilson lines share the same boundary gauge transport $U_{12}$ and decompose via the exact $SU(3)$ Clebsch–Gordan expansion:
$$\mathbf{3} \otimes \mathbf{3} = \bar{\mathbf{3}}_A \oplus \mathbf{6}_S, \qquad D^{(\mathbf{3})}_{a_1 b_1}(U_{12})\, D^{(\mathbf{3})}_{a_2 b_2}(U_{12}) = \sum_{R \in \{\bar{\mathbf{3}}_A, \mathbf{6}_S\}} \sum_{\mu,\nu=1}^{d_R} C^{(R,\mu)}_{a_1 a_2} \left(C^{(R,\nu)}_{b_1 b_2}\right)^* D^{(R)}_{\mu\nu}(U_{12}).$$
We explicitly construct the $9\times 9$ unitary Clebsch–Gordan matrix $U_{\text{CG}} = [V_{\bar{\mathbf{3}}_A} \mid V_{\mathbf{6}_S}]$ with:
- Antisymmetric antitriplet $\bar{\mathbf{3}}_A$ ($d=3$, $C_2 = \frac{4}{3}$): $C^{(\bar{\mathbf{3}}_A, \bar c)}_{a_1 a_2} = \frac{1}{\sqrt{2}}\epsilon_{\bar c a_1 a_2}$ ($\bar c = 1,2,3$),
- Symmetric sextet $\mathbf{6}_S$ ($d=6$, $C_2 = \frac{10}{3}$): $|aa\rangle$ ($a=1,2,3$) and $\frac{1}{\sqrt{2}}(|ab\rangle + |ba\rangle)$ ($a < b$).

Contracting the interior Y-junction tensor $\epsilon_{a_1 a_2 a_3}$ against the two channels yields:
1. **Strict vanishing of the symmetric $\mathbf{6}_S$ channel**: Because $C^{(\mathbf{6}_S,\mu)}_{a_1 a_2} = +C^{(\mathbf{6}_S,\mu)}_{a_2 a_1}$ while $\epsilon_{a_1 a_2 a_3} = -\epsilon_{a_2 a_1 a_3}$,
   $$\sum_{a_1,a_2=1}^3 \epsilon_{a_1 a_2 a_3}\, C^{(\mathbf{6}_S,\mu)}_{a_1 a_2} = 0 \quad \forall\, a_3 \in \{1,2,3\},\; \mu \in \{1,\dots,6\} \implies \big\|(P_{\mathbf{6}_S} \otimes I_3)|\psi_B\rangle\big\|^2 = 0.$$
2. **Unit weight on the antisymmetric $\bar{\mathbf{3}}_A$ channel**:
   $$\sum_{a_1,a_2=1}^3 \epsilon_{a_1 a_2 a_3}\, C^{(\bar{\mathbf{3}}_A,\bar c)}_{a_1 a_2} = \frac{1}{\sqrt{2}}\sum_{a_1,a_2=1}^3 \epsilon_{a_1 a_2 a_3} \epsilon_{\bar c a_1 a_2} = \sqrt{2}\,\delta_{\bar c, a_3} \implies \big\|(P_{\bar{\mathbf{3}}_A} \otimes I_3)|\psi_B\rangle\big\|^2 = 1.$$
   In the Clebsch–Gordan basis, $(U_{\text{CG}}^\dagger \otimes I_3)|\psi_B\rangle = \frac{1}{\sqrt{3}}\sum_{c=1}^3 |\bar{\mathbf{3}}_A, c\rangle_{12} \otimes |\mathbf{3}, c\rangle_3$.

Splitting the merged link $\ell_{12}$ (purely in $\bar{\mathbf{3}}_A$, $d_{\bar{\mathbf{3}}}=3$) and arm 3's link $\ell_3$ (in $\mathbf{3}$, $d_{\mathbf{3}}=3$) across $\partial V$ produces $3\times 3 = 9$ orthonormal interior states $|\alpha, c_3\rangle_V = \frac{1}{\sqrt{3}}\sum_{a=1}^3 |\bar{\mathbf{3}}_A; a, \alpha\rangle_{\ell_{12},V}|\mathbf{3}; a, c_3\rangle_{\ell_3,V}$ and:
$$|\Psi_B^{(F_{\text{eff}}=2)}\rangle = \frac{1}{3}\sum_{\alpha=1}^3\sum_{c_3=1}^3 |\alpha, c_3\rangle_V \otimes |\alpha, c_3\rangle_{\bar V} \in (\bar{\mathbf{3}}_A \otimes \mathbf{3})_V \otimes (\mathbf{3}\otimes\bar{\mathbf{3}})_{\bar V}.$$
Tracing out $\mathcal{H}_{\bar V}$ gives:
$$\rho_V^{(2)} = \frac{1}{9} I_9, \qquad \mathrm{spec}\!\left(\rho_V^{(2)}\right) = \left\{\frac{1}{9} \text{ (mult. }9\text{)}\right\}, \qquad S^{(q)}\!\left(\rho_V^{(2)}\right) = \ln 9 = 2\ln 3 \approx 2.19722458 \quad \forall\, q \ge 1.$$

> **Remark on the $\mathbf{6}_S$ suppression:** Because $w_{\mathbf{6}_S} \equiv 0$ is enforced identically by gauge invariance at the antisymmetric baryon vertex $\epsilon_{abc}$, there is **no** $\ln 6$ or $\ln(6\times 3) = \ln 18$ contamination when two arms overlap on $\partial V$.

#### Case 3: $F_{\text{eff}} = 1$ (All Three Strands Merge into One Connected Boundary Arc)
When all three strands share a single boundary link $U$ crossing $\partial V$, $\mathbf{3}\otimes\mathbf{3}\otimes\mathbf{3} = \mathbf{1}_A \oplus \mathbf{8}_{M_1} \oplus \mathbf{8}_{M_2} \oplus \mathbf{10}_S$, and contraction with $\epsilon_{a_1 a_2 a_3}$ projects strictly onto the trivial singlet $\mathbf{1}_A$ ($d_{\mathbf{1}} = 1$):
$$\frac{1}{6}\sum_{a,b} \epsilon_{a_1 a_2 a_3} \epsilon_{b_1 b_2 b_3} U_{a_1 b_1} U_{a_2 b_2} U_{a_3 b_3} = \det(U) = 1 = D^{(\mathbf{1})}(U),$$
verified symbolically for an arbitrary $3\times 3$ matrix $U$. Thus the cut Hilbert space has dimension $1$:
$$\rho_V^{(1)} = [1], \qquad S^{(q)}\!\left(\rho_V^{(1)}\right) = \ln 1 = 0 \quad \forall\, q \ge 1.$$

#### Case 4: Single-Arm Full Crossing (Junction Outside $V$, 1 Entry + 1 Exit)
When the junction $J \in \bar V$ and one fundamental arm (say arm 1) enters $V$ at $p_{\text{in}}$ and exits at $p_{\text{out}}$, arm 1's Wilson line splits as $U_1 = U_{1,\text{ext1}} U_{1,V} U_{1,\text{ext2}}$, generating $3\times 3 = 9$ orthonormal interior states $|c_{\text{in}}, c_{\text{out}}\rangle_V = |\mathbf{3}; c_{\text{in}}, c_{\text{out}}\rangle_{1,V}$ paired with $9$ orthonormal exterior states $|c_{\text{in}}, c_{\text{out}}\rangle_{\bar V}$ (whose Gram matrix $\frac{1}{6}\sum_{a}\epsilon_{a_1 a_2 a_3}^2 I_9 = I_9$):
$$|\Psi_B^{(\text{2-cut})}\rangle = \frac{1}{3}\sum_{c_{\text{in}},c_{\text{out}}=1}^3 |c_{\text{in}}, c_{\text{out}}\rangle_V \otimes |c_{\text{in}}, c_{\text{out}}\rangle_{\bar V} \implies \rho_V^{(\text{2-cut})} = \frac{1}{9} I_9, \quad S^{(q)} = 2\ln 3 \quad \forall\, q \ge 1.$$

### 3. $q$-Replica Polyakov-Loop Proof

On the $q$-sheeted Euclidean replica manifold $\mathcal{M}_q$ glued cyclically along $V$ ($r \to r+1 \pmod q$):
- On $q$ unglued single sheets ($Z_1^q$), each independent boundary cut $k\in\{1,\dots,F_{\text{eff}}\}$ carrying irrep $R_k$ forms $q$ separate closed color traces, contributing $\prod_{k=1}^{F_{\text{eff}}} d_{R_k}^q$.
- On the glued $q$-sheeted manifold ($Z_q$), cyclic identification of the $V$-side color indices merges the $q$ traces at cut $k$ into a **single** closed color loop winding $q$ times around the entangling surface $\partial V$, contributing a single factor $\mathrm{Tr}_{R_k}(I) = d_{R_k}$.

Consequently, the internal color factor in the replica ratio is exact and $q$-independent in $S^{(q)}$:
$$\frac{Z_q^{\text{color}}}{(Z_1^{\text{color}})^q} = \mathrm{Tr}\!\left(\rho_V^q\right) = \prod_{k=1}^{F_{\text{eff}}} d_{R_k}^{1-q} \implies S_{\text{int}}^{(q)} = \frac{1}{1-q}\ln\frac{Z_q^{\text{color}}}{(Z_1^{\text{color}})^q} = \sum_{k=1}^{F_{\text{eff}}} \ln d_{R_k},$$
verified symbolically for general $q$ and explicitly via cyclic matrix traces $\mathrm{Tr}(\rho_V^q)$ for $q = 1,2,3,4,5$ across all four cases:
- $F_{\text{eff}}=3$: $Z_q/Z_1^q = 27^{1-q} \in \{1, \frac{1}{27}, \frac{1}{729}, \frac{1}{19683}, \frac{1}{531441}\}$,
- $F_{\text{eff}}=2$ & single-arm 2-cut: $Z_q/Z_1^q = 9^{1-q} \in \{1, \frac{1}{9}, \frac{1}{81}, \frac{1}{729}, \frac{1}{6561}\}$,
- $F_{\text{eff}}=1$: $Z_q/Z_1^q = 1$.

### 4. Model-$\Delta$ Internal Color Conventions

In the $\Delta$-ansatz, $V_\Delta = \frac{\sigma_0}{2}\sum_{i<j}|\vec{x}_i - \vec{x}_j|$, each triangle edge carries tension $\sigma_\Delta = \frac{1}{2}\sigma_0$, reflecting $\langle T_i\cdot T_j\rangle_B = \frac{1}{2}\langle T_1\cdot T_2\rangle_M$. However, the lowest $SU(3)$ irrep dimensions are $d_{(p,q)} = \frac{1}{2}(p+1)(q+1)(p+q+2) \in \{1, 3, 6, 8, 10, 15, \dots\}$; in particular, **no $SU(3)$ irrep has dimension $\sqrt{3}$**. Two phenomenological internal-color conventions therefore exist for Model-$\Delta$:

| Probe Geometry $V$ | Model-Y (Exact $SU(3)$) | Model-$\Delta$ Conv. (i): Independent $\mathbf{3}$ ($\ln 3$/cut, $2\ln 3$/crossing) | Model-$\Delta$ Conv. (ii): Half-weight ($\frac{1}{2}\ln 3$/cut, $\ln 3$/crossing) |
| :--- | :---: | :---: | :---: |
| Disk enclosing 1 quark only ($V_1$) | $\ln 3$ (1 cut) | $2\ln 3$ (2 cuts — exceeds minimal $\mathbf{3}$ Gauss law) | $\ln 3$ (2 half-cuts — matches $\mathbf{3}$ Gauss law) |
| Small centered disk ($r < R/2$ in $T_{\text{sym}}$) | $3\ln 3$ ($F_{\text{eff}}=3$) | $0$ (interior cavity, 0 cuts) | $0$ (interior cavity, 0 cuts) |
| Large centered disk ($R/2 < r < R$ in $T_{\text{sym}}$) | $3\ln 3$ (3 cuts) | $6\ln 3$ (3 full crossings = 6 cuts) | $3\ln 3$ (3 full crossings = 6 half-cuts) |
| Slab slicing 2 edges (0 vertices enclosed) | $2\ln 3$ or $3\ln 3$ | $4\ln 3$ (2 full crossings = 4 cuts) | $2\ln 3$ (2 full crossings = 4 half-cuts) |
| Exact $SU(3)$ tensor-network realization? | **Yes** | Yes (per edge), violates single-quark $\mathbf{3}$ Gauss law unless edges lock at vertices | **No** ($\sqrt{3}\notin\{d_{(p,q)}\}$); phenomenological Casimir-scaled weight |

Crucially, for the **central disk tomography signature** ($r < R/2$ in $T_{\text{sym}}(R)$), **both** Model-$\Delta$ conventions predict an empty interior cavity ($S_{\text{int}}^{(\Delta)} \to 0$ in the rigid limit), sharply contrasting with Model-Y's $3\ln 3$ plateau and Model-QD's $2\ln 3$ cap.

---

## Part (b): Exact Gaussian Path Integral for $S_{\text{EST}}^{(Y)}$ and Geometry

### 1. Classical/Fluctuation Splitting and Exact Effective Inverse Propagator $K(\omega)$

The leading-order $(2+1)$D Euclidean effective string action for a baryonic Y-junction with junction mass $M_J \ge 0$, string tension $\sigma_0 > 0$, junction displacement $\vec{\eta}_J(\tau)\in\mathbb{R}^2$, and transverse arm displacements $u_m(s_m,\tau)$ ($s_m \in [0, L_m]$) is:
$$S_{\text{EST}}^{(Y)}[\vec{\eta}_J, \{u_m\}] = \int_{-\infty}^{\infty} d\tau \left[\frac{M_J}{2}|\partial_\tau\vec{\eta}_J|^2 + \frac{\sigma_0}{2}\sum_{m=1}^3 \int_0^{L_m} ds_m \Big((\partial_\tau u_m)^2 + (\partial_{s_m} u_m)^2\Big)\right],$$
with boundary conditions $u_m(0,\tau) = \vec{\eta}_J(\tau)\cdot\hat{n}_m$ (junction continuity) and $u_m(L_m,\tau) = 0$ (fixed static quark).

Using the Fourier convention $f(\tau) = \int_{-\infty}^\infty \frac{d\omega}{2\pi} e^{-i\omega\tau}\tilde{f}(\omega)$, we split each arm field into its on-shell classical profile plus a homogeneous Dirichlet fluctuation:
$$\tilde{u}_m(s_m,\omega) = \tilde{u}_{m,\text{cl}}(s_m,\omega) + \delta\tilde{u}_m(s_m,\omega), \qquad \tilde{u}_{m,\text{cl}}(s_m,\omega) = g_m(s_m,\omega)\,(\tilde{\vec{\eta}}_J(\omega)\cdot\hat{n}_m),$$
where the classical transfer kernel is
$$g_m(s_m,\omega) = \frac{\sinh(\omega(L_m - s_m))}{\sinh(\omega L_m)}, \qquad \lim_{\omega\to 0} g_m(s_m,\omega) = 1 - \frac{s_m}{L_m},$$
and $\delta\tilde{u}_m(0,\omega) = \delta\tilde{u}_m(L_m,\omega) = 0$.

Symbolic verification confirms:
1. $(-\partial_s^2 + \omega^2) u_{m,\text{cl}} = 0$, $u_{m,\text{cl}}(0,\omega) = \vec{\eta}_J(\omega)\cdot\hat{n}_m$, $u_{m,\text{cl}}(L_m,\omega) = 0$.
2. Exact decoupling: the cross-term integral vanishes identically via integration by parts (verified explicitly for polynomial $\delta u = s(L-s)$ and arbitrary Fourier modes $\sin(k\pi s/L)$, $k\in\mathbb{Z}_+$).
3. Exact on-shell arm action:
   $$\int_0^{L_m} ds_m \Big(\omega^2 |u_{m,\text{cl}}|^2 + |\partial_{s_m} u_{m,\text{cl}}|^2\Big) = -\tilde{u}_{m,\text{cl}}^*(0,\omega)\,\partial_{s_m}\tilde{u}_{m,\text{cl}}(0,\omega) = \omega\coth(\omega L_m)\, |\tilde{\vec{\eta}}_J(\omega)\cdot\hat{n}_m|^2.$$

Integrating out the decoupled Gaussian fluctuations $\{\delta u_m\}$ yields the exact effective action $S_{\text{eff}}[\vec{\eta}_J] = \frac{1}{2}\int_{-\infty}^\infty \frac{d\omega}{2\pi} \tilde{\vec{\eta}}_J(\omega)^\dagger K(\omega)\tilde{\vec{\eta}}_J(\omega)$ with $2\times 2$ effective inverse propagator:
$$K(\omega) = M_J \omega^2 I_2 + \sigma_0 \sum_{m=1}^3 \omega\coth(\omega L_m)\, (\hat{n}_m \otimes \hat{n}_m).$$

For any Fermat–Steiner junction (where $\hat{e}_1,\hat{e}_2,\hat{e}_3$, and hence $\hat{n}_1,\hat{n}_2,\hat{n}_3$, meet at mutual $120^\circ$ angles), $\sum_{m=1}^3 (\hat{n}_m\otimes\hat{n}_m) = \frac{3}{2}I_2$ independently of the overall orientation $\theta_0$. Writing $c_m(\omega) \equiv \sigma_0\omega\coth(\omega L_m) > 0$, the exact trace and determinant are:
$$\mathrm{tr}\,K(\omega) = 2 M_J \omega^2 + c_1 + c_2 + c_3, \qquad \det K(\omega) = (M_J\omega^2)^2 + M_J\omega^2(c_1+c_2+c_3) + \frac{3}{4}(c_1 c_2 + c_2 c_3 + c_3 c_1) > 0.$$

### 2. IR and UV Absolute Convergence of $\Sigma_J = \int_{-\infty}^\infty \frac{d\omega}{2\pi} K(\omega)^{-1}$

1. **IR regularity ($\omega \to 0$):** Using $\omega\coth(\omega L_m) = \frac{1}{L_m} + \frac{L_m}{3}\omega^2 - \frac{L_m^3}{45}\omega^4 + O(\omega^6)$,
   $$K(0) = \sigma_0 \sum_{m=1}^3 \frac{1}{L_m} (\hat{n}_m \otimes \hat{n}_m).$$
   For arbitrary unit-normal angles $(\alpha_1,\alpha_2,\alpha_3)$,
   $$\det K(0) = \sigma_0^2 \left[\frac{\sin^2(\alpha_1-\alpha_2)}{L_1 L_2} + \frac{\sin^2(\alpha_2-\alpha_3)}{L_2 L_3} + \frac{\sin^2(\alpha_3-\alpha_1)}{L_3 L_1}\right].$$
   Hence $K(0)$ is strictly positive definite ($\det K(0) > 0$, $\mathrm{tr}\,K(0) > 0$) **if and only if** the three unit normals are non-collinear ($\mathrm{span}\{\hat{n}_1,\hat{n}_2,\hat{n}_3\} = \mathbb{R}^2$). If all three are collinear ($\sin(\alpha_i-\alpha_j)=0$), $\det K(0) = 0$. For a Fermat–Steiner junction ($\sin^2(2\pi/3) = \frac{3}{4}$),
   $$\det K(0) = \frac{3\sigma_0^2}{4} \frac{L_1 + L_2 + L_3}{L_1 L_2 L_3} > 0,$$
   so $K(\omega)^{-1}$ is bounded at $\omega = 0$ with $\|K(\omega)^{-1}\|_2 \le \lambda_{\min}(K(0))^{-1} < \infty$: **no IR divergence exists**.

2. **UV convergence ($|\omega| \to \infty$):** Since $\omega\coth(\omega L_m) = |\omega| + O(|\omega|e^{-2|\omega|L_m})$ and $\sum_m (\hat{n}_m\otimes\hat{n}_m) = \frac{3}{2}I_2$,
   $$K(\omega) = \left(M_J \omega^2 + \frac{3}{2}\sigma_0|\omega|\right) I_2 + O\!\left(|\omega|e^{-2|\omega|L_{\min}}\right).$$
   For any **$M_J > 0$**:
   $$K(\omega)^{-1} = \left(\frac{1}{M_J\omega^2} - \frac{3\sigma_0}{2 M_J^2 |\omega|^3} + \frac{9\sigma_0^2}{4 M_J^3 \omega^4} + O(|\omega|^{-5})\right) I_2 \quad (|\omega|\to\infty),$$
   which is $O(\omega^{-2})$ and hence **absolutely integrable on $(-\infty,\infty)$ with no UV cutoff required**. (For $M_J = 0$, $K(\omega)^{-1} \sim \frac{2}{3\sigma_0|\omega|}I_2$, producing a logarithmic UV divergence regulated by $|\omega|\le\Lambda$.)

### 3. Exact Equal-Time ($\tau = 0$) Covariance Formulas & Variance Decomposition

Because $\vec{\eta}_J$, $\delta u_1$, $\delta u_2$, and $\delta u_3$ are mutually independent zero-mean Gaussian fields, the **complete** equal-time ($\tau = 0$) covariance structure of the coupled $(\vec{\eta}_J, \{u_m(s)\})$ system—directly consumed by the numerical tomography engine—is:

1. **Junction $2\times 2$ covariance:**
   $$\Sigma_J = \langle \vec{\eta}_J(0)\vec{\eta}_J(0)^T \rangle = \frac{1}{\pi}\int_0^\infty d\omega\, K(\omega)^{-1} \qquad (\text{integrate to }\Lambda\text{ when }M_J = 0).$$
2. **Junction–arm cross-covariance:**
   $$\langle \eta_{J,i}(0)\, u_m(s, 0)\rangle = \frac{1}{\pi}\int_0^\infty d\omega\, \frac{\sinh(\omega(L_m - s))}{\sinh(\omega L_m)}\, \big[K(\omega)^{-1}\hat{n}_m\big]_i.$$
   Notice that for any $s > 0$, $g_m(s,\omega) \sim e^{-\omega s}$ decays exponentially, so this integral is UV-convergent even when $M_J = 0$. At the endpoints, $\langle\eta_{J,i}(0) u_m(0,0)\rangle = [\Sigma_J\hat{n}_m]_i$ and $\langle\eta_{J,i}(0) u_m(L_m,0)\rangle = 0$.
3. **Arm–arm cross- and auto-covariance:**
   $$\langle u_m(s, 0)\, u_n(s', 0)\rangle = \delta_{mn}\, G_{\text{Dir}}^{(m)}(s, s'; L_m) + C_{mn}^{\text{junc}}(s, s'),$$
   where the junction-mediated cross-arm correlation (present for all $m,n\in\{1,2,3\}$) is:
   $$C_{mn}^{\text{junc}}(s, s') = \frac{1}{\pi}\int_0^\infty d\omega\, \frac{\sinh(\omega(L_m - s))}{\sinh(\omega L_m)}\frac{\sinh(\omega(L_n - s'))}{\sinh(\omega L_n)}\, \Big(\hat{n}_m^T K(\omega)^{-1}\hat{n}_n\Big),$$
   and the single-arm Dirichlet Green's function $G_{\text{Dir}}^{(m)}(s,s'; L_m) = \langle\delta u_m(s,0)\delta u_m(s',0)\rangle$ admits three equivalent representations (with $s_< = \min(s,s')$, $s_> = \max(s,s')$):
   $$G_{\text{Dir}}^{(m)}(s, s'; L_m) = \frac{1}{\pi\sigma_0}\sum_{k=1}^{\infty} \frac{1}{k}\sin\!\left(\frac{k\pi s}{L_m}\right)\sin\!\left(\frac{k\pi s'}{L_m}\right) = \frac{1}{\pi\sigma_0}\int_0^\infty \frac{d\omega}{\omega}\frac{\sinh(\omega s_<)\sinh(\omega(L_m - s_>))}{\sinh(\omega L_m)} = \frac{1}{2\pi\sigma_0}\ln\left|\frac{\sin\left(\frac{\pi(s+s')}{2 L_m}\right)}{\sin\left(\frac{\pi(s-s')}{2 L_m}\right)}\right|.$$
   Numerical checks confirm the frequency integral agrees with the closed-form $\ln|\sin/\sin|$ to relative error $\le 2.65\times 10^{-15}$ across distinct pairs $(s, s')$.
4. **Exact transverse total variance decomposition along arm $m$:**
   $$w_m^2(s_m) \equiv \langle u_m(s_m, 0)^2\rangle = w_{\text{Dir}}^2(s_m; L_m) + w_{\text{junc}\to m}^2(s_m),$$
   with $w_{\text{junc}\to m}^2(s_m) = C_{mm}^{\text{junc}}(s_m, s_m)$ and UV-regulated Dirichlet variance (under frequency cutoff $|\omega|\le\Lambda$):
   $$w_{\text{Dir}}^2(s_m; L_m; \Lambda) = \frac{1}{\pi\sigma_0}\int_0^\Lambda \frac{d\omega}{\omega}\frac{\sinh(\omega s_m)\sinh(\omega(L_m - s_m))}{\sinh(\omega L_m)} = \frac{1}{2\pi\sigma_0}\ln\!\left(\frac{2 e^{\gamma_E}\Lambda L_m}{\pi}\sin\frac{\pi s_m}{L_m}\right) + O\!\left(e^{-2\Lambda\min(s_m, L_m-s_m)}\right).$$

> **Subtlety for Numerical Tomography (Frequency Integral vs. Sharp Mode Sum):** Both the frequency-cutoff integral ($|\omega|\le\Lambda$) and the sharp mode sum ($k\le N_{\max} \approx \Lambda L_m/\pi$) share the **exact same** asymptotic logarithmic term and finite constant $\ln\!\left(\frac{2 e^{\gamma_E}\Lambda L_m}{\pi}\sin\frac{\pi s_m}{L_m}\right)$ (verified at $s=L/2$ to $1.11\times 10^{-16}$ and off-center $s=0.27 L$ to $3.64\times 10^{-14}$). However, the sharp mode sum exhibits $O((\Lambda L_m)^{-1})$ Gibbs ripples and step discontinuities whenever $\Lambda L_m/\pi$ crosses a half-integer, whereas the continuous frequency integral is smooth in $(s_m, L_m, \Lambda)$, vanishes cleanly at $s_m \in \{0, L_m\}$, and guarantees a strictly positive-definite joint covariance matrix across $(\vec{\eta}_J, \{u_m(s_{m,k})\})$ (verified on a 5-variable asymmetric joint covariance test with $\lambda_{\min} = 0.36665 > 0$). By contrast, point-splitting ($|s-s'| = 1/\Lambda$) or exponential damping ($e^{-k\pi/(\Lambda L_m)}$) removes the $e^{\gamma_E}$ factor, corresponding to a simple rescaling $\Lambda_{\text{exp}} = e^{\gamma_E}\Lambda_{\text{freq}} \approx 1.78107\,\Lambda_{\text{freq}}$.

### 4. Verification Test T1: Static Limit vs. Total String Length Hessian

Expanding $V_{\text{stat}}(\vec{x}_J^* + \vec{\eta}_J) = \sigma_0 \sum_{m=1}^3 |\vec{x}_m - (\vec{x}_J^* + \vec{\eta}_J)|$ around the Fermat–Steiner point $\vec{x}_J^*$:
$$|\vec{r}_m - \vec{\eta}_J| = L_m - \hat{e}_m\cdot\vec{\eta}_J + \frac{|\vec{\eta}_J|^2 - (\hat{e}_m\cdot\vec{\eta}_J)^2}{2 L_m} + O(|\vec{\eta}_J|^3) = L_m - \hat{e}_m\cdot\vec{\eta}_J + \frac{(\hat{n}_m\cdot\vec{\eta}_J)^2}{2 L_m} + O(|\vec{\eta}_J|^3).$$
Summing over $m=1,2,3$, the linear term $-\sum_m \hat{e}_m\cdot\vec{\eta}_J = 0$ vanishes by Fermat–Steiner force balance, leaving:
$$V_{\text{stat}}(\vec{x}_J^* + \vec{\eta}_J) = \sigma_0\sum_{m=1}^3 L_m + \frac{1}{2}\vec{\eta}_J^T K(0)\vec{\eta}_J + O(|\vec{\eta}_J|^3).$$
This identity is verified **symbolically** for arbitrary $(L_1, L_2, L_3, \theta_0)$ and **numerically** via 50-digit finite-difference Hessians on 7 acute and obtuse ($<120^\circ$) triangles:

| Test Triangle | Max Interior Angle | Arm Lengths $(L_1, L_2, L_3)$ | Force Balance Err. | Hessian Rel. Err. |
| :--- | :---: | :---: | :---: | :---: |
| Equilateral | $60.00^\circ$ | $(1.000, 1.000, 1.000)$ | $0.00$ | $1.87\times 10^{-16}$ |
| Isosceles acute | $66.80^\circ$ | $(0.693, 0.693, 1.054)$ | $0.00$ | $1.84\times 10^{-16}$ |
| Isosceles obtuse ($100^\circ$) | $100.00^\circ$ | $(1.386, 1.386, 0.314)$ | $1.11\times 10^{-16}$ | $9.59\times 10^{-17}$ |
| Isosceles obtuse ($118^\circ$) | $118.02^\circ$ | $(1.923, 1.923, 0.039)$ | $0.00$ | $3.40\times 10^{-18}$ |
| Scalene acute | $66.04^\circ$ | $(1.221, 1.434, 1.101)$ | $9.93\times 10^{-16}$ | $1.46\times 10^{-16}$ |
| Scalene obtuse ($105^\circ$) | $104.79^\circ$ | $(1.037, 2.449, 0.247)$ | $1.67\times 10^{-16}$ | $1.67\times 10^{-16}$ |
| Scalene obtuse ($118^\circ$) | $118.09^\circ$ | $(1.724, 2.414, 0.039)$ | $2.27\times 10^{-15}$ | $2.23\times 10^{-16}$ |

All 7 triangles pass well below the $10^{-14}$ requirement (max error $2.23\times 10^{-16}$, machine precision).

### 5. Verification Test T2: Symmetric-Arm $M_J = 0$ Integral & Asymptotic Slope

For $L_1 = L_2 = L_3 = R$ and $M_J = 0$, $K(\omega) = \frac{3}{2}\sigma_0\omega\coth(\omega R)\, I_2$, so:
$$\langle\eta_{J,x}^2\rangle(R) = \langle\eta_{J,y}^2\rangle(R) = \int_{-\Lambda}^{\Lambda} \frac{d\omega}{2\pi}\frac{2}{3\sigma_0}\frac{\tanh(\omega R)}{\omega} = \frac{2}{3\pi\sigma_0} \int_0^{\Lambda R} \frac{\tanh x}{x}\, dx.$$

Integrating by parts gives $\int_0^X \frac{\tanh x}{x}\,dx = \ln X + C + \int_X^\infty \frac{1 - \tanh x}{x}\, dx$, where $C = -\int_0^\infty \frac{\ln x}{\cosh^2 x}\,dx$. Using the Mellin transform
$$F(s) = \int_0^\infty \frac{x^{s-1}}{\cosh^2 x}\, dx = 2^{2-s}(1 - 2^{2-s})\,\Gamma(s)\,\zeta(s-1), \qquad F(1) = 1,$$
logarithmic differentiation at $s = 1$ using $\Gamma'(1) = -\gamma_E$, $\zeta(0) = -\frac{1}{2}$, and $\zeta'(0) = -\frac{1}{2}\ln(2\pi)$ yields:
$$C = -F'(1) = -\big(-3\ln 2 - \gamma_E + \ln(2\pi)\big) = \ln\!\left(\frac{4 e^{\gamma_E}}{\pi}\right) \approx 0.8187801401720233,$$
verified to 50 decimal digits (`mpmath` error $= 0.0$). Furthermore, the tail remainder is **strictly positive** with exact leading term:
$$\int_X^\infty \frac{1 - \tanh x}{x}\, dx = \int_X^\infty \frac{2 e^{-2x}}{x(1 + e^{-2x})}\, dx = +\frac{e^{-2X}}{X} + O\!\left(\frac{e^{-2X}}{X^2}\right) > 0,$$
giving:
$$\langle\eta_{J,x}^2\rangle(R) = \frac{2}{3\pi\sigma_0}\left[\ln(\Lambda R) + \ln\!\left(\frac{4 e^{\gamma_E}}{\pi}\right)\right] + \frac{2}{3\pi\sigma_0}\frac{e^{-2\Lambda R}}{\Lambda R} + O\!\left(\frac{e^{-2\Lambda R}}{(\Lambda R)^2}\right).$$

- **Asymptotic logarithmic slope:** $\frac{d\langle\eta_{J,x}^2\rangle}{d(\ln R)} = \frac{2}{3\pi\sigma_0} \approx 0.2122065908\,\sigma_0^{-1}$, which is exactly **$\frac{4}{3}$ times** the single-meson string midpoint broadening slope $\frac{1}{2\pi\sigma_0}$.
- **Physical junction mass ($M_J > 0$) effective UV cutoff:** For finite $M_J > 0$ at large $R \gg M_J/\sigma_0$, defining $\kappa \equiv \frac{3\sigma_0 R}{2 M_J}$,
  $$\langle\eta_{J,x}^2\rangle(R; M_J) = \frac{2}{3\pi\sigma_0}\int_0^\infty \frac{dx}{\frac{x^2}{\kappa} + x\coth x} = \frac{2}{3\pi\sigma_0}\left[\ln\!\left(\frac{3\sigma_0 R}{2 M_J}\right) + \ln\!\left(\frac{4 e^{\gamma_E}}{\pi}\right)\right] + O\!\left(\frac{M_J}{\sigma_0 R}\right),$$
  showing that $M_J > 0$ preserves the exact T2 slope $\frac{2}{3\pi\sigma_0}$ while dynamically supplying an effective UV cutoff $\Lambda_{\text{eff}} = \frac{3\sigma_0}{2 M_J}$ (verified numerically: at $\kappa = 10^4$, relative error is $9.97\times 10^{-6}$).

### 6. Exact Fermat–Steiner Geometry of $T_{\text{sym}}(R)$ and $T_{\text{iso}}(H, d)$

#### Symmetric Triangle $T_{\text{sym}}(R)$
- Vertices on circle of radius $R$ at mutual $120^\circ$ angles: $\vec{x}_m = R(\cos\theta_m,\sin\theta_m)$ with $\theta_m = \theta_0 + \frac{2\pi}{3}(m-1)$ ($\theta_0 = 0$ in the numerical engine; $\theta_0 = \frac{\pi}{2}$ for apex-up).
- Side length $a = \sqrt{3}\,R$, inradius $r_{\text{in}} = \frac{R}{2}$, Fermat–Steiner point $\vec{x}_J^* = (0,0)$, arm lengths $L_1 = L_2 = L_3 = R$.
- Total string lengths: $L_Y = 3R$, $\frac{1}{2}L_\Delta = \frac{3\sqrt{3}}{2}R$, ratio $L_Y / (\frac{1}{2}L_\Delta) = \frac{2}{\sqrt{3}} \approx 1.15470054$.
- Isotropic propagator: $K(\omega) = \left(M_J\omega^2 + \frac{3}{2}\sigma_0\omega\coth(\omega R)\right) I_2$.

#### Isosceles Triangle $T_{\text{iso}}(H, d)$
Base length $d > 0$ connecting $\vec{x}_1, \vec{x}_2$, apex $\vec{x}_3$ at perpendicular height $H > 0$ from the base midpoint (in the numerical engine's coordinates: $\vec{x}_3 = (H,0)$, $\vec{x}_{1,2} = (0,\pm d/2)$; in apex-up coordinates: $\vec{x}_3 = (0,H)$, $\vec{x}_{1,2} = (\pm d/2, 0)$).

For $0 < d < 2\sqrt{3}\,H$ (all interior angles $< 120^\circ$):
- **Fermat–Steiner distance from base midpoint along symmetry axis:** $y_J^* = \frac{d}{2\sqrt{3}}$ (so $\vec{x}_J^* = \left(\frac{d}{2\sqrt{3}}, 0\right)$ in engine coordinates).
- **Exact arm lengths:**
  $$L_1 = L_2 \equiv L_b = \frac{d}{\sqrt{3}}, \qquad L_3 = H - \frac{d}{2\sqrt{3}}.$$
- **Special geometric points:**
  1. **Equilateral point** ($L_1 = L_2 = L_3$): $d = \frac{2H}{\sqrt{3}}$, where $L_1 = L_2 = L_3 = \frac{2}{3}H \equiv R$ and $L_Y/(\frac{1}{2}L_\Delta) = \frac{2}{\sqrt{3}}$.
  2. **Obtuse $120^\circ$ degeneracy** ($L_3 \to 0^+$, apex angle $\alpha_3 = 2\arctan(d/(2H)) \to 120^\circ$): $d = 2\sqrt{3}\,H$, where $\vec{x}_J^* \to \vec{x}_3$, $L_1 = L_2 = 2H$, $L_3 = 0$, and $L_Y/(\frac{1}{2}L_\Delta) = \frac{4}{2+\sqrt{3}} = 8 - 4\sqrt{3} \approx 1.07179677$. For $d \ge 2\sqrt{3}\,H$, the Y-junction degenerates to a V-configuration pinned at $\vec{x}_3$.
  3. **Diquark collapse** ($d \to 0^+$ at fixed $H$): $L_1 = L_2 \to 0$, $y_J^* \to 0$, $L_3 \to H$, and $L_Y(H,d) = H + \frac{\sqrt{3}}{2}d \to H = \frac{1}{2}L_\Delta(H,0)$.
- **Exact diagonal $K(\omega)$ decomposition (by reflection symmetry across the symmetry axis):**
  Let $\parallel$ denote the direction along arm 3 ($\hat{e}_3$, i.e. $x$-axis in engine coordinates) and $\perp$ denote the direction perpendicular to arm 3 ($\hat{n}_3$, i.e. $y$-axis in engine coordinates). Then $K(\omega)$ is **strictly diagonal** for all $\omega$:
  $$K_{\parallel}(\omega) = M_J\omega^2 + \frac{3}{2}\sigma_0\,\omega\coth(\omega L_b) \qquad (\text{independent of } L_3!),$$
  $$K_{\perp}(\omega) = M_J\omega^2 + \sigma_0\!\left[\omega\coth(\omega L_3) + \frac{1}{2}\omega\coth(\omega L_b)\right].$$
  In particular:
  - As $d \to 0^+$ (diquark collapse, $L_b \to 0$): $K_\parallel(0) = \frac{3\sqrt{3}\sigma_0}{2d} \to \infty$ and $K_\perp(0) \sim \frac{\sqrt{3}\sigma_0}{2d} \to \infty$, with stiffness anisotropy $K_\parallel(0)/K_\perp(0) \to 3$ (the junction pins tightly to the diquark, fluctuating $3\times$ more softly perpendicular to the long arm than along it).
  - As $d \to 2\sqrt{3}H^-$ ($120^\circ$ degeneracy, $L_3 \to 0^+$): $K_\perp(0) \sim \frac{\sigma_0}{L_3} \to \infty$ while $K_\parallel(0) \to \frac{3\sigma_0}{4H}$ remains finite ($K_\perp(0)/K_\parallel(0) \to \infty$, pinning transverse fluctuations to the apex quark while leaving a soft longitudinal mode).
