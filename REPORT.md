# PHYS-2026-001 完整解答报告
## $(2+1)\text{D}\ SU(3)$ 杨-米尔斯理论中重子 Y 型结色流管与双夸克、$\Delta$ 弦的纠缠层析研究

> [!IMPORTANT]
> **最终判定结论：肯定解决（Positive Resolution，并附严格保守下界与 Model-$\Delta$ 软弦空腔堆积新现象的完整定量界定）。**
> 在格点测定参数 $\xi_0\sqrt{\sigma_0} = 0.185 \pm 0.006$ 与 $M_J/\sqrt{\sigma_0} = 0.1355 \pm 0.0036$ 下，尽管二维中心结量子晃动宽度极大（在 $R\sqrt{\sigma_0} = 2.5$ 处 $\sigma_{J,x} = 0.9412\,\sigma_0^{-1/2}$，$\sigma_{|\vec{\eta}_J|} = 1.3310\,\sigma_0^{-1/2}$），在允许层析窗口 $\ell_*(R) \in (2\xi_0, R/2)$ 内（最优值 $\ell_* \to (R/2)^-$，取 $\ell_* = 0.495\,R$），**仅凭内部色纠缠熵 $\tilde{S}_{\text{internal}}$ 本身**，Model-Y 在主约定（严格遵循第 2.4 节四情形规则的 `prompt_4case`）与无截断多臂边态计数（`exact_donnelly`）下，均在 $R\sqrt{\sigma_0} \le 2.5$（$\lesssim 1.12\text{ fm}$）的物理重子尺度内**以超高统计显著性突破 $2\ln 3 + 0.15\ln 3 = 2.362017\text{ nats}$ 阈值**，同时机械振动熵 $\tilde{S}_{\text{vibrational}}^{(q)}$ 进一步提供严格为正的 Y vs. QD 区分增益（$\Delta\tilde{S}_{\text{vib}}^{(1)} = +0.879\text{ nats}$，$q=2$ 为 $+0.510\text{ nats}$）。

---

## 首屏逐项核验结论表（Resolution Criterion Verification Ledger）

| 核验项 | 解决标准要求 | 本研究定量结果与误差界 | 状态 |
| :--- | :--- | :--- | :---: |
| **命题 1（群论与有效弦核）** | $SU(3)$ 边态计数（$3\ln 3 / 2\ln 3 / 0$，$\mathbf{6}_S$ 权重为 $0$）、$\mathbf{K}(\omega)$、IR/UV 收敛、$w_m^2(s_m)$ 及等时协方差，经 SymPy 验证 | 全量符号与 50 位高精度验证通过（[`theory/verify_analytics.py`](theory/verify_analytics.py)，`all_checks_passed = True`，最大残差 $\le 2.65\times 10^{-15}$） | **PASS** |
| **基准测试 T1–T5** | 全部 5 项强制测试（静力学 $<10^{-12}$、对数斜率 $<0.2\%$、ASV26 单臂、刚性阶梯、样本翻倍 $<0.3\%$） | T1: $6.32\times 10^{-13}$；T2: 相对误差 $1.31\times 10^{-15}$；T3: rel $L_2 = 0.50\%$ (`fix`) / $0.46\%$ (`exp`)；T4: $\le 4.44\times 10^{-16}$；T5: 翻倍变化 $0.05\%\text{–}0.25\%$（[`tomography/verification_results.json`](tomography/verification_results.json)） | **100% PASS** |
| **命题 2（临界尺度 $R_{\text{crit}}\sqrt{\sigma_0}$）** | 判定 $R_{\text{crit}} \le 2.5$ 存在性，对 $P_{\text{fix}}, P_{\text{exp}}$ 给出精确到小数点后两位的界、$\xi_0, M_J$ 误差带及 $>10\sigma_{\text{num}}$ 显著性 | **主约定 `prompt_4case`（纯内部色熵，突破 $2.15\ln 3$）：**<br>• $P_{\text{fix}}$：$R_{\text{crit}} = \mathbf{2.08 \pm 0.02}$（$2.081 \pm 0.003_{\text{num}} \pm 0.019_{\xi_0}^* \pm 0.002_{M_J}$）<br>• $P_{\text{exp}}$：$R_{\text{crit}} = \mathbf{2.22 \pm 0.02}$（$2.219 \pm 0.004_{\text{num}} \pm 0.023_{\xi_0} \pm 0.003_{M_J}$）<br>• $R=2.50$ 处余量（$N=65{,}536$）：`fix` $2.5717 \pm 0.0012$（**$+173.4\sigma_{\text{num}}$**），`exp` $2.4881 \pm 0.0018$（**$+71.4\sigma_{\text{num}}$**）<br>• 无截断 `exact_donnelly`：$R_{\text{crit}} = 1.54 \pm 0.03$ (`fix`) / $1.53 \pm 0.03$ (`exp`)<br>• 最严格保守下界 `strict_core_zero`（仅内部色熵）：$2.64 \pm 0.03$ (`fix`) / $3.24 \pm 0.04$ (`exp`)；计入 $\tilde{S}_{\text{vib}}^{(1)}$ 后降至 $1.16$ (`fix`) / $1.23$ (`exp`) | **肯定解决（Positive）** |
| **机械振动熵（Peschel 星形图）** | 离散星形谐振子图（$a \sim \xi_0$）计算 $\tilde{S}_{\text{vib}}^{(q)}$ 并检验次主导占比 | 纯态误差 $1.06\times 10^{-15}$，$C_3$ 群分解吻合 $6.7\times 10^{-14}$，CFT 斜率误差 $0.10\%$；$q=2$ 占比仅 $5.6\%\text{–}29.8\%$（$q=1$ 为 $11.8\%\text{–}48.4\%$）；在 $R=2.5$ 处总区分度 $\Delta\tilde{S}_{\text{tot}}^{(1)}(\text{Y}-\text{QD}) = +1.23 \pm 0.002$（$+654\sigma_{\text{num}}$），即使在 `strict_core_zero` 下亦达 $+0.79$（$+138\sigma_{\text{num}}$） | **PASS** |
| **命题 3（双夸克坍缩相界 $d_{\text{crit}}$）** | 确定 $H\in\{1.5, 2.5\}$ 及相图上的 $d_{\text{crit}}(H,\xi_0)$，并与经典斯坦纳退化阈值比较 | 发现有限启动高度 $H_{\min}(2\ln 3) = 2.713$ (`fix`) / $2.913$ (`exp`)（`prompt_4case`），因此 $H=1.5$ 全线坍缩，$H=2.5$ 在 `prompt_4case` 下全线 $<2\ln 3$（`exact_donnelly` 打开相岛：$d_{\text{crit}}^{(A)}=2.51, d_{\text{crit}}^{(B)}=0.37$ `fix`）；$H \ge 3.0$ 时双侧相岛完整打开：双夸克侧恒满足 **$d_{\text{crit}}^{\text{dq}} > d_{\text{Steiner}}^{\text{collapse}} = 0$**（且钝角侧 **$d_{\text{crit}}^{\text{obt}} < d_{\text{Steiner}}^{\text{obtuse}} = 2\sqrt{3}H$**），揭示窗口夹逼普适渐近线（Protocol A：$d_{\text{crit}}^{(A)}\approx 3.18 / 3.39$）与双臂边界合并坍缩（Protocol B：$H=3.0$ 处 $d_{\text{crit}}^{(B)} = 0.425\pm 0.029$ `fix` / $0.774\pm 0.095$ `exp`） | **PASS** |
| **Model-$\Delta$ 对比与二维层析** | 区分 Y、QD 与 $\Delta$（两种色约定），给出二维层析图 $\tilde{S}(x_0, y_0)$ | 发现重要物理效应：因 $\sigma_\Delta = \frac{1}{2}\sigma_0$ 使边弦横向涨落增宽 $\sqrt{2}$ 倍，大探针（$\ell/R\ge 0.35$）在 $R=2.5$ 会吸纳三条软 $\Delta$ 边导致中心堆积（空腔真正中空化发生于 $R_{\Delta,\text{hollow}} = 8.48/8.59$ [$\ell/R=0.35$] 或较小探针 $\ell/R\lesssim 0.25$ 下的 $R\sim 4\text{–}6$）；`half_weight` 约定与零中心振动熵（$\tilde{S}_{\text{vib},\Delta}(0,0)=0$）可在全部尺度明确区分 Y 与 $\Delta$ | **PASS** |

---

## 1. 命题 1：精确 $SU(3)$ 边态分解、有效弦逆传播子核与等时协方差

所有解析推导均已由 SymPy 符号代数与 50 位 `mpmath` 高精度数值脚本 [`theory/verify_analytics.py`](theory/verify_analytics.py) 完成独立检验（详细证明见 [`theory/analytical_report.md`](theory/analytical_report.md) 与 [`theory/sympy_verification.json`](theory/sympy_verification.json)）。

### 1.1 $SU(3)$ 规范边态分解与 $q$-副本证明

在 $(2+1)\text{D}$ 格点 $SU(3)$ 规范理论中，依据 Donnelly 扩充希尔伯特空间分解 $\mathcal{H}_{\text{phys}} \hookrightarrow \mathcal{H}_V \otimes \mathcal{H}_{\bar{V}}$，三个位于 $\bar{V}$ 的基表示（$\mathbf{3}$）静态重夸克通过中心结处的全反对称色单态张量 $\frac{1}{\sqrt{3!}}\epsilon_{a_1 a_2 a_3}$ 连接。将每条穿越纠缠边界 $\partial V$ 的流管支臂 $m$ 写为威尔逊线 $W_m = U_m^{(\bar{V})} U_m^{(V)}$，边界穿出点 $k$ 上引入 $SU(3)$ 边态指标，由高斯定律与规范不变性可得各拓扑构型的精确约化密度矩阵 $\rho_V$ 与全部阶 $q \ge 1$ 的 Rényi 熵：

1. **三臂独立穿出（$F_{\text{eff}} = 3$，$\vec{x}_J \in V$ 且 $\mathcal{I}_m \cap \mathcal{I}_n = \emptyset$）：**
   三个独立边界截口各自携带不可约表示 $\mathbf{3}$（维数 $d_{\mathbf{3}} = 3$）。利用 Haar 积分 $\int dU\, U_{ab} U^*_{cd} = \frac{1}{3}\delta_{ac}\delta_{bd}$ 及 $\epsilon_{a_1 a_2 a_3}\epsilon_{b_1 b_2 b_3}$ 的正交化，求迹 $\bar{V}$ 后得到 $27\times 27$ 边界边态空间上的严格最大混合态：
   $$\rho_V^{(F_{\text{eff}}=3)} = \frac{1}{3^3}\,I_{27}, \qquad \frac{Z_q}{Z_1^q} = \mathrm{Tr}(\rho_V^q) = 27^{1-q} \implies S^{(q)} = \frac{1}{1-q}\ln(27^{1-q}) = 3\ln 3 \approx 3.295837\quad (\forall\, q \ge 1)$$
2. **双支臂边界合并（$F_{\text{eff}} = 2$，$\mathcal{I}_1 \cap \mathcal{I}_2 \neq \emptyset$ 且与 $\mathcal{I}_3$ 分离）：**
   在合并边界截口上，支臂 1 与 2 的并列通量张量积分解为 $\mathbf{3} \otimes \mathbf{3} = \bar{\mathbf{3}}_A \oplus \mathbf{6}_S$（对应二次 Casimir 算符本征值 $C_2(\bar{\mathbf{3}}_A) = \frac{4}{3}$，$C_2(\mathbf{6}_S) = \frac{10}{3}$）。显式构造 $9\times 9$ 幺正 Clebsch–Gordan 矩阵 $C^{(R,\mu)}_{a_1 a_2}$ 并与重子结张量缩并：
   $$\sum_{a_1, a_2 = 1}^{3} \epsilon_{a_1 a_2 a_3}\, C^{(\mathbf{6}_S, \mu)}_{a_1 a_2} = 0 \quad (\forall\,\mu=1,\dots,6), \qquad \sum_{a_1, a_2 = 1}^{3} \epsilon_{a_1 a_2 a_3}\, C^{(\bar{\mathbf{3}}_A, \bar{c})}_{a_1 a_2} = \sqrt{2}\,\delta_{\bar{c}, a_3}$$
   对称六重态 $\mathbf{6}_S$ 通道的投影权重**严格恒等于零**（$w_{\mathbf{6}_S} \equiv 0,\ w_{\bar{\mathbf{3}}_A} \equiv 1$）。于是合并截口严格携带单个反三重态 $\bar{\mathbf{3}}$（维数 $3$），与独立穿出的支臂 3（$\mathbf{3}$，维数 $3$）构成 $3 \times 3 = 9$ 维等权边态：
   $$\rho_V^{(F_{\text{eff}}=2)} = \frac{1}{9}\,I_9, \qquad S^{(q)} = 2\ln 3 \approx 2.197225 \quad (\forall\, q \ge 1)$$
3. **三臂全合并（$F_{\text{eff}} = 1$）：** 三个穿出支臂汇入同一连通边界弧，因 $\epsilon_{a_1 a_2 a_3} U_{a_1 b_1} U_{a_2 b_2} U_{a_3 b_3} = (\det U)\epsilon_{b_1 b_2 b_3} = \epsilon_{b_1 b_2 b_3}$（$U \in SU(3)$ 满足 $\det U = 1$），总穿越通量严格投影至单态 $\mathbf{1}$（维数 $1$），故 $S^{(q)} = \ln 1 = 0$。
4. **中心结在 $V$ 外且单臂完整穿越 $V$：** 同一条 $\mathbf{3}$ 流管一进一出形成两个不相交边界截口（$\mathbf{3}$ 与 $\bar{\mathbf{3}}$），给出 $\rho_V = \frac{1}{9}I_9$ 与 $S^{(q)} = 2\ln 3$。
5. **Model-$\Delta$ 的两种内部色约定辨析：** $SU(3)$ 不可约表示维数谱 $d_{(p,q)} = \frac{1}{2}(p+1)(q+1)(p+q+2) \in \{1,3,6,8,10,15,\dots\}$ 中不含 $\sqrt{3}$。约定 (i)（三条独立基表示边弦，单次完整穿越贡献 $2\ln 3$）虽直接对应基表示边态，但包裹单夸克时给出 $2\ln 3 > \ln 3$（违背单夸克 $\mathbf{3}$ 高斯定律）；约定 (ii)（半权重有效色通道，单截口 $\frac{1}{2}\ln 3$、单次完整穿越 $\ln 3$）与折算张力 $\sigma_\Delta = \frac{1}{2}\sigma_0$ 及单夸克高斯定律自洽，属于唯象有效描述。本文对两种约定均作完整计算与对比。

### 1.2 三叉有效弦精确高斯路径积分、逆传播子核 $\mathbf{K}(\omega)$ 与等时协方差

在频域 $\tau \to \omega$ 中，将支臂横向位移场正交分解为满足边值条件 $u_{m,\text{cl}}(0,\omega) = \vec{\eta}_J(\omega)\cdot\hat{n}_m,\ u_{m,\text{cl}}(L_m,\omega)=0$ 的经典调和延拓与齐次 Dirichlet 涨落之和：
$$u_m(s_m,\omega) = g_m(s_m,\omega)\big(\vec{\eta}_J(\omega)\cdot\hat{n}_m\big) + \delta u_m(s_m,\omega), \qquad g_m(s_m,\omega) \equiv \frac{\sinh\!\big(\omega(L_m - s_m)\big)}{\sinh(\omega L_m)}$$
因 $(-\partial_{s_m}^2 + \omega^2) g_m(s_m,\omega) = 0$ 且 $\delta u_m(0,\omega) = \delta u_m(L_m,\omega) = 0$，分部积分后交叉项**恒等为零**（SymPy 符号验证为 $0$），欧氏作用量完全解耦为：
$$S_{\text{EST}}^{(Y)} = \frac{1}{2}\int_{-\infty}^{\infty}\frac{d\omega}{2\pi}\,\vec{\eta}_J(-\omega)^T\,\mathbf{K}(\omega)\,\vec{\eta}_J(\omega) + \frac{\sigma_0}{2}\sum_{m=1}^{3}\int_{-\infty}^{\infty}\frac{d\omega}{2\pi}\int_0^{L_m} ds_m\,\delta u_m(-\omega)\big(-\partial_{s_m}^2 + \omega^2\big)\delta u_m(\omega)$$
其中精确边界有效逆传播子核为：
$$\mathbf{K}(\omega) = M_J\omega^2 I_2 + \sigma_0\sum_{m=1}^{3} \omega\coth(\omega L_m)\,(\hat{n}_m \otimes \hat{n}_m)$$

**IR 与 UV 绝对收敛性定理（$M_J > 0$ 且三支臂非共线）：**
- **红外端（$\omega \to 0$）：** 由 $\lim_{\omega\to 0}\omega\coth(\omega L_m) = 1/L_m$，得 $\mathbf{K}(0) = \sigma_0\sum_{m=1}^3 \frac{1}{L_m}(\hat{n}_m\otimes\hat{n}_m)$，其行列式精确为
  $$\det \mathbf{K}(0) = \sigma_0^2 \sum_{1 \le i < j \le 3} \frac{\sin^2(\alpha_i - \alpha_j)}{L_i L_j} \;\stackrel{120^\circ}{=}\; \frac{3\sigma_0^2}{4}\frac{L_1+L_2+L_3}{L_1 L_2 L_3} > 0$$
  当且仅当三条支臂非共线时 $\mathbf{K}(0)$ 严格正定，因此 $\mathbf{K}(\omega)^{-1}$ 在 $\omega=0$ 处解析有界。
- **紫外端（$|\omega|\to\infty$）：** 因 $\omega\coth(\omega L_m) \sim |\omega|$，对任意 $M_J > 0$ 有
  $$\mathbf{K}(\omega)^{-1} = \frac{1}{M_J \omega^2} I_2 - \frac{\sigma_0}{M_J^2 |\omega|^3}\sum_{m=1}^3 (\hat{n}_m\otimes\hat{n}_m) + O(\omega^{-4})$$
  呈 $O(\omega^{-2})$ 绝对可积衰减，故二维中心结协方差矩阵 $\Sigma_J = \int_{-\infty}^\infty \frac{d\omega}{2\pi}\,\mathbf{K}(\omega)^{-1}$ 在 IR 与 UV 两端**严格绝对收敛**。在大 $R$ 对称极限下，$M_J > 0$ 保持与无质量结相同的对数斜率 $\frac{2}{3\pi\sigma_0}$，但由动力学有效紫外截止 $\Lambda_{\text{eff}} = \frac{3\sigma_0}{2 M_J} \approx 11.07\sqrt{\sigma_0} \approx 2.05\,\xi_0^{-1}$ 自动截断。
- **无质量结 $M_J = 0$ 精确渐近展宽（T2 解析证明）：** 对 $L_1=L_2=L_3=R$，$\sum_m \hat{n}_m\otimes\hat{n}_m = \frac{3}{2}I_2$，
  $$\langle \eta_{J,x}^2 \rangle(R) = \frac{2}{3\pi\sigma_0}\int_0^{\Lambda_{\text{UV}} R} \frac{\tanh x}{x}\,dx = \frac{2}{3\pi\sigma_0}\left[\ln(\Lambda_{\text{UV}} R) + \ln\!\left(\frac{4 e^{\gamma_E}}{\pi}\right)\right] + \frac{2}{3\pi\sigma_0}\frac{e^{-2\Lambda_{\text{UV}} R}}{\Lambda_{\text{UV}} R} + \cdots$$
  其中 Mellin 常数 $\ln(4e^{\gamma_E}/\pi) = 0.8187801401720233$（50 位数值误差 $0.0$），对数斜率精确为 $\frac{2}{3\pi\sigma_0} = 0.21220659\,\sigma_0^{-1}$（为介子单弦中点 $\frac{1}{2\pi\sigma_0}$ 的 $\frac{4}{3}$ 倍）。

**完整等时（$\tau = 0$）联合高斯协方差矩阵：**
由于作用量关于 $(\vec{\eta}_J, \{u_m\})$ 严格二次，基态等时波泛函模方 $|\Psi_0[\vec{\eta}_J, \{u_m\}]|^2$ 为严格多维高斯分布，其联合协方差矩阵块元素为：
$$\langle \eta_{J,i}(0)\,\eta_{J,j}(0)\rangle = [\Sigma_J]_{ij}, \qquad \langle \eta_{J,i}(0)\,u_m(s,0)\rangle = \int_{-\infty}^{\infty}\frac{d\omega}{2\pi}\,g_m(s,\omega)\,[\mathbf{K}(\omega)^{-1}\hat{n}_m]_i$$
$$\langle u_m(s,0)\,u_n(s',0)\rangle = \delta_{mn}\,G_{\text{Dir}}^{(m)}(s,s'; L_m) + \int_{-\infty}^{\infty}\frac{d\omega}{2\pi}\,g_m(s,\omega)\,g_n(s',\omega)\,\big(\hat{n}_m^T \mathbf{K}(\omega)^{-1}\hat{n}_n\big)$$
取 $m=n,\ s=s'=s_m$ 即直接给出任意支臂点的精确横向总方差分解 $w_m^2(s_m) = w_{\text{Dir}}^2(s_m; L_m) + w_{\text{junc}\to m}^2(s_m)$，其中单弦 Dirichlet 核为 $G_{\text{Dir}}(s,s'; L) = \frac{1}{\sigma_0\pi}\sum_{n=1}^{N_{\max}} \frac{\sin(n\pi s/L)\sin(n\pi s'/L)}{n}$（$N_{\max} = \max(1, \mathrm{round}(\Lambda_{\text{UV}} L/\pi))$）。

**等腰构型 $\mathcal{T}_{\text{iso}}(H, d)$ 精确费马-斯坦纳几何与对角化核：**
对 $Q_{1,2} = (0, \pm d/2)$、$Q_3 = (H, 0)$，经典费马-斯坦纳点为 $\vec{x}_J^* = (\frac{d}{2\sqrt{3}}, 0)$，三条支臂长为 $L_1 = L_2 = L_b = \frac{d}{\sqrt{3}}$、$L_3 = H - \frac{d}{2\sqrt{3}}$。关键几何地标为：
- 经典双夸克坍缩点（$L_b \to 0$）：$d_{\text{Steiner}}^{\text{collapse}} = 0$；
- 正三角形点（$L_1=L_2=L_3=R_{\text{eq}}=\frac{2}{3}H$）：$d_{\text{eq}} = \frac{2H}{\sqrt{3}} \approx 1.15470\,H$；
- 经典 $120^\circ$ 钝角斯坦纳退化点（$\theta_3 = 120^\circ,\ L_3 \to 0$，中心结撞上 $Q_3$）：$d_{\text{Steiner}}^{\text{obtuse}} = 2\sqrt{3}\,H \approx 3.46410\,H$。

在等腰对称轴坐标系中，逆传播子核 $\mathbf{K}(\omega)$ 对一切 $\omega$ **严格对角**：
$$K_\parallel(\omega) = M_J\omega^2 + \frac{3}{2}\sigma_0\omega\coth(\omega L_b), \qquad K_\perp(\omega) = M_J\omega^2 + \sigma_0\!\left[\omega\coth(\omega L_3) + \frac{1}{2}\omega\coth(\omega L_b)\right]$$
注意纵向核 $K_\parallel(\omega)$ **严格与 $H$ 无关**——这一解析性质正是后文命题 3 中 Protocol A 出现 $H$-无关普适坍缩渐近线与 Protocol B 出现中间-$d$ 刚化增强峰的根本原因。

---

## 2. 数值层析引擎架构与强制基准测试 T1–T5 验收

从零编写的零黑盒依赖 Python 层析引擎位于 [`tomography/`](tomography/)（仅依赖 `numpy` 与 `scipy`），核心算法创新包括：
1. **精确解析连续圆-胶囊弧交集算法（`method="exact_arcs"`，见 [`tomography/crossing.py`](tomography/crossing.py)）：** 将每条加粗流管 $\mathcal{T}_m(\xi_m)$ 拆解为折线端点圆盘与线段矩形包络，与纠缠边界圆 $\partial V$ 的交集解析求解为精确角区间并在 $S^1$ 上合并。在 T5 验收中发现：对于 $P_{\text{exp}}(\xi)$ 分布，常规角网格法（$N_\phi = 360$）因小-$\xi$ 尾部遗漏窄穿出弧段会产生 $1.92\%$ 的 $O(1/N_\phi)$ 系统负偏差；而 `exact_arcs` 彻底消除了角离散误差，且速度较 $N_\phi=360$ 网格提升 **4.3 倍**（16,384 样本单探针仅需 $0.61\text{ s}$）。
2. **随机扰动 Sobol 准蒙特卡洛（Scrambled RQMC，见 [`tomography/mc_sampler.py`](tomography/mc_sampler.py)）：** 将 $\xi_m$ 置于前导 Sobol 坐标、后接按本征值降序排列的 PCA 模态坐标，采用 $B = 16$ 组独立随机化 Sobol 复本，兼得 $O(N^{-1+\varepsilon})$ 准蒙特卡洛收敛速率与严格无偏标准误 $\sigma_{\text{num}}$。
3. **三约定同步 CRN 评估架构：** 为确保边界壳层与多臂穿越语义零歧义，在同一组公共随机数（CRN）样本上同步输出全部三种 Model-Y 内部色熵约定：
   - **`prompt_4case`（主约定，严格遵循第 2.4 节四情形定义）**：Regime A（$r_J + \max_m\xi_m < \ell$）按不相交弧数赋 $3\ln 3 / 2\ln 3 / 0$；Regime B（$r_J < \ell \le r_J + \max_m\xi_m$，中心结在 $V$ 内但核心触边）在 $\ge 2$ 边界连通分支时赋 $2\ln 3$；Regime C（$r_J \ge \ell$，中心结在 $V$ 外）封顶为 $2\ln 3$。
   - **`exact_donnelly`（无截断多臂边态计数）**：在 Regime C 中允许两条独立涨落支臂同时完整穿越 $V$ 贡献 $3\ln 3$ 或 $4\ln 3$。
   - **`strict_core_zero`（最严格保守下界）**：将 Regime B 强制清零（`strict_core_shell_zero=True`）且 Regime C 封顶为 $2\ln 3$。

### 基准测试套件 T1–T5 完整验收表（[`tomography/verify_suite.py`](tomography/verify_suite.py)）

| 基准 | 检验内容 | 允许阈值 | 实测结果与最大误差 | 状态 |
| :---: | :--- | :---: | :--- | :---: |
| **T1** | $\omega\to 0$ 静力学极限 $\frac{1}{2}\vec{\eta}_J^T\mathbf{K}(0)\vec{\eta}_J$ 与总弦长二阶泰勒展开等价性（正三角、锐角不等边、$115^\circ$ 钝角、等腰三角；并检测 $120^\circ/125^\circ$ 退化） | $< 10^{-12}$ | 实数 Richardson 差分误差 $6.32\times 10^{-13}$；复步/解析 Hessian 误差 $\le 1.78\times 10^{-15}$；$120^\circ/125^\circ$ 退化 100% 检出 | **PASS** |
| **T2** | 对称构型 $M_J=0$ 下 $\langle\eta_{J,x}^2\rangle(R)$ 对 $\ln(\Lambda_{\text{UV}} R)$ 斜率 vs $\frac{2}{3\pi\sigma_0} = 0.21220659$；并交叉核验 $M_J=0.1355, R=2.0$ | 相对误差 $< 0.2\%$ | 拟合斜率相对误差 **$1.31\times 10^{-15}$**（截距相对误差 $5.27\times 10^{-15}$）；$R=2.0, M_J=0.1355$ 得 $\langle\eta_{J,x}^2\rangle = 0.84025413$（与 Peschel 连续极限 8 位一致） | **PASS** |
| **T3** | $R\sqrt{\sigma_0}=4.0$ 单支臂中点 $s_1=R/2$ 矩形条带横向扫描 vs ASV26 解析单介子有效弦卷积公式（$P_{\text{fix}}$ 与 $P_{\text{exp}}$） | 与 ASV26 解析曲线吻合 | 中点总宽度 $w_{\text{tot}} = 0.7783$（$w_{\text{Dir}}=0.7304, w_{\text{junc}\to 1}=0.2688$）；横向扫描相对 $L_2$ 误差 **$0.498\%$** (`fix`) / **$0.463\%$** (`exp`)；宽条带峰值 $0.9996\times 2\ln 3$ | **PASS** |
| **T4** | 刚性零涨落极限（$\sigma_0=10^4, \xi_0=10^{-3}$）离散拓扑阶梯（Y 中心 $3\ln 3$、单臂 $2\ln 3$、真空 $0$；QD 封顶 $2\ln 3$；$\Delta$ 内腔 $0$、边 $2\ln 3 / \ln 3$） | 精确复现离散阶梯 | 全部 8 个拓扑平台与理论精确值最大偏差 **$\le 4.44\times 10^{-16}$** | **PASS** |
| **T5** | 样本数翻倍收敛（$65{,}536 \to 131{,}072$）及折线/角网格收敛测试（$R=2.0, M_J=0.1355, P_{\text{exp}}$） | 关键点变化 $< 0.3\%$ | `center`: $2.2408\pm 0.0035 \to 2.2419\pm 0.0012$（**$0.048\%$**）；`mid_arm1`: **$0.194\%$**；`off_arm`: 相对 $2\ln 3$ 变化 **$0.245\%$**（$\sigma_{\text{num}}/\tilde{S}=0.168\%$）；$M_{\text{pts}}=31$ vs $63$ 吻合 $0.29\%$ | **PASS** |

---

## 3. 命题 2：Y 型结可分辨性临界尺度 $R_{\text{crit}}\sqrt{\sigma_0}$、误差带与 Model-$\Delta$ 对比

完整计算脚本与数据见 [`experiments/prop2/run_prop2.py`](experiments/prop2/run_prop2.py)、[`experiments/prop2/prop2_results.json`](experiments/prop2/prop2_results.json) 与 [`experiments/prop2/prop2_summary.md`](experiments/prop2/prop2_summary.md)。

### 3.1 最优探针窗口与物理竞争机制

在严格层析窗口 $2\xi_0 < \ell < R/2$（要求 $R > 4\xi_0 = 0.740\,\sigma_0^{-1/2}$）内，对全部 $R\sqrt{\sigma_0} \in [0.8, 6.0]$ 与全部三种穿越约定进行 $\ell/R \in [0.25, 0.495]$ 扫描后发现：中心点 $\tilde{S}_{\text{internal}}(B_\ell(0))$ **对 $\ell$ 严格单调递增**，最优探针半径位于允许窗口上沿 $\ell_*(R) \to (R/2)^-$（数值取 $\ell_* = 0.495\,R$）。其物理根源在于尺度分离：在 $R = 2.5$、$\ell_* = 1.2375$ 处，边界圆周上三条 $120^\circ$ 支臂的平均弧距为 $\frac{2\pi}{3}\ell_* = 2.59\,\sigma_0^{-1/2} \gg 2\xi_0 = 0.37$，边界弧重叠压缩较弱；主导信号衰减的瓶颈是二维中心结量子晃动 $\sigma_{|\vec{\eta}_J|} = 1.331\,\sigma_0^{-1/2}$，因此扩大 $\ell$ 提升中心结捕获概率 $P_A$ 始终净增益最大。

### 3.2 临界尺度 $R_{\text{crit}}\sqrt{\sigma_0}$ 与 $R = 2.50$ 高精度基准（$N = 65{,}536$ RQMC）

下表汇总在物理基准参数（$M_J/\sqrt{\sigma_0} = 0.1355 \pm 0.0036$，$\xi_0\sqrt{\sigma_0} = 0.185 \pm 0.006$，$\Lambda_{\text{UV}} = \xi_0^{-1}$，$\ell_* = 0.495\,R$）下突破 $2\ln 3 = 2.197225$ 与命题 2 严格阈值 $2.15\ln 3 = 2.362017$ 的精确临界尺度及误差传递预算（$\pm\sigma_{\text{num}}, \pm\Delta_{\xi_0}, \pm\Delta_{M_J}$ 平方和为 $\sigma_{\text{tot}}$）：

| 管径分布 | 穿越约定 | 观测量 | $R_{\text{crit}}(2\ln 3)\,\sqrt{\sigma_0}$ | $R_{\text{crit}}(2.15\ln 3)\,\sqrt{\sigma_0}$ | $R_{\text{crit}}(2.15\ln 3)$ 物理尺度 [fm] | $R = 2.50$ 处 $\tilde{S}(B_{\ell_*}(0))$ | 相对 $2.15\ln 3$ 显著性 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **$P_{\text{fix}}(\xi)$** | **`prompt_4case`（主）** | **纯内部色熵** | **$1.750 \pm 0.017$** | **$2.081 \pm 0.019^*$** | **$0.932 \pm 0.009$** | **$2.5717 \pm 0.0012_{\text{num}} \pm 0.0085_{\text{param}}$** | **$+173.4\sigma_{\text{num}}$** |
| **$P_{\text{exp}}(\xi)$** | **`prompt_4case`（主）** | **纯内部色熵** | **$1.862 \pm 0.028$** | **$2.219 \pm 0.024$** | **$0.994 \pm 0.011$** | **$2.4881 \pm 0.0018_{\text{num}} \pm 0.0110_{\text{param}}$** | **$+71.4\sigma_{\text{num}}$** |
| $P_{\text{fix}}(\xi)$ | `exact_donnelly` | 纯内部色熵 | $1.433 \pm 0.028$ | $1.538 \pm 0.030$ | $0.689 \pm 0.013$ | $2.9813 \pm 0.0025$ | $+245.8\sigma_{\text{num}}$ |
| $P_{\text{exp}}(\xi)$ | `exact_donnelly` | 纯内部色熵 | $1.420 \pm 0.025$ | $1.526 \pm 0.033$ | $0.684 \pm 0.015$ | $2.9276 \pm 0.0033$ | $+171.3\sigma_{\text{num}}$ |
| $P_{\text{fix}}(\xi)$ | `strict_core_zero` | 纯内部色熵 | $2.269 \pm 0.037$ | $2.635 \pm 0.031$ | $1.180 \pm 0.014$ | $2.3261 \pm 0.0030$ | $-11.8\sigma_{\text{num}}$（超 $2\ln 3$ 达 $+42.3\sigma$） |
| $P_{\text{exp}}(\xi)$ | `strict_core_zero` | 纯内部色熵 | $2.876 \pm 0.045$ | $3.244 \pm 0.036$ | $1.453 \pm 0.016$ | $2.0505 \pm 0.0057$ | $-54.5\sigma_{\text{num}}$ |
| $P_{\text{exp}}(\xi)$ | **`prompt_4case`（主）** | **总 $\text{FTE}^2$（$q=1$）** | $1.005$ | $1.019$ | $0.457$ | **$3.7356 \pm 0.0018$**（$\Delta_{\text{Y}-\text{QD}} = +1.2291$） | **$+776\sigma_{\text{num}}$** |
| $P_{\text{exp}}(\xi)$ | **`prompt_4case`（主）** | **总 $\text{FTE}^2$（$q=2$）** | $1.250$ | $1.385$ | $0.620$ | **$3.2008 \pm 0.0018$**（$\Delta_{\text{Y}-\text{QD}} = +0.8594$） | **$+474\sigma_{\text{num}}$** |
| $P_{\text{exp}}(\xi)$ | `strict_core_zero` | 总 $\text{FTE}^2$（$q=1$） | $1.018$ | $1.232$ | $0.552$ | **$3.2980 \pm 0.0057$**（$\Delta_{\text{Y}-\text{QD}} = +0.7916$） | **$+164\sigma_{\text{num}}$** |

*\*注：在 $P_{\text{fix}}$ 主约定中，$R_{\text{crit}}(2.15\ln 3) = 2.081$ 恰邻近离散 `mode_sum` 紫外截断步阶 $N_{\max}=3\to 4$（$\xi_0=0.191$ 处位于 $R=2.100$），固定 $N_{\max}=4$ 的物理光滑导数给出 $\pm\Delta_{\xi_0} = 0.019$（与 $P_{\text{exp}}$ 的 $\pm 0.023$ 一致），原始 `mode_sum` 半差为 $\pm 0.010$。物理换算采用 $\sigma_0^{-1/2} = 0.448\text{ fm}$。*

**核心物理结论与敏感度发现：**
1. **误差预算主导项：** 纠缠半径不确定度 $\xi_0 = 0.185 \pm 0.006$ 贡献了总误差的 **$>95\%$**（$\pm 0.016\text{–}0.028$），而结质量不确定度 $M_J = 0.1355 \pm 0.0036$ 仅贡献 $\pm 0.002\text{–}0.004$，与 $N=65{,}536$ 数值统计 floor 相当。在最不利参数组合下（$\xi_0 = 0.191$），$P_{\text{exp}}$ 主约定的 $R_{\text{crit}}(2.15\ln 3) = 2.244$ 仍以 **$>11\sigma_{\text{tot}}$** 显著低于 $R = 2.50$！
2. **无质量结基准 $M_J = 0$（$\Lambda_{\text{UV}} \in \{0.5, 1.0, 2.0\}\,\xi_0^{-1}$）：** 因 $M_J=0.1355$ 的动态紫外截止 $\Lambda_{\text{eff}} = \frac{3\sigma_0}{2 M_J} \approx 11.07 \approx 2.05\,\xi_0^{-1}$ 高于 $\xi_0^{-1} = 5.405$，取 $M_J = 0, \Lambda_{\text{UV}} = \xi_0^{-1}$ 时中心结晃动反而更小（$\sigma_{J,x}(2.5) = 0.852$ vs $0.941$），使 `prompt_4case` 的 $R_{\text{crit}}(2.15\ln 3)$ 进一步降至 $1.914$ (`fix`) / $2.116$ (`exp`)；但在 $\Lambda_{\text{UV}} \in [0.5, 2.0]\,\xi_0^{-1}$ 范围内 $R_{\text{crit}}$ 剧烈漂移（`exp`: $1.966 \to 2.116 \to 2.500$），凸显格点测定非零结质量 $M_J > 0$ 对消除紫外截止依赖的决定性物理意义。
3. **i.i.d. vs 共享 $\xi$ 敏感度：** 对 `prompt_4case` 主约定，共享 $\xi$ 仅使 $R=2.5$ 的 $\tilde{S}_{\text{int}}$ 升高 $+1.47\%$（因 Regime B 仍保留 $2\ln 3$）；但对 `strict_core_zero` 产生 $+11.3\%\text{–}12.8\%$ 的大偏移（因三臂独立指数分布的最大值期望 $\mathbb{E}[\max_m \xi_m] = \frac{11}{6}\xi_0$ 将 Regime B 宽度扩大了 $+83\%$）。
4. **Model-$\Delta$ 软弦中心堆积与空腔中空化尺度 $R_{\Delta,\text{hollow}}$：** 由于 Model-$\Delta$ 边弦张力折半（$\sigma_\Delta = \frac{1}{2}\sigma_0$），其横向高斯展宽增宽 $\sqrt{2}$ 倍（在 $R=2.5$ 处 $w_\Delta \approx 1.00\,\sigma_0^{-1/2}$）。当探针取 $\ell/R \ge 0.35$ 时，探针边缘紧贴内切圆半径 $r_{\text{in}} = R/2$，三条软边弦同时涨落进入中心探针，在 `fundamental` 约定下反而形成**中心假峰**（$R=2.5, \ell=1.10$ 时 $\Delta_{\text{fund}}(0,0) = 3.75 > \text{边中点}\ 3.14$）。只有当 $R$ 达到空腔中空化临界尺度 $R_{\Delta,\text{hollow}} = \mathbf{8.48 \pm 0.01}$ (`fix`) / $\mathbf{8.59 \pm 0.01}$ (`exp`)（$\ell/R = 0.35$）或 $39.28/39.76$（$\ell/R=0.45$）——或采用更小探针 $\ell/R \lesssim 0.25$ 在 $R \sim 4\text{–}6$ 观测——Model-$\Delta$ 才真正显露中心极小空腔。然而在 `half_weight` 约定下，$\Delta_{\text{half}}(0,0) = 1.88\text{–}2.13 < 2\ln 3 < \text{Model-Y}$ 在全部 $R \ge 2.22$ 均被 Model-Y 明确超越，且 Model-$\Delta$ 的中心振动熵恒为零（$\tilde{S}_{\text{vib},\Delta}(0,0) \equiv 0$）。

![Proposition 2: Critical scale, total FTE2, error budget, and T2/T3 verification benchmarks](figures/fig_prop2_rcrit_and_sensitivity.png)

---

## 4. 离散星形谐振子图机械振动纠缠熵（Peschel 协方差矩阵法）

完整实现与验证见 [`vibrational/peschel_star.py`](vibrational/peschel_star.py) 与 [`vibrational/vibrational_results.json`](vibrational/vibrational_results.json)。

- **自检精度：** 纯态条件 $\max|XP - \frac{1}{4}I| = 1.06\times 10^{-15}$，$S_{\text{vib}}(\text{全系统}) = 0.000$，补集对称性 $\max|S(V)-S(\bar{V})| = 4.97\times 10^{-14}$；独立 $C_3$ 群不可约分解交叉验证 $S_Y = S_{A_2,\text{Dir}} + 2 S_{E,\text{Neu}(2M_J/3)}$ 误差 $\le 6.73\times 10^{-14}$；$a\to 0$ 连续极限与精确有效弦积分吻合至 $7.88\times 10^{-4}$（$N=256$），1+1D CFT 标度律精确复现 Model-QD（2 截口，$q=1$ 斜率 $0.3330$ vs $1/3$，误差 $0.10\%$）与 Model-Y（3 截口，$q=1$ 斜率 $0.5005$ vs $1/2$，误差 $0.10\%$；$q=2$ 斜率 $0.3751$ vs $3/8$，误差 $0.01\%$）。
- **次主导占比与正向区分增强：** 取格距 $a = \xi_0 = 0.185$、$M_J = 0.1355$，在 $R \in [0.8, 4.0]$ 区间内：
  - 格点直接可测的 2 阶 Rényi 熵（$q=2$）中，$\tilde{S}_{\text{vib},Y}^{(2)} \in [0.183, 0.982]$，仅占 $3\ln 3$ 的 **$5.6\%\text{–}29.8\%$**（冯·诺依曼 $q=1$ 为 $11.8\%\text{–}48.4\%$），明确次主导于 $q$-无关的内部色纠缠熵。
  - 最关键的是，由于 Y 结探针切割 **3 条** 1D 玻色有效弦模式而双夸克单弦仅切割 **2 条**，振动熵差 $\Delta\tilde{S}_{\text{vib}}^{(q)} = \tilde{S}_{\text{vib},Y}^{(q)} - \tilde{S}_{\text{vib},QD}^{(q)}$ 在全部物理尺度**严格为正**（$R=2.5, \ell_*=1.238$ 时 $\Delta\tilde{S}_{\text{vib}}^{(1)} = +0.8793$、$\Delta\tilde{S}_{\text{vib}}^{(2)} = +0.5096$；且改变 UV 格距 $a \in \{\xi_0/2, \xi_0, 2\xi_0\}$ 仅按 $\pm\frac{1}{6}\ln 2 \approx \pm 0.116$ 弱对数移动）。因此机械振动非但不掩盖 Y 型结信号，反而与内部色熵**同向协同放大** Y vs. QD 的拓扑区分度（总区分度在 $R=2.5$ 达 $+1.23\text{ nats}$ / $+654\sigma_{\text{num}}$）。

---

## 5. 命题 3：等腰双夸克坍缩相界 $d_{\text{crit}}(H, \xi_0)$ 与完整 $(H, d)$ 拓扑相图

完整脚本与数据集见 [`experiments/prop3/run_prop3.py`](experiments/prop3/run_prop3.py)、[`experiments/prop3/prop3_results.json`](experiments/prop3/prop3_results.json) 与 [`experiments/prop3/prop3_summary.md`](experiments/prop3/prop3_summary.md)。

为彻底分离探针尺寸效应与内在管径重叠效应，在等腰构型 $\mathcal{T}_{\text{iso}}(H, d)$ 上采用两套互补探针协议并同步评估全部三种穿越约定（$N = 32{,}768$ RQMC）：
- **Protocol A（严格层析窗口）：** $\ell_*(H, d) = 0.48\min_m L_m = 0.48\min(d/\sqrt{3}, H - d/(2\sqrt{3}))$，严格满足 $0 < \ell < \frac{1}{2}\min_m|\vec{x}_m - \vec{x}_J^*|$，沿对称轴优化 $x_0$。
- **Protocol B（最大不触夸克圆盘 / 固定物理探针）：** 同时优化 $x_0$ 与 $\ell \le \min(0.32\,H, \min_m|\vec{x}_m - (x_0,0)| - 10^{-3})$（在等边点 $d_{\text{eq}}$ 与 Protocol A 严格重合），剔除人工窗口夹逼，直接检验向 $Q_3$ 偏移大探针能否挽救 Y 结信号。

### 5.1 等边启动高度 $H_{\min}(\xi_0)$ 与精确相界表（阈值 $2\ln 3 = 2.197225$）

因等边三角形外接圆半径为 $R_{\text{eq}} = \frac{2}{3}H$，只有当高度超过临界启动值 $H_{\min}(2\ln 3)$（主约定 `prompt_4case`：$2.713\pm 0.006$ [`fix`] / $2.913\pm 0.005$ [`exp`]；`exact_donnelly`：$2.178$ [`fix`] / $2.154$ [`exp`]）时，$(H, d)$ 平面上才打开封闭的双侧 Y 结可分辨相岛（下界为双夸克坍缩 $d_{\text{crit}}^{\text{dq}}$，上界为 $120^\circ$ 钝角坍缩 $d_{\text{crit}}^{\text{obt}}$）：

| $H\sqrt{\sigma_0}$ ($R_{\text{eq}}$) | 分布 | 协议 | 约定 | 双夸克坍缩 $d_{\text{crit}}^{\text{dq}} \pm \sigma_{\text{num}} \,(\pm\Delta_{\xi_0})$ | $d_{\text{crit}}^{\text{dq}}/H$ | $L_{\min}^{\text{dq}}/\xi_0$ | 钝角坍缩 $d_{\text{crit}}^{\text{obt}} \pm \sigma_{\text{num}}$ | $d_{\text{crit}}^{\text{obt}}/H$ |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1.50** (1.00) | `fix`/`exp` | A & B | 全部约定 | **全线 $< 2\ln 3$**（Proto B 峰值 $1.526$ `fix` / $1.543$ `exp`） | — | — | 全线坍缩 | — |
| **2.50** (1.67) | `fix`/`exp` | A & B | **`prompt_4case`** | **全线 $< 2\ln 3$**（Proto B 刚化峰 $2.171\pm 0.003$ `fix`, $2.105$ `exp`） | — | — | 全线坍缩 | — |
| **2.50** (1.67) | `fix` | **A** | `exact_donnelly` | $2.525 \pm 0.001\,(\pm 0.052)$ | 1.010 | 7.88 | $3.486 \pm 0.023$ | 1.394 |
| **2.50** (1.67) | `fix` | **B** | `exact_donnelly` | $0.369 \pm 0.0004\,(\pm 0.032)$ | 0.148 | 1.15 | $7.791 \pm 0.008$ | 3.116 |
| **2.50** (1.67) | `exp` | **A** | `exact_donnelly` | $2.512 \pm 0.001\,(\pm 0.080)$ | 1.005 | 7.84 | $3.462 \pm 0.003$ | 1.385 |
| **3.00** (2.00) | `fix` | **A** | **`prompt_4case`** | **$3.167 \pm 0.002\,(\pm 0.034)$** | **1.056** | **9.88** | **$4.049 \pm 0.011$** | **1.350** |
| **3.00** (2.00) | `fix` | **B** | **`prompt_4case`** | **$0.425 \pm 0.003\,(\pm 0.029)$** | **0.142** | **1.33** | **$8.793 \pm 0.002$** | **2.931** |
| **3.00** (2.00) | `exp` | **A** | **`prompt_4case`** | **$3.382 \pm 0.002\,(\pm 0.059)$** | **1.127** | **10.55** | **$3.633 \pm 0.004$** | **1.211** |
| **3.00** (2.00) | `exp` | **B** | **`prompt_4case`** | **$0.774 \pm 0.005\,(\pm 0.095)$** | **0.258** | **2.41** | **$8.092 \pm 0.016$** | **2.697** |
| **3.75** (2.50) | `fix` | **A** | **`prompt_4case`** | **$3.181 \pm 0.002$** | **0.848** | **9.93** | **$6.483 \pm 0.005$** | **1.729** |
| **3.75** (2.50) | `fix` | **B** | **`prompt_4case`** | **$0.239 \pm 0.001$**（$2.15\ln 3$: **$0.690$**, $L/\xi_0=2.15$） | **0.064** | 0.75* | **$12.397 \pm 0.005$** | **3.306** |
| **3.75** (2.50) | `exp` | **A** | **`prompt_4case`** | **$3.393 \pm 0.001$** | **0.905** | **10.59** | **$6.030 \pm 0.003$** | **1.608** |
| **3.75** (2.50) | `exp` | **B** | **`prompt_4case`** | **$0.246 \pm 0.001$**（$2.15\ln 3$: **$0.939$**, $L/\xi_0=2.93$） | **0.066** | 0.77* | **$12.102 \pm 0.012$** | **3.227** |
| **4.50** (3.00) | `exp` | **A** | **`prompt_4case`** | **$3.400 \pm 0.004$** | **0.755** | **10.61** | — | — |

### 5.2 与经典斯坦纳退化阈值的严格比较及三重微观坍缩机制

1. **量子展宽导致拓扑坍缩严格提前于经典斯坦纳退化：**
   - **双夸克坍缩侧（$d \to 0$）：** 恒满足 **$d_{\text{crit}}^{\text{dq}} > d_{\text{Steiner}}^{\text{collapse}} = 0$**（在 $H=3.0$ 处 Protocol B 仍需 $d_{\text{crit}} = 0.774 \approx 4.2\,\xi_0 > 0$，Protocol A 更高达 $3.382$）；
   - **钝角 $120^\circ$ 退化侧（$d \to 2\sqrt{3}H$）：** 恒满足 **$d_{\text{crit}}^{\text{obt}} < d_{\text{Steiner}}^{\text{obtuse}} = 2\sqrt{3}H$**（在 $H=3.0$ 处 Protocol B 坍缩于 $2.70\,H < 3.464\,H$，Protocol A 坍缩于 $1.21\,H$）；
   - **相对等边线 $d_{\text{eq}} = 2H/\sqrt{3}$：** 在 $H > H_{\min}$ 处，$0 < d_{\text{crit}}^{\text{dq}} < d_{\text{eq}} < d_{\text{crit}}^{\text{obt}} < 2\sqrt{3}H$；而在 $H < H_{\min}$（如 $H=1.5$ 及 `prompt_4case` 下的 $H=2.5$）时，量子涨落已使整个等腰切片跌破 $2\ln 3$。
2. **Protocol A 的 $H$-无关普适渐近律：** 在 $H \in [3.0, 4.5]$ 范围内，$d_{\text{crit}}^{(A,\text{dq})}$ 严格锁定在 **$3.18$ (`fix`) / $3.39$ (`exp`)**（$L_{\min}/\xi_0 \approx 9.9\text{–}10.6$），且钝角侧临界短臂长度 $L_3(d_{\text{crit}}^{\text{obt}}) \approx L_b(d_{\text{crit}}^{\text{dq}})$ 吻合至 $<1\%$——直接源于纵向核 $K_\parallel(\omega)$ 严格不依赖 $H$。
3. **Protocol B 揭示的中间-$d$ 刚化峰与双臂合并机制：** 撤除窗口夹逼后，在 $d/H \approx 0.45$ 处，缩短 $L_b = d/\sqrt{3}$ 使静态刚度 $K_\parallel(0) = \frac{3\sqrt{3}\sigma_0}{2d}$ 飙升，将中心结纵向晃动 $\sigma_{J,x}$ 从 $0.917$ 压制至 $0.808$，在双臂合并生效前短暂形成高于等边点的**刚化增强峰**（$H=3.0$ `exp`: $2.286$ vs 等边 $2.242$）。进一步压缩 $d < 0.90$ 后，避开 $Q_{1,2}$ 迫使探针右移，两条短臂在左缘 $\partial V$ 拥挤合并（$f_{\text{merge}|A}$ 从 $23\%$ 陡升至 $71\%$），将 $3\ln 3$ 概率压垮至 $4\%$，最终触发向双夸克单弦（$2\ln 3$）的坍缩。
4. **独立振动熵坍缩印证：** 沿 $H=2.5$ 的 Peschel 振动熵差 $\Delta\tilde{S}_{\text{vib}}^{(1)} = \tilde{S}_{\text{vib},Y}^{(1)} - \tilde{S}_{\text{vib},QD}^{(1)}$ 从 $d=2.50$ 处的 $+0.634$ 平滑坍缩至 $+0.056$（$d=1.62$）、$+0.013$（$d=0.75$）与 $-0.015$（$d=0.30$），从纯机械自由度独立印证了 Y 结向双夸克单弦的平滑拓扑坍缩。

![Proposition 3: Diquark and obtuse collapse phase diagram, mechanisms, and vibrational collapse](figures/fig_prop3_diquark_collapse.png)

---

## 6. 二维空间纠缠层析成像与一维轴向剖面

基于 CRN Sobol 准蒙特卡洛（$41\times 41$ 二维网格利用精确 $D_3$ 六重与 $y\to -y$ 镜像对称性，$1\text{D}$ 轴向剖面采用 $N=32{,}768$），完整数据见 [`experiments/tomo2d/tomo2d_results.json`](experiments/tomo2d/tomo2d_results.json)。

### 6.1 二维纠缠层析对照（$R = 2.5, 4.0, 6.0$ 与刚性极限 T4）
![2D Spatial Entanglement Tomography Comparison across Model-Y, Model-QD, and Model-Delta](figures/fig_tomo2d_comparison.png)

### 6.2 沿 $y_0 = 0$ 对称轴的一维高精度剖面
![1D Axial Entanglement Tomography Cuts along y0=0 with statistical error bands](figures/fig_tomo1d_profiles.png)

### 6.3 物理重子尺度 $R = 2.5$ 探针尺寸权衡与穿越约定对照
![Probe-size resolution tradeoff and crossing convention comparison at R=2.5](figures/fig_tomo2d_probe_tradeoff.png)

---

## 7. 完整可复现代码与数据制品索引

| 模块 | 关键文件 | 核心职责 |
| :--- | :--- | :--- |
| **理论与符号验证** | [`theory/verify_analytics.py`](theory/verify_analytics.py), [`theory/analytical_report.md`](theory/analytical_report.md), [`theory/sympy_verification.json`](theory/sympy_verification.json) | 命题 1 完整推导、$SU(3)$ 边态与 Clebsch–Gordan 符号证明、$\mathbf{K}(\omega)$、T1/T2 精确解析恒等式 |
| **核心数值层析引擎** | [`tomography/geometry.py`](tomography/geometry.py), [`tomography/est_propagator.py`](tomography/est_propagator.py), [`tomography/crossing.py`](tomography/crossing.py), [`tomography/mc_sampler.py`](tomography/mc_sampler.py), [`tomography/verify_suite.py`](tomography/verify_suite.py) | 费马-斯坦纳求解器、等时联合高斯协方差、解析 `exact_arcs` 穿越引擎、Scrambled Sobol RQMC 与 T1–T5 验收套件 |
| **机械振动纠缠熵** | [`vibrational/peschel_star.py`](vibrational/peschel_star.py), [`vibrational/run_vibrational_study.py`](vibrational/run_vibrational_study.py), [`vibrational/vibrational_results.json`](vibrational/vibrational_results.json) | 离散三叉星形谐振子图与单弦/$\Delta$ 弦 Peschel 协方差矩阵求解（$q=1,2$）、$C_3$ 对称交叉验证与 CFT 标度基准 |
| **命题 2 数值实验** | [`experiments/prop2/run_prop2.py`](experiments/prop2/run_prop2.py), [`experiments/prop2/prop2_results.json`](experiments/prop2/prop2_results.json), [`experiments/prop2/prop2_summary.md`](experiments/prop2/prop2_summary.md) | $R\in[0.6, 6.0]$ 扫描、$N=65{,}536$ $R_{\text{crit}}$ 精确界定、$\xi_0/M_J$ 误差带、$M_J=0$ 基准与 Model-$\Delta$ 空腔中空化 |
| **命题 3 数值实验** | [`experiments/prop3/run_prop3.py`](experiments/prop3/run_prop3.py), [`experiments/prop3/prop3_results.json`](experiments/prop3/prop3_results.json), [`experiments/prop3/prop3_summary.md`](experiments/prop3/prop3_summary.md) | 等腰双夸克/钝角坍缩相界 $d_{\text{crit}}(H,\xi_0)$、Protocol A/B 双协议机制分解、$H_{\min}$ 启动高度与振动坍缩 |
| **二维层析与出版图表** | [`experiments/tomo2d/run_tomo2d.py`](experiments/tomo2d/run_tomo2d.py), [`experiments/tomo2d/plot_tomo2d.py`](experiments/tomo2d/plot_tomo2d.py), [`experiments/tomo2d/plot_prop2_prop3.py`](experiments/tomo2d/plot_prop2_prop3.py), [`figures/`](figures/) | $41\times 41$ 二维层析热图、$N=32{,}768$ 一维轴向剖面与 5 幅 300-DPI 出版级综合图表 |
