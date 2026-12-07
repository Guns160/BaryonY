"""Generate publication-grade multi-panel figures for Proposition 2, Proposition 3,
and Verification Benchmarks T2/T3 for PHYS-2026-001.

Outputs (300 DPI):
- /home/antigravity/phys_2026_001/figures/fig_prop2_rcrit_and_sensitivity.png
- /home/antigravity/phys_2026_001/figures/fig_prop3_diquark_collapse.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path("/home/antigravity/phys_2026_001")
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

LN3 = math.log(3.0)
TWO_LN3 = 2.0 * LN3
THRESH_215 = 2.15 * LN3
THREE_LN3 = 3.0 * LN3

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def make_prop2_figure() -> Path:
    with open(BASE / "experiments/prop2/prop2_results.json") as f:
        p2 = json.load(f)
    with open(BASE / "tomography/verification_results.json") as f:
        vr = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.6), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.08, wspace=0.06, hspace=0.08)
    fig.suptitle(
        r"Proposition 2: Critical Scale $R_{\mathrm{crit}}\sqrt{\sigma_0}$, Total $\mathrm{FTE}^2$, Parameter Error Budget & Benchmarks",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )

    # ---- Panel (a): Internal color FTE^2 vs R ----
    ax = axes[0, 0]
    scan_fix = p2["section_a_main_scan"]["fix"]
    scan_exp = p2["section_a_main_scan"]["exp"]
    R_arr = np.array([r["R"] for r in scan_exp])

    def extract_series(scan, conv):
        m = np.array([r["model_Y_at_ell_star"]["conventions"][conv]["mean"] for r in scan])
        s = np.array([r["model_Y_at_ell_star"]["conventions"][conv]["stderr"] for r in scan])
        return m, s

    p4_exp, p4_exp_e = extract_series(scan_exp, "prompt_4case")
    p4_fix, p4_fix_e = extract_series(scan_fix, "prompt_4case")
    ed_exp, _ = extract_series(scan_exp, "exact_donnelly")
    sc_exp, _ = extract_series(scan_exp, "strict_core_zero")
    qd_exp = np.array([r["model_QD_center"]["mean"] for r in scan_exp])
    del_h_exp = np.array([r["model_Delta_center"]["half_weight"]["mean"] for r in scan_exp])

    ax.axvspan(0.74, 2.50, color="#e8f3ff", alpha=0.55, zorder=0, label=r"Physical baryon window ($4\xi_0 < R \leq 2.5$)")
    ax.axvline(2.50, color="#2b5c8f", ls=":", lw=1.2, zorder=1)
    ax.axhline(TWO_LN3, color="#444444", ls="--", lw=1.0, zorder=1)
    ax.axhline(THRESH_215, color="#d95f02", ls="-.", lw=1.1, zorder=1)
    ax.axhline(THREE_LN3, color="#666666", ls=":", lw=0.9, zorder=1)

    ax.plot(R_arr, ed_exp, color="#7b3294", ls="--", lw=1.7, marker="^", ms=3.8, label=r"Model-Y exact_donnelly ($P_{\mathrm{exp}}$)")
    ax.plot(R_arr, p4_fix, color="#ca0020", ls="-", lw=2.2, marker="s", ms=4.0, alpha=0.85, label=r"Model-Y prompt_4case ($P_{\mathrm{fix}}$)")
    ax.plot(R_arr, p4_exp, color="#b2182b", ls="-", lw=2.4, marker="o", ms=4.3, label=r"Model-Y prompt_4case ($P_{\mathrm{exp}}$, primary)")
    ax.fill_between(R_arr, p4_exp - 2 * p4_exp_e, p4_exp + 2 * p4_exp_e, color="#b2182b", alpha=0.18)
    ax.plot(R_arr, sc_exp, color="#636363", ls=":", lw=1.7, marker="v", ms=3.6, label=r"Model-Y strict_core_zero ($P_{\mathrm{exp}}$)")
    ax.plot(R_arr, qd_exp, color="#0571b0", ls="-", lw=1.8, marker="D", ms=3.5, label=r"Model-QD center ($P_{\mathrm{exp}}$, cap $2\ln 3$)")
    ax.plot(R_arr, del_h_exp, color="#1b7837", ls="-.", lw=1.5, label=r"Model-$\Delta$ half_weight center ($P_{\mathrm{exp}}$)")

    rc_fix = 2.081
    rc_exp = 2.219
    ax.scatter([rc_fix, rc_exp], [THRESH_215, THRESH_215], color=["#ca0020", "#b2182b"], edgecolor="black", s=52, zorder=6)
    ax.annotate(
        r"$R_{\mathrm{crit}}^{\mathrm{exp}}=2.22\pm 0.02$" + "\n" + r"$R_{\mathrm{crit}}^{\mathrm{fix}}=2.08\pm 0.02$",
        xy=(rc_exp, THRESH_215),
        xytext=(2.90, 1.50),
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#b2182b", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#b2182b", lw=1.1, connectionstyle="arc3,rad=-0.15"),
    )

    ax.text(5.92, THREE_LN3 + 0.04, r"$3\ln 3$", ha="right", va="bottom", fontsize=8.0, color="#555555")
    ax.text(5.92, THRESH_215 + 0.04, r"$2.15\ln 3$", ha="right", va="bottom", fontsize=8.0, color="#d95f02")
    ax.text(5.92, TWO_LN3 - 0.13, r"$2\ln 3$", ha="right", va="top", fontsize=8.0, color="#444444")

    ax.set_title(r"(a) Internal Color $\tilde{S}_{\mathrm{internal}}(B_{\ell_*}(0))$ vs. Baryon Scale $R\sqrt{\sigma_0}$")
    ax.set_xlabel(r"Baryon Arm Radius $R\sqrt{\sigma_0}$ ($\ell_* = 0.495\,R$)")
    ax.set_ylabel(r"Internal Color $\mathrm{FTE}^2$ $\tilde{S}_{\mathrm{internal}}$ [nats]")
    ax.set_xlim(0.55, 6.10)
    ax.set_ylim(0.45, 3.55)
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    # ---- Panel (b): Total FTE^2 (Internal + Peschel Vibrational) & Y-QD Differential ----
    ax = axes[0, 1]
    tot_q1_p4 = np.array([r["totals_and_diffs"]["by_convention"]["prompt_4case"]["Y_tot_q1"] for r in scan_exp])
    tot_q2_p4 = np.array([r["totals_and_diffs"]["by_convention"]["prompt_4case"]["Y_tot_q2"] for r in scan_exp])
    qd_tot_q1 = np.array([r["totals_and_diffs"]["QD_tot_q1"] for r in scan_exp])
    diff_q1_p4 = np.array([r["totals_and_diffs"]["by_convention"]["prompt_4case"]["Delta_tot_q1_Y_minus_QD"] for r in scan_exp])
    diff_q2_p4 = np.array([r["totals_and_diffs"]["by_convention"]["prompt_4case"]["Delta_tot_q2_Y_minus_QD"] for r in scan_exp])
    diff_q1_sc = np.array([r["totals_and_diffs"]["by_convention"]["strict_core_zero"]["Delta_tot_q1_Y_minus_QD"] for r in scan_exp])
    vib_y_q1 = np.array([r["peschel_vibrational"]["Y_q1"] for r in scan_exp])
    vib_qd_q1 = np.array([r["peschel_vibrational"]["QD_q1"] for r in scan_exp])

    ax.axvspan(0.74, 2.50, color="#e8f3ff", alpha=0.50, zorder=0)
    ax.axvline(2.50, color="#2b5c8f", ls=":", lw=1.2)
    ax.axhline(THRESH_215, color="#d95f02", ls="-.", lw=1.0)
    ax.axhline(0.0, color="#333333", ls="-", lw=0.7)

    ax.plot(R_arr, tot_q1_p4, color="#b2182b", lw=2.3, marker="o", ms=3.8, label=r"Model-Y Total $\tilde{S}^{(1)}_{\mathrm{tot}}$ (prompt_4case, $q=1$)")
    ax.plot(R_arr, tot_q2_p4, color="#ef8a62", lw=2.0, ls="--", marker="s", ms=3.5, label=r"Model-Y Total $\tilde{S}^{(2)}_{\mathrm{tot}}$ (prompt_4case, $q=2$)")
    ax.plot(R_arr, qd_tot_q1, color="#0571b0", lw=1.9, marker="D", ms=3.4, label=r"Model-QD Total $\tilde{S}^{(1)}_{\mathrm{tot}}$ ($q=1$)")
    ax.plot(R_arr, diff_q1_p4, color="#1b7837", lw=2.2, ls="-", label=r"$\Delta\tilde{S}^{(1)}_{\mathrm{tot}} = \mathrm{Y}-\mathrm{QD}$ (prompt_4case)")
    ax.plot(R_arr, diff_q2_p4, color="#5aae61", lw=1.7, ls="--", label=r"$\Delta\tilde{S}^{(2)}_{\mathrm{tot}}$ (prompt_4case, $q=2$)")
    ax.plot(R_arr, diff_q1_sc, color="#762a83", lw=1.6, ls=":", label=r"$\Delta\tilde{S}^{(1)}_{\mathrm{tot}}$ (strict_core_zero, lower bound)")
    ax.plot(R_arr, vib_y_q1, color="#555555", lw=1.2, ls="-.", alpha=0.85, label=r"Peschel $\tilde{S}^{(1)}_{\mathrm{vib},Y}$ ($a=\xi_0$)")
    ax.plot(R_arr, vib_qd_q1, color="#999999", lw=1.1, ls="-.", alpha=0.85, label=r"Peschel $\tilde{S}^{(1)}_{\mathrm{vib},QD}$ ($a=\xi_0$)")

    ax.annotate(
        r"At $R=2.5$: $\Delta\tilde{S}^{(1)}_{\mathrm{tot}}=+1.23$ ($+654\sigma$)" + "\n" + r"$\Delta\tilde{S}^{(1)}_{\mathrm{vib}}=+0.88$ reinforces Y vs. QD",
        xy=(2.50, 1.230),
        xytext=(3.10, 0.45),
        fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#1b7837", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.1),
    )

    ax.set_title(r"(b) Total $\mathrm{FTE}^2$ ($\tilde{S}_{\mathrm{int}}+\tilde{S}_{\mathrm{vib}}^{(q)}$) & Model-Y vs. Model-QD Contrast ($P_{\mathrm{exp}}$)")
    ax.set_xlabel(r"Baryon Arm Radius $R\sqrt{\sigma_0}$ ($\ell_* = 0.495\,R$)")
    ax.set_ylabel(r"Entropy / Differential $\Delta\tilde{S}$ [nats]")
    ax.set_xlim(0.55, 6.10)
    ax.set_ylim(-0.05, 5.15)
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4, ncol=1)

    # ---- Panel (c): R_crit(2.15 ln 3) Forest / Sensitivity Plot ----
    ax = axes[1, 0]
    entries = [
        (r"exact_donnelly $P_{\mathrm{exp}}$ ($M_J=0.1355$)", 1.5257, 0.0326, "#7b3294", "^"),
        (r"exact_donnelly $P_{\mathrm{fix}}$ ($M_J=0.1355$)", 1.5384, 0.0300, "#7b3294", "s"),
        (r"prompt_4case $P_{\mathrm{fix}}$ ($M_J=0.1355$)", 2.0810, 0.0193, "#ca0020", "s"),
        (r"prompt_4case $P_{\mathrm{exp}}$ ($M_J=0.1355$, PRIMARY)", 2.2192, 0.0238, "#b2182b", "o"),
        (r"prompt_4case $M_J=0$, $\Lambda_{\mathrm{UV}}=0.5\,\xi_0^{-1}$ (exp)", 1.9658, 0.010, "#1f78b4", "D"),
        (r"prompt_4case $M_J=0$, $\Lambda_{\mathrm{UV}}=1.0\,\xi_0^{-1}$ (exp)", 2.1155, 0.010, "#1f78b4", "D"),
        (r"prompt_4case $M_J=0$, $\Lambda_{\mathrm{UV}}=2.0\,\xi_0^{-1}$ (exp)", 2.5000, 0.012, "#1f78b4", "D"),
        (r"strict_core_zero $P_{\mathrm{fix}}$ ($M_J=0.1355$, lower bd)", 2.6350, 0.031, "#636363", "v"),
        (r"strict_core_zero $P_{\mathrm{exp}}$ ($M_J=0.1355$, lower bd)", 3.2444, 0.0364, "#636363", "v"),
    ]
    y_pos = np.arange(len(entries))[::-1]
    ax.axvspan(0.74, 2.50, color="#e8f3ff", alpha=0.55, zorder=0)
    ax.axvline(2.50, color="#2b5c8f", ls="--", lw=1.4, label=r"Prop. 2 physical target $R = 2.5\,\sigma_0^{-1/2}$ ($\approx 1.12\,\mathrm{fm}$)")

    for y, (lbl, val, err, col, mk) in zip(y_pos, entries):
        ax.errorbar(val, y, xerr=err, fmt=mk, color=col, ecolor=col, elinewidth=1.8, capsize=4, ms=6.2, zorder=4)
        ax.text(val + err + 0.04, y, f"{val:.3f}±{err:.3f}", va="center", ha="left", fontsize=7.8, color="#222222")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([e[0] for e in entries], fontsize=7.9)
    ax.set_xlabel(r"Critical Scale $R_{\mathrm{crit}}(2.15\ln 3)\,\sqrt{\sigma_0}$ (Internal-Only)")
    ax.set_title(r"(c) $R_{\mathrm{crit}}(2.15\ln 3)$ Error Budget & $M_J=0$ UV Sensitivity")
    ax.set_xlim(1.25, 3.88)
    ax.set_ylim(-0.7, len(entries) - 0.3)
    ax.grid(True, axis="x", ls=":", alpha=0.4)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.8)

    # ---- Panel (d): Verification Benchmarks T3 (ASV26 single-arm) + T2 inset ----
    ax = axes[1, 1]
    t3_fix = vr["T3_single_arm_asv26"]["distributions"]["fix"]
    t3_exp = vr["T3_single_arm_asv26"]["distributions"]["exp"]
    y_scan = np.array(t3_fix["y_scan"])
    ax.plot(y_scan, t3_fix["analytic_asv26"], color="#ca0020", lw=1.8, label=r"ASV26 analytic ($P_{\mathrm{fix}}$, rel $L_2=0.50\%$)")
    ax.errorbar(
        y_scan, t3_fix["midpoint_s_mc_means"], yerr=t3_fix["midpoint_s_mc_stderrs"],
        fmt="o", color="#ca0020", ms=4.5, capsize=2.5, label=r"Engine RQMC ($P_{\mathrm{fix}}$)"
    )
    ax.plot(y_scan, t3_exp["analytic_asv26"], color="#0571b0", lw=1.8, ls="--", label=r"ASV26 analytic ($P_{\mathrm{exp}}$, rel $L_2=0.46\%$)")
    ax.errorbar(
        y_scan + 0.015, t3_exp["midpoint_s_mc_means"], yerr=t3_exp["midpoint_s_mc_stderrs"],
        fmt="s", color="#0571b0", ms=4.2, capsize=2.5, label=r"Engine RQMC ($P_{\mathrm{exp}}$)"
    )
    ax.set_title(r"(d) Benchmarks T3 (ASV26 Single-Arm Scan, $R=4$) & T2 Inset")
    ax.set_xlabel(r"Transverse Probe Offset $y_0\sqrt{\sigma_0}$ at Arm-1 Midpoint ($s_1=R/2$)")
    ax.set_ylabel(r"Single-Arm $\tilde{S}_{\mathrm{internal}}$ [nats]")
    ax.set_xlim(-1.32, 1.32)
    ax.set_ylim(0.25, 1.32)
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="lower center", frameon=True, framealpha=0.92, fontsize=7.5, ncol=2)

    # Inset: T2 massless log broadening (cleanly placed in top-right white space)
    ins = ax.inset_axes([0.64, 0.62, 0.34, 0.33])
    t2 = vr["T2_massless_log_slope"]
    lam = 1.0 / 0.185
    x_log = np.log(lam * np.array(t2["R_values"]))
    y_eta = np.array(t2["eta_xx_values"])
    ins.plot(x_log, y_eta, color="#2b5c8f", lw=1.5)
    ins.scatter(x_log, y_eta, color="#ca0020", s=16, zorder=4)
    ins.set_title(r"T2: slope $= \frac{2}{3\pi}$ (err $1.3\times 10^{-15}$)", fontsize=7.0, pad=2)
    ins.set_xlabel(r"$\ln(\Lambda_{\mathrm{UV}} R)$", fontsize=7.0, labelpad=1)
    ins.set_ylabel(r"$\langle\eta_{J,x}^2\rangle$", fontsize=7.0, labelpad=1)
    ins.tick_params(labelsize=6.6)
    ins.grid(True, ls=":", alpha=0.35)

    out_path = FIG_DIR / "fig_prop2_rcrit_and_sensitivity.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_prop3_figure() -> Path:
    with open(BASE / "experiments/prop3/prop3_results.json") as f:
        p3 = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.6), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.08, wspace=0.06, hspace=0.08)
    fig.suptitle(
        r"Proposition 3: Diquark & Obtuse Collapse Phase Diagram $d_{\mathrm{crit}}(H, \xi_0)$ on Isosceles $T_{\mathrm{iso}}(H, d)$",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )

    # ---- Panel (a): Collapse curves vs d/H ----
    ax = axes[0, 0]
    H_list = ["1.50", "2.00", "2.50", "3.00", "3.75"]
    colors = {
        "1.50": "#8c510a",
        "2.00": "#bf812d",
        "2.50": "#0571b0",
        "3.00": "#1b7837",
        "3.75": "#b2182b",
    }
    ax.axhline(TWO_LN3, color="#333333", ls="--", lw=1.1, zorder=1)
    ax.axhline(THRESH_215, color="#d95f02", ls="-.", lw=1.0, zorder=1)
    ax.axvline(2.0 / math.sqrt(3.0), color="#555555", ls=":", lw=1.0, zorder=1)

    for H_str in H_list:
        block = p3["part2_collapse_curves"][H_str]
        H_val = block["H"]
        pts = [pt for pt in block["points"] if pt["d_over_H"] <= 1.80]
        d_over_H = np.array([0.0] + [pt["d_over_H"] for pt in pts])
        sB = np.array(
            [block["d0_model_qd"]["exp"]["mean"]]
            + [pt["exp"]["protocol_B"]["best"]["prompt_4case"]["mean"] for pt in pts]
        )
        sA = np.array(
            [0.0]
            + [pt["exp"]["protocol_A"]["best"]["prompt_4case"]["mean"] for pt in pts]
        )
        col = colors[H_str]
        ax.plot(d_over_H, sB, color=col, lw=2.1, marker="o", ms=3.4, label=rf"$H={H_val:.2f}$ ($R_{{\mathrm{{eq}}}}={H_val*2/3:.2f}$) Proto B")
        if H_str in ("2.50", "3.00", "3.75"):
            ax.plot(d_over_H, sA, color=col, lw=1.35, ls="--", alpha=0.80, label=rf"$H={H_val:.2f}$ Proto A (window)")

    ax.text(2.0 / math.sqrt(3.0) + 0.03, 2.66, r"$d_{\mathrm{eq}} = \frac{2H}{\sqrt{3}}$", fontsize=8.2, color="#444444")
    ax.text(1.74, TWO_LN3 + 0.03, r"$2\ln 3$", ha="right", va="bottom", fontsize=8.0, color="#333333")
    ax.text(1.74, THRESH_215 + 0.03, r"$2.15\ln 3$", ha="right", va="bottom", fontsize=8.0, color="#d95f02")
    ax.annotate(
        "Intermediate-$d$\nstiffening peak",
        xy=(0.45, 2.286),
        xytext=(0.12, 2.58),
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#1b7837", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.0),
    )

    ax.set_title(r"(a) Diquark Collapse Curves $\max_{x_0}\tilde{S}_{\mathrm{int}}(B_{\ell_*}(x_0))$ (prompt_4case, $P_{\mathrm{exp}}$)")
    ax.set_xlabel(r"Normalized Diquark Separation $d / H$ ($d=0$: exact Model-QD)")
    ax.set_ylabel(r"Peak Internal Color $\mathrm{FTE}^2$ [nats]")
    ax.set_xlim(-0.04, 1.78)
    ax.set_ylim(0.0, 2.86)
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.0, ncol=2)

    # ---- Panel (b): Complete (H, d) Phase Diagram ----
    ax = axes[0, 1]
    H_grid = np.linspace(1.4, 4.65, 200)
    ax.plot(H_grid, (2.0 / math.sqrt(3.0)) * H_grid, color="#444444", ls="-.", lw=1.2, label=r"Equilateral $d_{\mathrm{eq}} = \frac{2}{\sqrt{3}}H$")
    ax.plot(H_grid, 2.0 * math.sqrt(3.0) * H_grid, color="#8c510a", ls=":", lw=1.5, label=r"Classical $120^\circ$ Steiner $d_{\mathrm{Steiner}}^{\mathrm{obt}} = 2\sqrt{3}H$")
    ax.axhline(0.0, color="#8c510a", ls=":", lw=1.3)

    H_pB_exp_dq = np.array([2.913, 3.00, 3.75, 4.50])
    d_pB_exp_dq = np.array([2.913 * 2 / math.sqrt(3), 0.7736, 0.2459, 0.0158])
    H_pB_exp_obt = np.array([2.913, 3.00, 3.75])
    d_pB_exp_obt = np.array([2.913 * 2 / math.sqrt(3), 8.0920, 12.1020])

    H_pB_fix_dq = np.array([2.713, 3.00, 3.75, 4.50])
    d_pB_fix_dq = np.array([2.713 * 2 / math.sqrt(3), 0.4249, 0.2388, 0.1107])
    H_pB_fix_obt = np.array([2.713, 3.00, 3.75])
    d_pB_fix_obt = np.array([2.713 * 2 / math.sqrt(3), 8.7934, 12.3972])

    H_pA_exp_dq = np.array([2.913, 3.00, 3.75, 4.50])
    d_pA_exp_dq = np.array([2.913 * 2 / math.sqrt(3), 3.3815, 3.3934, 3.3996])
    H_pA_exp_obt = np.array([2.913, 3.00, 3.75])
    d_pA_exp_obt = np.array([2.913 * 2 / math.sqrt(3), 3.6325, 6.0303])

    H_pA_fix_dq = np.array([2.713, 3.00, 3.75, 4.50])
    d_pA_fix_dq = np.array([2.713 * 2 / math.sqrt(3), 3.1670, 3.1806, 3.1787])
    H_pA_fix_obt = np.array([2.713, 3.00, 3.75])
    d_pA_fix_obt = np.array([2.713 * 2 / math.sqrt(3), 4.0488, 6.4826])

    H_fill_B = np.array([2.913, 3.00, 3.75])
    ax.fill_between(H_fill_B, [2.913 * 2 / math.sqrt(3), 0.7736, 0.2459], [2.913 * 2 / math.sqrt(3), 8.0920, 12.1020],
                    color="#f4a582", alpha=0.28, label=r"Proto B Y-resolvable island ($P_{\mathrm{exp}}, \tilde{S}>2\ln 3$)")
    ax.fill_between(H_fill_B, [2.913 * 2 / math.sqrt(3), 3.3815, 3.3934], [2.913 * 2 / math.sqrt(3), 3.6325, 6.0303],
                    color="#b2182b", alpha=0.25, label=r"Proto A Y-resolvable island ($P_{\mathrm{exp}}$)")

    ax.plot(H_pB_exp_dq, d_pB_exp_dq, color="#b2182b", lw=2.3, marker="o", ms=4.5, label=r"Proto B $d_{\mathrm{crit}}^{\mathrm{dq/obt}}$ (p4, $P_{\mathrm{exp}}$)")
    ax.plot(H_pB_exp_obt, d_pB_exp_obt, color="#b2182b", lw=2.3, marker="o", ms=4.5)
    ax.plot(H_pB_fix_dq, d_pB_fix_dq, color="#ef8a62", lw=1.7, ls="--", marker="s", ms=3.8, label=r"Proto B $d_{\mathrm{crit}}^{\mathrm{dq/obt}}$ (p4, $P_{\mathrm{fix}}$)")
    ax.plot(H_pB_fix_obt, d_pB_fix_obt, color="#ef8a62", lw=1.7, ls="--", marker="s", ms=3.8)

    ax.plot(H_pA_exp_dq, d_pA_exp_dq, color="#0571b0", lw=2.2, marker="^", ms=4.5, label=r"Proto A $d_{\mathrm{crit}}^{\mathrm{dq/obt}}$ (p4, $P_{\mathrm{exp}}$)")
    ax.plot(H_pA_exp_obt, d_pA_exp_obt, color="#0571b0", lw=2.2, marker="^", ms=4.5)
    ax.plot(H_pA_fix_dq, d_pA_fix_dq, color="#92c5de", lw=1.6, ls="--", marker="v", ms=3.8, label=r"Proto A $d_{\mathrm{crit}}^{\mathrm{dq/obt}}$ (p4, $P_{\mathrm{fix}}$)")
    ax.plot(H_pA_fix_obt, d_pA_fix_obt, color="#92c5de", lw=1.6, ls="--", marker="v", ms=3.8)

    ax.axvline(1.5, color="#888888", ls=":", lw=0.9)
    ax.axvline(2.5, color="#888888", ls=":", lw=0.9)
    ax.text(1.53, 5.4, r"$H=1.5$" + "\n(all collapsed)", fontsize=7.4, color="#555555", bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    ax.text(2.47, 5.4, r"$H=2.5$" + "\n(p4<2ln3;\ned open)", ha="right", fontsize=7.3, color="#555555", bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    ax.annotate(
        r"Universal Proto-A asymptote" + "\n" + r"$d_{\mathrm{crit}}^{(A)}\approx 3.39$ (exp), $3.18$ (fix)",
        xy=(4.15, 3.396),
        xytext=(3.05, 1.35),
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#0571b0", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#0571b0", lw=1.0),
    )

    ax.set_title(r"(b) Complete $(H, d)$ Topological Phase Diagram (prompt_4case, $\tilde{S}=2\ln 3$)")
    ax.set_xlabel(r"Isosceles Altitude $H\sqrt{\sigma_0}$")
    ax.set_ylabel(r"Base Quark Separation $d\sqrt{\sigma_0}$")
    ax.set_xlim(1.40, 4.65)
    ax.set_ylim(-0.35, 14.5)
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.9)

    # ---- Panel (c): Microscopic mechanism breakdown at H=3.0 (P_exp, Protocol B) ----
    ax = axes[1, 0]
    pts3 = p3["part2_collapse_curves"]["3.00"]["points"]
    d3 = np.array([pt["d"] for pt in pts3])
    sig_x = np.array([pt["sigma_Jx"] for pt in pts3])
    sig_y = np.array([pt["sigma_Jy"] for pt in pts3])
    f_merge = np.array([pt["exp"]["protocol_B"]["best"]["prompt_4case"]["regimes"]["f_merge_given_A"] for pt in pts3])
    pA_3ln3 = np.array([pt["exp"]["protocol_B"]["best"]["prompt_4case"]["regimes"]["P_A_3ln3"] for pt in pts3])
    pA_tot = np.array([pt["exp"]["protocol_B"]["best"]["prompt_4case"]["regimes"]["P_A"] for pt in pts3])

    ax.axvline(0.7736, color="#b2182b", ls="--", lw=1.2, label=r"$d_{\mathrm{crit}}^{(B,\mathrm{dq})}=0.774$")
    ax.axvline(8.0920, color="#7b3294", ls="--", lw=1.2, label=r"$d_{\mathrm{crit}}^{(B,\mathrm{obt})}=8.092$")
    ax.axvline(3.0 * 2 / math.sqrt(3), color="#555555", ls=":", lw=1.0)

    ax.plot(d3, f_merge, color="#b2182b", lw=2.2, marker="o", ms=3.8, label=r"Arm-pair merge fraction $f_{\mathrm{merge}|A}$")
    ax.plot(d3, pA_tot, color="#0571b0", lw=1.8, ls="-", marker="s", ms=3.3, label=r"Regime A capture $P_A$")
    ax.plot(d3, pA_3ln3, color="#1b7837", lw=1.8, ls="--", marker="^", ms=3.4, label=r"Resolved $3\ln 3$ prob. $P(A\wedge 3\ln 3)$")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(d3, sig_x, color="#e66101", lw=1.9, ls="-.", label=r"Longitudinal jitter $\sigma_{J,x}$")
    ax2.plot(d3, sig_y, color="#5e3c99", lw=1.7, ls=":", label=r"Transverse jitter $\sigma_{J,y}$")
    ax2.set_ylabel(r"Junction RMS Jitter $\sigma_{J,i}\sqrt{\sigma_0}$", color="#444444")
    ax2.set_ylim(0.45, 1.15)

    ax.set_title(r"(c) Collapse Mechanisms at $H=3.0$ ($P_{\mathrm{exp}}$, Proto B): Merging vs. Soft Mode")
    ax.set_xlabel(r"Base Quark Separation $d\sqrt{\sigma_0}$")
    ax.set_ylabel(r"Probability / Conditional Fraction")
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 0.85)
    ax.grid(True, ls=":", alpha=0.35)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", frameon=True, framealpha=0.92, fontsize=7.0, ncol=2)

    # ---- Panel (d): Peschel Vibrational Collapse along H=2.5 ----
    ax = axes[1, 1]
    pts25 = p3["part2_collapse_curves"]["2.50"]["points"]
    d25 = [0.0]
    vib_y_q1, vib_qd_q1, dvib_q1, dvib_q2 = [p3["part2_collapse_curves"]["2.50"]["d0_model_qd"]["S_vib_QD_q1"]], [p3["part2_collapse_curves"]["2.50"]["d0_model_qd"]["S_vib_QD_q1"]], [0.0], [0.0]
    for pt in pts25:
        v = pt.get("vibrational")
        if v and "protocol_B" in v and pt["d"] <= 4.5:
            d25.append(pt["d"])
            vib_y_q1.append(v["protocol_B"]["S_vib_Y_q1"])
            vib_qd_q1.append(v["protocol_B"]["S_vib_QD_q1"])
            dvib_q1.append(v["protocol_B"]["dS_vib_q1"])
            dvib_q2.append(v["protocol_B"]["dS_vib_q2"])

    d25 = np.array(d25)
    ax.axhline(0.0, color="#333333", ls="--", lw=0.9)
    ax.axvline(2.5 * 2 / math.sqrt(3), color="#555555", ls=":", lw=1.0)
    ax.plot(d25, vib_y_q1, color="#b2182b", lw=2.1, marker="o", ms=4.2, label=r"Model-Y $\tilde{S}^{(1)}_{\mathrm{vib},Y}$ (Proto B)")
    ax.plot(d25, vib_qd_q1, color="#0571b0", lw=1.8, ls="--", marker="D", ms=3.8, label=r"Model-QD $\tilde{S}^{(1)}_{\mathrm{vib},QD}$")
    ax.plot(d25, dvib_q1, color="#1b7837", lw=2.3, marker="s", ms=4.2, label=r"$\Delta\tilde{S}^{(1)}_{\mathrm{vib}} = \mathrm{Y}-\mathrm{QD}$ ($q=1$)")
    ax.plot(d25, dvib_q2, color="#7b3294", lw=1.9, ls="-.", marker="^", ms=4.0, label=r"$\Delta\tilde{S}^{(2)}_{\mathrm{vib}}$ ($q=2$)")

    ax.text(2.5 * 2 / math.sqrt(3) + 0.06, 0.05, r"$d_{\mathrm{eq}}=2.89$", fontsize=8.0, color="#444444")
    ax.annotate(
        r"Smooth collapse to QD:" + "\n" + r"$\Delta\tilde{S}^{(1)}_{\mathrm{vib}}: +0.63 \to +0.01 \to 0$",
        xy=(0.75, 0.013),
        xytext=(0.55, 0.72),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#1b7837", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.1),
    )

    ax.set_title(r"(d) Independent Peschel Vibrational Collapse along $H=2.5$ ($a=\xi_0$, Proto B)")
    ax.set_xlabel(r"Base Quark Separation $d\sqrt{\sigma_0}$")
    ax.set_ylabel(r"Vibrational Entropy / Contrast [nats]")
    ax.set_xlim(-0.10, 4.55)
    ax.set_ylim(-0.08, 1.35)
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    out_path = FIG_DIR / "fig_prop3_diquark_collapse.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p_prop2 = make_prop2_figure()
    p_prop3 = make_prop3_figure()
    print(f"Saved: {p_prop2} ({p_prop2.stat().st_size / 1024:.1f} KB)")
    print(f"Saved: {p_prop3} ({p_prop3.stat().st_size / 1024:.1f} KB)")
