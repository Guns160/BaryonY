#!/usr/bin/env python3
"""Generate publication-grade 2D & 1D entanglement tomography figures (PHYS-2026-001).

Reads /home/antigravity/phys_2026_001/experiments/tomo2d/tomo2d_results.json and outputs:
  1. /home/antigravity/phys_2026_001/figures/fig_tomo2d_comparison.png
     4x4 spatial tomography comparison across Physical Baryon Scale (R=2.5, ell=1.10),
     Delta-Hollowing Onset (R=4.0, ell=1.15), Deep Asymptotic Hollowed-Delta (R=6.0, ell=1.50),
     and Rigid Classical Limit T4 (R=2.5, ell=0.65, sigma0=1e4, xi0=1e-3), comparing
     Model-Y (prompt_4case), Model-QD, Model-Delta (fundamental), and Model-Delta (half_weight).
  2. /home/antigravity/phys_2026_001/figures/fig_tomo1d_profiles.png
     2x2 high-precision (N=32768) 1D x-axis tomography profiles along y_0=0 at
     R=2.5 (ell=1.10, 0.65), R=4.0 (ell=1.15), and R=6.0 (ell=1.50) with +-1 sigma_num
     shaded error bands and 2 ln 3 / 2.15 ln 3 / 3 ln 3 reference markers.
  3. /home/antigravity/phys_2026_001/figures/fig_tomo2d_probe_tradeoff.png
     2x4 probe-size tradeoff at R=2.5 (ell=1.10 vs ell=0.65) and prompt_4case vs exact_donnelly map.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.ticker import FixedLocator
import numpy as np

PROJECT_ROOT = Path("/home/antigravity/phys_2026_001")
DATA_PATH = PROJECT_ROOT / "experiments" / "tomo2d" / "tomo2d_results.json"
FIG_DIR = PROJECT_ROOT / "figures"

LN3 = float(np.log(3.0))
TWO_LN3 = 2.0 * LN3
THRESH_215 = 2.15 * LN3
THREE_LN3 = 3.0 * LN3


def _configure_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 9.2,
            "figure.titlesize": 13.5,
            "figure.titleweight": "bold",
            "axes.linewidth": 0.9,
            "savefig.dpi": 300,
            "mathtext.fontset": "dejavusans",
        }
    )


def _to_arr_2d(grid_list: List[List[Optional[float]]]) -> np.ndarray:
    return np.array([[np.nan if v is None else float(v) for v in row] for row in grid_list], dtype=np.float64)


def _to_arr_1d(vals: List[Optional[float]]) -> np.ndarray:
    return np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float64)


def _plot_single_2d_panel(
    ax: plt.Axes,
    regime: Dict[str, Any],
    model_key: str,
    cmap: matplotlib.colors.Colormap,
    vmin: float = 0.0,
    vmax: float = 3.50,
    is_rigid: bool = False,
    show_2ln3_contour: bool = True,
) -> Any:
    """Render a single 2D tomography panel in normalized coordinates (x_0/R, y_0/R)."""
    R = float(regime["params"]["R"])
    ell = float(regime["params"]["ell"])
    ell_r = ell / R
    xs_r = np.asarray(regime["x_grid"], dtype=np.float64) / R
    ys_r = np.asarray(regime["y_grid"], dtype=np.float64) / R
    data = _to_arr_2d(regime["maps"][model_key]["mean"])

    quarks_r = np.asarray(regime["geometry"]["quarks"], dtype=np.float64) / R
    dq_r = np.asarray(regime["geometry"]["qd_diquark"], dtype=np.float64) / R
    q1_r = np.asarray(regime["geometry"]["qd_quark"], dtype=np.float64) / R

    dx = xs_r[1] - xs_r[0]
    dy = ys_r[1] - ys_r[0]
    x_edges = np.concatenate([[xs_r[0] - 0.5 * dx], 0.5 * (xs_r[:-1] + xs_r[1:]), [xs_r[-1] + 0.5 * dx]])
    y_edges = np.concatenate([[ys_r[0] - 0.5 * dy], 0.5 * (ys_r[:-1] + ys_r[1:]), [ys_r[-1] + 0.5 * dy]])

    from scipy.ndimage import distance_transform_edt

    ax.set_facecolor("#16111f")
    # Fill NaN pixels underneath the exact geometric exclusion Circle patches using nearest valid pixel
    # so square pcolormesh cell corners never create dark 1-pixel notches outside the circular rim.
    nan_mask = np.isnan(data)
    if np.any(nan_mask) and not np.all(nan_mask):
        _, nearest_idx = distance_transform_edt(nan_mask, return_indices=True)
        display_data = data[nearest_idx[0], nearest_idx[1]]
    else:
        display_data = data

    im = ax.pcolormesh(
        x_edges,
        y_edges,
        display_data,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        shading="flat",
        rasterized=True,
    )

    # Highlight 2 ln 3 threshold contour (exact Model-QD ceiling) on stochastic maps
    if show_2ln3_contour and not is_rigid:
        finite_max = float(np.nanmax(data))
        finite_min = float(np.nanmin(data))
        if finite_max > TWO_LN3 + 0.02 and finite_min < TWO_LN3 - 0.02:
            XX, YY = np.meshgrid(xs_r, ys_r)
            ax.contour(
                XX,
                YY,
                display_data,
                levels=[TWO_LN3],
                colors=["#56E0FF"],
                linewidths=[1.45],
                linestyles=["-"],
                zorder=3,
            )

    # Overlay classical flux-tube skeleton
    line_kw = dict(color="white", linestyle="--", linewidth=1.1, alpha=0.88, zorder=4)
    if model_key.startswith("Y_"):
        for q in quarks_r:
            ax.plot([0.0, q[0]], [0.0, q[1]], **line_kw)
        ax.scatter([0.0], [0.0], marker="*", s=56, color="#56E0FF", edgecolor="black", linewidth=0.5, zorder=7)
    elif model_key == "QD":
        ax.plot([dq_r[0], q1_r[0]], [dq_r[1], q1_r[1]], **line_kw)
        ax.plot(
            [quarks_r[1, 0], quarks_r[2, 0]],
            [quarks_r[1, 1], quarks_r[2, 1]],
            color="white",
            linestyle=":",
            linewidth=0.95,
            alpha=0.52,
            zorder=4,
        )
        ax.scatter(
            quarks_r[1:, 0],
            quarks_r[1:, 1],
            s=26,
            facecolors="none",
            edgecolors="white",
            linewidths=0.9,
            alpha=0.68,
            zorder=6,
        )
    elif model_key.startswith("Delta_"):
        for idx_a, idx_b in ((0, 1), (1, 2), (2, 0)):
            ax.plot(
                [quarks_r[idx_a, 0], quarks_r[idx_b, 0]],
                [quarks_r[idx_a, 1], quarks_r[idx_b, 1]],
                **line_kw,
            )
        ax.scatter([0.0], [0.0], marker="+", s=34, color="#56E0FF", linewidth=1.1, zorder=6)

    # Smooth circular exclusion disks over masked regions
    excl_kw = dict(facecolor="#d8dde4", edgecolor="#5a6270", linewidth=0.9, hatch="////", alpha=1.0, zorder=5)
    if model_key == "QD":
        for src, lbl in ((dq_r, r"$D$"), (q1_r, r"$Q_1$")):
            ax.add_patch(Circle((src[0], src[1]), ell_r, **excl_kw))
            ax.scatter([src[0]], [src[1]], s=30, color="#111111", edgecolor="white", linewidth=0.75, zorder=7)
            ax.text(
                src[0],
                src[1] + 0.13,
                lbl,
                color="#111111",
                fontsize=8.1,
                fontweight="bold",
                ha="center",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.80),
                zorder=8,
            )
    else:
        q_labels = [r"$Q_1$", r"$Q_2$", r"$Q_3$"]
        label_offsets = [(0.0, 0.13), (0.0, -0.15), (0.0, 0.13)]
        for q, lbl, (ox, oy) in zip(quarks_r, q_labels, label_offsets):
            ax.add_patch(Circle((q[0], q[1]), ell_r, **excl_kw))
            ax.scatter([q[0]], [q[1]], s=30, color="#111111", edgecolor="white", linewidth=0.75, zorder=7)
            va = "bottom" if oy > 0 else "top"
            ax.text(
                q[0] + ox,
                q[1] + oy,
                lbl,
                color="#111111",
                fontsize=8.0,
                fontweight="bold",
                ha="center",
                va=va,
                bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.80),
                zorder=8,
            )

    # Compact numeric readout badge in lower-right corner (vacuum region for all models)
    st = regime["stats"][model_key]
    v0 = st["origin_val"]
    ve = st["edge_mid_val"]
    vmax_val = st["global_max_val"]
    if model_key.startswith("Delta_"):
        badge_txt = f"$(0,0): {v0:.2f}$\nedge: ${ve:.2f}$"
    else:
        badge_txt = f"$(0,0): {v0:.2f}$\nmax: ${vmax_val:.2f}$"

    ax.text(
        0.97,
        0.035,
        badge_txt,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.6,
        color="white",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#101018", edgecolor="#888899", linewidth=0.55, alpha=0.86),
        zorder=9,
    )

    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.tick_params(direction="out", length=2.8)
    return im


def _add_shared_colorbar(fig: plt.Figure, im: Any, axes_grid: np.ndarray) -> None:
    cbar = fig.colorbar(
        im,
        ax=axes_grid.ravel().tolist(),
        fraction=0.022,
        pad=0.018,
        aspect=38,
        extend="max",
    )
    cbar.set_label(r"Internal Color Entanglement Entropy $\tilde{S}_{\mathrm{internal}}(\vec{x}_0)$", fontsize=11.0, labelpad=10)
    tick_vals = [0.0, LN3, TWO_LN3, THRESH_215, THREE_LN3]
    tick_labels = [
        r"$0$",
        r"$\ln 3$ (1.10)",
        r"$2\ln 3$ (2.20, QD bound)",
        r"$2.15\ln 3$ (2.36)",
        r"$3\ln 3$ (3.30, Y plateau)",
    ]
    cbar.ax.yaxis.set_major_locator(FixedLocator(tick_vals))
    cbar.ax.set_yticklabels(tick_labels, fontsize=8.6)
    cbar.ax.axhline(TWO_LN3, color="#56E0FF", linewidth=1.8, linestyle="-")
    cbar.ax.axhline(THREE_LN3, color="#111111", linewidth=1.3, linestyle="--")


def make_fig_tomo2d_comparison(data: Dict[str, Any]) -> Path:
    """Create 4x4 2D comparison figure across Physical, Hollowing-Onset, Deep-Hollow, and Rigid regimes."""
    _configure_mpl()
    cmap = matplotlib.colormaps["inferno"].copy()

    row_specs = [
        (
            "R2p5_ell1p10",
            r"Physical Baryon Scale" + "\n" + r"$R\sqrt{\sigma_0}=2.5$ ($\approx 1.12\,\mathrm{fm}$)" + "\n" + r"$\ell=1.10$ ($\ell/R=0.44$)",
            False,
        ),
        (
            "R4p0_ell1p15",
            r"$\Delta$-Hollowing Onset" + "\n" + r"$R\sqrt{\sigma_0}=4.0$ ($\approx 1.79\,\mathrm{fm}$)" + "\n" + r"$\ell=1.15$ ($\ell/R=0.288$)",
            False,
        ),
        (
            "R6p0_ell1p50",
            r"Asymptotic / Hollow-$\Delta$" + "\n" + r"$R\sqrt{\sigma_0}=6.0$ ($\approx 2.69\,\mathrm{fm}$)" + "\n" + r"$\ell=1.50$ ($\ell/R=0.25$)",
            False,
        ),
        (
            "rigid_R2p5_ell0p65",
            r"Rigid Classical Limit (T4)" + "\n" + r"$R\sqrt{\sigma_0}=2.5,\ \ell=0.65$" + "\n" + r"$\sigma_0=10^4,\ \xi_0=10^{-3}$",
            True,
        ),
    ]
    col_specs = [
        ("Y_prompt_4case", r"Model-Y ($\mathtt{prompt\_4case}$)"),
        ("QD", r"Model-QD (Quark–Diquark)"),
        ("Delta_fundamental", r"Model-$\Delta$ ($\mathtt{fundamental}$)"),
        ("Delta_half_weight", r"Model-$\Delta$ ($\mathtt{half\_weight}$)"),
    ]

    fig, axes = plt.subplots(4, 4, figsize=(16.2, 14.8), sharex=True, sharey=True)
    im_ref = None

    for r_idx, (reg_key, row_lbl, is_rigid) in enumerate(row_specs):
        regime = data["maps_2d"][reg_key]
        for c_idx, (mod_key, col_title) in enumerate(col_specs):
            ax = axes[r_idx, c_idx]
            im_ref = _plot_single_2d_panel(
                ax, regime, mod_key, cmap=cmap, vmin=0.0, vmax=3.50, is_rigid=is_rigid, show_2ln3_contour=True
            )
            if r_idx == 0:
                ax.set_title(col_title, pad=8)
            if c_idx == 0:
                ax.set_ylabel(row_lbl + "\n" + r"$y_0 / R$", fontsize=9.2)
            if r_idx == 3:
                ax.set_xlabel(r"$x_0 / R$", fontsize=10.0)

    fig.subplots_adjust(left=0.115, right=0.855, top=0.928, bottom=0.045, wspace=0.065, hspace=0.075)
    _add_shared_colorbar(fig, im_ref, axes)

    fig.suptitle(
        r"2D Spatial Entanglement Tomography $\tilde{S}_{\mathrm{internal}}(x_0, y_0)$: "
        r"Model-Y vs. Model-QD vs. Model-$\Delta$ ($P_{\exp}(\xi)$, $M_J=0.1355$, $\xi_0=0.185$)",
        y=0.974,
        fontsize=13.0,
    )
    fig.text(
        0.498,
        0.949,
        r"Cyan contour marks the exact Model-QD upper bound $2\ln 3 \approx 2.197$; "
        r"hatched gray disks mask static quark/diquark exclusion zones $|\vec{x}_0 - \vec{x}_{\mathrm{src}}| \leq \ell$.",
        ha="center",
        va="center",
        fontsize=9.3,
        color="#333333",
    )

    out_path = FIG_DIR / "fig_tomo2d_comparison.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)
    return out_path


def make_fig_tomo2d_probe_tradeoff(data: Dict[str, Any]) -> Path:
    """Create 2x4 probe-size tradeoff (R=2.5: ell=1.10 vs ell=0.65) and prompt_4case vs exact_donnelly."""
    _configure_mpl()
    cmap = matplotlib.colormaps["inferno"].copy()

    row_specs = [
        (
            "R2p5_ell1p10",
            r"Optimal Probe Window" + "\n" + r"$R\sqrt{\sigma_0}=2.5,\ \ell=1.10$" + "\n" + r"($\ell/R=0.44$)",
        ),
        (
            "R2p5_ell0p65",
            r"Smaller Probe Radius" + "\n" + r"$R\sqrt{\sigma_0}=2.5,\ \ell=0.65$" + "\n" + r"($\ell/R=0.26$)",
        ),
    ]
    col_specs = [
        ("Y_prompt_4case", r"Model-Y ($\mathtt{prompt\_4case}$)"),
        ("Y_exact_donnelly", r"Model-Y ($\mathtt{exact\_donnelly}$)"),
        ("QD", r"Model-QD (Quark–Diquark)"),
        ("Delta_fundamental", r"Model-$\Delta$ ($\mathtt{fundamental}$)"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(16.2, 8.2), sharex=True, sharey=True)
    im_ref = None
    for r_idx, (reg_key, row_lbl) in enumerate(row_specs):
        regime = data["maps_2d"][reg_key]
        for c_idx, (mod_key, col_title) in enumerate(col_specs):
            ax = axes[r_idx, c_idx]
            im_ref = _plot_single_2d_panel(
                ax, regime, mod_key, cmap=cmap, vmin=0.0, vmax=3.50, is_rigid=False, show_2ln3_contour=True
            )
            if r_idx == 0:
                ax.set_title(col_title, pad=8)
            if c_idx == 0:
                ax.set_ylabel(row_lbl + "\n" + r"$y_0 / R$", fontsize=9.4)
            if r_idx == 1:
                ax.set_xlabel(r"$x_0 / R$", fontsize=10.0)

    fig.subplots_adjust(left=0.115, right=0.855, top=0.885, bottom=0.075, wspace=0.065, hspace=0.09)
    _add_shared_colorbar(fig, im_ref, axes)

    fig.suptitle(
        r"Probe-Size Resolution Tradeoff at Physical Baryon Scale ($R\sqrt{\sigma_0}=2.5$) "
        r"& Multi-Arm Crossing Convention Comparison",
        y=0.958,
        fontsize=12.6,
    )
    fig.text(
        0.498,
        0.920,
        r"Larger $\ell=1.10$ captures the fluctuating Y-junction well above $2\ln 3$ ($\mathtt{exact\_donnelly}$ adds Regime-C multi-arm weight); "
        r"smaller $\ell=0.65$ suppresses soft Model-$\Delta$ edge overlap.",
        ha="center",
        va="center",
        fontsize=9.1,
        color="#333333",
    )

    out_path = FIG_DIR / "fig_tomo2d_probe_tradeoff.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)
    return out_path


def make_fig_tomo1d_profiles(data: Dict[str, Any]) -> Path:
    """Create 2x2 high-precision 1D x-axis (y_0=0) tomography profile figure with +-1 sigma_num bands."""
    _configure_mpl()

    panel_specs = [
        (
            "R2p5_ell1p10",
            r"(a) Physical Baryon Scale, Optimal Probe: $R\sqrt{\sigma_0}=2.5$ ($\approx 1.12\,\mathrm{fm}$), $\ell=1.10$ ($\ell/R=0.44$)",
        ),
        (
            "R2p5_ell0p65",
            r"(b) Physical Baryon Scale, Small Probe: $R\sqrt{\sigma_0}=2.5$ ($\approx 1.12\,\mathrm{fm}$), $\ell=0.65$ ($\ell/R=0.26$)",
        ),
        (
            "R4p0_ell1p15",
            r"(c) $\Delta$-Hollowing Onset: $R\sqrt{\sigma_0}=4.0$ ($\approx 1.79\,\mathrm{fm}$), $\ell=1.15$ ($\ell/R=0.288$)",
        ),
        (
            "R6p0_ell1p50",
            r"(d) Deep Asymptotic / Hollowed-$\Delta$: $R\sqrt{\sigma_0}=6.0$ ($\approx 2.69\,\mathrm{fm}$), $\ell=1.50$ ($\ell/R=0.25$)",
        ),
    ]

    curve_styles = [
        ("Y_prompt_4case", r"Model-Y ($\mathtt{prompt\_4case}$)", "#C02942", "-", 2.4, 5),
        ("Y_exact_donnelly", r"Model-Y ($\mathtt{exact\_donnelly}$)", "#7B2CBF", "--", 2.0, 4),
        ("QD", r"Model-QD (Quark–Diquark)", "#0072B2", "-", 2.2, 4),
        ("Delta_fundamental", r"Model-$\Delta$ ($\mathtt{fundamental}$)", "#009E73", "-.", 2.1, 3),
        ("Delta_half_weight", r"Model-$\Delta$ ($\mathtt{half\_weight}$)", "#5E8C31", ":", 2.0, 3),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.6), sharex=True, sharey=True)
    axes_flat = axes.ravel()

    handles_legend = []
    labels_legend = []

    for p_idx, (reg_key, title) in enumerate(panel_specs):
        ax = axes_flat[p_idx]
        prof_data = data["profiles_1d"][reg_key]
        R = float(prof_data["params"]["R"])
        ell = float(prof_data["params"]["ell"])
        ell_r = ell / R
        xs_r = np.asarray(prof_data["x_vals"], dtype=np.float64) / R

        # Subtle Y-junction excess shading above 2 ln 3
        ax.axhspan(TWO_LN3, 3.95, color="#FFF0F3", alpha=0.52, zorder=0)

        # Quark Q_1 exclusion zone [1 - ell/R, 1 + ell/R]
        q1_lo = max(-1.25, 1.0 - ell_r)
        q1_hi = min(1.25, 1.0 + ell_r)
        ax.axvspan(q1_lo, q1_hi, facecolor="#DDE2E8", alpha=0.72, hatch="///", edgecolor="#8A94A6", linewidth=0.5, zorder=1)
        ax.text(
            min(1.0, 0.5 * (q1_lo + q1_hi)),
            3.78,
            r"$Q_1$ excl.",
            ha="center",
            va="top",
            fontsize=8.1,
            color="#444C5C",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.84),
            zorder=7,
        )

        # Model-QD diquark exclusion bar along bottom axis
        dq_lo = max(-1.25, -0.5 - ell_r)
        dq_hi = min(1.25, -0.5 + ell_r)
        ax.plot([dq_lo, dq_hi], [0.07, 0.07], color="#0072B2", linewidth=3.4, alpha=0.48, solid_capstyle="butt", zorder=2)
        ax.text(
            0.5 * (dq_lo + dq_hi),
            0.13,
            r"QD diquark $D$ excl.",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#005587",
            fontweight="bold",
            alpha=0.92,
            zorder=6,
        )

        # Vertical landmark lines
        ax.axvline(-0.5, color="#666666", linestyle=":", linewidth=0.9, alpha=0.65, zorder=1)
        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=0.95, alpha=0.70, zorder=1)
        ax.axvline(1.0, color="#555555", linestyle=":", linewidth=0.9, alpha=0.65, zorder=1)

        # Horizontal topological reference lines
        ax.axhline(TWO_LN3, color="#333333", linestyle="--", linewidth=1.25, alpha=0.85, zorder=2)
        ax.axhline(THRESH_215, color="#D97706", linestyle=(0, (4, 2, 1, 2)), linewidth=1.15, alpha=0.90, zorder=2)
        ax.axhline(THREE_LN3, color="#555555", linestyle=":", linewidth=1.25, alpha=0.85, zorder=2)

        ax.text(-1.22, TWO_LN3 - 0.055, r"$2\ln 3$", fontsize=8.3, color="#222222", va="top", ha="left", fontweight="bold")
        ax.text(-1.22, THRESH_215 + 0.04, r"$2.15\ln 3$", fontsize=8.1, color="#B45309", va="bottom", ha="left", fontweight="bold")
        ax.text(-1.22, THREE_LN3 + 0.045, r"$3\ln 3$", fontsize=8.3, color="#444444", va="bottom", ha="left", fontweight="bold")

        # Plot curves and +-1 sigma_num shaded bands
        for key, lbl, col, ls, lw, zo in curve_styles:
            mean = _to_arr_1d(prof_data["profiles"][key]["mean"])
            err = _to_arr_1d(prof_data["profiles"][key]["stderr"])
            (line,) = ax.plot(xs_r, mean, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=zo)
            valid = ~np.isnan(mean)
            idx_v = np.nonzero(valid)[0]
            if idx_v.size > 0:
                splits = np.where(np.diff(idx_v) > 1)[0] + 1
                for seg in np.split(idx_v, splits):
                    ax.fill_between(
                        xs_r[seg],
                        mean[seg] - err[seg],
                        mean[seg] + err[seg],
                        color=col,
                        alpha=0.22,
                        linewidth=0.0,
                        zorder=zo - 1,
                    )
            if p_idx == 0:
                handles_legend.append(line)
                labels_legend.append(lbl)

        # Callout annotations tailored to each regime (strictly in open whitespace)
        lm = prof_data["landmarks"]
        yp0 = lm["Y_prompt_4case"]["origin_x0"]["mean"]
        yp0_e = lm["Y_prompt_4case"]["origin_x0"]["stderr"]
        ye0 = lm["Y_exact_donnelly"]["origin_x0"]["mean"]
        df0 = lm["Delta_fundamental"]["origin_x0"]["mean"]
        dfe = lm["Delta_fundamental"]["edge_mid_x_mR2"]["mean"]
        qd0 = lm["QD"]["origin_x0"]["mean"]

        if reg_key == "R2p5_ell1p10":
            ax.annotate(
                f"Y(0) = ${yp0:.3f}\\pm{yp0_e:.3f}$\n($+{(yp0 - TWO_LN3):.3f}$ above $2\\ln 3$)",
                xy=(0.0, yp0),
                xytext=(-0.82, 2.82),
                fontsize=8.1,
                color="#9E1B32",
                fontweight="bold",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#C02942", linewidth=0.8, alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#C02942", lw=1.1, connectionstyle="arc3,rad=-0.12"),
                zorder=8,
            )
            ax.annotate(
                f"Soft $\\Delta_{{\\mathrm{{fund}}}}$ pileup: ${df0:.2f}$",
                xy=(0.0, df0),
                xytext=(-0.72, 3.68),
                fontsize=7.9,
                color="#007253",
                fontweight="bold",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#009E73", linewidth=0.75, alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.0),
                zorder=8,
            )
            ax.annotate(
                f"QD(0) = ${qd0:.3f}$",
                xy=(0.0, qd0),
                xytext=(0.24, 1.38),
                fontsize=7.9,
                color="#005587",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#0072B2", linewidth=0.75, alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.0),
                zorder=8,
            )
        elif reg_key == "R2p5_ell0p65":
            ax.annotate(
                f"Small $\\ell$ suppresses Y:\nY(0) = ${yp0:.3f}$ (exact ${ye0:.3f}$)",
                xy=(0.0, yp0),
                xytext=(-0.72, 2.90),
                fontsize=8.1,
                color="#9E1B32",
                fontweight="bold",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#C02942", linewidth=0.8, alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#C02942", lw=1.05, connectionstyle="arc3,rad=-0.12"),
                zorder=8,
            )
            ax.annotate(
                f"$\\Delta_{{\\mathrm{{fund}}}}(0)={df0:.2f}$ vs. edge ${dfe:.2f}$",
                xy=(0.0, df0),
                xytext=(0.24, 0.45),
                fontsize=7.9,
                color="#007253",
                fontweight="bold",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#009E73", linewidth=0.75, alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.0, connectionstyle="arc3,rad=0.14"),
                zorder=8,
            )
        elif reg_key == "R4p0_ell1p15":
            ax.annotate(
                f"Y(0) = ${yp0:.3f}\\pm{yp0_e:.3f}$\n(exact ${ye0:.3f}$)",
                xy=(0.0, yp0),
                xytext=(-0.74, 2.95),
                fontsize=8.1,
                color="#9E1B32",
                fontweight="bold",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#C02942", linewidth=0.8, alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#C02942", lw=1.05, connectionstyle="arc3,rad=-0.12"),
                zorder=8,
            )
            ax.annotate(
                f"$\\Delta$ hollowing onset:\ncenter ${df0:.2f} \\approx$ edge ${dfe:.2f}$",
                xy=(0.0, df0),
                xytext=(0.20, 0.68),
                fontsize=8.0,
                color="#007253",
                fontweight="bold",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#009E73", linewidth=0.8, alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.0),
                zorder=8,
            )
        elif reg_key == "R6p0_ell1p50":
            ax.annotate(
                f"Brilliant Y peak: ${yp0:.3f}\\pm{yp0_e:.3f}$\n(exact Donnelly: ${ye0:.3f}$)",
                xy=(0.0, yp0),
                xytext=(-0.66, 3.55),
                fontsize=8.1,
                color="#9E1B32",
                fontweight="bold",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#C02942", linewidth=0.8, alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#C02942", lw=1.1, connectionstyle="arc3,rad=-0.10"),
                zorder=8,
            )
            ax.annotate(
                f"Deep $\\Delta$ cavity: ${df0:.2f}$\n(edge peak: ${dfe:.2f}$, $-{(1 - df0/dfe)*100:.0f}\\%$)",
                xy=(0.0, df0),
                xytext=(0.34, 0.36),
                fontsize=8.0,
                color="#007253",
                fontweight="bold",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#009E73", linewidth=0.8, alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.05, connectionstyle="arc3,rad=0.10"),
                zorder=8,
            )

        ax.set_title(title, pad=8, fontsize=10.3)
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(0.0, 3.95)
        ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax.set_xticklabels([r"$-1.0$", r"$-0.5$" + "\n" + r"($Q_2Q_3/D$)", r"$0$" + "\n" + r"($x_J^*$)", r"$+0.5$", r"$+1.0$" + "\n" + r"($Q_1$)"])
        ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.55)
        if p_idx >= 2:
            ax.set_xlabel(r"Axial Probe Center $x_0 / R$  ($y_0 = 0$)", fontsize=10.2)
        if p_idx % 2 == 0:
            ax.set_ylabel(r"Internal Color Entanglement Entropy $\tilde{S}_{\mathrm{internal}}(x_0, 0)$", fontsize=10.4)

    fig.legend(
        handles_legend,
        labels_legend,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.935),
        ncol=5,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        columnspacing=1.25,
        handlelength=2.4,
        fontsize=9.2,
    )

    fig.suptitle(
        r"1D Axial Entanglement Tomography Cuts along $y_0 = 0$ "
        r"(RQMC $N=32{,}768$, $P_{\exp}(\xi)$, $M_J=0.1355$, $\xi_0=0.185$; shaded bands $\pm 1\sigma_{\mathrm{num}}$)",
        y=0.978,
        fontsize=12.6,
    )

    fig.subplots_adjust(left=0.06, right=0.985, top=0.862, bottom=0.095, wspace=0.065, hspace=0.18)

    out_path = FIG_DIR / "fig_tomo1d_profiles.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)
    return out_path


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing tomography data file: {DATA_PATH}. Run run_tomo2d.py first.")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    make_fig_tomo2d_comparison(data)
    make_fig_tomo1d_profiles(data)
    make_fig_tomo2d_probe_tradeoff(data)


if __name__ == "__main__":
    main()
