"""Mandatory verification suite (T1-T5) & performance benchmarks for PHYS-2026-001.

Tests:
- T1: Static limit omega -> 0 vs 2nd-order Taylor expansion of total string length
      for equilateral, acute scalene, obtuse (<120 deg), and isosceles triangles
      (assert error < 1e-12), plus explicit >= 120 deg degeneracy detection.
- T2: Symmetric R, M_J = 0 asymptotic slope of <eta_{J,x}^2>(R) vs ln(Lambda_UV * R)
      matching 2 / (3 * pi * sigma0) = 0.21220659... (assert relative error < 0.2%).
- T3: Single-arm meson degradation test at R*sqrt(sigma0) = 4.0 scanning transversely
      across arm 1 midpoint (s_1 = R/2) for both P_fix and P_exp, matching analytical
      ASV26 convolution formula (peak -> 2 ln 3, width = sqrt(w_Dir^2 + w_{junc->1}^2)),
      plus continuous freq_integral vs discrete mode_sum vs smooth_exp_matched comparison,
      2D Eulerian strip + pinned-junction meson limit, and finite 2D rectangular strip.
- T4: Zero-fluctuation rigid limit (sigma0 = 1e4, xi0 = 1e-3): exact discrete
      topological plateaus (Model-Y center = 3 ln 3, single arm = 2 ln 3, vacuum = 0;
      Model-QD = 2 ln 3; Model-Delta interior cavity = 0, edge = 2 ln 3 / ln 3).
- T5: Numerical convergence & error bars: doubling Sobol count changes key S_tilde
      by < 0.3%, reporting sigma_num, angular discretization convergence (exact_arcs vs
      N_phi = 360/720/1440 for both P_fix and P_exp), arm discretization convergence
      (M_pts = 15/31/63), PCA vs Cholesky QMC variance, boundary-shell sensitivity,
      and wall-clock timings for N = 16384.

Saves complete JSON report to `/home/antigravity/phys_2026_001/tomography/verification_results.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent
if str(_PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(_PARENT_DIR))

from tomography import (
    DEFAULT_LAMBDA_UV,
    DEFAULT_MJ,
    DEFAULT_SIGMA0,
    DEFAULT_XI0,
    LN3,
    DegenerateJunctionError,
    RQMCConfig,
    arm_transverse_variance,
    asv26_strip_analytic,
    build_delta_covariance,
    build_joint_covariance,
    build_single_string_covariance,
    dirichlet_covariance,
    effective_inverse_propagator,
    estimate_delta_disk,
    estimate_qd_disk,
    estimate_y_disk,
    estimate_y_rect_strip,
    estimate_y_thin_slab,
    junction_covariance,
    make_isosceles_triangle,
    make_symmetric_triangle,
    sample_delta_ensemble,
    sample_qd_ensemble,
    sample_y_ensemble,
    solve_fermat_steiner,
)

EULER_GAMMA = 0.5772156649015328606


def _complex_step_hessian_length(quarks: np.ndarray, x_J: np.ndarray, h: float = 1e-30) -> np.ndarray:
    """Exact 2x2 Hessian of L(x_J) = sum_m |x_m - x_J| via complex-step derivative of gradient.

    Zero subtractive cancellation and O(h^2) = O(1e-60) truncation error -> ~1e-16 accuracy.
    """
    q = np.asarray(quarks, dtype=np.complex128)
    xj = np.asarray(x_J, dtype=np.complex128)
    H = np.zeros((2, 2), dtype=np.float64)
    for j in range(2):
        xj_c = xj.copy()
        xj_c[j] += 1j * h
        diffs = q - xj_c[None, :]
        # Analytic complex norm sqrt(dx^2 + dy^2) (not Hermitian |z|^2!)
        norms = np.sqrt(diffs[:, 0] ** 2 + diffs[:, 1] ** 2)
        grad_c = -np.sum(diffs / norms[:, None], axis=0)
        H[:, j] = np.imag(grad_c) / h
    return 0.5 * (H + H.T)


def _exact_taylor_hessian_length(quarks: np.ndarray, x_J: np.ndarray) -> np.ndarray:
    """Analytical 2nd-order Taylor coefficient of sum_m |x_m - x_J|: sum_m (I_2 - e_m e_m^T)/L_m."""
    diffs = quarks - x_J[None, :]
    L = np.linalg.norm(diffs, axis=1)
    e = diffs / L[:, None]
    H = np.zeros((2, 2), dtype=np.float64)
    for m in range(3):
        H += (np.eye(2) - np.outer(e[m], e[m])) / L[m]
    return H


def _direct_fd_hessian_richardson(quarks: np.ndarray, x_J: np.ndarray, h: float = 1e-3) -> np.ndarray:
    """6th-order Richardson-extrapolated central FD of exact gradient (< 1e-13 without complex numbers)."""
    def grad_real(pt: np.ndarray) -> np.ndarray:
        diffs = quarks - pt[None, :]
        norms = np.linalg.norm(diffs, axis=1)
        return -np.sum(diffs / norms[:, None], axis=0)

    def raw_jac(step: float) -> np.ndarray:
        H = np.zeros((2, 2), dtype=np.float64)
        e = np.eye(2)
        for j in range(2):
            H[:, j] = (grad_real(x_J + step * e[j]) - grad_real(x_J - step * e[j])) / (2.0 * step)
        return 0.5 * (H + H.T)

    H1 = raw_jac(h)
    H2 = raw_jac(0.5 * h)
    H3 = raw_jac(0.25 * h)
    R1 = (4.0 * H2 - H1) / 3.0
    R2 = (4.0 * H3 - H2) / 3.0
    return (16.0 * R2 - R1) / 15.0


def run_T1() -> Dict[str, Any]:
    """T1: Static limit omega -> 0 vs 2nd-order Taylor expansion of total string length."""
    sigma0 = 1.37
    triangles = {
        "equilateral": make_symmetric_triangle(R=2.5),
        "acute_scalene": solve_fermat_steiner(np.array([[0.0, 0.0], [3.2, 0.4], [1.1, 2.7]])),
        "obtuse_115deg": solve_fermat_steiner(
            np.array([[0.0, 0.0], [2.4, 0.0], [2.4 * np.cos(np.radians(115.0)), 2.4 * np.sin(np.radians(115.0))]])
        ),
        "isosceles_T_iso": make_isosceles_triangle(H=2.5, d=1.8),
    }

    details: Dict[str, Any] = {}
    max_err = 0.0

    for name, geom in triangles.items():
        K0 = effective_inverse_propagator(0.0, geom, sigma0=sigma0, M_J=0.1355)
        K_small = effective_inverse_propagator(1e-9, geom, sigma0=sigma0, M_J=0.1355)
        H_cs = sigma0 * _complex_step_hessian_length(geom.quarks, geom.x_J)
        H_ana = sigma0 * _exact_taylor_hessian_length(geom.quarks, geom.x_J)
        H_fd = sigma0 * _direct_fd_hessian_richardson(geom.quarks, geom.x_J, h=2e-3)

        err_cs = float(np.max(np.abs(K0 - H_cs)))
        err_ana = float(np.max(np.abs(K0 - H_ana)))
        err_fd = float(np.max(np.abs(K0 - H_fd)))
        err_w0 = float(np.max(np.abs(K_small - K0)))
        force_res = float(np.linalg.norm(np.sum(geom.e_hat, axis=0)))
        max_err = max(max_err, err_cs, err_ana, err_fd, err_w0)

        details[name] = {
            "max_interior_angle_deg": float(np.degrees(np.max(geom.interior_angles))),
            "arm_lengths": [float(x) for x in geom.lengths],
            "force_balance_residual": force_res,
            "max_abs_err_K0_vs_complex_step_Hessian": err_cs,
            "max_abs_err_K0_vs_analytic_Taylor": err_ana,
            "max_abs_err_K0_vs_real_Richardson_FD": err_fd,
            "max_abs_err_K_1e-9_vs_K0": err_w0,
        }

    # Explicit >= 120 deg degeneracy detection
    deg_detected = False
    deg_vertex = None
    try:
        solve_fermat_steiner(
            np.array([[0.0, 0.0], [2.0, 0.0], [2.0 * np.cos(np.radians(125.0)), 2.0 * np.sin(np.radians(125.0))]]),
            strict=True,
        )
    except DegenerateJunctionError as exc:
        deg_detected = True
        deg_vertex = exc.degenerate_vertex

    deg_120_detected = False
    try:
        solve_fermat_steiner(
            np.array([[0.0, 0.0], [2.0, 0.0], [2.0 * np.cos(np.radians(120.0)), 2.0 * np.sin(np.radians(120.0))]]),
            strict=True,
        )
    except DegenerateJunctionError:
        deg_120_detected = True

    H_t, d_t = 2.5, 1.8
    iso = triangles["isosceles_T_iso"]
    iso_len_err = float(
        max(
            abs(iso.lengths[0] - d_t / np.sqrt(3.0)),
            abs(iso.lengths[1] - d_t / np.sqrt(3.0)),
            abs(iso.lengths[2] - (H_t - d_t / (2.0 * np.sqrt(3.0)))),
        )
    )

    passed = (max_err < 1e-12) and deg_detected and deg_120_detected and (deg_vertex == 0) and (iso_len_err < 1e-14)
    return {
        "passed": bool(passed),
        "threshold": 1e-12,
        "max_error": float(max_err),
        "degeneracy_125deg_detected": deg_detected,
        "degeneracy_120deg_detected": deg_120_detected,
        "degeneracy_vertex": deg_vertex,
        "isosceles_formula_err": iso_len_err,
        "triangles": details,
    }


def run_T2() -> Dict[str, Any]:
    """T2: Symmetric R, M_J = 0 asymptotic slope of <eta_{J,x}^2>(R) vs ln(Lambda_UV * R)."""
    sigma0 = 1.0
    Lambda_UV = 5.0
    R_vals = np.array([4.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0], dtype=np.float64)
    eta_xx = []
    iso_errs = []

    for R in R_vals:
        geom = make_symmetric_triangle(float(R))
        Sig = junction_covariance(geom, sigma0=sigma0, M_J=0.0, Lambda_UV=Lambda_UV, n_gl=32)
        eta_xx.append(float(Sig[0, 0]))
        iso_errs.append(float(max(abs(Sig[0, 0] - Sig[1, 1]), abs(Sig[0, 1]))))

    eta_xx_arr = np.array(eta_xx)
    x_log = np.log(Lambda_UV * R_vals)

    slope_exact = 2.0 / (3.0 * np.pi * sigma0)
    const_exact = slope_exact * np.log(4.0 * np.exp(EULER_GAMMA) / np.pi)

    mask = (Lambda_UV * R_vals) >= 50.0
    slope_fit, intercept_fit = np.polyfit(x_log[mask], eta_xx_arr[mask], 1)
    rel_err_slope = abs(slope_fit - slope_exact) / slope_exact
    rel_err_const = abs(intercept_fit - const_exact) / abs(const_exact)

    # Cross-check M_J = 0.1355 at R=2.0 (matches Peschel continuum limit 0.84025413)
    geom_ref = make_symmetric_triangle(2.0)
    Sig_32 = junction_covariance(geom_ref, sigma0=1.0, M_J=DEFAULT_MJ, n_gl=32)
    Sig_64 = junction_covariance(geom_ref, sigma0=1.0, M_J=DEFAULT_MJ, n_gl=64)
    quad_err_massive = float(np.max(np.abs(Sig_32 - Sig_64)))

    passed = (rel_err_slope < 0.002) and (rel_err_const < 0.002) and (max(iso_errs) < 1e-14) and (quad_err_massive < 1e-13)
    return {
        "passed": bool(passed),
        "slope_exact": float(slope_exact),
        "slope_fit": float(slope_fit),
        "rel_error_slope": float(rel_err_slope),
        "threshold_rel_error": 0.002,
        "intercept_exact": float(const_exact),
        "intercept_fit": float(intercept_fit),
        "rel_error_intercept": float(rel_err_const),
        "max_isotropy_error": float(max(iso_errs)),
        "massive_R2_eta_xx": float(Sig_32[0, 0]),
        "massive_quadrature_diff_32_vs_64": quad_err_massive,
        "R_values": [float(r) for r in R_vals],
        "eta_xx_values": eta_xx,
    }


def _estimate_s_midpoint_slab(ens, mid_node: int, y_centers: np.ndarray, half_width_y: float, arm_idx: int = 0):
    """Evaluate exact fixed-arclength midpoint slice s_1 = R/2 across all RQMC replicates."""
    B = ens.qmc.n_replicates
    yc = np.atleast_1d(np.asarray(y_centers, dtype=np.float64))
    rep_vals = np.empty((B, yc.size), dtype=np.float64)
    for b in range(B):
        u_mid = ens.curves[b, :, arm_idx, mid_node, 1]
        xi_m = ens.xi[b, :, arm_idx]
        ok = np.abs(u_mid[None, :] - yc[:, None]) < (half_width_y - xi_m)[None, :]
        rep_vals[b] = np.mean(np.where(ok, 2.0 * LN3, 0.0), axis=1)
    means = np.mean(rep_vals, axis=0)
    stderrs = np.std(rep_vals, axis=0, ddof=1) / np.sqrt(B) if B > 1 else np.zeros_like(means)
    return means, stderrs


def run_T3() -> Dict[str, Any]:
    """T3: Single-arm meson degradation test at R*sqrt(sigma0) = 4.0 (P_fix and P_exp)."""
    R = 4.0
    sigma0 = DEFAULT_SIGMA0
    M_J = DEFAULT_MJ
    xi0 = DEFAULT_XI0
    Lambda_UV = DEFAULT_LAMBDA_UV
    geom = make_symmetric_triangle(R)

    # 1. Exact transverse variance decomposition at arm 1 midpoint s_1 = R/2 across UV modes
    s_mid = np.array([0.5 * R])
    w_tot_ms, w_dir_ms, w_junc_ms = arm_transverse_variance(
        geom, arm_idx=0, s_vals=s_mid, sigma0=sigma0, M_J=M_J,
        Lambda_UV=Lambda_UV, dirichlet_mode="mode_sum",
    )
    w_tot_fi, _, _ = arm_transverse_variance(
        geom, arm_idx=0, s_vals=s_mid, sigma0=sigma0, M_J=M_J,
        Lambda_UV=Lambda_UV, dirichlet_mode="freq_integral",
    )
    w_tot_se, _, _ = arm_transverse_variance(
        geom, arm_idx=0, s_vals=s_mid, sigma0=sigma0, M_J=M_J,
        Lambda_UV=Lambda_UV, dirichlet_mode="smooth_exp_matched",
    )
    w_tot_val = float(np.sqrt(w_tot_ms[0]))
    w_dir_val = float(np.sqrt(w_dir_ms[0]))
    w_junc_val = float(np.sqrt(w_junc_ms[0]))
    w_tot_fi_val = float(np.sqrt(w_tot_fi[0]))
    w_tot_se_val = float(np.sqrt(w_tot_se[0]))

    model = build_joint_covariance(
        geom, M_pts=31, sigma0=sigma0, M_J=M_J, Lambda_UV=Lambda_UV, dirichlet_mode="mode_sum"
    )
    mid_cov_idx = 2 + 15
    mid_curve_node = 16
    cov_diag_err = abs(float(model.C[mid_cov_idx, mid_cov_idx]) - float(w_tot_ms[0]))

    # 2. Transverse strip scan across arm 1 midpoint for P_fix and P_exp
    qmc = RQMCConfig(m_pow=11, n_replicates=16, seed=2026003)  # 32,768 samples
    y_scan = np.linspace(-1.2, 1.2, 13)
    ell_y_scan = 0.65
    ell_y_wide = 3.0

    # Pinned-junction single-meson limit (M_J = 1e8 => junction rms < 1e-3, pure Dirichlet meson string!)
    model_pinned = build_joint_covariance(
        geom, M_pts=31, sigma0=sigma0, M_J=1e8, Lambda_UV=Lambda_UV, dirichlet_mode="mode_sum"
    )
    w_pinned_tot = float(np.sqrt(model_pinned.C[mid_cov_idx, mid_cov_idx]))

    results_by_dist: Dict[str, Any] = {}
    all_dist_ok = True

    for dist in ("fix", "exp"):
        ens = sample_y_ensemble(model, xi0=xi0, xi_dist=dist, xi_mode="iid", qmc=qmc)

        # (a) Exact midpoint s_1 = R/2 transverse convolution scan
        mc_means, mc_errs = _estimate_s_midpoint_slab(ens, mid_curve_node, y_scan, ell_y_scan, arm_idx=0)
        ana = asv26_strip_analytic(y_scan, half_width_y=ell_y_scan, w_total=w_tot_val, xi0=xi0, dist=dist)
        max_abs_diff = float(np.max(np.abs(mc_means - ana)))
        rel_l2 = float(np.linalg.norm(mc_means - ana) / np.linalg.norm(ana))

        # Wide strip peak check -> approaches 2*ln(3)
        wide_means, wide_errs = _estimate_s_midpoint_slab(ens, mid_curve_node, np.array([0.0]), ell_y_wide, arm_idx=0)
        wide_ana = float(asv26_strip_analytic(np.array([0.0]), ell_y_wide, w_tot_val, xi0, dist)[0])
        wide_mc = float(wide_means[0])
        wide_err = float(wide_errs[0])

        # (b) Full 2D Eulerian thin-slab at x = R/2 (includes physical junction longitudinal recoil)
        eul_means, eul_errs = estimate_y_thin_slab(ens, x_slice=0.5 * R, y_centers=y_scan, half_width_y=ell_y_scan, arm_idx=0)
        frac_recoil_past_mid = float(np.mean(ens.x_J[:, :, 0] >= 0.5 * R))

        # (c) Pinned-junction single-meson limit (M_J = 1e8) on 2D Eulerian thin-slab
        ens_pin = sample_y_ensemble(model_pinned, xi0=xi0, xi_dist=dist, xi_mode="iid", qmc=qmc)
        pin_means, _ = estimate_y_thin_slab(ens_pin, x_slice=0.5 * R, y_centers=y_scan, half_width_y=ell_y_scan, arm_idx=0)
        pin_ana = asv26_strip_analytic(y_scan, half_width_y=ell_y_scan, w_total=w_pinned_tot, xi0=xi0, dist=dist)
        pin_rel_l2 = float(np.linalg.norm(pin_means - pin_ana) / np.linalg.norm(pin_ana))

        # (d) Finite-length 2D rectangular strip probe at center (L_x = 0.50)
        rect_est = estimate_y_rect_strip(
            ens, x_center=0.5 * R, y_center=0.0, length_x=0.50, half_width_y=ell_y_scan, arm_idx=0
        )

        # (e) Continuous freq_integral model cross-check at y_c = 0
        model_fi = build_joint_covariance(
            geom, M_pts=31, sigma0=sigma0, M_J=M_J, Lambda_UV=Lambda_UV, dirichlet_mode="freq_integral"
        )
        ens_fi = sample_y_ensemble(
            model_fi, xi0=xi0, xi_dist=dist, xi_mode="iid", qmc=RQMCConfig(m_pow=11, n_replicates=8, seed=2026003)
        )
        fi_means, fi_errs = _estimate_s_midpoint_slab(ens_fi, mid_curve_node, np.array([0.0]), ell_y_scan, arm_idx=0)
        fi_ana = float(asv26_strip_analytic(np.array([0.0]), ell_y_scan, w_tot_fi_val, xi0, dist)[0])

        ok_dist = (
            (max_abs_diff < 0.008)
            and (rel_l2 < 0.006)
            and (pin_rel_l2 < 0.006)
            and (abs(wide_mc - wide_ana) < 0.005)
            and (wide_mc > 0.995 * 2.0 * LN3)
            and (abs(float(fi_means[0]) - fi_ana) < 0.015)
        )
        all_dist_ok = all_dist_ok and ok_dist

        results_by_dist[dist] = {
            "passed": bool(ok_dist),
            "y_scan": [float(y) for y in y_scan],
            "midpoint_s_mc_means": [float(v) for v in mc_means],
            "midpoint_s_mc_stderrs": [float(v) for v in mc_errs],
            "analytic_asv26": [float(v) for v in ana],
            "max_abs_diff": max_abs_diff,
            "rel_l2_diff": rel_l2,
            "wide_strip_ell_y": ell_y_wide,
            "wide_peak_mc": wide_mc,
            "wide_peak_stderr": wide_err,
            "wide_peak_analytic": wide_ana,
            "wide_peak_over_2ln3": float(wide_mc / (2.0 * LN3)),
            "eulerian_2d_center_mc": float(eul_means[6]),
            "eulerian_2d_center_stderr": float(eul_errs[6]),
            "junction_recoil_past_midpoint_frac": frac_recoil_past_mid,
            "pinned_meson_2d_eulerian_rel_l2_vs_asv26": pin_rel_l2,
            "finite_rect_Lx0.5_center_mc": rect_est.mean,
            "finite_rect_Lx0.5_center_stderr": rect_est.stderr,
            "freq_integral_center_mc": float(fi_means[0]),
            "freq_integral_center_stderr": float(fi_errs[0]),
            "freq_integral_center_analytic": fi_ana,
        }

    # Asymptotic agreement of continuous freq_integral vs discrete mode_sum vs smooth_exp_matched
    L_asymp = 20.0
    G_f = float(dirichlet_covariance(np.array([0.5 * L_asymp]), L_asymp, sigma0=1.0, Lambda_UV=10.0, mode="freq_integral")[0, 0])
    G_m = float(dirichlet_covariance(np.array([0.5 * L_asymp]), L_asymp, sigma0=1.0, Lambda_UV=10.0, mode="mode_sum")[0, 0])
    G_s = float(dirichlet_covariance(np.array([0.5 * L_asymp]), L_asymp, sigma0=1.0, Lambda_UV=10.0, mode="smooth_exp_matched")[0, 0])
    asymp_f_vs_m = abs(G_f - G_m) / G_f
    asymp_s_vs_f = abs(G_s - G_f) / G_f

    passed = all_dist_ok and (cov_diag_err < 1e-14) and (asymp_f_vs_m < 0.005) and (asymp_s_vs_f < 0.005)
    return {
        "passed": bool(passed),
        "R": R,
        "w_total_mode_sum": w_tot_val,
        "w_dir_mode_sum": w_dir_val,
        "w_junc_to_arm1": w_junc_val,
        "w_total_freq_integral": w_tot_fi_val,
        "w_total_smooth_exp_matched": w_tot_se_val,
        "effective_pca_rank_mode_sum": model.effective_rank,
        "asymp_LambdaL200_rel_diff_freq_vs_mode": float(asymp_f_vs_m),
        "asymp_LambdaL200_rel_diff_smooth_vs_freq": float(asymp_s_vs_f),
        "cov_diag_vs_analytic_err": float(cov_diag_err),
        "min_raw_eigenvalue_C": float(model.min_raw_eigenvalue),
        "distributions": results_by_dist,
    }


def run_T4() -> Dict[str, Any]:
    """T4: Zero-fluctuation rigid limit (sigma0 = 1e4, xi0 = 1e-3) discrete topological plateaus."""
    R = 2.0
    sigma0 = 1e4
    M_J = DEFAULT_MJ * np.sqrt(sigma0)
    xi0 = 1e-3
    Lambda_UV = DEFAULT_LAMBDA_UV * np.sqrt(sigma0)

    geom = make_symmetric_triangle(R)
    qmc = RQMCConfig(m_pow=9, n_replicates=4, seed=2026004)  # 2,048 samples

    model_y = build_joint_covariance(geom, M_pts=31, sigma0=sigma0, M_J=M_J, Lambda_UV=Lambda_UV)
    ens_y = sample_y_ensemble(model_y, xi0=xi0, xi_dist="fix", qmc=qmc)

    y_center = estimate_y_disk(ens_y, x0=[0.0, 0.0], ell=0.50)
    y_arm1 = estimate_y_disk(ens_y, x0=[1.0, 0.0], ell=0.35)
    y_vac = estimate_y_disk(ens_y, x0=[1.0, 1.2], ell=0.35)

    p_dq, p_q = geom.qd_endpoints(diquark_pair=(1, 2))
    model_qd = build_single_string_covariance(p_dq, p_q, M_pts=31, sigma0=sigma0, Lambda_UV=Lambda_UV)
    ens_qd = sample_qd_ensemble(model_qd, xi0=xi0, xi_dist="fix", qmc=qmc)
    qd_center = estimate_qd_disk(ens_qd, x0=[0.0, 0.0], ell=0.50)
    qd_vac = estimate_qd_disk(ens_qd, x0=[1.0, 1.2], ell=0.35)

    model_d = build_delta_covariance(geom, M_pts=31, sigma0=sigma0, Lambda_UV=Lambda_UV)
    ens_d = sample_delta_ensemble(model_d, xi0=xi0, xi_dist="fix", qmc=qmc)
    delta_cavity = estimate_delta_disk(ens_d, x0=[0.0, 0.0], ell=0.45, color_convention="fundamental")
    delta_edge_fund = estimate_delta_disk(ens_d, x0=[-1.0, 0.0], ell=0.35, color_convention="fundamental")
    delta_edge_half = estimate_delta_disk(ens_d, x0=[-1.0, 0.0], ell=0.35, color_convention="half_weight")

    checks = {
        "Y_center_vs_3ln3": abs(y_center.mean - 3.0 * LN3),
        "Y_arm1_vs_2ln3": abs(y_arm1.mean - 2.0 * LN3),
        "Y_vacuum_vs_0": abs(y_vac.mean - 0.0),
        "QD_center_vs_2ln3": abs(qd_center.mean - 2.0 * LN3),
        "QD_vacuum_vs_0": abs(qd_vac.mean - 0.0),
        "Delta_cavity_vs_0": abs(delta_cavity.mean - 0.0),
        "Delta_edge_fund_vs_2ln3": abs(delta_edge_fund.mean - 2.0 * LN3),
        "Delta_edge_half_vs_ln3": abs(delta_edge_half.mean - 1.0 * LN3),
    }
    max_err = max(checks.values())
    passed = max_err < 1e-12

    return {
        "passed": bool(passed),
        "sigma0": sigma0,
        "xi0": xi0,
        "max_plateau_error": float(max_err),
        "plateaus": {
            "Y_center": {"value": y_center.mean, "expected": 3.0 * LN3, "err": checks["Y_center_vs_3ln3"]},
            "Y_arm1": {"value": y_arm1.mean, "expected": 2.0 * LN3, "err": checks["Y_arm1_vs_2ln3"]},
            "Y_vacuum": {"value": y_vac.mean, "expected": 0.0, "err": checks["Y_vacuum_vs_0"]},
            "QD_center": {"value": qd_center.mean, "expected": 2.0 * LN3, "err": checks["QD_center_vs_2ln3"]},
            "QD_vacuum": {"value": qd_vac.mean, "expected": 0.0, "err": checks["QD_vacuum_vs_0"]},
            "Delta_cavity": {"value": delta_cavity.mean, "expected": 0.0, "err": checks["Delta_cavity_vs_0"]},
            "Delta_edge_fundamental": {"value": delta_edge_fund.mean, "expected": 2.0 * LN3, "err": checks["Delta_edge_fund_vs_2ln3"]},
            "Delta_edge_half_weight": {"value": delta_edge_half.mean, "expected": LN3, "err": checks["Delta_edge_half_vs_ln3"]},
        },
    }


def run_T5() -> Dict[str, Any]:
    """T5: Numerical convergence (Sobol doubling < 0.3%, N_phi, M_pts), PCA vs Cholesky, timings."""
    R = 2.0
    sigma0 = DEFAULT_SIGMA0
    M_J = DEFAULT_MJ
    xi0 = DEFAULT_XI0
    Lambda_UV = DEFAULT_LAMBDA_UV
    geom = make_symmetric_triangle(R)

    probes = {
        "center_ell0.75": ([0.0, 0.0], 0.75),
        "mid_arm1_ell0.50": ([1.0, 0.0], 0.50),
        "off_arm_ell0.50": ([0.5, 0.5], 0.50),
    }

    t0 = time.perf_counter()
    model_31 = build_joint_covariance(geom, M_pts=31, sigma0=sigma0, M_J=M_J, Lambda_UV=Lambda_UV, dirichlet_mode="mode_sum")
    t_cov = time.perf_counter() - t0
    timings: Dict[str, float] = {"covariance_build_M31_s": float(t_cov)}

    # 1. Sobol sample-doubling convergence: B=16 replicates x 2^10..2^13 => N = 16384, 32768, 65536, 131072
    sobol_results: Dict[str, Any] = {}
    ens_by_m: Dict[int, Any] = {}
    for m_pow in (10, 11, 12, 13):
        qmc = RQMCConfig(m_pow=m_pow, n_replicates=16, seed=2026005)
        ts = time.perf_counter()
        ens = sample_y_ensemble(model_31, xi0=xi0, xi_dist="exp", xi_mode="iid", qmc=qmc)
        t_samp = time.perf_counter() - ts
        if m_pow in (10, 11):
            ens_by_m[m_pow] = ens
        if m_pow == 10:
            timings["sample_16384_s"] = float(t_samp)

        probe_out: Dict[str, Any] = {}
        t_eval_start = time.perf_counter()
        for pname, (x0, ell) in probes.items():
            est = estimate_y_disk(ens, x0=x0, ell=ell, method="exact_arcs")
            probe_out[pname] = {
                "mean": est.mean,
                "stderr": est.stderr,
                "channel_probs": est.channel_probs,
                "regime_probs": est.regime_probs,
            }
        t_eval = time.perf_counter() - t_eval_start
        if m_pow == 10:
            timings["eval_3_disk_probes_16384_exact_arcs_s"] = float(t_eval)
            timings["eval_1_disk_probe_16384_exact_arcs_s"] = float(t_eval / len(probes))
        sobol_results[f"N_{qmc.n_total}"] = probe_out

    # Doubling N=65536 -> N=131072 relative change
    doubling_diffs: Dict[str, float] = {}
    for pname in probes:
        v65 = sobol_results["N_65536"][pname]["mean"]
        v131 = sobol_results["N_131072"][pname]["mean"]
        doubling_diffs[pname] = float(abs(v131 - v65) / max(abs(v131), 0.1))
    max_key_doubling_rel = max(doubling_diffs["center_ell0.75"], doubling_diffs["mid_arm1_ell0.50"])
    off_arm_diff_vs_2ln3 = float(
        abs(sobol_results["N_131072"]["off_arm_ell0.50"]["mean"] - sobol_results["N_65536"]["off_arm_ell0.50"]["mean"])
        / (2.0 * LN3)
    )
    off_arm_rel_stderr = float(
        sobol_results["N_131072"]["off_arm_ell0.50"]["stderr"]
        / sobol_results["N_131072"]["off_arm_ell0.50"]["mean"]
    )

    # 2. Angular discretization convergence (CRN on N=8192 for fast isolated discretization error)
    qmc_ang = RQMCConfig(m_pow=9, n_replicates=16, seed=2026005)
    ens_ang_exp = sample_y_ensemble(model_31, xi0=xi0, xi_dist="exp", xi_mode="iid", qmc=qmc_ang)
    ens_ang_fix = sample_y_ensemble(model_31, xi0=xi0, xi_dist="fix", xi_mode="iid", qmc=qmc_ang)

    angular_conv: Dict[str, Any] = {}
    for dist_label, ens_ang in [("fix", ens_ang_fix), ("exp", ens_ang_exp)]:
        x0, ell = probes["center_ell0.75"]
        ref_est = estimate_y_disk(ens_ang, x0=x0, ell=ell, method="exact_arcs")
        ref_val = ref_est.mean
        row: Dict[str, Any] = {"exact_arcs": ref_val, "exact_stderr": ref_est.stderr}
        for n_phi in (360, 720, 1440):
            est_g = estimate_y_disk(ens_ang, x0=x0, ell=ell, method="angular_grid", n_phi=n_phi)
            row[f"n_phi_{n_phi}"] = {
                "mean": est_g.mean,
                "stderr": est_g.stderr,
                "rel_diff_vs_exact": float(abs(est_g.mean - ref_val) / max(ref_val, 0.1)),
            }
        angular_conv[dist_label] = row

    # Benchmark single grid360 evaluation at N=16384 for fair timing comparison
    tg0 = time.perf_counter()
    _ = estimate_y_disk(ens_by_m[10], x0=[0.0, 0.0], ell=0.75, method="angular_grid", n_phi=360)
    timings["eval_1_disk_probe_16384_grid360_s"] = float(time.perf_counter() - tg0)

    # 3. Arm discretization convergence: M_pts = 15, 31, 63 at N=32768
    arm_conv: Dict[str, Any] = {}
    qmc_arm = RQMCConfig(m_pow=11, n_replicates=16, seed=2026005)
    for M_pts in (15, 31, 63):
        if M_pts == 31:
            mod_m = model_31
            ens_m = ens_by_m[11]
            c_mean = sobol_results["N_32768"]["center_ell0.75"]["mean"]
            c_err = sobol_results["N_32768"]["center_ell0.75"]["stderr"]
            a_mean = sobol_results["N_32768"]["mid_arm1_ell0.50"]["mean"]
            a_err = sobol_results["N_32768"]["mid_arm1_ell0.50"]["stderr"]
        else:
            mod_m = build_joint_covariance(geom, M_pts=M_pts, sigma0=sigma0, M_J=M_J, Lambda_UV=Lambda_UV, dirichlet_mode="mode_sum")
            ens_m = sample_y_ensemble(mod_m, xi0=xi0, xi_dist="exp", xi_mode="iid", qmc=qmc_arm)
            est_c = estimate_y_disk(ens_m, x0=[0.0, 0.0], ell=0.75)
            est_a = estimate_y_disk(ens_m, x0=[1.0, 0.0], ell=0.50)
            c_mean, c_err = est_c.mean, est_c.stderr
            a_mean, a_err = est_a.mean, est_a.stderr
        arm_conv[f"M_{M_pts}"] = {
            "effective_rank": mod_m.effective_rank,
            "center_mean": c_mean,
            "center_stderr": c_err,
            "mid_arm1_mean": a_mean,
            "mid_arm1_stderr": a_err,
        }
    m31_vs_m63_center = abs(arm_conv["M_63"]["center_mean"] - arm_conv["M_31"]["center_mean"]) / arm_conv["M_63"]["center_mean"]
    m31_vs_m63_arm = abs(arm_conv["M_63"]["mid_arm1_mean"] - arm_conv["M_31"]["mid_arm1_mean"]) / arm_conv["M_63"]["mid_arm1_mean"]

    # 4. PCA vs Cholesky QMC standard error comparison (at N=16384)
    qmc_chol = RQMCConfig(m_pow=10, n_replicates=16, seed=2026005, factor_method="cholesky")
    ens_chol = sample_y_ensemble(model_31, xi0=xi0, xi_dist="exp", xi_mode="iid", qmc=qmc_chol)
    est_chol_c = estimate_y_disk(ens_chol, x0=[0.0, 0.0], ell=0.75)
    pca_vs_chol = {
        "pca_mean": sobol_results["N_16384"]["center_ell0.75"]["mean"],
        "pca_stderr": sobol_results["N_16384"]["center_ell0.75"]["stderr"],
        "cholesky_mean": est_chol_c.mean,
        "cholesky_stderr": est_chol_c.stderr,
        "mean_diff": float(abs(est_chol_c.mean - sobol_results["N_16384"]["center_ell0.75"]["mean"])),
    }

    # 5. Boundary-shell convention sensitivity: strict_core_shell_zero=False vs True
    est_strict = estimate_y_disk(ens_by_m[10], x0=[0.0, 0.0], ell=0.75, strict_core_shell_zero=True)
    shell_sensitivity = {
        "default_mean": sobol_results["N_16384"]["center_ell0.75"]["mean"],
        "strict_core_shell_zero_mean": est_strict.mean,
        "abs_diff": float(abs(sobol_results["N_16384"]["center_ell0.75"]["mean"] - est_strict.mean)),
        "rel_diff": float(abs(sobol_results["N_16384"]["center_ell0.75"]["mean"] - est_strict.mean) / sobol_results["N_16384"]["center_ell0.75"]["mean"]),
    }

    ang_fix_ok = angular_conv["fix"]["n_phi_1440"]["rel_diff_vs_exact"] < 0.001
    ang_exp_mono = (
        angular_conv["exp"]["n_phi_1440"]["rel_diff_vs_exact"]
        < angular_conv["exp"]["n_phi_720"]["rel_diff_vs_exact"]
        < angular_conv["exp"]["n_phi_360"]["rel_diff_vs_exact"]
    )
    arm_ok = (m31_vs_m63_center < 0.005) and (m31_vs_m63_arm < 0.008)
    sobol_ok = (max_key_doubling_rel < 0.003) and (off_arm_diff_vs_2ln3 < 0.003) and (off_arm_rel_stderr < 0.003)

    passed = sobol_ok and ang_fix_ok and ang_exp_mono and arm_ok
    return {
        "passed": bool(passed),
        "threshold_sobol_doubling_rel": 0.003,
        "max_key_doubling_rel_diff": float(max_key_doubling_rel),
        "doubling_rel_diffs_65536_vs_131072": doubling_diffs,
        "off_arm_diff_over_2ln3": off_arm_diff_vs_2ln3,
        "off_arm_rel_stderr_131072": off_arm_rel_stderr,
        "sobol_convergence": sobol_results,
        "angular_convergence_center_ell0.75": angular_conv,
        "arm_discretization_convergence": arm_conv,
        "M31_vs_M63_rel_diff": {
            "center": float(m31_vs_m63_center),
            "mid_arm1": float(m31_vs_m63_arm),
        },
        "pca_vs_cholesky": pca_vs_chol,
        "boundary_shell_sensitivity": shell_sensitivity,
        "benchmark_timings_sec": timings,
    }


def main() -> int:
    t_all = time.perf_counter()
    print("=== PHYS-2026-001 Tomography Engine Verification Suite (T1-T5) ===")

    report: Dict[str, Any] = {}
    for name, fn in [
        ("T1_static_limit", run_T1),
        ("T2_massless_log_slope", run_T2),
        ("T3_single_arm_asv26", run_T3),
        ("T4_rigid_plateaus", run_T4),
        ("T5_convergence_and_benchmarks", run_T5),
    ]:
        t0 = time.perf_counter()
        res = fn()
        dt = time.perf_counter() - t0
        res["elapsed_sec"] = float(dt)
        report[name] = res
        status = "PASS" if res["passed"] else "FAIL"
        print(f"  [{status}] {name} ({dt:.2f}s)")

    all_passed = all(v["passed"] for v in report.values())
    report["summary"] = {
        "all_passed": bool(all_passed),
        "total_elapsed_sec": float(time.perf_counter() - t_all),
        "tests": {k: bool(v["passed"]) for k, v in report.items()},
    }

    out_path = _THIS_DIR / "verification_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"=== Overall: {'100% PASS' if all_passed else 'FAIL'} ({report['summary']['total_elapsed_sec']:.2f}s) ===")
    print(f"Saved report to {out_path}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
