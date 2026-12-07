"""
Verification Suite & Physics Scans for Vibrational Entanglement Entropy
in (2+1)D Effective String Theory (Model-Y, Model-QD, Model-Delta).

PHYS-2026-001: Baryonic Y-Junction Flux Tube Entanglement Tomography.

Runs:
    1. Exact Peschel self-tests (pure-state XP = I/4, S(full) = 0, S(V) == S(V_bar),
       Heisenberg bound nu >= 1/2, C3-symmetry decomposition cross-check,
       tension invariance of free chains).
    2. Continuum-limit verification (a -> 0) against exact Euclidean propagator
       integrals from S_{EST}^{(Y)} for M_J/sqrt(sigma_0) = 0.1355 (and M_J = 0
       logarithmic broadening slope 2/(3 pi sigma_0)).
    3. 1+1D CFT scaling benchmarks:
       - Long single string (Model-QD): S^{(1)} ~ (1/3) ln(2 ell / a), S^{(2)} ~ (1/4) ln(2 ell / a)
       - Long 3-arm star graph (Model-Y): S^{(1)} ~ (1/2) ln(ell / a), S^{(2)} ~ (3/8) ln(ell / a)
    4. Full physics scans over T_sym(R) for R sqrt(sigma_0) in [0.4, 4.0],
       allowed ell in (0, R/2), M_J in {0.1355, 0.0}, a in {xi_0/2, xi_0, 2 xi_0},
       q in {1, 2}, comparing Model-Y, Model-QD (physical & centered references),
       and Model-Delta, and quantifying subleading ratios to 3 ln 3, 2 ln 3, and ln 3.
    5. Off-center tomography profile along arm 1 and onto Model-Delta edge at R = 3.0.

Outputs complete structured results to:
    /home/antigravity/phys_2026_001/vibrational/vibrational_results.json
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from peschel_star import (
    M_J_DEFAULT,
    SIGMA_0_DEFAULT,
    XI_0_DEFAULT,
    DeltaTriangleModel,
    StarGraphModel,
    StringChainModel,
    c3_decomposed_star_entropy,
    entanglement_entropy_from_symplectic,
    symplectic_eigenvalues,
)

LN3 = math.log(3.0)
TWO_LN3 = 2.0 * LN3
THREE_LN3 = 3.0 * LN3


# ---------------------------------------------------------------------------
# Self-Test 1: Pure-State, Complementary Purity, Symplectic Bound, C3 Check
# ---------------------------------------------------------------------------

def test_pure_state_and_complement() -> Dict[str, Any]:
    print("=== Test 1: Pure-State, Complementary Purity, & C3 Cross-Check ===")
    results: Dict[str, Any] = {"cases": [], "passed": True}

    configs = [
        ("Y_sym_MJ01355_R2", StarGraphModel.symmetric(R=2.0, a=XI_0_DEFAULT, M_J=M_J_DEFAULT)),
        ("Y_sym_MJ0_R2", StarGraphModel.symmetric(R=2.0, a=XI_0_DEFAULT, M_J=0.0)),
        (
            "Y_asym_MJ01355",
            StarGraphModel(
                arm_lengths=(1.3, 1.9, 2.4),
                arm_angles=(0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0),
                a=XI_0_DEFAULT,
                M_J=M_J_DEFAULT,
            ),
        ),
        (
            "Y_obtuse_angles",
            StarGraphModel(
                arm_lengths=(1.5, 1.5, 2.0),
                arm_angles=(0.0, 2.3, 4.2),
                a=XI_0_DEFAULT,
                M_J=M_J_DEFAULT,
            ),
        ),
    ]

    max_xp_err = 0.0
    max_full_S = 0.0
    max_comp_diff = 0.0
    min_nu_seen = float("inf")

    for name, model in configs:
        xp_res = model.pure_state_residual()
        max_xp_err = max(max_xp_err, xp_res)

        full_idx = np.arange(model.n_dofs)
        full_S_map = {}
        for q in (1.0, 2.0, 3.0):
            res_full = model.subsystem_entropy(full_idx, q=q)
            full_S_map[f"q={q:g}"] = res_full["entropy"]
            max_full_S = max(max_full_S, abs(res_full["entropy"]))
            min_nu_seen = min(min_nu_seen, res_full["min_nu_raw"])

        # Check S(V) == S(V_bar) for centered and off-center disks
        probes = [((0.0, 0.0), 0.55), ((0.45, 0.1), 0.65), ((0.9, 0.0), 0.5)]
        probe_checks = []
        for center, ell in probes:
            idx_V = model.subsystem_indices_disk(center=center, ell=ell)
            idx_Vbar = model.complement_indices(idx_V)
            if idx_V.size == 0 or idx_Vbar.size == 0:
                continue
            for q in (1.0, 2.0, 3.0):
                rV = model.subsystem_entropy(idx_V, q=q)
                rVb = model.subsystem_entropy(idx_Vbar, q=q)
                diff = abs(rV["entropy"] - rVb["entropy"])
                max_comp_diff = max(max_comp_diff, diff)
                min_nu_seen = min(min_nu_seen, rV["min_nu_raw"], rVb["min_nu_raw"])
                probe_checks.append(
                    {
                        "center": list(center),
                        "ell": ell,
                        "q": q,
                        "n_V": int(idx_V.size),
                        "S_V": rV["entropy"],
                        "S_Vbar": rVb["entropy"],
                        "abs_diff": diff,
                    }
                )

        results["cases"].append(
            {
                "name": name,
                "n_dofs": model.n_dofs,
                "xp_residual": xp_res,
                "S_full": full_S_map,
                "max_complement_diff": max(p["abs_diff"] for p in probe_checks),
            }
        )

    # Also test Model-QD pure state and complement purity
    qd = StringChainModel.qd_for_tsym(R=2.0, a=XI_0_DEFAULT)
    qd_xp = qd.pure_state_residual()
    max_xp_err = max(max_xp_err, qd_xp)
    qd_full_S = qd.subsystem_entropy(np.arange(qd.n_dofs), q=1.0)["entropy"]
    max_full_S = max(max_full_S, abs(qd_full_S))
    idx_qd = qd.subsystem_indices_disk(center=(0.0, 0.0), ell=0.6)
    mask_qd = np.ones(qd.n_dofs, dtype=bool)
    mask_qd[idx_qd] = False
    idx_qd_bar = np.flatnonzero(mask_qd)
    qd_comp_diff = abs(
        qd.subsystem_entropy(idx_qd, q=1.0)["entropy"]
        - qd.subsystem_entropy(idx_qd_bar, q=1.0)["entropy"]
    )
    max_comp_diff = max(max_comp_diff, qd_comp_diff)

    # C3-symmetry decomposition cross-check on T_sym(R=2.5)
    c3_max_diff = 0.0
    for M_J in (M_J_DEFAULT, 0.0):
        star = StarGraphModel.symmetric(R=2.5, a=XI_0_DEFAULT, M_J=M_J, N_per_arm=20)
        for k_nodes in (0, 2, 5, 9):
            ell = (k_nodes + 0.5) * star.a_eff[0]
            for q in (1.0, 2.0, 3.0):
                s_2d = star.disk_entropy(center=(0.0, 0.0), ell=ell, q=q)["entropy"]
                s_c3 = c3_decomposed_star_entropy(
                    R=2.5, N_per_arm=20, k_arm_nodes_in_V=k_nodes, M_J=M_J, q=q
                )["S_total"]
                c3_max_diff = max(c3_max_diff, abs(s_2d - s_c3))

    results["summary"] = {
        "max_XP_residual": max_xp_err,
        "max_full_system_entropy": max_full_S,
        "max_complement_diff": max_comp_diff,
        "min_symplectic_eigenvalue_raw": min_nu_seen,
        "max_c3_decomposition_diff": c3_max_diff,
    }

    assert max_xp_err < 1e-12, f"XP != I/4: {max_xp_err}"
    assert max_full_S < 1e-12, f"S(full) != 0: {max_full_S}"
    assert max_comp_diff < 1e-11, f"S(V) != S(V_bar): {max_comp_diff}"
    assert min_nu_seen >= 0.5 - 1e-11, f"Heisenberg bound violated: {min_nu_seen}"
    assert c3_max_diff < 1e-11, f"C3 decomposition mismatch: {c3_max_diff}"

    print(
        f"  PASS: max|XP - I/4| = {max_xp_err:.3e}, max S(full) = {max_full_S:.3e}, "
        f"max|S(V)-S(Vbar)| = {max_comp_diff:.3e}, min nu = {min_nu_seen:.15f}, "
        f"max|S_2D - S_C3| = {c3_max_diff:.3e}"
    )
    return results


# ---------------------------------------------------------------------------
# Self-Test 2: Tension Invariance of Model-QD, Model-Delta, and M_J=0 Model-Y
# ---------------------------------------------------------------------------

def test_tension_invariance() -> Dict[str, Any]:
    print("=== Test 2: String Tension Scale Invariance ===")
    sigmas = [0.5, 1.0, 2.75]

    qd_S1 = []
    qd_S2 = []
    delta_edge_S1 = []
    delta_edge_S2 = []
    y_mj0_S1 = []

    for sig in sigmas:
        qd = StringChainModel.qd_for_tsym(R=2.4, a=XI_0_DEFAULT, sigma_0=sig)
        qd_S1.append(qd.disk_entropy(center=(0.0, 0.0), ell=0.7, q=1.0)["entropy"])
        qd_S2.append(qd.disk_entropy(center=(0.0, 0.0), ell=0.7, q=2.0)["entropy"])

        # Probe centered on edge midpoint of Model-Delta (inradius R/2 = 1.2 along -x)
        dm = DeltaTriangleModel.symmetric(R=2.4, a=XI_0_DEFAULT, sigma_delta=sig)
        delta_edge_S1.append(dm.disk_entropy(center=(-1.2, 0.0), ell=0.6, q=1.0)["entropy"])
        delta_edge_S2.append(dm.disk_entropy(center=(-1.2, 0.0), ell=0.6, q=2.0)["entropy"])

        # Also check M_J = 0 star graph is tension-invariant
        star0 = StarGraphModel.symmetric(R=2.4, a=XI_0_DEFAULT, M_J=0.0, sigma_0=sig)
        y_mj0_S1.append(star0.disk_entropy(center=(0.0, 0.0), ell=0.7, q=1.0)["entropy"])

    max_diff_qd = max(max(qd_S1) - min(qd_S1), max(qd_S2) - min(qd_S2))
    max_diff_delta = max(max(delta_edge_S1) - min(delta_edge_S1), max(delta_edge_S2) - min(delta_edge_S2))
    max_diff_y0 = max(y_mj0_S1) - min(y_mj0_S1)

    assert max_diff_qd < 1e-13, f"Model-QD tension invariance failed: {max_diff_qd}"
    assert max_diff_delta < 1e-13, f"Model-Delta tension invariance failed: {max_diff_delta}"
    assert max_diff_y0 < 1e-13, f"Model-Y (M_J=0) tension invariance failed: {max_diff_y0}"

    print(
        f"  PASS: max diff across sigma in {sigmas}: "
        f"QD = {max_diff_qd:.3e}, Delta = {max_diff_delta:.3e}, Y(M_J=0) = {max_diff_y0:.3e}"
    )
    return {
        "sigmas_tested": sigmas,
        "qd_S1": qd_S1,
        "qd_S2": qd_S2,
        "delta_edge_S1": delta_edge_S1,
        "delta_edge_S2": delta_edge_S2,
        "y_mj0_S1": y_mj0_S1,
        "max_diff_qd": max_diff_qd,
        "max_diff_delta": max_diff_delta,
        "max_diff_y_mj0": max_diff_y0,
        "passed": True,
    }


# ---------------------------------------------------------------------------
# Self-Test 3: Continuum Limit Verification (a -> 0) vs Exact EST Propagator
# ---------------------------------------------------------------------------

def test_continuum_limit() -> Dict[str, Any]:
    print("=== Test 3: Continuum-Limit Verification (a -> 0) ===")

    # 3A: Symmetric T_sym(R=2.0) with M_J / sqrt(sigma_0) = 0.1355
    R = 2.0
    M_J = M_J_DEFAULT
    ref_model = StarGraphModel.symmetric(R=R, M_J=M_J, N_per_arm=8)
    Sigma_J_cont = ref_model.continuum_junction_covariance()
    eta_x2_cont = float(Sigma_J_cont[0, 0])
    cross_cont = float(ref_model.continuum_cross_covariance(arm_idx=0, s=0.5 * R)[1])  # <eta_y u_1(R/2)>
    w_junc_m_cont = float(ref_model.continuum_arm_junc_variance(arm_idx=0, s=0.5 * R))
    cov_arm_same_cont = float(ref_model.continuum_arm_covariance(0, 0.25 * R, 0, 0.75 * R))
    cov_arm_diff_cont = float(ref_model.continuum_arm_covariance(0, 0.5 * R, 1, 0.5 * R))

    N_list = [8, 16, 32, 64, 128, 256]
    sym_rows = []
    for N in N_list:
        m = StarGraphModel.symmetric(R=R, M_J=M_J, N_per_arm=N)
        a_val = m.a_eff[0]
        j_mid = N // 2  # s = R/2 exactly
        j_q1 = N // 4   # s = R/4 exactly
        j_q3 = 3 * N // 4  # s = 3R/4 exactly

        idx_arm0_mid = m.arm_slices[0].start + (j_mid - 1)
        idx_arm0_q1 = m.arm_slices[0].start + (j_q1 - 1)
        idx_arm0_q3 = m.arm_slices[0].start + (j_q3 - 1)
        idx_arm1_mid = m.arm_slices[1].start + (j_mid - 1)

        eta_x2_disc = float(m.X[0, 0])
        cross_disc = float(m.X[1, idx_arm0_mid])
        u2_total_disc = float(m.X[idx_arm0_mid, idx_arm0_mid])
        u2_dir_disc = float(m.discrete_arm_dirichlet_variance(0, j_mid))
        w_junc_m_disc = u2_total_disc - u2_dir_disc
        cov_same_disc = float(m.X[idx_arm0_q1, idx_arm0_q3])
        cov_diff_disc = float(m.X[idx_arm0_mid, idx_arm1_mid])

        # Also verify exact discrete identity: X[0,0] == (1/pi) int_0^inf [K_disc(w)^{-1}]_{xx} dw
        from scipy import integrate as _integrate

        disc_int_val, _ = _integrate.quad(
            lambda t: (
                0.0
                if t >= 1.0 - 1e-15
                else float(np.linalg.inv(m.discrete_K_omega(t / (1.0 - t)))[0, 0]) / ((1.0 - t) ** 2)
            ),
            0.0,
            1.0,
            epsabs=1e-13,
            epsrel=1e-12,
            limit=200,
        )
        disc_int_eta_x2 = disc_int_val / math.pi
        disc_identity_err = abs(eta_x2_disc - disc_int_eta_x2)
        assert disc_identity_err < 1e-10, f"Discrete propagator identity failed: {disc_identity_err}"

        sym_rows.append(
            {
                "N_per_arm": N,
                "a": a_val,
                "eta_x2_disc": eta_x2_disc,
                "eta_x2_disc_propagator_identity_err": disc_identity_err,
                "eta_x2_rel_err": abs(eta_x2_disc - eta_x2_cont) / eta_x2_cont,
                "cross_disc": cross_disc,
                "cross_rel_err": abs(cross_disc - cross_cont) / abs(cross_cont),
                "w_junc_m_disc": w_junc_m_disc,
                "w_junc_m_rel_err": abs(w_junc_m_disc - w_junc_m_cont) / w_junc_m_cont,
                "cov_same_arm_disc": cov_same_disc,
                "cov_same_arm_rel_err": abs(cov_same_disc - cov_arm_same_cont) / abs(cov_arm_same_cont),
                "cov_diff_arm_disc": cov_diff_disc,
                "cov_diff_arm_rel_err": abs(cov_diff_disc - cov_arm_diff_cont) / abs(cov_arm_diff_cont),
            }
        )

    # Leading UV discretization error for M_J > 0 is O(a^2 ln(M_J / (sigma_0 a))),
    # so the effective convergence order approaches 2 logarithmically from below (~1.67 at N=256).
    err_128 = sym_rows[-2]["eta_x2_rel_err"]
    err_256 = sym_rows[-1]["eta_x2_rel_err"]
    conv_order_eta = math.log(err_128 / err_256) / math.log(2.0)

    assert err_256 < 1e-3, f"Continuum <eta_x^2> rel err too large: {err_256}"
    assert sym_rows[-1]["cross_rel_err"] < 1e-3
    assert sym_rows[-1]["w_junc_m_rel_err"] < 1e-3
    assert sym_rows[-1]["cov_same_arm_rel_err"] < 1e-3
    assert sym_rows[-1]["cov_diff_arm_rel_err"] < 1e-3
    assert 1.5 < conv_order_eta < 2.15, f"Expected O(a^2 ln(1/a)) convergence, got order {conv_order_eta}"

    # 3B: Asymmetric 3-arm star check (verifying non-diagonal Sigma_J)
    asym_lengths = (1.2, 1.8, 2.4)
    asym_angles = (0.0, 2.1, 4.3)
    asym_ref = StarGraphModel(
        arm_lengths=asym_lengths, arm_angles=asym_angles, M_J=M_J, N_per_arm=(12, 18, 24)
    )
    Sigma_asym_cont = asym_ref.continuum_junction_covariance()
    asym_fine = StarGraphModel(
        arm_lengths=asym_lengths, arm_angles=asym_angles, M_J=M_J, N_per_arm=(240, 360, 480)
    )
    Sigma_asym_disc = asym_fine.X[0:2, 0:2]
    asym_rel_err = float(
        np.linalg.norm(Sigma_asym_disc - Sigma_asym_cont) / np.linalg.norm(Sigma_asym_cont)
    )
    assert asym_rel_err < 1e-3, f"Asymmetric Sigma_J rel err too large: {asym_rel_err}"

    # 3C: M_J = 0 discrete logarithmic broadening slope vs 2/(3 pi sigma_0)
    target_slope_t2 = 2.0 / (3.0 * math.pi * SIGMA_0_DEFAULT)
    N_t2 = [32, 64, 128, 256]
    var_t2 = [float(StarGraphModel.symmetric(R=float(N), M_J=0.0, N_per_arm=N).X[0, 0]) for N in N_t2]
    slope_t2 = (var_t2[-1] - var_t2[-2]) / math.log(N_t2[-1] / N_t2[-2])
    slope_t2_rel_err = abs(slope_t2 - target_slope_t2) / target_slope_t2
    assert slope_t2_rel_err < 1e-3, f"M_J=0 log slope mismatch: {slope_t2} vs {target_slope_t2}"

    print(
        f"  PASS: <eta_x^2>_cont = {eta_x2_cont:.8f}, disc(N=256) = {sym_rows[-1]['eta_x2_disc']:.8f} "
        f"(rel err = {err_256:.3e}, conv order = {conv_order_eta:.3f})"
    )
    print(
        f"        <eta_y u_1(R/2)> rel err = {sym_rows[-1]['cross_rel_err']:.3e}, "
        f"w_junc->1^2 rel err = {sym_rows[-1]['w_junc_m_rel_err']:.3e}, "
        f"asym Sigma_J rel err = {asym_rel_err:.3e}"
    )
    print(
        f"        M_J=0 discrete log slope = {slope_t2:.8f} vs 2/(3 pi) = {target_slope_t2:.8f} "
        f"(rel err = {slope_t2_rel_err:.3e})"
    )

    return {
        "symmetric_R2_MJ01355": {
            "R": R,
            "M_J": M_J,
            "continuum": {
                "eta_x2": eta_x2_cont,
                "cross_eta_y_u1_mid": cross_cont,
                "w_junc_m_mid": w_junc_m_cont,
                "cov_u1_q1_q3": cov_arm_same_cont,
                "cov_u1_u2_mid": cov_arm_diff_cont,
            },
            "refinement_table": sym_rows,
            "observed_convergence_order_eta_x2": conv_order_eta,
        },
        "asymmetric_check": {
            "arm_lengths": list(asym_lengths),
            "arm_angles": list(asym_angles),
            "Sigma_J_cont": Sigma_asym_cont.tolist(),
            "Sigma_J_disc_fine": Sigma_asym_disc.tolist(),
            "frobenius_rel_err": asym_rel_err,
        },
        "mj0_log_broadening": {
            "N_values": N_t2,
            "eta_x2_values": var_t2,
            "fitted_slope": slope_t2,
            "exact_slope_2_over_3pi": target_slope_t2,
            "rel_err": slope_t2_rel_err,
        },
        "passed": True,
    }


# ---------------------------------------------------------------------------
# Self-Test 4: 1+1D CFT Scaling Benchmarks (Model-QD c/3 & Model-Y 3c/6 = 1/2)
# ---------------------------------------------------------------------------

def test_cft_scaling() -> Dict[str, Any]:
    print("=== Test 4: 1+1D CFT Scaling Benchmark (Model-QD & Model-Y) ===")

    # Note on non-compact 1+1D massless scalar zero mode:
    # For a non-compact free scalar on a finite segment [0, L] with Dirichlet ends,
    # S^{(1)}(2 ell; L) = (c/3) ln(2 ell / a) + (1/2) ln(ln(L / (2 ell))) + const.
    # Scaling (L, ell) together at fixed aspect ratio ell/L holds the IR zero-mode
    # factor ln(L / (2 ell)) constant, isolating the exact universal CFT UV coefficient
    # (c/3 = 1/3 for 2 boundary cuts in Model-QD; 3c/6 = 1/2 for 3 cuts in Model-Y).

    # 4A: Model-QD (single string, 2 boundary cuts), fixed aspect ratio ell / L = 1/8
    Ns_qd = [80, 160, 320, 640]
    qd_S1: List[float] = []
    qd_S2: List[float] = []
    qd_log_L: List[float] = []
    for N in Ns_qd:
        qd_m = StringChainModel.centered(L=float(N), a=1.0, N_intervals=N)
        r1 = qd_m.disk_entropy(center=(0.0, 0.0), ell=float(N) / 8.0, q=1.0)
        r2 = qd_m.disk_entropy(center=(0.0, 0.0), ell=float(N) / 8.0, q=2.0)
        qd_S1.append(float(r1["entropy"]))
        qd_S2.append(float(r2["entropy"]))
        qd_log_L.append(math.log(float(N)))

    slope_qd_1_fit, intercept_qd_1 = np.polyfit(qd_log_L, qd_S1, 1)
    slope_qd_2_fit, intercept_qd_2 = np.polyfit(qd_log_L, qd_S2, 1)
    slope_qd_1_asymp = (qd_S1[-1] - qd_S1[-2]) / math.log(Ns_qd[-1] / Ns_qd[-2])
    slope_qd_2_asymp = (qd_S2[-1] - qd_S2[-2]) / math.log(Ns_qd[-1] / Ns_qd[-2])

    target_qd_1 = 1.0 / 3.0  # (c/3) for 2 boundary cuts, c = 1
    target_qd_2 = 1.0 / 4.0  # (c/6)*(1 + 1/2) for 2 boundary cuts, c = 1, q = 2
    err_qd_1 = abs(slope_qd_1_asymp - target_qd_1) / target_qd_1
    err_qd_2 = abs(slope_qd_2_asymp - target_qd_2) / target_qd_2

    assert err_qd_1 < 0.01, f"Model-QD CFT q=1 slope {slope_qd_1_asymp} vs 1/3 (err={err_qd_1})"
    assert err_qd_2 < 0.01, f"Model-QD CFT q=2 slope {slope_qd_2_asymp} vs 1/4 (err={err_qd_2})"

    # Also verify the non-compact zero-mode fixed-L reduction at L = 640
    qd_fixed = StringChainModel.centered(L=640.0, a=1.0, N_intervals=640)
    fixed_ells = [16, 32, 64]
    fixed_S1 = [float(qd_fixed.disk_entropy((0.0, 0.0), float(k), q=1.0)["entropy"]) for k in fixed_ells]
    fixed_L_slope = float(np.polyfit([math.log(2.0 * k) for k in fixed_ells], fixed_S1, 1)[0])

    # 4B: Model-Y (3-arm star graph, 3 boundary cuts), fixed aspect ratio ell / R = 1/4
    Ns_y = [40, 80, 160, 320]
    y_results: Dict[str, Any] = {}
    for label, mj_phys, a_phys in [
        ("MJ_0", 0.0, 1.0),
        ("MJ_0.1355_phys_a_xi0", M_J_DEFAULT, XI_0_DEFAULT),
    ]:
        y_S1: List[float] = []
        y_S2: List[float] = []
        y_log_R: List[float] = []
        for N in Ns_y:
            R_val = N * a_phys
            star_m = StarGraphModel.symmetric(R=R_val, a=a_phys, M_J=mj_phys, N_per_arm=N)
            # ell = R/4 + 0.1*a ensures exact k = N/4 interior arm nodes inside V
            r1 = star_m.disk_entropy(center=(0.0, 0.0), ell=0.25 * R_val + 0.1 * a_phys, q=1.0)
            r2 = star_m.disk_entropy(center=(0.0, 0.0), ell=0.25 * R_val + 0.1 * a_phys, q=2.0)
            y_S1.append(float(r1["entropy"]))
            y_S2.append(float(r2["entropy"]))
            y_log_R.append(math.log(float(N)))

        slope_y_1_fit, int_y_1 = np.polyfit(y_log_R, y_S1, 1)
        slope_y_2_fit, int_y_2 = np.polyfit(y_log_R, y_S2, 1)
        slope_y_1_asymp = (y_S1[-1] - y_S1[-2]) / math.log(Ns_y[-1] / Ns_y[-2])
        slope_y_2_asymp = (y_S2[-1] - y_S2[-2]) / math.log(Ns_y[-1] / Ns_y[-2])

        target_y_1 = 0.5    # 3 * (c / 6) = 1/2
        target_y_2 = 0.375  # 3 * (c / 12) * (1 + 1/2) = 3/8
        err_y_1 = abs(slope_y_1_asymp - target_y_1) / target_y_1
        err_y_2 = abs(slope_y_2_asymp - target_y_2) / target_y_2

        assert err_y_1 < 0.01, f"Model-Y ({label}) CFT q=1 slope {slope_y_1_asymp} vs 1/2"
        assert err_y_2 < 0.01, f"Model-Y ({label}) CFT q=2 slope {slope_y_2_asymp} vs 3/8"

        y_results[label] = {
            "N_per_arm_values": Ns_y,
            "aspect_ratio_ell_over_R": 0.25,
            "M_J": mj_phys,
            "a": a_phys,
            "S1": y_S1,
            "S2": y_S2,
            "slope_q1_asymp": float(slope_y_1_asymp),
            "slope_q1_polyfit": float(slope_y_1_fit),
            "target_q1": target_y_1,
            "rel_err_q1": float(err_y_1),
            "slope_q2_asymp": float(slope_y_2_asymp),
            "slope_q2_polyfit": float(slope_y_2_fit),
            "target_q2": target_y_2,
            "rel_err_q2": float(err_y_2),
            "intercept_q1": float(int_y_1),
            "intercept_q2": float(int_y_2),
        }

    print(
        f"  PASS: Model-QD (ell/L=1/8, N up to {Ns_qd[-1]}): "
        f"q=1 slope = {slope_qd_1_asymp:.5f} (target 0.33333, err {err_qd_1*100:.2f}%), "
        f"q=2 slope = {slope_qd_2_asymp:.5f} (target 0.25000, err {err_qd_2*100:.2f}%)"
    )
    print(
        f"        (Fixed-L=640 apparent dS1/dln(2ell) = {fixed_L_slope:.4f} due to non-compact zero mode +(1/2)ln ln(L/2ell))"
    )
    for label, yr in y_results.items():
        print(
            f"        Model-Y ({label}, ell/R=1/4, N up to {Ns_y[-1]}): "
            f"q=1 slope = {yr['slope_q1_asymp']:.5f} (target 0.50000, err {yr['rel_err_q1']*100:.2f}%), "
            f"q=2 slope = {yr['slope_q2_asymp']:.5f} (target 0.37500, err {yr['rel_err_q2']*100:.2f}%)"
        )

    return {
        "model_qd": {
            "N_values": Ns_qd,
            "aspect_ratio_ell_over_L": 0.125,
            "S1": qd_S1,
            "S2": qd_S2,
            "slope_q1_asymp": float(slope_qd_1_asymp),
            "slope_q1_polyfit": float(slope_qd_1_fit),
            "target_q1": target_qd_1,
            "rel_err_q1": float(err_qd_1),
            "slope_q2_asymp": float(slope_qd_2_asymp),
            "slope_q2_polyfit": float(slope_qd_2_fit),
            "target_q2": target_qd_2,
            "rel_err_q2": float(err_qd_2),
            "intercept_q1": float(intercept_qd_1),
            "intercept_q2": float(intercept_qd_2),
            "fixed_L640_zero_mode_slope": fixed_L_slope,
        },
        "model_y": y_results,
        "passed": True,
    }


# ---------------------------------------------------------------------------
# Physics Scans over T_sym(R)
# ---------------------------------------------------------------------------

def run_tsym_physics_scans() -> Dict[str, Any]:
    print("=== Running Physics Scans on T_sym(R) ===")
    R_values = [0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    ell_fracs = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]  # ell / R in (0, 0.5)
    a_configs = [
        ("xi0_over_2", 0.5 * XI_0_DEFAULT),
        ("xi0", XI_0_DEFAULT),
        ("2_xi0", 2.0 * XI_0_DEFAULT),
    ]
    MJ_values = [
        ("MJ_0.1355", M_J_DEFAULT),
        ("MJ_0", 0.0),
    ]

    scan_records: List[Dict[str, Any]] = []

    for a_label, a_val in a_configs:
        for R in R_values:
            # Build Model-QD (physical: (-R/2,0) to (R,0), L=3R/2) and centered references
            qd_phys = StringChainModel.qd_for_tsym(R=R, a=a_val, sigma_0=SIGMA_0_DEFAULT)
            qd_cent_15 = StringChainModel.centered(L=1.5 * R, a=a_val, sigma_0=SIGMA_0_DEFAULT)
            qd_cent_20 = StringChainModel.centered(L=2.0 * R, a=a_val, sigma_0=SIGMA_0_DEFAULT)
            delta_mod = DeltaTriangleModel.symmetric(R=R, a=a_val, sigma_delta=0.5 * SIGMA_0_DEFAULT)

            # Build Model-Y for both M_J values
            y_models = {
                mj_label: StarGraphModel.symmetric(R=R, a=a_val, M_J=mj_val, sigma_0=SIGMA_0_DEFAULT)
                for mj_label, mj_val in MJ_values
            }

            for ell_frac in ell_fracs:
                ell = ell_frac * R

                # Precompute Model-QD and Model-Delta entropies for q=1, 2
                qd_phys_1 = qd_phys.disk_entropy(center=(0.0, 0.0), ell=ell, q=1.0)
                qd_phys_2 = qd_phys.disk_entropy(center=(0.0, 0.0), ell=ell, q=2.0)
                qd_c15_1 = qd_cent_15.disk_entropy(center=(0.0, 0.0), ell=ell, q=1.0)
                qd_c15_2 = qd_cent_15.disk_entropy(center=(0.0, 0.0), ell=ell, q=2.0)
                qd_c20_1 = qd_cent_20.disk_entropy(center=(0.0, 0.0), ell=ell, q=1.0)
                qd_c20_2 = qd_cent_20.disk_entropy(center=(0.0, 0.0), ell=ell, q=2.0)
                delta_1 = delta_mod.disk_entropy(center=(0.0, 0.0), ell=ell, q=1.0)

                # Sanity check: for ell < R/2, Model-Delta equilibrium cavity has 0 nodes
                assert delta_1["n_dofs_V"] == 0 and delta_1["entropy"] == 0.0

                for mj_label, mj_val in MJ_values:
                    ym = y_models[mj_label]
                    y_1 = ym.disk_entropy(center=(0.0, 0.0), ell=ell, q=1.0)
                    y_2 = ym.disk_entropy(center=(0.0, 0.0), ell=ell, q=2.0)

                    # C3 decomposition check for insight (A_2 vs E channel contribution)
                    k_arm = (int(y_1["n_dofs_V"]) - 2) // 3
                    c3_1 = c3_decomposed_star_entropy(
                        R=R, N_per_arm=ym.N_per_arm[0], k_arm_nodes_in_V=k_arm, M_J=mj_val, q=1.0
                    )
                    c3_2 = c3_decomposed_star_entropy(
                        R=R, N_per_arm=ym.N_per_arm[0], k_arm_nodes_in_V=k_arm, M_J=mj_val, q=2.0
                    )

                    S_Y_1 = float(y_1["entropy"])
                    S_Y_2 = float(y_2["entropy"])
                    S_QD_1 = float(qd_phys_1["entropy"])
                    S_QD_2 = float(qd_phys_2["entropy"])

                    rec = {
                        "a_label": a_label,
                        "a_target": a_val,
                        "R": R,
                        "ell_over_R": ell_frac,
                        "ell": ell,
                        "M_J_label": mj_label,
                        "M_J": mj_val,
                        "N_per_arm_Y": ym.N_per_arm[0],
                        "a_eff_Y": ym.a_eff[0],
                        "n_V_Y": int(y_1["n_dofs_V"]),
                        "k_nodes_per_arm_Y": k_arm,
                        "N_intervals_QD": qd_phys.N_intervals,
                        "a_eff_QD": qd_phys.a_eff,
                        "n_V_QD": int(qd_phys_1["n_dofs_V"]),
                        "S1_Y": S_Y_1,
                        "S2_Y": S_Y_2,
                        "S1_Y_A2": float(c3_1["S_A2_dirichlet"]),
                        "S1_Y_E_doublet": float(c3_1["S_E_doublet"]),
                        "S2_Y_A2": float(c3_2["S_A2_dirichlet"]),
                        "S2_Y_E_doublet": float(c3_2["S_E_doublet"]),
                        "S1_QD": S_QD_1,
                        "S2_QD": S_QD_2,
                        "S1_QD_centered_1p5R": float(qd_c15_1["entropy"]),
                        "S2_QD_centered_1p5R": float(qd_c15_2["entropy"]),
                        "S1_QD_centered_2R": float(qd_c20_1["entropy"]),
                        "S2_QD_centered_2R": float(qd_c20_2["entropy"]),
                        "S1_Delta_center": 0.0,
                        "S2_Delta_center": 0.0,
                        "ratio_S1_Y_over_3ln3": S_Y_1 / THREE_LN3,
                        "ratio_S2_Y_over_3ln3": S_Y_2 / THREE_LN3,
                        "ratio_S1_QD_over_2ln3": S_QD_1 / TWO_LN3,
                        "ratio_S2_QD_over_2ln3": S_QD_2 / TWO_LN3,
                        "Delta_S1_Y_minus_QD": S_Y_1 - S_QD_1,
                        "Delta_S2_Y_minus_QD": S_Y_2 - S_QD_2,
                        "ratio_Delta_S1_over_ln3": (S_Y_1 - S_QD_1) / LN3,
                        "ratio_Delta_S2_over_ln3": (S_Y_2 - S_QD_2) / LN3,
                    }
                    scan_records.append(rec)

    # Summarize key statistics for resolved disks (ell >= a_target) and overall
    summary_by_config: Dict[str, Any] = {}
    for a_label, a_val in a_configs:
        for mj_label, _ in MJ_values:
            key = f"{a_label}__{mj_label}"
            subset = [
                r for r in scan_records if r["a_label"] == a_label and r["M_J_label"] == mj_label
            ]
            resolved = [r for r in subset if r["ell"] >= a_val and r["n_V_QD"] >= 1]
            s1_y = [r["S1_Y"] for r in subset]
            s2_y = [r["S2_Y"] for r in subset]
            s1_qd = [r["S1_QD"] for r in subset]
            s2_qd = [r["S2_QD"] for r in subset]
            d1 = [r["Delta_S1_Y_minus_QD"] for r in resolved]
            d2 = [r["Delta_S2_Y_minus_QD"] for r in resolved]
            summary_by_config[key] = {
                "n_points_total": len(subset),
                "n_points_resolved_ell_ge_a": len(resolved),
                "S1_Y_range": [min(s1_y), max(s1_y)],
                "S2_Y_range": [min(s2_y), max(s2_y)],
                "max_S1_Y_over_3ln3": max(s1_y) / THREE_LN3,
                "max_S2_Y_over_3ln3": max(s2_y) / THREE_LN3,
                "S1_QD_range": [min(s1_qd), max(s1_qd)],
                "S2_QD_range": [min(s2_qd), max(s2_qd)],
                "max_S1_QD_over_2ln3": max(s1_qd) / TWO_LN3,
                "max_S2_QD_over_2ln3": max(s2_qd) / TWO_LN3,
                "resolved_Delta_S1_range": [min(d1), max(d1)] if d1 else None,
                "resolved_Delta_S2_range": [min(d2), max(d2)] if d2 else None,
                "resolved_Delta_S1_over_ln3_range": (
                    [min(d1) / LN3, max(d1) / LN3] if d1 else None
                ),
                "resolved_Delta_S2_over_ln3_range": (
                    [min(d2) / LN3, max(d2) / LN3] if d2 else None
                ),
            }

    return {
        "grid": {
            "R_values": R_values,
            "ell_over_R_values": ell_fracs,
            "a_configs": {k: v for k, v in a_configs},
            "M_J_values": {k: v for k, v in MJ_values},
            "constants": {
                "xi_0": XI_0_DEFAULT,
                "ln3": LN3,
                "2_ln3": TWO_LN3,
                "3_ln3": THREE_LN3,
            },
        },
        "summary_by_config": summary_by_config,
        "records": scan_records,
    }


# ---------------------------------------------------------------------------
# Off-Center Spatial Tomography Profile (R = 3.0, ell = 0.6, a = xi_0)
# ---------------------------------------------------------------------------

def run_offcenter_profile() -> Dict[str, Any]:
    print("=== Running Off-Center Spatial Profile at R = 3.0, ell = 0.6 ===")
    R = 3.0
    ell = 0.6
    a = XI_0_DEFAULT

    star_mj = StarGraphModel.symmetric(R=R, a=a, M_J=M_J_DEFAULT)
    star_0 = StarGraphModel.symmetric(R=R, a=a, M_J=0.0)
    qd = StringChainModel.qd_for_tsym(R=R, a=a)
    delta = DeltaTriangleModel.symmetric(R=R, a=a, sigma_delta=0.5)

    # Scan x0 along the x-axis from -1.8 (outside Model-Delta edge at x=-1.5) to +2.0 (along arm 1)
    x0_values = np.round(np.linspace(-1.8, 2.0, 20), 4).tolist()
    profile = []
    for x0 in x0_values:
        c = (x0, 0.0)
        y1_mj = star_mj.disk_entropy(center=c, ell=ell, q=1.0)
        y2_mj = star_mj.disk_entropy(center=c, ell=ell, q=2.0)
        y1_0 = star_0.disk_entropy(center=c, ell=ell, q=1.0)
        qd1 = qd.disk_entropy(center=c, ell=ell, q=1.0)
        qd2 = qd.disk_entropy(center=c, ell=ell, q=2.0)
        dl1 = delta.disk_entropy(center=c, ell=ell, q=1.0)
        dl2 = delta.disk_entropy(center=c, ell=ell, q=2.0)
        profile.append(
            {
                "x0": x0,
                "S1_Y_MJ01355": float(y1_mj["entropy"]),
                "S2_Y_MJ01355": float(y2_mj["entropy"]),
                "n_V_Y": int(y1_mj["n_dofs_V"]),
                "junction_in_V": bool(y1_mj["junction_in_V"]),
                "S1_Y_MJ0": float(y1_0["entropy"]),
                "S1_QD": float(qd1["entropy"]),
                "S2_QD": float(qd2["entropy"]),
                "n_V_QD": int(qd1["n_dofs_V"]),
                "S1_Delta": float(dl1["entropy"]),
                "S2_Delta": float(dl2["entropy"]),
                "n_V_Delta": int(dl1["n_dofs_V"]),
            }
        )

    return {
        "R": R,
        "ell": ell,
        "a": a,
        "profile_along_x_axis": profile,
    }


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()

    t1 = test_pure_state_and_complement()
    t2 = test_tension_invariance()
    t3 = test_continuum_limit()
    t4 = test_cft_scaling()
    scans = run_tsym_physics_scans()
    profile = run_offcenter_profile()

    elapsed = time.perf_counter() - t0

    output = {
        "metadata": {
            "project": "PHYS-2026-001",
            "module": "vibrational_entanglement_entropy_peschel",
            "elapsed_seconds": elapsed,
            "all_self_tests_passed": bool(
                t1["passed"] and t2["passed"] and t3["passed"] and t4["passed"]
            ),
        },
        "self_tests": {
            "pure_state_and_complement": t1,
            "tension_invariance": t2,
            "continuum_limit": t3,
            "cft_scaling": t4,
        },
        "tsym_physics_scans": scans,
        "offcenter_profile_R3": profile,
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vibrational_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\n=== ALL TESTS & SCANS COMPLETED IN {elapsed:.2f} s ===")
    print(f"Saved results to {out_path}")

    # Print concise benchmark table at representative R values for quick inspection
    print("\n--- Representative T_sym(R) Summary at a = xi_0 = 0.185, ell/R = 0.35 ---")
    print(
        f"{'R':>5} {'ell':>6} {'M_J':>6} | {'S1_Y':>7} {'/3ln3':>7} {'S1_QD':>7} {'/2ln3':>7} "
        f"{'dS1':>7} {'dS1/ln3':>8} | {'S2_Y':>7} {'S2_QD':>7} {'dS2':>7}"
    )
    for r in scans["records"]:
        if (
            r["a_label"] == "xi0"
            and abs(r["ell_over_R"] - 0.35) < 1e-9
            and r["R"] in (0.4, 1.0, 2.0, 3.0, 4.0)
        ):
            print(
                f"{r['R']:5.1f} {r['ell']:6.3f} {r['M_J']:6.4f} | "
                f"{r['S1_Y']:7.4f} {r['ratio_S1_Y_over_3ln3']:7.4f} "
                f"{r['S1_QD']:7.4f} {r['ratio_S1_QD_over_2ln3']:7.4f} "
                f"{r['Delta_S1_Y_minus_QD']:+7.4f} {r['ratio_Delta_S1_over_ln3']:+8.4f} | "
                f"{r['S2_Y']:7.4f} {r['S2_QD']:7.4f} {r['Delta_S2_Y_minus_QD']:+7.4f}"
            )

    print("\n--- UV-Cutoff Sensitivity at R = 3.0, ell = 1.05 (ell/R = 0.35), M_J = 0.1355 ---")
    for r in scans["records"]:
        if (
            r["R"] == 3.0
            and abs(r["ell_over_R"] - 0.35) < 1e-9
            and r["M_J_label"] == "MJ_0.1355"
        ):
            print(
                f"  a = {r['a_label']:<10} ({r['a_target']:.4f}): "
                f"S1_Y = {r['S1_Y']:.4f} ({r['ratio_S1_Y_over_3ln3']*100:.2f}% of 3ln3), "
                f"S1_QD = {r['S1_QD']:.4f} ({r['ratio_S1_QD_over_2ln3']*100:.2f}% of 2ln3), "
                f"dS1 = {r['Delta_S1_Y_minus_QD']:+.4f} ({r['ratio_Delta_S1_over_ln3']*100:+.2f}% of ln3) | "
                f"S2_Y = {r['S2_Y']:.4f}, S2_QD = {r['S2_QD']:.4f}, dS2 = {r['Delta_S2_Y_minus_QD']:+.4f}"
            )


if __name__ == "__main__":
    main()
