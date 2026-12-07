#!/usr/bin/env python3
"""Proposition 2 Numerical Campaign for PHYS-2026-001.

Determines on symmetric equilateral configurations T_sym(R):
  (a) Main symmetric scan R*sqrt(sigma_0) in [0.6, ..., 6.0] for P_fix and P_exp (i.i.d.),
      optimizing probe radius ell in (2*xi_0, R/2), evaluating ALL THREE Model-Y
      internal-entropy conventions simultaneously on the exact same CRN Sobol ensembles:
        1. `prompt_4case` (PRIMARY, literal Section 2.4 rule: Regime A <= 3 ln 3,
           Regime B -> 2 ln 3 if >=2 comps, Regime C capped at 2 ln 3)
        2. `exact_donnelly` (full multi-arm edge-mode count without capping Regime C)
        3. `strict_core_zero` (Regime B = 0 AND Regime C capped at 2 ln 3)
      plus Model-QD at (0,0), Model-Delta (fundamental & half_weight) at (0,0) and
      edge midpoint (-R/2, 0), Peschel vibrational entropies S_vib^{(1)}, S_vib^{(2)}
      (with a = xi_0 = 0.185), Total FTE^2 = S_int + S_vib^{(q)}, and the Model-Y vs
      Model-QD differential Delta S_tot^{(q)} = S_tot,Y^{(q)} - S_tot,QD^{(q)}.
  (b) High-precision bracketing (N = 65536 RQMC, m_pow=12, n_replicates=16) of
      R_crit*sqrt(sigma_0) crossing BOTH 2 ln 3 = 2.197225 and 2.15 ln 3 = 2.362017
      to <= +-0.01 precision for all 3 conventions, fix & exp, and internal-only +
      total (q=1, q=2), plus high-precision R=2.5 benchmark (>10 sigma_num margin).
  (c) Parameter sensitivity & error-propagation study:
      - c1: xi_0 = 0.185 +- 0.006 ({0.179, 0.185, 0.191}, Lambda_UV = 1/xi_0)
            and M_J = 0.1355 +- 0.0036 ({0.1319, 0.1355, 0.1391})
      - c2: Massless junction M_J = 0 with Lambda_UV in {0.5, 1.0, 2.0} * xi_0^{-1}
      - c3: Shared-xi vs i.i.d.-xi sensitivity at R in {2.0, 2.5, 3.0} for P_exp.
  (d) Model-Delta cavity-hollowing scale R_{Delta, hollow} at fixed ell/R = 0.35 and 0.45
      for both P_fix and P_exp using polyline-converged discretization (ds <= 0.14).

Supports incremental checkpointing by section via `--section {a,b,c1,c2,c3,d,all}`.
Outputs:
  /home/antigravity/phys_2026_001/experiments/prop2/prop2_results.json
"""

from __future__ import annotations

import os

# Prevent OpenBLAS/OMP thread oversubscription across worker processes
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure project root is on sys.path for read-only imports
PROJECT_ROOT = Path("/home/antigravity/phys_2026_001")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tomography import (
    DEFAULT_LAMBDA_UV,
    DEFAULT_MJ,
    DEFAULT_SIGMA0,
    DEFAULT_XI0,
    LN3,
    EnsembleY,
    RQMCConfig,
    arm_transverse_variance,
    build_delta_covariance,
    build_joint_covariance,
    build_single_string_covariance,
    estimate_delta_disk,
    estimate_qd_disk,
    evaluate_y_disk_probe,
    make_symmetric_triangle,
    sample_delta_ensemble,
    sample_qd_ensemble,
    sample_y_ensemble,
)
from vibrational.peschel_star import (
    DeltaTriangleModel,
    StarGraphModel,
    StringChainModel,
)

TWO_LN3 = 2.0 * LN3
THRESH_215 = 2.15 * LN3
THREE_LN3 = 3.0 * LN3

CONVENTIONS = ("prompt_4case", "exact_donnelly", "strict_core_zero")
ELL_FRACS = [0.25, 0.35, 0.42, 0.46, 0.485, 0.495]
MAIN_R_GRID = [
    0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0,
    2.2, 2.4, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0, 6.0,
]

OUT_DIR = PROJECT_ROOT / "experiments" / "prop2"
OUT_JSON = OUT_DIR / "prop2_results.json"


# ---------------------------------------------------------------------------
# Discretization & Statistical Helpers
# ---------------------------------------------------------------------------

def m_pts_y(R: float) -> int:
    """Choose odd M_pts for Model-Y arms so polyline step ds <= 0.12 (and >= 31)."""
    return max(31, int(math.ceil(R / 0.12)) | 1)


def m_pts_qd(R: float) -> int:
    """Choose odd M_pts for Model-QD (L = 1.5*R) so polyline step ds <= 0.12."""
    return max(31, int(math.ceil(1.5 * R / 0.12)) | 1)


def m_pts_delta(R: float, max_ds: float = 0.14) -> int:
    """Choose odd M_pts for Model-Delta (L = sqrt(3)*R) so ds <= max_ds (converged)."""
    L_edge = math.sqrt(3.0) * R
    return max(31, int(math.ceil(L_edge / max_ds)) | 1)


def rqmc_mean_stderr(vals: np.ndarray) -> Tuple[float, float]:
    """Exact RQMC mean and unbiased standard error across B replicates."""
    arr = np.asarray(vals, dtype=np.float64)
    B = arr.size
    m = float(np.mean(arr))
    if B <= 1:
        return m, 0.0
    se = float(np.std(arr, ddof=1) / math.sqrt(B))
    return m, se


def _channel_fractions(s_arr: np.ndarray) -> Dict[str, float]:
    n = s_arr.size
    return {
        "0": float(np.sum(s_arr < 0.5 * LN3)) / n,
        "2ln3": float(np.sum((s_arr >= 1.5 * LN3) & (s_arr < 2.5 * LN3))) / n,
        "3ln3": float(np.sum((s_arr >= 2.5 * LN3) & (s_arr < 3.5 * LN3))) / n,
        "4ln3_plus": float(np.sum(s_arr >= 3.5 * LN3)) / n,
    }


def save_results_atomic(results: Dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = OUT_JSON.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    os.replace(tmp_path, OUT_JSON)


def load_or_init_results() -> Dict[str, Any]:
    if OUT_JSON.exists():
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "metadata": {
            "campaign": "PHYS-2026-001 Proposition 2",
            "constants": {
                "sigma0": DEFAULT_SIGMA0,
                "M_J_default": DEFAULT_MJ,
                "M_J_err": 0.0036,
                "xi_0_default": DEFAULT_XI0,
                "xi_0_err": 0.006,
                "Lambda_UV_default": DEFAULT_LAMBDA_UV,
                "ln3": LN3,
                "two_ln3": TWO_LN3,
                "threshold_215_ln3": THRESH_215,
                "three_ln3": THREE_LN3,
                "strict_window_R_min": 4.0 * DEFAULT_XI0,
            },
            "conventions_description": {
                "prompt_4case": "PRIMARY (literal Sec. 2.4): Regime A <= 3 ln 3; Regime B -> 2 ln 3 if >=2 comps; Regime C capped at 2 ln 3.",
                "exact_donnelly": "Full multi-arm Donnelly edge-mode count in Regime C (uncapped).",
                "strict_core_zero": "Strictest lower bound: Regime B -> 0 AND Regime C capped at 2 ln 3.",
            },
        },
    }


def estimate_y_disk_all_conventions(
    ensemble: EnsembleY,
    x0: Sequence[float],
    ell: float,
) -> Dict[str, Any]:
    """Evaluate ALL THREE Model-Y conventions simultaneously on the EXACT SAME CRN ensemble."""
    B = ensemble.qmc.n_replicates
    N_rep = ensemble.qmc.n_per_replicate
    quarks = ensemble.model.geom.quarks
    x0_arr = np.asarray(x0, dtype=np.float64)

    ch_keys = ("0", "2ln3", "3ln3", "4ln3_plus")
    reg_keys = ("core_inside", "core_shell", "outside")

    rep_means = {c: np.empty(B, dtype=np.float64) for c in CONVENTIONS}
    rep_ch = {c: {k: np.empty(B, dtype=np.float64) for k in ch_keys} for c in CONVENTIONS}
    rep_reg_contrib = {c: {rk: np.empty(B, dtype=np.float64) for rk in reg_keys} for c in CONVENTIONS}
    rep_reg_probs = {rk: np.empty(B, dtype=np.float64) for rk in reg_keys}

    q_dists = np.linalg.norm(quarks - x0_arr[None, :], axis=1)
    all_out = bool(np.all(q_dists > ell))

    for b in range(B):
        res = evaluate_y_disk_probe(
            quarks,
            ensemble.x_J[b],
            ensemble.curves[b],
            ensemble.xi[b],
            x0=x0_arr,
            ell=ell,
            strict_core_shell_zero=False,
            method="exact_arcs",
        )
        s_exact = res.s_int
        if all_out:
            r_J = np.linalg.norm(ensemble.x_J[b] - x0_arr[None, :], axis=1)
            xi_max = np.max(ensemble.xi[b], axis=1)
            reg_A = (r_J + xi_max) < ell
            reg_B = (r_J < ell) & (~reg_A)
            reg_C = ~(reg_A | reg_B)
            s_prompt = np.where(reg_C, np.minimum(s_exact, TWO_LN3), s_exact)
            s_strict = np.where(reg_B, 0.0, s_prompt)
        else:
            reg_A = np.zeros(N_rep, dtype=bool)
            reg_B = np.zeros(N_rep, dtype=bool)
            reg_C = np.ones(N_rep, dtype=bool)
            s_prompt = s_exact
            s_strict = s_exact

        conv_arrays = {
            "prompt_4case": s_prompt,
            "exact_donnelly": s_exact,
            "strict_core_zero": s_strict,
        }

        rep_reg_probs["core_inside"][b] = float(np.mean(reg_A))
        rep_reg_probs["core_shell"][b] = float(np.mean(reg_B))
        rep_reg_probs["outside"][b] = float(np.mean(reg_C))

        for c, s_arr in conv_arrays.items():
            rep_means[c][b] = float(np.mean(s_arr))
            cf = _channel_fractions(s_arr)
            for k in ch_keys:
                rep_ch[c][k][b] = cf[k]
            rep_reg_contrib[c]["core_inside"][b] = float(np.sum(s_arr[reg_A])) / N_rep
            rep_reg_contrib[c]["core_shell"][b] = float(np.sum(s_arr[reg_B])) / N_rep
            rep_reg_contrib[c]["outside"][b] = float(np.sum(s_arr[reg_C])) / N_rep

    reg_probs_out = {}
    reg_stderrs_out = {}
    for rk in reg_keys:
        m, se = rqmc_mean_stderr(rep_reg_probs[rk])
        reg_probs_out[rk] = m
        reg_stderrs_out[rk] = se

    conventions_out: Dict[str, Any] = {}
    for c in CONVENTIONS:
        m, se = rqmc_mean_stderr(rep_means[c])
        ch_p = {}
        ch_e = {}
        for k in ch_keys:
            mk, ek = rqmc_mean_stderr(rep_ch[c][k])
            ch_p[k] = mk
            ch_e[k] = ek
        rc = {}
        for rk in reg_keys:
            mr, _ = rqmc_mean_stderr(rep_reg_contrib[c][rk])
            rc[rk] = mr
        conventions_out[c] = {
            "mean": m,
            "stderr": se,
            "channel_probs": ch_p,
            "channel_stderrs": ch_e,
            "regime_contribs": rc,
        }

    return {
        "ell": float(ell),
        "n_total": int(ensemble.qmc.n_total),
        "regime_probs": reg_probs_out,
        "regime_stderrs": reg_stderrs_out,
        "conventions": conventions_out,
    }


def compute_peschel_tsym(
    R: float,
    ell: float,
    a: float = DEFAULT_XI0,
    M_J: float = DEFAULT_MJ,
) -> Dict[str, Any]:
    """Compute exact Peschel vibrational entropies (q=1 and q=2) on T_sym(R)."""
    y_mod = StarGraphModel.symmetric(R=R, a=a, M_J=M_J, sigma_0=DEFAULT_SIGMA0)
    qd_mod = StringChainModel.qd_for_tsym(R=R, a=a, sigma_0=DEFAULT_SIGMA0)
    d_mod = DeltaTriangleModel.symmetric(R=R, a=a, sigma_delta=0.5 * DEFAULT_SIGMA0)

    y_q1 = y_mod.disk_entropy(center=(0.0, 0.0), ell=ell, q=1.0)
    y_q2 = y_mod.disk_entropy(center=(0.0, 0.0), ell=ell, q=2.0)
    qd_q1 = qd_mod.disk_entropy(center=(0.0, 0.0), ell=ell, q=1.0)
    qd_q2 = qd_mod.disk_entropy(center=(0.0, 0.0), ell=ell, q=2.0)
    dc_q1 = d_mod.disk_entropy(center=(0.0, 0.0), ell=ell, q=1.0)
    dc_q2 = d_mod.disk_entropy(center=(0.0, 0.0), ell=ell, q=2.0)
    de_q1 = d_mod.disk_entropy(center=(-0.5 * R, 0.0), ell=ell, q=1.0)
    de_q2 = d_mod.disk_entropy(center=(-0.5 * R, 0.0), ell=ell, q=2.0)

    return {
        "a_target": float(a),
        "N_per_arm_Y": int(y_mod.N_per_arm[0]),
        "a_eff_Y": float(y_mod.a_eff[0]),
        "n_dofs_V_Y": int(y_q1["n_dofs_V"]),
        "N_intervals_QD": int(qd_mod.N_intervals),
        "a_eff_QD": float(qd_mod.a_eff),
        "n_dofs_V_QD": int(qd_q1["n_dofs_V"]),
        "Y_q1": float(y_q1["entropy"]),
        "Y_q2": float(y_q2["entropy"]),
        "QD_q1": float(qd_q1["entropy"]),
        "QD_q2": float(qd_q2["entropy"]),
        "Delta_center_q1": float(dc_q1["entropy"]),
        "Delta_center_q2": float(dc_q2["entropy"]),
        "Delta_edge_q1": float(de_q1["entropy"]),
        "Delta_edge_q2": float(de_q2["entropy"]),
        "diff_Y_minus_QD_q1": float(y_q1["entropy"] - qd_q1["entropy"]),
        "diff_Y_minus_QD_q2": float(y_q2["entropy"] - qd_q2["entropy"]),
    }


def compute_peschel_y_only(
    R: float,
    ell: float,
    a: float = DEFAULT_XI0,
    M_J: float = DEFAULT_MJ,
) -> Dict[str, Any]:
    y_mod = StarGraphModel.symmetric(R=R, a=a, M_J=M_J, sigma_0=DEFAULT_SIGMA0)
    y_q1 = y_mod.disk_entropy(center=(0.0, 0.0), ell=ell, q=1.0)
    y_q2 = y_mod.disk_entropy(center=(0.0, 0.0), ell=ell, q=2.0)
    return {
        "N_per_arm_Y": int(y_mod.N_per_arm[0]),
        "a_eff_Y": float(y_mod.a_eff[0]),
        "n_dofs_V_Y": int(y_q1["n_dofs_V"]),
        "Y_q1": float(y_q1["entropy"]),
        "Y_q2": float(y_q2["entropy"]),
    }


def build_totals_and_diffs(
    y_res: Dict[str, Any],
    qd_mean: float,
    qd_stderr: float,
    vib: Dict[str, Any],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "QD_tot_q1": float(qd_mean + vib["QD_q1"]),
        "QD_tot_q2": float(qd_mean + vib["QD_q2"]),
        "QD_stderr": float(qd_stderr),
        "by_convention": {},
    }
    for c in CONVENTIONS:
        ym = y_res["conventions"][c]["mean"]
        ye = y_res["conventions"][c]["stderr"]
        diff_se = math.hypot(ye, qd_stderr)
        s_tot_1 = ym + vib["Y_q1"]
        s_tot_2 = ym + vib["Y_q2"]
        d_int = ym - qd_mean
        d_tot_1 = s_tot_1 - (qd_mean + vib["QD_q1"])
        d_tot_2 = s_tot_2 - (qd_mean + vib["QD_q2"])
        out["by_convention"][c] = {
            "Y_int": float(ym),
            "Y_stderr": float(ye),
            "Y_tot_q1": float(s_tot_1),
            "Y_tot_q2": float(s_tot_2),
            "Delta_int_Y_minus_QD": float(d_int),
            "Delta_tot_q1_Y_minus_QD": float(d_tot_1),
            "Delta_tot_q2_Y_minus_QD": float(d_tot_2),
            "Delta_stderr": float(diff_se),
            "z_margin_int_vs_2ln3": float((ym - TWO_LN3) / ye) if ye > 0 else float("nan"),
            "z_margin_int_vs_215ln3": float((ym - THRESH_215) / ye) if ye > 0 else float("nan"),
            "z_margin_int_Y_vs_QD": float(d_int / diff_se) if diff_se > 0 else float("nan"),
            "z_margin_tot_q1_Y_vs_QD": float(d_tot_1 / diff_se) if diff_se > 0 else float("nan"),
            "z_margin_tot_q2_Y_vs_QD": float(d_tot_2 / diff_se) if diff_se > 0 else float("nan"),
        }
    return out


# ---------------------------------------------------------------------------
# Section (a) Worker
# ---------------------------------------------------------------------------

def _worker_main_scan_point(args: Tuple[float, str, int]) -> Dict[str, Any]:
    R, xi_dist, seed_base = args
    t0 = time.perf_counter()
    xi0 = DEFAULT_XI0
    M_J = DEFAULT_MJ
    Lambda_UV = 1.0 / xi0

    m_pow = 11 if R <= 4.0 else 10
    qmc = RQMCConfig(m_pow=m_pow, n_replicates=16, seed=seed_base)

    geom = make_symmetric_triangle(R)
    M_y = m_pts_y(R)
    model_y = build_joint_covariance(
        geom, M_pts=M_y, sigma0=DEFAULT_SIGMA0, M_J=M_J, Lambda_UV=Lambda_UV
    )
    ens_y = sample_y_ensemble(model_y, xi0=xi0, xi_dist=xi_dist, xi_mode="iid", qmc=qmc)

    sigma_Jx_sq = float(model_y.Sigma_J[0, 0])
    sigma_Jy_sq = float(model_y.Sigma_J[1, 1])
    rms_eta_x = math.sqrt(sigma_Jx_sq)
    rms_eta_vec = math.sqrt(sigma_Jx_sq + sigma_Jy_sq)
    w_tot_sq, w_dir_sq, w_junc_sq = arm_transverse_variance(
        geom, 0, np.array([0.5 * R]), sigma0=DEFAULT_SIGMA0, M_J=M_J, Lambda_UV=Lambda_UV
    )

    window_open = (0.5 * R) > (2.0 * xi0)

    # Evaluate ell/R in ELL_FRACS subject to ell > 2*xi_0; when window is closed (R=0.6),
    # still evaluate 0.495*R for continuous reference & explicitly flag window_open=False.
    fracs_to_eval = [f for f in ELL_FRACS if f * R > 2.0 * xi0]
    if not fracs_to_eval:
        fracs_to_eval = [0.495]

    ell_scan: List[Dict[str, Any]] = []
    for frac in fracs_to_eval:
        ell = frac * R
        in_window = (ell > 2.0 * xi0) and (ell < 0.5 * R)
        y_ev = estimate_y_disk_all_conventions(ens_y, (0.0, 0.0), ell)
        y_ev["ell_over_R"] = float(frac)
        y_ev["in_strict_window"] = bool(in_window)
        ell_scan.append(y_ev)

    best_prompt = max(ell_scan, key=lambda e: e["conventions"]["prompt_4case"]["mean"])
    best_exact = max(ell_scan, key=lambda e: e["conventions"]["exact_donnelly"]["mean"])
    best_strict = max(ell_scan, key=lambda e: e["conventions"]["strict_core_zero"]["mean"])
    opt_entry = best_prompt
    opt_by_conv = {
        "prompt_4case": best_prompt["ell_over_R"],
        "exact_donnelly": best_exact["ell_over_R"],
        "strict_core_zero": best_strict["ell_over_R"],
    }

    ell_star = opt_entry["ell"]
    ell_star_frac = opt_entry["ell_over_R"]

    # Model-QD at (0, 0) with diquark at (-R/2, 0), quark at (R, 0)
    p_dq, p_q = geom.qd_endpoints(diquark_pair=(1, 2))
    model_qd = build_single_string_covariance(
        p_dq, p_q, M_pts=m_pts_qd(R), sigma0=DEFAULT_SIGMA0, Lambda_UV=Lambda_UV
    )
    ens_qd = sample_qd_ensemble(
        model_qd, xi0=xi0, xi_dist=xi_dist,
        qmc=RQMCConfig(m_pow=m_pow, n_replicates=16, seed=seed_base + 10000),
    )
    qd_est = estimate_qd_disk(ens_qd, (0.0, 0.0), ell_star)

    # Model-Delta at (0, 0) AND edge midpoint (-R/2, 0), both fundamental & half_weight
    model_delta = build_delta_covariance(
        geom, M_pts=m_pts_delta(R, max_ds=0.14), sigma0=DEFAULT_SIGMA0, Lambda_UV=Lambda_UV
    )
    ens_delta = sample_delta_ensemble(
        model_delta, xi0=xi0, xi_dist=xi_dist, xi_mode="iid",
        qmc=RQMCConfig(m_pow=m_pow, n_replicates=16, seed=seed_base + 20000),
    )
    dc_fund = estimate_delta_disk(ens_delta, (0.0, 0.0), ell_star, color_convention="fundamental")
    de_fund = estimate_delta_disk(ens_delta, (-0.5 * R, 0.0), ell_star, color_convention="fundamental")

    vib = compute_peschel_tsym(R=R, ell=ell_star, a=xi0, M_J=M_J)
    totals = build_totals_and_diffs(opt_entry, qd_est.mean, qd_est.stderr, vib)

    elapsed = time.perf_counter() - t0
    return {
        "R": float(R),
        "xi_dist": xi_dist,
        "n_total": int(qmc.n_total),
        "M_pts_Y": int(M_y),
        "window_open": bool(window_open),
        "window_bounds": [2.0 * xi0, 0.5 * R],
        "ell_star": float(ell_star),
        "ell_star_over_R": float(ell_star_frac),
        "opt_ell_over_R_by_convention": opt_by_conv,
        "junction_jitter": {
            "rms_eta_x": float(rms_eta_x),
            "rms_eta_vec": float(rms_eta_vec),
            "var_eta_x": float(sigma_Jx_sq),
            "mid_arm_w_total": float(math.sqrt(w_tot_sq[0])),
            "mid_arm_w_dir": float(math.sqrt(w_dir_sq[0])),
            "mid_arm_w_junc": float(math.sqrt(w_junc_sq[0])),
        },
        "model_Y_at_ell_star": opt_entry,
        "model_Y_ell_scan": ell_scan,
        "model_QD_center": {
            "mean": float(qd_est.mean),
            "stderr": float(qd_est.stderr),
            "n_total": int(qd_est.n_total),
        },
        "model_Delta_center": {
            "fundamental": {"mean": float(dc_fund.mean), "stderr": float(dc_fund.stderr)},
            "half_weight": {"mean": float(0.5 * dc_fund.mean), "stderr": float(0.5 * dc_fund.stderr)},
        },
        "model_Delta_edge_midpoint": {
            "fundamental": {"mean": float(de_fund.mean), "stderr": float(de_fund.stderr)},
            "half_weight": {"mean": float(0.5 * de_fund.mean), "stderr": float(0.5 * de_fund.stderr)},
        },
        "peschel_vibrational": vib,
        "totals_and_diffs": totals,
        "elapsed_sec": float(elapsed),
    }


# ---------------------------------------------------------------------------
# Parallel Batch Bracketing Engine for Model-Y R_crit
# ---------------------------------------------------------------------------

def _eval_y_point_standalone(args: Tuple[float, str, float, float, float, float, str, int, int, int, bool]) -> Dict[str, Any]:
    (R, xi_dist, xi0, M_J, Lambda_UV, ell_frac, xi_mode, m_pow, n_rep, seed, include_vib) = args
    geom = make_symmetric_triangle(R)
    M_y = m_pts_y(R)
    model_y = build_joint_covariance(
        geom, M_pts=M_y, sigma0=DEFAULT_SIGMA0, M_J=M_J, Lambda_UV=Lambda_UV
    )
    qmc = RQMCConfig(m_pow=m_pow, n_replicates=n_rep, seed=seed)
    ens_y = sample_y_ensemble(model_y, xi0=xi0, xi_dist=xi_dist, xi_mode=xi_mode, qmc=qmc)
    ell = ell_frac * R
    ev = estimate_y_disk_all_conventions(ens_y, (0.0, 0.0), ell)
    ev["R"] = float(R)
    ev["ell_over_R"] = float(ell_frac)
    ev["rms_eta_x"] = float(math.sqrt(model_y.Sigma_J[0, 0]))
    ev["rms_eta_vec"] = float(math.sqrt(model_y.Sigma_J[0, 0] + model_y.Sigma_J[1, 1]))
    if include_vib:
        ev["vib"] = compute_peschel_y_only(R=R, ell=ell, a=xi0, M_J=M_J)
    return ev


def extract_observable(ev: Dict[str, Any], conv: str, obs: str) -> Tuple[float, float]:
    m = ev["conventions"][conv]["mean"]
    se = ev["conventions"][conv]["stderr"]
    if obs == "internal":
        return m, se
    elif obs == "total_q1":
        return m + ev["vib"]["Y_q1"], se
    elif obs == "total_q2":
        return m + ev["vib"]["Y_q2"], se
    else:
        raise ValueError(f"Unknown obs={obs!r}")


class ParallelYCache:
    """Thread/process-batch memoized CRN Model-Y evaluator."""

    def __init__(
        self,
        xi_dist: str,
        xi0: float = DEFAULT_XI0,
        M_J: float = DEFAULT_MJ,
        Lambda_UV: Optional[float] = None,
        ell_frac: float = 0.495,
        xi_mode: str = "iid",
        m_pow: int = 12,
        n_rep: int = 16,
        seed: int = 2026300,
        include_vib: bool = True,
    ) -> None:
        self.xi_dist = xi_dist
        self.xi0 = float(xi0)
        self.M_J = float(M_J)
        self.Lambda_UV = float(Lambda_UV if Lambda_UV is not None else 1.0 / xi0)
        self.ell_frac = float(ell_frac)
        self.xi_mode = xi_mode
        self.m_pow = int(m_pow)
        self.n_rep = int(n_rep)
        self.seed = int(seed)
        self.include_vib = bool(include_vib)
        self.cache: Dict[int, Dict[str, Any]] = {}

    @staticmethod
    def _key(R: float) -> int:
        return int(round(R * 10000.0))

    def has(self, R: float) -> bool:
        return self._key(round(float(R), 4)) in self.cache

    def get(self, R: float) -> Dict[str, Any]:
        return self.cache[self._key(round(float(R), 4))]

    def ensure_many(self, R_list: Sequence[float], pool: ProcessPoolExecutor) -> None:
        todo_args = []
        todo_keys = []
        seen = set()
        for R in R_list:
            rq = round(float(R), 4)
            k = self._key(rq)
            if k not in self.cache and k not in seen:
                seen.add(k)
                todo_keys.append(k)
                todo_args.append((
                    rq, self.xi_dist, self.xi0, self.M_J, self.Lambda_UV,
                    self.ell_frac, self.xi_mode, self.m_pow, self.n_rep,
                    self.seed, self.include_vib,
                ))
        if not todo_args:
            return
        for k, res in zip(todo_keys, pool.map(_eval_y_point_standalone, todo_args)):
            self.cache[k] = res


def parallel_bracket_targets(
    cache: ParallelYCache,
    targets: List[Tuple[str, str, str, float, float, float]],
    pool: ProcessPoolExecutor,
    tol: float = 0.012,
    R_min_floor: float = 0.50,
    R_max_ceil: float = 10.0,
) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    """Bracket many (conv, obs, tname, threshold, R_lo_init, R_hi_init) targets in parallel rounds."""
    # Active state per target
    state: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for conv, obs, tname, thresh, rlo, rhi in targets:
        state[(conv, obs, tname)] = {
            "conv": conv,
            "obs": obs,
            "tname": tname,
            "thresh": thresh,
            "R_lo": round(max(R_min_floor, rlo), 4),
            "R_hi": round(min(R_max_ceil, rhi), 4),
            "done": False,
            "status": "active",
        }

    # Phase 1: Expand brackets if needed (parallel rounds)
    for _ in range(8):
        needed = set()
        for st in state.values():
            if not st["done"]:
                needed.add(st["R_lo"])
                needed.add(st["R_hi"])
        cache.ensure_many(sorted(needed), pool)

        any_expanded = False
        for st in state.values():
            if st["done"]:
                continue
            v_lo, _ = extract_observable(cache.get(st["R_lo"]), st["conv"], st["obs"])
            v_hi, _ = extract_observable(cache.get(st["R_hi"]), st["conv"], st["obs"])
            if v_lo >= st["thresh"]:
                if st["R_lo"] <= R_min_floor + 1e-6:
                    st["done"] = True
                    st["status"] = "below_floor"
                else:
                    st["R_hi"] = st["R_lo"]
                    st["R_lo"] = round(max(R_min_floor, st["R_lo"] - 0.25), 4)
                    any_expanded = True
            elif v_hi <= st["thresh"]:
                if st["R_hi"] >= R_max_ceil - 1e-6:
                    st["done"] = True
                    st["status"] = "above_ceil"
                else:
                    st["R_lo"] = st["R_hi"]
                    st["R_hi"] = round(min(R_max_ceil, st["R_hi"] + 0.50), 4)
                    any_expanded = True
        if not any_expanded:
            break

    # Phase 2: Parallel bisection rounds
    for _ in range(12):
        mids_map: Dict[Tuple[str, str, str], float] = {}
        needed = set()
        for key, st in state.items():
            if st["done"]:
                continue
            if (st["R_hi"] - st["R_lo"]) <= tol:
                st["done"] = True
                st["status"] = "bracketed"
                continue
            r_mid = round(0.5 * (st["R_lo"] + st["R_hi"]), 4)
            if r_mid <= st["R_lo"] or r_mid >= st["R_hi"]:
                st["done"] = True
                st["status"] = "bracketed"
                continue
            mids_map[key] = r_mid
            needed.add(r_mid)
        if not needed:
            break
        cache.ensure_many(sorted(needed), pool)
        for key, r_mid in mids_map.items():
            st = state[key]
            v_mid, _ = extract_observable(cache.get(r_mid), st["conv"], st["obs"])
            if v_mid < st["thresh"]:
                st["R_lo"] = r_mid
            else:
                st["R_hi"] = r_mid

    # Phase 3: Check if any bracket needs wider slope points (parallel batch)
    slope_points_needed = set()
    slope_map: Dict[Tuple[str, str, str], Tuple[float, float]] = {}
    for key, st in state.items():
        if st["status"] != "bracketed":
            continue
        ev_lo = cache.get(st["R_lo"])
        ev_hi = cache.get(st["R_hi"])
        v_lo, se_lo = extract_observable(ev_lo, st["conv"], st["obs"])
        v_hi, se_hi = extract_observable(ev_hi, st["conv"], st["obs"])
        lattice_step = (
            st["obs"] != "internal"
            and "vib" in ev_lo and "vib" in ev_hi
            and ev_lo["vib"]["N_per_arm_Y"] != ev_hi["vib"]["N_per_arm_Y"]
        )
        if (v_hi - v_lo) < 4.0 * math.hypot(se_lo, se_hi) and not lattice_step:
            r_mid = 0.5 * (st["R_lo"] + st["R_hi"])
            rw_lo = round(max(R_min_floor, r_mid - 0.04), 4)
            rw_hi = round(min(R_max_ceil, r_mid + 0.04), 4)
            slope_map[key] = (rw_lo, rw_hi)
            slope_points_needed.add(rw_lo)
            slope_points_needed.add(rw_hi)
    if slope_points_needed:
        cache.ensure_many(sorted(slope_points_needed), pool)

    # Assemble final outputs
    results: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    R_win = 4.0 * cache.xi0
    for key, st in state.items():
        if st["status"] == "below_floor":
            v0, se0 = extract_observable(cache.get(st["R_lo"]), st["conv"], st["obs"])
            results[key] = {
                "status": "below_floor",
                "R_floor": st["R_lo"],
                "val_at_floor": v0,
                "stderr_at_floor": se0,
                "threshold": st["thresh"],
            }
            continue
        if st["status"] == "above_ceil":
            v1, se1 = extract_observable(cache.get(st["R_hi"]), st["conv"], st["obs"])
            results[key] = {
                "status": "above_ceil",
                "R_ceil": st["R_hi"],
                "val_at_ceil": v1,
                "stderr_at_ceil": se1,
                "threshold": st["thresh"],
            }
            continue

        R_lo, R_hi = st["R_lo"], st["R_hi"]
        ev_lo = cache.get(R_lo)
        ev_hi = cache.get(R_hi)
        v_lo, se_lo = extract_observable(ev_lo, st["conv"], st["obs"])
        v_hi, se_hi = extract_observable(ev_hi, st["conv"], st["obs"])
        lattice_step = (
            st["obs"] != "internal"
            and "vib" in ev_lo and "vib" in ev_hi
            and ev_lo["vib"]["N_per_arm_Y"] != ev_hi["vib"]["N_per_arm_Y"]
        )
        dv = v_hi - v_lo
        dR = R_hi - R_lo
        w = (st["thresh"] - v_lo) / dv if dv > 1e-12 else 0.5
        w = max(0.0, min(1.0, w))
        R_crit = R_lo + w * dR
        slope = dv / dR if dR > 1e-12 else float("inf")
        if key in slope_map:
            rw_lo, rw_hi = slope_map[key]
            vw_lo, _ = extract_observable(cache.get(rw_lo), st["conv"], st["obs"])
            vw_hi, _ = extract_observable(cache.get(rw_hi), st["conv"], st["obs"])
            slope_eff = (vw_hi - vw_lo) / max(rw_hi - rw_lo, 1e-9)
        else:
            slope_eff = slope

        se_cross = math.sqrt(((1.0 - w) * se_lo) ** 2 + (w * se_hi) ** 2)
        sigma_R_num = se_cross / max(abs(slope_eff), 1e-6)
        out = {
            "status": "bracketed",
            "R_crit": float(R_crit),
            "sigma_R_num": float(sigma_R_num),
            "bracket": [float(R_lo), float(R_hi)],
            "bracket_half_width": float(0.5 * dR),
            "val_lo": float(v_lo),
            "stderr_lo": float(se_lo),
            "val_hi": float(v_hi),
            "stderr_hi": float(se_hi),
            "slope_dS_dR": float(slope_eff),
            "threshold": float(st["thresh"]),
            "in_strict_window": bool(R_crit > R_win),
            "lattice_step_crossing": bool(lattice_step),
        }
        if lattice_step:
            out["N_per_arm_lo_hi"] = [ev_lo["vib"]["N_per_arm_Y"], ev_hi["vib"]["N_per_arm_Y"]]
            out["R_step_exact"] = float((ev_lo["vib"]["N_per_arm_Y"] + 0.5) * cache.xi0)
        results[key] = out

    return results


def initial_bracket_from_scan(
    scan_list: List[Dict[str, Any]],
    conv: str,
    obs: str,
    threshold: float,
) -> Tuple[float, float]:
    pairs = []
    for rec in scan_list:
        R = rec["R"]
        if obs == "internal":
            v = rec["model_Y_at_ell_star"]["conventions"][conv]["mean"]
        elif obs == "total_q1":
            v = rec["totals_and_diffs"]["by_convention"][conv]["Y_tot_q1"]
        elif obs == "total_q2":
            v = rec["totals_and_diffs"]["by_convention"][conv]["Y_tot_q2"]
        else:
            raise ValueError(obs)
        pairs.append((R, v))
    pairs.sort(key=lambda x: x[0])
    for i in range(len(pairs) - 1):
        if pairs[i][1] < threshold <= pairs[i + 1][1]:
            return pairs[i][0], pairs[i + 1][0]
    if pairs[0][1] >= threshold:
        return max(0.50, pairs[0][0] - 0.2), pairs[0][0]
    return pairs[-1][0], pairs[-1][0] + 1.0


# ---------------------------------------------------------------------------
# Section (d) Worker & Driver: Model-Delta Cavity Hollowing
# ---------------------------------------------------------------------------

def _eval_delta_hollow_point(args: Tuple[float, float, str, int, int, int]) -> Dict[str, Any]:
    R, ell_frac, xi_dist, m_pow, n_rep, seed = args
    t0 = time.perf_counter()
    xi0 = DEFAULT_XI0
    Lambda_UV = 1.0 / xi0
    geom = make_symmetric_triangle(R)
    M_d = m_pts_delta(R, max_ds=0.14)
    model_d = build_delta_covariance(
        geom, M_pts=M_d, sigma0=DEFAULT_SIGMA0, Lambda_UV=Lambda_UV
    )
    qmc = RQMCConfig(m_pow=m_pow, n_replicates=n_rep, seed=seed)
    ens_d = sample_delta_ensemble(model_d, xi0=xi0, xi_dist=xi_dist, xi_mode="iid", qmc=qmc)
    ell = ell_frac * R
    sc = estimate_delta_disk(ens_d, (0.0, 0.0), ell, color_convention="fundamental")
    sm = estimate_delta_disk(ens_d, (-0.5 * R, 0.0), ell, color_convention="fundamental")

    diff_reps = sc.replicate_means - sm.replicate_means
    diff_mean, diff_se = rqmc_mean_stderr(diff_reps)

    L_edge = math.sqrt(3.0) * R
    N_max = max(1, int(round(Lambda_UV * L_edge / math.pi)))
    n_odd = np.arange(1, N_max + 1, 2, dtype=np.float64)
    w_delta_mid = math.sqrt(float(np.sum(1.0 / n_odd)) / (0.5 * DEFAULT_SIGMA0 * math.pi))
    gap = (0.5 - ell_frac) * R

    return {
        "R": float(R),
        "ell_over_R": float(ell_frac),
        "ell": float(ell),
        "gap_inradius_minus_ell": float(gap),
        "w_delta_mid": float(w_delta_mid),
        "gap_over_w_delta": float(gap / w_delta_mid),
        "M_pts_delta": int(M_d),
        "ds_delta": float(L_edge / (M_d + 1)),
        "n_total": int(qmc.n_total),
        "center_fundamental": {"mean": float(sc.mean), "stderr": float(sc.stderr)},
        "edge_fundamental": {"mean": float(sm.mean), "stderr": float(sm.stderr)},
        "center_half_weight": {"mean": float(0.5 * sc.mean), "stderr": float(0.5 * sc.stderr)},
        "edge_half_weight": {"mean": float(0.5 * sm.mean), "stderr": float(0.5 * sm.stderr)},
        "diff_center_minus_edge_fundamental": {"mean": float(diff_mean), "stderr": float(diff_se)},
        "diff_center_minus_edge_half_weight": {"mean": float(0.5 * diff_mean), "stderr": float(0.5 * diff_se)},
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def run_section_a(results: Dict[str, Any], pool: ProcessPoolExecutor, dists: Sequence[str] = ("fix", "exp")) -> None:
    print(f"\n=== Section (a): Main Symmetric Scan T_sym(R) [dists={list(dists)}] ===", flush=True)
    t_a = time.perf_counter()
    sec = results.setdefault("section_a_main_scan", {
        "R_grid": MAIN_R_GRID,
        "ell_over_R_grid": ELL_FRACS,
        "fix": [],
        "exp": [],
    })
    existing = {
        d: {round(r["R"], 4): r for r in sec.get(d, [])}
        for d in ("fix", "exp")
    }

    tasks_a = []
    for xi_dist in dists:
        idx_d = 0 if xi_dist == "fix" else 1
        for idx_r, R in enumerate(MAIN_R_GRID):
            if round(R, 4) in existing[xi_dist]:
                continue
            seed = 2026100 + idx_d * 1000 + idx_r * 17
            tasks_a.append((R, xi_dist, seed))

    if not tasks_a:
        print("  All requested Section (a) points already cached.", flush=True)
        return

    futs = {pool.submit(_worker_main_scan_point, t): t for t in tasks_a}
    done_cnt = 0
    for fut in as_completed(futs):
        rec = fut.result()
        done_cnt += 1
        d = rec["xi_dist"]
        existing[d][round(rec["R"], 4)] = rec
        sec[d] = sorted(existing[d].values(), key=lambda r: r["R"])
        save_results_atomic(results)
        yc = rec["model_Y_at_ell_star"]["conventions"]
        print(
            f"  [{done_cnt:2d}/{len(tasks_a)}] R={rec['R']:4.2f} ({d:3s}) "
            f"prompt={yc['prompt_4case']['mean']:.4f}+/-{yc['prompt_4case']['stderr']:.4f} "
            f"exact={yc['exact_donnelly']['mean']:.4f} strict={yc['strict_core_zero']['mean']:.4f} "
            f"QD={rec['model_QD_center']['mean']:.4f} ({rec['elapsed_sec']:.1f}s)",
            flush=True,
        )

    sec["elapsed_sec"] = float(sec.get("elapsed_sec", 0.0) + (time.perf_counter() - t_a))
    save_results_atomic(results)
    print(f"Section (a) {list(dists)} saved ({time.perf_counter() - t_a:.1f}s).", flush=True)


def run_section_b(results: Dict[str, Any], pool: ProcessPoolExecutor, dists: Sequence[str] = ("fix", "exp")) -> None:
    print(f"\n=== Section (b): High-Precision R_crit Bracketing & R=2.5 Benchmark (N=65536) [dists={list(dists)}] ===", flush=True)
    t_b = time.perf_counter()
    scan_by_dist = {
        "fix": results["section_a_main_scan"]["fix"],
        "exp": results["section_a_main_scan"]["exp"],
    }
    sec = results.setdefault("section_b_high_precision_rcrit", {
        "n_total": 65536,
        "ell_over_R": 0.495,
        "R25_benchmark": {},
        "R_crit": {},
        "n_unique_65k_evals": {},
    })

    thresholds = [("2ln3", TWO_LN3), ("2.15ln3", THRESH_215)]
    observables = ("internal", "total_q1", "total_q2")

    for xi_dist in dists:
        seed_y = 2026300 if xi_dist == "fix" else 2026350
        cache = ParallelYCache(xi_dist, m_pow=12, n_rep=16, seed=seed_y, include_vib=True)
        cache.ensure_many([2.50], pool)
        ev25 = cache.get(2.50)

        geom25 = make_symmetric_triangle(2.50)
        p_dq, p_q = geom25.qd_endpoints(diquark_pair=(1, 2))
        mod_qd25 = build_single_string_covariance(
            p_dq, p_q, M_pts=m_pts_qd(2.50), sigma0=DEFAULT_SIGMA0, Lambda_UV=DEFAULT_LAMBDA_UV
        )
        ens_qd25 = sample_qd_ensemble(
            mod_qd25, xi0=DEFAULT_XI0, xi_dist=xi_dist,
            qmc=RQMCConfig(m_pow=12, n_replicates=16, seed=2026390 + (0 if xi_dist == "fix" else 1)),
        )
        qd25 = estimate_qd_disk(ens_qd25, (0.0, 0.0), 0.495 * 2.50)
        vib25 = compute_peschel_tsym(R=2.50, ell=0.495 * 2.50, a=DEFAULT_XI0, M_J=DEFAULT_MJ)
        tots25 = build_totals_and_diffs(ev25, qd25.mean, qd25.stderr, vib25)
        sec["R25_benchmark"][xi_dist] = {
            "R": 2.50,
            "ell": 0.495 * 2.50,
            "n_total": 65536,
            "model_Y": ev25,
            "model_QD_center": {"mean": float(qd25.mean), "stderr": float(qd25.stderr)},
            "peschel_vibrational": vib25,
            "totals_and_diffs": tots25,
        }
        print(f"\n  R = 2.50 Benchmark (N=65536, {xi_dist}):", flush=True)
        for c in CONVENTIONS:
            tc = tots25["by_convention"][c]
            print(
                f"    {c:17s}: S_int={tc['Y_int']:.5f}+/-{tc['Y_stderr']:.5f} "
                f"(vs 2.15ln3: {tc['z_margin_int_vs_215ln3']:+.1f} sigma; vs 2ln3: {tc['z_margin_int_vs_2ln3']:+.1f} sigma) | "
                f"S_tot1={tc['Y_tot_q1']:.5f} (dS_tot1={tc['Delta_tot_q1_Y_minus_QD']:+.5f}, {tc['z_margin_tot_q1_Y_vs_QD']:+.1f} sigma)",
                flush=True,
            )

        print(f"\n  Parallel bracketing for {xi_dist} (N=65536)...", flush=True)
        targets = []
        for conv in CONVENTIONS:
            for obs in observables:
                for tname, tval in thresholds:
                    rlo, rhi = initial_bracket_from_scan(scan_by_dist[xi_dist], conv, obs, tval)
                    targets.append((conv, obs, tname, tval, rlo, rhi))
        res_map = parallel_bracket_targets(cache, targets, pool, tol=0.012)
        sec["R_crit"][xi_dist] = {}
        for conv in CONVENTIONS:
            sec["R_crit"][xi_dist][conv] = {}
            for obs in observables:
                sec["R_crit"][xi_dist][conv][obs] = {}
                for tname, _ in thresholds:
                    br = res_map[(conv, obs, tname)]
                    sec["R_crit"][xi_dist][conv][obs][tname] = br
                    if br["status"] == "bracketed":
                        step = " [STEP]" if br["lattice_step_crossing"] else ""
                        print(
                            f"    [{xi_dist:3s}|{conv:16s}|{obs:8s}|{tname:7s}] = "
                            f"{br['R_crit']:.4f} +/- {br['sigma_R_num']:.4f} "
                            f"[{br['bracket'][0]:.4f}, {br['bracket'][1]:.4f}]{step}",
                            flush=True,
                        )
                    else:
                        print(f"    [{xi_dist:3s}|{conv:16s}|{obs:8s}|{tname:7s}] -> {br['status']}", flush=True)
        sec["n_unique_65k_evals"][xi_dist] = len(cache.cache)
        save_results_atomic(results)

    sec["elapsed_sec"] = float(sec.get("elapsed_sec", 0.0) + (time.perf_counter() - t_b))
    save_results_atomic(results)
    print(f"Section (b) {list(dists)} saved ({time.perf_counter() - t_b:.1f}s).", flush=True)


def run_section_c1(results: Dict[str, Any], pool: ProcessPoolExecutor, dists: Sequence[str] = ("fix", "exp")) -> None:
    print(f"\n=== Section (c1): xi_0 and M_J Error Propagation (N=65536 CRN) [dists={list(dists)}] ===", flush=True)
    t_c1 = time.perf_counter()
    r25_bench = results["section_b_high_precision_rcrit"]["R25_benchmark"]
    r_crit_table = results["section_b_high_precision_rcrit"]["R_crit"]
    thresholds = [("2ln3", TWO_LN3), ("2.15ln3", THRESH_215)]

    param_variants = [
        ("xi0_low", 0.179, DEFAULT_MJ),
        ("xi0_high", 0.191, DEFAULT_MJ),
        ("MJ_low", DEFAULT_XI0, 0.1319),
        ("MJ_high", DEFAULT_XI0, 0.1391),
    ]

    c1_results = results.setdefault("section_c_sensitivity", {}).setdefault("c1_xi0_MJ_error_propagation", {
        "baseline": {
            "xi0": DEFAULT_XI0,
            "M_J": DEFAULT_MJ,
            "Lambda_UV": DEFAULT_LAMBDA_UV,
            "R25": {},
            "R_crit_internal": {},
        },
        "variants": {},
        "error_budget": {},
    })

    for d in dists:
        c1_results["baseline"]["R25"][d] = {
            "rms_eta_x": r25_bench[d]["model_Y"]["rms_eta_x"],
            "conventions": {
                c: {
                    "mean": r25_bench[d]["model_Y"]["conventions"][c]["mean"],
                    "stderr": r25_bench[d]["model_Y"]["conventions"][c]["stderr"],
                    "tot_q1": r25_bench[d]["totals_and_diffs"]["by_convention"][c]["Y_tot_q1"],
                    "tot_q2": r25_bench[d]["totals_and_diffs"]["by_convention"][c]["Y_tot_q2"],
                }
                for c in CONVENTIONS
            },
        }
        c1_results["baseline"]["R_crit_internal"][d] = {
            c: r_crit_table[d][c]["internal"] for c in CONVENTIONS
        }

    for vname, xi0_v, mj_v in param_variants:
        lam_v = 1.0 / xi0_v
        v_rec = c1_results["variants"].setdefault(vname, {
            "xi0": xi0_v, "M_J": mj_v, "Lambda_UV": lam_v,
        })
        for xi_dist in dists:
            if xi_dist in v_rec and v_rec[xi_dist]:
                print(f"  {vname:8s} ({xi_dist:3s}): already cached.", flush=True)
                continue
            seed_v = 2026300 if xi_dist == "fix" else 2026350
            cache_v = ParallelYCache(
                xi_dist, xi0=xi0_v, M_J=mj_v, Lambda_UV=lam_v,
                ell_frac=0.495, m_pow=12, n_rep=16, seed=seed_v, include_vib=True,
            )
            cache_v.ensure_many([2.50], pool)
            targets = []
            for c in CONVENTIONS:
                for tname, tval in thresholds:
                    r0 = r_crit_table[xi_dist][c]["internal"][tname]["R_crit"]
                    targets.append((c, "internal", tname, tval, max(0.80, r0 - 0.14), r0 + 0.14))
            res_map = parallel_bracket_targets(cache_v, targets, pool, tol=0.012)

            ev25_v = cache_v.get(2.50)
            rc_v = {
                c: {tname: res_map[(c, "internal", tname)] for tname, _ in thresholds}
                for c in CONVENTIONS
            }
            v_rec[xi_dist] = {
                "R25": {
                    "rms_eta_x": ev25_v["rms_eta_x"],
                    "vib_Y_q1": ev25_v["vib"]["Y_q1"],
                    "vib_Y_q2": ev25_v["vib"]["Y_q2"],
                    "conventions": {
                        c: {
                            "mean": ev25_v["conventions"][c]["mean"],
                            "stderr": ev25_v["conventions"][c]["stderr"],
                            "tot_q1": ev25_v["conventions"][c]["mean"] + ev25_v["vib"]["Y_q1"],
                            "tot_q2": ev25_v["conventions"][c]["mean"] + ev25_v["vib"]["Y_q2"],
                        }
                        for c in CONVENTIONS
                    },
                },
                "R_crit_internal": rc_v,
            }
            save_results_atomic(results)
            print(
                f"  {vname:8s} ({xi_dist:3s}): S_prompt(2.5)={ev25_v['conventions']['prompt_4case']['mean']:.5f}, "
                f"R_crit_prompt(2ln3)={rc_v['prompt_4case']['2ln3']['R_crit']:.4f}, "
                f"R_crit_prompt(2.15ln3)={rc_v['prompt_4case']['2.15ln3']['R_crit']:.4f}",
                flush=True,
            )

    for xi_dist in dists:
        c1_results["error_budget"][xi_dist] = {}
        for c in CONVENTIONS:
            s0 = c1_results["baseline"]["R25"][xi_dist]["conventions"][c]["mean"]
            s_num = c1_results["baseline"]["R25"][xi_dist]["conventions"][c]["stderr"]
            s_xlo = c1_results["variants"]["xi0_low"][xi_dist]["R25"]["conventions"][c]["mean"]
            s_xhi = c1_results["variants"]["xi0_high"][xi_dist]["R25"]["conventions"][c]["mean"]
            s_mlo = c1_results["variants"]["MJ_low"][xi_dist]["R25"]["conventions"][c]["mean"]
            s_mhi = c1_results["variants"]["MJ_high"][xi_dist]["R25"]["conventions"][c]["mean"]
            ds_xi = 0.5 * abs(s_xhi - s_xlo)
            ds_mj = 0.5 * abs(s_mhi - s_mlo)
            ds_tot = math.sqrt(ds_xi**2 + ds_mj**2 + s_num**2)

            rc_eb = {}
            for tname, _ in thresholds:
                r0 = c1_results["baseline"]["R_crit_internal"][xi_dist][c][tname]["R_crit"]
                r_num = c1_results["baseline"]["R_crit_internal"][xi_dist][c][tname]["sigma_R_num"]
                r_xlo = c1_results["variants"]["xi0_low"][xi_dist]["R_crit_internal"][c][tname]["R_crit"]
                r_xhi = c1_results["variants"]["xi0_high"][xi_dist]["R_crit_internal"][c][tname]["R_crit"]
                r_mlo = c1_results["variants"]["MJ_low"][xi_dist]["R_crit_internal"][c][tname]["R_crit"]
                r_mhi = c1_results["variants"]["MJ_high"][xi_dist]["R_crit_internal"][c][tname]["R_crit"]
                dr_xi = 0.5 * abs(r_xhi - r_xlo)
                dr_mj = 0.5 * abs(r_mhi - r_mlo)
                dr_tot = math.sqrt(dr_xi**2 + dr_mj**2 + r_num**2)
                rc_eb[tname] = {
                    "R_crit_central": float(r0),
                    "R_xi0_low": float(r_xlo),
                    "R_xi0_high": float(r_xhi),
                    "R_MJ_low": float(r_mlo),
                    "R_MJ_high": float(r_mhi),
                    "err_xi0": float(dr_xi),
                    "err_MJ": float(dr_mj),
                    "err_num": float(r_num),
                    "err_total_quad": float(dr_tot),
                    "band_68": [float(r0 - dr_tot), float(r0 + dr_tot)],
                }
            c1_results["error_budget"][xi_dist][c] = {
                "S_int_R25": {
                    "central": float(s0),
                    "S_xi0_low": float(s_xlo),
                    "S_xi0_high": float(s_xhi),
                    "S_MJ_low": float(s_mlo),
                    "S_MJ_high": float(s_mhi),
                    "err_xi0": float(ds_xi),
                    "err_MJ": float(ds_mj),
                    "err_num": float(s_num),
                    "err_total_quad": float(ds_tot),
                },
                "R_crit_internal": rc_eb,
            }

    results["section_c_sensitivity"]["c1_elapsed_sec"] = float(
        results["section_c_sensitivity"].get("c1_elapsed_sec", 0.0) + (time.perf_counter() - t_c1)
    )
    save_results_atomic(results)
    print(f"Section (c1) {list(dists)} saved ({time.perf_counter() - t_c1:.1f}s).", flush=True)


def run_section_c2(results: Dict[str, Any], pool: ProcessPoolExecutor) -> None:
    print("\n=== Section (c2): Massless Junction M_J = 0 Benchmark ===", flush=True)
    t_c2 = time.perf_counter()
    thresholds = [("2ln3", TWO_LN3), ("2.15ln3", THRESH_215)]
    c2_results = results.setdefault("section_c_sensitivity", {}).setdefault("c2_massless_MJ0_benchmark", {})

    for mult in (0.5, 1.0, 2.0):
        mkey = f"Lambda_{mult:.1f}_inv_xi0"
        lam = mult / DEFAULT_XI0
        mrec = c2_results.setdefault(mkey, {"Lambda_UV_mult": mult, "Lambda_UV": lam, "M_J": 0.0})
        for xi_dist in ("fix", "exp"):
            if xi_dist in mrec and mrec[xi_dist]:
                print(f"  M_J=0 {mkey:18s} ({xi_dist:3s}): already cached.", flush=True)
                continue
            seed_m0 = 2026500 + int(round(mult * 10)) * 20 + (0 if xi_dist == "fix" else 1)
            ev_m0_65 = _eval_y_point_standalone((
                2.50, xi_dist, DEFAULT_XI0, 0.0, lam, 0.495, "iid", 12, 16, seed_m0, True
            ))
            cache_m0 = ParallelYCache(
                xi_dist, xi0=DEFAULT_XI0, M_J=0.0, Lambda_UV=lam,
                ell_frac=0.495, m_pow=11, n_rep=16, seed=seed_m0, include_vib=False,
            )
            coarse_Rs = [1.0, 1.4, 1.8, 2.2, 2.6, 3.0, 3.5, 4.0]
            cache_m0.ensure_many(coarse_Rs, pool)

            targets = []
            for c in CONVENTIONS:
                for tname, tval in thresholds:
                    rlo, rhi = coarse_Rs[0], coarse_Rs[-1]
                    for i in range(len(coarse_Rs) - 1):
                        v0 = cache_m0.get(coarse_Rs[i])["conventions"][c]["mean"]
                        v1 = cache_m0.get(coarse_Rs[i + 1])["conventions"][c]["mean"]
                        if v0 < tval <= v1:
                            rlo, rhi = coarse_Rs[i], coarse_Rs[i + 1]
                            break
                    targets.append((c, "internal", tname, tval, rlo, rhi))
            res_map = parallel_bracket_targets(cache_m0, targets, pool, tol=0.012)
            rc_m0 = {
                c: {tname: res_map[(c, "internal", tname)] for tname, _ in thresholds}
                for c in CONVENTIONS
            }
            mrec[xi_dist] = {
                "R25_N65536": ev_m0_65,
                "R_crit_internal_N32768": rc_m0,
            }
            save_results_atomic(results)
            print(
                f"  M_J=0 {mkey:18s} ({xi_dist:3s}): rms_eta_x(2.5)={ev_m0_65['rms_eta_x']:.4f}, "
                f"S_prompt(2.5)={ev_m0_65['conventions']['prompt_4case']['mean']:.4f}, "
                f"R_crit_prompt(2ln3)={rc_m0['prompt_4case']['2ln3']['R_crit']:.4f}, "
                f"R_crit_prompt(2.15ln3)={rc_m0['prompt_4case']['2.15ln3']['R_crit']:.4f}",
                flush=True,
            )

    results["section_c_sensitivity"]["c2_elapsed_sec"] = float(time.perf_counter() - t_c2)
    save_results_atomic(results)
    print(f"Section (c2) saved ({time.perf_counter() - t_c2:.1f}s).", flush=True)


def run_section_c3(results: Dict[str, Any], pool: ProcessPoolExecutor) -> None:
    print("\n=== Section (c3): Shared-xi vs i.i.d.-xi Sensitivity Check (P_exp, N=65536) ===", flush=True)
    t_c3 = time.perf_counter()
    c3_results: Dict[str, Any] = {}
    tasks_c3 = []
    for R in (2.0, 2.5, 3.0):
        for mode in ("iid", "shared"):
            seed_c3 = 2026700 + int(round(R * 10))
            tasks_c3.append((R, "exp", DEFAULT_XI0, DEFAULT_MJ, DEFAULT_LAMBDA_UV, 0.495, mode, 12, 16, seed_c3, False))
    out_c3 = list(pool.map(_eval_y_point_standalone, tasks_c3))
    idx = 0
    for R in (2.0, 2.5, 3.0):
        ev_iid = out_c3[idx]
        ev_sh = out_c3[idx + 1]
        idx += 2
        diffs = {}
        for c in CONVENTIONS:
            mi = ev_iid["conventions"][c]["mean"]
            ei = ev_iid["conventions"][c]["stderr"]
            ms = ev_sh["conventions"][c]["mean"]
            es = ev_sh["conventions"][c]["stderr"]
            diffs[c] = {
                "iid_mean": float(mi),
                "iid_stderr": float(ei),
                "shared_mean": float(ms),
                "shared_stderr": float(es),
                "diff_shared_minus_iid": float(ms - mi),
                "rel_diff_pct": float(100.0 * (ms - mi) / mi),
            }
        c3_results[f"R_{R:.1f}"] = {
            "R": float(R),
            "ell": float(0.495 * R),
            "n_total": 65536,
            "iid": ev_iid,
            "shared": ev_sh,
            "comparison": diffs,
        }
        dp = diffs["prompt_4case"]
        ds = diffs["strict_core_zero"]
        print(
            f"  R={R:.1f}: prompt iid={dp['iid_mean']:.5f} vs shared={dp['shared_mean']:.5f} ({dp['diff_shared_minus_iid']:+.5f}, {dp['rel_diff_pct']:+.2f}%) | "
            f"strict iid={ds['iid_mean']:.5f} vs shared={ds['shared_mean']:.5f} ({ds['diff_shared_minus_iid']:+.5f}, {ds['rel_diff_pct']:+.2f}%)",
            flush=True,
        )

    results.setdefault("section_c_sensitivity", {})["c3_shared_vs_iid_xi"] = c3_results
    results["section_c_sensitivity"]["c3_elapsed_sec"] = float(time.perf_counter() - t_c3)
    save_results_atomic(results)
    print(f"Section (c3) saved ({time.perf_counter() - t_c3:.1f}s).", flush=True)


def run_section_d(results: Dict[str, Any], pool: ProcessPoolExecutor, fracs: Sequence[float] = (0.35, 0.45)) -> None:
    print(f"\n=== Section (d): Model-Delta Cavity-Hollowing Scale [fracs={list(fracs)}] ===", flush=True)
    t_d = time.perf_counter()
    out_d = results.setdefault("section_d_delta_hollowing", {})

    all_configs = {
        0.35: ([1.5, 2.5, 4.0, 5.5, 7.0, 8.0, 9.0, 10.5, 12.0, 15.0], (7.0, 10.5), 0.05, 11, 16),
        0.45: ([2.0, 4.0, 8.0, 14.0, 20.0, 30.0, 36.0, 42.0, 50.0], (34.0, 46.0), 0.25, 10, 16),
    }

    for ell_frac in fracs:
        scan_Rs, (b_lo_init, b_hi_init), tol, m_pow, n_rep = all_configs[ell_frac]
        fkey = f"ell_over_R_{ell_frac:.2f}"
        out_d[fkey] = {}

        all_scan_tasks = []
        for xi_dist in ("fix", "exp"):
            seed = 2026900 + (0 if xi_dist == "fix" else 50) + int(round(ell_frac * 100))
            for R in scan_Rs:
                all_scan_tasks.append((R, ell_frac, xi_dist, m_pow, n_rep, seed))
        all_scan_pts = list(pool.map(_eval_delta_hollow_point, all_scan_tasks))
        half_n = len(scan_Rs)
        scan_map = {"fix": all_scan_pts[:half_n], "exp": all_scan_pts[half_n:]}

        caches = {
            d: {round(p["R"], 4): p for p in scan_map[d]}
            for d in ("fix", "exp")
        }
        brackets: Dict[str, List[float]] = {}
        for d in ("fix", "exp"):
            pts = scan_map[d]
            rlo, rhi = b_lo_init, b_hi_init
            for i in range(len(pts) - 1):
                d0 = pts[i]["diff_center_minus_edge_fundamental"]["mean"]
                d1 = pts[i + 1]["diff_center_minus_edge_fundamental"]["mean"]
                if d0 > 0.0 >= d1:
                    rlo, rhi = pts[i]["R"], pts[i + 1]["R"]
                    break
            brackets[d] = [rlo, rhi]

        for _ in range(12):
            round_tasks = []
            round_meta = []
            for d in ("fix", "exp"):
                seed = 2026900 + (0 if d == "fix" else 50) + int(round(ell_frac * 100))
                rlo, rhi = brackets[d]
                if round(rlo, 4) not in caches[d]:
                    round_tasks.append((rlo, ell_frac, d, m_pow, n_rep, seed))
                    round_meta.append((d, rlo, "ep"))
                if round(rhi, 4) not in caches[d]:
                    round_tasks.append((rhi, ell_frac, d, m_pow, n_rep, seed))
                    round_meta.append((d, rhi, "ep"))
            if round_tasks:
                for (d, rv, _), pt in zip(round_meta, pool.map(_eval_delta_hollow_point, round_tasks)):
                    caches[d][round(rv, 4)] = pt

            next_tasks = []
            next_meta = []
            for d in ("fix", "exp"):
                seed = 2026900 + (0 if d == "fix" else 50) + int(round(ell_frac * 100))
                rlo, rhi = brackets[d]
                d_lo = caches[d][round(rlo, 4)]["diff_center_minus_edge_fundamental"]["mean"]
                d_hi = caches[d][round(rhi, 4)]["diff_center_minus_edge_fundamental"]["mean"]
                if d_lo <= 0.0 and rlo > 2.0:
                    new_lo = round(max(2.0, rlo - 2.0), 3)
                    brackets[d] = [new_lo, rlo]
                    if round(new_lo, 4) not in caches[d]:
                        next_tasks.append((new_lo, ell_frac, d, m_pow, n_rep, seed))
                        next_meta.append((d, new_lo, "expand"))
                elif d_hi > 0.0 and rhi < 70.0:
                    new_hi = round(rhi + 4.0, 3)
                    brackets[d] = [rhi, new_hi]
                    if round(new_hi, 4) not in caches[d]:
                        next_tasks.append((new_hi, ell_frac, d, m_pow, n_rep, seed))
                        next_meta.append((d, new_hi, "expand"))
                elif (rhi - rlo) > tol:
                    rmid = round(0.5 * (rlo + rhi), 3)
                    next_tasks.append((rmid, ell_frac, d, m_pow, n_rep, seed))
                    next_meta.append((d, rmid, "mid"))
            if not next_tasks:
                break
            for (d, rv, kind), pt in zip(next_meta, pool.map(_eval_delta_hollow_point, next_tasks)):
                caches[d][round(rv, 4)] = pt
                if kind == "mid":
                    if pt["diff_center_minus_edge_fundamental"]["mean"] > 0.0:
                        brackets[d][0] = rv
                    else:
                        brackets[d][1] = rv

        for d in ("fix", "exp"):
            rlo, rhi = brackets[d]
            p_lo = caches[d][round(rlo, 4)]
            p_hi = caches[d][round(rhi, 4)]
            d_lo = p_lo["diff_center_minus_edge_fundamental"]["mean"]
            se_lo = p_lo["diff_center_minus_edge_fundamental"]["stderr"]
            d_hi = p_hi["diff_center_minus_edge_fundamental"]["mean"]
            se_hi = p_hi["diff_center_minus_edge_fundamental"]["stderr"]
            w = d_lo / (d_lo - d_hi) if (d_lo - d_hi) > 1e-12 else 0.5
            w = max(0.0, min(1.0, w))
            R_hol = rlo + w * (rhi - rlo)
            slope = (d_hi - d_lo) / max(rhi - rlo, 1e-9)
            se_cross = math.sqrt(((1.0 - w) * se_lo) ** 2 + (w * se_hi) ** 2)
            sigma_R = se_cross / max(abs(slope), 1e-6)

            L_edge_h = math.sqrt(3.0) * R_hol
            N_max_h = max(1, int(round((1.0 / DEFAULT_XI0) * L_edge_h / math.pi)))
            n_odd_h = np.arange(1, N_max_h + 1, 2, dtype=np.float64)
            w_d_h = math.sqrt(float(np.sum(1.0 / n_odd_h)) / (0.5 * DEFAULT_SIGMA0 * math.pi))
            gap_h = (0.5 - ell_frac) * R_hol

            print(
                f"  ell/R={ell_frac:.2f} ({d:3s}): R_Delta_hollow = {R_hol:.3f} +/- {sigma_R:.3f} "
                f"(bracket [{rlo:.3f}, {rhi:.3f}], gap={gap_h:.3f}, w_Delta={w_d_h:.3f}, gap/w={gap_h/w_d_h:.3f})",
                flush=True,
            )
            out_d[fkey][d] = {
                "R_Delta_hollow": float(R_hol),
                "sigma_R_num": float(sigma_R),
                "bracket": [float(rlo), float(rhi)],
                "gap_at_hollow": float(gap_h),
                "w_delta_mid_at_hollow": float(w_d_h),
                "gap_over_w_delta_at_hollow": float(gap_h / w_d_h),
                "identical_for_half_weight": True,
                "bracket_lo_point": p_lo,
                "bracket_hi_point": p_hi,
                "scan_curve": scan_map[d],
            }
        save_results_atomic(results)

    out_d["elapsed_sec"] = float(out_d.get("elapsed_sec", 0.0) + (time.perf_counter() - t_d))
    save_results_atomic(results)
    print(f"Section (d) {list(fracs)} saved ({time.perf_counter() - t_d:.1f}s).", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="PHYS-2026-001 Proposition 2 Numerical Campaign")
    parser.add_argument(
        "--section",
        choices=["a", "a_fix", "a_exp", "b", "b_fix", "b_exp", "c1", "c1_fix", "c1_exp", "c2", "c3", "d", "d_35", "d_45", "all"],
        default="all",
        help="Which section(s) to run (default: all, checkpointing incrementally).",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    results = load_or_init_results()
    print(f"Running PHYS-2026-001 Prop 2 campaign (--section {args.section})...", flush=True)

    with ProcessPoolExecutor(max_workers=2) as pool:
        s = args.section
        if s in ("a", "all"):
            run_section_a(results, pool, ("fix", "exp"))
        elif s == "a_fix":
            run_section_a(results, pool, ("fix",))
        elif s == "a_exp":
            run_section_a(results, pool, ("exp",))

        if s in ("b", "all"):
            run_section_b(results, pool, ("fix", "exp"))
        elif s == "b_fix":
            run_section_b(results, pool, ("fix",))
        elif s == "b_exp":
            run_section_b(results, pool, ("exp",))

        if s in ("c1", "all"):
            run_section_c1(results, pool, ("fix", "exp"))
        elif s == "c1_fix":
            run_section_c1(results, pool, ("fix",))
        elif s == "c1_exp":
            run_section_c1(results, pool, ("exp",))

        if s in ("c2", "all"):
            run_section_c2(results, pool)
        if s in ("c3", "all"):
            run_section_c3(results, pool)

        if s in ("d", "all"):
            run_section_d(results, pool, (0.35, 0.45))
        elif s == "d_35":
            run_section_d(results, pool, (0.35,))
        elif s == "d_45":
            run_section_d(results, pool, (0.45,))

    results["metadata"]["last_run_elapsed_sec"] = float(time.perf_counter() - t_start)
    save_results_atomic(results)
    print(f"\nDone (--section {args.section}) in {time.perf_counter() - t_start:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
