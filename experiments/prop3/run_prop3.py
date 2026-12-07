#!/usr/bin/env python3
"""Proposition 3 Numerical Campaign: Diquark Collapse Phase Boundary d_crit(H, xi_0).

PHYS-2026-001: Baryonic Y-Junction Flux Tube Entanglement Tomography in (2+1)D SU(3) YM.

Computes on isosceles 3-quark configurations T_iso(H, d):
  Q_1 = (0, +d/2), Q_2 = (0, -d/2), Q_3 = (H, 0),
  Fermat-Steiner point x_J^* = (d/(2*sqrt(3)), 0),
  arm lengths L_1 = L_2 = d/sqrt(3), L_3 = H - d/(2*sqrt(3)).

Reports ALL THREE Model-Y crossing conventions simultaneously on the exact same CRN
scrambled Sobol RQMC ensembles:
  (1) prompt_4case     (PRIMARY: Regime A <= 3 ln 3, Regime B -> 2 ln 3, Regime C capped at 2 ln 3)
  (2) exact_donnelly   (full multi-arm Regime C without capping)
  (3) strict_core_zero (Regime B -> 0, Regime C capped at 2 ln 3)

Implements TWO probe radius protocols:
  - Protocol A (Strict Tomography Window):
      ell_*(H, d) = 0.48 * min_m L_m = 0.48 * min(d/sqrt(3), H - d/(2*sqrt(3))),
      optimizing x_0 along the symmetry axis (all 3 quarks strictly outside B_ell(x_0)).
  - Protocol B (Maximal Non-Quark-Touching Disk / Fixed Physical Probe):
      optimizing BOTH x_0 along the symmetry axis AND ell <= min(0.32 * H, min_m |x_m - x_0| - 1e-3),
      where 0.32 * H = 0.48 * R_eq = 0.48 * (2H/3).

Sections:
  Part 1: Exact equilateral onset altitude H_min(xi_0) for 2 ln 3 and 2.15 ln 3 (N=32768).
  Part 2: Full isosceles collapse curves for H in {1.5, 2.0, 2.5, 3.0, 3.75, 4.5},
          including exact d=0 Model-QD limit, diquark-to-sqrt(3)*H scan, obtuse-side
          extension up to 3.32*H (approaching 2*sqrt(3)*H = 3.4641*H), and Peschel
          vibrational entropy (q=1, 2) + Total FTE^2 along H in {2.5, 3.0, 3.75}.
  Part 3: High-precision phase boundaries d_crit(H, xi_0) (both diquark-side and obtuse-side,
          thresholds 2 ln 3 and 2.15 ln 3) with RQMC N=32768 (m_pow=11, n_replicates=16)
          and explicit sigma_num propagation + L_min(d_crit)/xi_0 EST validity check.
  Part 4: Uncertainty propagation for xi_0 = 0.185 +/- 0.006 (xi_0 in {0.179, 0.185, 0.191},
          Lambda_UV = 1/xi_0) and massless junction M_J = 0 benchmark at H=2.5 and H=3.0 (N=32768).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure repository root is importable
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tomography import (
    DEFAULT_MJ,
    DEFAULT_SIGMA0,
    DEFAULT_XI0,
    LN3,
    EnsembleQD,
    EnsembleY,
    RQMCConfig,
    build_joint_covariance,
    build_single_string_covariance,
    evaluate_single_string_disk_probe,
    evaluate_y_disk_probe,
    make_isosceles_triangle,
    sample_qd_ensemble,
    sample_y_ensemble,
)
from vibrational.peschel_star import StarGraphModel, StringChainModel

OUT_DIR = Path(__file__).resolve().parent
JSON_PATH = OUT_DIR / "prop3_results.json"

SQRT3 = math.sqrt(3.0)
TWO_LN3 = 2.0 * LN3
THRESH_215 = 2.15 * LN3
THREE_LN3 = 3.0 * LN3
CONVENTIONS = ("prompt_4case", "exact_donnelly", "strict_core_zero")

# Standard RQMC configs
QMC_SCAN = RQMCConfig(m_pow=10, n_replicates=8, seed=2026301)    # N = 8,192 for broad curve scans
QMC_HI = RQMCConfig(m_pow=11, n_replicates=16, seed=2026301)     # N = 32,768 for all d_crit & sensitivity
QMC_QD = RQMCConfig(m_pow=11, n_replicates=16, seed=2026301)     # N = 32,768 for exact d=0 QD limit


def _mean_stderr(vals: np.ndarray) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    if arr.size <= 1:
        return m, 0.0
    return m, float(np.std(arr, ddof=1) / math.sqrt(arr.size))


def _save_checkpoint(data: Dict[str, Any]) -> None:
    tmp = JSON_PATH.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, JSON_PATH)


def _load_checkpoint() -> Optional[Dict[str, Any]]:
    if JSON_PATH.exists():
        with open(JSON_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


# ---------------------------------------------------------------------------
# Core 3-Convention Simultaneous Evaluator on CRN Sobol Ensemble
# ---------------------------------------------------------------------------


def eval_y_3conv(
    ens: EnsembleY,
    x0: float,
    ell: float,
    n_rep: Optional[int] = None,
    n_sub: Optional[int] = None,
    return_rep_arrays: bool = False,
) -> Dict[str, Any]:
    """Evaluate all 3 Model-Y conventions simultaneously on exact same CRN ensemble."""
    quarks = ens.model.geom.quarks
    B = ens.qmc.n_replicates if n_rep is None else min(n_rep, ens.qmc.n_replicates)
    x0_vec = np.array([float(x0), 0.0], dtype=np.float64)

    rep_means = {c: np.empty(B, dtype=np.float64) for c in CONVENTIONS}
    ch_keys = ("0", "2ln3", "3ln3", "4ln3_plus")
    ch_reps = {c: {k: np.empty(B, dtype=np.float64) for k in ch_keys} for c in CONVENTIONS}

    reg_A_rep = np.empty(B, dtype=np.float64)
    reg_B_rep = np.empty(B, dtype=np.float64)
    reg_C_rep = np.empty(B, dtype=np.float64)
    pA_3_rep = np.empty(B, dtype=np.float64)
    pA_2_rep = np.empty(B, dtype=np.float64)
    pA_0_rep = np.empty(B, dtype=np.float64)
    pC_gt2_rep = np.empty(B, dtype=np.float64)

    for b in range(B):
        xJ = ens.x_J[b] if n_sub is None else ens.x_J[b, :n_sub]
        cv = ens.curves[b] if n_sub is None else ens.curves[b, :n_sub]
        xi = ens.xi[b] if n_sub is None else ens.xi[b, :n_sub]
        n_b = xJ.shape[0]

        res = evaluate_y_disk_probe(
            quarks, xJ, cv, xi, x0=x0_vec, ell=float(ell),
            strict_core_shell_zero=False, method="exact_arcs",
        )
        s_ed = res.s_int

        rJ = np.linalg.norm(xJ - x0_vec[None, :], axis=1)
        xi_max = np.max(xi, axis=1)
        reg_A = (rJ + xi_max) < ell
        reg_B = (rJ < ell) & (~reg_A)
        reg_C = ~(reg_A | reg_B)

        s_p4 = np.where(reg_C, np.minimum(s_ed, TWO_LN3), s_ed)
        s_sc = np.where(reg_B, 0.0, s_p4)

        s_map = {"prompt_4case": s_p4, "exact_donnelly": s_ed, "strict_core_zero": s_sc}
        for c, s_arr in s_map.items():
            rep_means[c][b] = float(np.mean(s_arr))
            ch_reps[c]["0"][b] = float(np.sum(s_arr < 0.5 * LN3)) / n_b
            ch_reps[c]["2ln3"][b] = float(np.sum((s_arr >= 1.5 * LN3) & (s_arr < 2.5 * LN3))) / n_b
            ch_reps[c]["3ln3"][b] = float(np.sum((s_arr >= 2.5 * LN3) & (s_arr < 3.5 * LN3))) / n_b
            ch_reps[c]["4ln3_plus"][b] = float(np.sum(s_arr >= 3.5 * LN3)) / n_b

        reg_A_rep[b] = float(np.sum(reg_A)) / n_b
        reg_B_rep[b] = float(np.sum(reg_B)) / n_b
        reg_C_rep[b] = float(np.sum(reg_C)) / n_b
        pA_3_rep[b] = float(np.sum(reg_A & (s_ed >= 2.5 * LN3))) / n_b
        pA_2_rep[b] = float(np.sum(reg_A & (s_ed >= 1.5 * LN3) & (s_ed < 2.5 * LN3))) / n_b
        pA_0_rep[b] = float(np.sum(reg_A & (s_ed < 0.5 * LN3))) / n_b
        pC_gt2_rep[b] = float(np.sum(reg_C & (s_ed >= 2.5 * LN3))) / n_b

    pA = float(np.mean(reg_A_rep))
    pA_3 = float(np.mean(pA_3_rep))
    pA_2 = float(np.mean(pA_2_rep))
    pA_0 = float(np.mean(pA_0_rep))

    out: Dict[str, Any] = {
        "x0": float(x0),
        "ell": float(ell),
        "n_total": int(B * (ens.qmc.n_per_replicate if n_sub is None else min(n_sub, ens.qmc.n_per_replicate))),
        "regimes": {
            "P_A": pA,
            "P_B": float(np.mean(reg_B_rep)),
            "P_C": float(np.mean(reg_C_rep)),
            "P_A_3ln3": pA_3,
            "P_A_2ln3": pA_2,
            "P_A_0": pA_0,
            "f_merge_given_A": float((pA_2 + pA_0) / pA) if pA > 1e-12 else float("nan"),
            "f_3ln3_given_A": float(pA_3 / pA) if pA > 1e-12 else float("nan"),
            "P_C_multi_arm": float(np.mean(pC_gt2_rep)),
        },
        "conventions": {},
    }
    for c in CONVENTIONS:
        m, se = _mean_stderr(rep_means[c])
        c_dict: Dict[str, Any] = {
            "mean": m,
            "stderr": se,
            "channels": {k: float(np.mean(ch_reps[c][k])) for k in ch_keys},
        }
        if return_rep_arrays:
            c_dict["rep_means"] = rep_means[c].tolist()
        out["conventions"][c] = c_dict
    return out


def eval_qd_disk_full(ens_qd: EnsembleQD, x0: float, ell: float) -> Tuple[float, float]:
    B = ens_qd.qmc.n_replicates
    x0_vec = np.array([float(x0), 0.0], dtype=np.float64)
    reps = np.empty(B, dtype=np.float64)
    for b in range(B):
        s = evaluate_single_string_disk_probe(
            ens_qd.model.p_start, ens_qd.model.p_end,
            ens_qd.curves[b], ens_qd.xi[b],
            x0=x0_vec, ell=float(ell), method="exact_arcs",
        )
        reps[b] = float(np.mean(s))
    return _mean_stderr(reps)


# ---------------------------------------------------------------------------
# Protocol A & Protocol B Optimizers along Symmetry Axis
# ---------------------------------------------------------------------------


def _dedup_probes(probes: Sequence[Tuple[float, float]], tol: float = 2e-3) -> List[Tuple[float, float]]:
    uniq: List[Tuple[float, float]] = []
    for x0, ell in probes:
        if all(abs(x0 - ux) > tol or abs(ell - uell) > tol for ux, uell in uniq):
            uniq.append((float(x0), float(ell)))
    return uniq


def optimize_protocol_A(
    ens: EnsembleY,
    H: float,
    d: float,
    n_opt_reps: int = 1,
    n_opt_sub: int = 512,
    return_rep_arrays: bool = False,
    target_conv: Optional[str] = None,
) -> Dict[str, Any]:
    """Protocol A: fixed ell_* = 0.48 * min_m L_m; optimize x_0 along symmetry axis."""
    geom = ens.model.geom
    ell_A = 0.48 * float(np.min(geom.lengths))
    xJ = float(geom.x_J[0])

    x_hi = H - ell_A - 1e-3
    x_lo = max(-0.20 * H, xJ - 0.30 * H)
    if ell_A >= 0.5 * d:
        x_lo = max(x_lo, math.sqrt(max(ell_A * ell_A - 0.25 * d * d, 0.0)) + 1e-3)
    x_hi_search = min(x_hi, xJ + 0.40 * H)
    if x_lo >= x_hi_search:
        x_lo = min(xJ, x_hi)
        x_hi_search = x_hi

    # Stage 1: lean 7-point coarse grid + exact xJ on fast CRN subset (512 Sobol pts)
    coarse_x = list(np.linspace(x_lo, x_hi_search, 7))
    if x_lo <= xJ <= x_hi:
        coarse_x.append(xJ)
    coarse_probes = _dedup_probes([(x, ell_A) for x in coarse_x], tol=3e-3)

    stage1: List[Tuple[float, Dict[str, float]]] = []
    for x0, _ in coarse_probes:
        r = eval_y_3conv(ens, x0, ell_A, n_rep=n_opt_reps, n_sub=n_opt_sub)
        stage1.append((x0, {c: r["conventions"][c]["mean"] for c in CONVENTIONS}))

    # Local refinement around target convention (or prompt_4case + exact_donnelly)
    convs_opt = (target_conv,) if target_conv is not None else ("prompt_4case", "exact_donnelly")
    refine_x: List[float] = []
    step = (x_hi_search - x_lo) / 6.0 if x_hi_search > x_lo else 0.02 * H
    for c in convs_opt:
        best_x = max(stage1, key=lambda item: item[1][c])[0]
        for delta in (-0.45 * step, +0.45 * step):
            refine_x.append(min(max(best_x + delta, x_lo), x_hi))

    for x0, _ in _dedup_probes([(x, ell_A) for x in refine_x], tol=3e-3):
        if all(abs(x0 - sx) > 3e-3 for sx, _ in stage1):
            r = eval_y_3conv(ens, x0, ell_A, n_rep=n_opt_reps, n_sub=n_opt_sub)
            stage1.append((x0, {c: r["conventions"][c]["mean"] for c in CONVENTIONS}))

    # Stage 2: evaluate ONLY unique winners (+ xJ for full scans) on FULL ensemble
    cand_x: List[float] = []
    for c in (convs_opt if target_conv is not None else CONVENTIONS):
        ordered = sorted(stage1, key=lambda item: item[1][c], reverse=True)
        cand_x.append(ordered[0][0])
    if target_conv is None and (x_lo <= xJ <= x_hi):
        cand_x.append(xJ)
    final_probes = _dedup_probes([(x, ell_A) for x in cand_x], tol=8e-3)

    full_evals = [
        eval_y_3conv(ens, x0, ell_A, return_rep_arrays=return_rep_arrays)
        for x0, _ in final_probes
    ]

    best_by_conv: Dict[str, Dict[str, Any]] = {}
    for c in CONVENTIONS:
        winner = max(full_evals, key=lambda e: e["conventions"][c]["mean"])
        best_by_conv[c] = {
            "mean": winner["conventions"][c]["mean"],
            "stderr": winner["conventions"][c]["stderr"],
            "x0_opt": winner["x0"],
            "ell_opt": winner["ell"],
            "channels": winner["conventions"][c]["channels"],
            "regimes": winner["regimes"],
        }
        if return_rep_arrays:
            best_by_conv[c]["rep_means"] = winner["conventions"][c]["rep_means"]

    at_xJ = min(full_evals, key=lambda e: abs(e["x0"] - xJ))

    return {
        "ell_star": float(ell_A),
        "best": best_by_conv,
        "at_xJ": {
            "x0": at_xJ["x0"],
            "prompt_4case": at_xJ["conventions"]["prompt_4case"]["mean"],
            "exact_donnelly": at_xJ["conventions"]["exact_donnelly"]["mean"],
            "strict_core_zero": at_xJ["conventions"]["strict_core_zero"]["mean"],
            "regimes": at_xJ["regimes"],
        },
        "n_stage1": len(stage1),
        "n_stage2": len(full_evals),
    }


def optimize_protocol_B(
    ens: EnsembleY,
    H: float,
    d: float,
    n_opt_reps: int = 1,
    n_opt_sub: int = 512,
    return_rep_arrays: bool = False,
    target_conv: Optional[str] = None,
) -> Dict[str, Any]:
    """Protocol B: optimize BOTH x_0 along axis AND ell <= min(0.32*H, min_q_dist - 1e-3)."""
    geom = ens.model.geom
    ell_cap = 0.32 * H  # 0.48 * R_eq = 0.48 * (2H/3)
    xJ = float(geom.x_J[0])

    x_touch_L = math.sqrt(max(ell_cap * ell_cap - 0.25 * d * d, 0.0)) + 1.5e-3
    x_touch_R = H - ell_cap - 1.5e-3

    # Build lean landmark-aware x0 grid (7-9 points spanning the physically optimal region)
    x_min = max(1e-3, min(xJ, x_touch_L) - 0.06 * H)
    x_max = min(H - 0.04 * H, max(xJ, x_touch_R) + 0.06 * H)
    if d >= 2.0 * ell_cap:
        x_min = max(-0.05 * H, min(xJ - 0.18 * H, 0.0))

    raw_x = list(np.linspace(x_min, x_max, 7))
    for xs in (xJ, x_touch_L, x_touch_R, 0.5 * H):
        if -0.08 * H <= xs <= H - 0.02:
            raw_x.append(xs)

    def _ell_allow(x0: float) -> float:
        return min(ell_cap, geom.min_quark_distance([x0, 0.0]) - 1e-3)

    coarse_pairs: List[Tuple[float, float]] = []
    for x0 in raw_x:
        ea = _ell_allow(x0)
        if ea > 0.02:
            coarse_pairs.append((x0, ea))
    coarse_pairs = _dedup_probes(coarse_pairs, tol=1.2e-2)

    stage1: List[Tuple[float, float, Dict[str, float]]] = []
    for x0, ell in coarse_pairs:
        r = eval_y_3conv(ens, x0, ell, n_rep=n_opt_reps, n_sub=n_opt_sub)
        stage1.append((x0, ell, {c: r["conventions"][c]["mean"] for c in CONVENTIONS}))

    convs_opt = (target_conv,) if target_conv is not None else ("prompt_4case", "exact_donnelly")
    refine_pairs: List[Tuple[float, float]] = []
    dx_ref = max(0.03 * H, 0.035)
    for c in convs_opt:
        bx, bell, _ = max(stage1, key=lambda item: item[2][c])
        for dx in (-dx_ref, +dx_ref):
            xn = bx + dx
            if -0.08 * H <= xn <= H - 0.02:
                ea = _ell_allow(xn)
                if ea > 0.02:
                    refine_pairs.append((xn, ea))
        # Verify whether interior ell < ell_allow ever beats boundary ell_allow
        if 0.88 * bell > 0.02:
            refine_pairs.append((bx, 0.88 * bell))

    for x0, ell in _dedup_probes(refine_pairs, tol=5e-3):
        if all(abs(x0 - sx) > 5e-3 or abs(ell - se) > 5e-3 for sx, se, _ in stage1):
            r = eval_y_3conv(ens, x0, ell, n_rep=n_opt_reps, n_sub=n_opt_sub)
            stage1.append((x0, ell, {c: r["conventions"][c]["mean"] for c in CONVENTIONS}))

    # Stage 2: evaluate ONLY unique winners on FULL ensemble
    cand_pairs: List[Tuple[float, float]] = []
    for c in (convs_opt if target_conv is not None else CONVENTIONS):
        ordered = sorted(stage1, key=lambda item: item[2][c], reverse=True)
        cand_pairs.append((ordered[0][0], ordered[0][1]))
    final_probes = _dedup_probes(cand_pairs, tol=1e-2)[:3]

    full_evals = [
        eval_y_3conv(ens, x0, ell, return_rep_arrays=return_rep_arrays)
        for x0, ell in final_probes
    ]

    best_by_conv: Dict[str, Dict[str, Any]] = {}
    for c in CONVENTIONS:
        winner = max(full_evals, key=lambda e: e["conventions"][c]["mean"])
        best_by_conv[c] = {
            "mean": winner["conventions"][c]["mean"],
            "stderr": winner["conventions"][c]["stderr"],
            "x0_opt": winner["x0"],
            "ell_opt": winner["ell"],
            "channels": winner["conventions"][c]["channels"],
            "regimes": winner["regimes"],
        }
        if return_rep_arrays:
            best_by_conv[c]["rep_means"] = winner["conventions"][c]["rep_means"]

    return {
        "ell_cap": float(ell_cap),
        "best": best_by_conv,
        "n_stage1": len(stage1),
        "n_stage2": len(full_evals),
    }


# ---------------------------------------------------------------------------
# Peschel Vibrational Entropy Helper for T_iso(H, d)
# ---------------------------------------------------------------------------


def compute_vibrational_point(
    H: float,
    d: float,
    x0_A: float,
    ell_A: float,
    x0_B: float,
    ell_B: float,
    a: float = DEFAULT_XI0,
    M_J: float = DEFAULT_MJ,
    qd_chain: Optional[StringChainModel] = None,
) -> Dict[str, Any]:
    """Compute exact Peschel vibrational entropy (q=1, 2) for Model-Y and Model-QD on T_iso(H, d)."""
    geom = make_isosceles_triangle(H, d)
    if qd_chain is None:
        qd_chain = StringChainModel(p_start=(0.0, 0.0), p_end=(H, 0.0), a=a)

    star = StarGraphModel(
        arm_lengths=tuple(float(L) for L in geom.lengths),
        arm_angles=tuple(float(th) for th in geom.angles_arm),
        junction_pos=(float(geom.x_J[0]), float(geom.x_J[1])),
        a=a,
        M_J=M_J,
        sigma_0=DEFAULT_SIGMA0,
    )

    def _eval_pair(x0: float, ell: float) -> Dict[str, Any]:
        y1 = star.disk_entropy(center=(x0, 0.0), ell=ell, q=1.0)
        y2 = star.disk_entropy(center=(x0, 0.0), ell=ell, q=2.0)
        q1 = qd_chain.disk_entropy(center=(x0, 0.0), ell=ell, q=1.0)
        q2 = qd_chain.disk_entropy(center=(x0, 0.0), ell=ell, q=2.0)
        return {
            "x0": float(x0),
            "ell": float(ell),
            "S_vib_Y_q1": float(y1["entropy"]),
            "S_vib_Y_q2": float(y2["entropy"]),
            "S_vib_QD_q1": float(q1["entropy"]),
            "S_vib_QD_q2": float(q2["entropy"]),
            "dS_vib_q1": float(y1["entropy"] - q1["entropy"]),
            "dS_vib_q2": float(y2["entropy"] - q2["entropy"]),
            "n_dofs_V_Y": int(y1["n_dofs_V"]),
            "junction_in_V": bool(y1["junction_in_V"]),
        }

    return {
        "N_per_arm": list(star.N_per_arm),
        "a_eff": [float(x) for x in star.a_eff],
        "pure_state_residual": float(star.pure_state_residual()),
        "protocol_A": _eval_pair(x0_A, ell_A),
        "protocol_A_at_xJ": _eval_pair(float(geom.x_J[0]), ell_A),
        "protocol_B": _eval_pair(x0_B, ell_B),
    }


# ---------------------------------------------------------------------------
# High-Precision Crossing Finder (N = 32,768 with CRN Error Propagation)
# ---------------------------------------------------------------------------


def find_crossing_hi(
    H: float,
    d_lo: float,
    d_hi: float,
    threshold: float,
    protocol: str,
    convention: str,
    xi_dist: str,
    xi0: float = DEFAULT_XI0,
    M_J: float = DEFAULT_MJ,
    tol_d: float = 0.015,
    max_iter: int = 4,
    cache: Optional[Dict[Tuple, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Locate d_crit in [d_lo, d_hi] where max S_int crosses `threshold` at N=32,768.

    Works on either the rising (diquark) side or falling (obtuse) side!
    Uses CRN Sobol ensembles (QMC_HI, N=32768) and propagates exact RQMC standard error
    into sigma_d_crit via BOTH replicate-wise root interpolation and linear slope sigma_S/|dS/dd|.
    """
    if cache is None:
        cache = {}
    Lambda_UV = 1.0 / xi0

    def _eval_d(d_val: float) -> Dict[str, Any]:
        d_key = round(float(d_val), 5)
        ckey = (round(H, 4), d_key, protocol, convention, xi_dist, round(xi0, 5), round(M_J, 5))
        if ckey in cache:
            return cache[ckey]
        geom = make_isosceles_triangle(H, d_val)
        model = build_joint_covariance(geom, M_pts=31, M_J=M_J, Lambda_UV=Lambda_UV)
        ens = sample_y_ensemble(model, xi0=xi0, xi_dist=xi_dist, xi_mode="iid", qmc=QMC_HI)
        if protocol == "A":
            res = optimize_protocol_A(
                ens, H, d_val, n_opt_reps=1, n_opt_sub=512,
                return_rep_arrays=True, target_conv=convention,
            )
        elif protocol == "B":
            res = optimize_protocol_B(
                ens, H, d_val, n_opt_reps=1, n_opt_sub=512,
                return_rep_arrays=True, target_conv=convention,
            )
        else:
            raise ValueError(f"Unknown protocol {protocol!r}")
        sigJ = np.sqrt(np.diag(model.Sigma_J))
        entry = {
            "d": float(d_val),
            "d_over_H": float(d_val / H),
            "L_min": float(np.min(geom.lengths)),
            "L_min_over_xi0": float(np.min(geom.lengths) / xi0),
            "sigma_Jx": float(sigJ[0]),
            "sigma_Jy": float(sigJ[1]),
            "res": res,
        }
        cache[ckey] = entry
        return entry

    e_lo = _eval_d(d_lo)
    e_hi = _eval_d(d_hi)
    f_lo = e_lo["res"]["best"][convention]["mean"] - threshold
    f_hi = e_hi["res"]["best"][convention]["mean"] - threshold

    # Check if bracketed; if not, try expanding slightly once
    if f_lo * f_hi > 0:
        return {
            "bracketed": False,
            "d_lo": float(d_lo),
            "d_hi": float(d_hi),
            "S_lo": float(f_lo + threshold),
            "S_hi": float(f_hi + threshold),
            "threshold": float(threshold),
        }

    # Secant-bisection hybrid until bracket width <= 2*tol_d (or max_iter)
    eval_history = [e_lo, e_hi]
    a_e, b_e = e_lo, e_hi
    fa, fb = f_lo, f_hi

    for it in range(max_iter):
        width = abs(b_e["d"] - a_e["d"])
        if width <= max(2.0 * tol_d, 0.012):
            break
        # Safeguarded secant (clamped to [0.2, 0.8] of bracket)
        if abs(fb - fa) > 1e-9:
            t_sec = -fa / (fb - fa)
            t_sec = min(max(t_sec, 0.22), 0.78)
        else:
            t_sec = 0.5
        d_mid = a_e["d"] + t_sec * (b_e["d"] - a_e["d"])
        e_mid = _eval_d(d_mid)
        eval_history.append(e_mid)
        fm = e_mid["res"]["best"][convention]["mean"] - threshold
        if fa * fm <= 0:
            b_e, fb = e_mid, fm
        else:
            a_e, fa = e_mid, fm

    # Linear interpolation on final tight bracket [a_e, b_e]
    da, db = a_e["d"], b_e["d"]
    Sa = a_e["res"]["best"][convention]["mean"]
    Sb = b_e["res"]["best"][convention]["mean"]
    se_a = a_e["res"]["best"][convention]["stderr"]
    se_b = b_e["res"]["best"][convention]["stderr"]
    slope = (Sb - Sa) / (db - da)
    t_star = (threshold - Sa) / (Sb - Sa)
    d_crit = da + t_star * (db - da)

    # Error propagation 1: replicate-wise crossing on CRN bracket
    reps_a = np.asarray(a_e["res"]["best"][convention]["rep_means"], dtype=np.float64)
    reps_b = np.asarray(b_e["res"]["best"][convention]["rep_means"], dtype=np.float64)
    # Using mean slope for stability if individual replicate slope fluctuates
    rep_S_at_star = (1.0 - t_star) * reps_a + t_star * reps_b
    _, se_S_star = _mean_stderr(rep_S_at_star)
    sigma_d_rep = abs(se_S_star / slope) if abs(slope) > 1e-9 else float("nan")

    # Error propagation 2: conservative independent-endpoint formula
    se_S_indep = math.sqrt(((1.0 - t_star) * se_a) ** 2 + (t_star * se_b) ** 2)
    sigma_d_indep = abs(se_S_indep / slope) if abs(slope) > 1e-9 else float("nan")
    sigma_d = max(sigma_d_rep, sigma_d_indep)

    # Exact geometry at d_crit
    g_star = make_isosceles_triangle(H, d_crit)
    L_min_star = float(np.min(g_star.lengths))

    # Interpolate optimal probe and diagnostics at d_crit
    best_a = a_e["res"]["best"][convention]
    best_b = b_e["res"]["best"][convention]
    x0_star = (1.0 - t_star) * best_a["x0_opt"] + t_star * best_b["x0_opt"]
    ell_star = (1.0 - t_star) * best_a["ell_opt"] + t_star * best_b["ell_opt"]
    reg_star = {
        k: (1.0 - t_star) * best_a["regimes"][k] + t_star * best_b["regimes"][k]
        for k in best_a["regimes"]
    }

    return {
        "bracketed": True,
        "d_crit": float(d_crit),
        "sigma_d_num": float(sigma_d),
        "sigma_d_rep": float(sigma_d_rep),
        "d_crit_over_H": float(d_crit / H),
        "d_crit_over_d_eq": float(d_crit / (2.0 * H / SQRT3)),
        "d_crit_over_xi0": float(d_crit / xi0),
        "L_min_at_dcrit": L_min_star,
        "L_min_over_xi0": float(L_min_star / xi0),
        "est_valid": bool(L_min_star >= xi0),
        "x0_opt": float(x0_star),
        "ell_opt": float(ell_star),
        "slope_dS_dd": float(slope),
        "bracket": {
            "d_a": float(da), "S_a": float(Sa), "se_a": float(se_a),
            "d_b": float(db), "S_b": float(Sb), "se_b": float(se_b),
            "width": float(abs(db - da)),
        },
        "regimes_at_dcrit": reg_star,
        "n_evals_used": len(eval_history),
    }


# ---------------------------------------------------------------------------
# Main Campaign Driver
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Proposition 3 numerical campaign (PHYS-2026-001)")
    parser.add_argument("--part", choices=("all", "1", "2", "3", "4"), default="all")
    parser.add_argument("--H", type=float, nargs="*", default=None, help="Optional H subset for Part 2/3")
    parser.add_argument("--force", action="store_true", help="Recompute even if present in checkpoint")
    args = parser.parse_args()

    t_start = time.time()
    existing = _load_checkpoint()
    if existing is not None:
        results = existing
    else:
        results = {
            "meta": {
                "description": "Proposition 3 numerical campaign: diquark & obtuse collapse phase boundaries on T_iso(H, d)",
                "sigma0": DEFAULT_SIGMA0,
                "M_J_default": DEFAULT_MJ,
                "xi0_default": DEFAULT_XI0,
                "Lambda_UV_default": 1.0 / DEFAULT_XI0,
                "thresholds": {"2ln3": TWO_LN3, "2.15ln3": THRESH_215, "3ln3": THREE_LN3},
                "qmc_scan": {"m_pow": QMC_SCAN.m_pow, "n_replicates": QMC_SCAN.n_replicates, "n_total": QMC_SCAN.n_total},
                "qmc_hi": {"m_pow": QMC_HI.m_pow, "n_replicates": QMC_HI.n_replicates, "n_total": QMC_HI.n_total},
            },
            "part1_equilateral_onset": {},
            "part2_collapse_curves": {},
            "part3_phase_boundaries_hi": {},
            "part4_sensitivity_and_MJ0": {},
        }

    run_parts = {"1", "2", "3", "4"} if args.part == "all" else {args.part}

    # =======================================================================
    # PART 1: Exact Equilateral Onset Altitude H_min(xi_0) at N = 32,768
    # =======================================================================
    if "1" in run_parts and (args.force or not results.get("part1_equilateral_onset")):
        print("=== PART 1: Exact Equilateral Onset Altitude H_min(xi_0) (N=32768) ===", flush=True)
        H_onset_grid = [1.5, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.25, 4.5]
        eq_rows: Dict[str, List[Dict[str, Any]]] = {"fix": [], "exp": []}

        for H in H_onset_grid:
            d_eq = 2.0 * H / SQRT3
            ell_eq = 0.32 * H
            geom = make_isosceles_triangle(H, d_eq)
            model = build_joint_covariance(geom, M_pts=31, M_J=DEFAULT_MJ, Lambda_UV=1.0 / DEFAULT_XI0)
            sigJ = float(math.sqrt(model.Sigma_J[0, 0]))
            for dist in ("fix", "exp"):
                ens = sample_y_ensemble(model, xi0=DEFAULT_XI0, xi_dist=dist, xi_mode="iid", qmc=QMC_HI)
                ev = eval_y_3conv(ens, float(geom.x_J[0]), ell_eq)
                row = {
                    "H": float(H),
                    "R_eq": float(2.0 * H / 3.0),
                    "d_eq": float(d_eq),
                    "ell_eq": float(ell_eq),
                    "sigma_J_1d": sigJ,
                    "regimes": ev["regimes"],
                    "conventions": {
                        c: {"mean": ev["conventions"][c]["mean"], "stderr": ev["conventions"][c]["stderr"]}
                        for c in CONVENTIONS
                    },
                }
                eq_rows[dist].append(row)
                print(
                    f"  H={H:4.2f} (R_eq={2*H/3:4.2f}) {dist}: "
                    f"p4={row['conventions']['prompt_4case']['mean']:.4f}+/-{row['conventions']['prompt_4case']['stderr']:.4f} | "
                    f"ed={row['conventions']['exact_donnelly']['mean']:.4f}+/-{row['conventions']['exact_donnelly']['stderr']:.4f} | "
                    f"sc={row['conventions']['strict_core_zero']['mean']:.4f}+/-{row['conventions']['strict_core_zero']['stderr']:.4f}",
                    flush=True,
                )

        H_min_summary: Dict[str, Any] = {}
        for dist in ("fix", "exp"):
            H_min_summary[dist] = {}
            rows = eq_rows[dist]
            for c in CONVENTIONS:
                H_min_summary[dist][c] = {}
                for tname, tval in (("2ln3", TWO_LN3), ("2.15ln3", THRESH_215)):
                    found = None
                    for r0, r1 in zip(rows[:-1], rows[1:]):
                        s0 = r0["conventions"][c]["mean"]
                        s1 = r1["conventions"][c]["mean"]
                        if (s0 - tval) * (s1 - tval) <= 0 and s1 > s0:
                            t = (tval - s0) / (s1 - s0)
                            H_star = r0["H"] + t * (r1["H"] - r0["H"])
                            slope = (s1 - s0) / (r1["H"] - r0["H"])
                            se = math.sqrt(((1 - t) * r0["conventions"][c]["stderr"]) ** 2 + (t * r1["conventions"][c]["stderr"]) ** 2)
                            found = {
                                "H_min": float(H_star),
                                "sigma_H_min": float(se / slope),
                                "R_eq_min": float(2.0 * H_star / 3.0),
                            }
                            break
                    H_min_summary[dist][c][tname] = found

        results["part1_equilateral_onset"] = {
            "grid": eq_rows,
            "H_min_summary": H_min_summary,
        }
        _save_checkpoint(results)
        print(f"Part 1 done in {time.time() - t_start:.1f}s\n", flush=True)

    # =======================================================================
    # PART 2: Full Isosceles Collapse Curves + Peschel Vibrational Entropy
    # =======================================================================
    if "2" in run_parts:
        H_scan_list = args.H if args.H else [1.5, 2.0, 2.5, 3.0, 3.75]
        print(f"=== PART 2: Full Isosceles Collapse Curves (H in {H_scan_list}) ===", flush=True)
        fracs_base = [0.05, 0.12, 0.20, 0.30, 0.45, 0.65, 0.85, 1.00, 2.0 / SQRT3, 1.40, SQRT3]
        fracs_obtuse = [2.05, 2.40, 2.75, 3.00, 3.20]

        for H in H_scan_list:
            H_key = f"{H:.2f}"
            if (not args.force) and (H_key in results["part2_collapse_curves"]):
                print(f"  [skip] H={H_key} already in checkpoint", flush=True)
                continue
            t_h = time.time()
            fracs = list(fracs_base)
            if H in (2.5, 3.0, 3.75):
                fracs.extend(fracs_obtuse)
            if H == 2.5:
                fracs.append(3.32)

            # Exact d=0 Model-QD limit (single string from (0,0) to (H,0))
            qd_model = build_single_string_covariance(
                np.array([0.0, 0.0]), np.array([H, 0.0]),
                M_pts=31, sigma0=DEFAULT_SIGMA0, Lambda_UV=1.0 / DEFAULT_XI0,
            )
            qd_vib_chain = StringChainModel(p_start=(0.0, 0.0), p_end=(H, 0.0), a=DEFAULT_XI0)
            ell_B_qd = 0.32 * H
            x0_B_qd = 0.5 * H
            qd_d0_entry: Dict[str, Any] = {
                "x0_B": float(x0_B_qd),
                "ell_B": float(ell_B_qd),
                "protocol_A_limit": 0.0,
                "S_vib_QD_q1": float(qd_vib_chain.disk_entropy(center=(x0_B_qd, 0.0), ell=ell_B_qd, q=1.0)["entropy"]),
                "S_vib_QD_q2": float(qd_vib_chain.disk_entropy(center=(x0_B_qd, 0.0), ell=ell_B_qd, q=2.0)["entropy"]),
            }
            for dist in ("fix", "exp"):
                ens_qd = sample_qd_ensemble(qd_model, xi0=DEFAULT_XI0, xi_dist=dist, qmc=QMC_QD)
                m_qd, se_qd = eval_qd_disk_full(ens_qd, x0_B_qd, ell_B_qd)
                qd_d0_entry[dist] = {"mean": m_qd, "stderr": se_qd}

            curve_points: List[Dict[str, Any]] = []
            compute_vib = H in (2.5, 3.0, 3.75)

            for frac in fracs:
                d = float(frac * H)
                geom = make_isosceles_triangle(H, d)
                model = build_joint_covariance(geom, M_pts=31, M_J=DEFAULT_MJ, Lambda_UV=1.0 / DEFAULT_XI0)
                sigJ = np.sqrt(np.diag(model.Sigma_J))
                L_min = float(np.min(geom.lengths))
                pt: Dict[str, Any] = {
                    "d": d,
                    "d_over_H": float(frac),
                    "d_over_d_eq": float(d / (2.0 * H / SQRT3)),
                    "x_J": float(geom.x_J[0]),
                    "L_b": float(geom.lengths[0]),
                    "L_3": float(geom.lengths[2]),
                    "L_min": L_min,
                    "L_min_over_xi0": float(L_min / DEFAULT_XI0),
                    "theta_3_deg": float(math.degrees(geom.interior_angles[2])),
                    "sigma_Jx": float(sigJ[0]),
                    "sigma_Jy": float(sigJ[1]),
                    "sigma_J_tot": float(math.sqrt(float(np.trace(model.Sigma_J)))),
                    "anisotropy_Jy_over_Jx": float(sigJ[1] / sigJ[0]),
                }
                for dist in ("fix", "exp"):
                    ens = sample_y_ensemble(model, xi0=DEFAULT_XI0, xi_dist=dist, xi_mode="iid", qmc=QMC_SCAN)
                    res_A = optimize_protocol_A(ens, H, d)
                    res_B = optimize_protocol_B(ens, H, d)
                    pt[dist] = {"protocol_A": res_A, "protocol_B": res_B}

                if compute_vib:
                    x0A = pt["exp"]["protocol_A"]["best"]["prompt_4case"]["x0_opt"]
                    ellA = pt["exp"]["protocol_A"]["ell_star"]
                    x0B = pt["exp"]["protocol_B"]["best"]["prompt_4case"]["x0_opt"]
                    ellB = pt["exp"]["protocol_B"]["best"]["prompt_4case"]["ell_opt"]
                    pt["vibrational"] = compute_vibrational_point(
                        H, d, x0A, ellA, x0B, ellB, a=DEFAULT_XI0, M_J=DEFAULT_MJ, qd_chain=qd_vib_chain
                    )

                curve_points.append(pt)

            results["part2_collapse_curves"][H_key] = {
                "H": float(H),
                "R_eq": float(2.0 * H / 3.0),
                "d_eq": float(2.0 * H / SQRT3),
                "d_sqrt3H": float(SQRT3 * H),
                "d_steiner_obtuse": float(2.0 * SQRT3 * H),
                "d0_model_qd": qd_d0_entry,
                "points": curve_points,
            }
            _save_checkpoint(results)
            eq_pt = min(curve_points, key=lambda p: abs(p["d_over_H"] - 2.0 / SQRT3))
            print(
                f"  H={H:4.2f} ({len(curve_points)} pts, {time.time()-t_h:.1f}s) | "
                f"d=0 QD(B): fix={qd_d0_entry['fix']['mean']:.4f}, exp={qd_d0_entry['exp']['mean']:.4f} | "
                f"eq A(p4): fix={eq_pt['fix']['protocol_A']['best']['prompt_4case']['mean']:.4f}, "
                f"exp={eq_pt['exp']['protocol_A']['best']['prompt_4case']['mean']:.4f} | "
                f"eq A(ed): fix={eq_pt['fix']['protocol_A']['best']['exact_donnelly']['mean']:.4f}, "
                f"exp={eq_pt['exp']['protocol_A']['best']['exact_donnelly']['mean']:.4f}",
                flush=True,
            )
        print(f"Part 2 done in {time.time() - t_start:.1f}s\n", flush=True)

    # =======================================================================
    # PART 3: High-Precision Phase Boundaries d_crit(H, xi_0) at N = 32,768
    # =======================================================================
    hi_cache: Dict[Tuple, Dict[str, Any]] = {}

    if "3" in run_parts:
        H_part3 = args.H if args.H else sorted(float(k) for k in results["part2_collapse_curves"].keys())
        print(f"=== PART 3: High-Precision Phase Boundaries d_crit(H, xi_0) (N=32768, H={H_part3}) ===", flush=True)

        def _find_brackets_from_curve(
            pts: List[Dict[str, Any]],
            dist: str,
            protocol: str,
            conv: str,
            threshold: float,
            H_val: float,
        ) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]], Dict[str, Any]]:
            pkey = "protocol_A" if protocol == "A" else "protocol_B"
            ds = [p["d"] for p in pts]
            vals = [p[dist][pkey]["best"][conv]["mean"] for p in pts]
            i_max = int(np.argmax(vals))
            peak_info = {"d_peak": ds[i_max], "S_peak_scan": vals[i_max]}

            dq_bracket = None
            obt_bracket = None

            if vals[i_max] >= threshold - 0.015:
                if vals[0] > threshold:
                    dq_bracket = (0.008 * H_val, ds[0])
                else:
                    for i in range(i_max):
                        if vals[i] <= threshold <= vals[i + 1]:
                            dq_bracket = (ds[i], ds[i + 1])
                            break

            if vals[i_max] >= threshold - 0.015:
                for i in range(i_max, len(ds) - 1):
                    if vals[i] >= threshold >= vals[i + 1]:
                        obt_bracket = (ds[i], ds[i + 1])
                        break
                if obt_bracket is None and ds[-1] > 2.5 * H_val and vals[-1] > threshold:
                    obt_bracket = (ds[-1], 3.40 * H_val)

            return dq_bracket, obt_bracket, peak_info

        for H in H_part3:
            H_key = f"{H:.2f}"
            if (not args.force) and (H_key in results["part3_phase_boundaries_hi"]):
                print(f"  [skip] Part 3 H={H_key} already in checkpoint", flush=True)
                continue
            pts = results["part2_collapse_curves"][H_key]["points"]
            H_bound: Dict[str, Any] = {
                "H": float(H),
                "d_eq": float(2.0 * H / SQRT3),
                "d_steiner_obtuse": float(2.0 * SQRT3 * H),
            }

            for dist in ("fix", "exp"):
                H_bound[dist] = {}
                for proto in ("A", "B"):
                    H_bound[dist][proto] = {}
                    for conv in CONVENTIONS:
                        H_bound[dist][proto][conv] = {}
                        for tname, tval in (("2ln3", TWO_LN3), ("2.15ln3", THRESH_215)):
                            dq_br, obt_br, peak_info = _find_brackets_from_curve(pts, dist, proto, conv, tval, H)
                            entry: Dict[str, Any] = {"peak_scan": peak_info, "diquark": None, "obtuse": None}

                            if dq_br is not None:
                                d_lo, d_hi = dq_br
                                tol_d = 0.010 if (d_hi - d_lo) < 0.6 else 0.015
                                res_dq = find_crossing_hi(
                                    H, d_lo, d_hi, tval, proto, conv, dist,
                                    xi0=DEFAULT_XI0, M_J=DEFAULT_MJ, tol_d=tol_d, max_iter=4, cache=hi_cache,
                                )
                                entry["diquark"] = res_dq
                                if res_dq.get("bracketed"):
                                    print(
                                        f"  [DQ]  H={H:4.2f} {dist:3s} P-{proto} {conv:16s} {tname:7s}: "
                                        f"d_crit={res_dq['d_crit']:.4f} +/- {res_dq['sigma_d_num']:.4f} "
                                        f"(d/H={res_dq['d_crit_over_H']:.4f}, Lmin/xi0={res_dq['L_min_over_xi0']:.2f})",
                                        flush=True,
                                    )

                            if obt_br is not None and H in (2.5, 3.0, 3.75):
                                d_lo, d_hi = obt_br
                                res_obt = find_crossing_hi(
                                    H, d_lo, d_hi, tval, proto, conv, dist,
                                    xi0=DEFAULT_XI0, M_J=DEFAULT_MJ, tol_d=0.020, max_iter=4, cache=hi_cache,
                                )
                                entry["obtuse"] = res_obt
                                if res_obt.get("bracketed"):
                                    print(
                                        f"  [OBT] H={H:4.2f} {dist:3s} P-{proto} {conv:16s} {tname:7s}: "
                                        f"d_crit={res_obt['d_crit']:.4f} +/- {res_obt['sigma_d_num']:.4f} "
                                        f"(d/H={res_obt['d_crit_over_H']:.4f}, Lmin/xi0={res_obt['L_min_over_xi0']:.2f})",
                                        flush=True,
                                    )

                            H_bound[dist][proto][conv][tname] = entry

            # High-precision N=32768 peak verification at H=1.5, 2.0, 2.5 for Protocol B
            if H in (1.5, 2.0, 2.5):
                peak_hi: Dict[str, Any] = {}
                for dist in ("fix", "exp"):
                    p_scan_B = max(pts, key=lambda p: p[dist]["protocol_B"]["best"]["prompt_4case"]["mean"])
                    d_pk = p_scan_B["d"]
                    geom = make_isosceles_triangle(H, d_pk)
                    model = build_joint_covariance(geom, M_pts=31, M_J=DEFAULT_MJ, Lambda_UV=1.0 / DEFAULT_XI0)
                    ens = sample_y_ensemble(model, xi0=DEFAULT_XI0, xi_dist=dist, xi_mode="iid", qmc=QMC_HI)
                    rB = optimize_protocol_B(ens, H, d_pk)
                    peak_hi[dist] = {
                        "d_peak": float(d_pk),
                        "d_peak_over_H": float(d_pk / H),
                        "conventions": {
                            c: {
                                "mean": rB["best"][c]["mean"],
                                "stderr": rB["best"][c]["stderr"],
                                "deficit_below_2ln3": float(TWO_LN3 - rB["best"][c]["mean"]),
                                "x0_opt": rB["best"][c]["x0_opt"],
                                "ell_opt": rB["best"][c]["ell_opt"],
                            }
                            for c in CONVENTIONS
                        },
                    }
                H_bound["peak_B_hi_check"] = peak_hi

            results["part3_phase_boundaries_hi"][H_key] = H_bound
            _save_checkpoint(results)
        print(f"Part 3 done in {time.time() - t_start:.1f}s\n", flush=True)

    # =======================================================================
    # PART 4: xi_0 = 0.185 +/- 0.006 Propagation & M_J = 0 Benchmark (N=32768)
    # =======================================================================
    if "4" in run_parts:
        print("=== PART 4: xi_0 Uncertainty Propagation & M_J = 0 Check (N=32768) ===", flush=True)
        H_part4 = args.H if args.H else [2.5, 3.0]
        sens_store = results.setdefault("part4_sensitivity_and_MJ0", {"xi0_propagation": {}, "MJ_zero_check": {}})
        xi_prop = sens_store.setdefault("xi0_propagation", {})
        mj0_res = sens_store.setdefault("MJ_zero_check", {})

        for H_sens in H_part4:
            H_key = f"{H_sens:.2f}"
            convs_sens = ("exact_donnelly", "prompt_4case") if H_sens == 2.5 else ("prompt_4case", "exact_donnelly")

            if args.force or H_key not in xi_prop:
                xi_prop[H_key] = {"xi_values": [0.179, 0.185, 0.191], "diquark_2ln3": {}, "equilateral_peaks": {}}
                d_eq = 2.0 * H_sens / SQRT3
                geom_eq = make_isosceles_triangle(H_sens, d_eq)
                for xi_val in (0.179, 0.185, 0.191):
                    xkey = f"{xi_val:.3f}"
                    xi_prop[H_key]["equilateral_peaks"][xkey] = {}
                    model_eq = build_joint_covariance(geom_eq, M_pts=31, M_J=DEFAULT_MJ, Lambda_UV=1.0 / xi_val)
                    for dist in ("fix", "exp"):
                        ens_eq = sample_y_ensemble(model_eq, xi0=xi_val, xi_dist=dist, xi_mode="iid", qmc=QMC_HI)
                        ev = eval_y_3conv(ens_eq, float(geom_eq.x_J[0]), 0.32 * H_sens)
                        xi_prop[H_key]["equilateral_peaks"][xkey][dist] = {
                            c: {"mean": ev["conventions"][c]["mean"], "stderr": ev["conventions"][c]["stderr"]}
                            for c in CONVENTIONS
                        }

                for dist in ("fix", "exp"):
                    xi_prop[H_key]["diquark_2ln3"][dist] = {}
                    for proto in ("A", "B"):
                        xi_prop[H_key]["diquark_2ln3"][dist][proto] = {}
                        for conv in convs_sens:
                            base_res = results["part3_phase_boundaries_hi"][H_key][dist][proto][conv]["2ln3"]["diquark"]
                            if not (base_res and base_res.get("bracketed")):
                                xi_prop[H_key]["diquark_2ln3"][dist][proto][conv] = {"note": "below_2ln3_at_baseline"}
                                continue
                            d0 = base_res["d_crit"]
                            band: Dict[str, Any] = {"0.185": base_res}
                            for xi_val in (0.179, 0.191):
                                span = max(0.25, 0.25 * d0)
                                d_lo = max(0.02, d0 - span)
                                d_hi = min(d_eq, d0 + span)
                                if proto == "A":
                                    d_hi = min(d_eq, d0 + 0.35)
                                    d_lo = max(0.05, d0 - 0.35)
                                r_xi = find_crossing_hi(
                                    H_sens, d_lo, d_hi, TWO_LN3, proto, conv, dist,
                                    xi0=xi_val, M_J=DEFAULT_MJ, tol_d=0.015, max_iter=4, cache=hi_cache,
                                )
                                band[f"{xi_val:.3f}"] = r_xi
                            d_m = band["0.179"]["d_crit"] if band["0.179"].get("bracketed") else None
                            d_p = band["0.191"]["d_crit"] if band["0.191"].get("bracketed") else None
                            summary_band = {
                                "d_crit_central": float(d0),
                                "sigma_num": float(base_res["sigma_d_num"]),
                                "d_crit_xi0_0.179": d_m,
                                "d_crit_xi0_0.191": d_p,
                                "delta_xi0_halfwidth": float(0.5 * abs(d_p - d_m)) if (d_m is not None and d_p is not None) else None,
                            }
                            if summary_band["delta_xi0_halfwidth"] is not None:
                                print(
                                    f"  [xi0] H={H_sens:4.2f} {dist:3s} P-{proto} {conv:14s}: "
                                    f"d_crit = {d0:.4f} +/- {base_res['sigma_d_num']:.4f} (num) "
                                    f"+/- {summary_band['delta_xi0_halfwidth']:.4f} (xi0) "
                                    f"[{d_m:.4f}, {d_p:.4f}]",
                                    flush=True,
                                )
                            xi_prop[H_key]["diquark_2ln3"][dist][proto][conv] = {"summary": summary_band, "details": band}
                _save_checkpoint(results)

            if args.force or H_key not in mj0_res:
                mj0_res[H_key] = {"equilateral": {}, "diquark_2ln3": {}}
                d_eq = 2.0 * H_sens / SQRT3
                geom_eq = make_isosceles_triangle(H_sens, d_eq)
                model_eq = build_joint_covariance(geom_eq, M_pts=31, M_J=0.0, Lambda_UV=1.0 / DEFAULT_XI0)
                sigJ_eq = float(math.sqrt(model_eq.Sigma_J[0, 0]))
                mj0_res[H_key]["sigma_J_1d_eq"] = sigJ_eq

                for dist in ("fix", "exp"):
                    ens_eq = sample_y_ensemble(model_eq, xi0=DEFAULT_XI0, xi_dist=dist, xi_mode="iid", qmc=QMC_HI)
                    ev = eval_y_3conv(ens_eq, float(geom_eq.x_J[0]), 0.32 * H_sens)
                    mj0_res[H_key]["equilateral"][dist] = {
                        c: {"mean": ev["conventions"][c]["mean"], "stderr": ev["conventions"][c]["stderr"]}
                        for c in CONVENTIONS
                    }
                    print(
                        f"  [MJ=0 eq] H={H_sens:4.2f} {dist:3s} (sigJ={sigJ_eq:.4f}): "
                        f"p4={ev['conventions']['prompt_4case']['mean']:.4f}, "
                        f"ed={ev['conventions']['exact_donnelly']['mean']:.4f}, "
                        f"sc={ev['conventions']['strict_core_zero']['mean']:.4f}",
                        flush=True,
                    )

                    mj0_res[H_key]["diquark_2ln3"][dist] = {}
                    for proto in ("A", "B"):
                        mj0_res[H_key]["diquark_2ln3"][dist][proto] = {}
                        for conv in convs_sens:
                            base_res = results["part3_phase_boundaries_hi"][H_key][dist][proto][conv]["2ln3"]["diquark"]
                            if base_res and base_res.get("bracketed"):
                                d0 = base_res["d_crit"]
                                d_lo = max(0.02, d0 - 0.50)
                                d_hi = min(d_eq, d0 + 0.50)
                            else:
                                d_lo = 0.15 * H_sens if proto == "B" else 0.70 * H_sens
                                d_hi = d_eq if proto == "A" else 0.65 * H_sens
                            r_mj0 = find_crossing_hi(
                                H_sens, d_lo, d_hi, TWO_LN3, proto, conv, dist,
                                xi0=DEFAULT_XI0, M_J=0.0, tol_d=0.015, max_iter=4, cache=hi_cache,
                            )
                            mj0_res[H_key]["diquark_2ln3"][dist][proto][conv] = r_mj0
                            if r_mj0.get("bracketed"):
                                d_base_str = f"{base_res['d_crit']:.4f}" if (base_res and base_res.get("bracketed")) else "N/A"
                                print(
                                    f"  [MJ=0 DQ] H={H_sens:4.2f} {dist:3s} P-{proto} {conv:14s}: "
                                    f"d_crit={r_mj0['d_crit']:.4f} +/- {r_mj0['sigma_d_num']:.4f} (vs MJ=0.1355: {d_base_str})",
                                    flush=True,
                                )
                _save_checkpoint(results)
        print(f"Part 4 done in {time.time() - t_start:.1f}s\n", flush=True)

    results["meta"]["last_updated_elapsed_s"] = float(time.time() - t_start)
    _save_checkpoint(results)
    print(f"DONE (part={args.part}) in {time.time() - t_start:.1f}s -> {JSON_PATH}", flush=True)


if __name__ == "__main__":
    main()
