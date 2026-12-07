#!/usr/bin/env python3
"""High-resolution 2D spatial entanglement tomography maps and 1D axial cuts (PHYS-2026-001).

Computes exact CRN Sobol RQMC (method="exact_arcs") spatial tomography maps
\\tilde{S}_{internal}(x_0, y_0) and high-precision 1D x-axis cross-sections (y_0 = 0)
for:
  - Model-Y (`prompt_4case` AND `exact_donnelly` simultaneously on identical CRN samples)
  - Model-QD (single quark-diquark string, diquark at Q_2-Q_3 midpoint (-R/2, 0) to Q_1 (+R, 0))
  - Model-Delta (`fundamental` AND `half_weight` simultaneously on identical CRN samples)

Regimes:
  (i-a) Physical baryon scale (optimal probe):  R = 2.5, ell = 1.10 (P_exp, M_J = 0.1355, xi_0 = 0.185)
  (i-b) Physical baryon scale (small probe):    R = 2.5, ell = 0.65 (P_exp, M_J = 0.1355, xi_0 = 0.185)
  (ii-a) Intermediate / Delta-hollowing onset:  R = 4.0, ell = 1.15 (P_exp, M_J = 0.1355, xi_0 = 0.185)
  (ii-b) Deep asymptotic / hollowed-Delta:      R = 6.0, ell = 1.50 (P_exp, M_J = 0.1355, xi_0 = 0.185)
  (iii) Rigid classical benchmark (T4):         R = 2.5, ell = 0.65 (sigma_0 = 1e4, xi_0 = 1e-3, P_fix)

Symmetry exploitation:
  - Equilateral Model-Y & Model-Delta: exact D_3 6-fold symmetry via fundamental-wedge
    hexagonal lattice (spacing h = R/16 matching 41x41 Cartesian grid & hitting exact landmarks
    (0, 0), (-R/2, 0), (+R/2, 0), (+R, 0)) for smooth stochastic regimes, plus direct D_3-folded
    evaluation on the 41x41 Cartesian grid for the discontinuous rigid benchmark (zero interpolation).
  - Model-QD: exact y -> -y reflection symmetry evaluated directly on the 41x41 Cartesian grid.
  - 1D x-axis cuts (y_0 = 0): direct evaluation at N = 32768 (16 x 2^11) with explicit sigma_num.

Supports resumable per-item checkpoints in experiments/tomo2d/checkpoints/ and stage selection via
  --stage {2d_phys, 2d_asymp, 1d_a, 1d_b, merge, all}
"""

from __future__ import annotations

import os

# Prevent BLAS thread oversubscription when using multiprocessing workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator, LinearNDInterpolator

PROJECT_ROOT = Path("/home/antigravity/phys_2026_001")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tomography import (
    DEFAULT_LAMBDA_UV,
    DEFAULT_MJ,
    DEFAULT_SIGMA0,
    DEFAULT_XI0,
    LN3,
    RQMCConfig,
    build_delta_covariance,
    build_joint_covariance,
    build_single_string_covariance,
    evaluate_delta_disk_probe,
    evaluate_single_string_disk_probe,
    evaluate_y_disk_probe,
    make_symmetric_triangle,
    sample_delta_ensemble,
    sample_qd_ensemble,
    sample_y_ensemble,
)

OUT_DIR = PROJECT_ROOT / "experiments" / "tomo2d"
CKPT_DIR = OUT_DIR / "checkpoints"
FIG_DIR = PROJECT_ROOT / "figures"

# Exact D_3 symmetry group matrices for equilateral triangle with Q1=(R,0), Q2,Q3 at +-120 deg
_ROT120 = np.array([[-0.5, -0.5 * np.sqrt(3.0)], [0.5 * np.sqrt(3.0), -0.5]], dtype=np.float64)
_ROT240 = _ROT120.T.copy()
_REFL_X = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
D3_MATS = [
    np.eye(2, dtype=np.float64),
    _ROT120,
    _ROT240,
    _REFL_X,
    _ROT120 @ _REFL_X,
    _ROT240 @ _REFL_X,
]

_WORKER_CTX: Dict[str, Any] = {}


def _rqmc_mean_stderr(rep_vals: np.ndarray) -> Tuple[float, float]:
    vals = np.asarray(rep_vals, dtype=np.float64)
    B = vals.size
    mean = float(np.mean(vals))
    if B <= 1:
        return mean, 0.0
    return mean, float(np.std(vals, ddof=1) / np.sqrt(B))


def _fold_to_d3_wedge(pt: np.ndarray) -> np.ndarray:
    """Map an arbitrary 2D point into the fundamental D_3 wedge 0 <= theta <= pi/3."""
    x, y = float(pt[0]), float(pt[1])
    r = float(np.hypot(x, y))
    if r == 0.0:
        return np.array([0.0, 0.0], dtype=np.float64)
    theta = float(np.arctan2(y, x)) % (2.0 * np.pi)
    sector = theta % (2.0 * np.pi / 3.0)
    if sector > np.pi / 3.0:
        sector = (2.0 * np.pi / 3.0) - sector
    return np.array([r * np.cos(sector), r * np.sin(sector)], dtype=np.float64)


def _eval_y_point_both(ens_y, x0: np.ndarray, ell: float) -> Tuple[float, float, float, float]:
    """Evaluate Model-Y `prompt_4case` and `exact_donnelly` simultaneously on exact CRN samples."""
    B = ens_y.qmc.n_replicates
    quarks = ens_y.model.geom.quarks
    x0_arr = np.asarray(x0, dtype=np.float64)
    rep_prompt = np.empty(B, dtype=np.float64)
    rep_exact = np.empty(B, dtype=np.float64)
    cap = 2.0 * LN3

    for b in range(B):
        res = evaluate_y_disk_probe(
            quarks,
            ens_y.x_J[b],
            ens_y.curves[b],
            ens_y.xi[b],
            x0=x0_arr,
            ell=ell,
            strict_core_shell_zero=False,
            method="exact_arcs",
        )
        s_exact = res.s_int
        r_J = np.linalg.norm(ens_y.x_J[b] - x0_arr[None, :], axis=1)
        s_prompt = np.where(r_J >= ell, np.minimum(s_exact, cap), s_exact)
        rep_prompt[b] = float(np.mean(s_prompt))
        rep_exact[b] = float(np.mean(s_exact))

    m_p, e_p = _rqmc_mean_stderr(rep_prompt)
    m_e, e_e = _rqmc_mean_stderr(rep_exact)
    return m_p, e_p, m_e, e_e


def _eval_qd_point(ens_qd, x0: np.ndarray, ell: float) -> Tuple[float, float]:
    """Evaluate Model-QD single-string disk probe across all RQMC replicates."""
    B = ens_qd.qmc.n_replicates
    x0_arr = np.asarray(x0, dtype=np.float64)
    rep = np.empty(B, dtype=np.float64)
    for b in range(B):
        s_int = evaluate_single_string_disk_probe(
            ens_qd.model.p_start,
            ens_qd.model.p_end,
            ens_qd.curves[b],
            ens_qd.xi[b],
            x0=x0_arr,
            ell=ell,
            weight_per_crossing=2.0 * LN3,
            method="exact_arcs",
        )
        rep[b] = float(np.mean(s_int))
    return _rqmc_mean_stderr(rep)


def _eval_delta_point_both(ens_d, x0: np.ndarray, ell: float) -> Tuple[float, float, float, float]:
    """Evaluate Model-Delta `fundamental` and `half_weight` simultaneously (exact 0.5 factor)."""
    B = ens_d.qmc.n_replicates
    quarks = ens_d.model.geom.quarks
    x0_arr = np.asarray(x0, dtype=np.float64)
    rep = np.empty(B, dtype=np.float64)
    for b in range(B):
        s_int = evaluate_delta_disk_probe(
            quarks,
            ens_d.curves[b],
            ens_d.xi[b],
            x0=x0_arr,
            ell=ell,
            color_convention="fundamental",
            method="exact_arcs",
        )
        rep[b] = float(np.mean(s_int))
    m_f, e_f = _rqmc_mean_stderr(rep)
    return m_f, e_f, 0.5 * m_f, 0.5 * e_f


def _worker_eval_chunk(args: Tuple[str, np.ndarray]) -> np.ndarray:
    kind, pts = args
    ell = _WORKER_CTX["ell"]
    n = pts.shape[0]
    if kind == "Y":
        ens = _WORKER_CTX["ens_y"]
        out = np.empty((n, 4), dtype=np.float64)
        for i in range(n):
            out[i] = _eval_y_point_both(ens, pts[i], ell)
        return out
    elif kind == "QD":
        ens = _WORKER_CTX["ens_qd"]
        out = np.empty((n, 2), dtype=np.float64)
        for i in range(n):
            out[i] = _eval_qd_point(ens, pts[i], ell)
        return out
    elif kind == "Delta":
        ens = _WORKER_CTX["ens_d"]
        out = np.empty((n, 4), dtype=np.float64)
        for i in range(n):
            out[i] = _eval_delta_point_both(ens, pts[i], ell)
        return out
    else:
        raise ValueError(f"Unknown kind={kind!r}")


def _parallel_eval(kind: str, pts: np.ndarray, n_workers: int = 2) -> np.ndarray:
    n = pts.shape[0]
    cols = 2 if kind == "QD" else 4
    if n == 0:
        return np.empty((0, cols), dtype=np.float64)
    if n_workers <= 1 or n < 16:
        return _worker_eval_chunk((kind, pts))

    chunks = [pts[w::n_workers] for w in range(n_workers)]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        results = pool.map(_worker_eval_chunk, [(kind, c) for c in chunks])

    out = np.empty((n, cols), dtype=np.float64)
    for w in range(n_workers):
        out[w::n_workers] = results[w]
    return out


def _build_d3_hex_wedge(R: float, ell: float, quarks: np.ndarray, n_sub: int = 16) -> np.ndarray:
    """Build exact D_3 fundamental-wedge hexagonal lattice covering [-1.25R, 1.25R]^2."""
    h = R / float(n_sub)
    a1 = np.array([h, 0.0], dtype=np.float64)
    a2 = np.array([0.5 * h, 0.5 * np.sqrt(3.0) * h], dtype=np.float64)
    box_lim = 1.25 * R + 1.6 * h
    rmax = box_lim * np.sqrt(2.0) + h
    nmax = int(np.ceil(rmax / (0.5 * np.sqrt(3.0) * h))) + 2

    pts = []
    for i in range(0, nmax + 1):
        for j in range(0, nmax + 1):
            p = i * a1 + j * a2
            if np.hypot(p[0], p[1]) > rmax:
                continue
            needed = False
            for M in D3_MATS:
                q = M @ p
                if abs(q[0]) <= box_lim and abs(q[1]) <= box_lim:
                    needed = True
                    break
            if not needed:
                continue
            if np.all(np.linalg.norm(quarks - p[None, :], axis=1) > ell):
                pts.append(p)
    return np.asarray(pts, dtype=np.float64)


def _unfold_d3_and_interpolate(
    wedge_pts: np.ndarray,
    wedge_vals: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    valid_mask_2d: np.ndarray,
    clip_max: Optional[float] = None,
) -> np.ndarray:
    all_pts = []
    all_vals = []
    seen = set()
    for p, v in zip(wedge_pts, wedge_vals):
        for M in D3_MATS:
            q = M @ p
            key = (int(round(q[0] * 1e7)), int(round(q[1] * 1e7)))
            if key not in seen:
                seen.add(key)
                all_pts.append(q)
                all_vals.append(float(v))
    all_pts_arr = np.asarray(all_pts, dtype=np.float64)
    all_vals_arr = np.asarray(all_vals, dtype=np.float64)

    XX, YY = np.meshgrid(xs, ys)
    query = np.column_stack([XX[valid_mask_2d], YY[valid_mask_2d]])

    interp_ct = CloughTocher2DInterpolator(all_pts_arr, all_vals_arr)
    vals_q = interp_ct(query)

    nan_q = np.isnan(vals_q)
    if np.any(nan_q):
        interp_lin = LinearNDInterpolator(all_pts_arr, all_vals_arr)
        vals_q[nan_q] = interp_lin(query[nan_q])

    vals_q = np.maximum(vals_q, 0.0)
    if clip_max is not None:
        vals_q = np.minimum(vals_q, clip_max)

    grid = np.full(XX.shape, np.nan, dtype=np.float64)
    grid[valid_mask_2d] = vals_q
    return grid


def _compute_2d_regime(
    name: str,
    R: float,
    ell: float,
    sigma0: float,
    M_J: float,
    xi0: float,
    Lambda_UV: float,
    xi_dist: str,
    seed: int,
    n_grid: int = 41,
    m_pow: int = 10,
    n_replicates: int = 8,
    direct_cartesian_all: bool = False,
    n_workers: int = 2,
    force: bool = False,
) -> Dict[str, Any]:
    ckpt_path = CKPT_DIR / f"2d_{name}.json"
    if ckpt_path.exists() and not force:
        print(f"[2D Regime: {name}] Loaded from checkpoint {ckpt_path}", flush=True)
        with open(ckpt_path, "r", encoding="utf-8") as f:
            return json.load(f)

    t_start = time.perf_counter()
    print(
        f"\n[2D Regime: {name}] R={R}, ell={ell} (ell/R={ell/R:.4f}), "
        f"sigma0={sigma0:g}, M_J={M_J:.4f}, xi0={xi0:g}, dist={xi_dist}, "
        f"grid={n_grid}x{n_grid}, N={n_replicates * (1 << m_pow)}, "
        f"mode={'direct_cartesian' if direct_cartesian_all else 'D3_hex_wedge+y_refl'}",
        flush=True,
    )

    geom = make_symmetric_triangle(R)
    p_dq, p_q = geom.qd_endpoints(diquark_pair=(1, 2))
    qmc = RQMCConfig(m_pow=m_pow, n_replicates=n_replicates, seed=seed)

    model_y = build_joint_covariance(
        geom, M_pts=31, sigma0=sigma0, M_J=M_J, Lambda_UV=Lambda_UV, dirichlet_mode="mode_sum"
    )
    ens_y = sample_y_ensemble(model_y, xi0=xi0, xi_dist=xi_dist, xi_mode="iid", qmc=qmc)

    model_qd = build_single_string_covariance(
        p_dq, p_q, M_pts=31, sigma0=sigma0, Lambda_UV=Lambda_UV, dirichlet_mode="mode_sum"
    )
    ens_qd = sample_qd_ensemble(model_qd, xi0=xi0, xi_dist=xi_dist, qmc=qmc)

    model_d = build_delta_covariance(
        geom, M_pts=31, sigma0=sigma0, Lambda_UV=Lambda_UV, dirichlet_mode="mode_sum"
    )
    ens_d = sample_delta_ensemble(model_d, xi0=xi0, xi_dist=xi_dist, xi_mode="iid", qmc=qmc)

    # Exact 0.5 scaling check for Model-Delta
    test_pt = np.array([-0.5 * R, 0.0], dtype=np.float64)
    s_f_chk = evaluate_delta_disk_probe(
        geom.quarks, ens_d.curves[0], ens_d.xi[0], test_pt, ell, color_convention="fundamental", method="exact_arcs"
    )
    s_h_chk = evaluate_delta_disk_probe(
        geom.quarks, ens_d.curves[0], ens_d.xi[0], test_pt, ell, color_convention="half_weight", method="exact_arcs"
    )
    assert np.max(np.abs(0.5 * s_f_chk - s_h_chk)) < 1e-14

    _WORKER_CTX.clear()
    _WORKER_CTX["ens_y"] = ens_y
    _WORKER_CTX["ens_qd"] = ens_qd
    _WORKER_CTX["ens_d"] = ens_d
    _WORKER_CTX["ell"] = ell

    xs = np.linspace(-1.25 * R, 1.25 * R, n_grid)
    ys = np.linspace(-1.25 * R, 1.25 * R, n_grid)
    XX, YY = np.meshgrid(xs, ys)
    mid_iy = n_grid // 2

    q_dists_3 = np.sqrt(
        (XX[:, :, None] - geom.quarks[None, None, :, 0]) ** 2
        + (YY[:, :, None] - geom.quarks[None, None, :, 1]) ** 2
    )
    valid_y_delta = np.all(q_dists_3 > ell + 1e-12, axis=2)
    valid_y_delta = valid_y_delta & valid_y_delta[::-1, :]

    qd_sources = np.vstack([p_dq, p_q])
    qd_dists_2 = np.sqrt(
        (XX[:, :, None] - qd_sources[None, None, :, 0]) ** 2
        + (YY[:, :, None] - qd_sources[None, None, :, 1]) ** 2
    )
    valid_qd = np.all(qd_dists_2 > ell + 1e-12, axis=2)
    valid_qd = valid_qd & valid_qd[::-1, :]

    # 1. Model-QD: exact y -> -y reflection symmetry directly on upper half
    t0 = time.perf_counter()
    upper_valid_qd = valid_qd[mid_iy:, :]
    iy_rel, ix_rel = np.nonzero(upper_valid_qd)
    pts_qd = np.column_stack([xs[ix_rel], ys[mid_iy + iy_rel]])
    res_qd = _parallel_eval("QD", pts_qd, n_workers=n_workers)

    qd_mean = np.full((n_grid, n_grid), np.nan, dtype=np.float64)
    qd_err = np.full((n_grid, n_grid), np.nan, dtype=np.float64)
    for k in range(pts_qd.shape[0]):
        iy = mid_iy + int(iy_rel[k])
        ix = int(ix_rel[k])
        qd_mean[iy, ix] = res_qd[k, 0]
        qd_err[iy, ix] = res_qd[k, 1]
        if iy > mid_iy:
            iy_mir = n_grid - 1 - iy
            qd_mean[iy_mir, ix] = res_qd[k, 0]
            qd_err[iy_mir, ix] = res_qd[k, 1]
    dt_qd = time.perf_counter() - t0
    print(f"  Model-QD done: {pts_qd.shape[0]} upper-half pts in {dt_qd:.2f}s", flush=True)

    # 2. Model-Y & Model-Delta
    interp_check: Dict[str, Any] = {"used_d3_hex_interpolation": not direct_cartesian_all}

    if direct_cartesian_all:
        t0 = time.perf_counter()
        upper_valid_yd = valid_y_delta[mid_iy:, :]
        iy_yd, ix_yd = np.nonzero(upper_valid_yd)
        raw_pts = np.column_stack([xs[ix_yd], ys[mid_iy + iy_yd]])
        folded_pts = np.array([_fold_to_d3_wedge(p) for p in raw_pts], dtype=np.float64)

        res_y = _parallel_eval("Y", folded_pts, n_workers=n_workers)
        dt_y = time.perf_counter() - t0
        print(f"  Model-Y (direct D3-folded) done: {folded_pts.shape[0]} pts in {dt_y:.2f}s", flush=True)

        t0 = time.perf_counter()
        res_d = _parallel_eval("Delta", folded_pts, n_workers=n_workers)
        dt_d = time.perf_counter() - t0
        print(f"  Model-Delta (direct D3-folded) done: {folded_pts.shape[0]} pts in {dt_d:.2f}s", flush=True)

        y_prompt_mean = np.full((n_grid, n_grid), np.nan, dtype=np.float64)
        y_prompt_err = np.full((n_grid, n_grid), np.nan, dtype=np.float64)
        y_exact_mean = np.full((n_grid, n_grid), np.nan, dtype=np.float64)
        y_exact_err = np.full((n_grid, n_grid), np.nan, dtype=np.float64)
        d_fund_mean = np.full((n_grid, n_grid), np.nan, dtype=np.float64)
        d_fund_err = np.full((n_grid, n_grid), np.nan, dtype=np.float64)
        d_half_mean = np.full((n_grid, n_grid), np.nan, dtype=np.float64)
        d_half_err = np.full((n_grid, n_grid), np.nan, dtype=np.float64)

        for k in range(folded_pts.shape[0]):
            iy = mid_iy + int(iy_yd[k])
            ix = int(ix_yd[k])
            for arr, val in (
                (y_prompt_mean, res_y[k, 0]),
                (y_prompt_err, res_y[k, 1]),
                (y_exact_mean, res_y[k, 2]),
                (y_exact_err, res_y[k, 3]),
                (d_fund_mean, res_d[k, 0]),
                (d_fund_err, res_d[k, 1]),
                (d_half_mean, res_d[k, 2]),
                (d_half_err, res_d[k, 3]),
            ):
                arr[iy, ix] = val
                if iy > mid_iy:
                    arr[n_grid - 1 - iy, ix] = val
        n_eval_yd = int(folded_pts.shape[0])
    else:
        wedge_pts = _build_d3_hex_wedge(R, ell, geom.quarks, n_sub=16)
        n_eval_yd = int(wedge_pts.shape[0])

        t0 = time.perf_counter()
        res_y = _parallel_eval("Y", wedge_pts, n_workers=n_workers)
        dt_y = time.perf_counter() - t0
        print(f"  Model-Y (D3 hex wedge) done: {n_eval_yd} pts in {dt_y:.2f}s", flush=True)

        t0 = time.perf_counter()
        res_d = _parallel_eval("Delta", wedge_pts, n_workers=n_workers)
        dt_d = time.perf_counter() - t0
        print(f"  Model-Delta (D3 hex wedge) done: {n_eval_yd} pts in {dt_d:.2f}s", flush=True)

        y_prompt_mean = _unfold_d3_and_interpolate(wedge_pts, res_y[:, 0], xs, ys, valid_y_delta, clip_max=3.0 * LN3)
        y_prompt_err = _unfold_d3_and_interpolate(wedge_pts, res_y[:, 1], xs, ys, valid_y_delta)
        y_exact_mean = _unfold_d3_and_interpolate(wedge_pts, res_y[:, 2], xs, ys, valid_y_delta)
        y_exact_err = _unfold_d3_and_interpolate(wedge_pts, res_y[:, 3], xs, ys, valid_y_delta)

        d_fund_mean = _unfold_d3_and_interpolate(wedge_pts, res_d[:, 0], xs, ys, valid_y_delta)
        d_fund_err = _unfold_d3_and_interpolate(wedge_pts, res_d[:, 1], xs, ys, valid_y_delta)
        d_half_mean = 0.5 * d_fund_mean
        d_half_err = 0.5 * d_fund_err

        # Verify interpolation accuracy against direct evaluation on 6 interior off-axis points
        rng = np.random.default_rng(seed + 99)
        iy_v, ix_v = np.nonzero(valid_y_delta)
        off_axis = (iy_v != mid_iy) & (np.abs(xs[ix_v]) < 1.0 * R) & (np.abs(ys[iy_v]) < 1.0 * R)
        cand = np.nonzero(off_axis)[0]
        pick = rng.choice(cand, size=min(6, cand.size), replace=False)
        chk_pts = np.array([_fold_to_d3_wedge([xs[ix_v[c]], ys[iy_v[c]]]) for c in pick])
        direct_y = _parallel_eval("Y", chk_pts, n_workers=n_workers)
        direct_d = _parallel_eval("Delta", chk_pts, n_workers=n_workers)
        y_diffs = [abs(float(y_prompt_mean[iy_v[c], ix_v[c]] - direct_y[k, 0])) for k, c in enumerate(pick)]
        d_diffs = [abs(float(d_fund_mean[iy_v[c], ix_v[c]] - direct_d[k, 0])) for k, c in enumerate(pick)]
        interp_check.update(
            {
                "n_wedge_pts": n_eval_yd,
                "verify_n_pts": int(len(pick)),
                "verify_y_prompt_max_abs_diff": float(max(y_diffs)),
                "verify_y_prompt_rms_diff": float(np.sqrt(np.mean(np.square(y_diffs)))),
                "verify_delta_fund_max_abs_diff": float(max(d_diffs)),
                "verify_delta_fund_rms_diff": float(np.sqrt(np.mean(np.square(d_diffs)))),
            }
        )
        print(
            f"  D3-hex interp check ({len(pick)} pts): "
            f"Y max_diff={interp_check['verify_y_prompt_max_abs_diff']:.4f} (rms={interp_check['verify_y_prompt_rms_diff']:.4f}), "
            f"Delta max_diff={interp_check['verify_delta_fund_max_abs_diff']:.4f}",
            flush=True,
        )

    ix_origin = mid_iy
    ix_edge_mid = int(np.argmin(np.abs(xs - (-0.5 * R))))
    ix_arm_mid = int(np.argmin(np.abs(xs - (+0.5 * R))))

    def _stats_2d(arr: np.ndarray, err_arr: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
        vals = arr[mask]
        max_idx = int(np.argmax(vals))
        iy_m, ix_m = np.nonzero(mask)
        iy_pk, ix_pk = int(iy_m[max_idx]), int(ix_m[max_idx])
        return {
            "origin_val": None if np.isnan(arr[mid_iy, ix_origin]) else float(arr[mid_iy, ix_origin]),
            "origin_err": None if np.isnan(err_arr[mid_iy, ix_origin]) else float(err_arr[mid_iy, ix_origin]),
            "edge_mid_val": None if np.isnan(arr[mid_iy, ix_edge_mid]) else float(arr[mid_iy, ix_edge_mid]),
            "edge_mid_err": None if np.isnan(err_arr[mid_iy, ix_edge_mid]) else float(err_arr[mid_iy, ix_edge_mid]),
            "arm1_mid_val": None if np.isnan(arr[mid_iy, ix_arm_mid]) else float(arr[mid_iy, ix_arm_mid]),
            "arm1_mid_err": None if np.isnan(err_arr[mid_iy, ix_arm_mid]) else float(err_arr[mid_iy, ix_arm_mid]),
            "global_max_val": float(arr[iy_pk, ix_pk]),
            "global_max_err": float(err_arr[iy_pk, ix_pk]),
            "global_max_xy": [float(xs[ix_pk]), float(ys[iy_pk])],
            "global_min_val": float(np.min(vals)),
        }

    stats = {
        "Y_prompt_4case": _stats_2d(y_prompt_mean, y_prompt_err, valid_y_delta),
        "Y_exact_donnelly": _stats_2d(y_exact_mean, y_exact_err, valid_y_delta),
        "QD": _stats_2d(qd_mean, qd_err, valid_qd),
        "Delta_fundamental": _stats_2d(d_fund_mean, d_fund_err, valid_y_delta),
        "Delta_half_weight": _stats_2d(d_half_mean, d_half_err, valid_y_delta),
    }

    d_orig = stats["Delta_fundamental"]["origin_val"]
    d_edge = stats["Delta_fundamental"]["edge_mid_val"]
    stats["Delta_cavity_contrast_fund"] = {
        "origin_minus_edge_mid": float(d_orig - d_edge) if (d_orig is not None and d_edge is not None) else None,
        "origin_over_edge_mid": float(d_orig / d_edge) if (d_orig is not None and d_edge and d_edge > 1e-12) else None,
        "is_hollow_cavity": bool(d_orig is not None and d_edge is not None and d_orig < d_edge),
    }

    dt_tot = time.perf_counter() - t_start
    print(
        f"  [{name}] Summary ({dt_tot:.1f}s): "
        f"Y_prompt(0)={stats['Y_prompt_4case']['origin_val']:.4f} (max={stats['Y_prompt_4case']['global_max_val']:.4f}), "
        f"Y_exact(0)={stats['Y_exact_donnelly']['origin_val']:.4f} (max={stats['Y_exact_donnelly']['global_max_val']:.4f}), "
        f"QD(0)={stats['QD']['origin_val']:.4f} (max={stats['QD']['global_max_val']:.4f}), "
        f"Delta_fund(0)={d_orig:.4f} vs edge(-R/2,0)={d_edge:.4f}",
        flush=True,
    )

    def _to_json_2d(arr: np.ndarray) -> List[List[Optional[float]]]:
        return [[None if np.isnan(v) else round(float(v), 6) for v in row] for row in arr]

    out = {
        "name": name,
        "params": {
            "R": float(R),
            "ell": float(ell),
            "ell_over_R": float(ell / R),
            "sigma0": float(sigma0),
            "M_J": float(M_J),
            "xi0": float(xi0),
            "Lambda_UV": float(Lambda_UV),
            "xi_dist": xi_dist,
            "n_grid": int(n_grid),
            "n_total_rqmc": int(qmc.n_total),
            "m_pow": int(m_pow),
            "n_replicates": int(n_replicates),
            "seed": int(seed),
            "junction_rms_1d": float(np.sqrt(model_y.Sigma_J[0, 0])),
            "junction_rms_2d": float(np.sqrt(model_y.Sigma_J[0, 0] + model_y.Sigma_J[1, 1])),
        },
        "geometry": {
            "quarks": geom.quarks.tolist(),
            "x_J_star": geom.x_J.tolist(),
            "qd_diquark": p_dq.tolist(),
            "qd_quark": p_q.tolist(),
        },
        "x_grid": [round(float(x), 6) for x in xs],
        "y_grid": [round(float(y), 6) for y in ys],
        "valid_mask_y_delta": valid_y_delta.tolist(),
        "valid_mask_qd": valid_qd.tolist(),
        "maps": {
            "Y_prompt_4case": {"mean": _to_json_2d(y_prompt_mean), "stderr": _to_json_2d(y_prompt_err)},
            "Y_exact_donnelly": {"mean": _to_json_2d(y_exact_mean), "stderr": _to_json_2d(y_exact_err)},
            "QD": {"mean": _to_json_2d(qd_mean), "stderr": _to_json_2d(qd_err)},
            "Delta_fundamental": {"mean": _to_json_2d(d_fund_mean), "stderr": _to_json_2d(d_fund_err)},
            "Delta_half_weight": {"mean": _to_json_2d(d_half_mean), "stderr": _to_json_2d(d_half_err)},
        },
        "stats": stats,
        "symmetry_and_interp": interp_check,
        "timing_sec": {
            "total": round(dt_tot, 2),
            "model_y": round(dt_y, 2),
            "model_qd": round(dt_qd, 2),
            "model_delta": round(dt_d, 2),
            "n_eval_yd": n_eval_yd,
            "n_eval_qd": int(pts_qd.shape[0]),
        },
    }

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    with open(ckpt_path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"  Saved checkpoint {ckpt_path}", flush=True)
    return out


def _build_1d_xgrid(R: float, ell: float) -> np.ndarray:
    coarse = np.linspace(-1.25 * R, 1.25 * R, 51)
    fine_center = np.linspace(-0.60 * R, 0.60 * R, 37)
    eps = 0.015 * R
    extras = [
        -0.5 * R,
        0.0,
        0.5 * R,
        R - ell - eps,
        R + ell + eps,
        -0.5 * R - ell - eps,
        -0.5 * R + ell + eps,
    ]
    extras = [x for x in extras if -1.25 * R <= x <= 1.25 * R]
    x_all = np.sort(np.concatenate([coarse, fine_center, np.array(extras, dtype=np.float64)]))
    keep = [x_all[0]]
    for x in x_all[1:]:
        if x - keep[-1] > 1e-3 * R:
            keep.append(x)
    return np.asarray(keep, dtype=np.float64)


def _compute_1d_profile(
    name: str,
    R: float,
    ell: float,
    sigma0: float = DEFAULT_SIGMA0,
    M_J: float = DEFAULT_MJ,
    xi0: float = DEFAULT_XI0,
    Lambda_UV: float = DEFAULT_LAMBDA_UV,
    xi_dist: str = "exp",
    seed: int = 2026301,
    m_pow: int = 11,
    n_replicates: int = 16,
    n_workers: int = 2,
    force: bool = False,
) -> Dict[str, Any]:
    ckpt_path = CKPT_DIR / f"1d_{name}.json"
    if ckpt_path.exists() and not force:
        print(f"[1D Cut: {name}] Loaded from checkpoint {ckpt_path}", flush=True)
        with open(ckpt_path, "r", encoding="utf-8") as f:
            return json.load(f)

    t_start = time.perf_counter()
    print(
        f"\n[1D Cut: {name}] R={R}, ell={ell} (ell/R={ell/R:.4f}), "
        f"N={n_replicates * (1 << m_pow)} ({n_replicates}x2^{m_pow})",
        flush=True,
    )
    geom = make_symmetric_triangle(R)
    p_dq, p_q = geom.qd_endpoints(diquark_pair=(1, 2))
    qmc = RQMCConfig(m_pow=m_pow, n_replicates=n_replicates, seed=seed)

    model_y = build_joint_covariance(
        geom, M_pts=31, sigma0=sigma0, M_J=M_J, Lambda_UV=Lambda_UV, dirichlet_mode="mode_sum"
    )
    ens_y = sample_y_ensemble(model_y, xi0=xi0, xi_dist=xi_dist, xi_mode="iid", qmc=qmc)

    model_qd = build_single_string_covariance(
        p_dq, p_q, M_pts=31, sigma0=sigma0, Lambda_UV=Lambda_UV, dirichlet_mode="mode_sum"
    )
    ens_qd = sample_qd_ensemble(model_qd, xi0=xi0, xi_dist=xi_dist, qmc=qmc)

    model_d = build_delta_covariance(
        geom, M_pts=31, sigma0=sigma0, Lambda_UV=Lambda_UV, dirichlet_mode="mode_sum"
    )
    ens_d = sample_delta_ensemble(model_d, xi0=xi0, xi_dist=xi_dist, xi_mode="iid", qmc=qmc)

    _WORKER_CTX.clear()
    _WORKER_CTX["ens_y"] = ens_y
    _WORKER_CTX["ens_qd"] = ens_qd
    _WORKER_CTX["ens_d"] = ens_d
    _WORKER_CTX["ell"] = ell

    xs = _build_1d_xgrid(R, ell)
    n_x = xs.size
    pts_all = np.column_stack([xs, np.zeros(n_x, dtype=np.float64)])

    valid_yd = np.all(np.linalg.norm(pts_all[:, None, :] - geom.quarks[None, :, :], axis=2) > ell, axis=1)
    qd_sources = np.vstack([p_dq, p_q])
    valid_qd = np.all(np.linalg.norm(pts_all[:, None, :] - qd_sources[None, :, :], axis=2) > ell, axis=1)

    idx_yd = np.nonzero(valid_yd)[0]
    idx_qd = np.nonzero(valid_qd)[0]

    res_y = _parallel_eval("Y", pts_all[idx_yd], n_workers=n_workers)
    res_qd = _parallel_eval("QD", pts_all[idx_qd], n_workers=n_workers)
    res_d = _parallel_eval("Delta", pts_all[idx_yd], n_workers=n_workers)

    def _scatter(idx: np.ndarray, vals: np.ndarray) -> List[Optional[float]]:
        arr = np.full(n_x, np.nan, dtype=np.float64)
        arr[idx] = vals
        return [None if np.isnan(v) else round(float(v), 6) for v in arr]

    i_orig = int(np.argmin(np.abs(xs - 0.0)))
    i_edge = int(np.argmin(np.abs(xs - (-0.5 * R))))
    i_arm = int(np.argmin(np.abs(xs - (+0.5 * R))))

    profiles = {
        "Y_prompt_4case": {"mean": _scatter(idx_yd, res_y[:, 0]), "stderr": _scatter(idx_yd, res_y[:, 1])},
        "Y_exact_donnelly": {"mean": _scatter(idx_yd, res_y[:, 2]), "stderr": _scatter(idx_yd, res_y[:, 3])},
        "QD": {"mean": _scatter(idx_qd, res_qd[:, 0]), "stderr": _scatter(idx_qd, res_qd[:, 1])},
        "Delta_fundamental": {"mean": _scatter(idx_yd, res_d[:, 0]), "stderr": _scatter(idx_yd, res_d[:, 1])},
        "Delta_half_weight": {"mean": _scatter(idx_yd, res_d[:, 2]), "stderr": _scatter(idx_yd, res_d[:, 3])},
    }

    landmarks = {}
    for k, prof in profiles.items():
        landmarks[k] = {
            "origin_x0": {"mean": prof["mean"][i_orig], "stderr": prof["stderr"][i_orig]},
            "edge_mid_x_mR2": {"mean": prof["mean"][i_edge], "stderr": prof["stderr"][i_edge]},
            "arm1_mid_x_pR2": {"mean": prof["mean"][i_arm], "stderr": prof["stderr"][i_arm]},
            "max_along_x": float(max(v for v in prof["mean"] if v is not None)),
        }

    dt = time.perf_counter() - t_start
    print(
        f"  [1D {name}] done ({dt:.1f}s, {n_x} x-pts): "
        f"Y_prompt(0)={landmarks['Y_prompt_4case']['origin_x0']['mean']:.4f}+/-{landmarks['Y_prompt_4case']['origin_x0']['stderr']:.4f}, "
        f"Y_exact(0)={landmarks['Y_exact_donnelly']['origin_x0']['mean']:.4f}+/-{landmarks['Y_exact_donnelly']['origin_x0']['stderr']:.4f}, "
        f"QD(0)={landmarks['QD']['origin_x0']['mean']:.4f}+/-{landmarks['QD']['origin_x0']['stderr']:.4f}, "
        f"Delta_fund(0)={landmarks['Delta_fundamental']['origin_x0']['mean']:.4f} vs edge(-R/2)={landmarks['Delta_fundamental']['edge_mid_x_mR2']['mean']:.4f}",
        flush=True,
    )

    out = {
        "name": name,
        "params": {
            "R": float(R),
            "ell": float(ell),
            "ell_over_R": float(ell / R),
            "sigma0": float(sigma0),
            "M_J": float(M_J),
            "xi0": float(xi0),
            "Lambda_UV": float(Lambda_UV),
            "xi_dist": xi_dist,
            "n_total_rqmc": int(qmc.n_total),
            "m_pow": int(m_pow),
            "n_replicates": int(n_replicates),
            "seed": int(seed),
        },
        "x_vals": [round(float(x), 6) for x in xs],
        "valid_mask_y_delta": valid_yd.tolist(),
        "valid_mask_qd": valid_qd.tolist(),
        "profiles": profiles,
        "landmarks": landmarks,
        "timing_sec": round(dt, 2),
    }

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    with open(ckpt_path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"  Saved checkpoint {ckpt_path}", flush=True)
    return out


def _get_regime_2d_specs() -> Dict[str, Dict[str, Any]]:
    sigma0_rigid = 1e4
    return {
        "R2p5_ell1p10": dict(
            R=2.5, ell=1.10, sigma0=DEFAULT_SIGMA0, M_J=DEFAULT_MJ, xi0=DEFAULT_XI0,
            Lambda_UV=DEFAULT_LAMBDA_UV, xi_dist="exp", seed=2026201,
            n_grid=41, m_pow=10, n_replicates=8, direct_cartesian_all=False,
        ),
        "R2p5_ell0p65": dict(
            R=2.5, ell=0.65, sigma0=DEFAULT_SIGMA0, M_J=DEFAULT_MJ, xi0=DEFAULT_XI0,
            Lambda_UV=DEFAULT_LAMBDA_UV, xi_dist="exp", seed=2026202,
            n_grid=41, m_pow=10, n_replicates=8, direct_cartesian_all=False,
        ),
        "R4p0_ell1p15": dict(
            R=4.0, ell=1.15, sigma0=DEFAULT_SIGMA0, M_J=DEFAULT_MJ, xi0=DEFAULT_XI0,
            Lambda_UV=DEFAULT_LAMBDA_UV, xi_dist="exp", seed=2026203,
            n_grid=41, m_pow=10, n_replicates=8, direct_cartesian_all=False,
        ),
        "R6p0_ell1p50": dict(
            R=6.0, ell=1.50, sigma0=DEFAULT_SIGMA0, M_J=DEFAULT_MJ, xi0=DEFAULT_XI0,
            Lambda_UV=DEFAULT_LAMBDA_UV, xi_dist="exp", seed=2026205,
            n_grid=41, m_pow=10, n_replicates=8, direct_cartesian_all=False,
        ),
        "rigid_R2p5_ell0p65": dict(
            R=2.5, ell=0.65, sigma0=sigma0_rigid, M_J=DEFAULT_MJ * np.sqrt(sigma0_rigid),
            xi0=1e-3, Lambda_UV=DEFAULT_LAMBDA_UV * np.sqrt(sigma0_rigid), xi_dist="fix",
            seed=2026204, n_grid=41, m_pow=8, n_replicates=8, direct_cartesian_all=True,
        ),
    }


def _get_profile_1d_specs() -> Dict[str, Dict[str, Any]]:
    return {
        "R2p5_ell1p10": dict(R=2.5, ell=1.10, seed=2026301, m_pow=11, n_replicates=16),
        "R2p5_ell0p65": dict(R=2.5, ell=0.65, seed=2026302, m_pow=11, n_replicates=16),
        "R4p0_ell1p15": dict(R=4.0, ell=1.15, seed=2026303, m_pow=11, n_replicates=16),
        "R6p0_ell1p50": dict(R=6.0, ell=1.50, seed=2026304, m_pow=11, n_replicates=16),
    }


def merge_and_save() -> Path:
    specs_2d = _get_regime_2d_specs()
    specs_1d = _get_profile_1d_specs()

    regimes_2d = {}
    tot_time = 0.0
    for k in specs_2d:
        p = CKPT_DIR / f"2d_{k}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing 2D checkpoint: {p}")
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        regimes_2d[k] = d
        tot_time += float(d["timing_sec"]["total"])

    profiles_1d = {}
    for k in specs_1d:
        p = CKPT_DIR / f"1d_{k}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing 1D checkpoint: {p}")
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        profiles_1d[k] = d
        tot_time += float(d["timing_sec"])

    results = {
        "metadata": {
            "project": "PHYS-2026-001",
            "description": "High-resolution 2D spatial entanglement tomography maps and 1D x-axis cross-sections",
            "constants": {
                "ln3": LN3,
                "2ln3": 2.0 * LN3,
                "2p15ln3": 2.15 * LN3,
                "3ln3": 3.0 * LN3,
                "sqrt_sigma0_MeV": 440.0,
                "hbar_c_MeV_fm": 197.3269804,
                "scale_fm_per_unit": 197.3269804 / 440.0,
            },
            "total_compute_sec": round(tot_time, 2),
        },
        "maps_2d": regimes_2d,
        "profiles_1d": profiles_1d,
    }

    out_json = OUT_DIR / "tomo2d_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nMerged and saved {out_json} ({out_json.stat().st_size / 1e6:.2f} MB), total compute={tot_time:.1f}s", flush=True)
    return out_json


def main() -> None:
    parser = argparse.ArgumentParser(description="PHYS-2026-001 2D & 1D Entanglement Tomography")
    parser.add_argument(
        "--stage",
        choices=["2d_phys", "2d_asymp", "1d_a", "1d_b", "merge", "all"],
        default="all",
        help="Execution stage (with automatic checkpointing).",
    )
    parser.add_argument("--force", action="store_true", help="Recompute even if checkpoint exists.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    n_workers = min(2, os.cpu_count() or 1)
    specs_2d = _get_regime_2d_specs()
    specs_1d = _get_profile_1d_specs()

    print(f"Running PHYS-2026-001 Tomography [stage={args.stage}, n_workers={n_workers}]", flush=True)

    if args.stage in ("2d_phys", "all"):
        for k in ("R2p5_ell1p10", "R2p5_ell0p65", "rigid_R2p5_ell0p65"):
            _compute_2d_regime(name=k, n_workers=n_workers, force=args.force, **specs_2d[k])

    if args.stage in ("2d_asymp", "all"):
        for k in ("R4p0_ell1p15", "R6p0_ell1p50"):
            _compute_2d_regime(name=k, n_workers=n_workers, force=args.force, **specs_2d[k])

    if args.stage in ("1d_a", "all"):
        for k in ("R2p5_ell1p10", "R2p5_ell0p65"):
            _compute_1d_profile(name=k, n_workers=n_workers, force=args.force, **specs_1d[k])

    if args.stage in ("1d_b", "all"):
        for k in ("R4p0_ell1p15", "R6p0_ell1p50"):
            _compute_1d_profile(name=k, n_workers=n_workers, force=args.force, **specs_1d[k])

    if args.stage in ("merge", "all"):
        merge_and_save()


if __name__ == "__main__":
    main()
