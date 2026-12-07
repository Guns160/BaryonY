"""Exact 2D flux-tube curve reconstruction and finite-radius boundary-crossing evaluators.

Implements:
- Exact instantaneous 2D curve reconstruction:
    gamma_m(s_m) = x_J^* + [s_m + (1 - s_m/L_m)(eta_J . e_hat_m)] e_hat_m + u_m(s_m) n_hat_m
- Exact analytical continuous-circle arc intersection engine ("exact_arcs") with zero
  angular discretization error for arbitrary xi > 0 (down to xi ~ 1e-12 for rigid limits
  and exponential small-xi tails), PLUS an explicit N_phi angular grid evaluator
  ("angular_grid") for convergence cross-checks against N_phi = 360 / 720 / 1440.
- Full-boundary-crossing entanglement entropy evaluators for:
    * Model-Y (disk probe V = B_ell(x_0), with strict_core_shell_zero sensitivity toggle)
    * Model-QD (single quark-diquark flux tube, bounded by 2 ln 3)
    * Model-Delta (3 independent edge strings, supporting "fundamental" and "half_weight")
    * Thin-slab & finite-length 2D rectangular strip probes (for T3 ASV26 benchmark)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.integrate import quad
from scipy.special import erf

from .est_propagator import DeltaModel, JointGaussianModel, SingleStringModel

LN3 = float(np.log(3.0))
TWO_PI = 2.0 * np.pi


# ---------------------------------------------------------------------------
# Instantaneous 2D curve reconstruction
# ---------------------------------------------------------------------------


def reconstruct_y_curves(
    model: JointGaussianModel,
    z_samples: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reconstruct instantaneous 2D junction positions and 3-arm polylines.

    Parameters
    ----------
    model : JointGaussianModel
        EST Gaussian model containing geometry and arm grids.
    z_samples : np.ndarray, shape (N, 2 + 3*M_pts)
        Sampled state vectors [eta_{J,x}, eta_{J,y}, u_1(...), u_2(...), u_3(...)].

    Returns
    -------
    x_J : np.ndarray, shape (N, 2)
        Instantaneous junction coordinates x_J^* + eta_J.
    curves : np.ndarray, shape (N, 3, M_pts + 2, 2)
        Polyline vertices for each of the 3 arms, from s=0 (at x_J) to s=L_m (at x_m).
    """
    z = np.asarray(z_samples, dtype=np.float64)
    if z.ndim == 1:
        z = z[None, :]
    N = z.shape[0]
    M = model.M_pts
    geom = model.geom

    eta_J = z[:, :2]  # (N, 2)
    x_J = geom.x_J[None, :] + eta_J  # (N, 2)

    curves = np.empty((N, 3, M + 2, 2), dtype=np.float64)
    for m in range(3):
        L_m = float(geom.lengths[m])
        e_m = geom.e_hat[m]
        n_m = geom.n_hat[m]
        s_int = model.s_grids[m]  # (M,)
        s_full = np.empty(M + 2, dtype=np.float64)
        s_full[0] = 0.0
        s_full[1 : M + 1] = s_int
        s_full[M + 1] = L_m

        # Longitudinal stretch: s_m + (1 - s_m / L_m) * (eta_J . e_m)
        eta_par = eta_J @ e_m  # (N,)
        eta_perp = eta_J @ n_m  # (N,)
        one_m_frac = 1.0 - s_full / L_m  # (M+2,)
        lon = s_full[None, :] + eta_par[:, None] * one_m_frac[None, :]  # (N, M+2)

        # Transverse profile u_m(s_m) with u_m(0) = eta_J . n_m and u_m(L_m) = 0
        u_full = np.zeros((N, M + 2), dtype=np.float64)
        u_full[:, 0] = eta_perp
        u_full[:, 1 : M + 1] = z[:, 2 + m * M : 2 + (m + 1) * M]

        curves[:, m, :, 0] = geom.x_J[0] + lon * e_m[0] + u_full * n_m[0]
        curves[:, m, :, 1] = geom.x_J[1] + lon * e_m[1] + u_full * n_m[1]

    return x_J, curves


def reconstruct_single_string_curves(
    model: SingleStringModel,
    u_samples: np.ndarray,
) -> np.ndarray:
    """Reconstruct instantaneous 2D polyline for a single Dirichlet string.

    Parameters
    ----------
    model : SingleStringModel
    u_samples : np.ndarray, shape (N, M_pts)

    Returns
    -------
    curves : np.ndarray, shape (N, M_pts + 2, 2)
    """
    u = np.asarray(u_samples, dtype=np.float64)
    if u.ndim == 1:
        u = u[None, :]
    N = u.shape[0]
    M = model.M_pts

    s_full = np.empty(M + 2, dtype=np.float64)
    s_full[0] = 0.0
    s_full[1 : M + 1] = model.s_grid
    s_full[M + 1] = model.length

    u_full = np.zeros((N, M + 2), dtype=np.float64)
    u_full[:, 1 : M + 1] = u

    curves = np.empty((N, M + 2, 2), dtype=np.float64)
    base_x = model.p_start[0] + s_full * model.e_hat[0]
    base_y = model.p_start[1] + s_full * model.e_hat[1]
    curves[:, :, 0] = base_x[None, :] + u_full * model.n_hat[0]
    curves[:, :, 1] = base_y[None, :] + u_full * model.n_hat[1]
    return curves


def reconstruct_delta_curves(
    model: DeltaModel,
    u_samples: np.ndarray,
) -> np.ndarray:
    """Reconstruct instantaneous 2D polylines for all 3 edges of Model-Delta.

    Returns curves of shape (N, 3, M_pts + 2, 2).
    """
    u = np.asarray(u_samples, dtype=np.float64)
    if u.ndim == 1:
        u = u[None, :]
    N = u.shape[0]
    M = model.M_pts
    curves = np.empty((N, 3, M + 2, 2), dtype=np.float64)
    for e in range(3):
        curves[:, e, :, :] = reconstruct_single_string_curves(
            model.edge_models[e], u[:, e * M : (e + 1) * M]
        )
    return curves


# ---------------------------------------------------------------------------
# Exact segment-to-origin distance & circular arc interval algebra
# ---------------------------------------------------------------------------


def _polyline_min_dist_to_origin(pts: np.ndarray) -> np.ndarray:
    """Exact minimum distance from each polyline in pts (shape (N, P, 2)) to origin (0,0)."""
    a = pts[:, :-1, :]  # (N, K, 2)
    b = pts[:, 1:, :]   # (N, K, 2)
    d = b - a
    d2 = d[:, :, 0] ** 2 + d[:, :, 1] ** 2
    dot = -(a[:, :, 0] * d[:, :, 0] + a[:, :, 1] * d[:, :, 1])
    t = np.where(d2 > 1e-30, np.clip(dot / np.where(d2 > 1e-30, d2, 1.0), 0.0, 1.0), 0.0)
    cx = a[:, :, 0] + t * d[:, :, 0]
    cy = a[:, :, 1] + t * d[:, :, 1]
    dist_seg = np.sqrt(cx * cx + cy * cy)
    return np.min(dist_seg, axis=1)


def _merge_circle_arcs(
    intervals: List[Tuple[float, float]],
    tol: float = 1e-12,
) -> Tuple[List[Tuple[float, float]], int]:
    """Merge raw intervals (lo, hi) on the circle S^1 = [0, 2*pi).

    Returns
    -------
    merged : list of (lo, hi) in [0, 2*pi], sorted and disjoint (with wrap split at 0/2*pi)
    n_components : int
        Exact number of connected components on S^1.
    """
    if not intervals:
        return [], 0

    split: List[Tuple[float, float]] = []
    for lo, hi in intervals:
        span = hi - lo
        if span < -tol:
            continue
        if span >= TWO_PI - tol:
            return [(0.0, TWO_PI)], 1
        lo_m = lo % TWO_PI
        hi_m = lo_m + max(span, 0.0)
        if hi_m <= TWO_PI:
            split.append((lo_m, hi_m))
        else:
            split.append((lo_m, TWO_PI))
            split.append((0.0, hi_m - TWO_PI))

    if not split:
        return [], 0

    split.sort(key=lambda iv: iv[0])
    merged: List[Tuple[float, float]] = [split[0]]
    for lo, hi in split[1:]:
        cur_lo, cur_hi = merged[-1]
        if lo <= cur_hi + tol:
            if hi > cur_hi:
                merged[-1] = (cur_lo, hi)
        else:
            merged.append((lo, hi))

    if len(merged) == 1 and merged[0][0] <= tol and merged[0][1] >= TWO_PI - tol:
        return [(0.0, TWO_PI)], 1

    wraps = len(merged) >= 2 and merged[0][0] <= tol and merged[-1][1] >= TWO_PI - tol
    n_comp = len(merged) - 1 if wraps else len(merged)
    return merged, n_comp


def _arcs_overlap(
    A: List[Tuple[float, float]],
    B: List[Tuple[float, float]],
    tol: float = 1e-12,
) -> bool:
    """Return True iff two normalized arc sets A, B on [0, 2*pi] intersect on S^1."""
    if not A or not B:
        return False
    # Check wrap boundary 0 == 2*pi
    if (A[0][0] <= tol and B[-1][1] >= TWO_PI - tol) or (
        B[0][0] <= tol and A[-1][1] >= TWO_PI - tol
    ):
        return True
    i = 0
    j = 0
    nA = len(A)
    nB = len(B)
    while i < nA and j < nB:
        a0, a1 = A[i]
        b0, b1 = B[j]
        if max(a0, b0) <= min(a1, b1) + tol:
            return True
        if a1 < b1:
            i += 1
        else:
            j += 1
    return False


def _extract_exact_arcs_batch(
    pts_rel: np.ndarray,
    xi: np.ndarray,
    ell: float,
) -> List[List[Tuple[float, float]]]:
    """Vectorized exact analytical circle-capsule intersection arcs for selected samples.

    Parameters
    ----------
    pts_rel : np.ndarray, shape (M_sel, P, 2)
        Polyline vertices shifted so probe center x_0 is at (0, 0).
    xi : np.ndarray, shape (M_sel,)
        Entanglement radius for each selected sample.
    ell : float
        Probe disk radius (> 0).

    Returns
    -------
    raw_arcs : list of length M_sel, where raw_arcs[loc] is a list of (lo, hi) intervals.
    """
    M_sel = pts_rel.shape[0]
    raw_arcs: List[List[Tuple[float, float]]] = [[] for _ in range(M_sel)]
    if M_sel == 0:
        return raw_arcs

    # 1. Vertex disks B_xi(v_k) intersecting circle C(0, ell)
    vx = pts_rel[:, :, 0]  # (M_sel, P)
    vy = pts_rel[:, :, 1]
    r = np.sqrt(vx * vx + vy * vy)
    xi_col = xi[:, None]

    # Active vertices: |r - ell| <= xi
    v_mask = np.abs(r - ell) <= xi_col + 1e-14
    s_idx_v, p_idx_v = np.nonzero(v_mask)
    if s_idx_v.size > 0:
        rv = r[s_idx_v, p_idx_v]
        xiv = xi[s_idx_v]
        full_v = (rv + ell) <= xiv + 1e-14
        if np.any(full_v):
            for loc in s_idx_v[full_v].tolist():
                raw_arcs[loc].append((0.0, TWO_PI))
        part_v = ~full_v
        if np.any(part_v):
            sp = s_idx_v[part_v]
            pp = p_idx_v[part_v]
            rp = rv[part_v]
            xip = xiv[part_v]
            c = np.clip((ell * ell + rp * rp - xip * xip) / (2.0 * ell * rp), -1.0, 1.0)
            delta = np.arccos(c)
            phi_v = np.arctan2(vy[sp, pp], vx[sp, pp])
            lo_list = (phi_v - delta).tolist()
            hi_list = (phi_v + delta).tolist()
            for loc, lo_val, hi_val in zip(sp.tolist(), lo_list, hi_list):
                raw_arcs[loc].append((lo_val, hi_val))

    # 2. Segment rectangular bodies intersecting circle C(0, ell)
    a = pts_rel[:, :-1, :]  # (M_sel, K, 2)
    b = pts_rel[:, 1:, :]   # (M_sel, K, 2)
    d = b - a
    d2 = d[:, :, 0] ** 2 + d[:, :, 1] ** 2
    dot = -(a[:, :, 0] * d[:, :, 0] + a[:, :, 1] * d[:, :, 1])
    t = np.where(d2 > 1e-30, np.clip(dot / np.where(d2 > 1e-30, d2, 1.0), 0.0, 1.0), 0.0)
    cx = a[:, :, 0] + t * d[:, :, 0]
    cy = a[:, :, 1] + t * d[:, :, 1]
    seg_min_r = np.sqrt(cx * cx + cy * cy)
    seg_max_r = np.maximum(r[:, :-1], r[:, 1:])

    seg_mask = (d2 > 1e-28) & (seg_min_r <= ell + xi_col + 1e-14) & (seg_max_r >= ell - xi_col - 1e-14)
    s_idx_e, k_idx_e = np.nonzero(seg_mask)
    if s_idx_e.size > 0:
        ax = a[s_idx_e, k_idx_e, 0]
        ay = a[s_idx_e, k_idx_e, 1]
        dx = d[s_idx_e, k_idx_e, 0]
        dy = d[s_idx_e, k_idx_e, 1]
        Ls = np.sqrt(d2[s_idx_e, k_idx_e])
        tx = dx / Ls
        ty = dy / Ls
        nx = -ty
        ny = tx
        theta_t = np.arctan2(ty, tx)

        s0 = ax * tx + ay * ty
        s1 = s0 + Ls
        h = ax * nx + ay * ny
        xie = xi[s_idx_e]

        c_min = s0 / ell
        c_max = s1 / ell
        y_min = (h - xie) / ell
        y_max = (h + xie) / ell

        valid_y = (y_min <= 1.0) & (y_max >= -1.0)
        if np.any(valid_y):
            s_idx_e = s_idx_e[valid_y]
            theta_t = theta_t[valid_y]
            c_min = c_min[valid_y]
            c_max = c_max[valid_y]
            y_lo = np.arcsin(np.clip(y_min[valid_y], -1.0, 1.0))
            y_hi = np.arcsin(np.clip(y_max[valid_y], -1.0, 1.0))

            # Right semicircle: cos(alpha) >= 0, alpha in [-pi/2, pi/2]
            r_ok = (c_max >= 0.0) & (c_min <= 1.0)
            if np.any(r_ok):
                a1 = np.arccos(np.clip(c_max[r_ok], 0.0, 1.0))
                a2 = np.arccos(np.clip(c_min[r_ok], 0.0, 1.0))
                ylo_r = y_lo[r_ok]
                yhi_r = y_hi[r_ok]
                th_r = theta_t[r_ok]
                loc_r = s_idx_e[r_ok]

                lo1 = np.maximum(ylo_r, a1)
                hi1 = np.minimum(yhi_r, a2)
                m1 = hi1 >= lo1 - 1e-14
                if np.any(m1):
                    l1 = (th_r[m1] + lo1[m1]).tolist()
                    h1 = (th_r[m1] + np.maximum(hi1[m1], lo1[m1])).tolist()
                    for loc, lv, hv in zip(loc_r[m1].tolist(), l1, h1):
                        raw_arcs[loc].append((lv, hv))

                lo2 = np.maximum(ylo_r, -a2)
                hi2 = np.minimum(yhi_r, -a1)
                m2 = hi2 >= lo2 - 1e-14
                if np.any(m2):
                    l2 = (th_r[m2] + lo2[m2]).tolist()
                    h2 = (th_r[m2] + np.maximum(hi2[m2], lo2[m2])).tolist()
                    for loc, lv, hv in zip(loc_r[m2].tolist(), l2, h2):
                        raw_arcs[loc].append((lv, hv))

            # Left semicircle: cos(alpha) <= 0, beta = pi - alpha in [-pi/2, pi/2]
            l_ok = (-c_min >= 0.0) & (-c_max <= 1.0)
            if np.any(l_ok):
                b1 = np.arccos(np.clip(-c_min[l_ok], 0.0, 1.0))
                b2 = np.arccos(np.clip(-c_max[l_ok], 0.0, 1.0))
                ylo_l = y_lo[l_ok]
                yhi_l = y_hi[l_ok]
                th_l = theta_t[l_ok]
                loc_l = s_idx_e[l_ok]

                lo1 = np.maximum(ylo_l, b1)
                hi1 = np.minimum(yhi_l, b2)
                m1 = hi1 >= lo1 - 1e-14
                if np.any(m1):
                    a_lo = (th_l[m1] + np.pi - np.maximum(hi1[m1], lo1[m1])).tolist()
                    a_hi = (th_l[m1] + np.pi - lo1[m1]).tolist()
                    for loc, lv, hv in zip(loc_l[m1].tolist(), a_lo, a_hi):
                        raw_arcs[loc].append((lv, hv))

                lo2 = np.maximum(ylo_l, -b2)
                hi2 = np.minimum(yhi_l, -b1)
                m2 = hi2 >= lo2 - 1e-14
                if np.any(m2):
                    a_lo = (th_l[m2] + np.pi - np.maximum(hi2[m2], lo2[m2])).tolist()
                    a_hi = (th_l[m2] + np.pi - lo2[m2]).tolist()
                    for loc, lv, hv in zip(loc_l[m2].tolist(), a_lo, a_hi):
                        raw_arcs[loc].append((lv, hv))

    return raw_arcs


# ---------------------------------------------------------------------------
# Angular-grid boundary mask evaluator (for N_phi = 360 / 720 / 1440 checks)
# ---------------------------------------------------------------------------


def _angular_grid_masks_batch(
    pts_rel: np.ndarray,
    xi: np.ndarray,
    ell: float,
    n_phi: int = 360,
    chunk_segs: Optional[int] = None,
) -> np.ndarray:
    """Compute boolean boundary-arc masks of shape (M_sel, n_phi) on uniform angular grid.

    Uses exact segment-to-circle distance on annular-culled active segments.
    """
    M_sel = pts_rel.shape[0]
    masks = np.zeros((M_sel, n_phi), dtype=bool)
    if M_sel == 0:
        return masks

    if chunk_segs is None:
        chunk_segs = max(256, 262144 // n_phi)

    phis = np.linspace(0.0, TWO_PI, n_phi, endpoint=False)
    px = ell * np.cos(phis)  # (n_phi,)
    py = ell * np.sin(phis)  # (n_phi,)

    a = pts_rel[:, :-1, :]  # (M_sel, K, 2)
    b = pts_rel[:, 1:, :]
    d = b - a
    d2 = d[:, :, 0] ** 2 + d[:, :, 1] ** 2
    r_a = np.sqrt(a[:, :, 0] ** 2 + a[:, :, 1] ** 2)
    r_b = np.sqrt(b[:, :, 0] ** 2 + b[:, :, 1] ** 2)
    dot = -(a[:, :, 0] * d[:, :, 0] + a[:, :, 1] * d[:, :, 1])
    t0 = np.where(d2 > 1e-30, np.clip(dot / np.where(d2 > 1e-30, d2, 1.0), 0.0, 1.0), 0.0)
    seg_min_r = np.sqrt((a[:, :, 0] + t0 * d[:, :, 0]) ** 2 + (a[:, :, 1] + t0 * d[:, :, 1]) ** 2)
    seg_max_r = np.maximum(r_a, r_b)
    xi_col = xi[:, None]

    active = (seg_min_r <= ell + xi_col + 1e-14) & (seg_max_r >= ell - xi_col - 1e-14)
    s_idx, k_idx = np.nonzero(active)
    n_act = s_idx.size
    if n_act == 0:
        return masks

    for start in range(0, n_act, chunk_segs):
        end = min(start + chunk_segs, n_act)
        si = s_idx[start:end]
        ki = k_idx[start:end]
        ax = a[si, ki, 0][:, None]
        ay = a[si, ki, 1][:, None]
        dx = d[si, ki, 0][:, None]
        dy = d[si, ki, 1][:, None]
        denom = np.where(d2[si, ki] > 1e-30, d2[si, ki], 1.0)[:, None]
        xi2 = (xi[si] ** 2)[:, None]

        apx = px[None, :] - ax
        apy = py[None, :] - ay
        proj = np.clip((apx * dx + apy * dy) / denom, 0.0, 1.0)
        rx = apx - proj * dx
        ry = apy - proj * dy
        hit = (rx * rx + ry * ry) <= xi2 + 1e-24
        np.logical_or.at(masks, si, hit)

    return masks


def _count_components_grid(mask: np.ndarray) -> np.ndarray:
    """Count circular connected components for each row of boolean array (M, n_phi)."""
    if mask.shape[0] == 0:
        return np.zeros(0, dtype=np.int32)
    prev = np.roll(mask, 1, axis=1)
    starts = np.sum(mask & (~prev), axis=1, dtype=np.int32)
    all_true = np.all(mask, axis=1)
    return np.where(all_true, 1, starts)


# ---------------------------------------------------------------------------
# Model-Y Disk Probe Evaluator
# ---------------------------------------------------------------------------


@dataclass
class CrossingEvalResult:
    """Per-sample crossing entropy and topological channel diagnostics."""

    s_int: np.ndarray  # shape (N,), values in {0, 2*ln3, 3*ln3, ...}
    channel_counts: Dict[str, int]
    regime_counts: Dict[str, int]


def evaluate_y_disk_probe(
    geom_quarks: np.ndarray,
    x_J: np.ndarray,
    curves: np.ndarray,
    xi: np.ndarray,
    x0: np.ndarray,
    ell: float,
    strict_core_shell_zero: bool = False,
    method: str = "exact_arcs",
    n_phi: int = 360,
) -> CrossingEvalResult:
    """Evaluate exact Model-Y internal color entanglement entropy on disk probe V = B_ell(x_0)."""
    if ell <= 0.0:
        raise ValueError(f"Probe radius ell must be positive, got {ell}.")
    x0_arr = np.asarray(x0, dtype=np.float64)
    N = curves.shape[0]

    # Check static quarks strictly outside V
    q_dists = np.linalg.norm(np.asarray(geom_quarks, dtype=np.float64) - x0_arr[None, :], axis=1)
    all_quarks_outside = bool(np.all(q_dists > ell))

    # Broadcast xi to shape (N, 3)
    xi_arr = np.asarray(xi, dtype=np.float64)
    if xi_arr.ndim == 0:
        xi_3 = np.full((N, 3), float(xi_arr), dtype=np.float64)
    elif xi_arr.ndim == 1:
        xi_3 = np.broadcast_to(xi_arr[:, None], (N, 3)).copy()
    else:
        xi_3 = xi_arr

    s_int = np.zeros(N, dtype=np.float64)

    if not all_quarks_outside:
        return CrossingEvalResult(
            s_int=s_int,
            channel_counts={"0": N, "2ln3": 0, "3ln3": 0, "4ln3_plus": 0},
            regime_counts={"core_inside": 0, "core_shell": 0, "outside": N, "quark_inside": N},
        )

    r_J = np.linalg.norm(x_J - x0_arr[None, :], axis=1)
    xi_max = np.max(xi_3, axis=1)

    regime_A = (r_J + xi_max) < ell
    regime_B = (r_J < ell) & (~regime_A)
    regime_C = ~(regime_A | regime_B)

    curves_rel = curves - x0_arr[None, None, None, :]  # (N, 3, P, 2)

    penetrates = np.empty((N, 3), dtype=bool)
    for m in range(3):
        min_d = _polyline_min_dist_to_origin(curves_rel[:, m, :, :])
        penetrates[:, m] = min_d < (ell - xi_3[:, m])

    need_A = regime_A
    need_B = np.zeros(N, dtype=bool) if strict_core_shell_zero else (regime_B & np.any(penetrates, axis=1))
    need_C = regime_C & np.any(penetrates, axis=1)

    idx_A = np.nonzero(need_A)[0]
    idx_B = np.nonzero(need_B)[0]
    idx_C = np.nonzero(need_C)[0]

    if method == "exact_arcs":
        # Regime A: junction core strictly inside V (need all 3 arms)
        if idx_A.size > 0:
            raw_A = [
                _extract_exact_arcs_batch(curves_rel[idx_A, m, :, :], xi_3[idx_A, m], ell)
                for m in range(3)
            ]
            r0, r1, r2 = raw_A
            for loc, orig_i in enumerate(idx_A.tolist()):
                m0, _ = _merge_circle_arcs(r0[loc])
                m1, _ = _merge_circle_arcs(r1[loc])
                m2, _ = _merge_circle_arcs(r2[loc])
                n_edges = int(_arcs_overlap(m0, m1)) + int(_arcs_overlap(m1, m2)) + int(_arcs_overlap(m2, m0))
                if n_edges == 0:
                    s_int[orig_i] = 3.0 * LN3
                elif n_edges == 1:
                    s_int[orig_i] = 2.0 * LN3

        # Regime B: junction inside V, core touches boundary (need all 3 arms)
        if idx_B.size > 0:
            raw_B = [
                _extract_exact_arcs_batch(curves_rel[idx_B, m, :, :], xi_3[idx_B, m], ell)
                for m in range(3)
            ]
            r0, r1, r2 = raw_B
            for loc, orig_i in enumerate(idx_B.tolist()):
                _, c_tot = _merge_circle_arcs(r0[loc] + r1[loc] + r2[loc])
                if c_tot >= 2:
                    s_int[orig_i] = 2.0 * LN3

        # Regime C: junction outside V -> extract arcs ONLY for arms that actually penetrate!
        if idx_C.size > 0:
            pen_C = penetrates[idx_C]  # (n_C, 3)
            # Store per-arm merged arcs only where crossing (cm >= 2)
            n_C = idx_C.size
            cross_arcs_C: List[List[List[Tuple[float, float]]]] = [[] for _ in range(n_C)]
            for m in range(3):
                loc_m = np.nonzero(pen_C[:, m])[0]
                if loc_m.size == 0:
                    continue
                orig_m = idx_C[loc_m]
                raw_m = _extract_exact_arcs_batch(curves_rel[orig_m, m, :, :], xi_3[orig_m, m], ell)
                for k_m, loc_c in enumerate(loc_m.tolist()):
                    mm, cm = _merge_circle_arcs(raw_m[k_m])
                    if cm >= 2:
                        cross_arcs_C[loc_c].append(mm)
            for loc_c, orig_i in enumerate(idx_C.tolist()):
                ca = cross_arcs_C[loc_c]
                n_cross = len(ca)
                if n_cross == 1:
                    s_int[orig_i] = 2.0 * LN3
                elif n_cross >= 2:
                    flat: List[Tuple[float, float]] = []
                    for arcs_m in ca:
                        flat.extend(arcs_m)
                    _, c_tot = _merge_circle_arcs(flat)
                    c_eff = min(c_tot, 2 * n_cross)
                    if c_eff >= 2:
                        s_int[orig_i] = float(c_eff) * LN3

    elif method == "angular_grid":
        # Regime A
        if idx_A.size > 0:
            m0 = _angular_grid_masks_batch(curves_rel[idx_A, 0, :, :], xi_3[idx_A, 0], ell, n_phi=n_phi)
            m1 = _angular_grid_masks_batch(curves_rel[idx_A, 1, :, :], xi_3[idx_A, 1], ell, n_phi=n_phi)
            m2 = _angular_grid_masks_batch(curves_rel[idx_A, 2, :, :], xi_3[idx_A, 2], ell, n_phi=n_phi)
            n_edges = (
                np.any(m0 & m1, axis=1).astype(np.int32)
                + np.any(m1 & m2, axis=1).astype(np.int32)
                + np.any(m2 & m0, axis=1).astype(np.int32)
            )
            s_int[idx_A] = np.where(n_edges == 0, 3.0 * LN3, np.where(n_edges == 1, 2.0 * LN3, 0.0))

        # Regime B
        if idx_B.size > 0:
            comb = _angular_grid_masks_batch(curves_rel[idx_B, 0, :, :], xi_3[idx_B, 0], ell, n_phi=n_phi)
            comb |= _angular_grid_masks_batch(curves_rel[idx_B, 1, :, :], xi_3[idx_B, 1], ell, n_phi=n_phi)
            comb |= _angular_grid_masks_batch(curves_rel[idx_B, 2, :, :], xi_3[idx_B, 2], ell, n_phi=n_phi)
            c_tot = _count_components_grid(comb)
            s_int[idx_B] = np.where(c_tot >= 2, 2.0 * LN3, 0.0)

        # Regime C: compute masks ONLY for penetrating arms!
        if idx_C.size > 0:
            n_C = idx_C.size
            pen_C = penetrates[idx_C]
            arm_cross = np.zeros((n_C, 3), dtype=bool)
            masks_C: List[Optional[np.ndarray]] = [None, None, None]
            loc_C_arms: List[np.ndarray] = [np.empty(0, dtype=np.intp) for _ in range(3)]
            for m in range(3):
                loc_m = np.nonzero(pen_C[:, m])[0]
                loc_C_arms[m] = loc_m
                if loc_m.size == 0:
                    continue
                orig_m = idx_C[loc_m]
                mask_m = _angular_grid_masks_batch(curves_rel[orig_m, m, :, :], xi_3[orig_m, m], ell, n_phi=n_phi)
                masks_C[m] = mask_m
                cm = _count_components_grid(mask_m)
                arm_cross[loc_m, m] = cm >= 2

            n_cross = np.sum(arm_cross, axis=1)
            s_int[idx_C[n_cross == 1]] = 2.0 * LN3
            multi = n_cross >= 2
            if np.any(multi):
                multi_locs = np.nonzero(multi)[0]
                comb_m = np.zeros((multi_locs.size, n_phi), dtype=bool)
                pos_map = np.full(n_C, -1, dtype=np.intp)
                pos_map[multi_locs] = np.arange(multi_locs.size)
                for m in range(3):
                    mask_m = masks_C[m]
                    if mask_m is None:
                        continue
                    loc_m = loc_C_arms[m]
                    keep = arm_cross[loc_m, m] & multi[loc_m]
                    if np.any(keep):
                        comb_m[pos_map[loc_m[keep]]] |= mask_m[keep]
                c_tot = _count_components_grid(comb_m)
                c_eff = np.minimum(c_tot, 2 * n_cross[multi])
                s_int[idx_C[multi]] = np.where(c_eff >= 2, c_eff * LN3, 0.0)
    else:
        raise ValueError(f"Unknown method={method!r}; expected 'exact_arcs' or 'angular_grid'.")

    n_0 = int(np.sum(s_int < 0.5 * LN3))
    n_2 = int(np.sum((s_int >= 1.5 * LN3) & (s_int < 2.5 * LN3)))
    n_3 = int(np.sum((s_int >= 2.5 * LN3) & (s_int < 3.5 * LN3)))
    n_4p = int(np.sum(s_int >= 3.5 * LN3))

    return CrossingEvalResult(
        s_int=s_int,
        channel_counts={"0": n_0, "2ln3": n_2, "3ln3": n_3, "4ln3_plus": n_4p},
        regime_counts={
            "core_inside": int(np.sum(regime_A)),
            "core_shell": int(np.sum(regime_B)),
            "outside": int(np.sum(regime_C)),
        },
    )


# ---------------------------------------------------------------------------
# Model-QD (single string) and Model-Delta (3 independent edge strings)
# ---------------------------------------------------------------------------


def evaluate_single_string_disk_probe(
    p_start: np.ndarray,
    p_end: np.ndarray,
    curves: np.ndarray,
    xi: np.ndarray,
    x0: np.ndarray,
    ell: float,
    weight_per_crossing: float = 2.0 * LN3,
    method: str = "exact_arcs",
    n_phi: int = 360,
) -> np.ndarray:
    """Evaluate Model-QD single-string full-crossing entropy on disk probe B_ell(x_0)."""
    if ell <= 0.0:
        raise ValueError(f"Probe radius ell must be positive, got {ell}.")
    x0_arr = np.asarray(x0, dtype=np.float64)
    N = curves.shape[0]
    s_int = np.zeros(N, dtype=np.float64)

    if (
        float(np.linalg.norm(np.asarray(p_start) - x0_arr)) <= ell
        or float(np.linalg.norm(np.asarray(p_end) - x0_arr)) <= ell
    ):
        return s_int

    xi_arr = np.broadcast_to(np.asarray(xi, dtype=np.float64), (N,)).copy()
    pts_rel = curves - x0_arr[None, None, :]
    min_d = _polyline_min_dist_to_origin(pts_rel)
    penetrates = min_d < (ell - xi_arr)
    active_idx = np.nonzero(penetrates)[0]
    if active_idx.size == 0:
        return s_int

    if method == "exact_arcs":
        raw = _extract_exact_arcs_batch(pts_rel[active_idx], xi_arr[active_idx], ell)
        for loc, orig_i in enumerate(active_idx.tolist()):
            _, c = _merge_circle_arcs(raw[loc])
            if c >= 2:
                s_int[orig_i] = weight_per_crossing
    elif method == "angular_grid":
        masks = _angular_grid_masks_batch(pts_rel[active_idx], xi_arr[active_idx], ell, n_phi=n_phi)
        counts = _count_components_grid(masks)
        s_int[active_idx[counts >= 2]] = weight_per_crossing
    else:
        raise ValueError(f"Unknown method={method!r}.")

    return s_int


def evaluate_delta_disk_probe(
    geom_quarks: np.ndarray,
    curves: np.ndarray,
    xi: np.ndarray,
    x0: np.ndarray,
    ell: float,
    color_convention: str = "fundamental",
    method: str = "exact_arcs",
    n_phi: int = 360,
) -> np.ndarray:
    """Evaluate Model-Delta (3 independent edge strings) on disk probe B_ell(x_0)."""
    if color_convention == "fundamental":
        puncture_weight = LN3
    elif color_convention == "half_weight":
        puncture_weight = 0.5 * LN3
    else:
        raise ValueError(f"Unknown color_convention={color_convention!r}; use 'fundamental' or 'half_weight'.")

    if ell <= 0.0:
        raise ValueError(f"Probe radius ell must be positive, got {ell}.")
    x0_arr = np.asarray(x0, dtype=np.float64)
    N = curves.shape[0]
    s_int = np.zeros(N, dtype=np.float64)

    q_dists = np.linalg.norm(np.asarray(geom_quarks, dtype=np.float64) - x0_arr[None, :], axis=1)
    if not bool(np.all(q_dists > ell)):
        return s_int

    xi_arr = np.asarray(xi, dtype=np.float64)
    if xi_arr.ndim == 0:
        xi_3 = np.full((N, 3), float(xi_arr), dtype=np.float64)
    elif xi_arr.ndim == 1:
        xi_3 = np.broadcast_to(xi_arr[:, None], (N, 3)).copy()
    else:
        xi_3 = xi_arr

    curves_rel = curves - x0_arr[None, None, None, :]
    penetrates = np.empty((N, 3), dtype=bool)
    for e in range(3):
        min_d = _polyline_min_dist_to_origin(curves_rel[:, e, :, :])
        penetrates[:, e] = min_d < (ell - xi_3[:, e])

    active_idx = np.nonzero(np.any(penetrates, axis=1))[0]
    if active_idx.size == 0:
        return s_int

    n_A = active_idx.size
    pen_a = penetrates[active_idx]

    if method == "exact_arcs":
        cross_arcs: List[List[List[Tuple[float, float]]]] = [[] for _ in range(n_A)]
        for e in range(3):
            loc_e = np.nonzero(pen_a[:, e])[0]
            if loc_e.size == 0:
                continue
            orig_e = active_idx[loc_e]
            raw_e = _extract_exact_arcs_batch(curves_rel[orig_e, e, :, :], xi_3[orig_e, e], ell)
            for k_e, loc_a in enumerate(loc_e.tolist()):
                me, ce = _merge_circle_arcs(raw_e[k_e])
                if ce >= 2:
                    cross_arcs[loc_a].append(me)
        for loc_a, orig_i in enumerate(active_idx.tolist()):
            ca = cross_arcs[loc_a]
            n_cross = len(ca)
            if n_cross == 1:
                s_int[orig_i] = 2.0 * puncture_weight
            elif n_cross >= 2:
                flat: List[Tuple[float, float]] = []
                for ae in ca:
                    flat.extend(ae)
                _, c_tot = _merge_circle_arcs(flat)
                c_eff = min(c_tot, 2 * n_cross)
                if c_eff >= 2:
                    s_int[orig_i] = float(c_eff) * puncture_weight
    elif method == "angular_grid":
        edge_cross = np.zeros((n_A, 3), dtype=bool)
        masks_e: List[Optional[np.ndarray]] = [None, None, None]
        locs_e: List[np.ndarray] = [np.empty(0, dtype=np.intp) for _ in range(3)]
        for e in range(3):
            loc_e = np.nonzero(pen_a[:, e])[0]
            locs_e[e] = loc_e
            if loc_e.size == 0:
                continue
            orig_e = active_idx[loc_e]
            mask_e = _angular_grid_masks_batch(curves_rel[orig_e, e, :, :], xi_3[orig_e, e], ell, n_phi=n_phi)
            masks_e[e] = mask_e
            edge_cross[loc_e, e] = _count_components_grid(mask_e) >= 2
        n_cross = np.sum(edge_cross, axis=1)
        s_int[active_idx[n_cross == 1]] = 2.0 * puncture_weight
        multi = n_cross >= 2
        if np.any(multi):
            multi_locs = np.nonzero(multi)[0]
            comb = np.zeros((multi_locs.size, n_phi), dtype=bool)
            pos_map = np.full(n_A, -1, dtype=np.intp)
            pos_map[multi_locs] = np.arange(multi_locs.size)
            for e in range(3):
                mask_e = masks_e[e]
                if mask_e is None:
                    continue
                loc_e = locs_e[e]
                keep = edge_cross[loc_e, e] & multi[loc_e]
                if np.any(keep):
                    comb[pos_map[loc_e[keep]]] |= mask_e[keep]
            c_tot = _count_components_grid(comb)
            c_eff = np.minimum(c_tot, 2 * n_cross[multi])
            s_int[active_idx[multi]] = np.where(c_eff >= 2, c_eff * puncture_weight, 0.0)
    else:
        raise ValueError(f"Unknown method={method!r}.")

    return s_int


# ---------------------------------------------------------------------------
# Rectangular Strip & Thin-Slab Probe Evaluators (for T3 ASV26 benchmark)
# ---------------------------------------------------------------------------


def evaluate_thin_slab_probe(
    arm_curves: np.ndarray,
    xi: np.ndarray,
    x_slice: float,
    y_centers: np.ndarray,
    half_width_y: float,
) -> np.ndarray:
    """Evaluate exact ASV26 thin-slab probe crossing at longitudinal slice x = x_slice.

    Parameters
    ----------
    arm_curves : np.ndarray, shape (N, P, 2)
        Polyline vertices for a single arm running primarily along +x.
    xi : np.ndarray, shape (N,) or float
        Entanglement radius for the arm.
    x_slice : float
        Longitudinal slice position (e.g. s_1 = R/2).
    y_centers : array-like, shape (K_y,)
        Transverse probe center positions to scan.
    half_width_y : float
        Half-width ell_y of the strip in the transverse y direction.

    Returns
    -------
    s_int : np.ndarray, shape (K_y, N)
        Per-sample internal color entropy (2*ln3 or 0) at each y_center.
    """
    N, P, _ = arm_curves.shape
    xi_arr = np.broadcast_to(np.asarray(xi, dtype=np.float64), (N,))
    yc = np.atleast_1d(np.asarray(y_centers, dtype=np.float64))

    # Find exact interpolated y(x_slice) for each sample polyline
    x0 = arm_curves[:, :-1, 0]
    x1 = arm_curves[:, 1:, 0]
    y0 = arm_curves[:, :-1, 1]
    y1 = arm_curves[:, 1:, 1]

    # Segment straddles x_slice
    straddle = ((x0 <= x_slice) & (x1 >= x_slice)) | ((x0 >= x_slice) & (x1 <= x_slice))
    has_cross = np.any(straddle, axis=1)
    first_seg = np.argmax(straddle, axis=1)

    idx = np.arange(N)
    xa = x0[idx, first_seg]
    xb = x1[idx, first_seg]
    ya = y0[idx, first_seg]
    yb = y1[idx, first_seg]
    dx = xb - xa
    t = np.where(np.abs(dx) > 1e-15, (x_slice - xa) / np.where(np.abs(dx) > 1e-15, dx, 1.0), 0.5)
    t = np.clip(t, 0.0, 1.0)
    y_cross = ya + t * (yb - ya)

    # Full crossing iff endpoints straddle x_slice AND |y_cross - y_c| + xi < half_width_y
    margin = half_width_y - xi_arr  # (N,)
    ok = has_cross[None, :] & (np.abs(y_cross[None, :] - yc[:, None]) < margin[None, :])
    return np.where(ok, 2.0 * LN3, 0.0)


def evaluate_rect_strip_probe(
    arm_curves: np.ndarray,
    xi: np.ndarray,
    x_center: float,
    y_center: float,
    length_x: float,
    half_width_y: float,
    n_perim: int = 360,
) -> np.ndarray:
    """Evaluate exact 2D finite rectangular strip probe [x_c-L_x/2, x_c+L_x/2] x [y_c-l_y, y_c+l_y].

    Full crossing requires:
    1. Curve endpoints strictly outside rectangle.
    2. At least one curve point inside the inner core (distance > xi from all 4 sides).
    3. The xi-thickened neighborhood intersects the closed rectangle perimeter in >= 2
       disjoint connected boundary arcs.
    """
    N, P, _ = arm_curves.shape
    xi_arr = np.broadcast_to(np.asarray(xi, dtype=np.float64), (N,)).copy()
    s_int = np.zeros(N, dtype=np.float64)

    hx = 0.5 * length_x
    hy = half_width_y
    if hx <= 0.0 or hy <= 0.0:
        raise ValueError("Rectangle dimensions must be positive.")

    # Shift coordinates so rectangle is [-hx, hx] x [-hy, hy]
    pts = arm_curves.copy()
    pts[:, :, 0] -= x_center
    pts[:, :, 1] -= y_center

    # Endpoints strictly outside rectangle
    ep0_out = (np.abs(pts[:, 0, 0]) > hx) | (np.abs(pts[:, 0, 1]) > hy)
    ep1_out = (np.abs(pts[:, -1, 0]) > hx) | (np.abs(pts[:, -1, 1]) > hy)

    # Check if any point on polyline enters inner core [-(hx-xi), hx-xi] x [-(hy-xi), hy-xi]
    # Sample midpoint + vertices of each segment for robust inner-core check
    core_hx = hx - xi_arr[:, None]
    core_hy = hy - xi_arr[:, None]
    valid_core = (hx > xi_arr) & (hy > xi_arr)

    mids = 0.5 * (pts[:, :-1, :] + pts[:, 1:, :])
    in_core_v = (np.abs(pts[:, :, 0]) < core_hx) & (np.abs(pts[:, :, 1]) < core_hy)
    in_core_m = (np.abs(mids[:, :, 0]) < core_hx) & (np.abs(mids[:, :, 1]) < core_hy)
    penetrates = valid_core & ep0_out & ep1_out & (np.any(in_core_v, axis=1) | np.any(in_core_m, axis=1))

    active_idx = np.nonzero(penetrates)[0]
    if active_idx.size == 0:
        return s_int

    # Build uniform perimeter points around rectangle (CCW order)
    perim = 4.0 * (hx + hy)
    u = np.linspace(0.0, perim, n_perim, endpoint=False)
    px = np.empty(n_perim, dtype=np.float64)
    py = np.empty(n_perim, dtype=np.float64)
    s1 = 2.0 * hx
    s2 = s1 + 2.0 * hy
    s3 = s2 + 2.0 * hx
    m1 = u < s1
    m2 = (u >= s1) & (u < s2)
    m3 = (u >= s2) & (u < s3)
    m4 = u >= s3
    px[m1] = -hx + u[m1]
    py[m1] = -hy
    px[m2] = hx
    py[m2] = -hy + (u[m2] - s1)
    px[m3] = hx - (u[m3] - s2)
    py[m3] = hy
    px[m4] = -hx
    py[m4] = hy - (u[m4] - s3)

    # Evaluate segment-to-perimeter distance on active samples
    pts_a = pts[active_idx]
    xi_a = xi_arr[active_idx]
    a = pts_a[:, :-1, :]
    b = pts_a[:, 1:, :]
    d = b - a
    d2 = d[:, :, 0] ** 2 + d[:, :, 1] ** 2

    # Bounding-box cull segments near rectangle
    s_min_x = np.minimum(a[:, :, 0], b[:, :, 0])
    s_max_x = np.maximum(a[:, :, 0], b[:, :, 0])
    s_min_y = np.minimum(a[:, :, 1], b[:, :, 1])
    s_max_y = np.maximum(a[:, :, 1], b[:, :, 1])
    xi_c = xi_a[:, None]
    near = (
        (s_max_x >= -hx - xi_c) & (s_min_x <= hx + xi_c)
        & (s_max_y >= -hy - xi_c) & (s_min_y <= hy + xi_c)
    )
    si_all, ki_all = np.nonzero(near)
    masks = np.zeros((active_idx.size, n_perim), dtype=bool)
    chunk = 4096
    for start in range(0, si_all.size, chunk):
        end = min(start + chunk, si_all.size)
        si = si_all[start:end]
        ki = ki_all[start:end]
        ax = a[si, ki, 0][:, None]
        ay = a[si, ki, 1][:, None]
        dx = d[si, ki, 0][:, None]
        dy = d[si, ki, 1][:, None]
        denom = np.where(d2[si, ki] > 1e-30, d2[si, ki], 1.0)[:, None]
        xi2 = (xi_a[si] ** 2)[:, None]
        apx = px[None, :] - ax
        apy = py[None, :] - ay
        proj = np.clip((apx * dx + apy * dy) / denom, 0.0, 1.0)
        rx = apx - proj * dx
        ry = apy - proj * dy
        hit = (rx * rx + ry * ry) <= xi2 + 1e-24
        np.logical_or.at(masks, si, hit)

    counts = _count_components_grid(masks)
    s_int[active_idx[counts >= 2]] = 2.0 * LN3
    return s_int


def asv26_strip_analytic(
    y_centers: np.ndarray,
    half_width_y: float,
    w_total: float,
    xi0: float,
    dist: str = "fix",
) -> np.ndarray:
    """Exact analytical ASV26 single-meson effective-string strip convolution formula.

    Computes 2 * ln(3) * P(|u - y_c| + xi < half_width_y) for u ~ N(0, w_total^2)
    and xi ~ P_fix(xi) = delta(xi - xi0) or P_exp(xi) = xi0^{-1} exp(-xi / xi0).
    """
    yc = np.atleast_1d(np.asarray(y_centers, dtype=np.float64))
    if w_total <= 0.0:
        raise ValueError(f"w_total must be positive, got {w_total}.")

    if dist == "fix":
        eff = half_width_y - xi0
        if eff <= 0.0:
            return np.zeros_like(yc)
        inv_s2w = 1.0 / (np.sqrt(2.0) * w_total)
        return LN3 * (erf((eff - yc) * inv_s2w) + erf((eff + yc) * inv_s2w))
    elif dist == "exp":
        if xi0 <= 0.0:
            raise ValueError(f"xi0 must be positive for dist='exp', got {xi0}.")
        inv_s2w = 1.0 / (np.sqrt(2.0) * w_total)
        out = np.empty_like(yc)
        for idx, yv in enumerate(yc):
            def integrand(x: float) -> float:
                eff = half_width_y - x
                return (np.exp(-x / xi0) / xi0) * (
                    erf((eff - yv) * inv_s2w) + erf((eff + yv) * inv_s2w)
                )
            val, _ = quad(integrand, 0.0, half_width_y, epsabs=1e-13, epsrel=1e-13)
            out[idx] = LN3 * val
        return out
    else:
        raise ValueError(f"Unknown dist={dist!r}; expected 'fix' or 'exp'.")
