"""Exact 2D Fermat-Steiner Y-junction geometry and configuration builders.

Implements:
- Exact Fermat-Steiner (Torricelli) point solver for arbitrary 3-quark triangles
  with explicit detection of >= 120-degree degeneracy.
- Builders for symmetric equilateral triangles T_sym(R) and isosceles triangles
  T_iso(H, d).
- Unit tangents e_hat_m and normals n_hat_m = (-sin(theta_m), cos(theta_m)).
- Companion geometries for Model-QD (quark-diquark single string) and Model-Delta
  (three triangle-edge strings).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


TWO_PI_OVER_3 = 2.0 * np.pi / 3.0


class DegenerateJunctionError(ValueError):
    """Raised when a 3-quark triangle has an interior angle >= 120 deg or is collinear."""

    def __init__(self, message: str, degenerate_vertex: Optional[int] = None, angles: Optional[np.ndarray] = None):
        super().__init__(message)
        self.degenerate_vertex = degenerate_vertex
        self.angles = angles


@dataclass(frozen=True)
class YGeometry:
    """Exact 2D Fermat-Steiner Y-junction geometry for three static quarks.

    Attributes
    ----------
    quarks : np.ndarray, shape (3, 2)
        Static quark coordinates (x_1, x_2, x_3).
    x_J : np.ndarray, shape (2,)
        Classical Fermat-Steiner equilibrium junction position x_J^*.
    lengths : np.ndarray, shape (3,)
        Arm lengths L_m = |x_m - x_J^*|.
    angles_arm : np.ndarray, shape (3,)
        Polar angles theta_m = atan2(e_{m,y}, e_{m,x}) in (-pi, pi].
    e_hat : np.ndarray, shape (3, 2)
        Unit arm tangent vectors pointing from x_J^* toward x_m.
    n_hat : np.ndarray, shape (3, 2)
        Unit arm normal vectors (-sin(theta_m), cos(theta_m)).
    interior_angles : np.ndarray, shape (3,)
        Triangle interior angles (alpha_1, alpha_2, alpha_3) in radians.
    is_degenerate : bool
        True if any interior angle >= 120 degrees (within tolerance).
    degenerate_vertex : Optional[int]
        Index (0, 1, or 2) of the obtuse vertex if is_degenerate is True.
    """

    quarks: np.ndarray
    x_J: np.ndarray
    lengths: np.ndarray
    angles_arm: np.ndarray
    e_hat: np.ndarray
    n_hat: np.ndarray
    interior_angles: np.ndarray
    is_degenerate: bool = False
    degenerate_vertex: Optional[int] = None

    @property
    def total_length(self) -> float:
        """Total classical Y-junction string length sum_m L_m."""
        return float(np.sum(self.lengths))

    def min_quark_distance(self, x0: np.ndarray) -> float:
        """Minimum Euclidean distance from point x0 to the 3 static quarks."""
        x0_arr = np.asarray(x0, dtype=np.float64)
        return float(np.min(np.linalg.norm(self.quarks - x0_arr[None, :], axis=1)))

    def delta_edges(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (starts, ends) arrays of shape (3, 2) for the 3 Model-Delta edges.

        Edge 0: (x_1, x_2), Edge 1: (x_2, x_3), Edge 2: (x_3, x_1).
        """
        starts = self.quarks.copy()
        ends = np.roll(self.quarks, -1, axis=0)
        return starts, ends

    def qd_endpoints(self, diquark_pair: Tuple[int, int] = (0, 1)) -> Tuple[np.ndarray, np.ndarray]:
        """Return (p_diquark, p_quark) for Model-QD.

        Default diquark_pair=(0, 1) puts the diquark at midpoint(x_1, x_2) and
        the single quark at x_3 (matching T_iso(H, d) where x_1, x_2 are at (0, +-d/2)
        and x_3 is at (H, 0)).
        """
        i, j = diquark_pair
        if i == j or i not in (0, 1, 2) or j not in (0, 1, 2):
            raise ValueError(f"Invalid diquark_pair={diquark_pair}; must be two distinct indices in {{0,1,2}}.")
        k = 3 - i - j
        p_diquark = 0.5 * (self.quarks[i] + self.quarks[j])
        p_quark = self.quarks[k].copy()
        return p_diquark, p_quark


def compute_triangle_angles(quarks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute side lengths (a_1, a_2, a_3), interior angles (alpha_1, alpha_2, alpha_3), and 2*Area.

    Side a_m is opposite vertex m.
    """
    q = np.asarray(quarks, dtype=np.float64)
    if q.shape != (3, 2):
        raise ValueError(f"Expected quarks of shape (3, 2), got {q.shape}.")

    # Side lengths opposite vertices 0, 1, 2
    a0 = float(np.linalg.norm(q[2] - q[1]))
    a1 = float(np.linalg.norm(q[0] - q[2]))
    a2 = float(np.linalg.norm(q[1] - q[0]))
    sides = np.array([a0, a1, a2], dtype=np.float64)

    u = q[1] - q[0]
    v = q[2] - q[0]
    two_area = abs(float(u[0] * v[1] - u[1] * v[0]))

    angles = np.empty(3, dtype=np.float64)
    for m in range(3):
        p = q[m]
        v1 = q[(m + 1) % 3] - p
        v2 = q[(m + 2) % 3] - p
        cross = abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
        dot = float(v1[0] * v2[0] + v1[1] * v2[1])
        angles[m] = np.arctan2(cross, dot)

    return sides, angles, two_area


def solve_fermat_steiner(
    quarks: np.ndarray,
    strict: bool = True,
    angle_tol: float = 1e-12,
) -> YGeometry:
    """Solve the exact Fermat-Steiner equilibrium geometry for 3 quark positions.

    Parameters
    ----------
    quarks : array-like, shape (3, 2)
        Coordinates (x_1, x_2, x_3) of the three static quarks.
    strict : bool, default True
        If True, raise DegenerateJunctionError when collinear or any interior
        angle >= 120 deg (within angle_tol). If False, return the degenerate
        geometry with x_J snapped to the obtuse vertex and is_degenerate=True.
    angle_tol : float, default 1e-12
        Tolerance (in radians) for detecting >= 2*pi/3 degeneracy.

    Returns
    -------
    YGeometry
    """
    q = np.asarray(quarks, dtype=np.float64)
    sides, angles, two_area = compute_triangle_angles(q)
    max_side = float(np.max(sides))

    if max_side == 0.0 or two_area <= 1e-14 * max_side * max_side:
        # Collinear or coincident quarks -> find middle vertex (angle ~ pi)
        deg_idx = int(np.argmax(angles))
        if strict:
            raise DegenerateJunctionError(
                f"Collinear or coincident quark configuration (2*Area={two_area:.3e}).",
                degenerate_vertex=deg_idx,
                angles=angles,
            )
        x_J = q[deg_idx].copy()
        is_deg = True
    else:
        max_angle_idx = int(np.argmax(angles))
        max_angle = float(angles[max_angle_idx])
        if max_angle >= TWO_PI_OVER_3 - angle_tol:
            if strict:
                raise DegenerateJunctionError(
                    f"Triangle vertex {max_angle_idx} has interior angle "
                    f"{np.degrees(max_angle):.6f} deg >= 120 deg; Y-junction degenerates to V-shape.",
                    degenerate_vertex=max_angle_idx,
                    angles=angles,
                )
            x_J = q[max_angle_idx].copy()
            deg_idx = max_angle_idx
            is_deg = True
        else:
            # Exact barycentric formula for the first isogonic center X(13):
            # w_m = a_m / sin(alpha_m + pi/3)
            weights = sides / np.sin(angles + np.pi / 3.0)
            x_J = (weights[:, None] * q).sum(axis=0) / np.sum(weights)
            deg_idx = None
            is_deg = False

    vecs = q - x_J[None, :]
    lengths = np.linalg.norm(vecs, axis=1)

    e_hat = np.zeros((3, 2), dtype=np.float64)
    n_hat = np.zeros((3, 2), dtype=np.float64)
    angles_arm = np.zeros(3, dtype=np.float64)

    for m in range(3):
        if lengths[m] > 0.0:
            e_hat[m] = vecs[m] / lengths[m]
            angles_arm[m] = float(np.arctan2(e_hat[m, 1], e_hat[m, 0]))
            n_hat[m] = np.array([-e_hat[m, 1], e_hat[m, 0]], dtype=np.float64)
        else:
            e_hat[m] = np.array([0.0, 0.0], dtype=np.float64)
            n_hat[m] = np.array([0.0, 0.0], dtype=np.float64)
            angles_arm[m] = 0.0

    # Verify exact equilibrium condition sum_m e_hat_m = 0 for non-degenerate triangles
    if not is_deg:
        force_err = float(np.linalg.norm(np.sum(e_hat, axis=0)))
        if force_err > 1e-11:
            raise RuntimeError(f"Fermat-Steiner force balance residual too large: {force_err:.3e}")

    return YGeometry(
        quarks=q.copy(),
        x_J=x_J,
        lengths=lengths,
        angles_arm=angles_arm,
        e_hat=e_hat,
        n_hat=n_hat,
        interior_angles=angles,
        is_degenerate=is_deg,
        degenerate_vertex=deg_idx,
    )


def make_symmetric_triangle(R: float) -> YGeometry:
    """Build equilateral symmetric configuration T_sym(R).

    Quarks at x_m = R (cos theta_m, sin theta_m), theta_m = 2*pi*(m-1)/3 (m=1,2,3),
    with classical Fermat-Steiner junction at x_J^* = (0, 0) and L_1 = L_2 = L_3 = R.
    """
    if R <= 0.0:
        raise ValueError(f"R must be positive, got {R}.")
    thetas = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0], dtype=np.float64)
    quarks = np.column_stack([R * np.cos(thetas), R * np.sin(thetas)])
    return solve_fermat_steiner(quarks, strict=True)


def make_isosceles_triangle(
    H: float,
    d: float,
    center_mode: str = "midpoint",
    strict: bool = True,
) -> YGeometry:
    """Build isosceles triangle configuration T_iso(H, d).

    Parameters
    ----------
    H : float
        Altitude from base (x_1, x_2) to apex x_3 (must be > 0).
    d : float
        Base separation |x_1 - x_2| (must be > 0; non-degenerate iff d < 2*sqrt(3)*H).
    center_mode : {"midpoint", "junction"}, default "midpoint"
        - "midpoint": x_1 = (0, +d/2), x_2 = (0, -d/2), x_3 = (H, 0),
          so base midpoint is at origin and x_J^* = (d / (2*sqrt(3)), 0).
        - "junction": shifted along x so that x_J^* = (0, 0).
    strict : bool, default True
        Passed to solve_fermat_steiner.

    Returns
    -------
    YGeometry
    """
    if H <= 0.0 or d <= 0.0:
        raise ValueError(f"H and d must be positive, got H={H}, d={d}.")

    quarks = np.array(
        [
            [0.0, +0.5 * d],
            [0.0, -0.5 * d],
            [H, 0.0],
        ],
        dtype=np.float64,
    )
    geom = solve_fermat_steiner(quarks, strict=strict)

    if center_mode == "midpoint":
        return geom
    elif center_mode == "junction":
        shifted = quarks - geom.x_J[None, :]
        return solve_fermat_steiner(shifted, strict=strict)
    else:
        raise ValueError(f"Unknown center_mode={center_mode!r}; expected 'midpoint' or 'junction'.")


def total_string_length(quarks: np.ndarray, x_J: np.ndarray) -> float:
    """Total Y-junction length L(x_J) = sum_{m=1}^3 |x_m - x_J|."""
    q = np.asarray(quarks, dtype=np.float64)
    xj = np.asarray(x_J, dtype=np.float64)
    return float(np.sum(np.linalg.norm(q - xj[None, :], axis=1)))
