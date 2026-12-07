"""Exact (2+1)D Effective String Theory (EST) propagator & equal-time covariance engine.

Implements:
- Exact 2x2 effective inverse propagator:
      K(omega) = M_J * omega^2 * I_2 + sigma0 * sum_{m=1}^3 omega*coth(omega*L_m) (n_m x n_m)
- Overflow-free evaluation of omega*coth(omega*L) and sinh(omega*(L-s))/sinh(omega*L).
- High-precision composite Gauss-Legendre quadrature (exact 1/omega tail transform for M_J > 0;
  geometric panel quadrature on [0, Lambda_UV] for M_J = 0).
- Exact equal-time (tau = 0) joint Gaussian covariance matrix C of
      z = (eta_{J,x}, eta_{J,y}, {u_1(s_{1,k})}, {u_2(s_{2,k})}, {u_3(s_{3,k})})
  guaranteed symmetric positive semi-definite by construction.
- Dirichlet propagator G_Dir(s, s'; L, Lambda_UV) supporting:
    * "freq_integral": continuous frequency integral over |omega| <= Lambda_UV (smooth in L)
    * "mode_sum": discrete sine mode sum up to N_max = max(1, round(Lambda_UV * L / pi))
    * "smooth_exp": closed-form exponential UV regulator exp(-k_n / Lambda_UV)
- Direct transverse variance decomposition w_m^2(s) = w_Dir^2(s; L_m) + w_{junc->m}^2(s).
- Companion single-string Dirichlet covariance for Model-QD and 3-edge Model-Delta.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import cholesky

from .geometry import YGeometry


DEFAULT_SIGMA0 = 1.0
DEFAULT_MJ = 0.1355  # M_J / sqrt(sigma0)
DEFAULT_XI0 = 0.185  # xi_0 * sqrt(sigma0)
DEFAULT_LAMBDA_UV = 1.0 / DEFAULT_XI0  # ~ 5.4054 sqrt(sigma0)
EULER_GAMMA = 0.5772156649015328606
EXP_EULER_GAMMA = float(np.exp(EULER_GAMMA))


def _omega_coth_omega_L(omega: np.ndarray, L: float) -> np.ndarray:
    """Overflow-free evaluation of omega * coth(omega * L) for real omega and L > 0."""
    w = np.abs(np.asarray(omega, dtype=np.float64))
    x = w * L
    out = np.empty_like(x)
    small = x < 1e-4
    if np.any(small):
        xs = x[small]
        xs2 = xs * xs
        out[small] = (1.0 + xs2 / 3.0 - (xs2 * xs2) / 45.0 + 2.0 * (xs2 * xs2 * xs2) / 945.0) / L
    if np.any(~small):
        xl = x[~small]
        wl = w[~small]
        e2 = np.exp(-2.0 * xl)
        # coth(x) = (1 + e^{-2x}) / (1 - e^{-2x}) = 1 - 2*e^{-2x}/expm1(-2x)
        out[~small] = wl * (1.0 - 2.0 * e2 / np.expm1(-2.0 * xl))
    return out


def phi_arm(s: np.ndarray, L: float, omega: np.ndarray) -> np.ndarray:
    """Overflow-free evaluation of sinh(omega*(L - s)) / sinh(omega*L).

    Parameters
    ----------
    s : array-like, shape (M,)
        Positions along arm in [0, L].
    L : float
        Arm length (> 0).
    omega : array-like, shape (Q,)
        Frequencies (real; function is even in omega).

    Returns
    -------
    np.ndarray, shape (Q, M)
    """
    s_arr = np.asarray(s, dtype=np.float64)
    w_arr = np.abs(np.asarray(omega, dtype=np.float64))
    r = 1.0 - s_arr / L  # in [0, 1]
    x = w_arr * L  # shape (Q,)

    out = np.empty((w_arr.size, s_arr.size), dtype=np.float64)
    small = x < 1e-4
    if np.any(small):
        xs2 = (x[small] ** 2)[:, None]
        one_m_r2 = (1.0 - r * r)[None, :]
        out[small, :] = r[None, :] * (
            1.0
            - (xs2 / 6.0) * one_m_r2
            + (xs2 * xs2 / 360.0) * one_m_r2 * (7.0 - 3.0 * r * r)[None, :]
        )
    if np.any(~small):
        wl = w_arr[~small][:, None]
        xl = x[~small][:, None]
        y = wl * s_arr[None, :]
        # exp(-y) * (1 - exp(-2*(x-y))) / (1 - exp(-2*x))
        out[~small, :] = np.exp(-y) * (np.expm1(-2.0 * (xl - y)) / np.expm1(-2.0 * xl))
    return out


def effective_inverse_propagator(
    omega: np.ndarray,
    geom: YGeometry,
    sigma0: float = DEFAULT_SIGMA0,
    M_J: float = DEFAULT_MJ,
) -> np.ndarray:
    """Compute exact 2x2 effective inverse propagator K(omega).

    K(omega) = M_J * omega^2 * I_2 + sigma0 * sum_{m=1}^3 omega*coth(omega*L_m) (n_m x n_m)

    Parameters
    ----------
    omega : float or array-like, shape (Q,)
        Euclidean frequency(ies).
    geom : YGeometry
        Non-degenerate Fermat-Steiner geometry.
    sigma0 : float
        String tension (> 0).
    M_J : float
        Effective junction mass (>= 0).

    Returns
    -------
    np.ndarray
        Shape (2, 2) if omega is scalar, or (Q, 2, 2) if omega is 1D array.
    """
    if geom.is_degenerate:
        raise ValueError("Cannot build Y-junction EST propagator for degenerate (>= 120 deg) geometry.")
    if sigma0 <= 0.0:
        raise ValueError(f"sigma0 must be positive, got {sigma0}.")
    if M_J < 0.0:
        raise ValueError(f"M_J must be non-negative, got {M_J}.")

    scalar = np.ndim(omega) == 0
    w = np.atleast_1d(np.asarray(omega, dtype=np.float64))
    Q = w.size

    K = np.zeros((Q, 2, 2), dtype=np.float64)
    if M_J > 0.0:
        mw2 = M_J * (w * w)
        K[:, 0, 0] += mw2
        K[:, 1, 1] += mw2

    for m in range(3):
        c_m = sigma0 * _omega_coth_omega_L(w, float(geom.lengths[m]))
        nm = geom.n_hat[m]
        K[:, 0, 0] += c_m * (nm[0] * nm[0])
        K[:, 0, 1] += c_m * (nm[0] * nm[1])
        K[:, 1, 0] += c_m * (nm[1] * nm[0])
        K[:, 1, 1] += c_m * (nm[1] * nm[1])

    return K[0] if scalar else K


def invert_2x2_batch(K: np.ndarray) -> np.ndarray:
    """Exact analytic inverse of symmetric 2x2 matrix or batch of shape (..., 2, 2)."""
    det = K[..., 0, 0] * K[..., 1, 1] - K[..., 0, 1] * K[..., 1, 0]
    inv = np.empty_like(K)
    inv[..., 0, 0] = K[..., 1, 1] / det
    inv[..., 0, 1] = -K[..., 0, 1] / det
    inv[..., 1, 0] = -K[..., 1, 0] / det
    inv[..., 1, 1] = K[..., 0, 0] / det
    return inv


def _build_omega_quadrature(
    L_min: float,
    L_max: float,
    sigma0: float,
    M_J: float,
    Lambda_UV: Optional[float],
    n_gl: int = 32,
    use_uv_cutoff_for_massive: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build positive composite Gauss-Legendre quadrature nodes & weights for (1/pi) int d(omega).

    Returns (omega_nodes, weights) where weights already include the 1/pi factor
    from int_{-inf}^{inf} d(omega)/(2*pi) = (1/pi) int_0^{inf} d(omega).
    """
    xi_gl, wi_gl = leggauss(n_gl)

    # Decide finite vs infinite domain
    finite_domain = (M_J == 0.0) or use_uv_cutoff_for_massive
    if finite_domain:
        if Lambda_UV is None or Lambda_UV <= 0.0:
            raise ValueError("Lambda_UV must be positive when M_J == 0 or use_uv_cutoff_for_massive=True.")
        w_max = float(Lambda_UV)
        # Geometric panels from 0 to w_max anchored at IR scale 1/L_max
        w_ir = min(0.25 / max(L_max, 1e-9), 0.25 * w_max)
        edges = [0.0]
        cur = w_ir
        while cur < 0.7 * w_max:
            edges.append(cur)
            cur *= 3.0
        edges.append(w_max)

        nodes_list = []
        weights_list = []
        for a, b in zip(edges[:-1], edges[1:]):
            mid = 0.5 * (a + b)
            half = 0.5 * (b - a)
            nodes_list.append(mid + half * xi_gl)
            weights_list.append((half / np.pi) * wi_gl)
        return np.concatenate(nodes_list), np.concatenate(weights_list)
    else:
        # M_J > 0: integrate over [0, infinity)
        w_star = 1.5 * sigma0 / M_J
        w_ir = min(0.25 / max(L_max, 1e-9), 0.25 * w_star)
        w_cut = max(64.0 * w_star, 64.0 / max(L_min, 1e-9), 100.0 * np.sqrt(sigma0))

        edges = [0.0]
        cur = w_ir
        while cur < 0.7 * w_cut:
            edges.append(cur)
            cur *= 3.0
        edges.append(w_cut)

        nodes_list = []
        weights_list = []
        for a, b in zip(edges[:-1], edges[1:]):
            mid = 0.5 * (a + b)
            half = 0.5 * (b - a)
            nodes_list.append(mid + half * xi_gl)
            weights_list.append((half / np.pi) * wi_gl)

        # Tail [w_cut, inf) via exact map t = w_cut / omega in (0, 1]
        # omega = w_cut / t, d(omega) = (w_cut / t^2) dt
        t_nodes = 0.5 * (1.0 + xi_gl)
        t_weights = 0.5 * wi_gl
        omega_tail = w_cut / t_nodes
        w_tail = (w_cut / (t_nodes * t_nodes)) * (t_weights / np.pi)
        nodes_list.append(omega_tail)
        weights_list.append(w_tail)

        return np.concatenate(nodes_list), np.concatenate(weights_list)


def junction_covariance(
    geom: YGeometry,
    sigma0: float = DEFAULT_SIGMA0,
    M_J: float = DEFAULT_MJ,
    Lambda_UV: Optional[float] = DEFAULT_LAMBDA_UV,
    n_gl: int = 32,
    use_uv_cutoff_for_massive: bool = False,
) -> np.ndarray:
    """Compute exact 2x2 junction displacement covariance Sigma_J = <eta_J eta_J^T>."""
    L_min = float(np.min(geom.lengths))
    L_max = float(np.max(geom.lengths))
    omega, weights = _build_omega_quadrature(
        L_min, L_max, sigma0, M_J, Lambda_UV, n_gl=n_gl,
        use_uv_cutoff_for_massive=use_uv_cutoff_for_massive,
    )
    K = effective_inverse_propagator(omega, geom, sigma0=sigma0, M_J=M_J)
    K_inv = invert_2x2_batch(K)
    Sigma_J = np.einsum("q,qij->ij", weights, K_inv)
    # Enforce exact symmetry
    return 0.5 * (Sigma_J + Sigma_J.T)


def make_arm_grid(L: float, M_pts: int, grid_type: str = "uniform") -> np.ndarray:
    """Create M_pts interior discretization points s_k in (0, L)."""
    if M_pts < 1:
        raise ValueError(f"M_pts must be >= 1, got {M_pts}.")
    if grid_type == "uniform":
        return L * np.arange(1, M_pts + 1, dtype=np.float64) / (M_pts + 1)
    elif grid_type == "chebyshev":
        k = np.arange(1, M_pts + 1, dtype=np.float64)
        return 0.5 * L * (1.0 - np.cos(np.pi * k / (M_pts + 1)))
    else:
        raise ValueError(f"Unknown grid_type={grid_type!r}; expected 'uniform' or 'chebyshev'.")


def _g_dir_omega(s_less: np.ndarray, s_greater: np.ndarray, L: float, omega: np.ndarray) -> np.ndarray:
    """Overflow-free evaluation of sinh(w*s_<)*sinh(w*(L - s_>)) / (w*sinh(w*L)).

    Parameters
    ----------
    s_less, s_greater : np.ndarray, shape (M, M) or (M,)
        Pairwise min and max of coordinates in (0, L).
    L : float
        String length.
    omega : np.ndarray, shape (Q,)
        Positive frequencies.

    Returns
    -------
    np.ndarray, shape (Q, ...) matching broadcast of (Q,) and s_less.shape.
    """
    w = np.abs(np.asarray(omega, dtype=np.float64))
    sl = np.asarray(s_less, dtype=np.float64)
    sg = np.asarray(s_greater, dtype=np.float64)
    shape_s = sl.shape
    sl_flat = sl.ravel()
    sg_flat = sg.ravel()

    x = w * L
    out = np.empty((w.size, sl_flat.size), dtype=np.float64)
    small = x < 1e-4
    if np.any(small):
        ws2 = (w[small] ** 2)[:, None]
        base = (sl_flat * (L - sg_flat) / L)[None, :]
        corr = (sl_flat ** 2 + (L - sg_flat) ** 2 - L ** 2)[None, :]
        out[small, :] = base * (1.0 + (ws2 / 6.0) * corr)
    if np.any(~small):
        wl = w[~small][:, None]
        xl = x[~small][:, None]
        diff = (sg_flat - sl_flat)[None, :]
        num1 = np.expm1(-2.0 * wl * sl_flat[None, :])
        num2 = np.expm1(-2.0 * wl * (L - sg_flat[None, :]))
        den = np.expm1(-2.0 * xl)
        # Note: num1 < 0, num2 < 0, den < 0 => (num1*num2)/(-den) > 0
        out[~small, :] = (0.5 / wl) * np.exp(-wl * diff) * ((num1 * num2) / (-den))
    return out.reshape((w.size,) + shape_s)


def dirichlet_covariance(
    s_pts: np.ndarray,
    L: float,
    sigma0: float = DEFAULT_SIGMA0,
    Lambda_UV: float = DEFAULT_LAMBDA_UV,
    mode: str = "mode_sum",
    n_gl: int = 32,
) -> np.ndarray:
    """Compute equal-time Dirichlet string covariance G_Dir(s_i, s_j; L, Lambda_UV).

    Parameters
    ----------
    s_pts : array-like, shape (M,)
        Interior spatial points in (0, L).
    L : float
        String length (> 0).
    sigma0 : float
        String tension (> 0).
    Lambda_UV : float
        UV momentum/frequency cutoff (> 0).
    mode : {"mode_sum", "smooth_exp_matched", "smooth_exp", "freq_integral"}, default "mode_sum"
        - "mode_sum": (1/(sigma0*pi)) sum_{n=1}^{N_max} sin(n*pi*s/L)*sin(n*pi*s'/L) / n
          with N_max = max(1, round(Lambda_UV * L / pi)). Produces C^inf smooth spatial
          curves with rapid M_pts convergence.
        - "smooth_exp_matched": closed-form sum with smooth spatial UV regulator
          exp(-k_n / (exp(gamma_E) * Lambda_UV)), which is C^inf in both s and L,
          vanishes smoothly as L -> 0, and matches the exact asymptotic Luscher width
          constant of mode_sum and freq_integral.
        - "smooth_exp": closed-form sum with regulator exp(-k_n / Lambda_UV).
        - "freq_integral": (1/(pi*sigma0)) int_0^{Lambda_UV} d(omega) g_Dir(s, s'; omega).
          Matches mode_sum single-point variance, useful for T3 cross-checks (note: lacks
          spatial high-k cutoff so spatial paths are rough at short scales).
    n_gl : int, default 32
        Gauss-Legendre order per panel (used for mode="freq_integral").

    Returns
    -------
    np.ndarray, shape (M, M)
        Symmetric PSD covariance matrix.
    """
    s = np.asarray(s_pts, dtype=np.float64)
    if s.ndim != 1:
        raise ValueError(f"s_pts must be 1D, got shape {s.shape}.")
    if L <= 0.0 or sigma0 <= 0.0 or Lambda_UV <= 0.0:
        raise ValueError(f"L, sigma0, Lambda_UV must be positive; got {L}, {sigma0}, {Lambda_UV}.")

    if mode == "mode_sum":
        N_max = max(1, int(round(Lambda_UV * L / np.pi)))
        n = np.arange(1, N_max + 1, dtype=np.float64)
        # S_{k,n} = sin(n*pi*s_k / L)
        S = np.sin(np.outer(s, n * (np.pi / L)))
        G = (S * (1.0 / n)[None, :]) @ S.T / (sigma0 * np.pi)
        return 0.5 * (G + G.T)
    elif mode in ("smooth_exp", "smooth_exp_matched"):
        lam_eff = Lambda_UV * EXP_EULER_GAMMA if mode == "smooth_exp_matched" else Lambda_UV
        eps = np.pi / (lam_eff * L)
        e_neg = np.exp(-eps)
        e_2neg = e_neg * e_neg
        theta_plus = np.pi * (s[:, None] + s[None, :]) / L
        theta_minus = np.pi * (s[:, None] - s[None, :]) / L
        num = 1.0 - 2.0 * e_neg * np.cos(theta_plus) + e_2neg
        den = 1.0 - 2.0 * e_neg * np.cos(theta_minus) + e_2neg
        G = np.log(num / den) / (4.0 * np.pi * sigma0)
        return 0.5 * (G + G.T)
    elif mode == "freq_integral":
        omega, weights = _build_omega_quadrature(
            L, L, sigma0, M_J=0.0, Lambda_UV=Lambda_UV, n_gl=n_gl
        )
        s_less = np.minimum(s[:, None], s[None, :])
        s_greater = np.maximum(s[:, None], s[None, :])
        g_vals = _g_dir_omega(s_less, s_greater, L, omega)
        G = np.einsum("q,qij->ij", weights / sigma0, g_vals)
        return 0.5 * (G + G.T)
    else:
        raise ValueError(f"Unknown Dirichlet UV mode={mode!r}.")


def arm_transverse_variance(
    geom: YGeometry,
    arm_idx: int,
    s_vals: np.ndarray,
    sigma0: float = DEFAULT_SIGMA0,
    M_J: float = DEFAULT_MJ,
    Lambda_UV: float = DEFAULT_LAMBDA_UV,
    dirichlet_mode: str = "mode_sum",
    n_gl: int = 32,
    use_uv_cutoff_for_massive: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact total transverse variance decomposition on arm m.

    w_m^2(s) = w_Dir^2(s; L_m) + w_{junc->m}^2(s)

    Returns
    -------
    w_total_sq, w_dir_sq, w_junc_sq : tuple of np.ndarray, shape (len(s_vals),)
    """
    s = np.atleast_1d(np.asarray(s_vals, dtype=np.float64))
    L_m = float(geom.lengths[arm_idx])
    n_m = geom.n_hat[arm_idx]

    # Dirichlet piece (zero at s=0 and s=L_m)
    w_dir_sq = np.zeros_like(s)
    interior = (s > 0.0) & (s < L_m)
    if np.any(interior):
        si = s[interior]
        if dirichlet_mode == "mode_sum":
            N_max = max(1, int(round(Lambda_UV * L_m / np.pi)))
            n = np.arange(1, N_max + 1, dtype=np.float64)
            S = np.sin(np.outer(si, n * (np.pi / L_m)))
            w_dir_sq[interior] = np.sum((S * S) / n[None, :], axis=1) / (sigma0 * np.pi)
        elif dirichlet_mode in ("smooth_exp", "smooth_exp_matched"):
            lam_eff = Lambda_UV * EXP_EULER_GAMMA if dirichlet_mode == "smooth_exp_matched" else Lambda_UV
            eps = np.pi / (lam_eff * L_m)
            e_neg = np.exp(-eps)
            e_2neg = e_neg * e_neg
            num = 1.0 - 2.0 * e_neg * np.cos(2.0 * np.pi * si / L_m) + e_2neg
            den = (1.0 - e_neg) ** 2
            w_dir_sq[interior] = np.log(num / den) / (4.0 * np.pi * sigma0)
        elif dirichlet_mode == "freq_integral":
            om_d, wt_d = _build_omega_quadrature(L_m, L_m, sigma0, M_J=0.0, Lambda_UV=Lambda_UV, n_gl=n_gl)
            g_diag = _g_dir_omega(si, si, L_m, om_d)
            w_dir_sq[interior] = np.einsum("q,qi->i", wt_d / sigma0, g_diag)
        else:
            raise ValueError(f"Unknown dirichlet_mode={dirichlet_mode!r}.")

    # Junction-induced piece
    L_min = float(np.min(geom.lengths))
    L_max = float(np.max(geom.lengths))
    omega, weights = _build_omega_quadrature(
        L_min, L_max, sigma0, M_J, Lambda_UV, n_gl=n_gl,
        use_uv_cutoff_for_massive=use_uv_cutoff_for_massive,
    )
    K = effective_inverse_propagator(omega, geom, sigma0=sigma0, M_J=M_J)
    K_inv = invert_2x2_batch(K)
    # Scalar projection n_m^T K(omega)^{-1} n_m
    proj = np.einsum("i,qij,j->q", n_m, K_inv, n_m)
    phi = phi_arm(s, L_m, omega)  # shape (Q, len(s))
    w_junc_sq = np.einsum("q,qi->i", weights * proj, phi * phi)

    w_total_sq = w_dir_sq + w_junc_sq
    return w_total_sq, w_dir_sq, w_junc_sq


@dataclass
class JointGaussianModel:
    """Exact equal-time Gaussian covariance model for the 3-arm Y-junction system.

    State vector ordering:
        z = [eta_{J,x}, eta_{J,y}, u_1(s_{1,1..M}), u_2(s_{2,1..M}), u_3(s_{3,1..M})]
    Dimension d = 2 + 3 * M_pts.
    """

    geom: YGeometry
    M_pts: int
    s_grids: List[np.ndarray]
    sigma0: float
    M_J: float
    Lambda_UV: float
    dirichlet_mode: str
    C: np.ndarray
    Sigma_J: np.ndarray
    eigenvalues: np.ndarray
    factor_pca: np.ndarray
    min_raw_eigenvalue: float
    _cholesky_cache: Optional[np.ndarray] = None

    @property
    def dim(self) -> int:
        return int(self.C.shape[0])

    @property
    def effective_rank(self) -> int:
        return int(self.factor_pca.shape[1])

    def cholesky_factor(self, jitter: float = 0.0) -> np.ndarray:
        """Return lower-triangular Cholesky factor L with L @ L.T == C."""
        if self._cholesky_cache is not None and jitter == 0.0:
            return self._cholesky_cache
        diag_scale = float(np.max(np.diag(self.C)))
        eps = jitter
        for _ in range(8):
            try:
                L = cholesky(self.C + eps * np.eye(self.dim), lower=True)
                if jitter == 0.0 and eps == 0.0:
                    self._cholesky_cache = L
                return L
            except np.linalg.LinAlgError:
                eps = max(1e-14 * diag_scale, 10.0 * eps)
        raise np.linalg.LinAlgError("Failed to compute Cholesky factor even with jitter.")


@dataclass
class SingleStringModel:
    """Equal-time Gaussian covariance model for a single Dirichlet string (Model-QD)."""

    p_start: np.ndarray
    p_end: np.ndarray
    length: float
    e_hat: np.ndarray
    n_hat: np.ndarray
    M_pts: int
    s_grid: np.ndarray
    sigma0: float
    Lambda_UV: float
    dirichlet_mode: str
    C: np.ndarray
    eigenvalues: np.ndarray
    factor_pca: np.ndarray
    min_raw_eigenvalue: float

    @property
    def dim(self) -> int:
        return int(self.C.shape[0])

    @property
    def effective_rank(self) -> int:
        return int(self.factor_pca.shape[1])


@dataclass
class DeltaModel:
    """Equal-time Gaussian covariance model for Model-Delta (3 independent edge strings)."""

    geom: YGeometry
    edge_models: List[SingleStringModel]
    sigma_delta: float
    M_pts: int
    Lambda_UV: float
    dirichlet_mode: str
    C: np.ndarray
    eigenvalues: np.ndarray
    factor_pca: np.ndarray

    @property
    def dim(self) -> int:
        return int(self.C.shape[0])

    @property
    def effective_rank(self) -> int:
        return int(self.factor_pca.shape[1])


def _spectral_factor(C: np.ndarray, rtol: float = 1e-14) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute descending-order PCA factor A with A @ A.T = C (clipping numerical zeros)."""
    eigvals, eigvecs = np.linalg.eigh(C)
    # Sort descending so lowest Sobol coordinates drive the highest-variance modes
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    min_raw = float(eigvals[-1])
    tol = rtol * max(float(eigvals[0]), 1.0)
    keep = eigvals > tol
    vals_kept = np.maximum(eigvals[keep], 0.0)
    factor = eigvecs[:, keep] * np.sqrt(vals_kept)[None, :]
    return eigvals, factor, min_raw


def build_joint_covariance(
    geom: YGeometry,
    M_pts: int = 31,
    sigma0: float = DEFAULT_SIGMA0,
    M_J: float = DEFAULT_MJ,
    Lambda_UV: float = DEFAULT_LAMBDA_UV,
    grid_type: str = "uniform",
    dirichlet_mode: str = "mode_sum",
    n_gl: int = 32,
    use_uv_cutoff_for_massive: bool = False,
) -> JointGaussianModel:
    """Construct the exact (2 + 3*M_pts)x(2 + 3*M_pts) equal-time Gaussian covariance matrix C."""
    if geom.is_degenerate:
        raise ValueError("Cannot build Y-junction covariance for degenerate geometry.")

    s_grids = [make_arm_grid(float(geom.lengths[m]), M_pts, grid_type=grid_type) for m in range(3)]
    L_min = float(np.min(geom.lengths))
    L_max = float(np.max(geom.lengths))

    omega, weights = _build_omega_quadrature(
        L_min, L_max, sigma0, M_J, Lambda_UV, n_gl=n_gl,
        use_uv_cutoff_for_massive=use_uv_cutoff_for_massive,
    )
    Q = omega.size
    K = effective_inverse_propagator(omega, geom, sigma0=sigma0, M_J=M_J)
    K_inv = invert_2x2_batch(K)

    # Assemble linear response matrix B(omega) of shape (Q, d, 2) such that
    # C_junc = sum_q weights[q] * B_q @ K_inv[q] @ B_q.T  (manifestly symmetric PSD!)
    d = 2 + 3 * M_pts
    B = np.zeros((Q, d, 2), dtype=np.float64)
    B[:, 0, 0] = 1.0
    B[:, 1, 1] = 1.0
    for m in range(3):
        phi_m = phi_arm(s_grids[m], float(geom.lengths[m]), omega)  # (Q, M_pts)
        start = 2 + m * M_pts
        end = start + M_pts
        B[:, start:end, 0] = phi_m * geom.n_hat[m, 0]
        B[:, start:end, 1] = phi_m * geom.n_hat[m, 1]

    # Contract: C_junc[a, b] = sum_{q, i, j} weights[q] * B[q, a, i] * K_inv[q, i, j] * B[q, b, j]
    # Factor K_inv[q] via 2x2 Cholesky for fast BLAS matmul & exact PSD preservation
    L00 = np.sqrt(np.maximum(K_inv[:, 0, 0], 0.0))
    L10 = np.where(L00 > 0.0, K_inv[:, 1, 0] / L00, 0.0)
    L11 = np.sqrt(np.maximum(K_inv[:, 1, 1] - L10 * L10, 0.0))

    # Weighted factor F of shape (Q, d, 2): F[q] = sqrt(w_q) * B[q] @ L_q
    sw = np.sqrt(weights)[:, None]
    F0 = sw * (B[:, :, 0] * L00[:, None] + B[:, :, 1] * L10[:, None])  # (Q, d)
    F1 = sw * (B[:, :, 1] * L11[:, None])                              # (Q, d)
    C = F0.T @ F0 + F1.T @ F1

    # Add independent Dirichlet block for each arm
    for m in range(3):
        G_m = dirichlet_covariance(
            s_grids[m], float(geom.lengths[m]), sigma0=sigma0,
            Lambda_UV=Lambda_UV, mode=dirichlet_mode, n_gl=n_gl,
        )
        start = 2 + m * M_pts
        end = start + M_pts
        C[start:end, start:end] += G_m

    C = 0.5 * (C + C.T)
    Sigma_J = C[:2, :2].copy()
    eigvals, factor_pca, min_raw = _spectral_factor(C)

    return JointGaussianModel(
        geom=geom,
        M_pts=M_pts,
        s_grids=s_grids,
        sigma0=sigma0,
        M_J=M_J,
        Lambda_UV=Lambda_UV,
        dirichlet_mode=dirichlet_mode,
        C=C,
        Sigma_J=Sigma_J,
        eigenvalues=eigvals,
        factor_pca=factor_pca,
        min_raw_eigenvalue=min_raw,
    )


def build_single_string_covariance(
    p_start: np.ndarray,
    p_end: np.ndarray,
    M_pts: int = 31,
    sigma0: float = DEFAULT_SIGMA0,
    Lambda_UV: float = DEFAULT_LAMBDA_UV,
    grid_type: str = "uniform",
    dirichlet_mode: str = "mode_sum",
    n_gl: int = 32,
) -> SingleStringModel:
    """Build equal-time Dirichlet covariance model for a single flux tube (Model-QD)."""
    p0 = np.asarray(p_start, dtype=np.float64)
    p1 = np.asarray(p_end, dtype=np.float64)
    vec = p1 - p0
    L = float(np.linalg.norm(vec))
    if L <= 0.0:
        raise ValueError("Single string endpoints must be distinct.")
    e_hat = vec / L
    n_hat = np.array([-e_hat[1], e_hat[0]], dtype=np.float64)
    s_grid = make_arm_grid(L, M_pts, grid_type=grid_type)
    C = dirichlet_covariance(
        s_grid, L, sigma0=sigma0, Lambda_UV=Lambda_UV,
        mode=dirichlet_mode, n_gl=n_gl,
    )
    eigvals, factor_pca, min_raw = _spectral_factor(C)
    return SingleStringModel(
        p_start=p0.copy(),
        p_end=p1.copy(),
        length=L,
        e_hat=e_hat,
        n_hat=n_hat,
        M_pts=M_pts,
        s_grid=s_grid,
        sigma0=sigma0,
        Lambda_UV=Lambda_UV,
        dirichlet_mode=dirichlet_mode,
        C=C,
        eigenvalues=eigvals,
        factor_pca=factor_pca,
        min_raw_eigenvalue=min_raw,
    )


def build_delta_covariance(
    geom: YGeometry,
    M_pts: int = 31,
    sigma0: float = DEFAULT_SIGMA0,
    Lambda_UV: float = DEFAULT_LAMBDA_UV,
    sigma_delta_ratio: float = 0.5,
    grid_type: str = "uniform",
    dirichlet_mode: str = "mode_sum",
    n_gl: int = 32,
) -> DeltaModel:
    """Build Model-Delta equal-time covariance (3 independent edge strings, sigma_Delta = 0.5*sigma0)."""
    sigma_delta = sigma_delta_ratio * sigma0
    starts, ends = geom.delta_edges()
    edge_models = [
        build_single_string_covariance(
            starts[e], ends[e], M_pts=M_pts, sigma0=sigma_delta,
            Lambda_UV=Lambda_UV, grid_type=grid_type,
            dirichlet_mode=dirichlet_mode, n_gl=n_gl,
        )
        for e in range(3)
    ]
    d = 3 * M_pts
    C = np.zeros((d, d), dtype=np.float64)
    for e in range(3):
        s0 = e * M_pts
        s1 = s0 + M_pts
        C[s0:s1, s0:s1] = edge_models[e].C
    eigvals, factor_pca, _ = _spectral_factor(C)
    return DeltaModel(
        geom=geom,
        edge_models=edge_models,
        sigma_delta=sigma_delta,
        M_pts=M_pts,
        Lambda_UV=Lambda_UV,
        dirichlet_mode=dirichlet_mode,
        C=C,
        eigenvalues=eigvals,
        factor_pca=factor_pca,
    )
