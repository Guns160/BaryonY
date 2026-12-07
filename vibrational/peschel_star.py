"""
Peschel Gaussian Covariance Matrix Method for Vibrational Entanglement Entropy
on Discretized Y-Junction Star Graphs (Model-Y), Quark-Diquark Strings (Model-QD),
and Delta-Triangle Strings (Model-Delta) in (2+1)D Effective String Theory.

PHYS-2026-001: Baryonic Y-Junction Flux Tube Entanglement Tomography.

Units:
    By default string tension sigma_0 = 1, so lengths are in units of sigma_0^{-1/2},
    energies/masses in units of sigma_0^{1/2}, and default intrinsic flux-tube width
    (UV lattice spacing) is xi_0 = 0.185 * sigma_0^{-1/2}.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import integrate, linalg

# Default physical parameters for PHYS-2026-001 (in units where sigma_0 = 1)
XI_0_DEFAULT: float = 0.185
M_J_DEFAULT: float = 0.1355
SIGMA_0_DEFAULT: float = 1.0


# ---------------------------------------------------------------------------
# Core Peschel Gaussian Covariance & Symplectic Entropy Routines
# ---------------------------------------------------------------------------

def ground_state_covariances(
    M: np.ndarray,
    K: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute exact ground-state canonical covariance matrices X = <q q^T> and
    P = <p p^T> for the quadratic bosonic Hamiltonian

        H = (1/2) p^T M^{-1} p + (1/2) q^T K q,    [q_a, p_b] = i delta_{ab},

    via mass-weighted symmetric eigendecomposition.

    Parameters
    ----------
    M : (D, D) ndarray
        Real symmetric positive definite kinetic mass matrix.
    K : (D, D) ndarray
        Real symmetric positive definite potential stiffness matrix.

    Returns
    -------
    X : (D, D) ndarray
        Ground-state position covariance matrix <q q^T>.
    P : (D, D) ndarray
        Ground-state momentum covariance matrix <p p^T>.
    omegas : (D,) ndarray
        Sorted normal-mode angular frequencies omega_k > 0.
    """
    M_sym = 0.5 * (M + M.T)
    K_sym = 0.5 * (K + K.T)

    # Canonical Cholesky transformation M = L_M L_M^T:
    # q_tilde = L_M^T q, p_tilde = L_M^{-1} p preserve [q_tilde, p_tilde^T] = i I
    # without mixing degenerate diagonal arm-mass subspaces.
    try:
        L_M = linalg.cholesky(M_sym, lower=True)
    except linalg.LinAlgError as exc:
        raise ValueError(f"Mass matrix M is not positive definite: {exc}") from exc

    L_inv = linalg.solve_triangular(L_M, np.eye(M_sym.shape[0], dtype=float), lower=True)

    # Mass-weighted dynamical matrix K_tilde = L_M^{-1} K L_M^{-T}
    K_tilde = L_inv @ K_sym @ L_inv.T
    K_tilde = 0.5 * (K_tilde + K_tilde.T)

    # Use LAPACK divide-and-conquer ('evd') for ~1e-15 eigenvector orthogonality
    # on clustered star-graph modes (default 'evr'/MRRR can lose ~5e-14 orthogonality).
    w2, U = linalg.eigh(K_tilde, driver="evd")
    if np.any(w2 <= 0.0):
        raise ValueError(f"Stiffness matrix K is not positive definite: min eig = {w2.min()}")

    omegas = np.sqrt(w2)

    # X = (1/2) (L_M^{-T} U) Omega^{-1} (L_M^{-T} U)^T
    # P = (1/2) (L_M U) Omega (L_M U)^T
    A_X = L_inv.T @ U
    A_P = L_M @ U

    X = 0.5 * (A_X / omegas) @ A_X.T
    P = 0.5 * (A_P * omegas) @ A_P.T

    X = 0.5 * (X + X.T)
    P = 0.5 * (P + P.T)
    return X, P, omegas


def symplectic_eigenvalues(
    X: np.ndarray,
    P: np.ndarray,
    indices: Optional[Sequence[int]] = None,
    tol_violation: float = 1e-9,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the symplectic eigenvalues nu_k = eig(sqrt(X_V P_V)) of a subsystem V.

    Uses Cholesky factorization X_V = L L^T to reduce X_V P_V to the real
    symmetric positive definite similarity matrix W_V = L^T P_V L, guaranteeing
    real eigenvalues to machine precision.

    Parameters
    ----------
    X, P : (D, D) ndarrays
        Full-system ground-state covariance matrices.
    indices : sequence of int, optional
        DOF indices belonging to subsystem V. If None, uses all DOFs.
    tol_violation : float
        Maximum allowed numerical downward rounding below nu = 1/2.

    Returns
    -------
    nu : (n_V,) ndarray
        Symplectic eigenvalues clamped to >= 0.5.
    nu_raw : (n_V,) ndarray
        Unclamped symplectic eigenvalues sqrt(max(eig(W_V), 0)) for diagnostics.
    """
    if indices is None:
        X_V = X
        P_V = P
    else:
        idx = np.asarray(indices, dtype=int)
        if idx.size == 0:
            empty = np.empty(0, dtype=float)
            return empty, empty
        X_V = X[np.ix_(idx, idx)]
        P_V = P[np.ix_(idx, idx)]

    X_V = 0.5 * (X_V + X_V.T)
    P_V = 0.5 * (P_V + P_V.T)

    try:
        L_X = linalg.cholesky(X_V, lower=True)
        L_P = linalg.cholesky(P_V, lower=True)
        # Singular values of L_P^T L_X equal sqrt(eig(L_X^T P_V L_X)) without squaring kappa
        nu_raw = linalg.svdvals(L_P.T @ L_X)
    except linalg.LinAlgError:
        # Fallback to symmetric square root if Cholesky fails on extreme conditioning
        x_vals, x_vecs = linalg.eigh(X_V)
        p_vals, p_vecs = linalg.eigh(P_V)
        if np.any(x_vals <= 0.0) or np.any(p_vals <= 0.0):
            raise ValueError(
                f"X_V or P_V not positive definite: min(X)={x_vals.min()}, min(P)={p_vals.min()}"
            )
        X_sqrt = (x_vecs * np.sqrt(x_vals)) @ x_vecs.T
        P_sqrt = (p_vecs * np.sqrt(p_vals)) @ p_vecs.T
        nu_raw = linalg.svdvals(P_sqrt @ X_sqrt)

    nu_raw = np.sort(nu_raw)

    min_nu = float(nu_raw.min())
    if min_nu < 0.5 - tol_violation:
        raise ValueError(
            f"Heisenberg uncertainty violated: min symplectic eigenvalue = {min_nu:.12e} < 0.5"
        )

    nu = np.maximum(nu_raw, 0.5)
    return nu, nu_raw


def entanglement_entropy_from_symplectic(nu: np.ndarray, q: float = 1.0) -> float:
    """
    Evaluate Gaussian bosonic entanglement entropy S^{(q)} from symplectic eigenvalues nu >= 1/2.

    - Von Neumann (q = 1):
        S^{(1)} = sum_k [ (nu_k + 1/2) ln(nu_k + 1/2) - (nu_k - 1/2) ln(nu_k - 1/2) ]
    - Renyi-2 (q = 2):
        S^{(2)} = sum_k ln(2 nu_k)
    - General Renyi (q > 0, q != 1):
        S^{(q)} = (1 / (q - 1)) sum_k ln[ (nu_k + 1/2)^q - (nu_k - 1/2)^q ]
    """
    if nu.size == 0:
        return 0.0
    if q <= 0.0:
        raise ValueError(f"Renyi index q must be positive, got {q}")

    nu_c = np.maximum(np.asarray(nu, dtype=float), 0.5)
    delta = nu_c - 0.5
    active = delta > 1e-15
    if not np.any(active):
        return 0.0

    n_act = nu_c[active]
    d_act = delta[active]
    p_act = n_act + 0.5

    if abs(q - 1.0) < 1e-12:
        terms = p_act * np.log(p_act) - d_act * np.log(d_act)
        return float(np.sum(terms))

    if abs(q - 2.0) < 1e-12:
        return float(np.sum(np.log(2.0 * n_act)))

    # Numerically stable general q > 0, q != 1:
    # (nu + 1/2)^q - (nu - 1/2)^q = (nu + 1/2)^q * [1 - ((nu - 1/2)/(nu + 1/2))^q]
    log_ratio = np.log(d_act / p_act)  # strictly negative
    # -expm1(q * log_ratio) = 1 - exp(q * log_ratio) in (0, 1]
    log_bracket = q * np.log(p_act) + np.log(-np.expm1(q * log_ratio))
    return float(np.sum(log_bracket) / (q - 1.0))


# ---------------------------------------------------------------------------
# Model-Y: Discretized 3-Arm Star Graph for (2+1)D Y-Junction EST
# ---------------------------------------------------------------------------

class StarGraphModel:
    """
    Discretized 3-arm star harmonic-oscillator lattice for the (2+1)D Y-junction
    effective string action:

        L = (M_J / 2) |dot{eta}_J|^2
            + sum_{m=1}^3 (sigma_0 / 2) int_0^{L_m} ds [ (d_t u_m)^2 - (d_s u_m)^2 ]

    with boundary conditions u_m(0, t) = eta_J(t) . n_hat_m and u_m(L_m, t) = 0.

    Discretization:
        Arm m of length L_m is partitioned into N_m equal links of spacing a_m = L_m / N_m,
        with interior nodes s_{m,j} = j * a_m (j = 1, ..., N_m - 1).
        - Potential energy uses exact piecewise-linear finite differences on all N_m links.
        - Kinetic energy uses the trapezoidal (lumped-mass) rule, which assigns a half-link
          mass (sigma_0 * a_m / 2) (n_hat_m outer n_hat_m) to the junction 2x2 mass block
          M_JJ and (sigma_0 * a_m) to each interior arm node.

        Properties of this trapezoidal half-link discretization:
        1. M is strictly block-diagonal (canonical momenta remain strictly local to each site).
        2. M_JJ is strictly positive definite even for M_J = 0 (for non-collinear arms).
        3. The discrete junction inverse propagator is analytically
               K_disc(omega) = M_J omega^2 I_2
                               + sigma_0 sum_m (sinh(kappa_m) / a_m) coth(kappa_m N_m) (n_m n_m^T)
           where kappa_m = 2 arsinh(omega a_m / 2), giving O(a^2) convergence to the
           exact continuum propagator K(omega) as a -> 0.
    """

    def __init__(
        self,
        arm_lengths: Tuple[float, float, float],
        arm_angles: Tuple[float, float, float] = (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0),
        junction_pos: Tuple[float, float] = (0.0, 0.0),
        a: float = XI_0_DEFAULT,
        M_J: float = M_J_DEFAULT,
        sigma_0: float = SIGMA_0_DEFAULT,
        N_per_arm: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        self.arm_lengths = tuple(float(L) for L in arm_lengths)
        self.arm_angles = tuple(float(th) for th in arm_angles)
        self.junction_pos = np.asarray(junction_pos, dtype=float)
        self.a_target = float(a)
        self.M_J = float(M_J)
        self.sigma_0 = float(sigma_0)

        if any(L <= 0.0 for L in self.arm_lengths):
            raise ValueError(f"All arm lengths must be positive: {self.arm_lengths}")
        if self.M_J < 0.0:
            raise ValueError(f"M_J must be >= 0, got {self.M_J}")
        if self.sigma_0 <= 0.0:
            raise ValueError(f"sigma_0 must be > 0, got {self.sigma_0}")

        # Unit tangents e_hat_m and unit normals n_hat_m
        self.e_hats = np.array(
            [[math.cos(th), math.sin(th)] for th in self.arm_angles], dtype=float
        )
        self.n_hats = np.array(
            [[-math.sin(th), math.cos(th)] for th in self.arm_angles], dtype=float
        )

        # Number of links N_m per arm (at least 2 so every arm has >= 1 interior node)
        if N_per_arm is not None:
            self.N_per_arm = tuple(int(n) for n in N_per_arm)
            if any(n < 2 for n in self.N_per_arm):
                raise ValueError(f"Each N_m must be >= 2, got {self.N_per_arm}")
        else:
            self.N_per_arm = tuple(
                max(2, int(round(L / self.a_target))) for L in self.arm_lengths
            )

        self.a_eff = tuple(L / N for L, N in zip(self.arm_lengths, self.N_per_arm))

        # Build DOF layout and 2D equilibrium positions
        # Indices 0, 1: junction (eta_x, eta_y) at junction_pos
        # Subsequent blocks: interior nodes j = 1, ..., N_m - 1 on each arm m = 0, 1, 2
        self.arm_slices: List[slice] = []
        self.arm_s_coords: List[np.ndarray] = []
        positions = [self.junction_pos.copy(), self.junction_pos.copy()]

        offset = 2
        for m in range(3):
            n_int = self.N_per_arm[m] - 1
            s_vals = np.arange(1, self.N_per_arm[m], dtype=float) * self.a_eff[m]
            self.arm_s_coords.append(s_vals)
            self.arm_slices.append(slice(offset, offset + n_int))
            for s in s_vals:
                positions.append(self.junction_pos + s * self.e_hats[m])
            offset += n_int

        self.n_dofs = offset
        self.dof_positions = np.asarray(positions, dtype=float)  # shape (D, 2)

        # Assemble exact M and K matrices
        self.M, self.K = self._assemble_matrices()
        self.X, self.P, self.omegas = ground_state_covariances(self.M, self.K)

    @classmethod
    def symmetric(
        cls,
        R: float,
        a: float = XI_0_DEFAULT,
        M_J: float = M_J_DEFAULT,
        sigma_0: float = SIGMA_0_DEFAULT,
        N_per_arm: Optional[int] = None,
    ) -> "StarGraphModel":
        """Construct the symmetric Y-junction configuration T_sym(R)."""
        n_tuple = (N_per_arm, N_per_arm, N_per_arm) if N_per_arm is not None else None
        return cls(
            arm_lengths=(R, R, R),
            arm_angles=(0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0),
            junction_pos=(0.0, 0.0),
            a=a,
            M_J=M_J,
            sigma_0=sigma_0,
            N_per_arm=n_tuple,
        )

    def _assemble_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        """Assemble kinetic mass matrix M and stiffness matrix K."""
        D = self.n_dofs
        M = np.zeros((D, D), dtype=float)
        K = np.zeros((D, D), dtype=float)

        # Junction inertia term
        M[0, 0] = self.M_J
        M[1, 1] = self.M_J

        for m in range(3):
            a_m = self.a_eff[m]
            n_m = self.n_hats[m]
            nn_outer = np.outer(n_m, n_m)
            sl = self.arm_slices[m]
            idx_start = sl.start
            n_int = sl.stop - sl.start

            # Trapezoidal half-link mass at junction: (sigma_0 * a_m / 2) * (n_m outer n_m)
            M[0:2, 0:2] += 0.5 * self.sigma_0 * a_m * nn_outer

            # Interior node lumped masses: sigma_0 * a_m
            for k in range(n_int):
                M[idx_start + k, idx_start + k] = self.sigma_0 * a_m

            # Potential energy links: (sigma_0 / (2 a_m)) * sum_{j=0}^{N_m-1} (u_{j+1} - u_j)^2
            k_link = self.sigma_0 / a_m

            # Link j = 0: (u_{m,1} - eta_J . n_m)^2
            K[0:2, 0:2] += k_link * nn_outer
            K[0:2, idx_start] -= k_link * n_m
            K[idx_start, 0:2] -= k_link * n_m
            K[idx_start, idx_start] += k_link

            # Interior links j = 1, ..., N_m - 2
            for k in range(n_int - 1):
                i0 = idx_start + k
                i1 = idx_start + k + 1
                K[i0, i0] += k_link
                K[i1, i1] += k_link
                K[i0, i1] -= k_link
                K[i1, i0] -= k_link

            # Final link j = N_m - 1: (0 - u_{m, N_m - 1})^2
            K[idx_start + n_int - 1, idx_start + n_int - 1] += k_link

        return M, K

    def subsystem_indices_disk(
        self,
        center: Tuple[float, float] = (0.0, 0.0),
        ell: float = 0.5,
        inclusive: bool = True,
        tol: float = 1e-12,
    ) -> np.ndarray:
        """Return DOF indices whose equilibrium position lies inside disk B_ell(center)."""
        c = np.asarray(center, dtype=float)
        dists = np.linalg.norm(self.dof_positions - c[None, :], axis=1)
        if inclusive:
            mask = dists <= ell + tol
        else:
            mask = dists < ell - tol
        return np.flatnonzero(mask)

    def subsystem_entropy(
        self,
        indices: Sequence[int],
        q: float = 1.0,
    ) -> Dict[str, object]:
        """Compute symplectic eigenvalues and Renyi/vN entropy for a given index subset."""
        idx = np.asarray(indices, dtype=int)
        nu, nu_raw = symplectic_eigenvalues(self.X, self.P, idx)
        S = entanglement_entropy_from_symplectic(nu, q=q)
        return {
            "entropy": S,
            "n_dofs_V": int(idx.size),
            "n_dofs_total": int(self.n_dofs),
            "nu": nu,
            "nu_raw": nu_raw,
            "min_nu_raw": float(nu_raw.min()) if nu_raw.size > 0 else float("nan"),
        }

    def disk_entropy(
        self,
        center: Tuple[float, float] = (0.0, 0.0),
        ell: float = 0.5,
        q: float = 1.0,
        inclusive: bool = True,
    ) -> Dict[str, object]:
        """Compute vibrational entanglement entropy for disk probe V = B_ell(center)."""
        idx = self.subsystem_indices_disk(center=center, ell=ell, inclusive=inclusive)
        res = self.subsystem_entropy(idx, q=q)
        res["indices"] = idx
        res["junction_in_V"] = bool(idx.size >= 2 and idx[0] == 0 and idx[1] == 1)
        return res

    def complement_indices(self, indices: Sequence[int]) -> np.ndarray:
        """Return complement DOF indices V_bar = {0, ..., D-1} \\ V."""
        mask = np.ones(self.n_dofs, dtype=bool)
        mask[np.asarray(indices, dtype=int)] = False
        return np.flatnonzero(mask)

    def pure_state_residual(self) -> float:
        """Return max |X P - (1/4) I| (should be ~1e-15 for exact pure ground state)."""
        XP = self.X @ self.P
        return float(np.max(np.abs(XP - 0.25 * np.eye(self.n_dofs))))

    def continuum_K_omega(self, omega: float) -> np.ndarray:
        """Exact continuum Euclidean inverse propagator K(omega) from S_{EST}^{(Y)}."""
        K_w = self.M_J * (omega ** 2) * np.eye(2)
        for m in range(3):
            L_m = self.arm_lengths[m]
            wL = omega * L_m
            if abs(wL) < 1e-6:
                # omega * coth(omega L) = (1/L) * (1 + (wL)^2/3 - (wL)^4/45 + ...)
                factor = (1.0 / L_m) * (1.0 + (wL ** 2) / 3.0 - (wL ** 4) / 45.0)
            elif abs(wL) > 50.0:
                factor = abs(omega)
            else:
                factor = omega / math.tanh(wL)
            K_w += self.sigma_0 * factor * np.outer(self.n_hats[m], self.n_hats[m])
        return K_w

    def discrete_K_omega(self, omega: float) -> np.ndarray:
        """Exact analytical discrete Euclidean inverse propagator K_disc(omega)."""
        K_w = self.M_J * (omega ** 2) * np.eye(2)
        for m in range(3):
            a_m = self.a_eff[m]
            N_m = self.N_per_arm[m]
            if abs(omega) < 1e-12:
                factor = 1.0 / self.arm_lengths[m]
            else:
                kappa = 2.0 * math.asinh(0.5 * abs(omega) * a_m)
                kN = kappa * N_m
                coth_kN = 1.0 if kN > 50.0 else 1.0 / math.tanh(kN)
                factor = (math.sinh(kappa) / a_m) * coth_kN
            K_w += self.sigma_0 * factor * np.outer(self.n_hats[m], self.n_hats[m])
        return K_w

    def continuum_junction_covariance(self) -> np.ndarray:
        """
        Compute exact continuum 2x2 junction covariance
            Sigma_J = (1/pi) int_0^inf d_omega K(omega)^{-1}
        Requires M_J > 0 for UV finiteness.
        """
        if self.M_J <= 0.0:
            raise ValueError("Continuum junction variance requires M_J > 0 (UV-divergent at M_J = 0).")

        Sigma = np.zeros((2, 2), dtype=float)
        # Change of variable omega = t / (1 - t), d_omega = dt / (1 - t)^2 on [0, 1)
        for i in range(2):
            for j in range(i, 2):
                def integrand(t: float) -> float:
                    if t >= 1.0 - 1e-15:
                        return 0.0
                    w = t / (1.0 - t)
                    jac = 1.0 / ((1.0 - t) ** 2)
                    K_inv = np.linalg.inv(self.continuum_K_omega(w))
                    return float(K_inv[i, j] * jac)

                val, _ = integrate.quad(integrand, 0.0, 1.0, epsabs=1e-13, epsrel=1e-12, limit=200)
                Sigma[i, j] = val / math.pi
                Sigma[j, i] = Sigma[i, j]
        return Sigma

    def continuum_cross_covariance(self, arm_idx: int, s: float) -> np.ndarray:
        """
        Compute exact continuum equal-time cross-covariance <eta_J u_m(s)>:
            (1/pi) int_0^inf d_omega [sinh(omega(L_m - s))/sinh(omega L_m)] K(omega)^{-1} n_hat_m.
        UV-finite for any s > 0 (even when M_J = 0).
        """
        L_m = self.arm_lengths[arm_idx]
        n_m = self.n_hats[arm_idx]
        if not (0.0 < s < L_m):
            raise ValueError(f"s must lie in (0, L_m) = (0, {L_m}), got {s}")

        out = np.zeros(2, dtype=float)
        for comp in range(2):
            def integrand(t: float) -> float:
                if t >= 1.0 - 1e-15:
                    return 0.0
                w = t / (1.0 - t)
                jac = 1.0 / ((1.0 - t) ** 2)
                wL = w * L_m
                ws = w * s
                if ws > 700.0:
                    return 0.0
                if wL < 1e-6:
                    ratio = (L_m - s) / L_m
                elif wL > 50.0:
                    ratio = math.exp(-ws) * (1.0 - math.exp(-2.0 * w * (L_m - s)))
                else:
                    ratio = math.sinh(w * (L_m - s)) / math.sinh(wL)
                vec = np.linalg.solve(self.continuum_K_omega(w), n_m)
                return float(ratio * vec[comp] * jac)

            val, _ = integrate.quad(integrand, 0.0, 1.0, epsabs=1e-13, epsrel=1e-12, limit=200)
            out[comp] = val / math.pi
        return out

    def continuum_arm_covariance(
        self,
        m1: int,
        s1: float,
        m2: int,
        s2: float,
    ) -> float:
        """
        Compute exact continuum equal-time covariance <u_{m1}(s1) u_{m2}(s2)>
        for either m1 != m2 or (m1 == m2 and s1 != s2).
        """
        if m1 == m2 and abs(s1 - s2) < 1e-14:
            raise ValueError("Coincident continuum arm variance <u_m(s)^2> is UV-divergent; use s1 != s2.")
        L1 = self.arm_lengths[m1]
        L2 = self.arm_lengths[m2]
        n1 = self.n_hats[m1]
        n2 = self.n_hats[m2]

        # Dirichlet contribution (only when m1 == m2)
        g_dir = 0.0
        if m1 == m2:
            num = math.sin(math.pi * (s1 + s2) / (2.0 * L1))
            den = math.sin(math.pi * abs(s1 - s2) / (2.0 * L1))
            g_dir = math.log(num / den) / (2.0 * math.pi * self.sigma_0)

        # Junction-mediated contribution
        def ratio_fn(w: float, s: float, L: float) -> float:
            wL = w * L
            ws = w * s
            if ws > 700.0:
                return 0.0
            if wL < 1e-6:
                return (L - s) / L
            if wL > 50.0:
                return math.exp(-ws) * (1.0 - math.exp(-2.0 * w * (L - s)))
            return math.sinh(w * (L - s)) / math.sinh(wL)

        def integrand(t: float) -> float:
            if t >= 1.0 - 1e-15:
                return 0.0
            w = t / (1.0 - t)
            jac = 1.0 / ((1.0 - t) ** 2)
            r1 = ratio_fn(w, s1, L1)
            r2 = ratio_fn(w, s2, L2)
            if r1 == 0.0 or r2 == 0.0:
                return 0.0
            vec = np.linalg.solve(self.continuum_K_omega(w), n2)
            return float(r1 * r2 * float(np.dot(n1, vec)) * jac)

        val, _ = integrate.quad(integrand, 0.0, 1.0, epsabs=1e-13, epsrel=1e-12, limit=200)
        return g_dir + val / math.pi

    def discrete_arm_dirichlet_variance(self, arm_idx: int, node_j: int) -> float:
        """
        Exact discrete Dirichlet variance <u_Dir(s_j)^2> for a single isolated arm
        with spacing a_m and N_m links, for verifying the exact decomposition
        <u_m(s_j)^2> = w_Dir,disc^2(s_j) + w_{junc->m,disc}^2(s_j).
        """
        N_m = self.N_per_arm[arm_idx]
        a_m = self.a_eff[arm_idx]
        k = np.arange(1, N_m, dtype=float)
        # Normal-mode frequencies omega_k = (2 / a_m) sin(k pi / (2 N_m))
        omega_k = (2.0 / a_m) * np.sin(0.5 * math.pi * k / N_m)
        # Normalized eigenmodes: phi_k(j) = sqrt(2 / (sigma_0 a_m N_m)) sin(k pi j / N_m)
        sines = np.sin(math.pi * k * node_j / N_m)
        return float(np.sum((sines ** 2) / omega_k) / (self.sigma_0 * a_m * N_m))

    def continuum_arm_junc_variance(self, arm_idx: int, s: float) -> float:
        """UV-finite continuum junction-induced arm variance w_{junc->m}^2(s)."""
        L_m = self.arm_lengths[arm_idx]
        n_m = self.n_hats[arm_idx]

        def integrand(t: float) -> float:
            if t >= 1.0 - 1e-15:
                return 0.0
            w = t / (1.0 - t)
            jac = 1.0 / ((1.0 - t) ** 2)
            wL = w * L_m
            ws = w * s
            if ws > 350.0:
                return 0.0
            if wL < 1e-6:
                r = (L_m - s) / L_m
            elif wL > 50.0:
                r = math.exp(-ws) * (1.0 - math.exp(-2.0 * w * (L_m - s)))
            else:
                r = math.sinh(w * (L_m - s)) / math.sinh(wL)
            vec = np.linalg.solve(self.continuum_K_omega(w), n_m)
            return float((r ** 2) * float(np.dot(n_m, vec)) * jac)

        val, _ = integrate.quad(integrand, 0.0, 1.0, epsabs=1e-13, epsrel=1e-12, limit=200)
        return val / math.pi


# ---------------------------------------------------------------------------
# Model-QD: Discretized Single String with Fixed Ends
# ---------------------------------------------------------------------------

class StringChainModel:
    """
    Discretized single effective string of length L with spacing a_eff = L / N,
    tension sigma_0, and fixed Dirichlet endpoints u(0) = u(L) = 0.

    Note:
        Because M = (sigma_0 a_eff) I and K = (sigma_0 / a_eff) tridiag(-1, 2, -1)
        both scale linearly with sigma_0, X_V P_V and all vibrational entanglement
        entropies are strictly independent of sigma_0.
    """

    def __init__(
        self,
        p_start: Tuple[float, float],
        p_end: Tuple[float, float],
        a: float = XI_0_DEFAULT,
        sigma_0: float = SIGMA_0_DEFAULT,
        N_intervals: Optional[int] = None,
    ) -> None:
        self.p_start = np.asarray(p_start, dtype=float)
        self.p_end = np.asarray(p_end, dtype=float)
        self.length = float(np.linalg.norm(self.p_end - self.p_start))
        if self.length <= 0.0:
            raise ValueError("String endpoints must be distinct.")
        self.a_target = float(a)
        self.sigma_0 = float(sigma_0)
        if self.sigma_0 <= 0.0:
            raise ValueError(f"sigma_0 must be > 0, got {self.sigma_0}")

        if N_intervals is not None:
            self.N_intervals = int(N_intervals)
            if self.N_intervals < 2:
                raise ValueError(f"N_intervals must be >= 2, got {self.N_intervals}")
        else:
            self.N_intervals = max(2, int(round(self.length / self.a_target)))

        self.a_eff = self.length / self.N_intervals
        self.n_dofs = self.N_intervals - 1

        # Equilibrium 2D positions of interior nodes j = 1, ..., N - 1
        fracs = np.arange(1, self.N_intervals, dtype=float) / self.N_intervals
        self.s_coords = fracs * self.length
        self.dof_positions = (
            self.p_start[None, :] + fracs[:, None] * (self.p_end - self.p_start)[None, :]
        )

        # Assemble M and K
        self.M = (self.sigma_0 * self.a_eff) * np.eye(self.n_dofs, dtype=float)
        k_link = self.sigma_0 / self.a_eff
        self.K = k_link * (
            2.0 * np.eye(self.n_dofs, dtype=float)
            - np.eye(self.n_dofs, k=1, dtype=float)
            - np.eye(self.n_dofs, k=-1, dtype=float)
        )
        self.X, self.P, self.omegas = ground_state_covariances(self.M, self.K)

    @classmethod
    def qd_for_tsym(
        cls,
        R: float,
        a: float = XI_0_DEFAULT,
        sigma_0: float = SIGMA_0_DEFAULT,
        N_intervals: Optional[int] = None,
    ) -> "StringChainModel":
        """
        Physical Model-QD for T_sym(R):
            Quark q_1 at (R, 0), pointlike diquark q_23 at midpoint (-R/2, 0),
            giving string length L_QD = 3R/2 passing through the origin (0, 0) at s = R/2.
        """
        return cls(
            p_start=(-0.5 * R, 0.0),
            p_end=(R, 0.0),
            a=a,
            sigma_0=sigma_0,
            N_intervals=N_intervals,
        )

    @classmethod
    def centered(
        cls,
        L: float,
        a: float = XI_0_DEFAULT,
        sigma_0: float = SIGMA_0_DEFAULT,
        N_intervals: Optional[int] = None,
    ) -> "StringChainModel":
        """Symmetric string of length L centered at origin: (-L/2, 0) to (+L/2, 0)."""
        return cls(
            p_start=(-0.5 * L, 0.0),
            p_end=(0.5 * L, 0.0),
            a=a,
            sigma_0=sigma_0,
            N_intervals=N_intervals,
        )

    def subsystem_indices_disk(
        self,
        center: Tuple[float, float] = (0.0, 0.0),
        ell: float = 0.5,
        inclusive: bool = True,
        tol: float = 1e-12,
    ) -> np.ndarray:
        """Return interior node indices lying inside disk B_ell(center)."""
        c = np.asarray(center, dtype=float)
        dists = np.linalg.norm(self.dof_positions - c[None, :], axis=1)
        if inclusive:
            mask = dists <= ell + tol
        else:
            mask = dists < ell - tol
        return np.flatnonzero(mask)

    def subsystem_entropy(self, indices: Sequence[int], q: float = 1.0) -> Dict[str, object]:
        idx = np.asarray(indices, dtype=int)
        nu, nu_raw = symplectic_eigenvalues(self.X, self.P, idx)
        S = entanglement_entropy_from_symplectic(nu, q=q)
        return {
            "entropy": S,
            "n_dofs_V": int(idx.size),
            "n_dofs_total": int(self.n_dofs),
            "nu": nu,
            "nu_raw": nu_raw,
            "min_nu_raw": float(nu_raw.min()) if nu_raw.size > 0 else float("nan"),
        }

    def disk_entropy(
        self,
        center: Tuple[float, float] = (0.0, 0.0),
        ell: float = 0.5,
        q: float = 1.0,
        inclusive: bool = True,
    ) -> Dict[str, object]:
        idx = self.subsystem_indices_disk(center=center, ell=ell, inclusive=inclusive)
        res = self.subsystem_entropy(idx, q=q)
        res["indices"] = idx
        return res

    def pure_state_residual(self) -> float:
        XP = self.X @ self.P
        return float(np.max(np.abs(XP - 0.25 * np.eye(self.n_dofs))))


# ---------------------------------------------------------------------------
# Model-Delta: 3 Independent Edge Strings with Tension sigma_Delta = 0.5 sigma_0
# ---------------------------------------------------------------------------

class DeltaTriangleModel:
    """
    Model-Delta: 3 independent discretized edge strings connecting the static quarks
    (x_1, x_2, x_3) with tension sigma_Delta = 0.5 * sigma_0.

    Since the 3 edge chains are completely uncoupled, the full covariance matrices
    are block-diagonal and the vibrational entanglement entropy for any probe V is
    the exact sum of the 3 edge entropies (and is strictly independent of sigma_Delta).
    """

    def __init__(
        self,
        vertices: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
        a: float = XI_0_DEFAULT,
        sigma_delta: float = 0.5 * SIGMA_0_DEFAULT,
        N_per_edge: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        self.vertices = tuple(np.asarray(v, dtype=float) for v in vertices)
        self.a_target = float(a)
        self.sigma_delta = float(sigma_delta)
        pairs = [(0, 1), (1, 2), (2, 0)]
        self.edges: List[StringChainModel] = []
        for idx_e, (i, j) in enumerate(pairs):
            n_e = N_per_edge[idx_e] if N_per_edge is not None else None
            self.edges.append(
                StringChainModel(
                    p_start=tuple(self.vertices[i]),
                    p_end=tuple(self.vertices[j]),
                    a=a,
                    sigma_0=sigma_delta,
                    N_intervals=n_e,
                )
            )
        self.n_dofs = sum(e.n_dofs for e in self.edges)

    @classmethod
    def symmetric(
        cls,
        R: float,
        a: float = XI_0_DEFAULT,
        sigma_delta: float = 0.5 * SIGMA_0_DEFAULT,
        N_per_edge: Optional[int] = None,
    ) -> "DeltaTriangleModel":
        """Construct Model-Delta for the equilateral triangle T_sym(R)."""
        verts = tuple(
            (R * math.cos(2.0 * math.pi * m / 3.0), R * math.sin(2.0 * math.pi * m / 3.0))
            for m in range(3)
        )
        n_tuple = (N_per_edge, N_per_edge, N_per_edge) if N_per_edge is not None else None
        return cls(vertices=verts, a=a, sigma_delta=sigma_delta, N_per_edge=n_tuple)

    def disk_entropy(
        self,
        center: Tuple[float, float] = (0.0, 0.0),
        ell: float = 0.5,
        q: float = 1.0,
        inclusive: bool = True,
    ) -> Dict[str, object]:
        total_S = 0.0
        total_nV = 0
        per_edge = []
        for edge in self.edges:
            res = edge.disk_entropy(center=center, ell=ell, q=q, inclusive=inclusive)
            total_S += float(res["entropy"])
            total_nV += int(res["n_dofs_V"])
            per_edge.append(
                {
                    "entropy": float(res["entropy"]),
                    "n_dofs_V": int(res["n_dofs_V"]),
                }
            )
        return {
            "entropy": total_S,
            "n_dofs_V": total_nV,
            "n_dofs_total": int(self.n_dofs),
            "per_edge": per_edge,
        }


# ---------------------------------------------------------------------------
# Independent Analytical C3-Decomposed Cross-Check for Symmetric Star Graph
# ---------------------------------------------------------------------------

def c3_decomposed_star_entropy(
    R: float,
    N_per_arm: int,
    k_arm_nodes_in_V: int,
    M_J: float = M_J_DEFAULT,
    sigma_0: float = SIGMA_0_DEFAULT,
    q: float = 1.0,
) -> Dict[str, float]:
    """
    Independent exact decomposition of T_sym(R) centered disk entropy via C3 symmetry:
        S_Y(B_ell(0)) = S_Dir(A_2 mode) + 2 * S_Neu(E doublet, M_eff = 2/3 M_J)
    where k_arm_nodes_in_V is the number of interior arm nodes per arm inside V
    (0 <= k_arm_nodes_in_V <= N_per_arm - 1), and the junction node is always in V.
    """
    a = R / N_per_arm
    n_int = N_per_arm - 1
    k_link = sigma_0 / a

    # 1. A_2 mode: pure Dirichlet chain with n_int interior nodes j = 1..N-1
    M_dir = (sigma_0 * a) * np.eye(n_int)
    K_dir = k_link * (
        2.0 * np.eye(n_int) - np.eye(n_int, k=1) - np.eye(n_int, k=-1)
    )
    X_d, P_d, _ = ground_state_covariances(M_dir, K_dir)
    idx_d = np.arange(0, k_arm_nodes_in_V, dtype=int)
    nu_d, _ = symplectic_eigenvalues(X_d, P_d, idx_d)
    S_dir = entanglement_entropy_from_symplectic(nu_d, q=q)

    # 2. E mode (each of 2 degenerate copies): nodes j = 0, 1, ..., N-1 (size N)
    #    Node j=0 has mass (2/3) M_J + (1/2) sigma_0 a and 1 link to j=1.
    M_neu = (sigma_0 * a) * np.eye(N_per_arm)
    M_neu[0, 0] = (2.0 / 3.0) * M_J + 0.5 * sigma_0 * a
    K_neu = k_link * (
        2.0 * np.eye(N_per_arm) - np.eye(N_per_arm, k=1) - np.eye(N_per_arm, k=-1)
    )
    K_neu[0, 0] = k_link  # only one link (0 -- 1) attached to node 0
    X_n, P_n, _ = ground_state_covariances(M_neu, K_neu)
    # Subsystem includes node j=0 (junction) plus j=1..k_arm_nodes_in_V
    idx_n = np.arange(0, k_arm_nodes_in_V + 1, dtype=int)
    nu_n, _ = symplectic_eigenvalues(X_n, P_n, idx_n)
    S_neu = entanglement_entropy_from_symplectic(nu_n, q=q)

    return {
        "S_total": S_dir + 2.0 * S_neu,
        "S_A2_dirichlet": S_dir,
        "S_E_single": S_neu,
        "S_E_doublet": 2.0 * S_neu,
    }
