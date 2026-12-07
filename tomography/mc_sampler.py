"""Scrambled Sobol Quasi-Monte Carlo (RQMC) sampler for (2+1)D flux-tube tomography.

Implements:
- Randomized Quasi-Monte Carlo using B independent scrambled Sobol replicates
  of 2^m points each (yielding O(N^{-1+eps}) QMC convergence AND exact unbiased
  standard error sigma_num across replicates).
- Optimal coordinate ordering: entanglement radius coordinate(s) in the lowest
  Sobol dimensions, followed by Gaussian PCA modes in descending eigenvalue order.
- Both fixed-radius P_fix(xi) = delta(xi - xi0) and exponential-radius
  P_exp(xi) = xi0^{-1} exp(-xi / xi0) via exact inverse-CDF transform -xi0 * ln(1 - u).
- Both i.i.d. {xi_1, xi_2, xi_3} (primary) and shared xi (sensitivity mode).
- Common Random Numbers (CRN) ensemble objects so multi-probe spatial / radius scans
  reuse the exact same sampled configurations with low point-to-point variance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import ndtri
from scipy.stats.qmc import Sobol

from .crossing import (
    LN3,
    evaluate_delta_disk_probe,
    evaluate_rect_strip_probe,
    evaluate_single_string_disk_probe,
    evaluate_thin_slab_probe,
    evaluate_y_disk_probe,
    reconstruct_delta_curves,
    reconstruct_single_string_curves,
    reconstruct_y_curves,
)
from .est_propagator import (
    DEFAULT_XI0,
    DeltaModel,
    JointGaussianModel,
    SingleStringModel,
)


@dataclass(frozen=True)
class RQMCConfig:
    """Configuration for Randomized Quasi-Monte Carlo (scrambled Sobol)."""

    m_pow: int = 11          # 2^m_pow points per replicate (default 2048)
    n_replicates: int = 8    # B independent scrambled replicates (default 8 => 16384 total)
    seed: int = 2026001
    factor_method: str = "pca"  # "pca" (optimal for QMC) or "cholesky"

    @property
    def n_per_replicate(self) -> int:
        return 1 << self.m_pow

    @property
    def n_total(self) -> int:
        return self.n_replicates * (1 << self.m_pow)


@dataclass
class ProbeEstimate:
    """RQMC estimate for a single probe placement."""

    mean: float
    stderr: float
    replicate_means: np.ndarray
    n_total: int
    channel_probs: Dict[str, float] = field(default_factory=dict)
    channel_stderrs: Dict[str, float] = field(default_factory=dict)
    regime_probs: Dict[str, float] = field(default_factory=dict)


@dataclass
class EnsembleY:
    """Pre-sampled RQMC ensemble of instantaneous Model-Y 3-arm configurations."""

    model: JointGaussianModel
    xi0: float
    xi_dist: str
    xi_mode: str
    qmc: RQMCConfig
    x_J: np.ndarray       # shape (B, N_rep, 2)
    curves: np.ndarray    # shape (B, N_rep, 3, M_pts + 2, 2)
    xi: np.ndarray        # shape (B, N_rep, 3)


@dataclass
class EnsembleQD:
    """Pre-sampled RQMC ensemble of instantaneous Model-QD single-string configurations."""

    model: SingleStringModel
    xi0: float
    xi_dist: str
    qmc: RQMCConfig
    curves: np.ndarray    # shape (B, N_rep, M_pts + 2, 2)
    xi: np.ndarray        # shape (B, N_rep)


@dataclass
class EnsembleDelta:
    """Pre-sampled RQMC ensemble of instantaneous Model-Delta 3-edge configurations."""

    model: DeltaModel
    xi0: float
    xi_dist: str
    xi_mode: str
    qmc: RQMCConfig
    curves: np.ndarray    # shape (B, N_rep, 3, M_pts + 2, 2)
    xi: np.ndarray        # shape (B, N_rep, 3)


def _draw_sobol_replicates(dim: int, qmc: RQMCConfig) -> np.ndarray:
    """Draw B independent scrambled Sobol replicates of shape (B, 2^m_pow, dim) in (0, 1)."""
    if dim == 0:
        return np.empty((qmc.n_replicates, qmc.n_per_replicate, 0), dtype=np.float64)
    ss = np.random.SeedSequence(qmc.seed)
    child_seeds = ss.spawn(qmc.n_replicates)
    out = np.empty((qmc.n_replicates, qmc.n_per_replicate, dim), dtype=np.float64)
    for b, cseed in enumerate(child_seeds):
        rng = np.random.default_rng(cseed)
        engine = Sobol(d=dim, scramble=True, rng=rng)
        u = engine.random_base2(m=qmc.m_pow)
        # Guard against exact 0 or 1 before inverse-CDF transforms
        out[b] = np.clip(u, 1e-15, 1.0 - 1e-15)
    return out


def _transform_xi(
    u_xi: np.ndarray,
    xi0: float,
    xi_dist: str,
    n_arms: int,
    xi_mode: str,
    shape_prefix: Tuple[int, int],
) -> np.ndarray:
    """Transform Sobol coordinates to entanglement radii xi."""
    B, N_rep = shape_prefix
    if xi_dist == "fix":
        if n_arms == 1:
            return np.full((B, N_rep), float(xi0), dtype=np.float64)
        return np.full((B, N_rep, n_arms), float(xi0), dtype=np.float64)
    elif xi_dist == "exp":
        raw = -float(xi0) * np.log1p(-u_xi)  # exact -xi0 * ln(1 - u)
        if n_arms == 1:
            return raw[:, :, 0]
        if xi_mode == "iid":
            return raw
        elif xi_mode == "shared":
            return np.broadcast_to(raw[:, :, 0:1], (B, N_rep, n_arms)).copy()
        else:
            raise ValueError(f"Unknown xi_mode={xi_mode!r}; expected 'iid' or 'shared'.")
    else:
        raise ValueError(f"Unknown xi_dist={xi_dist!r}; expected 'fix' or 'exp'.")


def _rqmc_mean_stderr(rep_vals: np.ndarray) -> Tuple[float, float]:
    """Compute RQMC mean and exact unbiased standard error across B replicates."""
    vals = np.asarray(rep_vals, dtype=np.float64)
    B = vals.size
    mean = float(np.mean(vals))
    if B <= 1:
        return mean, 0.0
    stderr = float(np.std(vals, ddof=1) / np.sqrt(B))
    return mean, stderr


def sample_y_ensemble(
    model: JointGaussianModel,
    xi0: float = DEFAULT_XI0,
    xi_dist: str = "exp",
    xi_mode: str = "iid",
    qmc: Optional[RQMCConfig] = None,
) -> EnsembleY:
    """Generate a scrambled Sobol RQMC ensemble of Model-Y 3-arm configurations."""
    if qmc is None:
        qmc = RQMCConfig()

    if qmc.factor_method == "pca":
        A = model.factor_pca  # (d, r)
    elif qmc.factor_method == "cholesky":
        A = model.cholesky_factor()  # (d, d)
    else:
        raise ValueError(f"Unknown factor_method={qmc.factor_method!r}.")

    r_gauss = A.shape[1]
    if xi_dist == "fix":
        d_xi = 0
    elif xi_dist == "exp":
        d_xi = 3 if xi_mode == "iid" else 1
    else:
        raise ValueError(f"Unknown xi_dist={xi_dist!r}; expected 'fix' or 'exp'.")

    U = _draw_sobol_replicates(d_xi + r_gauss, qmc)
    B, N_rep = qmc.n_replicates, qmc.n_per_replicate

    xi = _transform_xi(U[:, :, :d_xi], xi0, xi_dist, n_arms=3, xi_mode=xi_mode, shape_prefix=(B, N_rep))
    G = ndtri(U[:, :, d_xi:])  # (B, N_rep, r_gauss)
    Z = G @ A.T                # (B, N_rep, d)

    x_J_all = np.empty((B, N_rep, 2), dtype=np.float64)
    curves_all = np.empty((B, N_rep, 3, model.M_pts + 2, 2), dtype=np.float64)
    for b in range(B):
        x_J_b, curves_b = reconstruct_y_curves(model, Z[b])
        x_J_all[b] = x_J_b
        curves_all[b] = curves_b

    return EnsembleY(
        model=model,
        xi0=float(xi0),
        xi_dist=xi_dist,
        xi_mode=xi_mode,
        qmc=qmc,
        x_J=x_J_all,
        curves=curves_all,
        xi=xi,
    )


def sample_qd_ensemble(
    model: SingleStringModel,
    xi0: float = DEFAULT_XI0,
    xi_dist: str = "exp",
    qmc: Optional[RQMCConfig] = None,
) -> EnsembleQD:
    """Generate a scrambled Sobol RQMC ensemble of Model-QD single-string configurations."""
    if qmc is None:
        qmc = RQMCConfig()

    A = model.factor_pca
    r_gauss = A.shape[1]
    d_xi = 0 if xi_dist == "fix" else 1

    U = _draw_sobol_replicates(d_xi + r_gauss, qmc)
    B, N_rep = qmc.n_replicates, qmc.n_per_replicate

    xi = _transform_xi(U[:, :, :d_xi], xi0, xi_dist, n_arms=1, xi_mode="iid", shape_prefix=(B, N_rep))
    G = ndtri(U[:, :, d_xi:])
    u_samp = G @ A.T  # (B, N_rep, M_pts)

    curves_all = np.empty((B, N_rep, model.M_pts + 2, 2), dtype=np.float64)
    for b in range(B):
        curves_all[b] = reconstruct_single_string_curves(model, u_samp[b])

    return EnsembleQD(
        model=model,
        xi0=float(xi0),
        xi_dist=xi_dist,
        qmc=qmc,
        curves=curves_all,
        xi=xi,
    )


def sample_delta_ensemble(
    model: DeltaModel,
    xi0: float = DEFAULT_XI0,
    xi_dist: str = "exp",
    xi_mode: str = "iid",
    qmc: Optional[RQMCConfig] = None,
) -> EnsembleDelta:
    """Generate a scrambled Sobol RQMC ensemble of Model-Delta 3-edge configurations."""
    if qmc is None:
        qmc = RQMCConfig()

    A = model.factor_pca
    r_gauss = A.shape[1]
    if xi_dist == "fix":
        d_xi = 0
    elif xi_dist == "exp":
        d_xi = 3 if xi_mode == "iid" else 1
    else:
        raise ValueError(f"Unknown xi_dist={xi_dist!r}.")

    U = _draw_sobol_replicates(d_xi + r_gauss, qmc)
    B, N_rep = qmc.n_replicates, qmc.n_per_replicate

    xi = _transform_xi(U[:, :, :d_xi], xi0, xi_dist, n_arms=3, xi_mode=xi_mode, shape_prefix=(B, N_rep))
    G = ndtri(U[:, :, d_xi:])
    u_samp = G @ A.T  # (B, N_rep, 3*M_pts)

    curves_all = np.empty((B, N_rep, 3, model.M_pts + 2, 2), dtype=np.float64)
    for b in range(B):
        curves_all[b] = reconstruct_delta_curves(model, u_samp[b])

    return EnsembleDelta(
        model=model,
        xi0=float(xi0),
        xi_dist=xi_dist,
        xi_mode=xi_mode,
        qmc=qmc,
        curves=curves_all,
        xi=xi,
    )


# ---------------------------------------------------------------------------
# RQMC Probe Estimators
# ---------------------------------------------------------------------------


def estimate_y_disk(
    ensemble: EnsembleY,
    x0: Sequence[float],
    ell: float,
    strict_core_shell_zero: bool = False,
    method: str = "exact_arcs",
    n_phi: int = 360,
) -> ProbeEstimate:
    """Evaluate Model-Y disk probe B_ell(x_0) across all RQMC replicates."""
    B = ensemble.qmc.n_replicates
    N_rep = ensemble.qmc.n_per_replicate
    quarks = ensemble.model.geom.quarks

    rep_means = np.empty(B, dtype=np.float64)
    ch_keys = ("0", "2ln3", "3ln3", "4ln3_plus")
    reg_keys = ("core_inside", "core_shell", "outside")
    ch_rep = {k: np.empty(B, dtype=np.float64) for k in ch_keys}
    reg_rep = {k: np.empty(B, dtype=np.float64) for k in reg_keys}

    for b in range(B):
        res = evaluate_y_disk_probe(
            quarks,
            ensemble.x_J[b],
            ensemble.curves[b],
            ensemble.xi[b],
            x0=np.asarray(x0, dtype=np.float64),
            ell=ell,
            strict_core_shell_zero=strict_core_shell_zero,
            method=method,
            n_phi=n_phi,
        )
        rep_means[b] = float(np.mean(res.s_int))
        for k in ch_keys:
            ch_rep[k][b] = res.channel_counts.get(k, 0) / N_rep
        for k in reg_keys:
            reg_rep[k][b] = res.regime_counts.get(k, 0) / N_rep

    mean, stderr = _rqmc_mean_stderr(rep_means)
    ch_probs = {}
    ch_errs = {}
    for k in ch_keys:
        m_k, e_k = _rqmc_mean_stderr(ch_rep[k])
        ch_probs[k] = m_k
        ch_errs[k] = e_k
    reg_probs = {k: float(np.mean(reg_rep[k])) for k in reg_keys}

    return ProbeEstimate(
        mean=mean,
        stderr=stderr,
        replicate_means=rep_means,
        n_total=ensemble.qmc.n_total,
        channel_probs=ch_probs,
        channel_stderrs=ch_errs,
        regime_probs=reg_probs,
    )


def estimate_qd_disk(
    ensemble: EnsembleQD,
    x0: Sequence[float],
    ell: float,
    weight_per_crossing: float = 2.0 * LN3,
    method: str = "exact_arcs",
    n_phi: int = 360,
) -> ProbeEstimate:
    """Evaluate Model-QD single-string disk probe B_ell(x_0) across all RQMC replicates."""
    B = ensemble.qmc.n_replicates
    rep_means = np.empty(B, dtype=np.float64)
    for b in range(B):
        s_int = evaluate_single_string_disk_probe(
            ensemble.model.p_start,
            ensemble.model.p_end,
            ensemble.curves[b],
            ensemble.xi[b],
            x0=np.asarray(x0, dtype=np.float64),
            ell=ell,
            weight_per_crossing=weight_per_crossing,
            method=method,
            n_phi=n_phi,
        )
        rep_means[b] = float(np.mean(s_int))
    mean, stderr = _rqmc_mean_stderr(rep_means)
    return ProbeEstimate(
        mean=mean,
        stderr=stderr,
        replicate_means=rep_means,
        n_total=ensemble.qmc.n_total,
    )


def estimate_delta_disk(
    ensemble: EnsembleDelta,
    x0: Sequence[float],
    ell: float,
    color_convention: str = "fundamental",
    method: str = "exact_arcs",
    n_phi: int = 360,
) -> ProbeEstimate:
    """Evaluate Model-Delta 3-edge disk probe B_ell(x_0) across all RQMC replicates."""
    B = ensemble.qmc.n_replicates
    quarks = ensemble.model.geom.quarks
    rep_means = np.empty(B, dtype=np.float64)
    for b in range(B):
        s_int = evaluate_delta_disk_probe(
            quarks,
            ensemble.curves[b],
            ensemble.xi[b],
            x0=np.asarray(x0, dtype=np.float64),
            ell=ell,
            color_convention=color_convention,
            method=method,
            n_phi=n_phi,
        )
        rep_means[b] = float(np.mean(s_int))
    mean, stderr = _rqmc_mean_stderr(rep_means)
    return ProbeEstimate(
        mean=mean,
        stderr=stderr,
        replicate_means=rep_means,
        n_total=ensemble.qmc.n_total,
    )


def estimate_y_thin_slab(
    ensemble: EnsembleY,
    x_slice: float,
    y_centers: Sequence[float],
    half_width_y: float,
    arm_idx: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate thin-slab transverse scan across arm `arm_idx`, returning (means, stderrs)."""
    B = ensemble.qmc.n_replicates
    yc = np.atleast_1d(np.asarray(y_centers, dtype=np.float64))
    rep_vals = np.empty((B, yc.size), dtype=np.float64)
    for b in range(B):
        s_mat = evaluate_thin_slab_probe(
            ensemble.curves[b, :, arm_idx, :, :],
            ensemble.xi[b, :, arm_idx],
            x_slice=x_slice,
            y_centers=yc,
            half_width_y=half_width_y,
        )
        rep_vals[b] = np.mean(s_mat, axis=1)
    means = np.mean(rep_vals, axis=0)
    stderrs = np.std(rep_vals, axis=0, ddof=1) / np.sqrt(B) if B > 1 else np.zeros_like(means)
    return means, stderrs


def estimate_y_rect_strip(
    ensemble: EnsembleY,
    x_center: float,
    y_center: float,
    length_x: float,
    half_width_y: float,
    arm_idx: int = 0,
    n_perim: int = 360,
) -> ProbeEstimate:
    """Evaluate finite 2D rectangular strip probe on arm `arm_idx` across all RQMC replicates."""
    B = ensemble.qmc.n_replicates
    rep_means = np.empty(B, dtype=np.float64)
    for b in range(B):
        s_int = evaluate_rect_strip_probe(
            ensemble.curves[b, :, arm_idx, :, :],
            ensemble.xi[b, :, arm_idx],
            x_center=x_center,
            y_center=y_center,
            length_x=length_x,
            half_width_y=half_width_y,
            n_perim=n_perim,
        )
        rep_means[b] = float(np.mean(s_int))
    mean, stderr = _rqmc_mean_stderr(rep_means)
    return ProbeEstimate(
        mean=mean,
        stderr=stderr,
        replicate_means=rep_means,
        n_total=ensemble.qmc.n_total,
    )
