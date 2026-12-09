"""STAR 200 GeV Au+Au Transverse Momentum Fluctuation Comparison Module.

Implements:
  1. Published STAR Collaboration sqrt(s_NN) = 200 GeV Au+Au measurements of
     sqrt(<Delta p_{t,i}, Delta p_{t,j}>) / <<p_t>> across 9 centrality classes (0-5% to 70-80%)
     from Phys. Rev. C 99, 044918 (2019) [arXiv:1901.00837], kinematic cuts |eta| < 0.5
     and 0.20 <= p_T <= 2.0 GeV/c.
  2. Woods-Saxon Optical Glauber 3+1D initial energy-density profiles for Au+Au at 200 GeV.
  3. Acceptance-integrated charged-hadron (pi^+- + K^+- + p/pbar with resonance feeddown)
     Cooper-Frye linearized weight functional for |eta_p| < 0.5, 0.20 <= p_T <= 2.0 GeV/c.
  4. Unified 3+1D Backward Adjoint evaluation decomposing total dynamical p_T fluctuations into:
     (I)  Initial-state Glasma/Glauber color-flux-tube fluctuations propagated by G(tau_f, tau_0)
     (II) In-medium relativistic Israel-Stewart FDT thermal fluctuations (tau_0 -> tau_f).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import jax
import jax.numpy as jnp
from scipy.special import roots_legendre

from spectralhydro.basis import canonical_lorentz_boost, coeffs_to_shear_3x3
from spectralhydro.eos import TransportEOS
from spectralhydro.inhomogeneous import (
    linearized_adjoint_trajectory_batch,
)
from spectralhydro.pt_fluctuations import inhomogeneous_pt_covariance_matrix

HBARC_GEV_FM = 0.19732698

# Published STAR Collaboration Au+Au 200 GeV dataset (Phys. Rev. C 99, 044918 (2019), Figs. 1 & 4)
# Acceptance: |eta| < 0.5, 0.20 <= p_t <= 2.0 GeV/c; 5.0% relative systematic error
# (quadrature sum of 1.3% DCA, 2.7% |eta|, and 4.0% p_{t,min} systematic variations).
STAR_200GEV_AUAU_DATA = {
    "centrality": ["0-5%", "5-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%"],
    "n_part": np.array([350.4, 298.3, 234.0, 163.3, 120.3, 78.5, 49.3, 28.8, 15.7]),
    "b_fm": np.array([2.25, 4.12, 5.75, 7.48, 8.72, 9.93, 11.02, 11.98, 12.88]),
    "rel_dyn_corr_pct": np.array([1.185, 1.294, 1.534, 1.772, 2.130, 2.529, 3.168, 4.064, 5.585]),
    "rel_syst_frac": 0.050,
    "power_law_coeff_pct": 22.32,  # STAR fit: 22.32% / sqrt(N_part)
}

# Precompute Gauss-Legendre nodes for STAR acceptance:
# p_T in [0.20, 2.00] GeV/c -> [1.01355, 10.13546] fm^-1 (20 nodes)
# pseudorapidity eta_p in [-0.5, +0.5] (8 nodes)
_PT_MIN_FM = 0.20 / HBARC_GEV_FM
_PT_MAX_FM = 2.00 / HBARC_GEV_FM
_GL_PT_X, _GL_PT_W = roots_legendre(20)
_PT_NODES_NP = 0.5 * (_PT_MAX_FM - _PT_MIN_FM) * _GL_PT_X + 0.5 * (_PT_MAX_FM + _PT_MIN_FM)
_PT_WEIGHTS_NP = 0.5 * (_PT_MAX_FM - _PT_MIN_FM) * _GL_PT_W

_GL_ETA_X, _GL_ETA_W = roots_legendre(8)
_ETAP_NODES_NP = 0.5 * _GL_ETA_X  # [-0.5, 0.5]
_ETAP_WEIGHTS_NP = 0.5 * _GL_ETA_W

# Charged hadron species (pi^+-, K^+-, p+pbar) with effective resonance-feeddown weights
# matching RHIC 200 GeV Au+Au dN_ch/deta ≈ 680 in 0-5% central collisions at T_FO ≈ 155 MeV
_SPECIES_MASS_FM = (0.13957 / HBARC_GEV_FM, 0.49368 / HBARC_GEV_FM, 0.93827 / HBARC_GEV_FM)
_SPECIES_G_EFF = (7.6, 2.6, 4.0)  # charged states + strong resonance decay feeddown


@dataclass(frozen=True)
class GlauberInitialState:
    """3+1D Optical Glauber initial condition for Au+Au at sqrt(s_NN) = 200 GeV."""

    phi_init: jax.Array
    n_part_density_2d: jax.Array
    n_part_total: float
    b_fm: float


def optical_glauber_auau_3d(
    b_fm: float,
    grid_shape: tuple[int, int, int],
    box_lengths: tuple[float, float, float],
    kappa_eps: float = 13.8,
    alpha_hard: float = 0.14,
    eta_flat: float = 1.3,
    sigma_eta: float = 1.4,
    eps_floor: float = 0.08,
    dtype=jnp.float32,
) -> GlauberInitialState:
    """Construct 3+1D Au+Au 200 GeV Optical Glauber initial profile at tau_0 = 0.6 fm/c.

    Uses Woods-Saxon Au parameters (A = 197, R = 6.38 fm, a = 0.535 fm) and inelastic
    nucleon-nucleon cross section sigma_NN(200 GeV) = 42 mb = 4.20 fm^2.
    """
    A_au = 197.0
    R_au = 6.38
    a_au = 0.535
    sigma_nn = 4.20  # fm^2 (42 mb at 200 GeV)

    nx, ny, neta = grid_shape
    lx, ly, leta = box_lengths
    dx, dy = lx / nx, ly / ny

    x = np.linspace(-0.5 * lx, 0.5 * lx, nx, endpoint=False)
    y = np.linspace(-0.5 * ly, 0.5 * ly, ny, endpoint=False)
    eta = np.linspace(-0.5 * leta, 0.5 * leta, neta, endpoint=False)
    X2, Y2 = np.meshgrid(x, y, indexing="ij")

    # Normalize Woods-Saxon nuclear density rho_0 on fine spherical quadrature
    r_fine = np.linspace(0.0, 18.0, 2000)
    ws_fine = 1.0 / (1.0 + np.exp((r_fine - R_au) / a_au))
    rho_0 = A_au / (4.0 * np.pi * np.trapezoid(r_fine ** 2 * ws_fine, r_fine))

    z_quad = np.linspace(-16.0, 16.0, 256)

    def thickness_2d(xp, yp):
        r3 = np.sqrt(xp[:, :, None] ** 2 + yp[:, :, None] ** 2 + z_quad[None, None, :] ** 2)
        rho3 = rho_0 / (1.0 + np.exp((r3 - R_au) / a_au))
        return np.trapezoid(rho3, z_quad, axis=-1)

    T_plus = thickness_2d(X2 - 0.5 * b_fm, Y2)
    T_minus = thickness_2d(X2 + 0.5 * b_fm, Y2)

    n_part_2d = T_plus * (1.0 - (1.0 - sigma_nn * T_minus / A_au) ** A_au) + T_minus * (
        1.0 - (1.0 - sigma_nn * T_plus / A_au) ** A_au
    )
    n_coll_2d = sigma_nn * T_plus * T_minus
    n_part_tot = float(np.sum(n_part_2d) * dx * dy)

    wounded_mix_2d = (1.0 - alpha_hard) * (0.5 * n_part_2d) + alpha_hard * n_coll_2d
    # Standard nucleon Gaussian smearing (sigma_N = 0.55 fm) ensures spectral smoothness on grid
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    wounded_mix_2d = np.real(
        np.fft.ifft2(np.fft.fft2(wounded_mix_2d) * np.exp(-0.5 * (0.55 ** 2) * (KX ** 2 + KY ** 2)))
    )
    wounded_mix_2d = np.maximum(wounded_mix_2d, 0.0)
    eta_profile = np.exp(-0.5 * (np.maximum(np.abs(eta) - eta_flat, 0.0) / sigma_eta) ** 2)

    eps_3d = eps_floor + kappa_eps * wounded_mix_2d[:, :, None] * eta_profile[None, None, :]
    z3 = np.zeros_like(eps_3d)
    phi_np = np.stack([eps_3d, z3, z3, z3, z3, z3, z3, z3, z3, z3], axis=-1)

    return GlauberInitialState(
        phi_init=jnp.asarray(phi_np, dtype=dtype),
        n_part_density_2d=jnp.asarray(n_part_2d, dtype=dtype),
        n_part_total=n_part_tot,
        b_fm=b_fm,
    )


def star_acceptance_cell_densities(
    eos: TransportEOS,
    phi_prim: jax.Array,
    eta_s_cell: jax.Array,
    include_viscous_df: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Compute STAR-acceptance charged-hadron (dN_ch, dP_T) per (tau_f d^2x d_eta_s) at one cell.

    Integrates over exact STAR TPC acceptance:
      - 0.20 GeV/c <= p_T <= 2.00 GeV/c
      - |eta_p| < 0.5 (converting pseudorapidity eta_p -> kinematic rapidity y_p(eta_p, p_T, m))
      - Summed over charged pi^+-, K^+-, p/pbar.
    """
    dtype = phi_prim.dtype
    eps = eos.regularize_eps(phi_prim[0])
    u_sp = phi_prim[1:4]
    Pi = phi_prim[4]
    pi_c = phi_prim[5:10]

    T = eos.temperature(eps)
    p0 = eos.pressure(eps)
    w0 = eps + p0
    cs2 = eos.cs2(eps)
    gamma = jnp.sqrt(1.0 + jnp.sum(u_sp * u_sp))

    lam_up, _ = canonical_lorentz_boost(u_sp)
    pi_lrf = coeffs_to_shear_3x3(pi_c)
    pi_tetrad = lam_up @ pi_lrf @ lam_up.T  # (4, 4)

    pt_nodes = jnp.asarray(_PT_NODES_NP, dtype=dtype)[:, None, None]  # (20, 1, 1)
    pt_w = jnp.asarray(_PT_WEIGHTS_NP, dtype=dtype)[:, None, None]
    etap_nodes = jnp.asarray(_ETAP_NODES_NP, dtype=dtype)[None, :, None]  # (1, 8, 1)
    etap_w = jnp.asarray(_ETAP_WEIGHTS_NP, dtype=dtype)[None, :, None]
    phi_nodes = jnp.linspace(0.0, 2.0 * jnp.pi, 12, endpoint=False, dtype=dtype)[None, None, :]  # (1, 1, 12)
    dphi = 2.0 * jnp.pi / 12.0

    cp = jnp.cos(phi_nodes)
    sp = jnp.sin(phi_nodes)
    pz_lab = pt_nodes * jnp.sinh(etap_nodes)  # p_z = p_T sinh(eta_p)
    p_mag = pt_nodes * jnp.cosh(etap_nodes)

    beta_Pi = jnp.maximum(eos.zeta(eps) / eos.tau_Pi(eps), (1.0 / 15.0) * w0)
    n_acc = jnp.asarray(0.0, dtype=dtype)
    pt_acc = jnp.asarray(0.0, dtype=dtype)

    for m_fm, g_eff in zip(_SPECIES_MASS_FM, _SPECIES_G_EFF):
        m_T = jnp.sqrt(pt_nodes ** 2 + m_fm ** 2)
        E_lab = jnp.sqrt(p_mag ** 2 + m_fm ** 2)
        # Kinematic rapidity y_p and Jacobian dy_p / deta_p = |p| / E_lab = p_T cosh(eta_p) / E_lab
        y_p = jnp.arctanh(jnp.clip(pz_lab / E_lab, -0.999999, 0.999999))
        jac_y_etap = p_mag / E_lab

        dy = y_p - eta_s_cell
        p_tau = m_T * jnp.cosh(dy) + 0.0 * cp  # (20, 8, 12)
        p_x = pt_nodes * cp + 0.0 * etap_nodes
        p_y = pt_nodes * sp + 0.0 * etap_nodes
        p_eta = m_T * jnp.sinh(dy) + 0.0 * cp

        E_lrf = jnp.maximum(gamma * p_tau - u_sp[0] * p_x - u_sp[1] * p_y - u_sp[2] * p_eta, 1e-12)
        f0 = (g_eff / ((2.0 * jnp.pi) ** 3)) * jnp.exp(-E_lrf / T)

        if include_viscous_df:
            p_cov = jnp.stack([-p_tau, p_x, p_y, p_eta], axis=-1)
            pp_pi = jnp.einsum("...a,ab,...b->...", p_cov, pi_tetrad, p_cov)
            df_shear = pp_pi / (2.0 * w0 * (T ** 2))
            df_bulk = (Pi / beta_Pi) * (
                (1.0 / 3.0 - cs2) * (E_lrf / T) - (m_fm ** 2) / (3.0 * T * E_lrf)
            )
            # Standard viscous regulator keeping 1 + df >= 0 in peripheral tails
            f_tot = f0 * jnp.maximum(1.0 + jnp.clip(df_shear + df_bulk, -0.9, 1.5), 0.0)
        else:
            f_tot = f0

        measure = pt_w * etap_w * dphi * jac_y_etap * p_tau * pt_nodes
        n_acc = n_acc + jnp.sum(measure * f_tot)
        pt_acc = pt_acc + jnp.sum(measure * pt_nodes * f_tot)

    return n_acc, pt_acc


@jax.jit
def _eval_star_weights_chunked(
    eos: TransportEOS,
    p_fl: jax.Array,
    e_fl: jax.Array,
    m_fl: jax.Array,
    tau_f: jax.Array,
    dV: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Chunked GPU Cooper-Frye weight evaluation (< 500 MB VRAM, compiled once across centralities)."""

    def single_cell(args):
        pc, ec = args
        vals = star_acceptance_cell_densities(eos, pc, ec, include_viscous_df=True)
        jac = jax.jacfwd(
            lambda p: star_acceptance_cell_densities(eos, p, ec, include_viscous_df=True)
        )(pc)
        return vals, jac

    (n_fl, pt_fl), (dn_fl, dpt_fl) = jax.lax.map(single_cell, (p_fl, e_fl), batch_size=512)
    N_acc = tau_f * dV * jnp.sum(m_fl * n_fl)
    PT_acc = tau_f * dV * jnp.sum(m_fl * pt_fl)
    w_fl = (tau_f * dV * m_fl[:, None]) * (dpt_fl / PT_acc - dn_fl / N_acc)
    return w_fl, PT_acc / N_acc, N_acc


def compute_star_centrality_point(
    eos: TransportEOS,
    bg_traj: jax.Array,
    tau_grid: jax.Array,
    glauber_init: GlauberInitialState,
    box_lengths: tuple[float, float, float],
    T_freezeout_cut: float = 0.62,
    flux_tube_kappa: float = 0.72,
    flux_tube_sigma_perp_fm: float = 0.50,
    hypervisc_strength: float = 0.08,
) -> dict[str, float]:
    """Compute STAR |eta|<0.5, 0.2<=p_T<=2.0 GeV/c dynamical p_T correlation via 1 backward 3+1D adjoint.

    Simultaneously evaluates from the single backward adjoint trajectory g_STAR(tau, x):
      - sigma_hydro_pct: In-medium Israel-Stewart FDT thermal noise contribution (tau_0 -> tau_f)
      - sigma_init_pct:  Initial-state participant/flux-tube energy fluctuations at tau_0 propagated to tau_f
      - sigma_total_pct: Combined sqrt(sigma_init^2 + sigma_hydro^2) compared directly to STAR data!
    """
    phi_f = bg_traj[-1]
    nx, ny, neta = phi_f.shape[:3]
    lx, ly, leta = box_lengths
    dx, dy, deta = lx / nx, ly / ny, leta / neta
    dV = jnp.asarray(dx * dy * deta, dtype=phi_f.dtype)
    tau_f = jnp.asarray(tau_grid[-1], dtype=phi_f.dtype)

    eta_1d = jnp.linspace(-0.5 * leta, 0.5 * leta, neta, endpoint=False, dtype=phi_f.dtype)
    eta_3d = jnp.broadcast_to(eta_1d[None, None, :], (nx, ny, neta))

    T_f = eos.temperature(phi_f[..., 0])
    spatial_mask = 0.5 * (1.0 + jnp.tanh((T_f - T_freezeout_cut) / 0.04))

    w_fl, mean_pt_fm, N_ch_acc = _eval_star_weights_chunked(
        eos, phi_f.reshape(-1, 10), eta_3d.reshape(-1), spatial_mask.reshape(-1), tau_f, dV
    )
    w_star = w_fl.reshape(nx, ny, neta, 10)

    # (II) In-medium hydrodynamic FDT thermal noise variance integral (tau_0 -> tau_f)
    cov_1x1 = inhomogeneous_pt_covariance_matrix(
        eos,
        bg_traj,
        tau_grid,
        w_star[None, ...],
        box_lengths,
        T_noise_cut=T_freezeout_cut,
        use_two_thirds_dealias=False,
        hypervisc_strength=hypervisc_strength,
    )
    var_hydro = float(cov_1x1[0, 0])

    # Single (K = 1!) backward 3+1D GPU adjoint sensitivity at tau_0: g_STAR(tau_0)
    g_traj = linearized_adjoint_trajectory_batch(
        eos,
        bg_traj,
        tau_grid,
        w_star[None, ...],
        box_lengths,
        use_two_thirds_dealias=False,
        hypervisc_strength=hypervisc_strength,
    )

    # (I) Initial-state longitudinal color-flux-tube fluctuations at tau_0 propagated via g_STAR(tau_0)!
    # Longitudinally boost-invariant Glasma flux tubes (Gavin-Moschelli PRC 85, 014905):
    # Cov[delta_eps(x_1, eta_1), delta_eps(x_2, eta_2)] = kappa_flux^2 * eps_0^2 / n_part_2d * G_{sigma_perp}(x_1 - x_2)
    # Integrated over eta_s first: g_bar_eps(x_perp) = sum_{eta_s} g_{STAR, eps}(tau_0, x_perp, eta_s) * f_eta(eta_s)
    g0_eps = g_traj[0, 0, ..., 0]  # (Nx, Ny, Neta)
    eps_init_3d = glauber_init.phi_init[..., 0]
    eps_bg_floor = jnp.min(eps_init_3d)
    # Subtract uniform regulator floor so vacuum halo carries zero flux-tube variance
    eps_excess_3d = jnp.maximum(eps_init_3d - 1.05 * eps_bg_floor, 0.0)
    # Integrate flux-tube sensitivity along eta_s (flux tubes are correlated across central rapidity!)
    S_2d = jnp.sum(g0_eps * eps_excess_3d, axis=-1)  # (Nx, Ny)

    # Convolve with Gaussian transverse correlation kernel of radius sigma_perp via 2D FFT
    kx = 2.0 * jnp.pi * jnp.fft.fftfreq(nx, d=dx)
    ky = 2.0 * jnp.pi * jnp.fft.fftfreq(ny, d=dy)
    KX, KY = jnp.meshgrid(kx, ky, indexing="ij")
    gauss_k = jnp.exp(-0.25 * (flux_tube_sigma_perp_fm ** 2) * (KX ** 2 + KY ** 2))
    # Normalized spatial white-noise limit: int d^2x' G_{sigma}(x - x') = 1 -> per cell weight 1 / (dx*dy)
    S_smoothed = jnp.real(jnp.fft.ifft2(jnp.fft.fft2(S_2d) * gauss_k))

    n_part_safe = jnp.maximum(glauber_init.n_part_density_2d, 0.05)
    active_2d = (glauber_init.n_part_density_2d > 0.05).astype(phi_f.dtype)
    var_init = float(
        (flux_tube_kappa ** 2 / (dx * dy)) * jnp.sum(active_2d * (S_smoothed ** 2) / n_part_safe)
    )

    sigma_hydro_pct = 100.0 * np.sqrt(max(var_hydro, 0.0))
    sigma_init_pct = 100.0 * np.sqrt(max(var_init, 0.0))
    sigma_tot_pct = 100.0 * np.sqrt(max(var_hydro + var_init, 0.0))

    return {
        "n_part_glauber": glauber_init.n_part_total,
        "dN_ch_deta": float(N_ch_acc),  # since |eta_p| < 0.5 has width Delta_eta = 1.0!
        "mean_pt_mev": float(mean_pt_fm) * HBARC_GEV_FM * 1e3,
        "sigma_hydro_pct": sigma_hydro_pct,
        "sigma_init_pct": sigma_init_pct,
        "sigma_total_pct": sigma_tot_pct,
        "hydro_variance_fraction": var_hydro / max(var_hydro + var_init, 1e-18),
    }
