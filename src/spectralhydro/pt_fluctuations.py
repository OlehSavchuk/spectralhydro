"""Cooper-Frye transverse momentum [p_T] fluctuation observables and rapidity correlators.

Implements linearized relativistic Cooper-Frye hadron freeze-out (including equilibrium Bose/Boltzmann
boosts, radial-flow Doppler blue-shifts, longitudinal rapidity thermal smearing, and Grad/Chapman-Enskog
shear & bulk viscous delta-f corrections) on an isochronous Milne freeze-out surface tau = tau_f.

Provides two cross-validated methods for computing the two-point rapidity covariance
C_{p_T}(y_1, y_2) = <delta [p_T](y_1) delta [p_T](y_2)> / <[p_T]>^2:
  1. Exact 3+1D Milne Bjorken Fourier-Lyapunov k_eta integration (`bjorken_pt_rapidity_correlator`)
  2. Full 3+1D Spatially Inhomogeneous Fireball Adjoint FDT Noise Trajectory Integration
     (`inhomogeneous_pt_covariance_matrix`), requiring only K = N_y backward `jax.vjp` sweeps!
"""

from __future__ import annotations

from functools import partial
import numpy as np
import jax
import jax.numpy as jnp
from scipy.special import roots_laguerre

from spectralhydro.basis import canonical_lorentz_boost, coeffs_to_shear_3x3
from spectralhydro.bjorken_background import BjorkenBackgroundTrajectory
from spectralhydro.bjorken_spectral import (
    compute_bjorken_step_propagators,
    evolve_lyapunov_correlators,
)
from spectralhydro.eos import TransportEOS
from spectralhydro.inhomogeneous import (
    _stiff_relaxation_rates,
    linearized_adjoint_trajectory_batch,
    pointwise_noise_coupling_and_variance,
)

# Precompute 16-point Gauss-Laguerre quadrature nodes & weights for exact u = p_T / T integration
_GL_NODES_NP, _GL_WEIGHTS_NP = roots_laguerre(16)


def cooper_frye_cell_densities(
    eos: TransportEOS,
    phi_prim: jax.Array,
    delta_y: jax.Array,
    mass: float = 0.7073,
    degeneracy: float = 3.0,
    include_viscous_df: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Compute local Cooper-Frye (dN / (tau_f d^2x d_eta dy), dP_T / (tau_f d^2x d_eta dy)) at one cell.

    Integrates over transverse momentum p_T in [0, inf) via 16-point Gauss-Laguerre quadrature
    and azimuthal angle phi_p in [0, 2*pi) via 16-point periodic trapezoidal rule (exponentially
    accurate for smooth trigonometric integrands).

    Args:
        eos: TransportEOS instance.
        phi_prim: 10-component primitive state (eps, u^x, u^y, u^eta, Pi, pi_0..4).
        delta_y: Kinematic minus space-time rapidity (y - eta_s).
        mass: Hadron mass in fm^-1 (default 0.7073 fm^-1 ≈ 139.57 MeV charged/all pions).
        degeneracy: Spin-isospin degeneracy (default 3.0 for pions).
        include_viscous_df: Include Grad shear + Chapman-Enskog bulk viscous delta-f.

    Returns:
        (n_density, pt_density) per unit (tau_f dx dy deta_s dy_p).
    """
    dtype = phi_prim.dtype
    eps = phi_prim[0]
    u_sp = phi_prim[1:4]
    Pi = phi_prim[4]
    pi_c = phi_prim[5:10]

    T = eos.temperature(eps)
    p0 = eos.pressure(eps)
    w0 = eps + p0
    cs2 = eos.cs2(eps)
    gamma = jnp.sqrt(1.0 + jnp.sum(u_sp * u_sp))

    lam_up, _ = canonical_lorentz_boost(u_sp)  # (4, 3)
    pi_lrf = coeffs_to_shear_3x3(pi_c)
    pi_tetrad = lam_up @ pi_lrf @ lam_up.T  # (4, 4)

    # Quadrature grids: u_pt = p_T / T (16,), phi_p (16,)
    u_nodes = jnp.asarray(_GL_NODES_NP, dtype=dtype)
    # roots_laguerre integrates int_0^inf e^{-u} g(u) du; multiply by e^{+u} so we evaluate full f_0
    u_weights = jnp.asarray(_GL_WEIGHTS_NP * np.exp(_GL_NODES_NP), dtype=dtype)
    phi_nodes = jnp.linspace(0.0, 2.0 * jnp.pi, 16, endpoint=False, dtype=dtype)
    dphi_p = 2.0 * jnp.pi / 16.0

    p_T = T * u_nodes[:, None]  # (16, 1)
    m_T = jnp.sqrt(p_T ** 2 + mass ** 2)  # (16, 1)
    ch = jnp.cosh(delta_y)
    sh = jnp.sinh(delta_y)
    cp = jnp.cos(phi_nodes)[None, :]  # (1, 16)
    sp = jnp.sin(phi_nodes)[None, :]  # (1, 16)

    # Particle 4-momentum p^{\hat{a}} and covariant p_{\hat{a}} in Milne orthonormal tetrad
    p_tau = m_T * ch + 0.0 * cp  # (16, 16)
    p_x = p_T * cp
    p_y = p_T * sp
    p_eta = m_T * sh + 0.0 * cp

    E_lrf = gamma * p_tau - u_sp[0] * p_x - u_sp[1] * p_y - u_sp[2] * p_eta
    E_lrf_safe = jnp.maximum(E_lrf, 1e-12)
    f0 = (degeneracy / ((2.0 * jnp.pi) ** 3)) * jnp.exp(-E_lrf_safe / T)

    if include_viscous_df:
        p_cov = jnp.stack([-p_tau, p_x, p_y, p_eta], axis=-1)  # (16, 16, 4)
        pp_pi = jnp.einsum("...a,ab,...b->...", p_cov, pi_tetrad, p_cov)
        df_shear = pp_pi / (2.0 * w0 * (T ** 2))

        beta_Pi = jnp.maximum(eos.zeta(eps) / eos.tau_Pi(eps), (1.0 / 15.0) * w0)
        df_bulk = (Pi / beta_Pi) * ((1.0 / 3.0 - cs2) * (E_lrf_safe / T) - (mass ** 2) / (3.0 * T * E_lrf_safe))
        f_tot = f0 * (1.0 + df_shear + df_bulk)
    else:
        f_tot = f0

    # Isochronous freeze-out flux p^{\hat{\tau}} * p_T dp_T dphi_p, with dp_T = T du
    measure = T * (u_weights[:, None] * dphi_p) * p_tau * p_T  # (16, 16)
    n_dens = jnp.sum(measure * f_tot)
    pt_dens = jnp.sum(measure * p_T * f_tot)
    return n_dens, pt_dens


def bjorken_pt_rapidity_correlator(
    eos: TransportEOS,
    bg: BjorkenBackgroundTrajectory,
    delta_y_grid: jax.Array,
    k_eta_max: float = 16.0,
    n_k_eta: int = 256,
    mass: float = 0.7073,
    include_initial_thermal: bool = False,
    include_viscous_df: bool = True,
) -> tuple[jax.Array, float]:
    """Compute exact transverse-integrated rapidity correlator A_perp <delta[p_T](0) delta[p_T](Delta y)> / <p_T>^2.

    In 3+1D viscous Bjorken flow on transverse area A_perp, transverse integration projects onto
    k_perp = 0, while Cooper-Frye rapidity integration is an exact convolution in (y - eta_s).

    Returns:
        corr_dy: 1D array of normalized correlations A_perp * C_{p_T}(Delta y) / <p_T>^2 (in fm^2).
        mean_pt0: Background mean transverse momentum <p_T>_0 (in fm^-1; multiply by 0.197327 for GeV).
    """
    tau_f = bg.tau[-1]
    eps_f = bg.eps[-1]
    piL_f = bg.pi_L[-1]
    Pi_f = bg.Pi[-1]
    p_f = eos.pressure(eps_f)
    WL_f = eps_f + p_f + Pi_f + piL_f

    phi_bg_f = jnp.array(
        [eps_f, 0.0, 0.0, 0.0, Pi_f, jnp.sqrt(1.5) * piL_f, 0.0, 0.0, 0.0, 0.0],
        dtype=bg.tau.dtype,
    )

    # Evaluate Cooper-Frye densities & exact Fréchet gradients wrt primitive Phi on a fine Delta_y grid
    dy_quad = jnp.linspace(-6.0, 6.0, 241, dtype=bg.tau.dtype)
    h_dy = dy_quad[1] - dy_quad[0]

    val_and_jac = jax.vmap(
        lambda dy: (
            cooper_frye_cell_densities(eos, phi_bg_f, dy, mass=mass, include_viscous_df=include_viscous_df),
            jax.jacfwd(
                lambda p: cooper_frye_cell_densities(
                    eos, p, dy, mass=mass, include_viscous_df=include_viscous_df
                )
            )(phi_bg_f),
        )
    )
    (n_vals, pt_vals), (dn_dphi, dpt_dphi) = val_and_jac(dy_quad)

    Nbar = tau_f * h_dy * jnp.sum(n_vals)  # dN / (d^2x_perp dy)
    PTbar = tau_f * h_dy * jnp.sum(pt_vals)  # dP_T / (d^2x_perp dy)
    mean_pt0 = PTbar / Nbar

    # Relative fluctuation kernel w_prim(Delta y) such that delta[p_T]/<p_T> = int d_eta w_prim(y - eta) . dPhi_prim
    w_prim_dy = tau_f * (dpt_dphi / PTbar - dn_dphi / Nbar)  # (241, 10)

    # Map primitive kernel -> Even-parity momentum-density basis [delta_eps(0), g_par(1), g_eta(2), delta_Pi(3), pi_L(4), pi_+(5), pi_par_eta(6)]
    # At k_perp = 0: g_eta = W_L * delta_u^eta (prim index 3), delta_Pi = prim 4, pi_L = prim 5
    z_col = jnp.zeros_like(w_prim_dy[:, 0])
    w_even_dy = jnp.stack(
        [
            w_prim_dy[:, 0],
            z_col,
            w_prim_dy[:, 3] / WL_f,
            w_prim_dy[:, 4],
            w_prim_dy[:, 5],
            w_prim_dy[:, 6],
            w_prim_dy[:, 7],
        ],
        axis=-1,
    )  # (241, 7)

    # Fourier transform kernel w_hat(k_eta) = int d(Delta y) e^{-i k_eta Delta y} w_even(Delta y)
    k_eta_grid = jnp.linspace(0.0, k_eta_max, n_k_eta, dtype=bg.tau.dtype)
    dk_eta = k_eta_grid[1] - k_eta_grid[0]
    phase = jnp.exp(-1j * dy_quad[:, None] * k_eta_grid[None, :])  # (241, N_keta)
    w_hat = h_dy * jnp.einsum("dc,dk->kc", w_even_dy.astype(jnp.complex128), phase)  # (N_keta, 7)

    # Solve exact Milne 7x7 Lyapunov evolution at k_perp = 0 across k_eta_grid
    Pe, Po, dQe, dQo = compute_bjorken_step_propagators(
        eos, bg, jnp.array([0.0], dtype=bg.tau.dtype), k_eta_grid
    )
    if include_initial_thermal:
        from spectralhydro.bjorken_spectral import equilibrium_thermal_covariance

        Se0, So0 = equilibrium_thermal_covariance(eos, bg.tau[0], bg.eps[0])
    else:
        Se0, So0 = None, None

    Se_traj, _ = evolve_lyapunov_correlators(Pe, Po, dQe, dQo, Sigma0_even=Se0, Sigma0_odd=So0)
    Se_final = Se_traj[-1, 0]  # (N_keta, 7, 7)

    # By Convolution Theorem: d[p_T]_hat(k) = sum_a w_hat_a(k) dPhi_hat_a(k),
    # so Power(k) = <|d[p_T]_hat(k)|^2> = sum_{a,b} w_hat_a(k) Sigma_{ab}(k) w_hat_b^*(k) >= 0
    power_k = jnp.real(jnp.einsum("ka,kab,kb->k", w_hat, Se_final, jnp.conj(w_hat)))

    # Inverse cosine transform over k_eta >= 0: int_{-inf}^{inf} dk/(2pi) e^{i k dy} P(k) = (1/pi) int_0^inf dk cos(k dy) P(k)
    trap_w = jnp.ones_like(k_eta_grid).at[0].set(0.5).at[-1].set(0.5)
    cos_mat = jnp.cos(k_eta_grid[:, None] * delta_y_grid[None, :])
    corr_dy = (dk_eta / jnp.pi) * jnp.einsum("k,k,kd->d", trap_w, power_k, cos_mat)
    return corr_dy, float(mean_pt0)


def build_3d_pt_fluctuation_weights(
    eos: TransportEOS,
    phi_freezeout_3d: jax.Array,
    tau_f: float,
    y_bins: jax.Array,
    box_lengths: tuple[float, float, float],
    mass: float = 0.7073,
    T_freezeout_cut: float = 0.0,
    T_cut_width: float = 0.04,
    include_velocity_weights: bool = True,
    include_viscous_df: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Build K = len(y_bins) linearized 3D observable weight fields w_a(x, y, eta_s) for delta[p_T](y_a)/<p_T>(y_a).

    Args:
        eos: TransportEOS instance.
        phi_freezeout_3d: 3D background state at tau_f, shape (Nx, Ny, Neta, 10).
        tau_f: Freeze-out proper time in fm.
        y_bins: 1D array of target hadron momentum rapidities y_a, shape (K,).
        box_lengths: (Lx, Ly, Leta).
        mass: Hadron mass in fm^-1.
        T_freezeout_cut: Optional smooth temperature threshold excluding cold halo cells.
        T_cut_width: Width of smooth temperature threshold in fm^-1.
        include_velocity_weights: If False, zeroes out d/d(u^x, u^y, u^eta) weights to isolate
            pure thermodynamic delta_eps + viscous delta-f contributions vs radial-flow Doppler shift.
        include_viscous_df: Include shear and bulk delta-f in Cooper-Frye integral.

    Returns:
        weights_batch: shape (K, Nx, Ny, Neta, 10) discrete linear functional weights.
        mean_pt_y: shape (K,) background mean <p_T>(y_a) in fm^-1.
        dN_dy: shape (K,) background multiplicity density dN/dy(y_a).
    """
    nx, ny, neta = phi_freezeout_3d.shape[:3]
    lx, ly, leta = box_lengths
    dV = (lx / nx) * (ly / ny) * (leta / neta)
    eta_grid = jnp.linspace(-0.5 * leta, 0.5 * leta, neta, endpoint=False, dtype=phi_freezeout_3d.dtype)

    T_field = eos.temperature(phi_freezeout_3d[..., 0])
    spatial_mask = jnp.where(
        T_freezeout_cut > 0.0,
        0.5 * (1.0 + jnp.tanh((T_field - T_freezeout_cut) / T_cut_width)),
        jnp.ones_like(T_field),
    )  # (Nx, Ny, Neta)

    def single_rapidity_weight(y_target):
        delta_y_1d = y_target - eta_grid  # (Neta,)
        delta_y_3d = jnp.broadcast_to(delta_y_1d[None, None, :], (nx, ny, neta))

        phi_flat = phi_freezeout_3d.reshape(-1, 10)
        dy_flat = delta_y_3d.reshape(-1)

        def cell_val_grad(p_cell, dy_cell):
            vals = cooper_frye_cell_densities(
                eos, p_cell, dy_cell, mass=mass, include_viscous_df=include_viscous_df
            )
            jac = jax.jacfwd(
                lambda p: cooper_frye_cell_densities(
                    eos, p, dy_cell, mass=mass, include_viscous_df=include_viscous_df
                )
            )(p_cell)
            return vals, jac

        (n_flat, pt_flat), (dn_flat, dpt_flat) = jax.vmap(cell_val_grad)(phi_flat, dy_flat)
        m_flat = spatial_mask.reshape(-1)

        N_tot = tau_f * dV * jnp.sum(m_flat * n_flat)
        PT_tot = tau_f * dV * jnp.sum(m_flat * pt_flat)
        mean_pt = PT_tot / N_tot

        w_flat = (tau_f * dV * m_flat[:, None]) * (dpt_flat / PT_tot - dn_flat / N_tot)
        w_3d = w_flat.reshape(nx, ny, neta, 10)
        if not include_velocity_weights:
            w_3d = w_3d.at[..., 1:4].set(0.0)
        return w_3d, mean_pt, N_tot

    # Map sequentially over the K ~ 15 rapidity bins (each bin already parallelizes across all
    # 6,400+ 3D cells x 256 momentum quadrature points on GPU, keeping VRAM < 100 MB!)
    return jax.lax.map(single_rapidity_weight, y_bins)


@partial(jax.jit, static_argnames=("use_two_thirds_dealias",))
def inhomogeneous_pt_covariance_matrix(
    eos: TransportEOS,
    bg_traj: jax.Array,
    tau_grid: jax.Array,
    obs_weights_batch: jax.Array,
    box_lengths: tuple[float, float, float],
    T_noise_cut: float = 0.0,
    T_cut_width: float = 0.04,
    use_two_thirds_dealias: bool = True,
    hypervisc_strength: float = 0.0,
) -> jax.Array:
    """Compute exact K x K observable covariance matrix C_{ab} = <O_a O_b> on a 3+1D inhomogeneous fireball.

    Evolves K backward adjoint trajectories g_a(tau) = G^T(tau_f, tau) w_a in a single GPU sweep
    and contracts them against the exact energy-momentum-conserving local FDT thermal noise
    with Ornstein-Uhlenbeck stiff-step damping factor psi(x) = sqrt((1 - e^{-2x})/(2x)).
    """
    grid_shape = obs_weights_batch.shape[1:4]
    nx, ny, neta = grid_shape
    n_pts = nx * ny * neta
    dV = (box_lengths[0] / nx) * (box_lengths[1] / ny) * (box_lengths[2] / neta)

    bg_full = jnp.broadcast_to(bg_traj, (tau_grid.shape[0],) + grid_shape + (10,))
    g_traj = linearized_adjoint_trajectory_batch(
        eos,
        bg_full,
        tau_grid,
        obs_weights_batch,
        box_lengths,
        use_two_thirds_dealias,
        hypervisc_strength=hypervisc_strength,
    )  # (N_tau, K, Nx, Ny, Neta, 10)

    def step_cov_contrib(carry, step_inputs):
        t0, t1, bg_mid, g_next = step_inputs
        dt = t1 - t0

        # Stiff OU variance damping factor psi^2(x) = (1 - exp(-2x)) / (2x)
        D_stiff = _stiff_relaxation_rates(eos, bg_mid, 0.5 * (t0 + t1))  # (Nx, Ny, Neta, 10)
        x = D_stiff * dt
        small = jnp.abs(x) < 1e-4
        x_safe = jnp.where(small, 1.0, x)
        psi_sq = jnp.where(small, 1.0 - x + (2.0 / 3.0) * (x ** 2), (1.0 - jnp.exp(-2.0 * x)) / (2.0 * x_safe))
        psi = jnp.sqrt(jnp.maximum(psi_sq, 0.0))  # (Nx, Ny, Neta, 10)

        bg_flat = bg_mid.reshape(n_pts, 10)
        t_mid = 0.5 * (t0 + t1)
        B_flat, q6_flat = jax.vmap(
            lambda p: pointwise_noise_coupling_and_variance(eos, t_mid, p, T_noise_cut, T_cut_width)
        )(bg_flat)  # B_flat: (n_pts, 10, 6), q6_flat: (n_pts, 6)

        # Effective adjoint sensitivity to each of the 6 independent white-noise channels:
        # h_{k, p, alpha} = sum_c (g_{k, p, c} * psi_{p, c}) * B_{p, c, alpha}
        g_weighted = (g_next * psi[None, ...]).reshape(g_next.shape[0], n_pts, 10)
        h_kpa = jnp.einsum("kpc,pca->kpa", g_weighted, B_flat)  # (K, n_pts, 6)

        step_cov = (dt / dV) * jnp.einsum("kpa,pa,lpa->kl", h_kpa, q6_flat, h_kpa)
        return carry + step_cov, None

    bg_mids = 0.5 * (bg_full[:-1] + bg_full[1:])
    k_obs = obs_weights_batch.shape[0]
    cov_init = jnp.zeros((k_obs, k_obs), dtype=obs_weights_batch.dtype)
    cov_total, _ = jax.lax.scan(
        step_cov_contrib,
        cov_init,
        (tau_grid[:-1], tau_grid[1:], bg_mids, g_traj[1:]),
    )
    return 0.5 * (cov_total + cov_total.T)
