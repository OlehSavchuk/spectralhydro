"""Two-Particle (Delta eta, Delta phi) Soft Ridge Correlations, QCD Crossover EoS, and Linear Responses.

Implements:
  1. Single-pass memory-lean GPU backward-adjoint + FDT thermal noise covariance solver
     (`adjoint_fdt_covariance_and_g0`), reducing VRAM by O(N_tau) (~70x) and runtime by 2x
     while simultaneously returning in-medium thermal covariance and initial-state sensitivity g(tau_0).
  2. Charged-hadron (pi^+-, K^+-, p/pbar) azimuthal-harmonic Cooper-Frye linear weights for arbitrary
     transverse-momentum windows [p_{T,min}, p_{T,max}] (e.g., Soft Ridge 0.15-0.50 GeV/c vs
     Harder Bulk Ridge 0.50-2.00 GeV/c) and full 2D (Delta eta, Delta phi) Ridge surface reconstruction
     decomposed into Initial Longitudinal Flux Tubes vs In-Medium QGP Thermal FDT Noise.
  3. Equation of State (EoS) thermodynamics and Hydrodynamic Linear Response diagnostics:
     - c_s^2(T), p(T)/eps(T), and trace anomaly (eps - 3p)/T^4 across Conformal, Lattice QCD Crossover,
       and Softened Critical-like EoS models.
     - 3D real-space retarded Green's function acoustic/shear wave shells G_{eps,eps}(Delta x, 0, Delta eta_s).
     - 3+1D initial-state Fréchet response kernels g_{[p_T], eps}(tau_0, x, y, eta_s) and
       g_{v_2, eps}(tau_0, x, y, eta_s), plus macroscopic linear response coefficients
       kappa_{p_T} = (delta[p_T]/<p_T>) / (delta E_0 / E_0) and kappa_2 = v_2 / varepsilon_2.
"""

from __future__ import annotations

from functools import partial
import numpy as np
import jax
import jax.numpy as jnp
from scipy.special import roots_legendre

from spectralhydro.basis import canonical_lorentz_boost, coeffs_to_shear_3x3
from spectralhydro.bjorken_background import solve_bjorken_background
from spectralhydro.bjorken_spectral import (
    compute_bjorken_step_propagators,
    greens_function_between,
    reconstruct_3d_real_space_from_table,
)
from spectralhydro.eos import TransportEOS
from spectralhydro.inhomogeneous import (
    _etd_phi_functions,
    _stiff_relaxation_rates,
    make_spectral_wavenumbers_and_filter,
    nonlinear_milne_rhs,
    pointwise_noise_coupling_and_variance,
    spectral_filter_field,
)
from spectralhydro.star_auau import (
    HBARC_GEV_FM,
    GlauberInitialState,
    _SPECIES_G_EFF,
    _SPECIES_MASS_FM,
)

_GL_PT16_X, _GL_PT16_W = roots_legendre(16)


@partial(jax.jit, static_argnames=("use_two_thirds_dealias",))
def adjoint_fdt_covariance_and_g0(
    eos: TransportEOS,
    bg_traj: jax.Array,
    tau_grid: jax.Array,
    obs_weights_batch: jax.Array,
    box_lengths: tuple[float, float, float],
    T_noise_cut: float = 0.0,
    T_cut_width: float = 0.04,
    use_two_thirds_dealias: bool = False,
    hypervisc_strength: float = 0.08,
) -> tuple[jax.Array, jax.Array]:
    """Single-pass backward 3+1D adjoint sweep returning (cov_hydro, g_tau0) in O(1) time-step VRAM.

    Integrates K observable adjoints backward from tau_f -> tau_0 while accumulating the exact
    energy-momentum-conserving FDT thermal noise covariance on the fly, avoiding allocation of the
    full (N_tau, K, Nx, Ny, Neta, 10) trajectory tensor.
    """
    k_obs = obs_weights_batch.shape[0]
    grid_shape = obs_weights_batch.shape[1:4]
    nx, ny, neta = grid_shape
    n_pts = nx * ny * neta
    dV = (box_lengths[0] / nx) * (box_lengths[1] / ny) * (box_lengths[2] / neta)

    kx, ky, keta, mask = make_spectral_wavenumbers_and_filter(
        grid_shape,
        box_lengths,
        use_two_thirds_dealias,
        hypervisc_strength=hypervisc_strength,
        dtype=obs_weights_batch.dtype,
    )
    bg_full = jnp.broadcast_to(bg_traj, (tau_grid.shape[0],) + grid_shape + (10,))

    def single_etd_step(dphi_single, t0, t1, bg0, bg1):
        dt = t1 - t0
        D0 = _stiff_relaxation_rates(eos, bg0, t0)
        E, phi1, phi2 = _etd_phi_functions(D0 * dt)

        _, j0 = jax.jvp(
            lambda p: nonlinear_milne_rhs(eos, p, t0, kx, ky, keta, mask), (bg0,), (dphi_single,)
        )
        N0 = j0 + D0 * dphi_single
        dphi_star = spectral_filter_field(E * dphi_single + dt * phi1 * N0, mask)

        _, j1 = jax.jvp(
            lambda p: nonlinear_milne_rhs(eos, p, t1, kx, ky, keta, mask), (bg1,), (dphi_star,)
        )
        N1 = j1 + D0 * dphi_star
        return spectral_filter_field(dphi_star + dt * phi2 * (N1 - N0), mask)

    zero_single = jnp.zeros(grid_shape + (10,), dtype=obs_weights_batch.dtype)
    vm_filter = jax.vmap(lambda f: spectral_filter_field(f, mask))
    g_terminal = vm_filter(obs_weights_batch)
    cov_init = jnp.zeros((k_obs, k_obs), dtype=obs_weights_batch.dtype)

    def backward_step(carry, rev_step_data):
        g_next_batch, cov_acc = carry
        t0, t1, bg0, bg1 = rev_step_data
        dt = t1 - t0
        t_mid = 0.5 * (t0 + t1)
        bg_mid = 0.5 * (bg0 + bg1)

        # 1. Accumulate FDT thermal noise step covariance using g_{n+1} = g_next_batch
        D_stiff = _stiff_relaxation_rates(eos, bg_mid, t_mid)
        x = D_stiff * dt
        small = jnp.abs(x) < 1e-4
        x_safe = jnp.where(small, 1.0, x)
        psi_sq = jnp.where(
            small,
            1.0 - x + (2.0 / 3.0) * (x ** 2),
            (1.0 - jnp.exp(-2.0 * x)) / (2.0 * x_safe),
        )
        psi = jnp.sqrt(jnp.maximum(psi_sq, 0.0))

        bg_flat = bg_mid.reshape(n_pts, 10)
        B_flat, q6_flat = jax.vmap(
            lambda p: pointwise_noise_coupling_and_variance(eos, t_mid, p, T_noise_cut, T_cut_width)
        )(bg_flat)

        g_weighted = (g_next_batch * psi[None, ...]).reshape(k_obs, n_pts, 10)
        h_kpa = jnp.einsum("kpc,pca->kpa", g_weighted, B_flat)
        step_cov = (dt / dV) * jnp.einsum("kpa,pa,lpa->kl", h_kpa, q6_flat, h_kpa)

        # 2. Propagate adjoint one step backward: g_n = (dPhi_{n+1}/dPhi_n)^T g_{n+1}
        _, vjp_step = jax.vjp(lambda dp: single_etd_step(dp, t0, t1, bg0, bg1), zero_single)
        g_prev_batch = jax.vmap(lambda w: vjp_step(w)[0])(g_next_batch)
        return (g_prev_batch, cov_acc + step_cov), None

    rev_inputs = (
        tau_grid[:-1][::-1],
        tau_grid[1:][::-1],
        bg_full[:-1][::-1],
        bg_full[1:][::-1],
    )
    (g_raw0, cov_total), _ = jax.lax.scan(backward_step, (g_terminal, cov_init), rev_inputs)
    g_0 = vm_filter(g_raw0)
    return 0.5 * (cov_total + cov_total.T), g_0


def compute_initial_flux_tube_covariance(
    g0_batch: jax.Array,
    glauber_init: GlauberInitialState,
    box_lengths: tuple[float, float, float],
    flux_tube_kappa: float = 0.72,
    flux_tube_sigma_perp_fm: float = 0.50,
    flux_tube_xi_eta: float = 5.0,
) -> jax.Array:
    """Compute K x K initial Glasma/Glauber longitudinal color-flux-tube covariance from g(tau_0).

    Models initial color-flux-tube energy-density fluctuations at tau_0 with transverse Gaussian
    correlation scale sigma_perp and longitudinal rapidity correlation length xi_eta (~beam rapidity):
        Cov[delta_eps(x_1, eta_1), delta_eps(x_2, eta_2)]
            = kappa^2 * eps_ex(1) * eps_ex(2) / n_part(x_perp)
              * G_{sigma_perp}(x_{perp,1} - x_{perp,2}) * exp(-(eta_1 - eta_2)^2 / (2 * xi_eta^2)).
    Reduces identically to `compute_star_centrality_point` in the boost-invariant limit xi_eta -> inf.
    """
    g0_eps = g0_batch[..., 0]  # (K, Nx, Ny, Neta)
    _, nx, ny, neta = g0_eps.shape
    lx, ly, leta = box_lengths
    dx, dy = lx / nx, ly / ny

    eps_init_3d = glauber_init.phi_init[..., 0]
    eps_bg_floor = jnp.min(eps_init_3d)
    eps_excess_3d = jnp.maximum(eps_init_3d - 1.05 * eps_bg_floor, 0.0)

    U_4d = g0_eps * eps_excess_3d[None, ...]  # (K, Nx, Ny, Neta)

    kx = 2.0 * jnp.pi * jnp.fft.fftfreq(nx, d=dx)
    ky = 2.0 * jnp.pi * jnp.fft.fftfreq(ny, d=dy)
    KX, KY = jnp.meshgrid(kx, ky, indexing="ij")
    gauss_k = jnp.exp(-0.25 * (flux_tube_sigma_perp_fm ** 2) * (KX ** 2 + KY ** 2))

    U_smoothed = jnp.real(
        jnp.fft.ifft2(jnp.fft.fft2(U_4d, axes=(1, 2)) * gauss_k[None, :, :, None], axes=(1, 2))
    )  # (K, Nx, Ny, Neta)

    eta_1d = jnp.linspace(-0.5 * leta, 0.5 * leta, neta, endpoint=False, dtype=g0_eps.dtype)
    d_eta = eta_1d[:, None] - eta_1d[None, :]
    K_eta = jnp.exp(-0.5 * (d_eta / flux_tube_xi_eta) ** 2)  # (Neta, Neta)

    n_part_safe = jnp.maximum(glauber_init.n_part_density_2d, 0.05)
    weight_2d = (glauber_init.n_part_density_2d > 0.05).astype(g0_eps.dtype) / n_part_safe

    cov_init = (flux_tube_kappa ** 2 / (dx * dy)) * jnp.einsum(
        "ij,kijm,mn,lijn->kl", weight_2d, U_smoothed, K_eta, U_smoothed
    )
    return 0.5 * (cov_init + cov_init.T)


def angular_harmonic_cell_moments(
    eos: TransportEOS,
    phi_prim: jax.Array,
    eta_s_cell: jax.Array,
    etap_target: jax.Array,
    pt_nodes: jax.Array,
    pt_weights: jax.Array,
    m_max: int = 4,
    include_viscous_df: bool = True,
) -> jax.Array:
    """Compute (1 + 2*m_max) azimuthal Fourier moments of d^2N_ch/(deta_p dphi_p) at one freeze-out cell.

    Returns vector of length (1 + 2*m_max):
        [M_0, C_1, S_1, C_2, S_2, ..., C_{m_max}, S_{m_max}]
    where M_0 = int (dphi_p / 2pi) d^2N/(deta_p dphi_p),
          C_m = int (dphi_p / 2pi) cos(m phi_p) d^2N/(deta_p dphi_p),
          S_m = int (dphi_p / 2pi) sin(m phi_p) d^2N/(deta_p dphi_p),
    integrated over p_T in [p_{T,min}, p_{T,max}] across charged pi^+-, K^+-, p/pbar.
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
    pi_tetrad = lam_up @ pi_lrf @ lam_up.T

    n_phi = 24  # Exact periodic trapezoidal quadrature up to harmonic order > 2*m_max
    pt_col = pt_nodes[:, None]  # (16, 1)
    pt_w_col = pt_weights[:, None]
    phi_row = jnp.linspace(0.0, 2.0 * jnp.pi, n_phi, endpoint=False, dtype=dtype)[None, :]  # (1, 24)

    cp = jnp.cos(phi_row)
    sp = jnp.sin(phi_row)
    pz_lab = pt_col * jnp.sinh(etap_target)
    p_mag = pt_col * jnp.cosh(etap_target)

    beta_Pi = jnp.maximum(eos.zeta(eps) / eos.tau_Pi(eps), (1.0 / 15.0) * w0)
    ang_density_phi = jnp.zeros((n_phi,), dtype=dtype)

    for m_fm, g_eff in zip(_SPECIES_MASS_FM, _SPECIES_G_EFF):
        m_T = jnp.sqrt(pt_col ** 2 + m_fm ** 2)
        E_lab = jnp.sqrt(p_mag ** 2 + m_fm ** 2)
        y_p = jnp.arctanh(jnp.clip(pz_lab / E_lab, -0.999999, 0.999999))
        jac_y_etap = p_mag / E_lab

        dy = y_p - eta_s_cell
        p_tau = m_T * jnp.cosh(dy) + 0.0 * cp  # (16, 24)
        p_x = pt_col * cp
        p_y = pt_col * sp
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
            f_tot = f0 * jnp.maximum(1.0 + jnp.clip(df_shear + df_bulk, -0.9, 1.5), 0.0)
        else:
            f_tot = f0

        measure_pt = pt_w_col * jac_y_etap * p_tau * pt_col  # (16, 24)
        ang_density_phi = ang_density_phi + jnp.sum(measure_pt * f_tot, axis=0)

    # Project angular density d^2N/(deta_p dphi_p) onto [1, cos(phi), sin(phi), ..., cos(M phi), sin(M phi)]
    phi_1d = phi_row[0]
    basis_list = [jnp.ones_like(phi_1d)]
    for m in range(1, m_max + 1):
        basis_list.append(jnp.cos(m * phi_1d))
        basis_list.append(jnp.sin(m * phi_1d))
    basis_mat = jnp.stack(basis_list, axis=0)  # (1 + 2*m_max, n_phi)
    return (1.0 / n_phi) * (basis_mat @ ang_density_phi)


@partial(jax.jit, static_argnames=("m_max", "include_viscous_df"))
def build_3d_ridge_harmonic_weights(
    eos: TransportEOS,
    phi_freezeout_3d: jax.Array,
    tau_f: jax.Array,
    etap_bins: jax.Array,
    pt_nodes: jax.Array,
    pt_weights: jax.Array,
    box_lengths: tuple[float, float, float],
    T_freezeout_cut: float = 0.62,
    m_max: int = 4,
    include_viscous_df: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Build linearized 3D weights for normalized azimuthal harmonic fluctuations across etap_bins.

    At each pseudorapidity bin eta_a and harmonic slot h in [0, 1 + 2*m_max):
      - Slot 0: delta M_0(eta_a) / M_{0,bg}(eta_a)
      - Slot 2m-1, 2m (m >= 1): delta(C_m(eta_a) / M_{0,bg}(eta_a)) and delta(S_m(eta_a) / M_{0,bg}(eta_a))
        including the exact quotient derivative -(C_{m,bg} / M_{0,bg}^2) delta M_0 so background elliptic
        flow does not spuriously leak multiplicity fluctuations into v_2 fluctuations!

    Returns:
        weights_batch: shape (N_eta * (1 + 2*m_max), Nx, Ny, Neta, 10)
        dN_detap_bg: shape (N_eta,) azimuthally integrated dN_ch / deta_p = 2*pi * M_{0,bg}(eta_a)
        v_ harmonics_bg: shape (N_eta, m_max) background reaction-plane harmonics v_{m,bg}(eta_a) = C_{m,bg}/M_{0,bg}
    """
    nx, ny, neta = phi_freezeout_3d.shape[:3]
    lx, ly, leta = box_lengths
    dV = jnp.asarray((lx / nx) * (ly / ny) * (leta / neta), dtype=phi_freezeout_3d.dtype)
    tau_f = jnp.asarray(tau_f, dtype=phi_freezeout_3d.dtype)

    eta_1d = jnp.linspace(-0.5 * leta, 0.5 * leta, neta, endpoint=False, dtype=phi_freezeout_3d.dtype)
    eta_3d = jnp.broadcast_to(eta_1d[None, None, :], (nx, ny, neta))

    T_f = eos.temperature(phi_freezeout_3d[..., 0])
    spatial_mask = 0.5 * (1.0 + jnp.tanh((T_f - T_freezeout_cut) / 0.04))

    p_fl = phi_freezeout_3d.reshape(-1, 10)
    e_fl = eta_3d.reshape(-1)
    m_fl = spatial_mask.reshape(-1)
    n_harm = 1 + 2 * m_max

    def single_etap(etap_val):
        def cell_fn(args):
            pc, ec = args
            mom = angular_harmonic_cell_moments(
                eos, pc, ec, etap_val, pt_nodes, pt_weights, m_max=m_max, include_viscous_df=include_viscous_df
            )
            jac = jax.jacfwd(
                lambda p: angular_harmonic_cell_moments(
                    eos, p, ec, etap_val, pt_nodes, pt_weights, m_max=m_max, include_viscous_df=include_viscous_df
                )
            )(pc)
            return mom, jac

        mom_fl, jac_fl = jax.lax.map(cell_fn, (p_fl, e_fl), batch_size=512)
        # mom_fl: (n_pts, n_harm), jac_fl: (n_pts, n_harm, 10)
        M_tot = tau_f * dV * jnp.sum(m_fl[:, None] * mom_fl, axis=0)  # (n_harm,)
        M0_bg = jnp.maximum(M_tot[0], 1e-12)
        ratios_bg = M_tot / M0_bg  # [1, v_{1c}, v_{1s}, v_{2c}, v_{2s}, ...]

        # Slot 0 is delta M_0 / M0_bg; slots h >= 1 are delta(M_h / M_0) = dM_h/M0_bg - (M_h/M0_bg) dM_0/M0_bg
        dM0_fl = jac_fl[:, 0:1, :]  # (n_pts, 1, 10)
        quotient_sub = jnp.concatenate(
            [jnp.zeros((1, 1), dtype=p_fl.dtype), ratios_bg[1:, None]], axis=0
        )[None, :, :]  # (1, n_harm, 1)

        w_fl = ((tau_f * dV / M0_bg) * m_fl[:, None, None]) * (jac_fl - quotient_sub * dM0_fl)
        w_4d = jnp.transpose(w_fl, (1, 0, 2)).reshape(n_harm, nx, ny, neta, 10)
        v_cos_bg = ratios_bg[1::2]  # (m_max,)
        return w_4d, 2.0 * jnp.pi * M0_bg, v_cos_bg

    w_5d, dN_detap, v_bg = jax.lax.map(single_etap, etap_bins)
    return w_5d.reshape(-1, nx, ny, neta, 10), dN_detap, v_bg


def _reconstruct_ridge_from_harmonic_covariance(
    cov_mat: np.ndarray,
    etap_bins: np.ndarray,
    dphi_grid: np.ndarray,
    m_max: int,
    v_bg: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Project (N_eta * (1 + 2*m_max))^2 harmonic covariance onto (Delta eta, Delta phi) Ridge surface."""
    n_eta = len(etap_bins)
    n_harm = 1 + 2 * m_max
    cov_4d = cov_mat.reshape(n_eta, n_harm, n_eta, n_harm)

    deta_step = float(etap_bins[1] - etap_bins[0])
    idx_diffs = np.arange(-(n_eta - 1), n_eta)
    deta_grid = idx_diffs * deta_step

    V_n_delta = np.zeros((m_max + 1, len(deta_grid)), dtype=np.float64)
    V_n_geom = np.zeros((m_max + 1, len(deta_grid)), dtype=np.float64)

    for out_i, d_idx in enumerate(idx_diffs):
        pairs = [(a, a - d_idx) for a in range(n_eta) if 0 <= (a - d_idx) < n_eta]
        v0_acc = 0.0
        vm_acc = np.zeros(m_max, dtype=np.float64)
        vm_geom_acc = np.zeros(m_max, dtype=np.float64)
        for a, b in pairs:
            v0_acc += cov_4d[a, 0, b, 0]
            for m in range(1, m_max + 1):
                c_idx, s_idx = 2 * m - 1, 2 * m
                vm_acc[m - 1] += cov_4d[a, c_idx, b, c_idx] + cov_4d[a, s_idx, b, s_idx]
                if v_bg is not None:
                    vm_geom_acc[m - 1] += float(v_bg[a, m - 1] * v_bg[b, m - 1])
        inv_p = 1.0 / len(pairs)
        V_n_delta[0, out_i] = v0_acc * inv_p
        V_n_delta[1:, out_i] = vm_acc * inv_p
        V_n_geom[1:, out_i] = vm_geom_acc * inv_p

    # Reconstruct 2D surface C(Delta eta, Delta phi) = V_{0,Delta}(Delta eta) + 2 sum_{m>=1} V_{m,Delta} cos(m Delta phi)
    surface_fluc = V_n_delta[0][:, None] * np.ones((1, len(dphi_grid)))
    surface_geom = np.zeros_like(surface_fluc)
    for m in range(1, m_max + 1):
        cos_m = np.cos(m * dphi_grid)[None, :]
        surface_fluc = surface_fluc + 2.0 * V_n_delta[m][:, None] * cos_m
        surface_geom = surface_geom + 2.0 * V_n_geom[m][:, None] * cos_m

    return {
        "deta_grid": deta_grid,
        "dphi_grid": dphi_grid,
        "V_n_fluc": V_n_delta,
        "V_n_geom": V_n_geom,
        "C_fluc_2d": surface_fluc,
        "C_total_2d": surface_fluc + surface_geom,
    }


def compute_two_particle_ridge_deta_dphi(
    eos: TransportEOS,
    bg_traj: jax.Array,
    tau_grid: jax.Array,
    glauber_init: GlauberInitialState,
    box_lengths: tuple[float, float, float],
    pt_window_gev: tuple[float, float] = (0.15, 0.50),
    etap_max: float = 2.0,
    n_etap_bins: int = 9,
    m_max: int = 4,
    n_dphi: int = 121,
    T_freezeout_cut: float = 0.62,
    flux_tube_kappa: float = 0.72,
    flux_tube_sigma_perp_fm: float = 0.50,
    flux_tube_xi_eta: float = 5.0,
    hypervisc_strength: float = 0.08,
) -> dict[str, np.ndarray | float]:
    """Compute 2D (Delta eta, Delta phi) Ridge correlation for a selected p_T window (e.g. Soft 0.15-0.50 GeV/c).

    Decomposes the dynamical two-particle angular correlation C(Delta eta, Delta phi) and harmonic
    correlators V_{n,Delta}(Delta eta) into:
      - Initial Glasma/Glauber longitudinal color-flux-tube contribution (`init`)
      - In-medium relativistic Israel-Stewart FDT thermal noise contribution (`hydro`)
      - Combined fluctuation-driven Ridge (`fluc` = `init` + `hydro`) and geometric flow (`total`).
    """
    dtype = bg_traj.dtype
    pt_min_fm = pt_window_gev[0] / HBARC_GEV_FM
    pt_max_fm = pt_window_gev[1] / HBARC_GEV_FM
    pt_nodes = jnp.asarray(
        0.5 * (pt_max_fm - pt_min_fm) * _GL_PT16_X + 0.5 * (pt_max_fm + pt_min_fm), dtype=dtype
    )
    pt_weights = jnp.asarray(0.5 * (pt_max_fm - pt_min_fm) * _GL_PT16_W, dtype=dtype)
    etap_bins = jnp.linspace(-etap_max, etap_max, n_etap_bins, dtype=dtype)

    weights_batch, dN_detap, v_bg = build_3d_ridge_harmonic_weights(
        eos,
        bg_traj[-1],
        tau_grid[-1],
        etap_bins,
        pt_nodes,
        pt_weights,
        box_lengths,
        T_freezeout_cut=T_freezeout_cut,
        m_max=m_max,
    )

    cov_hydro, g0_batch = adjoint_fdt_covariance_and_g0(
        eos,
        bg_traj,
        tau_grid,
        weights_batch,
        box_lengths,
        T_noise_cut=T_freezeout_cut,
        use_two_thirds_dealias=False,
        hypervisc_strength=hypervisc_strength,
    )
    cov_init = compute_initial_flux_tube_covariance(
        g0_batch,
        glauber_init,
        box_lengths,
        flux_tube_kappa=flux_tube_kappa,
        flux_tube_sigma_perp_fm=flux_tube_sigma_perp_fm,
        flux_tube_xi_eta=flux_tube_xi_eta,
    )

    cov_hydro_np = np.asarray(cov_hydro, dtype=np.float64)
    cov_init_np = np.asarray(cov_init, dtype=np.float64)
    cov_tot_np = cov_hydro_np + cov_init_np
    etap_np = np.asarray(etap_bins, dtype=np.float64)
    v_bg_np = np.asarray(v_bg, dtype=np.float64)
    dphi_grid = np.linspace(-0.5 * np.pi, 1.5 * np.pi, n_dphi)

    rec_init = _reconstruct_ridge_from_harmonic_covariance(cov_init_np, etap_np, dphi_grid, m_max)
    rec_hydro = _reconstruct_ridge_from_harmonic_covariance(cov_hydro_np, etap_np, dphi_grid, m_max)
    rec_tot = _reconstruct_ridge_from_harmonic_covariance(cov_tot_np, etap_np, dphi_grid, m_max, v_bg=v_bg_np)

    mid_idx = n_etap_bins // 2
    deta0_idx = len(rec_tot["deta_grid"]) // 2

    return {
        "pt_window_gev": pt_window_gev,
        "etap_bins": etap_np,
        "dN_detap_mid": float(dN_detap[mid_idx]),
        "v2_geom_mid": float(v_bg_np[mid_idx, 1]),
        "v2_rms_mid": float(np.sqrt(max(rec_tot["V_n_geom"][2, deta0_idx] + rec_tot["V_n_fluc"][2, deta0_idx], 0.0))),
        "v3_rms_mid": float(np.sqrt(max(rec_tot["V_n_fluc"][3, deta0_idx], 0.0))),
        "deta_grid": rec_tot["deta_grid"],
        "dphi_grid": dphi_grid,
        "C_init_2d": rec_init["C_fluc_2d"],
        "C_hydro_2d": rec_hydro["C_fluc_2d"],
        "C_fluc_2d": rec_tot["C_fluc_2d"],
        "C_total_2d": rec_tot["C_total_2d"],
        "V_n_init": rec_init["V_n_fluc"],
        "V_n_hydro": rec_hydro["V_n_fluc"],
        "V_n_fluc": rec_tot["V_n_fluc"],
        "V_n_geom": rec_tot["V_n_geom"],
    }


def evaluate_eos_thermodynamics(
    eos: TransportEOS,
    T_min_mev: float = 95.0,
    T_max_mev: float = 450.0,
    n_points: int = 300,
) -> dict[str, np.ndarray | float]:
    """Evaluate exact thermodynamic curves c_s^2(T), p/eps(T), (eps - 3p)/T^4, and zeta/s(T)."""
    eps_scan = jnp.geomspace(0.03, 500.0, 1200)
    T_mev_scan = np.asarray(eos.temperature(eps_scan), dtype=np.float64) * HBARC_GEV_FM * 1e3
    mask = (T_mev_scan >= T_min_mev) & (T_mev_scan <= T_max_mev)
    eps_sub = eps_scan[mask]
    idx = jnp.linspace(0, eps_sub.shape[0] - 1, n_points).astype(jnp.int32)
    eps_grid = eps_sub[idx]

    T_fm = eos.temperature(eps_grid)
    T_mev = np.asarray(T_fm, dtype=np.float64) * HBARC_GEV_FM * 1e3
    p_grid = eos.pressure(eps_grid)
    s_grid = eos.entropy_density(eps_grid)
    cs2_grid = np.asarray(eos.cs2(eps_grid), dtype=np.float64)
    p_over_eps = np.asarray(p_grid / eps_grid, dtype=np.float64)
    trace_anom = np.asarray((eps_grid - 3.0 * p_grid) / (T_fm ** 4), dtype=np.float64)
    zeta_over_s = np.asarray(eos.zeta(eps_grid) / s_grid, dtype=np.float64)

    min_i = int(np.argmin(cs2_grid))
    ta_i = int(np.argmax(trace_anom))
    return {
        "T_mev": T_mev,
        "eps_gev_fm3": np.asarray(eps_grid, dtype=np.float64) * HBARC_GEV_FM,
        "cs2": cs2_grid,
        "p_over_eps": p_over_eps,
        "trace_anomaly": trace_anom,
        "zeta_over_s": zeta_over_s,
        "cs2_min": float(cs2_grid[min_i]),
        "T_cs2_min_mev": float(T_mev[min_i]),
        "trace_anomaly_max": float(trace_anom[ta_i]),
        "T_trace_anomaly_max_mev": float(T_mev[ta_i]),
    }


def compute_bjorken_spacetime_response_shell(
    eos: TransportEOS,
    tau0: float = 0.6,
    tau_f: float = 6.6,
    T0_mev: float = 310.0,
    grid_shape: tuple[int, int, int] = (96, 96, 64),
    box_lengths: tuple[float, float, float] = (14.0, 14.0, 8.0),
    sigma_x_fm: float = 0.42,
    sigma_eta: float = 0.28,
) -> dict[str, np.ndarray | float]:
    """Compute 3D real-space retarded Green's function acoustic/shear wave shell G_{eps,eps}(Delta x, 0, Delta eta_s)."""
    T0_fm = (T0_mev * 1e-3) / HBARC_GEV_FM
    eps_scan = jnp.geomspace(0.05, 600.0, 2000)
    T_scan = eos.temperature(eps_scan)
    eps0 = float(jnp.interp(T0_fm, T_scan, eps_scan))

    n_steps = 120
    tau_grid_bj = jnp.linspace(tau0, tau_f, n_steps + 1)
    bg = solve_bjorken_background(eos, tau_grid_bj, eps0=eps0, pi_L0=0.0, Pi0=0.0)
    cs_tau = np.sqrt(np.maximum(np.asarray(eos.cs2(bg.eps), dtype=np.float64), 0.0))
    tau_np = np.asarray(bg.tau, dtype=np.float64)
    sound_horizon_fm = float(np.trapezoid(cs_tau, tau_np))

    nx, ny, neta = grid_shape
    lx, ly, leta = box_lengths
    kx_max = np.pi * nx / lx
    ky_max = np.pi * ny / ly
    k_perp_max = float(np.sqrt(kx_max ** 2 + ky_max ** 2)) * 1.02
    k_eta_max = float(np.pi * neta / leta) * 1.02

    kp_table = jnp.linspace(0.0, k_perp_max, 96)
    ke_table = jnp.linspace(0.0, k_eta_max, neta // 2 + 2)
    c_dtype = jnp.complex128 if kp_table.dtype == jnp.float64 else jnp.complex64

    Pe, Po, _, _ = compute_bjorken_step_propagators(eos, bg, kp_table, ke_table, dtype=c_dtype)
    Ge = greens_function_between(Pe, 0, n_steps)
    Go = greens_function_between(Po, 0, n_steps)

    # Smooth Gaussian initial energy packet envelope exp(-0.5*(sigma_x^2 k_perp^2 + sigma_eta^2 k_eta^2))
    env = jnp.exp(
        -0.5 * (sigma_x_fm ** 2) * (kp_table[:, None] ** 2)
        - 0.5 * (sigma_eta ** 2) * (ke_table[None, :] ** 2)
    )[:, :, None, None]
    G_real_10x10 = reconstruct_3d_real_space_from_table(
        Ge * env, Go * env, kp_table, ke_table, box_lengths, grid_shape, fft_dtype=c_dtype
    )  # (Nx, Ny, Neta, 10, 10)
    resp_shifted = np.fft.fftshift(np.asarray(G_real_10x10[..., 0, 0], dtype=np.float64), axes=(0, 1, 2))

    x_grid = np.linspace(-0.5 * lx, 0.5 * lx, nx, endpoint=False)
    eta_grid = np.linspace(-0.5 * leta, 0.5 * leta, neta, endpoint=False)
    G_x_eta = resp_shifted[:, ny // 2, :]  # (Nx, Neta) slice at Delta y = 0
    G_radial = resp_shifted[:, ny // 2, neta // 2]  # 1D transverse cut at Delta y = Delta eta_s = 0
    # Also extract transverse velocity-energy shear/sound response G_{g_x, eps}
    G_gx_eps_shifted = np.fft.fftshift(np.asarray(G_real_10x10[..., 1, 0], dtype=np.float64), axes=(0, 1, 2))

    return {
        "x_grid_fm": x_grid,
        "eta_grid": eta_grid,
        "G_eps_eps_x_eta": G_x_eta,
        "G_eps_eps_radial": G_radial,
        "G_gx_eps_radial": G_gx_eps_shifted[:, ny // 2, neta // 2],
        "sound_horizon_fm": sound_horizon_fm,
        "T_final_mev": float(eos.temperature(bg.eps[-1])) * HBARC_GEV_FM * 1e3,
    }


def compute_3d_hydro_response_coefficients(
    eos: TransportEOS,
    bg_traj: jax.Array,
    tau_grid: jax.Array,
    glauber_init: GlauberInitialState,
    box_lengths: tuple[float, float, float],
    T_freezeout_cut: float = 0.62,
    hypervisc_strength: float = 0.08,
) -> dict[str, np.ndarray | float]:
    """Compute 3+1D backward-adjoint initial-state response maps and macroscopic response coefficients.

    Evaluates via a single K = 2 backward 3+1D adjoint sweep:
      1. g_{[p_T], eps}(tau_0, x, y, eta_s) = delta([p_T]/<p_T>) / delta eps(tau_0, x, y, eta_s)
         and thermodynamic response ratio kappa_{p_T} = (delta[p_T]/<p_T>) / (delta E_0 / E_0).
      2. g_{v_2, eps}(tau_0, x, y, eta_s) = delta v_2 / delta eps(tau_0, x, y, eta_s)
         and elliptic linear response coefficient kappa_2 = v_2 / varepsilon_2.
    """
    from spectralhydro.star_auau import _eval_star_weights_chunked

    phi_f = bg_traj[-1]
    dtype = phi_f.dtype
    nx, ny, neta = phi_f.shape[:3]
    lx, ly, leta = box_lengths
    dx, dy, deta = lx / nx, ly / ny, leta / neta
    dV = jnp.asarray(dx * dy * deta, dtype=dtype)
    tau_f = jnp.asarray(tau_grid[-1], dtype=dtype)

    eta_1d = jnp.linspace(-0.5 * leta, 0.5 * leta, neta, endpoint=False, dtype=dtype)
    eta_3d = jnp.broadcast_to(eta_1d[None, None, :], (nx, ny, neta))
    T_f = eos.temperature(phi_f[..., 0])
    spatial_mask = 0.5 * (1.0 + jnp.tanh((T_f - T_freezeout_cut) / 0.04))

    # Observable 0: STAR midrapidity |eta_p| < 0.5, 0.20 <= p_T <= 2.0 GeV/c relative [p_T]/<p_T>
    w_pt_fl, mean_pt_fm, dN_ch_deta = _eval_star_weights_chunked(
        eos, phi_f.reshape(-1, 10), eta_3d.reshape(-1), spatial_mask.reshape(-1), tau_f, dV
    )
    w_pt_3d = w_pt_fl.reshape(nx, ny, neta, 10)

    # Observable 1: Midrapidity eta_p = 0, 0.20 <= p_T <= 2.0 GeV/c elliptic flow v_2
    pt_min_fm, pt_max_fm = 0.20 / HBARC_GEV_FM, 2.00 / HBARC_GEV_FM
    pt_nodes = jnp.asarray(
        0.5 * (pt_max_fm - pt_min_fm) * _GL_PT16_X + 0.5 * (pt_max_fm + pt_min_fm), dtype=dtype
    )
    pt_weights = jnp.asarray(0.5 * (pt_max_fm - pt_min_fm) * _GL_PT16_W, dtype=dtype)
    w_harm, _, v_bg = build_3d_ridge_harmonic_weights(
        eos,
        phi_f,
        tau_f,
        jnp.array([0.0], dtype=dtype),
        pt_nodes,
        pt_weights,
        box_lengths,
        T_freezeout_cut=T_freezeout_cut,
        m_max=2,
    )
    # Slot 3 of [M_0(0), C_1(1), S_1(2), C_2(3), S_2(4)] is exact delta v_2 = delta(C_2 / M_0)!
    w_v2_3d = w_harm[3]
    v2_bg = float(v_bg[0, 1])

    obs_pair = jnp.stack([w_pt_3d, w_v2_3d], axis=0)  # (2, Nx, Ny, Neta, 10)
    cov_2x2, g0_pair = adjoint_fdt_covariance_and_g0(
        eos,
        bg_traj,
        tau_grid,
        obs_pair,
        box_lengths,
        T_noise_cut=T_freezeout_cut,
        use_two_thirds_dealias=False,
        hypervisc_strength=hypervisc_strength,
    )
    cov_init_2x2 = compute_initial_flux_tube_covariance(g0_pair, glauber_init, box_lengths)

    eps_init_3d = np.asarray(glauber_init.phi_init[..., 0], dtype=np.float64)
    eps_floor = float(np.min(eps_init_3d))
    eps_ex_3d = np.maximum(eps_init_3d - 1.05 * eps_floor, 0.0)

    g0_pt_eps = np.asarray(g0_pair[0, ..., 0], dtype=np.float64)
    g0_v2_eps = np.asarray(g0_pair[1, ..., 0], dtype=np.float64)

    # Uniform fractional scale perturbation delta_eps(tau_0, x) = alpha * eps_ex(tau_0, x)
    # gives delta([p_T]/<p_T>) / alpha = sum_x g0_{[p_T], eps}(x) * eps_ex(x) == kappa_{p_T}!
    kappa_pt = float(np.sum(g0_pt_eps * eps_ex_3d))

    # Spatial eccentricity varepsilon_2 = int (y^2 - x^2) eps_ex / int (x^2 + y^2) eps_ex at midrapidity
    x_1d = np.linspace(-0.5 * lx, 0.5 * lx, nx, endpoint=False)
    y_1d = np.linspace(-0.5 * ly, 0.5 * ly, ny, endpoint=False)
    X2, Y2 = np.meshgrid(x_1d, y_1d, indexing="ij")
    eps_mid_2d = eps_ex_3d[:, :, neta // 2]
    varepsilon_2 = float(
        np.sum((Y2 ** 2 - X2 ** 2) * eps_mid_2d) / max(np.sum((X2 ** 2 + Y2 ** 2) * eps_mid_2d), 1e-12)
    )
    kappa_2 = v2_bg / max(varepsilon_2, 1e-12)

    # Continuum Fréchet density delta O / delta eps(x) = g_discrete / (tau_0 * dx * dy * deta)
    tau0 = float(tau_grid[0])
    inv_cell_vol = 1.0 / (tau0 * dx * dy * deta)

    sigma_pt_tot_pct = 100.0 * float(np.sqrt(max(float(cov_2x2[0, 0] + cov_init_2x2[0, 0]), 0.0)))

    return {
        "x_grid_fm": x_1d,
        "y_grid_fm": y_1d,
        "eps_init_mid_2d": eps_mid_2d,
        "g0_pt_eps_mid_2d": g0_pt_eps[:, :, neta // 2] * inv_cell_vol,
        "g0_v2_eps_mid_2d": g0_v2_eps[:, :, neta // 2] * inv_cell_vol,
        "mean_pt_mev": float(mean_pt_fm) * HBARC_GEV_FM * 1e3,
        "dN_ch_deta": float(dN_ch_deta),
        "kappa_pt": kappa_pt,
        "v2_geom": v2_bg,
        "varepsilon_2": varepsilon_2,
        "kappa_2": kappa_2,
        "sigma_pt_total_pct": sigma_pt_tot_pct,
    }
