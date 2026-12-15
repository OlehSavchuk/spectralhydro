"""Physics and numerical verification tests for spectralhydro on GPU."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from spectralhydro import (
    TransportEOS,
    azimuthal_rotation_matrix,
    bjorken_background_to_3d_field,
    canonical_lorentz_boost,
    coeffs_to_shear_3x3,
    combine_and_rotate_to_cartesian,
    compute_bjorken_step_propagators,
    equilibrium_thermal_covariance,
    even_odd_generators,
    evolve_lyapunov_correlators,
    evolve_nonlinear_background,
    get_traceless_basis,
    greens_function_all_targets,
    linearized_adjoint_propagate_batch,
    linearized_forward_propagate_batch,
    reconstruct_3d_real_space_from_table,
    solve_bjorken_background,
    van_loan_magnus_step,
    bjorken_pt_rapidity_correlator,
    build_3d_pt_fluctuation_weights,
    inhomogeneous_pt_covariance_matrix,
    pointwise_noise_coupling_and_variance,
    adjoint_fdt_covariance_and_g0,
    CMS_2024_CS2_DATA,
    HOTQCD_2014_EOS_DATA,
    compute_3d_savchuk_g2_correlator,
    compute_two_particle_ridge_deta_dphi,
    evaluate_savchuk_susceptibilities,
    linearized_adjoint_trajectory_batch,
    optical_glauber_auau_3d,
    optical_glauber_pbpb_3d,
)
from spectralhydro.inhomogeneous import stress_energy_tetrad_point


def test_basis_orthonormality_and_lorentz_boost():
    """Verify Tr(T_A T_B) = delta_{AB}, Tr(T_A) = 0, R(phi) orthogonality, and u_a pi^{ab} = 0."""
    T = get_traceless_basis()
    assert T.shape == (5, 3, 3)

    # Traceless & symmetric
    assert jnp.allclose(jnp.trace(T, axis1=-2, axis2=-1), 0.0, atol=1e-14)
    assert jnp.allclose(T, jnp.swapaxes(T, -1, -2), atol=1e-14)

    # Orthonormal
    gram = jnp.einsum("aij,bij->ab", T, T)
    assert jnp.allclose(gram, jnp.eye(5), atol=1e-14)

    # Azimuthal rotation matrix orthogonality
    phis = jnp.linspace(-jnp.pi, jnp.pi, 17)
    R = azimuthal_rotation_matrix(phis)
    RRt = jnp.einsum("nij,nkj->nik", R, R)
    assert jnp.allclose(RRt, jnp.broadcast_to(jnp.eye(10), (17, 10, 10)), atol=1e-14)

    # Boosted LRF shear tensor satisfies u_{\hat{a}} pi^{\hat{a}\hat{b}} = 0 and pi^{\hat{a}}_{\ \hat{a}} = 0
    u_sp = jnp.array([0.45, -0.32, 0.78])
    gamma = jnp.sqrt(1.0 + jnp.sum(u_sp ** 2))
    u_cov = jnp.array([-gamma, u_sp[0], u_sp[1], u_sp[2]])
    eta_metric = jnp.diag(jnp.array([-1.0, 1.0, 1.0, 1.0]))

    lam_up, lam_proj = canonical_lorentz_boost(u_sp)
    assert jnp.allclose(lam_proj @ lam_up, jnp.eye(3), atol=1e-14)

    pi_lrf = coeffs_to_shear_3x3(jnp.array([0.3, -0.2, 0.15, -0.4, 0.25]))
    pi_tetrad = lam_up @ pi_lrf @ lam_up.T
    assert jnp.allclose(u_cov @ pi_tetrad, 0.0, atol=1e-14)
    assert jnp.allclose(jnp.trace(eta_metric @ pi_tetrad), 0.0, atol=1e-14)


def test_fdt_stationarity_continuous_and_stiff_van_loan():
    """Verify exact Fluctuation-Dissipation Theorem L Sigma_eq + Sigma_eq L^H = Q and stiff Van Loan."""
    eos = TransportEOS(
        cs2_val=0.30,
        eta_over_s=0.12,
        zeta_over_s_max=0.06,
        c_tau_pi=5.0,
        c_tau_Pi=2.0,
    )
    tau = jnp.asarray(1.5)
    eps0 = jnp.asarray(12.0)
    k_perp = jnp.asarray(1.7)
    k_eta = jnp.asarray(2.3)

    Se_eq, So_eq = equilibrium_thermal_covariance(eos, tau, eps0)
    Le, Lo, Qe, Qo = even_odd_generators(
        eos, tau, eps0, jnp.asarray(0.0), jnp.asarray(0.0), k_perp, k_eta, include_expansion=False
    )

    # Continuous FDT Lyapunov stationarity: L @ Sigma_eq + Sigma_eq @ L^H == Q
    lhs_even = Le @ Se_eq + Se_eq @ jnp.conj(Le.T)
    lhs_odd = Lo @ So_eq + So_eq @ jnp.conj(Lo.T)
    assert jnp.allclose(lhs_even, Qe, rtol=1e-12, atol=1e-12)
    assert jnp.allclose(lhs_odd, Qo, rtol=1e-12, atol=1e-12)

    # Discrete Van Loan FDT stationarity even for VERY STIFF timestep dt = 15 * tau_pi!
    dt_stiff = 15.0 * eos.tau_pi(eps0)
    Pe, dQe = van_loan_magnus_step(Le, Le, Qe, Qe, dt_stiff, n_squarings=6)
    Po, dQo = van_loan_magnus_step(Lo, Lo, Qo, Qo, dt_stiff, n_squarings=6)

    Se_next = Pe @ Se_eq @ jnp.conj(Pe.T) + dQe
    So_next = Po @ So_eq @ jnp.conj(Po.T) + dQo
    assert jnp.allclose(Se_next, Se_eq, rtol=1e-11, atol=1e-11)
    assert jnp.allclose(So_next, So_eq, rtol=1e-11, atol=1e-11)


def test_cross_validate_bjorken_magnus_vs_3d_pseudospectral_jvp():
    """Cross-validate Stage 1 analytic 7x7+3x3 Magnus Green's function against Stage 2 3D cuFFT + jax.jvp!"""
    eos = TransportEOS(
        cs2_val=1.0 / 3.0,
        eta_over_s=0.10,
        zeta_over_s_max=0.04,
        alpha_pipi=4.0 / 3.0,
        alpha_PiPi=2.0 / 3.0,
    )
    tau_grid = jnp.linspace(0.6, 1.6, 81)
    eps_init = 20.0
    pi_L_init = -1.2
    Pi_init = -0.3

    bg = solve_bjorken_background(eos, tau_grid, eps0=eps_init, pi_L0=pi_L_init, Pi0=Pi_init)

    # Pick an oblique 3D wavevector (kx, ky, keta) inside the dealiased passband of an (8, 8, 8) box
    box_lengths = (10.0, 12.0, 4.0)
    grid_shape = (8, 8, 8)
    kx_val = 2.0 * jnp.pi / box_lengths[0]  # mode (1, 1, 1)
    ky_val = 2.0 * jnp.pi / box_lengths[1]
    keta_val = 2.0 * jnp.pi / box_lengths[2]
    k_perp_val = jnp.sqrt(kx_val ** 2 + ky_val ** 2)
    phi_val = jnp.arctan2(ky_val, kx_val)

    # --- Stage 1: Exact 7x7 + 3x3 Magnus propagator ---
    Pe, Po, _, _ = compute_bjorken_step_propagators(
        eos, bg, jnp.array([k_perp_val]), jnp.array([keta_val])
    )
    Ge_all = greens_function_all_targets(Pe[:, 0, 0], src_idx=0)
    Go_all = greens_function_all_targets(Po[:, 0, 0], src_idx=0)
    G_cart_stage1 = combine_and_rotate_to_cartesian(Ge_all[-1], Go_all[-1], phi_val)  # (10, 10)

    # --- Stage 2: Full 3+1D Nonlinear Milne cuFFT + jax.jvp ---
    x = jnp.arange(grid_shape[0]) * (box_lengths[0] / grid_shape[0])
    y = jnp.arange(grid_shape[1]) * (box_lengths[1] / grid_shape[1])
    eta_s = jnp.arange(grid_shape[2]) * (box_lengths[2] / grid_shape[2])
    X, Y, E = jnp.meshgrid(x, y, eta_s, indexing="ij")
    phase = kx_val * X + ky_val * Y + keta_val * E
    cos_wave = jnp.cos(phase)
    sin_wave = jnp.sin(phase)

    # Propagate all 10 unit basis perturbations modulated by cos(k.x) (real part of e^{ik.x})
    eye10 = jnp.eye(10, dtype=jnp.float64)
    init_cos_batch = cos_wave[None, ..., None] * eye10[:, None, None, None, :]  # (10, 8, 8, 8, 10)

    bg_3d = bjorken_background_to_3d_field(bg.eps, bg.pi_L, bg.Pi, grid_shape=(1, 1, 1))
    out_cos_batch = linearized_forward_propagate_batch(
        eos, bg_3d, tau_grid, init_cos_batch, box_lengths, use_two_thirds_dealias=True
    )

    # Extract complex Fourier amplitude at mode (1, 1, 1):
    # If G(k) = G_re + i G_im, then Re[G(k) e^{ik.x}] = G_re cos(k.x) - G_im sin(k.x)
    vol_n = grid_shape[0] * grid_shape[1] * grid_shape[2]
    G_prim_re = (2.0 / vol_n) * jnp.einsum("bxyec,xye->cb", out_cos_batch, cos_wave)
    G_prim_im = -(2.0 / vol_n) * jnp.einsum("bxyec,xye->cb", out_cos_batch, sin_wave)
    G_prim_stage2 = G_prim_re + 1j * G_prim_im  # (10, 10) in primitive (eps, u^i, Pi, pi) variables

    # Convert Stage 2 primitive variables (delta u^i) -> Stage 1 momentum densities (g_i = W_i delta u^i)
    def diag_W(idx):
        e = bg.eps[idx]
        p = eos.pressure(e)
        Pi = bg.Pi[idx]
        piL = bg.pi_L[idx]
        Wp = e + p + Pi - 0.5 * piL
        WL = e + p + Pi + piL
        return jnp.diag(jnp.array([1.0, Wp, Wp, WL, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]))

    D_f = diag_W(-1)
    D_0_inv = jnp.linalg.inv(diag_W(0))
    G_cart_stage2 = D_f @ G_prim_stage2 @ D_0_inv

    rel_err = jnp.linalg.norm(G_cart_stage2 - G_cart_stage1) / jnp.linalg.norm(G_cart_stage1)
    assert rel_err < 5e-4, f"Relative error between Stage 1 and Stage 2 too large: {rel_err}"


def test_inhomogeneous_3d_fireball_adjoint_duality_and_real_space_fft():
    """Verify <w, G dPhi_0> == <G^T w, dPhi_0> on a moving, inhomogeneous 3+1D fireball."""
    eos = TransportEOS(eta_over_s=0.12, zeta_over_s_max=0.03)
    grid_shape = (12, 12, 8)
    box_lengths = (12.0, 12.0, 6.0)
    tau_grid = jnp.linspace(0.8, 1.4, 13)

    x = jnp.linspace(-6.0, 6.0, grid_shape[0], endpoint=False)
    y = jnp.linspace(-6.0, 6.0, grid_shape[1], endpoint=False)
    eta = jnp.linspace(-3.0, 3.0, grid_shape[2], endpoint=False)
    X, Y, E = jnp.meshgrid(x, y, eta, indexing="ij")

    # Anisotropic 3D Gaussian fireball with elliptic eccentricity + radial/rapidity flow!
    eps_profile = 0.2 + 15.0 * jnp.exp(-(X ** 2 / 7.0 + Y ** 2 / 11.0 + E ** 2 / 3.0))
    ux_profile = 0.12 * (X / 3.0) * jnp.exp(-(X ** 2 + Y ** 2) / 12.0)
    uy_profile = 0.08 * (Y / 3.0) * jnp.exp(-(X ** 2 + Y ** 2) / 12.0)
    ueta_profile = 0.05 * jnp.sin(2.0 * jnp.pi * E / 6.0)
    z = jnp.zeros_like(eps_profile)
    pi0_profile = -0.3 * jnp.exp(-(X ** 2 + Y ** 2) / 10.0)

    phi_init = jnp.stack(
        [eps_profile, ux_profile, uy_profile, ueta_profile, z, pi0_profile, z, z, z, z],
        axis=-1,
    )
    bg_traj = evolve_nonlinear_background(eos, phi_init, tau_grid, box_lengths)
    assert jnp.all(jnp.isfinite(bg_traj))

    key = jax.random.PRNGKey(42)
    k1, k2 = jax.random.split(key)
    dphi0 = jax.random.normal(k1, (2, *grid_shape, 10))
    obs_w = jax.random.normal(k2, (2, *grid_shape, 10))

    dphi_f = linearized_forward_propagate_batch(eos, bg_traj, tau_grid, dphi0, box_lengths)
    g_adj0 = linearized_adjoint_propagate_batch(eos, bg_traj, tau_grid, obs_w, box_lengths)

    inner_fwd = jnp.sum(obs_w * dphi_f, axis=(1, 2, 3, 4))
    inner_adj = jnp.sum(g_adj0 * dphi0, axis=(1, 2, 3, 4))
    assert jnp.allclose(inner_fwd, inner_adj, rtol=1e-11, atol=1e-11)

    # Also test 3D real-space FFT reconstruction of Bjorken correlator
    bg_1d = solve_bjorken_background(eos, tau_grid, eps0=15.0)
    kp_tab = jnp.linspace(0.0, 4.0, 25)
    ke_tab = jnp.linspace(0.0, 5.0, 20)
    Pe, Po, dQe, dQo = compute_bjorken_step_propagators(eos, bg_1d, kp_tab, ke_tab)
    Se, So = evolve_lyapunov_correlators(Pe, Po, dQe, dQo)
    C_real = reconstruct_3d_real_space_from_table(
        Se[-1], So[-1], kp_tab, ke_tab, box_lengths, (16, 16, 16)
    )
    assert C_real.shape == (16, 16, 16, 10, 10)
    assert jnp.all(jnp.isfinite(C_real))
    # Zero-separation equal-time auto-covariance C_{aa}(0) must be strictly positive for fluctuating fields
    assert float(C_real[0, 0, 0, 0, 0]) > 0.0
    assert float(C_real[0, 0, 0, 5, 5]) > 0.0


def test_cross_validate_pt_fluctuations_fourier_vs_3d_adjoint():
    """Cross-validate Cooper-Frye [p_T](y) covariance between Stage 1 Fourier-Lyapunov and Stage 2 3D Adjoint."""
    eos = TransportEOS(eta_over_s=0.12, zeta_over_s_max=0.03)
    tau_grid = jnp.linspace(0.8, 1.8, 41)
    bg_1d = solve_bjorken_background(eos, tau_grid, eps0=15.0, pi_L0=-0.6, Pi0=-0.1)

    # Periodic box with L_eta = 12.0 (wide enough that thermal cosh(y - eta_s) kernel decays completely)
    box_lengths = (8.0, 8.0, 12.0)
    A_perp = box_lengths[0] * box_lengths[1]
    grid_shape = (6, 6, 36)  # 2/3 dealiased k_eta cutoff = (2pi / 12) * 12 = 2pi ≈ 6.28

    y_bins = jnp.array([0.0, 0.8])
    bg_3d = bjorken_background_to_3d_field(bg_1d.eps, bg_1d.pi_L, bg_1d.Pi, grid_shape=grid_shape)
    weights_3d, mean_pt_3d, _ = build_3d_pt_fluctuation_weights(
        eos, bg_3d[-1], float(tau_grid[-1]), y_bins, box_lengths
    )
    cov_3d = inhomogeneous_pt_covariance_matrix(
        eos, bg_3d, tau_grid, weights_3d, box_lengths, use_two_thirds_dealias=True
    )

    # Match the exact same discrete k_eta cutoff (2*pi*12 / 12.0 = 2*pi) in Stage 1 Fourier integral
    k_cut = 2.0 * jnp.pi * (grid_shape[2] // 3) / box_lengths[2]
    corr_1d, mean_pt_1d = bjorken_pt_rapidity_correlator(
        eos, bg_1d, y_bins, k_eta_max=float(k_cut), n_k_eta=128
    )

    assert jnp.allclose(mean_pt_3d[0], mean_pt_1d, rtol=1e-4)
    # A_perp * cov_3d[0, :] should match corr_1d([0.0, 0.8]) within ~5% discretization tolerance
    scaled_3d = A_perp * cov_3d[0, :]
    assert jnp.allclose(scaled_3d, corr_1d, rtol=0.08), f"3D={scaled_3d} vs 1D={corr_1d}"


def test_milne_energy_momentum_and_noise_conservation():
    """Verify 3+1D Milne work-energy O(dt^2) conservation, momentum conservation, and J_T @ B == 0."""
    eos = TransportEOS(eta_over_s=0.10, zeta_over_s_max=0.03)

    # 1. Exact energy-momentum conservation on every stochastic FDT kick at relativistic 3D flow
    phi_moving = jnp.array([15.0, 0.75, -0.55, 0.62, -0.25, 0.35, -0.15, 0.22, -0.18, 0.09])
    J_T = jax.jacfwd(lambda p: stress_energy_tetrad_point(eos, p)[0, :])(phi_moving)
    B_mat, _ = pointwise_noise_coupling_and_variance(eos, jnp.asarray(1.3), phi_moving)
    assert jnp.allclose(J_T @ B_mat, 0.0, atol=1e-13)

    # 2. Global 3+1D Milne work-energy & transverse momentum conservation across expansion
    grid = (12, 12, 16)
    box = (12.0, 12.0, 10.0)
    dV = (box[0] / grid[0]) * (box[1] / grid[1]) * (box[2] / grid[2])
    x = jnp.linspace(-6.0, 6.0, grid[0], endpoint=False)
    y = jnp.linspace(-6.0, 6.0, grid[1], endpoint=False)
    eta = jnp.linspace(-5.0, 5.0, grid[2], endpoint=False)
    X, Y, E = jnp.meshgrid(x, y, eta, indexing="ij")

    eps0 = 0.10 + 12.0 * jnp.exp(-((X - 0.3) ** 2 / 4.5 + (Y + 0.2) ** 2 / 6.5 + E ** 2 / 1.5))
    ux0 = (0.10 * (X / 2.5) + 0.04) * jnp.exp(-(X ** 2 + Y ** 2) / 5.5 - E ** 2 / 1.5)
    uy0 = (0.07 * (Y / 2.5) - 0.02) * jnp.exp(-(X ** 2 + Y ** 2) / 5.5 - E ** 2 / 1.5)
    z = jnp.zeros_like(eps0)
    phi0 = jnp.stack([eps0, ux0, uy0, z, z, z, z, z, z, z], axis=-1)

    errs = []
    for n_tau in (31, 61):
        taus = jnp.linspace(0.6, 1.8, n_tau)
        traj = evolve_nonlinear_background(eos, phi0, taus, box, use_two_thirds_dealias=False)
        T_all = jax.vmap(jax.vmap(lambda p: stress_energy_tetrad_point(eos, p)))(
            traj.reshape(n_tau, -1, 10)
        ).reshape(n_tau, *grid, 4, 4)

        E_m = taus * dV * jnp.sum(T_all[..., 0, 0], axis=(1, 2, 3))
        P_e = dV * jnp.sum(T_all[..., 3, 3], axis=(1, 2, 3))
        W_L = jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (P_e[:-1] + P_e[1:]) * (taus[1:] - taus[:-1]))])
        errs.append(float(jnp.max(jnp.abs((E_m + W_L) - E_m[0])) / E_m[0]))

        Px = taus * dV * jnp.sum(T_all[..., 0, 1], axis=(1, 2, 3))
        assert float(jnp.max(jnp.abs(Px - Px[0])) / E_m[0]) < 1e-4

    # Verify 2nd-order ETD2RK conservation convergence (~4x reduction when doubling steps)
    assert errs[1] < 5e-4
    assert errs[0] / errs[1] > 3.3


def test_lattice_qcd_eos_thermodynamics_and_soft_ridge():
    """Verify exact d(eps) = T ds thermodynamics on QCD crossover EoS and single-pass Soft Ridge adjoint."""
    eos_lqcd = TransportEOS.lattice_qcd()
    eos_crit = TransportEOS.soft_critical_qcd()

    eps_grid = jnp.geomspace(0.05, 300.0, 128)
    for eos in (eos_lqcd, eos_crit):
        cs2_analytic = eos.cs2(eps_grid)
        cs2_autodiff = jax.vmap(jax.grad(eos.pressure))(eps_grid)
        tds_deps = eos.temperature(eps_grid) * jax.vmap(jax.grad(eos.entropy_density))(eps_grid)
        assert jnp.allclose(cs2_analytic, cs2_autodiff, atol=1e-13)
        assert jnp.allclose(tds_deps, 1.0, atol=1e-12)

    cs2_lqcd = eos_lqcd.cs2(eps_grid)
    cs2_crit = eos_crit.cs2(eps_grid)
    min_idx = int(jnp.argmin(cs2_lqcd))
    T_min_mev = float(eos_lqcd.temperature(eps_grid[min_idx])) * 197.32698
    assert 0.13 < float(cs2_lqcd[min_idx]) < 0.16
    assert 142.0 < T_min_mev < 165.0
    assert float(cs2_lqcd[0]) > 0.19 and float(cs2_lqcd[-1]) > 0.30
    assert jnp.all(cs2_crit < cs2_lqcd)

    # Verify O(1)-VRAM single-pass adjoint_fdt_covariance_and_g0 matches 2-pass reference to machine precision
    eos_3d = TransportEOS.lattice_qcd(eps_reg=0.25)
    grid = (10, 10, 8)
    box = (22.0, 22.0, 10.0)
    gl = optical_glauber_auau_3d(7.0, grid, box, kappa_eps=60.0, eps_floor=0.35, dtype=jnp.float64)
    taus = jnp.linspace(0.6, 1.8, 17, dtype=jnp.float64)
    bg = evolve_nonlinear_background(
        eos_3d, gl.phi_init, taus, box, use_two_thirds_dealias=False, regulate_halo=True, hypervisc_strength=0.10
    )

    key = jax.random.PRNGKey(123)
    w_test = jax.random.normal(key, (3, *grid, 10), dtype=jnp.float64)
    cov_single, g0_single = adjoint_fdt_covariance_and_g0(
        eos_3d, bg, taus, w_test, box, T_noise_cut=0.72, use_two_thirds_dealias=False, hypervisc_strength=0.10
    )
    cov_ref = inhomogeneous_pt_covariance_matrix(
        eos_3d, bg, taus, w_test, box, T_noise_cut=0.72, use_two_thirds_dealias=False, hypervisc_strength=0.10
    )
    g_traj_ref = linearized_adjoint_trajectory_batch(
        eos_3d, bg, taus, w_test, box, use_two_thirds_dealias=False, hypervisc_strength=0.10
    )
    assert jnp.allclose(cov_single, cov_ref, rtol=1e-11, atol=1e-12)
    assert jnp.allclose(g0_single, g_traj_ref[0], rtol=1e-11, atol=1e-12)

    # Verify Soft (0.15-0.50 GeV/c) vs Harder (0.50-2.0 GeV/c) 2D Ridge structure
    ridge_soft = compute_two_particle_ridge_deta_dphi(
        eos_3d, bg, taus, gl, box, pt_window_gev=(0.15, 0.50), etap_max=1.5, n_etap_bins=5, m_max=3, T_freezeout_cut=0.72, hypervisc_strength=0.10
    )
    ridge_hard = compute_two_particle_ridge_deta_dphi(
        eos_3d, bg, taus, gl, box, pt_window_gev=(0.50, 2.00), etap_max=1.5, n_etap_bins=5, m_max=3, T_freezeout_cut=0.72, hypervisc_strength=0.10
    )
    dphi = ridge_soft["dphi_grid"]
    idx0 = int(jnp.argmin(jnp.abs(dphi - 0.0)))
    idx90 = int(jnp.argmin(jnp.abs(dphi - 0.5 * jnp.pi)))
    mid_deta = len(ridge_soft["deta_grid"]) // 2
    assert ridge_soft["C_fluc_2d"][mid_deta, idx0] > ridge_soft["C_fluc_2d"][mid_deta, idx90]
    assert ridge_hard["v2_rms_mid"] > ridge_soft["v2_rms_mid"] > 0.0
    assert ridge_hard["v3_rms_mid"] > ridge_soft["v3_rms_mid"] > 0.0


def test_3d_savchuk_and_kapusta_g2_lhc_continuation():
    """Verify HotQCD/CMS EoS match, Savchuk susceptibilities, and 3+1D Savchuk vs Kapusta G_2(Delta eta, Delta phi)."""
    eos_hq = TransportEOS.lattice_qcd(eps_reg=1e-6)
    susc = evaluate_savchuk_susceptibilities(eos_hq, T_min_mev=130.0, T_max_mev=400.0)

    # Verify agreement with HotQCD Table I c_s^2(T) and CMS 5.02 TeV speed-of-sound measurement
    eps_scan = jnp.geomspace(0.05, 400.0, 1000)
    eps_cms = jnp.interp(
        CMS_2024_CS2_DATA["T_eff_mev"] * 1e-3 / 0.19732698,
        eos_hq.temperature(eps_scan),
        eps_scan,
    )
    cs2_at_cms = float(eos_hq.cs2(eps_cms))
    assert abs(cs2_at_cms - CMS_2024_CS2_DATA["cs2"]) < 1.5 * CMS_2024_CS2_DATA["cs2_err"]
    assert susc["tau_chi_EE_gev2_fm2"][0] > 1.8 * susc["tau_chi_EE_gev2_fm2"][-1]
    assert susc["tau_chi_PP_gev2_fm2"][0] > 2.5 * susc["tau_chi_PP_gev2_fm2"][-1]
    assert len(HOTQCD_2014_EOS_DATA["T_mev"]) == 55

    # Verify 3+1D Savchuk-Pratt & Kapusta-FDT G_2 correlator on compact Pb+Pb grid
    eos_3d = TransportEOS.lattice_qcd(eta_over_s=0.16, eps_reg=0.25)
    grid, box = (10, 10, 10), (34.0, 34.0, 10.0)
    gl = optical_glauber_pbpb_3d(3.0, grid, box, eos=eos_3d, kappa_eps=45.0, eps_floor=0.35, dtype=jnp.float64)
    taus = jnp.linspace(0.8, 2.2, 15, dtype=jnp.float64)
    bg = evolve_nonlinear_background(
        eos_3d, gl.phi_init, taus, box, use_two_thirds_dealias=False, regulate_halo=True, hypervisc_strength=0.08
    )
    res = compute_3d_savchuk_g2_correlator(
        eos_3d, bg, taus, gl, box, n_etap_bins=5, m_max=3, T_freezeout_cut=0.72,
        sigma0_eta_list=(2.0, 4.0, 8.0), target_alice_dN_deta=1601.0, hypervisc_strength=0.08,
    )
    mid = len(res["deta_grid"]) // 2
    g2_s2 = res["by_sigma0"][2.0]["g2_deta_net"][mid]
    g2_s4 = res["by_sigma0"][4.0]["g2_deta_net"][mid]
    g2_s8 = res["by_sigma0"][8.0]["g2_deta_net"][mid]
    assert g2_s8 > g2_s4 > g2_s2
    assert res["g2_deta_kapusta_plus_decay"][mid] > 0.0
    assert jnp.all(jnp.isfinite(res["by_sigma0"][4.0]["surface_full_2d"]))






def test_3d_electric_charge_diffusion_and_d_measure():
    """Verify 4pi charge conservation, Pratt-Kapusta FDT identity, and QGP vs HG D(Delta eta) suppression."""
    import numpy as np
    from spectralhydro import (
        ALICE_276TEV_D_MEASURE_DATA,
        adjoint_charge_diffusion_variances,
        compute_3d_electric_charge_d_measure,
    )

    assert len(ALICE_276TEV_D_MEASURE_DATA["delta_eta"]) == 8
    eos_q = TransportEOS.lattice_qcd(eta_over_s=0.20, eps_reg=0.22)
    grid, box = (14, 14, 24), (36.0, 36.0, 10.0)
    dV = (box[0] / grid[0]) * (box[1] / grid[1]) * (box[2] / grid[2])
    gl = optical_glauber_pbpb_3d(3.0, grid, box, eos=eos_q, kappa_eps=50.0, eps_floor=0.25, nucleon_smearing_fm=1.1, dtype=jnp.float32)
    taus = jnp.linspace(0.6, 2.6, 49, dtype=jnp.float32)
    bg = evolve_nonlinear_background(eos_q, gl.phi_init, taus, box, False, True, 0.04)

    # 1. Constant 4pi weight w_Q == dV must stay invariant under backward adjoint (total charge conservation)
    w_one = jnp.full((1,) + grid, dV, dtype=jnp.float32)
    _, cov_k_one, g0_one = adjoint_charge_diffusion_variances(eos_q, bg, taus, w_one, box, two_pi_T_Dq=2.0)
    assert float(jnp.max(jnp.abs(g0_one[0, ..., 0] / dV - 1.0))) < 1e-5
    assert float(jnp.abs(cov_k_one[0, 0])) < 1e-8

    # 2. QGP/lQCD D^corr(Delta eta) is suppressed below Hadron Gas and Pratt agrees closely with Kapusta-FDT
    res_lqcd = compute_3d_electric_charge_d_measure(
        eos_q, bg, taus, box, eta_cuts=(0.2, 0.5, 0.8), two_pi_T_Dq=2.0, T_kin_mev=0.0, omega_mode="lqcd", hypervisc_strength=0.008
    )
    res_hg = compute_3d_electric_charge_d_measure(
        eos_q, bg, taus, box, eta_cuts=(0.2, 0.5, 0.8), two_pi_T_Dq=2.0, T_kin_mev=0.0, omega_mode="hg", hypervisc_strength=0.008
    )
    assert np.all(res_lqcd["D_corr_pratt"] < res_hg["D_corr_pratt"])
    assert 3.0 < res_lqcd["D_corr_pratt"][0] < 3.9
    assert res_lqcd["D_corr_pratt"][0] > res_lqcd["D_corr_pratt"][1] > res_lqcd["D_corr_pratt"][2]
    assert np.max(np.abs(res_lqcd["D_pratt"] - res_lqcd["D_kapusta"])) < 0.08

    # 3. Two-Gaussian limits: sigma_2 -> 0 recovers 1-Gauss QGP; sigma_2 == sigma_1 recovers 1-Gauss HRG
    from spectralhydro import compute_two_gaussian_d_measure
    g2_qgp_lim = compute_two_gaussian_d_measure(eos_q, bg[-1], 2.6, box, eta_cuts=(0.2, 0.5, 0.8), omega_qgp=0.42, omega_hg=1.10, sigma_wide_eta=2.5, sigma_narrow_eta=0.0, T_kin_mev=0.0, precomputed_acceptance=res_lqcd["acceptance_cache"])
    g1_qgp_ref = compute_two_gaussian_d_measure(eos_q, bg[-1], 2.6, box, eta_cuts=(0.2, 0.5, 0.8), omega_qgp=0.42, omega_hg=0.42, sigma_wide_eta=2.5, sigma_narrow_eta=2.5, T_kin_mev=0.0, precomputed_acceptance=res_lqcd["acceptance_cache"])
    g2_mid = compute_two_gaussian_d_measure(eos_q, bg[-1], 2.6, box, eta_cuts=(0.2, 0.5, 0.8), omega_qgp=0.42, omega_hg=1.10, sigma_wide_eta=2.5, sigma_narrow_eta=0.52, T_kin_mev=0.0, precomputed_acceptance=res_lqcd["acceptance_cache"])
    g1_hrg_ref = compute_two_gaussian_d_measure(eos_q, bg[-1], 2.6, box, eta_cuts=(0.2, 0.5, 0.8), omega_qgp=1.10, omega_hg=1.10, sigma_wide_eta=2.5, sigma_narrow_eta=2.5, T_kin_mev=0.0, precomputed_acceptance=res_lqcd["acceptance_cache"])
    assert np.allclose(g2_qgp_lim["D_two_gauss"], g1_qgp_ref["D_two_gauss"], atol=1e-12)
    assert np.all((g1_qgp_ref["D_two_gauss"] < g2_mid["D_two_gauss"]) & (g2_mid["D_two_gauss"] < g1_hrg_ref["D_two_gauss"]))



def test_forward_langevin_mc_matches_charge_backward_adjoint():
    """Verify backward-adjoint D(Delta eta) matches independent forward stochastic Cattaneo Langevin MC."""
    import numpy as np
    from spectralhydro import adjoint_charge_diffusion_variances
    from spectralhydro.charge_diffusion import _charge_diffusion_rhs, _charge_transport_fields, _etd_phi12
    from spectralhydro.inhomogeneous import make_spectral_wavenumbers_and_filter, spectral_filter_field

    eos = TransportEOS.lattice_qcd(eta_over_s=0.22, eps_reg=0.22)
    grid, box = (8, 8, 12), (32.0, 32.0, 10.0)
    nx, ny, neta = grid
    dV = (box[0] / nx) * (box[1] / ny) * (box[2] / neta)
    gl = optical_glauber_pbpb_3d(2.8, grid, box, eos=eos, kappa_eps=60.0, eps_floor=0.24, nucleon_smearing_fm=1.6, dtype=jnp.float64)
    taus = jnp.linspace(0.6, 2.4, 37, dtype=jnp.float64)
    bg = evolve_nonlinear_background(eos, gl.phi_init, taus, box, False, True, 0.01)

    eta_1d = jnp.linspace(-5.0, 5.0, neta, endpoint=False, dtype=jnp.float64)
    w_obs = jnp.broadcast_to((dV * jnp.exp(-(eta_1d ** 2) / 0.8))[None, None, None, :], (1,) + grid)
    _, cov_kap, g0_b = adjoint_charge_diffusion_variances(eos, bg, taus, w_obs, box, two_pi_T_Dq=2.3, c_tau_q=2.0, hypervisc_strength=0.01)

    Xq0, _, _, tq0, kq0, gm0, _, _, _, _ = _charge_transport_fields(eos, bg[0], taus[0], 2.3, 2.0, 6.7, 1.67, 0.69, "lqcd", 0.36)
    var_j0 = kq0 / (taus[0] * gm0 * tq0 * dV)
    var_adj = float(jnp.sum((Xq0 / dV) * (g0_b[0, ..., 0] ** 2)) + jnp.sum(var_j0[..., None] * (g0_b[0, ..., 1:4] ** 2)) + cov_kap[0, 0])

    kx, ky, keta, mask = make_spectral_wavenumbers_and_filter(grid, box, False, 0.01, jnp.float64)
    n_ev = 1536
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(77), 3)
    psi0 = jnp.concatenate([
        jax.random.normal(k1, (n_ev, nx, ny, neta, 1), dtype=jnp.float64) * jnp.sqrt(Xq0 / dV)[None, ..., None],
        jax.random.normal(k2, (n_ev, nx, ny, neta, 3), dtype=jnp.float64) * jnp.sqrt(var_j0)[None, ..., None],
    ], axis=-1)

    def fstep(carry, sd):
        ps, rk = carry
        t0, t1, b0, b1 = sd
        dt, tm, bm = t1 - t0, 0.5 * (t0 + t1), 0.5 * (b0 + b1)
        rk, sk = jax.random.split(rk)
        X0, _, _, tq0s, kq0s, gm0s, vx0, vy0, ve0, _ = _charge_transport_fields(eos, b0, t0, 2.3, 2.0, 6.7, 1.67, 0.69, "lqcd", 0.36)
        X1, _, _, tq1s, kq1s, gm1s, vx1, vy1, ve1, _ = _charge_transport_fields(eos, b1, t1, 2.3, 2.0, 6.7, 1.67, 0.69, "lqcd", 0.36)
        _, _, _, tqm, kqm, gmm, _, _, _, _ = _charge_transport_fields(eos, bm, tm, 2.3, 2.0, 6.7, 1.67, 0.69, "lqcd", 0.36)
        D0 = jnp.stack([jnp.zeros_like(tq0s), 1.0 / (gm0s * tq0s), 1.0 / (gm0s * tq0s), 1.0 / (gm0s * tq0s)], axis=-1)
        E, p1, p2 = _etd_phi12(D0 * dt)
        def det(p):
            N0 = _charge_diffusion_rhs(p, t0, X0, tq0s, kq0s, gm0s, vx0, vy0, ve0, kx, ky, keta, mask) + D0 * p
            p_s = spectral_filter_field(E * p + dt * p1 * N0, mask)
            N1 = _charge_diffusion_rhs(p_s, t1, X1, tq1s, kq1s, gm1s, vx1, vy1, ve1, kx, ky, keta, mask) + D0 * p_s
            return spectral_filter_field(p_s + dt * p2 * (N1 - N0), mask)
        vj = (2.0 * kqm * dt) / (tm * (gmm ** 2) * (tqm ** 2) * dV)
        xi = jax.random.normal(sk, (n_ev, nx, ny, neta, 3), dtype=jnp.float64) * jnp.sqrt(vj)[None, ..., None]
        nf = jax.vmap(lambda f: spectral_filter_field(f, mask))(jnp.concatenate([jnp.zeros((n_ev, nx, ny, neta, 1), dtype=jnp.float64), xi], axis=-1))
        return (jax.vmap(det)(ps) + nf, rk), None

    (psi_f, _), _ = jax.lax.scan(fstep, (psi0, k3), (taus[:-1], taus[1:], bg[:-1], bg[1:]))
    wf = spectral_filter_field(w_obs[0], mask)
    var_mc = float(np.var(np.asarray(jnp.sum(psi_f[..., 0] * wf[None, ...], axis=(1, 2, 3))), ddof=1))
    assert abs(var_mc - var_adj) / var_adj < 0.08
