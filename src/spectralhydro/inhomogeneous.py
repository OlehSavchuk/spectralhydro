"""3+1D Inhomogeneous Milne Israel-Stewart Pseudo-Spectral Solver on GPU (cuFFT + jvp/vjp).

Handles spatially & temporally varying 3+1D background solutions Phi_0(tau, x, y, eta_s):
  - Exact nonlinear 3+1D Milne quasilinear Israel-Stewart operator in LRF shear variables
  - Smooth Orszag 2/3 spectral dealiasing + Hou-Li exponential filter
  - ETD2RK (2nd-order Exponential Time Differencing) handling stiff 1/tau_pi relaxation
  - Exact forward linearized propagator via `jax.jvp` + `jax.vmap`
  - Exact backward adjoint Green's function via `jax.vjp` + `jax.vmap`
  - Compressed spectral-subspace Green's matrix G_{mn}(tau_1, tau_2) and Randomized Low-Rank SVD

Prognostic 10-field primitive/LRF state Phi(tau, x, y, eta_s) of shape (Nx, Ny, Neta, 10):
    0: eps       (LRF energy density)
    1..3: u^x, u^y, u^eta  (spatial Milne tetrad components of 4-velocity u^{\\hat{a}})
    4: Pi        (bulk viscous pressure)
    5..9: pi_0..pi_4 (5 orthonormal symmetric traceless LRF shear components along T_0..T_4)
"""

from __future__ import annotations

from functools import partial
import jax
import jax.numpy as jnp

from spectralhydro.basis import (
    canonical_lorentz_boost,
    coeffs_to_shear_3x3,
    get_traceless_basis,
    shear_3x3_to_coeffs,
)
from spectralhydro.eos import TransportEOS


def make_spectral_wavenumbers_and_filter(
    grid_shape: tuple[int, int, int],
    box_lengths: tuple[float, float, float],
    use_two_thirds_dealias: bool = True,
    hypervisc_strength: float = 0.0,
    dtype=jnp.float64,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build 3D rfftn wavenumber grids (kx, ky, keta) and smooth spectral dealiasing mask."""
    nx, ny, neta = grid_shape
    lx, ly, leta = box_lengths
    dx, dy, deta = lx / nx, ly / ny, leta / neta

    kx = (2.0 * jnp.pi * jnp.fft.fftfreq(nx, d=dx)).astype(dtype)
    ky = (2.0 * jnp.pi * jnp.fft.fftfreq(ny, d=dy)).astype(dtype)
    keta = (2.0 * jnp.pi * jnp.fft.rfftfreq(neta, d=deta)).astype(dtype)

    kx_3d, ky_3d, keta_3d = jnp.meshgrid(kx, ky, keta, indexing="ij")

    # Normalized frequencies in [0, 1] relative to Nyquist
    fx = jnp.abs(jnp.fft.fftfreq(nx)) * 2.0
    fy = jnp.abs(jnp.fft.fftfreq(ny)) * 2.0
    feta = jnp.abs(jnp.fft.rfftfreq(neta)) * 2.0
    fx_3d, fy_3d, feta_3d = jnp.meshgrid(fx, fy, feta, indexing="ij")

    if use_two_thirds_dealias:
        mask = (
            (fx_3d <= (2.0 / 3.0 + 1e-6))
            & (fy_3d <= (2.0 / 3.0 + 1e-6))
            & (feta_3d <= (2.0 / 3.0 + 1e-6))
        ).astype(dtype)
    else:
        r_max = jnp.maximum(jnp.maximum(fx_3d, fy_3d), feta_3d)
        r_sq = fx_3d ** 2 + fy_3d ** 2 + feta_3d ** 2
        mask = jnp.exp(-36.0 * (r_max ** 36) - hypervisc_strength * (r_sq ** 3)).astype(dtype)

    return kx_3d, ky_3d, keta_3d, mask


def spectral_spatial_gradients(
    field: jax.Array,
    kx: jax.Array,
    ky: jax.Array,
    keta: jax.Array,
    dealias_mask: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute (d_x, d_y, d_{eta_s}) of real field (Nx, Ny, Neta, ...) via 3D cuFFT."""
    nx, ny, neta = field.shape[:3]
    extra = (None,) * (field.ndim - 3)
    f_hat = jnp.fft.rfftn(field, axes=(0, 1, 2)) * dealias_mask[(...,) + extra]

    ikx = (1j * kx)[(...,) + extra]
    iky = (1j * ky)[(...,) + extra]
    ike = (1j * keta)[(...,) + extra]

    df_dx = jnp.fft.irfftn(ikx * f_hat, s=(nx, ny, neta), axes=(0, 1, 2))
    df_dy = jnp.fft.irfftn(iky * f_hat, s=(nx, ny, neta), axes=(0, 1, 2))
    df_deta = jnp.fft.irfftn(ike * f_hat, s=(nx, ny, neta), axes=(0, 1, 2))
    return df_dx, df_dy, df_deta


def spectral_filter_field(field: jax.Array, dealias_mask: jax.Array) -> jax.Array:
    """Apply spectral dealiasing/smoothing mask to a real field (Nx, Ny, Neta, ...)."""
    nx, ny, neta = field.shape[:3]
    extra = (None,) * (field.ndim - 3)
    f_hat = jnp.fft.rfftn(field, axes=(0, 1, 2)) * dealias_mask[(...,) + extra]
    return jnp.fft.irfftn(f_hat, s=(nx, ny, neta), axes=(0, 1, 2))


def stress_energy_tetrad_point(eos: TransportEOS, phi: jax.Array) -> jax.Array:
    """Compute 4x4 symmetric Milne tetrad stress-energy tensor T^{\\hat{a}\\hat{b}} at one point."""
    eps_raw = phi[0]
    eps_s = eos.regularize_eps(eps_raw)
    u_sp = phi[1:4]
    Pi = phi[4]
    pi_c = phi[5:10]

    p_raw = eos.pressure(eps_raw)
    p_s = eos.pressure(eps_s)
    # Smoothly bound bulk pressure in dilute halo so effective enthalpy w_eff > 0 everywhere
    Pi_eff = jnp.tanh(Pi / jnp.maximum(0.8 * p_s, 1e-6)) * jnp.maximum(0.8 * p_s, 1e-6)
    w_eff = eps_s + p_s + Pi_eff

    u2 = jnp.sum(u_sp * u_sp)
    gamma = jnp.sqrt(1.0 + u2)

    lam_up, _ = canonical_lorentz_boost(u_sp)  # (4, 3)
    pi_lrf = coeffs_to_shear_3x3(pi_c)  # (3, 3)
    pi_tetrad = lam_up @ pi_lrf @ lam_up.T  # (4, 4)

    # Exact identity: w*gamma^2 - p_eff == eps + w*|u|^2. Keeping linear eps_raw + p_raw on the
    # rest-frame diagonal ensures dT^{\tau\tau}/deps_raw >= 1 everywhere (never singular in halo!)
    p_diag = p_raw + Pi
    T00 = eps_raw + w_eff * u2 + pi_tetrad[0, 0]
    T0i = w_eff * gamma * u_sp + pi_tetrad[0, 1:]
    Tij = w_eff * (u_sp[:, None] * u_sp[None, :]) + p_diag * jnp.eye(3, dtype=phi.dtype) + pi_tetrad[1:, 1:]

    row0 = jnp.concatenate([T00[None], T0i], axis=0)[None, :]
    rows_i = jnp.concatenate([T0i[:, None], Tij], axis=1)
    return jnp.concatenate([row0, rows_i], axis=0)


def _pointwise_quasilinear_matrix_and_rhs(
    eos: TransportEOS,
    tau: jax.Array,
    phi: jax.Array,
    dphi_dx: jax.Array,
    dphi_dy: jax.Array,
    dphi_deta: jax.Array,
    dTx_dx_row: jax.Array,
    dTy_dy_row: jax.Array,
    dTeta_deta_row: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Build exact 10x10 pointwise quasilinear matrix E(phi) and spatial RHS R(phi, grad phi)."""
    eps_raw = phi[0]
    eps = eos.regularize_eps(eps_raw)
    deps_reg = jax.grad(eos.regularize_eps)(eps_raw)
    u_sp = phi[1:4]
    Pi = phi[4]
    pi_c = phi[5:10]

    gamma = jnp.sqrt(1.0 + jnp.sum(u_sp * u_sp))
    v_sp = u_sp / gamma
    inv_tau = 1.0 / tau

    eta = eos.eta(eps)
    tau_pi = eos.tau_pi(eps)
    delta_pipi = eos.delta_pipi(eps)
    zeta = eos.zeta(eps)
    tau_Pi = eos.tau_Pi(eps)
    delta_PiPi = eos.delta_PiPi(eps)

    # 1. Conservation equations: (dT^{\tau b}/dphi) @ dphi_dtau = rhs_cons (4,)
    T_ab = stress_energy_tetrad_point(eos, phi)
    p_s = eos.pressure(eps)
    cs2 = eos.cs2(eps)
    p_cap = jnp.maximum(0.8 * p_s, 1e-6)
    sech2_Pi = 1.0 / (jnp.cosh(Pi / p_cap) ** 2)
    th_Pi = jnp.tanh(Pi / p_cap)
    Pi_eff = th_Pi * p_cap
    dPieff_dPi = sech2_Pi
    dPieff_deps = deps_reg * 0.8 * cs2 * (th_Pi - (Pi / p_cap) * sech2_Pi)

    w = eps + p_s + Pi_eff
    dw_deps = deps_reg * (1.0 + cs2) + dPieff_deps
    u2 = jnp.sum(u_sp * u_sp)
    denom = 1.0 + gamma
    basis = get_traceless_basis().astype(phi.dtype)  # (5, 3, 3)
    pi_lrf = coeffs_to_shear_3x3(pi_c)  # (3, 3)
    m_vec = pi_lrf @ u_sp  # (3,)
    q_scal = jnp.dot(u_sp, m_vec)
    Tu = jnp.einsum("aij,j->ai", basis, u_sp)  # (5, 3)
    uTu = jnp.einsum("i,ai->a", u_sp, Tu)  # (5,)

    # Closed-form 4x10 Jacobian J_T = d(T^{\tau b})/dphi (exact derivative of stress_energy_tetrad_point!)
    J_T0 = jnp.concatenate(
        [
            (1.0 + dw_deps * u2)[None],
            2.0 * (w * u_sp + m_vec),
            (dPieff_dPi * u2)[None],
            uTu,
        ]
    )[None, :]  # (1, 10)

    eye3 = jnp.eye(3, dtype=phi.dtype)
    dTi_deps = (dw_deps * gamma * u_sp)[:, None]  # (3, 1)
    dTi_du = (
        w * (gamma * eye3 + u_sp[:, None] * v_sp[None, :])
        + pi_lrf
        + (q_scal / denom) * eye3
        + u_sp[:, None] * ((2.0 * m_vec) / denom - (q_scal * v_sp) / (denom ** 2))[None, :]
    )  # (3, 3)
    dTi_dPi = (dPieff_dPi * gamma * u_sp)[:, None]  # (3, 1)
    dTi_dpi = Tu.T + (u_sp[:, None] * uTu[None, :]) / denom  # (3, 5)
    J_Ti = jnp.concatenate([dTi_deps, dTi_du, dTi_dPi, dTi_dpi], axis=1)  # (3, 10)
    J_T = jnp.concatenate([J_T0, J_Ti], axis=0)  # (4, 10)

    milne_geom = jnp.stack(
        [
            inv_tau * (T_ab[0, 0] + T_ab[3, 3]),
            inv_tau * T_ab[0, 1],
            inv_tau * T_ab[0, 2],
            2.0 * inv_tau * T_ab[0, 3],
        ]
    )
    rhs_cons = -(dTx_dx_row + dTy_dy_row + inv_tau * dTeta_deta_row + milne_geom)  # (4,)

    # Spatial gradients of u_sp (3 components) along e_x, e_y, e_eta = (1/tau) d_{eta_s}
    du_dx = dphi_dx[1:4]
    du_dy = dphi_dy[1:4]
    du_de = inv_tau * dphi_deta[1:4]

    dgamma_dx = jnp.dot(v_sp, du_dx)
    dgamma_dy = jnp.dot(v_sp, du_dy)
    dgamma_de = jnp.dot(v_sp, du_de)

    # Spatial part of W_{\hat{a}\hat{b}} = D_{\hat{a}} u_{\hat{b}} (with d_tau u = 0)
    z1 = jnp.asarray(0.0, dtype=phi.dtype)
    W_sp = jnp.stack(
        [
            jnp.stack([z1, z1, z1, z1]),
            jnp.concatenate([(-dgamma_dx)[None], du_dx]),
            jnp.concatenate([(-dgamma_dy)[None], du_dy]),
            jnp.concatenate([(-(dgamma_de + inv_tau * u_sp[2]))[None], du_de + jnp.array([0.0, 0.0, inv_tau * gamma], dtype=phi.dtype)]),
        ],
        axis=0,
    )  # (4, 4)

    theta_sp = du_dx[0] + du_dy[1] + du_de[2] + inv_tau * gamma

    lam_up, _ = canonical_lorentz_boost(u_sp)  # (4, 3) -> Lambda^{\hat{c}}_{\ \tilde{i}} = Lambda^{\hat{c}\tilde{i}}
    W_sym_sp = 0.5 * (W_sp + W_sp.T)
    sigma_lrf_sp = lam_up.T @ W_sym_sp @ lam_up  # (3, 3), trace subtracted automatically by shear_3x3_to_coeffs
    sigma_c_sp = shear_3x3_to_coeffs(sigma_lrf_sp)  # (5,)

    # Advection (v . grad) on Pi and pi_c
    v_grad_Pi = v_sp[0] * dphi_dx[4] + v_sp[1] * dphi_dy[4] + v_sp[2] * inv_tau * dphi_deta[4]
    v_grad_pi = (
        v_sp[0] * dphi_dx[5:10]
        + v_sp[1] * dphi_dy[5:10]
        + v_sp[2] * inv_tau * dphi_deta[5:10]
    )

    # Spatial part of Thomas-Wigner + Milne LRF spin rotation (1/gamma) Omega^{\tilde{i}}_{\ \tilde{k}}
    v_grad_u = v_sp[0] * du_dx + v_sp[1] * du_dy + v_sp[2] * du_de  # (1/gamma) (u^e e_e u^i)_sp
    omega_sp = (v_grad_u[:, None] * u_sp[None, :] - u_sp[:, None] * v_grad_u[None, :]) / denom
    e_eta_vec = jnp.array([0.0, 0.0, 1.0], dtype=phi.dtype)
    omega_milne = (v_sp[2] * inv_tau) * (
        e_eta_vec[:, None] * u_sp[None, :] - u_sp[:, None] * e_eta_vec[None, :]
    )
    omega_tot_sp = omega_sp + omega_milne  # (3, 3) antisymmetric
    comm_sp = omega_tot_sp @ pi_lrf + pi_lrf @ omega_tot_sp.T
    comm_c_sp = shear_3x3_to_coeffs(comm_sp)  # (5,)

    # 2. Bulk equation row (index 4)
    c_Pi_u = ((zeta + delta_PiPi * Pi) / (tau_Pi * gamma)) * v_sp  # (3,)
    rhs_Pi = -v_grad_Pi - (Pi + (zeta + delta_PiPi * Pi) * theta_sp) / (tau_Pi * gamma)

    # 3. Shear equations rows (indices 5..9) and coupling to d_tau u
    def shear_du_coupling(u_dot: jax.Array) -> jax.Array:
        """Terms in LRF shear equation proportional to d_tau u."""
        u_dot_u = jnp.dot(u_sp, u_dot)
        sigma_time = 0.5 * (u_sp[:, None] * u_dot[None, :] + u_dot[:, None] * u_sp[None, :]) - (
            u_dot_u / (gamma * denom)
        ) * (u_sp[:, None] * u_sp[None, :])
        sigma_time_c = jnp.einsum("ij,aij->a", sigma_time, basis)

        omega_time = (u_dot[:, None] * u_sp[None, :] - u_sp[:, None] * u_dot[None, :]) / denom
        comm_time = omega_time @ pi_lrf + pi_lrf @ omega_time.T
        comm_time_c = jnp.einsum("ij,aij->a", comm_time, basis)

        theta_time = jnp.dot(v_sp, u_dot)
        return (
            comm_time_c
            + (delta_pipi * theta_time / (tau_pi * gamma)) * pi_c
            + (2.0 * eta / (tau_pi * gamma)) * sigma_time_c
        )

    # Evaluate linear map shear_du_coupling on I_3 to get exact (5, 3) matrix
    C_pi_u = jax.vmap(shear_du_coupling, in_axes=0, out_axes=1)(eye3)  # (5, 3)

    rhs_pi = (
        -v_grad_pi
        - comm_c_sp
        - ((1.0 + delta_pipi * theta_sp) * pi_c + 2.0 * eta * sigma_c_sp) / (tau_pi * gamma)
    )

    # Assemble 10x10 local quasilinear matrix E
    z1_row = jnp.zeros((1,), dtype=phi.dtype)
    z5_row = jnp.zeros((5,), dtype=phi.dtype)
    row_Pi = jnp.concatenate([z1_row, c_Pi_u, jnp.ones((1,), dtype=phi.dtype), z5_row])[None, :]

    z51 = jnp.zeros((5, 1), dtype=phi.dtype)
    eye5 = jnp.eye(5, dtype=phi.dtype)
    rows_pi = jnp.concatenate([z51, C_pi_u, z51, eye5], axis=1)  # (5, 10)

    E_mat = jnp.concatenate([J_T, row_Pi, rows_pi], axis=0)  # (10, 10)
    rhs_all = jnp.concatenate([rhs_cons, rhs_Pi[None], rhs_pi], axis=0)  # (10,)
    return E_mat, rhs_all


def _pointwise_quasilinear_rhs(
    eos: TransportEOS,
    tau: jax.Array,
    phi: jax.Array,
    dphi_dx: jax.Array,
    dphi_dy: jax.Array,
    dphi_deta: jax.Array,
    dTx_dx_row: jax.Array,
    dTy_dy_row: jax.Array,
    dTeta_deta_row: jax.Array,
) -> jax.Array:
    """Solve exact 10x10 pointwise quasilinear system E(phi) dphi/dtau = R at one spatial point."""
    E_mat, rhs_all = _pointwise_quasilinear_matrix_and_rhs(
        eos, tau, phi, dphi_dx, dphi_dy, dphi_deta, dTx_dx_row, dTy_dy_row, dTeta_deta_row
    )
    return jnp.linalg.solve(E_mat, rhs_all)


def pointwise_noise_coupling_and_variance(
    eos: TransportEOS,
    tau: jax.Array,
    phi: jax.Array,
    T_cut: float = 0.0,
    T_width: float = 0.05,
) -> tuple[jax.Array, jax.Array]:
    """Compute energy-momentum-conserving noise matrix B(phi) (10, 6) and LRF FDT rates q_6 (6,).

    Enforces delta T^{\\hat{\\tau}\\hat{b}}_{noise} == 0 identically at arbitrary 3D velocity u != 0
    by solving E(phi) B = [0_{4x6}; diag(1/(tau_Pi*gamma), 1/(tau_pi*gamma)*I_5)].
    """
    z10 = jnp.zeros_like(phi)
    z4 = jnp.zeros((4,), dtype=phi.dtype)
    E_mat, _ = _pointwise_quasilinear_matrix_and_rhs(
        eos, tau, phi, z10, z10, z10, z4, z4, z4
    )
    eps = phi[0]
    u_sp = phi[1:4]
    gamma = jnp.sqrt(1.0 + jnp.sum(u_sp * u_sp))

    T = eos.temperature(eps)
    eta = eos.eta(eps)
    tau_pi = eos.tau_pi(eps)
    zeta = eos.zeta(eps)
    tau_Pi = eos.tau_Pi(eps)

    b_raw_diag = jnp.stack(
        [
            1.0 / (tau_Pi * gamma),
            1.0 / (tau_pi * gamma),
            1.0 / (tau_pi * gamma),
            1.0 / (tau_pi * gamma),
            1.0 / (tau_pi * gamma),
            1.0 / (tau_pi * gamma),
        ]
    )
    rhs_B = jnp.concatenate(
        [jnp.zeros((4, 6), dtype=phi.dtype), jnp.diag(b_raw_diag)], axis=0
    )  # (10, 6)
    B_mat = jnp.linalg.solve(E_mat, rhs_B)  # (10, 6)

    # Smooth thermal cutoff switch suppresses vacuum-halo regulator noise when T_cut > 0
    fluid_mask = jnp.where(
        T_cut > 0.0, 0.5 * (1.0 + jnp.tanh((T - T_cut) / T_width)), 1.0
    )
    pref = (T / tau) * fluid_mask
    q_Pi = pref * 2.0 * zeta
    q_pi = pref * 4.0 * eta
    q_6 = jnp.stack([q_Pi, q_pi, q_pi, q_pi, q_pi, q_pi])
    return B_mat, q_6


def nonlinear_milne_rhs(
    eos: TransportEOS,
    phi_field: jax.Array,
    tau: jax.Array,
    kx: jax.Array,
    ky: jax.Array,
    keta: jax.Array,
    dealias_mask: jax.Array,
) -> jax.Array:
    """Compute full 3+1D pseudo-spectral nonlinear Israel-Stewart RHS dPhi/dtau on GPU."""
    nx, ny, neta = phi_field.shape[:3]
    n_pts = nx * ny * neta
    phi_flat = phi_field.reshape(n_pts, 10)

    # Single flat vmap across all 3D points keeps XLA compile fast & GPU occupancy high
    T_field = jax.vmap(lambda p: stress_energy_tetrad_point(eos, p))(phi_flat).reshape(
        nx, ny, neta, 4, 4
    )

    m_exp = dealias_mask[..., None]
    Tx_hat = jnp.fft.rfftn(T_field[..., 1, :], axes=(0, 1, 2)) * m_exp
    Ty_hat = jnp.fft.rfftn(T_field[..., 2, :], axes=(0, 1, 2)) * m_exp
    Te_hat = jnp.fft.rfftn(T_field[..., 3, :], axes=(0, 1, 2)) * m_exp

    dTx_dx = jnp.fft.irfftn((1j * kx)[..., None] * Tx_hat, s=(nx, ny, neta), axes=(0, 1, 2))
    dTy_dy = jnp.fft.irfftn((1j * ky)[..., None] * Ty_hat, s=(nx, ny, neta), axes=(0, 1, 2))
    dTe_de = jnp.fft.irfftn((1j * keta)[..., None] * Te_hat, s=(nx, ny, neta), axes=(0, 1, 2))

    dphi_dx, dphi_dy, dphi_deta = spectral_spatial_gradients(
        phi_field, kx, ky, keta, dealias_mask
    )

    rhs_flat = jax.vmap(
        lambda p, px, py, pe, fx, fy, fe: _pointwise_quasilinear_rhs(
            eos, tau, p, px, py, pe, fx, fy, fe
        )
    )(
        phi_flat,
        dphi_dx.reshape(n_pts, 10),
        dphi_dy.reshape(n_pts, 10),
        dphi_deta.reshape(n_pts, 10),
        dTx_dx.reshape(n_pts, 4),
        dTy_dy.reshape(n_pts, 4),
        dTe_de.reshape(n_pts, 4),
    )
    return spectral_filter_field(rhs_flat.reshape(nx, ny, neta, 10), dealias_mask)


def _stiff_relaxation_rates(eos: TransportEOS, phi_bg: jax.Array, tau: jax.Array) -> jax.Array:
    """Pointwise diagonal stiff damping rate D_stiff(phi_bg, tau) of shape (..., 10)."""
    eps = phi_bg[..., 0]
    u_sp = phi_bg[..., 1:4]
    gamma = jnp.sqrt(1.0 + jnp.sum(u_sp * u_sp, axis=-1))
    inv_tau = 1.0 / tau

    tau_pi = eos.tau_pi(eps)
    delta_pipi = eos.delta_pipi(eps)
    tau_Pi = eos.tau_Pi(eps)
    delta_PiPi = eos.delta_PiPi(eps)

    g_pi = (1.0 + delta_pipi * inv_tau * gamma) / (tau_pi * gamma)
    g_Pi = (1.0 + delta_PiPi * inv_tau * gamma) / (tau_Pi * gamma)
    z = jnp.zeros_like(eps)

    return jnp.stack([z, z, z, z, g_Pi, g_pi, g_pi, g_pi, g_pi, g_pi], axis=-1)


def _etd_phi_functions(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Safely evaluate E = exp(-x), phi1 = (1 - E)/x, phi2 = (1 - phi1)/x without 0/0 at x=0."""
    E = jnp.exp(-x)
    small = jnp.abs(x) < 1e-4
    x_safe = jnp.where(small, 1.0, x)
    phi1 = jnp.where(small, 1.0 - 0.5 * x + (x ** 2) / 6.0 - (x ** 3) / 24.0, (1.0 - E) / x_safe)
    phi2 = jnp.where(
        small, 0.5 - x / 6.0 + (x ** 2) / 24.0 - (x ** 3) / 120.0, (1.0 - phi1) / x_safe
    )
    return E, phi1, phi2


def _c_inf_ceiling(val: jax.Array, vmax: jax.Array | float, delta: jax.Array | float) -> jax.Array:
    """C-infinity upper ceiling equal to `val` for val << vmax - delta and `vmax` for val >> vmax."""
    return vmax - delta * jax.nn.softplus((vmax - val) / delta)


def _regulate_nonlinear_halo(eos: TransportEOS, phi: jax.Array) -> jax.Array:
    """Keep eps >= eps_reg and bound dilute-halo velocity/shear with zero drag in the QGP core."""
    eps_s = eos.regularize_eps(phi[..., 0])
    w_s = eps_s + eos.pressure(eps_s)

    u_sp = phi[..., 1:4]
    u_norm = jnp.sqrt(jnp.sum(u_sp * u_sp, axis=-1, keepdims=True) + 1e-12)
    u_eff = _c_inf_ceiling(u_norm, 1.55, 0.12)
    u_reg = u_sp * (u_eff / u_norm)

    pi_c = phi[..., 5:10]
    pi_norm = jnp.sqrt(jnp.sum(pi_c * pi_c, axis=-1, keepdims=True) + 1e-12)
    max_pi = 0.58 * w_s[..., None]
    delta_pi = jnp.maximum(0.06 * w_s[..., None], 1e-6)
    pi_eff = _c_inf_ceiling(pi_norm, max_pi, delta_pi)
    pi_reg = pi_c * (pi_eff / pi_norm)
    return phi.at[..., 0].set(eps_s).at[..., 1:4].set(u_reg).at[..., 5:10].set(pi_reg)


@partial(jax.jit, static_argnames=("use_two_thirds_dealias", "regulate_halo"))
def evolve_nonlinear_background(
    eos: TransportEOS,
    phi_init: jax.Array,
    tau_grid: jax.Array,
    box_lengths: tuple[float, float, float],
    use_two_thirds_dealias: bool = True,
    regulate_halo: bool = False,
    hypervisc_strength: float = 0.0,
) -> jax.Array:
    """Evolve a 3+1D inhomogeneous nonlinear background trajectory Phi_0(tau, x, y, eta_s) via ETD2RK.

    Args:
        eos: TransportEOS instance.
        phi_init: Initial 3D field of shape (Nx, Ny, Neta, 10).
        tau_grid: 1D proper-time array of shape (N_tau,).
        box_lengths: (Lx, Ly, Leta) in (fm, fm, dimensionless).
        use_two_thirds_dealias: Apply 2/3-rule spectral dealiasing.
        regulate_halo: Smoothly bound vacuum energy floor and halo inverse Reynolds number.
        hypervisc_strength: Optional 6th-order Nyquist shock filter strength for high-gradient Glauber runs.

    Returns:
        Background trajectory of shape (N_tau, Nx, Ny, Neta, 10).
    """
    grid_shape = phi_init.shape[:3]
    kx, ky, keta, mask = make_spectral_wavenumbers_and_filter(
        grid_shape, box_lengths, use_two_thirds_dealias, hypervisc_strength=hypervisc_strength, dtype=phi_init.dtype
    )
    phi0 = spectral_filter_field(phi_init, mask)

    def step_fn(phi_curr, taus):
        t0, t1 = taus[0], taus[1]
        dt = t1 - t0
        D0 = _stiff_relaxation_rates(eos, phi_curr, t0)
        E, phi1, phi2 = _etd_phi_functions(D0 * dt)

        rhs0 = nonlinear_milne_rhs(eos, phi_curr, t0, kx, ky, keta, mask)
        N0 = rhs0 + D0 * phi_curr

        phi_star = spectral_filter_field(E * phi_curr + dt * phi1 * N0, mask)
        if regulate_halo:
            phi_star = _regulate_nonlinear_halo(eos, phi_star)
        rhs1 = nonlinear_milne_rhs(eos, phi_star, t1, kx, ky, keta, mask)
        N1 = rhs1 + D0 * phi_star

        phi_next = spectral_filter_field(phi_star + dt * phi2 * (N1 - N0), mask)
        if regulate_halo:
            phi_next = _regulate_nonlinear_halo(eos, phi_next)
        return phi_next, phi_next

    tau_pairs = jnp.stack([tau_grid[:-1], tau_grid[1:]], axis=-1)
    _, traj = jax.lax.scan(step_fn, phi0, tau_pairs)
    return jnp.concatenate([phi0[None, ...], traj], axis=0)


@partial(jax.jit, static_argnames=("use_two_thirds_dealias",))
def linearized_forward_propagate_batch(
    eos: TransportEOS,
    bg_traj: jax.Array,
    tau_grid: jax.Array,
    dphi_init_batch: jax.Array,
    box_lengths: tuple[float, float, float],
    use_two_thirds_dealias: bool = True,
) -> jax.Array:
    """Propagate a batch of 3D perturbations forward around arbitrary 3+1D background Phi_0(tau, x).

    Uses exact Fréchet linearization (`jax.jvp`) of the 3+1D nonlinear Milne operator paired
    with ETD2RK stiff relaxation integration, vectorized across `B` columns on GPU via `jax.vmap`.

    Args:
        eos: TransportEOS instance.
        bg_traj: Background trajectory Phi_0 of shape (N_tau, Nx, Ny, Neta, 10)
            (or broadcastable Bjorken background of shape (N_tau, 1, 1, 1, 10)).
        tau_grid: Proper-time array of shape (N_tau,).
        dphi_init_batch: Batch of initial perturbations of shape (B, Nx, Ny, Neta, 10).
        box_lengths: (Lx, Ly, Leta).
        use_two_thirds_dealias: Apply 2/3 spectral dealiasing.

    Returns:
        Final propagated batch dPhi(tau_f) of shape (B, Nx, Ny, Neta, 10).
    """
    grid_shape = dphi_init_batch.shape[1:4]
    kx, ky, keta, mask = make_spectral_wavenumbers_and_filter(
        grid_shape, box_lengths, use_two_thirds_dealias, dtype=dphi_init_batch.dtype
    )

    bg_full = jnp.broadcast_to(bg_traj, (tau_grid.shape[0],) + grid_shape + (10,))

    def jvp_rhs(phi_bg, t, dphi):
        _, jvp_out = jax.jvp(
            lambda p: nonlinear_milne_rhs(eos, p, t, kx, ky, keta, mask),
            (phi_bg,),
            (dphi,),
        )
        return jvp_out

    vm_jvp = jax.vmap(jvp_rhs, in_axes=(None, None, 0))
    vm_filter = jax.vmap(lambda f: spectral_filter_field(f, mask))

    dphi0 = vm_filter(dphi_init_batch)

    def step_fn(dphi_curr, step_data):
        t0, t1, bg0, bg1 = step_data
        dt = t1 - t0
        D0 = _stiff_relaxation_rates(eos, bg0, t0)[None, ...]
        E, phi1, phi2 = _etd_phi_functions(D0 * dt)

        j0 = vm_jvp(bg0, t0, dphi_curr)
        N0 = j0 + D0 * dphi_curr

        dphi_star = vm_filter(E * dphi_curr + dt * phi1 * N0)
        j1 = vm_jvp(bg1, t1, dphi_star)
        N1 = j1 + D0 * dphi_star

        dphi_next = vm_filter(dphi_star + dt * phi2 * (N1 - N0))
        return dphi_next, None

    step_inputs = (tau_grid[:-1], tau_grid[1:], bg_full[:-1], bg_full[1:])
    dphi_final, _ = jax.lax.scan(step_fn, dphi0, step_inputs)
    return dphi_final


@partial(jax.jit, static_argnames=("use_two_thirds_dealias",))
def linearized_adjoint_trajectory_batch(
    eos: TransportEOS,
    bg_traj: jax.Array,
    tau_grid: jax.Array,
    obs_weights_batch: jax.Array,
    box_lengths: tuple[float, float, float],
    use_two_thirds_dealias: bool = True,
    hypervisc_strength: float = 0.0,
) -> jax.Array:
    """Propagate K observable weights backward from tau_f -> tau_0, recording full history g_a(tau_n)."""
    grid_shape = obs_weights_batch.shape[1:4]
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

    def backward_scan_step(g_next_batch, rev_step_data):
        t0, t1, bg0, bg1 = rev_step_data
        _, vjp_step = jax.vjp(
            lambda dp: single_etd_step(dp, t0, t1, bg0, bg1), zero_single
        )
        g_prev_batch = jax.vmap(lambda w: vjp_step(w)[0])(g_next_batch)
        return g_prev_batch, g_prev_batch

    rev_inputs = (
        tau_grid[:-1][::-1],
        tau_grid[1:][::-1],
        bg_full[:-1][::-1],
        bg_full[1:][::-1],
    )
    _, g_rev_hist = jax.lax.scan(backward_scan_step, g_terminal, rev_inputs)
    # Apply initial filter matching dphi0 = vm_filter(dphi_init_batch) in forward pass
    g_hist = g_rev_hist[::-1]
    g_0 = vm_filter(g_hist[0])
    g_all = jnp.concatenate([g_0[None, ...], g_hist[1:], g_terminal[None, ...]], axis=0)
    return g_all


@partial(jax.jit, static_argnames=("use_two_thirds_dealias",))
def linearized_adjoint_propagate_batch(
    eos: TransportEOS,
    bg_traj: jax.Array,
    tau_grid: jax.Array,
    obs_weights_batch: jax.Array,
    box_lengths: tuple[float, float, float],
    use_two_thirds_dealias: bool = True,
) -> jax.Array:
    """Propagate K observable weights backward from tau_f -> tau_0 via exact discrete adjoint `jax.vjp`.

    Satisfies <obs_weights, G(tau_f, tau_0) dPhi_0> == <g_adj(tau_0), dPhi_0> to machine precision,
    enabling O(K) evaluation of freeze-out observable Green's functions without building dense G.

    Args:
        eos: TransportEOS instance.
        bg_traj: Background trajectory of shape (N_tau, Nx, Ny, Neta, 10) (or broadcastable).
        tau_grid: Proper-time array of shape (N_tau,).
        obs_weights_batch: Freeze-out observable dual weights of shape (K, Nx, Ny, Neta, 10).
        box_lengths: (Lx, Ly, Leta).
        use_two_thirds_dealias: Apply 2/3 spectral dealiasing.

    Returns:
        Adjoint sensitivities g_adj(tau_0) of shape (K, Nx, Ny, Neta, 10).
    """
    single_shape = obs_weights_batch.shape[1:]
    zero_single = jnp.zeros((1,) + single_shape, dtype=obs_weights_batch.dtype)

    def forward_single(dphi_single):
        return linearized_forward_propagate_batch(
            eos, bg_traj, tau_grid, dphi_single[None, ...], box_lengths, use_two_thirds_dealias
        )[0]

    _, vjp_fn = jax.vjp(forward_single, zero_single[0])
    vm_vjp = jax.vmap(lambda w: vjp_fn(w)[0])
    return vm_vjp(obs_weights_batch)


@partial(
    jax.jit,
    static_argnames=("grid_shape", "rank", "oversample", "use_two_thirds_dealias", "dtype"),
)
def randomized_svd_greens_function(
    eos: TransportEOS,
    bg_traj: jax.Array,
    tau_grid: jax.Array,
    box_lengths: tuple[float, float, float],
    grid_shape: tuple[int, int, int],
    rank: int = 64,
    oversample: int = 16,
    k_filter_scale: float | None = 1.2,
    key: jax.Array | None = None,
    use_two_thirds_dealias: bool = True,
    dtype=jnp.float32,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute low-rank factored 3+1D inhomogeneous Green's function G(tau_f, tau_0) ≈ U @ diag(S) @ V^T.

    Uses randomized SVD (Halko-Martinsson-Tropp) powered by GPU-batched forward `jvp` and
    backward adjoint `vjp`. When `k_filter_scale` is set (in fm^-1), random test probes are
    band-limited in Fourier space (`exp(-k^2 / (2 * k_filter_scale^2))`) to target the IR
    hydrodynamic collective subspace rather than UV acoustic grid modes.
    """
    if key is None:
        key = jax.random.PRNGKey(0)
    k_tot = rank + oversample
    d_total = grid_shape[0] * grid_shape[1] * grid_shape[2] * 10

    omega = jax.random.normal(key, (k_tot, *grid_shape, 10), dtype=dtype)
    if k_filter_scale is not None:
        kx, ky, ke, mask = make_spectral_wavenumbers_and_filter(
            grid_shape, box_lengths, use_two_thirds_dealias, dtype=dtype
        )
        k2 = kx ** 2 + ky ** 2 + ke ** 2
        ir_weight = mask * jnp.exp(-0.5 * k2 / (k_filter_scale ** 2))
        omega_hat = jnp.fft.rfftn(omega, axes=(1, 2, 3)) * ir_weight[None, ..., None]
        omega = jnp.fft.irfftn(omega_hat, s=grid_shape, axes=(1, 2, 3))
    bg_cast = bg_traj.astype(dtype)
    tau_cast = tau_grid.astype(dtype)

    # 1. Forward range sketch Y = G @ Omega^T  (shape (k_tot, D))
    Y_fields = linearized_forward_propagate_batch(
        eos, bg_cast, tau_cast, omega, box_lengths, use_two_thirds_dealias
    )
    Y_mat = Y_fields.reshape(k_tot, d_total).T  # (D, k_tot)

    # 2. Orthonormalize range basis Q of shape (D, k_tot)
    Q_mat, _ = jnp.linalg.qr(Y_mat, mode="reduced")  # (D, k_tot)
    Q_fields = Q_mat.T.reshape(k_tot, *grid_shape, 10)

    # 3. Pull Q backward through exact adjoint: B^T = G^T @ Q  =>  B = Q^T @ G (shape (k_tot, D))
    Bt_fields = linearized_adjoint_propagate_batch(
        eos, bg_cast, tau_cast, Q_fields, box_lengths, use_two_thirds_dealias
    )
    B_mat = Bt_fields.reshape(k_tot, d_total)  # (k_tot, D)

    # 4. Small SVD on B_mat (k_tot x D)
    U_small, S_all, Vt_all = jnp.linalg.svd(B_mat, full_matrices=False)
    U_mat = Q_mat @ U_small[:, :rank]  # (D, rank)
    S_top = S_all[:rank]
    Vt_top = Vt_all[:rank, :]  # (rank, D)

    return (
        U_mat.T.reshape(rank, *grid_shape, 10),
        S_top,
        Vt_top.reshape(rank, *grid_shape, 10),
    )


def bjorken_background_to_3d_field(
    bg_1d_eps: jax.Array,
    bg_1d_pi_L: jax.Array,
    bg_1d_Pi: jax.Array,
    grid_shape: tuple[int, int, int] = (1, 1, 1),
) -> jax.Array:
    """Convert 1D viscous Bjorken trajectory (eps, pi_L, Pi) to 3+1D field shape (N_tau, Nx, Ny, Neta, 10)."""
    n_tau = bg_1d_eps.shape[0]
    pi0_coeff = jnp.sqrt(3.0 / 2.0) * bg_1d_pi_L
    z = jnp.zeros_like(bg_1d_eps)
    vec10 = jnp.stack([bg_1d_eps, z, z, z, bg_1d_Pi, pi0_coeff, z, z, z, z], axis=-1)  # (N_tau, 10)
    return jnp.broadcast_to(vec10[:, None, None, None, :], (n_tau, *grid_shape, 10))
