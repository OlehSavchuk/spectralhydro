"""Exact 3+1D Milne Bjorken spectral Green's functions & Lyapunov fluctuation correlators.

Exploits transverse SO(2) azimuthal symmetry + reflection parity across (k_perp, e_eta)
to decouple the 10x10 Israel-Stewart system into 7x7 Even and 3x3 Odd blocks depending
only on (k_perp, k_eta), integrated with 4th-order Gauss-Legendre Magnus + Van Loan
scaling-and-squaring matrix exponentials on GPU.
"""

from __future__ import annotations

from functools import partial
import jax
import jax.numpy as jnp

from spectralhydro.basis import azimuthal_rotation_matrix
from spectralhydro.bjorken_background import BjorkenBackgroundTrajectory
from spectralhydro.eos import TransportEOS


def equilibrium_thermal_covariance(
    eos: TransportEOS, tau: jax.Array, eps0: jax.Array, dtype=jnp.complex128
) -> tuple[jax.Array, jax.Array]:
    """Return local equilibrium FDT covariance (Sigma_even (7,7), Sigma_odd (3,3)) at (tau, eps0).

    In static equilibrium (1/tau expansion turned off at fixed volume factor sqrt(-g) = tau),
    this covariance is the exact stationary solution of L @ Sigma + Sigma @ L^H = Q for all k.
    """
    p0 = eos.pressure(eps0)
    w0 = eps0 + p0
    cs2 = jax.grad(eos.pressure)(eps0)
    T = eos.temperature(eps0)
    eta = eos.eta(eps0)
    tau_pi = eos.tau_pi(eps0)
    zeta = eos.zeta(eps0)
    tau_Pi = eos.tau_Pi(eps0)

    pref = T / tau
    var_eps = pref * (w0 / cs2)
    var_g = pref * w0
    var_Pi = pref * (zeta / tau_Pi)
    var_pi = pref * (2.0 * eta / tau_pi)

    diag_even = jnp.stack([var_eps, var_g, var_g, var_Pi, var_pi, var_pi, var_pi])
    diag_odd = jnp.stack([var_g, var_pi, var_pi])
    return jnp.diag(diag_even).astype(dtype), jnp.diag(diag_odd).astype(dtype)


def even_odd_generators(
    eos: TransportEOS,
    tau: jax.Array,
    eps0: jax.Array,
    pi_L: jax.Array,
    Pi0: jax.Array,
    k_perp: jax.Array,
    k_eta: jax.Array,
    include_expansion: bool = True,
    dtype=jnp.complex128,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build (L_even (7,7), L_odd (3,3), Q_even (7,7), Q_odd (3,3)) at a single (tau, k_perp, k_eta).

    Args:
        eos: TransportEOS instance.
        tau: Proper time tau (also sets metric scale p_eta = k_eta / tau and noise 1/tau).
        eps0: Background energy density eps_0(tau).
        pi_L: Background longitudinal shear stress pi_0^{\\hat{\\eta}\\hat{\\eta}}(tau).
        Pi0: Background bulk pressure Pi_0(tau).
        k_perp: Transverse wavenumber magnitude sqrt(k_x^2 + k_y^2) in fm^-1.
        k_eta: Dimensionless longitudinal wavenumber conjugate to eta_s.
        include_expansion: If True (default), includes Milne 1/tau expansion terms.
            Setting False with pi_L=0, Pi0=0 recovers static Minkowski hydro at volume factor tau
            (useful for exact FDT stationarity verification).
        dtype: Complex dtype for L matrices.

    Returns:
        L_even, L_odd, Q_even, Q_odd.
    """
    inv_tau_geom = jnp.where(include_expansion, 1.0 / tau, 0.0)
    p_eta = k_eta / tau

    p0 = eos.pressure(eps0)
    cs2 = jax.grad(eos.pressure)(eps0)
    T = eos.temperature(eps0)
    eta = eos.eta(eps0)
    tau_pi = eos.tau_pi(eps0)
    delta_pipi = eos.delta_pipi(eps0)
    zeta = eos.zeta(eps0)
    tau_Pi = eos.tau_Pi(eps0)
    delta_PiPi = eos.delta_PiPi(eps0)

    W_perp = eps0 + p0 + Pi0 - 0.5 * pi_L
    W_L = eps0 + p0 + Pi0 + pi_L

    gamma_pi = (1.0 + delta_pipi * inv_tau_geom) / tau_pi
    gamma_Pi = (1.0 + delta_PiPi * inv_tau_geom) / tau_Pi

    s23 = jnp.sqrt(2.0 / 3.0)
    s32 = jnp.sqrt(3.0 / 2.0)
    inv_s6 = 1.0 / jnp.sqrt(6.0)
    inv_s2 = 1.0 / jnp.sqrt(2.0)
    s2 = jnp.sqrt(2.0)

    pi0_bg = s32 * pi_L

    def _f_pi_bg(e):
        t_pi = eos.tau_pi(e)
        d_pipi = eos.delta_pipi(e)
        et = eos.eta(e)
        return ((1.0 + d_pipi * inv_tau_geom) * pi0_bg + 2.0 * s23 * et * inv_tau_geom) / t_pi

    def _f_Pi_bg(e):
        t_Pi = eos.tau_Pi(e)
        d_PiPi = eos.delta_PiPi(e)
        ze = eos.zeta(e)
        return ((1.0 + d_PiPi * inv_tau_geom) * Pi0 + ze * inv_tau_geom) / t_Pi

    s_pi = jnp.where(include_expansion, jax.grad(_f_pi_bg)(eps0), 0.0)
    s_Pi = jnp.where(include_expansion, jax.grad(_f_Pi_bg)(eps0), 0.0)

    ik = 1j * k_perp
    ip = 1j * p_eta
    z = jnp.asarray(0.0, dtype=dtype)

    c_Pi = (zeta + delta_PiPi * Pi0) / tau_Pi
    c_pi_par = (-2.0 * eta * inv_s6 + s32 * delta_pipi * pi_L) / tau_pi * (ik / W_perp)
    c_pi_eta = (2.0 * eta * s23 + s32 * delta_pipi * pi_L) / tau_pi * (ip / W_L)
    shear_drive = s2 * eta / tau_pi

    L_even = jnp.stack(
        [
            jnp.stack([(1.0 + cs2) * inv_tau_geom, ik, ip, inv_tau_geom, s23 * inv_tau_geom, z, z]),
            jnp.stack([ik * cs2, inv_tau_geom, z, ik, -ik * inv_s6, ik * inv_s2, ip * inv_s2]),
            jnp.stack([ip * cs2, z, 2.0 * inv_tau_geom, ip, ip * s23, z, ik * inv_s2]),
            jnp.stack([s_Pi, c_Pi * ik / W_perp, c_Pi * ip / W_L, gamma_Pi, z, z, z]),
            jnp.stack([s_pi, c_pi_par, c_pi_eta, z, gamma_pi, z, z]),
            jnp.stack([z, shear_drive * ik / W_perp, z, z, z, gamma_pi, z]),
            jnp.stack([z, shear_drive * ip / W_perp, shear_drive * ik / W_L, z, z, z, gamma_pi]),
        ],
        axis=0,
    ).astype(dtype)

    L_odd = jnp.stack(
        [
            jnp.stack([inv_tau_geom, ik * inv_s2, ip * inv_s2]),
            jnp.stack([shear_drive * ik / W_perp, gamma_pi, z]),
            jnp.stack([shear_drive * ip / W_perp, z, gamma_pi]),
        ],
        axis=0,
    ).astype(dtype)

    noise_pref = T / tau
    q_Pi = noise_pref * (2.0 * zeta / (tau_Pi ** 2))
    q_pi = noise_pref * (4.0 * eta / (tau_pi ** 2))
    zr = jnp.zeros_like(q_pi)

    Q_even = jnp.diag(jnp.stack([zr, zr, zr, q_Pi, q_pi, q_pi, q_pi])).astype(dtype)
    Q_odd = jnp.diag(jnp.stack([zr, q_pi, q_pi])).astype(dtype)
    return L_even, L_odd, Q_even, Q_odd


def _taylor12_expm(B: jax.Array) -> jax.Array:
    """Fast GPU degree-12 Paterson-Stockmeyer Taylor expm (only 5 matmuls, zero cuSOLVER LU)."""
    eye = jnp.eye(B.shape[-1], dtype=B.dtype)
    B2 = B @ B
    B3 = B @ B2
    B4 = B2 @ B2
    P0 = eye + B + 0.5 * B2 + (1.0 / 6.0) * B3 + (1.0 / 24.0) * B4
    P1 = (
        (1.0 / 120.0) * B
        + (1.0 / 720.0) * B2
        + (1.0 / 5040.0) * B3
        + (1.0 / 40320.0) * B4
    )
    P2 = (
        (1.0 / 362880.0) * B
        + (1.0 / 3628800.0) * B2
        + (1.0 / 39916800.0) * B3
        + (1.0 / 479001600.0) * B4
    )
    return P0 + B4 @ (P1 + B4 @ P2)


def van_loan_magnus_step(
    L_minus: jax.Array,
    L_plus: jax.Array,
    Q_minus: jax.Array,
    Q_plus: jax.Array,
    dt: jax.Array,
    n_squarings: int = 7,
) -> tuple[jax.Array, jax.Array]:
    """Compute 4th-order Magnus propagator P and integrated FDT noise dQ via scaled Van Loan expm.

    Uses 2^n_squarings sub-intervals + 4-matmul degree-8 Paterson-Stockmeyer Taylor expm,
    avoiding slow per-matrix GPU LU factorizations while achieving ~1e-14 accuracy.
    """
    d = L_minus.shape[-1]
    comm = L_plus @ L_minus - L_minus @ L_plus
    L_dt = 0.5 * dt * (L_minus + L_plus) - (jnp.sqrt(3.0) / 12.0) * (dt ** 2) * comm
    Q_dt = 0.5 * dt * (Q_minus + Q_plus)

    scale = 0.5 ** n_squarings
    A = -scale * L_dt
    Q_sub = scale * Q_dt
    zeros = jnp.zeros_like(A)

    block = jnp.concatenate(
        [
            jnp.concatenate([A, Q_sub], axis=-1),
            jnp.concatenate([zeros, jnp.conj(jnp.swapaxes(L_dt, -1, -2)) * scale], axis=-1),
        ],
        axis=-2,
    )
    exp_block = _taylor12_expm(block)
    P = exp_block[..., :d, :d]
    dQ = exp_block[..., :d, d:] @ jnp.conj(jnp.swapaxes(P, -1, -2))
    dQ = 0.5 * (dQ + jnp.conj(jnp.swapaxes(dQ, -1, -2)))

    for _ in range(n_squarings):
        dQ = P @ dQ @ jnp.conj(jnp.swapaxes(P, -1, -2)) + dQ
        dQ = 0.5 * (dQ + jnp.conj(jnp.swapaxes(dQ, -1, -2)))
        P = P @ P

    return P, dQ


@partial(jax.jit, static_argnames=("include_expansion", "n_squarings", "dtype"))
def compute_bjorken_step_propagators(
    eos: TransportEOS,
    bg: BjorkenBackgroundTrajectory,
    k_perp_grid: jax.Array,
    k_eta_grid: jax.Array,
    include_expansion: bool = True,
    n_squarings: int = 7,
    dtype=jnp.complex128,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute all single-step propagators (P_even, P_odd, dQ_even, dQ_odd) in parallel on GPU.

    Args:
        eos: TransportEOS instance.
        bg: BjorkenBackgroundTrajectory on tau_grid of length N_tau.
        k_perp_grid: 1D array of transverse wavenumbers, shape (N_kperp,).
        k_eta_grid: 1D array of longitudinal wavenumbers, shape (N_keta,).
        include_expansion: Whether to include Milne 1/tau expansion terms.
        n_squarings: Scaling-and-squaring depth for Van Loan matrix exponential.
        dtype: Complex dtype (default complex128 for fast 2D table precision).

    Returns:
        P_even:  shape (N_tau - 1, N_kperp, N_keta, 7, 7)
        P_odd:   shape (N_tau - 1, N_kperp, N_keta, 3, 3)
        dQ_even: shape (N_tau - 1, N_kperp, N_keta, 7, 7)
        dQ_odd:  shape (N_tau - 1, N_kperp, N_keta, 3, 3)
    """
    dts = bg.tau[1:] - bg.tau[:-1]  # (N_tau - 1,)

    def single_step_mode(t_gl, e_gl, pi_gl, Pi_gl, dt, kp, ke):
        Le_m, Lo_m, Qe_m, Qo_m = even_odd_generators(
            eos, t_gl[0], e_gl[0], pi_gl[0], Pi_gl[0], kp, ke, include_expansion, dtype
        )
        Le_p, Lo_p, Qe_p, Qo_p = even_odd_generators(
            eos, t_gl[1], e_gl[1], pi_gl[1], Pi_gl[1], kp, ke, include_expansion, dtype
        )
        Pe, dQe = van_loan_magnus_step(Le_m, Le_p, Qe_m, Qe_p, dt, n_squarings=n_squarings)
        Po, dQo = van_loan_magnus_step(Lo_m, Lo_p, Qo_m, Qo_p, dt, n_squarings=n_squarings)
        return Pe, Po, dQe, dQo

    # Vectorize over (k_perp, k_eta) on GPU, and chunk time intervals with lax.map(batch_size=16)
    # so 14x14 Padé expm workspace stays < 300 MB VRAM even for huge (N_tau, N_kperp, N_keta) grids!
    vm_ke = jax.vmap(single_step_mode, in_axes=(None, None, None, None, None, None, 0))
    vm_kp = jax.vmap(vm_ke, in_axes=(None, None, None, None, None, 0, None))

    def step_over_k(step_args):
        t_gl, e_gl, pi_gl, Pi_gl, dt = step_args
        return vm_kp(t_gl, e_gl, pi_gl, Pi_gl, dt, k_perp_grid, k_eta_grid)

    return jax.lax.map(
        step_over_k,
        (bg.tau_gl, bg.eps_gl, bg.pi_L_gl, bg.Pi_gl, dts),
        batch_size=16,
    )


@jax.jit
def greens_function_between(
    P_steps: jax.Array, src_idx: int, dst_idx: int
) -> jax.Array:
    """Compute G(tau_{dst_idx}, tau_{src_idx}) across all modes with O(1) memory (no trajectory bloat).

    Returns I_d when dst_idx == src_idx, P_{dst-1} @ ... @ P_{src} for dst_idx > src_idx,
    and 0 for dst_idx < src_idx (retarded causality).
    """
    d = P_steps.shape[-1]
    batch_shape = P_steps.shape[1:-2]
    eye = jnp.broadcast_to(jnp.eye(d, dtype=P_steps.dtype), batch_shape + (d, d))

    def body(n, g_curr):
        return P_steps[n] @ g_curr

    g_prop = jax.lax.fori_loop(src_idx, jnp.maximum(src_idx, dst_idx), body, eye)
    return jnp.where(dst_idx >= src_idx, g_prop, jnp.zeros_like(eye))


@jax.jit
def greens_function_all_targets(
    P_steps: jax.Array, src_idx: int = 0
) -> jax.Array:
    """Compute G(tau_m, tau_{src_idx}) for all m in [0, N_steps] via memory-lean GPU scan.

    Args:
        P_steps: Single-step propagators of shape (N_steps, ..., d, d).
        src_idx: Source time index n (0 <= src_idx <= N_steps).

    Returns:
        G_traj of shape (N_steps + 1, ..., d, d), where G_traj[m] = G(tau_m, tau_{src_idx})
        for m >= src_idx, G_traj[src_idx] = I_d, and 0 for m < src_idx.
    """
    n_steps = P_steps.shape[0]
    d = P_steps.shape[-1]
    batch_shape = P_steps.shape[1:-2]
    eye = jnp.broadcast_to(jnp.eye(d, dtype=P_steps.dtype), batch_shape + (d, d))
    zero = jnp.zeros_like(eye)
    init_g = jnp.where(src_idx == 0, eye, zero)

    def step_fn(g_curr, inputs):
        step_n, p_n = inputs
        # Advance for step_n >= src_idx; initialize to I_d right when step_n + 1 == src_idx
        g_advanced = p_n @ g_curr
        g_next = jnp.where(
            (step_n + 1) < src_idx,
            zero,
            jnp.where((step_n + 1) == src_idx, eye, g_advanced),
        )
        return g_next, g_next

    _, g_hist = jax.lax.scan(step_fn, init_g, (jnp.arange(n_steps), P_steps))
    return jnp.concatenate([init_g[None, ...], g_hist], axis=0)


@jax.jit
def evolve_lyapunov_correlators(
    P_even: jax.Array,
    P_odd: jax.Array,
    dQ_even: jax.Array,
    dQ_odd: jax.Array,
    Sigma0_even: jax.Array | None = None,
    Sigma0_odd: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Evolve equal-time spectral covariance Sigma(tau_n) across all modes via discrete Lyapunov.

    Args:
        P_even, dQ_even: shapes (N_tau - 1, ..., 7, 7).
        P_odd, dQ_odd: shapes (N_tau - 1, ..., 3, 3).
        Sigma0_even: Initial covariance of shape (..., 7, 7) (defaults to 0).
        Sigma0_odd: Initial covariance of shape (..., 3, 3) (defaults to 0).

    Returns:
        Sigma_even_traj: shape (N_tau, ..., 7, 7)
        Sigma_odd_traj:  shape (N_tau, ..., 3, 3)
    """
    batch_shape = P_even.shape[1:-2]
    if Sigma0_even is None:
        Sigma0_even = jnp.zeros(batch_shape + (7, 7), dtype=P_even.dtype)
    else:
        Sigma0_even = jnp.broadcast_to(Sigma0_even, batch_shape + (7, 7))
    if Sigma0_odd is None:
        Sigma0_odd = jnp.zeros(batch_shape + (3, 3), dtype=P_odd.dtype)
    else:
        Sigma0_odd = jnp.broadcast_to(Sigma0_odd, batch_shape + (3, 3))

    def step(carry, inputs):
        Se, So = carry
        Pe, Po, Qe, Qo = inputs
        Pe_H = jnp.conj(jnp.swapaxes(Pe, -1, -2))
        Po_H = jnp.conj(jnp.swapaxes(Po, -1, -2))
        Se_next = Pe @ Se @ Pe_H + Qe
        So_next = Po @ So @ Po_H + Qo
        Se_next = 0.5 * (Se_next + jnp.conj(jnp.swapaxes(Se_next, -1, -2)))
        So_next = 0.5 * (So_next + jnp.conj(jnp.swapaxes(So_next, -1, -2)))
        return (Se_next, So_next), (Se_next, So_next)

    _, (Se_hist, So_hist) = jax.lax.scan(step, (Sigma0_even, Sigma0_odd), (P_even, P_odd, dQ_even, dQ_odd))
    Se_all = jnp.concatenate([Sigma0_even[None, ...], Se_hist], axis=0)
    So_all = jnp.concatenate([Sigma0_odd[None, ...], So_hist], axis=0)
    return Se_all, So_all


def combine_and_rotate_to_cartesian(
    M_even: jax.Array, M_odd: jax.Array, phi_k: jax.Array
) -> jax.Array:
    """Combine (..., 7, 7) and (..., 3, 3) blocks and rotate by phi_k into 10x10 Cartesian basis."""
    batch_shape = M_even.shape[:-2]
    z73 = jnp.zeros(batch_shape + (7, 3), dtype=M_even.dtype)
    z37 = jnp.zeros(batch_shape + (3, 7), dtype=M_even.dtype)
    M_aligned = jnp.concatenate(
        [
            jnp.concatenate([M_even, z73], axis=-1),
            jnp.concatenate([z37, M_odd], axis=-1),
        ],
        axis=-2,
    )
    R = azimuthal_rotation_matrix(phi_k, dtype=M_even.dtype)
    # Phi_aligned = R @ Phi_cart => M_cart = R^T @ M_aligned @ R
    return jnp.einsum("...ji,...jk,...kl->...il", R, M_aligned, R)


def _bilinear_interp_2d(
    x_grid: jax.Array, y_grid: jax.Array, values: jax.Array, xq: jax.Array, yq: jax.Array
) -> jax.Array:
    """Fast vectorized 2D bilinear interpolation of `values` (Nx, Ny, ...) at (xq, yq)."""
    nx = x_grid.shape[0]
    ny = y_grid.shape[0]

    ix = jnp.clip(jnp.searchsorted(x_grid, xq, side="right") - 1, 0, nx - 2)
    iy = jnp.clip(jnp.searchsorted(y_grid, yq, side="right") - 1, 0, ny - 2)

    x0 = x_grid[ix]
    x1 = x_grid[ix + 1]
    y0 = y_grid[iy]
    y1 = y_grid[iy + 1]

    wx = jnp.clip((xq - x0) / jnp.maximum(x1 - x0, 1e-15), 0.0, 1.0)
    wy = jnp.clip((yq - y0) / jnp.maximum(y1 - y0, 1e-15), 0.0, 1.0)

    extra_dims = (None,) * (values.ndim - 2)
    wx = wx[(...,) + extra_dims]
    wy = wy[(...,) + extra_dims]

    v00 = values[ix, iy]
    v10 = values[ix + 1, iy]
    v01 = values[ix, iy + 1]
    v11 = values[ix + 1, iy + 1]

    return (
        (1.0 - wx) * (1.0 - wy) * v00
        + wx * (1.0 - wy) * v10
        + (1.0 - wx) * wy * v01
        + wx * wy * v11
    )


@partial(jax.jit, static_argnames=("grid_shape", "fft_dtype"))
def reconstruct_3d_real_space_from_table(
    M_even_table: jax.Array,
    M_odd_table: jax.Array,
    k_perp_table: jax.Array,
    k_eta_abs_table: jax.Array,
    box_lengths: tuple[float, float, float],
    grid_shape: tuple[int, int, int],
    fft_dtype=jnp.complex64,
) -> jax.Array:
    """Reconstruct full 3D real-space 10x10 Green's function or correlator G(Delta x, Delta y, Delta eta_s).

    Exploits:
      1. Azimuthal SO(2) symmetry in (k_x, k_y) via R(phi_k)
      2. Longitudinal reflection symmetry k_eta -> -k_eta via eta-parity flip
      3. Hermitian conjugation symmetry for real 3D inverse FFT (`irfftn`) on GPU (cuFFT).

    Args:
        M_even_table: shape (N_kperp, N_keta_abs, 7, 7) for k_eta >= 0.
        M_odd_table:  shape (N_kperp, N_keta_abs, 3, 3) for k_eta >= 0.
        k_perp_table: Strictly increasing 1D grid covering [0, sqrt(kx_max^2 + ky_max^2)].
        k_eta_abs_table: Strictly increasing 1D grid covering [0, keta_max].
        box_lengths: (Lx, Ly, Leta) spatial domain sizes.
        grid_shape: (Nx, Ny, Neta) 3D real-space grid dimensions.
        fft_dtype: Complex dtype for batched 3D cuFFT (default complex64 for peak GPU speed).

    Returns:
        Real-space 10x10 tensor field of shape (Nx, Ny, Neta, 10, 10), normalized by cell volume
        so continuous integral int d^2x d_eta G(x) matches k=0 mode.
    """
    nx, ny, neta = grid_shape
    lx, ly, leta = box_lengths
    dx, dy, deta = lx / nx, ly / ny, leta / neta

    kx = 2.0 * jnp.pi * jnp.fft.fftfreq(nx, d=dx)
    ky = 2.0 * jnp.pi * jnp.fft.fftfreq(ny, d=dy)
    # rfftn uses non-negative k_eta frequencies [0, ..., Neta//2]!
    keta_pos = 2.0 * jnp.pi * jnp.fft.rfftfreq(neta, d=deta)

    kx_3d, ky_3d, keta_3d = jnp.meshgrid(kx, ky, keta_pos, indexing="ij")
    k_perp_3d = jnp.sqrt(kx_3d ** 2 + ky_3d ** 2)
    phi_3d = jnp.arctan2(ky_3d, kx_3d)

    # Note: because rfftn ONLY needs k_eta >= 0, we don't even need negative k_eta!
    Me_3d = _bilinear_interp_2d(k_perp_table, k_eta_abs_table, M_even_table, k_perp_3d, keta_3d)
    Mo_3d = _bilinear_interp_2d(k_perp_table, k_eta_abs_table, M_odd_table, k_perp_3d, keta_3d)

    M_cart_k = combine_and_rotate_to_cartesian(
        Me_3d.astype(fft_dtype), Mo_3d.astype(fft_dtype), phi_3d
    )  # (Nx, Ny, Neta//2 + 1, 10, 10)

    # Batched 3D cuFFT inverse transform over axes (0, 1, 2) for all 100 tensor components
    vol = lx * ly * leta
    G_real = jnp.fft.irfftn(M_cart_k, s=(nx, ny, neta), axes=(0, 1, 2)) * (nx * ny * neta / vol)
    return G_real
