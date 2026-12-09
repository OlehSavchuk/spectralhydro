"""GPU benchmark & demonstration for spectralhydro on NVIDIA RTX 3060.

Measures post-JIT GPU execution times for:
  1. 3+1D Viscous Bjorken Milne spectral Green's functions + Lyapunov 2-point correlators
     + 128 x 128 x 64 3D cuFFT real-space reconstruction (N_tau = 200 steps).
  2. 3+1D Spatially Inhomogeneous Moving Fireball Phi_0(tau, x, y, eta_s):
     - Nonlinear 3+1D pseudo-spectral background evolution
     - Batched K = 64 freeze-out adjoint Green's functions (`jax.vjp`)
     - Randomized low-rank SVD (`rank = 32`) of the 3+1D inhomogeneous propagator G(tau_f, tau_0).
"""

from __future__ import annotations

import time
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from spectralhydro import (
    TransportEOS,
    compute_bjorken_step_propagators,
    evolve_lyapunov_correlators,
    evolve_nonlinear_background,
    greens_function_between,
    linearized_adjoint_propagate_batch,
    linearized_forward_propagate_batch,
    randomized_svd_greens_function,
    reconstruct_3d_real_space_from_table,
    solve_bjorken_background,
)


def main() -> None:
    print(f"JAX backend: {jax.default_backend()} | Devices: {jax.devices()}")
    eos = TransportEOS(eta_over_s=1.0 / (4.0 * jnp.pi), zeta_over_s_max=0.02)

    # =========================================================================
    # Benchmark 1: 3+1D Viscous Bjorken Milne Spectral Green's Function + cuFFT
    # =========================================================================
    print("\n--- [1] 3+1D Viscous Bjorken Milne Spectral Solver (128x128x64 grid, N_tau=200) ---")
    tau_bj = jnp.geomspace(0.4, 10.0, 200)
    bg_bj = solve_bjorken_background(eos, tau_bj, eps0=30.0, pi_L0=-2.0, Pi0=-0.2)

    kp_tab = jnp.linspace(0.0, 7.0, 96)
    ke_tab = jnp.linspace(0.0, 11.0, 65)
    box_3d = (20.0, 20.0, 10.0)
    grid_3d = (128, 128, 64)

    # Warmup JIT
    Pe, Po, dQe, dQo = compute_bjorken_step_propagators(eos, bg_bj, kp_tab, ke_tab)
    Ge_f = greens_function_between(Pe, 0, tau_bj.size - 1)
    Go_f = greens_function_between(Po, 0, tau_bj.size - 1)
    Se, So = evolve_lyapunov_correlators(Pe, Po, dQe, dQo)
    C_real = reconstruct_3d_real_space_from_table(Se[-1], So[-1], kp_tab, ke_tab, box_3d, grid_3d)
    jax.block_until_ready((Ge_f, Go_f, C_real))
    del Pe, Po, dQe, dQo, Ge_f, Go_f, Se, So, C_real

    # Timed GPU run
    t0 = time.perf_counter()
    Pe, Po, dQe, dQo = compute_bjorken_step_propagators(eos, bg_bj, kp_tab, ke_tab)
    Ge_f = greens_function_between(Pe, 0, tau_bj.size - 1)
    Go_f = greens_function_between(Po, 0, tau_bj.size - 1)
    Se, So = evolve_lyapunov_correlators(Pe, Po, dQe, dQo)
    jax.block_until_ready((Ge_f, Go_f, Se, So))
    t_modal = time.perf_counter() - t0

    t1 = time.perf_counter()
    C_real = reconstruct_3d_real_space_from_table(Se[-1], So[-1], kp_tab, ke_tab, box_3d, grid_3d)
    jax.block_until_ready(C_real)
    t_fft = time.perf_counter() - t1

    print(f"  2D (k_perp, |k_eta|) table size : {kp_tab.size} x {ke_tab.size} = {kp_tab.size * ke_tab.size} modes")
    print(f"  Modal Magnus G + Lyapunov time  : {t_modal * 1e3:.2f} ms")
    print(f"  128x128x64x10x10 3D cuFFT time  : {t_fft * 1e3:.2f} ms")
    print(f"  Total 3+1D Bjorken runtime      : {(t_modal + t_fft) * 1e3:.2f} ms")
    print(f"  Peak real-space <delta_eps^2>(0): {float(C_real[0, 0, 0, 0, 0]):.4e} fm^-8")

    # =========================================================================
    # Benchmark 2: 3+1D Inhomogeneous Moving Fireball (cuFFT + jvp/vjp + rSVD)
    # =========================================================================
    inhom_grid = (18, 18, 12)
    inhom_box = (16.0, 16.0, 8.0)
    n_tau_inhom = 80
    print(
        f"\n--- [2] 3+1D Inhomogeneous Moving Fireball ({inhom_grid[0]}x{inhom_grid[1]}x{inhom_grid[2]}, N_tau={n_tau_inhom}, float32 GPU) ---"
    )

    tau_in = jnp.geomspace(0.6, 5.0, n_tau_inhom, dtype=jnp.float32)
    x = jnp.linspace(-8.0, 8.0, inhom_grid[0], endpoint=False, dtype=jnp.float32)
    y = jnp.linspace(-8.0, 8.0, inhom_grid[1], endpoint=False, dtype=jnp.float32)
    eta = jnp.linspace(-4.0, 4.0, inhom_grid[2], endpoint=False, dtype=jnp.float32)
    X, Y, E = jnp.meshgrid(x, y, eta, indexing="ij")

    # Anisotropic elliptic fireball with radial/elliptic flow
    eps_init = (0.1 + 20.0 * jnp.exp(-(X ** 2 / 9.0 + Y ** 2 / 15.0 + E ** 2 / 5.0))).astype(jnp.float32)
    ux_init = (0.15 * (X / 4.0) * jnp.exp(-(X ** 2 + Y ** 2) / 16.0)).astype(jnp.float32)
    uy_init = (0.10 * (Y / 4.0) * jnp.exp(-(X ** 2 + Y ** 2) / 16.0)).astype(jnp.float32)
    ue_init = (0.04 * jnp.sin(2.0 * jnp.pi * E / 8.0)).astype(jnp.float32)
    z = jnp.zeros_like(eps_init)
    pi0_init = (-0.5 * jnp.exp(-(X ** 2 + Y ** 2) / 14.0)).astype(jnp.float32)
    phi_init = jnp.stack([eps_init, ux_init, uy_init, ue_init, z, pi0_init, z, z, z, z], axis=-1)

    # Warmup nonlinear background + K=64 adjoints
    bg_3d = evolve_nonlinear_background(eos, phi_init, tau_in, inhom_box)
    jax.block_until_ready(bg_3d)

    t0 = time.perf_counter()
    bg_3d = evolve_nonlinear_background(eos, phi_init, tau_in, inhom_box)
    jax.block_until_ready(bg_3d)
    t_bg = time.perf_counter() - t0

    key = jax.random.PRNGKey(7)
    obs_batch = jax.random.normal(key, (64, *inhom_grid, 10), dtype=jnp.float32)
    # Warmup adjoint JIT
    adj_out = linearized_adjoint_propagate_batch(eos, bg_3d, tau_in, obs_batch, inhom_box)
    jax.block_until_ready(adj_out)

    t0 = time.perf_counter()
    adj_out = linearized_adjoint_propagate_batch(eos, bg_3d, tau_in, obs_batch, inhom_box)
    jax.block_until_ready(adj_out)
    t_adj = time.perf_counter() - t0

    # Warmup rSVD JIT
    U_r, S_r, Vt_r = randomized_svd_greens_function(
        eos, bg_3d, tau_in, inhom_box, inhom_grid, rank=32, oversample=8, k_filter_scale=0.8, dtype=jnp.float32
    )
    jax.block_until_ready(S_r)

    t0 = time.perf_counter()
    U_r, S_r, Vt_r = randomized_svd_greens_function(
        eos, bg_3d, tau_in, inhom_box, inhom_grid, rank=32, oversample=8, k_filter_scale=0.8, dtype=jnp.float32
    )
    jax.block_until_ready(S_r)
    t_svd = time.perf_counter() - t0

    # Test low-rank Green's function approximation accuracy on a smooth Gaussian perturbation
    test_pert = jnp.zeros((1, *inhom_grid, 10), dtype=jnp.float32).at[0, ..., 0].set(
        jnp.exp(-(X ** 2 + Y ** 2) / 10.0 - E ** 2 / 4.0)
    )
    exact_out = linearized_forward_propagate_batch(eos, bg_3d, tau_in, test_pert, inhom_box)[0]
    proj_coeff = jnp.einsum("rxyec,xyec->r", Vt_r, test_pert[0])
    approx_out = jnp.einsum("r,rxyec->xyec", S_r * proj_coeff, U_r)
    approx_rel_err = float(jnp.linalg.norm(approx_out - exact_out) / jnp.linalg.norm(exact_out))

    print(f"  Nonlinear 3+1D background time  : {t_bg * 1e3:.1f} ms")
    print(f"  Batched K=64 Adjoint vjp G^T    : {t_adj * 1e3:.1f} ms")
    print(f"  Rank-32 Randomized SVD of 3D G  : {t_svd * 1e3:.1f} ms")
    print(f"  Singular value decay S[0], S[31]: {float(S_r[0]):.3e} -> {float(S_r[-1]):.3e}")
    print(f"  Smooth mode rSVD rel. error     : {approx_rel_err:.3e}")


if __name__ == "__main__":
    main()
