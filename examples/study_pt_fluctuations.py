"""Proof-of-principle physics study: Transverse Momentum [p_T] Fluctuations in 3+1D Hydro.

Generates publication-quality figures in `docs/figures/` and quantitative metrics in
`docs/figures/pt_study_results.json`:
  1. `bjorken_pt_rapidity_correlator.png`:
     - Shear viscosity scan (eta/s = 0.04, 0.08, 0.16, 0.24) vs causal sound horizon
     - Israel-Stewart relaxation time scan (tau_pi * T / (eta/s) = 2.5, 5.0, 10.0, 20.0)
     - Bulk viscosity peak (zeta/s)_max and viscous Cooper-Frye delta-f impact
  2. `inhomogeneous_3d_fireball_pt_covariance.png`:
     - 3+1D elliptic fireball transverse expansion & radial/elliptic velocity field
     - Full 2D non-translation-invariant rapidity covariance matrix C_{p_T}(y_1, y_2)
       computed via 15 backward 3+1D GPU adjoint trajectories (`jax.vjp`)
     - Decomposition proving radial-flow Doppler amplification of [p_T] fluctuations.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

jax.config.update("jax_enable_x64", True)

from spectralhydro import (
    TransportEOS,
    bjorken_pt_rapidity_correlator,
    build_3d_pt_fluctuation_weights,
    evolve_nonlinear_background,
    inhomogeneous_pt_covariance_matrix,
    solve_bjorken_background,
)

HBARC_GEV_FM = 0.19732698


def run_bjorken_study(out_dir: Path) -> dict:
    print("=== Part 1: 3+1D Viscous Bjorken Longitudinal [p_T] Rapidity Correlations ===")
    t_start = time.perf_counter()

    tau_0, tau_f = 0.6, 6.0
    eps_0 = 25.0  # T_0 ≈ 360 MeV -> T_f ≈ 160 MeV
    tau_grid = jnp.geomspace(tau_0, tau_f, 180)
    dy_grid = jnp.linspace(0.0, 3.6, 181)
    cs = 1.0 / np.sqrt(3.0)
    sound_horizon = 2.0 * cs * np.log(tau_f / tau_0)

    # (a) Shear viscosity scan
    eta_s_list = [0.04, 0.08, 0.16, 0.24]
    eta_curves = {}
    mean_pts_gev = {}
    for eta_s in eta_s_list:
        eos = TransportEOS(eta_over_s=eta_s, c_tau_pi=5.0, zeta_over_s_max=0.0)
        bg = solve_bjorken_background(eos, tau_grid, eps0=eps_0, pi_L0=0.0)
        corr, mean_pt = bjorken_pt_rapidity_correlator(
            eos, bg, dy_grid, k_eta_max=18.0, n_k_eta=256
        )
        eta_curves[eta_s] = np.asarray(corr)
        mean_pts_gev[eta_s] = mean_pt * HBARC_GEV_FM
        print(
            f"  eta/s = {eta_s:.2f}: <p_T>_0 = {mean_pts_gev[eta_s]*1e3:.1f} MeV | "
            f"A_perp C_pT(0)/<p_T>^2 = {eta_curves[eta_s][0]:.4e} fm^2"
        )

    # (b) Causal relaxation-time scan at fixed eta/s = 0.16
    c_tau_list = [2.5, 5.0, 10.0, 20.0]
    tau_pi_curves = {}
    for c_tau in c_tau_list:
        eos = TransportEOS(eta_over_s=0.16, c_tau_pi=c_tau, zeta_over_s_max=0.0)
        bg = solve_bjorken_background(eos, tau_grid, eps0=eps_0, pi_L0=0.0)
        corr, _ = bjorken_pt_rapidity_correlator(
            eos, bg, dy_grid, k_eta_max=18.0, n_k_eta=256
        )
        tau_pi_curves[c_tau] = np.asarray(corr)

    # (c) Bulk viscosity & viscous delta-f decomposition (eta/s = 0.08)
    eos_conf = TransportEOS(eta_over_s=0.08, c_tau_pi=5.0, zeta_over_s_max=0.0)
    bg_conf = solve_bjorken_background(eos_conf, tau_grid, eps0=eps_0)
    corr_conf_full, _ = bjorken_pt_rapidity_correlator(eos_conf, bg_conf, dy_grid)
    corr_conf_nodf, _ = bjorken_pt_rapidity_correlator(
        eos_conf, bg_conf, dy_grid, include_viscous_df=False
    )

    eos_bulk = TransportEOS(
        cs2_val=0.28, eta_over_s=0.08, c_tau_pi=5.0, zeta_over_s_max=0.08, T_peak=1.0, width_T=0.25
    )
    bg_bulk = solve_bjorken_background(eos_bulk, tau_grid, eps0=eps_0)
    corr_bulk_full, _ = bjorken_pt_rapidity_correlator(eos_bulk, bg_bulk, dy_grid)

    elapsed = time.perf_counter() - t_start
    print(f"  Completed 11 parameter-scan spectral correlators in {elapsed:.2f} s")

    # Plot Figure 1
    plt.rcParams.update({"font.size": 10.5, "axes.labelsize": 11, "axes.titlesize": 11.5})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)
    dy_np = np.asarray(dy_grid)

    # Panel A
    ax = axes[0]
    colors_a = ["#1b9e77", "#2b5c8f", "#d95f02", "#7570b3"]
    for eta_s, col in zip(eta_s_list, colors_a):
        ax.plot(dy_np, eta_curves[eta_s] * 1e3, lw=2.2, color=col, label=rf"$\eta/s = {eta_s:.2f}$")
    ax.axvline(sound_horizon, color="crimson", ls="--", lw=1.4, alpha=0.8, label=rf"$2 c_s \ln(\tau_f/\tau_0) = {sound_horizon:.2f}$")
    ax.axhline(0.0, color="gray", lw=0.8, alpha=0.5)
    ax.set_xlabel(r"Rapidity separation $\Delta y = |y_1 - y_2|$")
    ax.set_ylabel(r"$A_\perp \langle \delta[p_T](0)\,\delta[p_T](\Delta y)\rangle / \langle p_T\rangle^2\ \ [\times 10^{-3}\ \mathrm{fm}^2]$")
    ax.set_title("(a) Shear Viscosity & Acoustic Sound Horizon")
    ax.legend(frameon=True, fontsize=9.2)
    ax.grid(True, alpha=0.25)

    # Panel B
    ax = axes[1]
    colors_b = ["#e7298a", "#d95f02", "#2b5c8f", "#33a02c"]
    for c_tau, col in zip(c_tau_list, colors_b):
        ax.plot(
            dy_np,
            tau_pi_curves[c_tau] * 1e3,
            lw=2.2,
            color=col,
            label=rf"$\tau_\pi T / (\eta/s) = {c_tau:.1f}$",
        )
    ax.axvline(sound_horizon, color="crimson", ls="--", lw=1.3, alpha=0.7)
    ax.axhline(0.0, color="gray", lw=0.8, alpha=0.5)
    ax.set_xlabel(r"Rapidity separation $\Delta y = |y_1 - y_2|$")
    ax.set_ylabel(r"$A_\perp C_{p_T}(\Delta y) / \langle p_T\rangle^2\ \ [\times 10^{-3}\ \mathrm{fm}^2]$")
    ax.set_title(r"(b) Causal Relaxation Memory ($\eta/s = 0.16$)")
    ax.legend(frameon=True, fontsize=9.2)
    ax.grid(True, alpha=0.25)

    # Panel C
    ax = axes[2]
    ax.plot(
        dy_np,
        np.asarray(corr_conf_full) * 1e3,
        lw=2.2,
        color="#2b5c8f",
        label=r"Shear only ($\eta/s=0.08$, full $\delta f$)",
    )
    ax.plot(
        dy_np,
        np.asarray(corr_conf_nodf) * 1e3,
        lw=2.0,
        ls="--",
        color="#2b5c8f",
        alpha=0.75,
        label=r"Shear only (eq. freeze-out, no $\delta f$)",
    )
    ax.plot(
        dy_np,
        np.asarray(corr_bulk_full) * 1e3,
        lw=2.3,
        color="#d95f02",
        label=r"Shear + Bulk peak ($(\zeta/s)_{\max}=0.08$)",
    )
    ax.axhline(0.0, color="gray", lw=0.8, alpha=0.5)
    ax.set_xlabel(r"Rapidity separation $\Delta y = |y_1 - y_2|$")
    ax.set_ylabel(r"$A_\perp C_{p_T}(\Delta y) / \langle p_T\rangle^2\ \ [\times 10^{-3}\ \mathrm{fm}^2]$")
    ax.set_title(r"(c) Bulk Viscosity Peak & Viscous $\delta f$ Effect")
    ax.legend(frameon=True, fontsize=9.0)
    ax.grid(True, alpha=0.25)

    fig_path = out_dir / "bjorken_pt_rapidity_correlator.png"
    fig.savefig(fig_path, dpi=180)
    paper_fig_dir = out_dir.parents[1] / "paper" / "figures"
    paper_fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(paper_fig_dir / "bjorken_pt_rapidity_correlator.pdf")
    plt.close(fig)
    print(f"  Saved {fig_path}")

    return {
        "sound_horizon_dy": float(sound_horizon),
        "bjorken_eta_s_zero_lag_fm2": {str(k): float(v[0]) for k, v in eta_curves.items()},
        "bjorken_c_tau_zero_lag_fm2": {str(k): float(v[0]) for k, v in tau_pi_curves.items()},
        "bjorken_mean_pt_mev": {str(k): float(v * 1e3) for k, v in mean_pts_gev.items()},
        "bulk_enhancement_ratio_dy0": float(corr_bulk_full[0] / corr_conf_full[0]),
    }


def run_inhomogeneous_3d_study(out_dir: Path) -> dict:
    print("\n=== Part 2: 3+1D Inhomogeneous Moving Fireball [p_T] Adjoint Study ===")
    t0 = time.perf_counter()

    eos = TransportEOS(
        cs2_val=1.0 / 3.0,
        eta_over_s=0.12,
        c_tau_pi=5.0,
        zeta_over_s_max=0.03,
        T_peak=0.95,
        width_T=0.20,
    )
    grid_shape = (20, 20, 24)
    box_lengths = (16.0, 16.0, 12.0)
    tau_grid = jnp.geomspace(0.6, 3.8, 80, dtype=jnp.float32)

    x = jnp.linspace(-8.0, 8.0, grid_shape[0], endpoint=False, dtype=jnp.float32)
    y = jnp.linspace(-8.0, 8.0, grid_shape[1], endpoint=False, dtype=jnp.float32)
    eta = jnp.linspace(-6.0, 6.0, grid_shape[2], endpoint=False, dtype=jnp.float32)
    X, Y, E = jnp.meshgrid(x, y, eta, indexing="ij")

    # Realistic elliptic 3+1D fireball (R_x = 2.6 fm, R_y = 3.5 fm, plateau in eta_s)
    # Pressure gradients naturally generate strong radial + elliptic flow during expansion!
    r_ell_sq = (X / 2.6) ** 2 + (Y / 3.5) ** 2
    eta_env = jnp.exp(-((jnp.maximum(jnp.abs(E) - 1.0, 0.0) / 1.5) ** 2))
    eps_init = (0.10 + 24.0 * jnp.exp(-0.5 * r_ell_sq) * eta_env).astype(jnp.float32)

    # Mild initial pre-equilibrium radial push + nonlinear hydro acceleration
    ux_init = (0.06 * (X / 2.6) * jnp.exp(-0.4 * r_ell_sq) * eta_env).astype(jnp.float32)
    uy_init = (0.04 * (Y / 3.5) * jnp.exp(-0.4 * r_ell_sq) * eta_env).astype(jnp.float32)
    z = jnp.zeros_like(eps_init)
    phi_init = jnp.stack([eps_init, ux_init, uy_init, z, z, z, z, z, z, z], axis=-1)

    bg_traj = evolve_nonlinear_background(eos, phi_init, tau_grid, box_lengths)
    jax.block_until_ready(bg_traj)
    t_bg = time.perf_counter() - t0

    phi_f = bg_traj[-1]
    u_perp_f = jnp.sqrt(phi_f[..., 1] ** 2 + phi_f[..., 2] ** 2)
    gamma_f = jnp.sqrt(1.0 + jnp.sum(phi_f[..., 1:4] ** 2, axis=-1))
    v_perp_max = float(jnp.max(u_perp_f / gamma_f))
    print(f"  3+1D background evolved in {t_bg:.2f} s | Peak radial velocity v_perp = {v_perp_max:.3f} c")

    y_bins = jnp.linspace(-2.5, 2.5, 15, dtype=jnp.float32)
    T_cut = 0.55  # ~108 MeV smooth halo cutoff

    t1 = time.perf_counter()
    w_full, mean_pt_y, dN_dy = build_3d_pt_fluctuation_weights(
        eos, phi_f, float(tau_grid[-1]), y_bins, box_lengths, T_freezeout_cut=T_cut,
        include_velocity_weights=True, include_viscous_df=True,
    )
    w_no_vel, _, _ = build_3d_pt_fluctuation_weights(
        eos, phi_f, float(tau_grid[-1]), y_bins, box_lengths, T_freezeout_cut=T_cut,
        include_velocity_weights=False, include_viscous_df=True,
    )
    w_no_df, _, _ = build_3d_pt_fluctuation_weights(
        eos, phi_f, float(tau_grid[-1]), y_bins, box_lengths, T_freezeout_cut=T_cut,
        include_velocity_weights=True, include_viscous_df=False,
    )

    cov_full = inhomogeneous_pt_covariance_matrix(
        eos, bg_traj, tau_grid, w_full, box_lengths, T_noise_cut=T_cut
    )
    cov_no_vel = inhomogeneous_pt_covariance_matrix(
        eos, bg_traj, tau_grid, w_no_vel, box_lengths, T_noise_cut=T_cut
    )
    cov_no_df = inhomogeneous_pt_covariance_matrix(
        eos, bg_traj, tau_grid, w_no_df, box_lengths, T_noise_cut=T_cut
    )
    jax.block_until_ready((cov_full, cov_no_vel, cov_no_df))
    t_adj = time.perf_counter() - t1

    mid = y_bins.size // 2  # y = 0
    var_full_mid = float(cov_full[mid, mid])
    var_novel_mid = float(cov_no_vel[mid, mid])
    radial_boost_factor = var_full_mid / max(var_novel_mid, 1e-15)
    sigma_pt_rel_pct = 100.0 * np.sqrt(var_full_mid)
    mean_pt_mid_mev = float(mean_pt_y[mid]) * HBARC_GEV_FM * 1e3

    print(f"  3x15 backward 3+1D adjoint covariance runs completed in {t_adj:.2f} s")
    print(f"  Midrapidity <p_T>(y=0) = {mean_pt_mid_mev:.1f} MeV | dN/dy(0) = {float(dN_dy[mid]):.1f}")
    print(f"  sigma_[p_T] / <p_T> (y=0) = {sigma_pt_rel_pct:.3f}% (full) vs {100*np.sqrt(var_novel_mid):.3f}% (no radial-flow Doppler)")
    print(f"  Radial-flow velocity-fluctuation amplification of <[p_T]^2>: {radial_boost_factor:.2f}x")

    # Plot Figure 2
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7), constrained_layout=True)

    # Panel A: Midrapidity transverse energy density & collective velocity field
    ax = axes[0]
    eta_mid_idx = grid_shape[2] // 2
    eps_slice = np.asarray(phi_f[:, :, eta_mid_idx, 0]) * HBARC_GEV_FM  # GeV / fm^3
    vx_slice = np.asarray(phi_f[:, :, eta_mid_idx, 1] / gamma_f[:, :, eta_mid_idx])
    vy_slice = np.asarray(phi_f[:, :, eta_mid_idx, 2] / gamma_f[:, :, eta_mid_idx])
    x_np, y_np = np.asarray(x), np.asarray(y)

    im0 = ax.pcolormesh(x_np, y_np, eps_slice.T, shading="auto", cmap="inferno")
    cb0 = fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.03)
    cb0.set_label(r"$\epsilon_0(\tau_f, x, y, 0)\ \ [\mathrm{GeV/fm^3}]$")
    # Mask velocity arrows in the cold vacuum halo outside the fireball
    fluid_q = eps_slice > 0.025
    vx_plot = np.where(fluid_q, vx_slice, np.nan)
    vy_plot = np.where(fluid_q, vy_slice, np.nan)
    step_q = 2
    ax.quiver(
        x_np[::step_q],
        y_np[::step_q],
        vx_plot[::step_q, ::step_q].T,
        vy_plot[::step_q, ::step_q].T,
        color="cyan",
        scale=2.2,
        width=0.007,
    )
    ax.set_xlabel(r"$x\ \ [\mathrm{fm}]$")
    ax.set_ylabel(r"$y\ \ [\mathrm{fm}]$")
    ax.set_title(rf"(a) 3+1D Fireball at $\tau_f={float(tau_grid[-1]):.1f}$ fm ($v_\perp^{{\max}}={v_perp_max:.2f}c$)")
    ax.set_aspect("equal")

    # Panel B: Full 2D rapidity covariance matrix C_{p_T}(y_1, y_2)
    ax = axes[1]
    y_np_bins = np.asarray(y_bins)
    cov_scaled = np.asarray(cov_full) * 1e4
    vmax_c = np.percentile(np.abs(cov_scaled), 96) * 1.15
    im1 = ax.pcolormesh(
        y_np_bins, y_np_bins, cov_scaled.T, shading="auto", cmap="RdBu_r", vmin=-vmax_c, vmax=vmax_c
    )
    cb1 = fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.03)
    cb1.set_label(r"$\langle \delta[p_T](y_1)\delta[p_T](y_2)\rangle / \langle p_T\rangle^2\ \ [\times 10^{-4}]$")
    ax.set_xlabel(r"Rapidity $y_1$")
    ax.set_ylabel(r"Rapidity $y_2$")
    ax.set_title(r"(b) 3+1D Fireball Covariance $C_{p_T}(y_1, y_2)$ (Adjoint)")
    ax.set_aspect("equal")

    # Panel C: Mechanism decomposition along y_1 = 0 slice
    ax = axes[2]
    ax.plot(
        y_np_bins,
        np.asarray(cov_full[mid, :]) * 1e4,
        "o-",
        lw=2.3,
        ms=4.5,
        color="#d95f02",
        label=rf"Full 3+1D ($\delta\epsilon + \mathbf{{v}}_0\cdot\delta\mathbf{{u}} + \delta f$, {radial_boost_factor:.2f}$\times$)",
    )
    ax.plot(
        y_np_bins,
        np.asarray(cov_no_df[mid, :]) * 1e4,
        "s--",
        lw=1.9,
        ms=4.0,
        color="#2b5c8f",
        label=r"Ideal CF freeze-out ($\delta\epsilon + \mathbf{v}_0\cdot\delta\mathbf{u}$, no $\delta f$)",
    )
    ax.plot(
        y_np_bins,
        np.asarray(cov_no_vel[mid, :]) * 1e4,
        "^:",
        lw=2.0,
        ms=4.5,
        color="#1b9e77",
        label=r"No radial-flow Doppler ($\delta\mathbf{u}$ coupling off)",
    )
    ax.axhline(0.0, color="gray", lw=0.8, alpha=0.5)
    ax.set_xlabel(r"Target rapidity $y$ (with reference $y_{\mathrm{ref}} = 0$)")
    ax.set_ylabel(r"$C_{p_T}(0, y) / \langle p_T\rangle^2\ \ [\times 10^{-4}]$")
    ax.set_title("(c) Radial-Flow Doppler Amplification of $[p_T]$")
    ax.legend(frameon=True, fontsize=8.8)
    ax.grid(True, alpha=0.25)

    fig_path = out_dir / "inhomogeneous_3d_fireball_pt_covariance.png"
    fig.savefig(fig_path, dpi=180)
    paper_fig_dir = out_dir.parents[1] / "paper" / "figures"
    paper_fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(paper_fig_dir / "inhomogeneous_3d_fireball_pt_covariance.pdf")
    plt.close(fig)
    print(f"  Saved {fig_path}")

    return {
        "fireball_v_perp_max_c": v_perp_max,
        "fireball_mean_pt_y0_mev": mean_pt_mid_mev,
        "fireball_dN_dy0": float(dN_dy[mid]),
        "sigma_pt_over_pt_y0_percent_full": sigma_pt_rel_pct,
        "sigma_pt_over_pt_y0_percent_no_flow_coupling": float(100.0 * np.sqrt(var_novel_mid)),
        "radial_flow_variance_amplification": radial_boost_factor,
        "adjoint_study_wall_time_s": float(t_adj),
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_bj = run_bjorken_study(out_dir)
    res_3d = run_inhomogeneous_3d_study(out_dir)

    summary = {**res_bj, **res_3d}
    json_path = out_dir / "pt_study_results.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved quantitative summary to {json_path}")


if __name__ == "__main__":
    main()
