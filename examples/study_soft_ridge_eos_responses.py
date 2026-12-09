"""3+1D Soft-Particle (Delta eta, Delta phi) Ridge, QCD Crossover EoS, and Hydrodynamic Linear Responses.

Computes on GPU via spectral Green's functions and single-pass backward 3+1D adjoints:
  1. Two-particle 2D (Delta eta, Delta phi) Ridge correlation C(Delta eta, Delta phi) in 200 GeV
     Au+Au (20-30% centrality) under the Lattice QCD Crossover EoS, comparing:
       - Softer particles:     0.15 <= p_T <= 0.50 GeV/c
       - Harder bulk hadrons:  0.50 <= p_T <= 2.00 GeV/c
       - Inclusive bulk:       0.15 <= p_T <= 2.00 GeV/c
     and decomposing into Initial Longitudinal Flux Tubes vs In-Medium QGP Thermal FDT Noise,
     plus longitudinal harmonic correlators V_{n,Delta}(Delta eta) and p_T-differential v_2{2}, v_3{2}.
  2. Equation of State (EoS) thermodynamics & Hydrodynamic Linear Responses across:
       - Conformal QGP (c_s^2 = 1/3, zeta/s = 0)
       - Lattice QCD Crossover (c_{s,min}^2 = 0.142 at T_c ≈ 155 MeV, zeta/s_max = 0.06)
       - Softened Critical-like EoS (c_{s,min}^2 = 0.076 near T_c, zeta/s_max = 0.10)
     including 3D retarded Green's function acoustic/shear wave shells G_{eps,eps}(Delta x, 0, Delta eta_s),
     3+1D initial-state Fréchet sensitivity maps g_{[p_T], eps}(tau_0, x, y, 0) and g_{v_2, eps}(tau_0, x, y, 0),
     and macroscopic response coefficients kappa_{p_T} and kappa_2 = v_2 / varepsilon_2.

Generates:
  - `docs/figures/soft_ridge_deta_dphi.png` & `paper/figures/soft_ridge_deta_dphi.pdf`
  - `docs/figures/eos_and_hydro_responses.png` & `paper/figures/eos_and_hydro_responses.pdf`
  - `docs/figures/soft_ridge_eos_responses_results.json`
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
from matplotlib import cm
import numpy as np

from spectralhydro import (
    TransportEOS,
    compute_3d_hydro_response_coefficients,
    compute_bjorken_spacetime_response_shell,
    compute_two_particle_ridge_deta_dphi,
    evaluate_eos_thermodynamics,
    evolve_nonlinear_background,
    optical_glauber_auau_3d,
)


def _azimuthal_fwhm_rad(dphi: np.ndarray, profile: np.ndarray) -> float:
    """Compute near-side azimuthal FWHM (in radians) around Delta phi = 0 above ZYAM minimum."""
    near_mask = (dphi >= -0.5 * np.pi) & (dphi <= 0.5 * np.pi)
    phi_sub = dphi[near_mask]
    y_sub = profile[near_mask] - np.min(profile[near_mask])
    peak = float(np.max(y_sub))
    if peak <= 1e-15:
        return 0.0
    half = 0.5 * peak
    right_mask = phi_sub >= 0.0
    phi_r = phi_sub[right_mask]
    y_r = y_sub[right_mask]
    # Interpolate half-maximum crossing on [0, pi/2]
    below = np.where(y_r <= half)[0]
    if len(below) == 0:
        return float(np.pi)
    i1 = int(below[0])
    if i1 == 0:
        return 0.0
    i0 = i1 - 1
    denom = max(float(y_r[i0] - y_r[i1]), 1e-15)
    frac = float(y_r[i0] - half) / denom
    hwhm = float(phi_r[i0] + frac * (phi_r[i1] - phi_r[i0]))
    return 2.0 * abs(hwhm)


def main() -> None:
    t_start = time.perf_counter()
    root_dir = Path(__file__).resolve().parents[1]
    docs_dir = root_dir / "docs" / "figures"
    paper_dir = root_dir / "paper" / "figures"
    docs_dir.mkdir(parents=True, exist_ok=True)
    paper_dir.mkdir(parents=True, exist_ok=True)

    print(f"JAX devices: {jax.devices()}")

    # =========================================================================
    # 1. Define the three Equations of State
    # =========================================================================
    # Exact vacuum-limit EoS (eps_reg=1e-6) for continuum thermodynamics & Bjorken Green's shells
    eos_continuum = {
        "Conformal": TransportEOS(eta_over_s=0.10, zeta_over_s_max=0.0, eps_reg=1e-6),
        "Lattice QCD": TransportEOS.lattice_qcd(eta_over_s=0.10, zeta_over_s_max=0.06, eps_reg=1e-6),
        "Softened Critical": TransportEOS.soft_critical_qcd(eta_over_s=0.10, zeta_over_s_max=0.10, eps_reg=1e-6),
    }
    # Halo-regularized EoS (eps_reg=0.22) for 3+1D high-contrast Optical Glauber evolution
    eos_models = {
        "Conformal": TransportEOS(eta_over_s=0.10, zeta_over_s_max=0.0, eps_reg=0.22),
        "Lattice QCD": TransportEOS.lattice_qcd(eta_over_s=0.10, zeta_over_s_max=0.06, eps_reg=0.22),
        "Softened Critical": TransportEOS.soft_critical_qcd(eta_over_s=0.10, zeta_over_s_max=0.10, eps_reg=0.22),
    }

    eos_thermo = {}
    eos_shells = {}
    print("\n[1/3] Evaluating EoS thermodynamics and 3D retarded Green's function wave shells...")
    for label, eos_obj in eos_continuum.items():
        eos_thermo[label] = evaluate_eos_thermodynamics(eos_obj)
        eos_shells[label] = compute_bjorken_spacetime_response_shell(eos_obj)
        print(
            f"  {label:18s} | min c_s^2 = {eos_thermo[label]['cs2_min']:.3f} "
            f"at T = {eos_thermo[label]['T_cs2_min_mev']:.1f} MeV "
            f"| max (e-3p)/T^4 = {eos_thermo[label]['trace_anomaly_max']:.2f} "
            f"| sound horizon = {eos_shells[label]['sound_horizon_fm']:.2f} fm"
        )

    # =========================================================================
    # 2. 3+1D Au+Au 200 GeV (20-30% centrality, b = 7.22 fm) Ridge & EoS Response
    # =========================================================================
    grid = (24, 24, 20)
    box = (28.0, 28.0, 12.0)
    b_20_30 = 7.22  # 20-30% Au+Au (N_part ≈ 163.3)
    gl_init = optical_glauber_auau_3d(
        b_20_30, grid, box, kappa_eps=105.0, eps_floor=0.30, dtype=jnp.float32
    )
    tau_f = 4.10
    taus = jnp.linspace(0.60, tau_f, 100, dtype=jnp.float32)

    print("\n[2/3] Evolving 3+1D Au+Au 20-30% fireball & computing linear response coefficients across EoS...")
    bg_by_eos = {}
    resp_by_eos = {}
    # Fixed physical freeze-out temperature threshold T_cut = 0.75 fm^-1 (~148 MeV, above halo T <= 125 MeV)
    T_cut_fixed = 0.75
    for label, eos_obj in eos_models.items():
        t_e0 = time.perf_counter()
        bg_3d = evolve_nonlinear_background(
            eos_obj,
            gl_init.phi_init,
            taus,
            box,
            use_two_thirds_dealias=False,
            regulate_halo=True,
            hypervisc_strength=0.12,
        )
        bg_3d.block_until_ready()
        bg_by_eos[label] = bg_3d

        resp = compute_3d_hydro_response_coefficients(
            eos_obj,
            bg_3d,
            taus,
            gl_init,
            box,
            T_freezeout_cut=T_cut_fixed,
            hypervisc_strength=0.12,
        )
        resp["T_cut_fm"] = T_cut_fixed
        resp_by_eos[label] = resp
        print(
            f"  {label:18s} ({time.perf_counter() - t_e0:.2f}s) | <p_T> = {resp['mean_pt_mev']:.1f} MeV "
            f"| kappa_pT = {resp['kappa_pt']:.3f} | v_2/eps_2 = {resp['kappa_2']:.3f} "
            f"| sigma_pT/<p_T> = {resp['sigma_pt_total_pct']:.3f}%"
        )

    # =========================================================================
    # 3. Compute 2D (Delta eta, Delta phi) Ridge for Softer vs Harder Particles
    # =========================================================================
    print("\n[3/3] Computing 2D (Delta eta, Delta phi) Ridge for Softer vs Harder particles (Lattice QCD EoS)...")
    eos_lqcd = eos_models["Lattice QCD"]
    bg_lqcd = bg_by_eos["Lattice QCD"]
    T_cut_lqcd = resp_by_eos["Lattice QCD"]["T_cut_fm"]

    pt_windows = {
        "Soft": (0.15, 0.50),
        "Harder": (0.50, 2.00),
        "Inclusive": (0.15, 2.00),
    }
    ridge_results = {}
    for w_name, pt_win in pt_windows.items():
        t_r0 = time.perf_counter()
        res = compute_two_particle_ridge_deta_dphi(
            eos_lqcd,
            bg_lqcd,
            taus,
            gl_init,
            box,
            pt_window_gev=pt_win,
            etap_max=2.0,
            n_etap_bins=9,
            m_max=4,
            T_freezeout_cut=T_cut_lqcd,
            flux_tube_kappa=0.78,
            flux_tube_sigma_perp_fm=0.50,
            flux_tube_xi_eta=5.0,
            hypervisc_strength=0.12,
        )
        ridge_results[w_name] = res
        print(
            f"  {w_name:9s} [{pt_win[0]:.2f}, {pt_win[1]:.2f}] GeV/c ({time.perf_counter() - t_r0:.2f}s) "
            f"| dN_ch/deta = {res['dN_detap_mid']:5.1f} | v_2{{2}} = {res['v2_rms_mid']:.4f} "
            f"| v_3{{2}} = {res['v3_rms_mid']:.4f}"
        )

    # Fine p_T-differential scan of v_2{2}(p_T) and v_3{2}(p_T) at midrapidity
    pt_bins_diff = [(0.15, 0.35), (0.35, 0.60), (0.60, 0.95), (0.95, 1.40), (1.40, 2.00)]
    pt_centers_gev = []
    v2_diff_list = []
    v3_diff_list = []
    for p_lo, p_hi in pt_bins_diff:
        r_bin = compute_two_particle_ridge_deta_dphi(
            eos_lqcd,
            bg_lqcd,
            taus,
            gl_init,
            box,
            pt_window_gev=(p_lo, p_hi),
            etap_max=0.5,
            n_etap_bins=3,
            m_max=3,
            T_freezeout_cut=T_cut_lqcd,
            flux_tube_kappa=0.78,
            flux_tube_sigma_perp_fm=0.50,
            flux_tube_xi_eta=5.0,
            hypervisc_strength=0.12,
        )
        pt_centers_gev.append(0.5 * (p_lo + p_hi))
        v2_diff_list.append(r_bin["v2_rms_mid"])
        v3_diff_list.append(r_bin["v3_rms_mid"])

    # Also evaluate Soft Ridge under Conformal EoS to quantify EoS sensitivity on the Soft Ridge
    ridge_soft_conformal = compute_two_particle_ridge_deta_dphi(
        eos_models["Conformal"],
        bg_by_eos["Conformal"],
        taus,
        gl_init,
        box,
        pt_window_gev=(0.15, 0.50),
        etap_max=2.0,
        n_etap_bins=9,
        m_max=4,
        T_freezeout_cut=resp_by_eos["Conformal"]["T_cut_fm"],
        flux_tube_kappa=0.78,
        flux_tube_sigma_perp_fm=0.50,
        flux_tube_xi_eta=5.0,
        hypervisc_strength=0.12,
    )

    # =========================================================================
    # Plot 1: Two-Particle (Delta eta, Delta phi) Soft Ridge vs Harder Particles
    # =========================================================================
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 11.0,
            "legend.fontsize": 8.8,
        }
    )

    r_soft = ridge_results["Soft"]
    r_hard = ridge_results["Harder"]
    deta = r_soft["deta_grid"]
    dphi = r_soft["dphi_grid"]

    # Restrict 2D surface to |Delta eta| <= 3.5 where pair statistics/acceptance are clean
    eta_mask = np.abs(deta) <= 3.51
    deta_sub = deta[eta_mask]
    C_soft_2d = 1e3 * r_soft["C_fluc_2d"][eta_mask, :]

    fig1 = plt.figure(figsize=(14.4, 10.6))
    gs1 = fig1.add_gridspec(2, 2, hspace=0.30, wspace=0.25)

    # Panel (a): 3D Surface of the Fluctuation-Driven Soft Ridge (0.15 <= p_T <= 0.50 GeV/c)
    ax1a = fig1.add_subplot(gs1[0, 0], projection="3d")
    PHI_M, ETA_M = np.meshgrid(dphi, deta_sub)
    surf = ax1a.plot_surface(
        ETA_M,
        PHI_M,
        C_soft_2d,
        cmap=cm.coolwarm,
        linewidth=0.2,
        antialiased=True,
        alpha=0.95,
        rcount=len(deta_sub),
        ccount=len(dphi),
    )
    ax1a.view_init(elev=27, azim=-56)
    ax1a.set_xlabel(r"$\Delta\eta$", labelpad=7)
    ax1a.set_ylabel(r"$\Delta\phi$ [rad]", labelpad=7)
    ax1a.set_zlabel(r"$10^3\,C_{\mathrm{fluc}}$", labelpad=5)
    ax1a.set_yticks([-0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi])
    ax1a.set_yticklabels([r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$"])
    ax1a.set_title(
        "(a) 2D Soft-Particle Ridge ($0.15 \\leq p_T \\leq 0.50$ GeV/$c$)\n"
        "Au+Au 200 GeV (20--30%), Lattice QCD Crossover EoS",
        pad=10,
    )
    cb1a = fig1.colorbar(surf, ax=ax1a, shrink=0.60, pad=0.16)
    cb1a.set_label(r"$10^3\,C_{\mathrm{fluc}}(\Delta\eta,\Delta\phi)$")

    # Panel (b): Long-Range Azimuthal Ridge Profile (1.5 <= |Delta eta| <= 3.0): Soft vs Harder
    ax1b = fig1.add_subplot(gs1[0, 1])
    lr_mask = (np.abs(deta) >= 1.49) & (np.abs(deta) <= 3.01)
    soft_lr_tot = 1e3 * np.mean(r_soft["C_fluc_2d"][lr_mask, :], axis=0)
    soft_lr_init = 1e3 * np.mean(r_soft["C_init_2d"][lr_mask, :], axis=0)
    soft_lr_hyd = 1e3 * np.mean(r_soft["C_hydro_2d"][lr_mask, :], axis=0)
    hard_lr_tot = 1e3 * np.mean(r_hard["C_fluc_2d"][lr_mask, :], axis=0)

    # ZYAM-subtracted profiles to directly compare near-side azimuthal collimation width
    soft_zyam = soft_lr_tot - np.min(soft_lr_tot)
    hard_zyam = hard_lr_tot - np.min(hard_lr_tot)
    fwhm_soft = _azimuthal_fwhm_rad(dphi, soft_lr_tot)
    fwhm_hard = _azimuthal_fwhm_rad(dphi, hard_lr_tot)

    ax1b.plot(
        dphi,
        soft_zyam,
        color="#1f77b4",
        lw=2.5,
        label=f"Soft ($0.15 \\leq p_T \\leq 0.50$ GeV/$c$), FWHM = {fwhm_soft:.2f} rad",
    )
    ax1b.plot(
        dphi,
        soft_lr_init - np.min(soft_lr_tot),
        color="#1f77b4",
        lw=1.7,
        ls="--",
        label="Soft: Initial Flux Tubes (ZYAM-shifted)",
    )
    ax1b.plot(
        dphi,
        10.0 * (soft_lr_hyd - np.min(soft_lr_hyd)),
        color="#2ca02c",
        lw=1.7,
        ls=":",
        label=r"Soft: $10\times$ In-Medium Thermal FDT ($|\Delta\eta| \geq 1.5$)",
    )
    ax1b.plot(
        dphi,
        hard_zyam,
        color="#d62728",
        lw=2.4,
        ls="-.",
        label=f"Harder ($0.50 \\leq p_T \\leq 2.0$ GeV/$c$), FWHM = {fwhm_hard:.2f} rad",
    )
    ax1b.axvline(0.0, color="gray", lw=0.9, ls=":")
    ax1b.set_xlim(-0.5 * np.pi, 1.5 * np.pi)
    ax1b.set_xticks([-0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi])
    ax1b.set_xticklabels([r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$"])
    ax1b.set_xlabel(r"Relative Azimuth $\Delta\phi$ [rad]")
    ax1b.set_ylabel(r"$10^3\,\Delta C_{\mathrm{ZYAM}}(1.5 \leq |\Delta\eta| \leq 3.0)$")
    ax1b.set_title("(b) Long-Range Azimuthal Ridge Collimation: Softer vs Harder")
    ax1b.grid(True, alpha=0.28)
    ax1b.legend(loc="upper right", framealpha=0.92)

    # Panel (c): Near-Side Longitudinal Ridge Cut (Delta phi = 0) Decomposition
    ax1c = fig1.add_subplot(gs1[1, 0])
    idx_phi0 = int(np.argmin(np.abs(dphi - 0.0)))
    ax1c.plot(
        deta_sub,
        1e3 * r_soft["C_fluc_2d"][eta_mask, idx_phi0],
        color="#1f77b4",
        lw=2.6,
        marker="o",
        ms=4.5,
        label="Soft Total Ridge ($0.15 \\leq p_T \\leq 0.50$ GeV/$c$)",
    )
    ax1c.plot(
        deta_sub,
        1e3 * r_soft["C_init_2d"][eta_mask, idx_phi0],
        color="#ff7f0e",
        lw=2.1,
        ls="--",
        label="Soft: Initial Longitudinal Flux Tubes",
    )
    ax1c.plot(
        deta_sub,
        1e3 * r_soft["C_hydro_2d"][eta_mask, idx_phi0],
        color="#2ca02c",
        lw=2.1,
        ls="-.",
        label="Soft: In-Medium Hydrodynamic FDT Noise",
    )
    ax1c.plot(
        deta_sub,
        1e3 * ridge_soft_conformal["C_fluc_2d"][eta_mask, idx_phi0],
        color="#9467bd",
        lw=1.8,
        ls=":",
        label="Soft Total Ridge (Conformal $c_s^2 = 1/3$ EoS)",
    )
    ax1c.plot(
        deta_sub,
        1e3 * r_hard["C_fluc_2d"][eta_mask, idx_phi0],
        color="#d62728",
        lw=2.0,
        marker="s",
        ms=4.0,
        alpha=0.88,
        label="Harder Total Ridge ($0.50 \\leq p_T \\leq 2.0$ GeV/$c$)",
    )
    ax1c.set_ylim(-0.6, 14.2)
    ax1c.set_xlabel(r"Relative Pseudorapidity $\Delta\eta$")
    ax1c.set_ylabel(r"Near-Side $10^3\,C_{\mathrm{fluc}}(\Delta\eta, \Delta\phi = 0)$")
    ax1c.set_title(r"(c) Near-Side ($\Delta\phi = 0$) Longitudinal Ridge & EoS Effect")
    ax1c.grid(True, alpha=0.28)
    ax1c.legend(loc="upper right", framealpha=0.92)

    # Panel (d): Longitudinal Harmonic Correlators V_{n,Delta}(Delta eta) & p_T-differential v_n{2}(p_T)
    ax1d = fig1.add_subplot(gs1[1, 1])
    pos_eta_mask = (deta >= -0.01) & (deta <= 3.51)
    deta_pos = deta[pos_eta_mask]
    ax1d.plot(
        deta_pos,
        1e4 * r_soft["V_n_fluc"][2, pos_eta_mask],
        color="#1f77b4",
        lw=2.3,
        marker="o",
        ms=4.5,
        label=r"Soft $10^4\,V_{2\Delta}^{\mathrm{fluc}}(\Delta\eta)$ ($0.15$--$0.50$ GeV/$c$)",
    )
    ax1d.plot(
        deta_pos,
        1e4 * r_soft["V_n_fluc"][3, pos_eta_mask],
        color="#2ca02c",
        lw=2.3,
        marker="^",
        ms=4.8,
        label=r"Soft $10^4\,V_{3\Delta}^{\mathrm{fluc}}(\Delta\eta)$ (100% fluctuation)",
    )
    ax1d.plot(
        deta_pos,
        1e4 * r_soft["V_n_fluc"][1, pos_eta_mask],
        color="#7f7f7f",
        lw=1.9,
        ls="--",
        label=r"Soft $10^4\,V_{1\Delta}^{\mathrm{fluc}}(\Delta\eta)$ (dipole $n=1$)",
    )
    ax1d.plot(
        deta_pos,
        1e4 * r_hard["V_n_fluc"][2, pos_eta_mask],
        color="#d62728",
        lw=2.1,
        ls="-.",
        marker="s",
        ms=4.2,
        label=r"Harder $10^4\,V_{2\Delta}^{\mathrm{fluc}}(\Delta\eta)$ ($0.50$--$2.0$ GeV/$c$)",
    )
    ax1d.plot(
        deta_pos,
        1e4 * r_hard["V_n_fluc"][3, pos_eta_mask],
        color="#ff7f0e",
        lw=2.1,
        ls=":",
        marker="d",
        ms=4.5,
        label=r"Harder $10^4\,V_{3\Delta}^{\mathrm{fluc}}(\Delta\eta)$ ($0.50$--$2.0$ GeV/$c$)",
    )
    ax1d.axhline(0.0, color="black", lw=0.8, alpha=0.5)
    ax1d.set_ylim(-1.0, 16.5)
    ax1d.set_xlabel(r"Pseudorapidity Separation $|\Delta\eta|$")
    ax1d.set_ylabel(r"Harmonic Correlator $10^4\,V_{n\Delta}^{\mathrm{fluc}}(\Delta\eta)$")
    ax1d.set_title(r"(d) Fluctuation Flow Harmonics $V_{n\Delta}(\Delta\eta)$: Soft vs Harder")
    ax1d.grid(True, alpha=0.28)
    ax1d.legend(loc="upper right", framealpha=0.92, fontsize=8.1)

    # Inset in Panel (d): p_T-differential v_2{2}(p_T) and v_3{2}(p_T) placed in open central-right space
    ax_ins = ax1d.inset_axes([0.48, 0.34, 0.48, 0.30])
    ax_ins.plot(pt_centers_gev, v2_diff_list, "o-", color="#1f77b4", lw=1.8, ms=4.0, label=r"$v_2\{2\}(p_T)$")
    ax_ins.plot(pt_centers_gev, v3_diff_list, "^--", color="#2ca02c", lw=1.8, ms=4.0, label=r"$v_3\{2\}(p_T)$")
    ax_ins.axvspan(0.15, 0.50, color="#1f77b4", alpha=0.12)
    ax_ins.set_xlabel(r"$p_T$ [GeV/$c$]", fontsize=8.0, labelpad=1)
    ax_ins.set_ylabel(r"$v_n\{2\}$", fontsize=8.0, labelpad=2)
    ax_ins.tick_params(labelsize=7.5)
    ax_ins.grid(True, alpha=0.25)
    ax_ins.legend(loc="upper left", fontsize=7.4, framealpha=0.9)

    for out_p in [
        docs_dir / "soft_ridge_deta_dphi.png",
        paper_dir / "soft_ridge_deta_dphi.png",
        paper_dir / "soft_ridge_deta_dphi.pdf",
    ]:
        fig1.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig1)

    # =========================================================================
    # Plot 2: QCD Crossover Equation of State & Linear Hydrodynamic Responses
    # =========================================================================
    fig2, axes2 = plt.subplots(2, 3, figsize=(17.2, 10.2))
    fig2.subplots_adjust(hspace=0.34, wspace=0.36)

    colors_eos = {
        "Conformal": "#1f77b4",
        "Lattice QCD": "#d62728",
        "Softened Critical": "#2ca02c",
    }
    styles_eos = {
        "Conformal": "--",
        "Lattice QCD": "-",
        "Softened Critical": "-.",
    }

    # Panel (a): Speed of Sound c_s^2(T) and Pressure-to-Energy Ratio p/eps(T)
    ax2a = axes2[0, 0]
    for label in ["Conformal", "Lattice QCD", "Softened Critical"]:
        th = eos_thermo[label]
        ax2a.plot(
            th["T_mev"],
            th["cs2"],
            color=colors_eos[label],
            ls=styles_eos[label],
            lw=2.5,
            label=f"{label}: $c_s^2(T)$ (min {th['cs2_min']:.3f})",
        )
        ax2a.plot(
            th["T_mev"],
            th["p_over_eps"],
            color=colors_eos[label],
            ls=":",
            lw=1.5,
            alpha=0.75,
        )
    ax2a.axvspan(145.0, 170.0, color="#ff7f0e", alpha=0.13, label=r"QCD Crossover $T_c \approx 155$ MeV")
    ax2a.set_xlim(95.0, 440.0)
    ax2a.set_ylim(0.04, 0.37)
    ax2a.set_xlabel(r"Temperature $T$ [MeV]")
    ax2a.set_ylabel(r"$c_s^2(T) = dp/d\epsilon$ (solid) & $p/\epsilon$ (dotted)")
    ax2a.set_title(r"(a) Equation of State Stiffness $c_s^2(T)$ & Softest Point")
    ax2a.grid(True, alpha=0.28)
    ax2a.legend(loc="lower right", fontsize=8.3, framealpha=0.92)

    # Panel (b): Trace Anomaly (eps - 3p)/T^4 and Crossover Bulk Viscosity 20*(zeta/s)(T)
    ax2b = axes2[0, 1]
    for label in ["Conformal", "Lattice QCD", "Softened Critical"]:
        th = eos_thermo[label]
        ax2b.plot(
            th["T_mev"],
            th["trace_anomaly"],
            color=colors_eos[label],
            ls=styles_eos[label],
            lw=2.5,
            label=f"{label}: $(\\epsilon - 3p)/T^4$",
        )
        if np.max(th["zeta_over_s"]) > 0.0:
            ax2b.plot(
                th["T_mev"],
                50.0 * th["zeta_over_s"],
                color=colors_eos[label],
                ls=":",
                lw=1.8,
                label=f"{label}: $50 \\times (\\zeta/s)(T)$",
            )
    ax2b.axvspan(145.0, 170.0, color="#ff7f0e", alpha=0.13)
    ax2b.set_xlim(95.0, 440.0)
    ax2b.set_xlabel(r"Temperature $T$ [MeV]")
    ax2b.set_ylabel(r"Interaction Measure $(\epsilon - 3p)/T^4$")
    ax2b.set_title(r"(b) Trace Anomaly Peak & Bulk Viscosity $(\zeta/s)(T)$")
    ax2b.grid(True, alpha=0.28)
    ax2b.legend(loc="upper right", fontsize=8.2, framealpha=0.92)

    # Panel (c): 2D Space-Time Retarded Green's Function Wave Shell G_{eps,eps}(Delta x, 0, Delta eta_s)
    ax2c = axes2[0, 2]
    sh_lqcd = eos_shells["Lattice QCD"]
    xg = sh_lqcd["x_grid_fm"]
    eg = sh_lqcd["eta_grid"]
    G_2d = sh_lqcd["G_eps_eps_x_eta"].T  # (Neta, Nx)
    vmax_g = float(np.percentile(np.abs(G_2d), 99.5))
    im2c = ax2c.pcolormesh(
        xg,
        eg,
        G_2d,
        cmap="RdBu_r",
        vmin=-0.45 * vmax_g,
        vmax=vmax_g,
        shading="auto",
    )
    # Overlay acoustic horizon circle in transverse direction
    r_hor_lqcd = sh_lqcd["sound_horizon_fm"]
    r_hor_conf = eos_shells["Conformal"]["sound_horizon_fm"]
    ax2c.axvline(r_hor_lqcd, color="#d62728", ls="-", lw=1.6, label=f"LQCD horizon ({r_hor_lqcd:.2f} fm)")
    ax2c.axvline(-r_hor_lqcd, color="#d62728", ls="-", lw=1.6)
    ax2c.axvline(r_hor_conf, color="#1f77b4", ls="--", lw=1.4, label=f"Conformal ({r_hor_conf:.2f} fm)")
    ax2c.axvline(-r_hor_conf, color="#1f77b4", ls="--", lw=1.4)
    ax2c.set_xlim(-5.2, 5.2)
    ax2c.set_ylim(-2.8, 2.8)
    ax2c.set_xlabel(r"Transverse Separation $\Delta x$ [fm]")
    ax2c.set_ylabel(r"Rapidity Separation $\Delta\eta_s$")
    ax2c.set_title(r"(c) Retarded Response $G_{\epsilon\epsilon}(\Delta x, 0, \Delta\eta_s; \tau_f, \tau_0)$")
    ax2c.legend(loc="upper right", fontsize=8.0, framealpha=0.9)
    cb2c = fig2.colorbar(im2c, ax=ax2c, pad=0.02)
    cb2c.set_label(r"$G_{\epsilon\epsilon}$ [$\mathrm{fm}^{-2}$]")

    # Panel (d): 1D Radial Retarded Green's Function Acoustic/Diffusive Response across EoS
    ax2d = axes2[1, 0]
    for label in ["Conformal", "Lattice QCD", "Softened Critical"]:
        sh = eos_shells[label]
        mask_pos = sh["x_grid_fm"] >= 0.0
        ax2d.plot(
            sh["x_grid_fm"][mask_pos],
            sh["G_eps_eps_radial"][mask_pos],
            color=colors_eos[label],
            ls=styles_eos[label],
            lw=2.4,
            label=f"{label} ($r_s = {sh['sound_horizon_fm']:.2f}$ fm)",
        )
        ax2d.axvline(sh["sound_horizon_fm"], color=colors_eos[label], ls=":", lw=1.4, alpha=0.8)
    ax2d.axhline(0.0, color="black", lw=0.8, alpha=0.45)
    ax2d.set_xlim(0.0, 5.2)
    ax2d.set_xlabel(r"Radial Distance $\Delta r_\perp$ [fm]")
    ax2d.set_ylabel(r"$G_{\epsilon\epsilon}(\Delta r_\perp, \Delta\eta_s = 0)$ [$\mathrm{fm}^{-2}$]")
    ax2d.set_title(r"(d) Acoustic Wave Front vs Crossover Horizon Contraction")
    ax2d.grid(True, alpha=0.28)
    ax2d.legend(loc="upper right", fontsize=8.4, framealpha=0.92)

    # Panel (e): 3+1D Backward-Adjoint Initial-State Linear Response Map g_{[p_T], eps}(tau_0, x, y, 0)
    ax2e = axes2[1, 1]
    resp_lqcd = resp_by_eos["Lattice QCD"]
    x3 = resp_lqcd["x_grid_fm"]
    y3 = resp_lqcd["y_grid_fm"]
    g_pt_map = 1e4 * resp_lqcd["g0_pt_eps_mid_2d"].T  # (Ny, Nx)
    eps_map = resp_lqcd["eps_init_mid_2d"].T
    g_v2_map = 1e4 * resp_lqcd["g0_v2_eps_mid_2d"].T
    g_lim = float(np.max(np.abs(g_pt_map))) * 0.95

    im2e = ax2e.pcolormesh(
        x3,
        y3,
        g_pt_map,
        cmap="RdBu_r",
        vmin=-g_lim,
        vmax=g_lim,
        shading="auto",
    )
    # Solid contours: initial Glauber energy density; dashed contours: quadrupole g_{v_2, eps}
    ax2e.contour(
        x3,
        y3,
        eps_map,
        levels=4,
        colors="black",
        linewidths=1.0,
        alpha=0.55,
    )
    v2_lvl = 0.42 * float(np.max(np.abs(g_v2_map)))
    ax2e.contour(
        x3,
        y3,
        g_v2_map,
        levels=[-v2_lvl, v2_lvl],
        colors=["#2ca02c", "#ff7f0e"],
        linestyles=["--", "-"],
        linewidths=1.6,
    )
    ax2e.set_xlim(-9.5, 9.5)
    ax2e.set_ylim(-9.5, 9.5)
    ax2e.set_xlabel(r"$x$ (Reaction Plane) [fm]")
    ax2e.set_ylabel(r"$y$ (Out-of-Plane) [fm]")
    ax2e.set_title(r"(e) Adjoint Response $10^4\,\delta([p_T]/\langle p_T\rangle)/\delta\epsilon(\tau_0,x,y,0)$")
    cb2e = fig2.colorbar(im2e, ax=ax2e, pad=0.02)
    cb2e.set_label(r"$10^4\,g_{[p_T],\epsilon}(\tau_0)$ [$\mathrm{fm}^4$]")

    # Panel (f): Macroscopic Hydrodynamic Linear Response Coefficients across EoS Stiffness
    ax2f = axes2[1, 2]
    eos_names = ["Conformal", "Lattice QCD", "Softened Critical"]
    x_idx = np.arange(len(eos_names))
    width_b = 0.25

    kappa_pt_vals = [resp_by_eos[k]["kappa_pt"] for k in eos_names]
    kappa_2_vals = [resp_by_eos[k]["kappa_2"] for k in eos_names]
    sigma_pt_vals = [0.1 * resp_by_eos[k]["sigma_pt_total_pct"] for k in eos_names]

    b1 = ax2f.bar(
        x_idx - width_b,
        kappa_pt_vals,
        width_b,
        color="#1f77b4",
        label=r"$\kappa_{p_T} = (\delta[p_T]/\langle p_T\rangle)/(\delta E_0/E_0)$",
    )
    b2 = ax2f.bar(
        x_idx,
        kappa_2_vals,
        width_b,
        color="#d62728",
        label=r"$\kappa_2 = v_2 / \varepsilon_2$ (Elliptic Response)",
    )
    b3 = ax2f.bar(
        x_idx + width_b,
        sigma_pt_vals,
        width_b,
        color="#2ca02c",
        label=r"$0.1 \times (\sigma_{[p_T]}/\langle p_T\rangle\ [\%])$ (20--30%)",
    )

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2f.text(
                bar.get_x() + 0.5 * bar.get_width(),
                h + 0.006,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    ax2f.set_xticks(x_idx)
    ax2f.set_xticklabels(
        [
            f"Conformal\n($c_s^2 = {eos_thermo['Conformal']['cs2_min']:.3f}$)",
            f"Lattice QCD\n($c_{{s,\\min}}^2 = {eos_thermo['Lattice QCD']['cs2_min']:.3f}$)",
            f"Softened Crit.\n($c_{{s,\\min}}^2 = {eos_thermo['Softened Critical']['cs2_min']:.3f}$)",
        ]
    )
    ax2f.set_ylim(0.0, max(max(kappa_pt_vals), max(kappa_2_vals), max(sigma_pt_vals)) * 1.24)
    ax2f.set_ylabel("Dimensionless Linear Response Coefficient")
    ax2f.set_title("(f) EoS Stiffness Control of Hydrodynamic Responses")
    ax2f.grid(True, axis="y", alpha=0.28)
    ax2f.legend(loc="upper right", fontsize=8.1, framealpha=0.92)

    for out_p in [
        docs_dir / "eos_and_hydro_responses.png",
        paper_dir / "eos_and_hydro_responses.png",
        paper_dir / "eos_and_hydro_responses.pdf",
    ]:
        fig2.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig2)

    # Save quantitative summary JSON
    summary = {
        "runtime_sec": time.perf_counter() - t_start,
        "centrality": "20-30%",
        "b_fm": b_20_30,
        "n_part": gl_init.n_part_total,
        "eos_thermodynamics": {
            k: {
                "cs2_min": v["cs2_min"],
                "T_cs2_min_mev": v["T_cs2_min_mev"],
                "trace_anomaly_max": v["trace_anomaly_max"],
                "T_trace_anomaly_max_mev": v["T_trace_anomaly_max_mev"],
                "sound_horizon_fm": eos_shells[k]["sound_horizon_fm"],
            }
            for k, v in eos_thermo.items()
        },
        "hydro_linear_responses_20_30_auau": {
            k: {
                "mean_pt_mev": v["mean_pt_mev"],
                "dN_ch_deta": v["dN_ch_deta"],
                "kappa_pt": v["kappa_pt"],
                "varepsilon_2": v["varepsilon_2"],
                "v2_geom": v["v2_geom"],
                "kappa_2": v["kappa_2"],
                "sigma_pt_total_pct": v["sigma_pt_total_pct"],
            }
            for k, v in resp_by_eos.items()
        },
        "ridge_comparison_20_30_auau_lqcd": {
            "fwhm_dphi_soft_rad": fwhm_soft,
            "fwhm_dphi_harder_rad": fwhm_hard,
            "soft_015_050_gev": {
                "dN_detap_mid": r_soft["dN_detap_mid"],
                "v2_rms_mid": r_soft["v2_rms_mid"],
                "v3_rms_mid": r_soft["v3_rms_mid"],
                "C_fluc_peak_1e3": float(1e3 * r_soft["C_fluc_2d"][len(deta) // 2, idx_phi0]),
                "C_init_peak_1e3": float(1e3 * r_soft["C_init_2d"][len(deta) // 2, idx_phi0]),
                "C_hydro_peak_1e3": float(1e3 * r_soft["C_hydro_2d"][len(deta) // 2, idx_phi0]),
                "C_fluc_deta3_1e3": float(1e3 * r_soft["C_fluc_2d"][int(np.argmin(np.abs(deta - 3.0))), idx_phi0]),
            },
            "harder_050_200_gev": {
                "dN_detap_mid": r_hard["dN_detap_mid"],
                "v2_rms_mid": r_hard["v2_rms_mid"],
                "v3_rms_mid": r_hard["v3_rms_mid"],
                "C_fluc_peak_1e3": float(1e3 * r_hard["C_fluc_2d"][len(deta) // 2, idx_phi0]),
                "C_fluc_deta3_1e3": float(1e3 * r_hard["C_fluc_2d"][int(np.argmin(np.abs(deta - 3.0))), idx_phi0]),
            },
            "pt_differential_vn": {
                "pt_centers_gev": pt_centers_gev,
                "v2_rms": v2_diff_list,
                "v3_rms": v3_diff_list,
            },
        },
    }
    json_path = docs_dir / "soft_ridge_eos_responses_results.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved figures and summary JSON ({summary['runtime_sec']:.2f}s total) -> {json_path}")


if __name__ == "__main__":
    main()
