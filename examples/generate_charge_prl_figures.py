"""Generate all figures for the companion PRL & Supplemental Material on Net-Charge D(Delta eta).

Strictly follows Oleh Savchuk's figure style (arXiv:2402.12504):
  1. At most 3 model curves in addition to experimental data in every panel.
  2. Pure white background (no gridlines), no top title banners, in-panel (a), (b) labels.
  3. Inward major & minor ticks on all four spines (top=True, right=True, direction='in').
  4. Frameless legends (frameon=False) and primary colors (red, blue, black).
"""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
import numpy as np

from spectralhydro import (
    ALICE_276TEV_D_MEASURE_DATA,
    WB_LQCD_OMEGA_Q_DATA,
    TransportEOS,
    adjoint_charge_diffusion_variances,
    compute_3d_electric_charge_d_measure,
    evolve_nonlinear_background,
    omega_q_profile,
    optical_glauber_pbpb_3d,
)
from spectralhydro.star_auau import HBARC_GEV_FM


def apply_savchuk_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 13.5,
        "axes.labelsize": 15.5,
        "axes.linewidth": 1.25,
        "xtick.labelsize": 13.0,
        "ytick.labelsize": 13.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 6.2,
        "ytick.major.size": 6.2,
        "xtick.minor.size": 3.2,
        "ytick.minor.size": 3.2,
        "legend.fontsize": 11.6,
        "legend.frameon": False,
        "axes.grid": False,
    })


def style_ax(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which="both", direction="in", top=True, right=True)


def render_fig1_susc_and_two_wave(eos_lhc: TransportEOS, bg_276: jax.Array, taus_276: jax.Array, fig_dir: Path) -> dict:
    """FIG. 1: (a) WB lQCD omega(T) vs HRG & QGP limits; (b) 3+1D <omega(tau)>_s & Milne diffusion horizon."""
    apply_savchuk_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.2, 4.65))
    fig.patch.set_facecolor("white")

    # Panel (a): WB lQCD data (every 3rd point for clean markers) + 3 curves
    T_wb = WB_LQCD_OMEGA_Q_DATA["T_mev"]
    w_wb = WB_LQCD_OMEGA_Q_DATA["omega"]
    e_wb = WB_LQCD_OMEGA_Q_DATA["omega_err"]
    T_fine = np.linspace(125.0, 400.0, 220)
    w_fine = np.asarray(omega_q_profile(jnp.asarray(T_fine, dtype=jnp.float32), mode="lqcd"))
    ax_a.errorbar(T_wb[::3], w_wb[::3], yerr=e_wb[::3], fmt="o", color="black", markersize=5.0,
                  capsize=2.6, elinewidth=1.05, label="WB lQCD", zorder=5)
    ax_a.plot(T_fine, w_fine, "-", color="red", lw=2.3, label=r"lQCD $\omega_{\mathrm{lQCD}}(T)$")
    ax_a.axhline(1.10, ls=":", color="blue", lw=2.3, label=r"HRG ($\omega_{\mathrm{HG}} = 1.10$)")
    ax_a.axhline(0.36, ls="--", color="black", lw=1.9, label=r"Free QGP ($\omega_{\mathrm{QGP}} = 0.36$)")
    ax_a.set_xlim(120.0, 405.0)
    ax_a.set_ylim(0.18, 1.48)
    ax_a.set_xlabel(r"$T$ (MeV)")
    ax_a.set_ylabel(r"$\omega(T) = \kappa_2[Q] / \langle N_{\mathrm{ch}}^{\mathrm{prim}} \rangle$")
    ax_a.text(0.05, 0.91, "(a)", transform=ax_a.transAxes, fontsize=13.5)
    ax_a.legend(loc="upper right", handlelength=2.1, labelspacing=0.35)
    style_ax(ax_a)

    # Panel (b): Entropy-weighted <omega(T(tau))>_s and remaining Milne diffusion horizon sigma_eta^diff(tau, tau_f)
    taus_np = np.asarray(taus_276, dtype=np.float64)
    eps_t = np.asarray(bg_276[..., 0], dtype=np.float64)
    T_fm_t = np.asarray(eos_lhc.temperature(jnp.asarray(eps_t, dtype=jnp.float32)), dtype=np.float64)
    s_t = np.asarray(eos_lhc.entropy_density(jnp.asarray(eps_t, dtype=jnp.float32)), dtype=np.float64)
    act_t = 0.5 * (1.0 + np.tanh((T_fm_t - 0.69) / 0.01))
    w_s = act_t * s_t
    T_mean_fm = np.sum(w_s * T_fm_t, axis=(1, 2, 3)) / np.maximum(np.sum(w_s, axis=(1, 2, 3)), 1e-12)
    om_t = np.asarray(omega_q_profile(jnp.asarray(T_fm_t * HBARC_GEV_FM * 1e3, dtype=jnp.float32), "lqcd"))
    om_mean = np.sum(w_s * om_t, axis=(1, 2, 3)) / np.maximum(np.sum(w_s, axis=(1, 2, 3)), 1e-12)

    def diff_horizon(dq_val: float) -> np.ndarray:
        integrand = (dq_val / (2.0 * np.pi * T_mean_fm)) / (taus_np ** 2)
        rev_int = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[:-1][::-1] + integrand[1:][::-1]) * np.diff(taus_np)[::-1])])[::-1]
        return np.sqrt(2.0 * np.maximum(rev_int, 0.0))

    sig_23, sig_60 = diff_horizon(2.3), diff_horizon(6.0)
    ax_b.plot(taus_np, om_mean, "-", color="red", lw=2.3, label=r"$\langle\omega_{\mathrm{lQCD}}(\tau)\rangle_s$")
    ax_b.plot(taus_np, sig_23, "--", color="black", lw=2.05, label=r"$\sigma_\eta^{\mathrm{diff}}(\tau,\tau_f)$ ($2\pi T D_Q = 2.3$)")
    ax_b.plot(taus_np, sig_60, ":", color="blue", lw=2.35, label=r"$\sigma_\eta^{\mathrm{diff}}(\tau,\tau_f)$ ($2\pi T D_Q = 6.0$)")
    ax_b.set_xlim(0.3, 10.2)
    ax_b.set_ylim(0.0, 1.78)
    ax_b.set_xlabel(r"$\tau$ (fm/$c$)")
    ax_b.set_ylabel(r"$\langle\omega\rangle_s$,  $\sigma_\eta^{\mathrm{diff}}(\tau,\tau_f)$")
    ax_b.text(0.05, 0.91, "(b) Pb–Pb 2.76 TeV (0–5%)", transform=ax_b.transAxes, fontsize=13.0)
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.98, 0.87), handlelength=2.1, labelspacing=0.35)
    style_ax(ax_b)
    fig.tight_layout(pad=0.9, w_pad=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"prl_charge_susc_and_two_wave.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    return {"om_0": float(om_mean[0]), "om_f": float(om_mean[-1]), "sig23_0": float(sig_23[0]), "sig23_tau5": float(np.interp(5.0, taus_np, sig_23))}


def render_fig3_diffusivity_and_cms(
    eos_lhc: TransportEOS, bg_276: jax.Array, taus_276: jax.Array, box_276: tuple, cached_json: dict, fig_dir: Path
) -> dict:
    """FIG. 3: (a) D^corr(Delta eta = 1.6) vs 2pi T D_Q constraint; (b) CMS 5.02 TeV 0.5 < p_T < 3.0 GeV/c."""
    dq_grid = np.array([0.6, 1.0, 1.5, 2.0, 2.3, 2.7, 3.2, 4.0, 5.0, 6.0], dtype=np.float64)
    common = dict(
        eos=eos_lhc, bg_traj=bg_276, tau_grid=taus_276, box_lengths=box_276,
        eta_cuts=np.array([0.8], dtype=np.float64), pt_window_gev=(0.20, 5.00),
        T_freezeout_cut=0.69, T_kin_mev=95.0, hypervisc_strength=0.038,
    )
    r_init = compute_3d_electric_charge_d_measure(**common, omega_mode="lqcd", two_pi_T_Dq=2.3, sigma0_q_eta=0.50)
    acc_08 = r_init["acceptance_cache"]

    d_lqcd_loc, d_lqcd_glob, d_hg_loc = [], [], []
    for dq in dq_grid:
        rl = compute_3d_electric_charge_d_measure(**common, omega_mode="lqcd", two_pi_T_Dq=float(dq), sigma0_q_eta=0.50, precomputed_acceptance=acc_08)
        rg = compute_3d_electric_charge_d_measure(**common, omega_mode="lqcd", two_pi_T_Dq=float(dq), sigma0_q_eta=100.0, sigma0_perp_fm=100.0, precomputed_acceptance=acc_08)
        rh = compute_3d_electric_charge_d_measure(**common, omega_mode="hg", two_pi_T_Dq=float(dq), sigma0_q_eta=0.50, precomputed_acceptance=acc_08)
        d_lqcd_loc.append(float(rl["D_corr_pratt"][0]))
        d_lqcd_glob.append(float(rg["D_corr_pratt"][0]))
        d_hg_loc.append(float(rh["D_corr_pratt"][0]))

    apply_savchuk_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.2, 4.65))
    fig.patch.set_facecolor("white")

    # Panel (a): ALICE data point/band at Delta eta = 1.6 + 3 curves vs 2pi T D_Q
    al_val = float(ALICE_276TEV_D_MEASURE_DATA["D_corr"][-1])
    al_err = float(ALICE_276TEV_D_MEASURE_DATA["D_corr_err"][-1])
    ax_a.axhspan(al_val - al_err, al_val + al_err, color="0.88", zorder=1)
    ax_a.errorbar([2.35], [al_val], yerr=[al_err], fmt="o", color="black", markersize=6.0,
                  capsize=3.2, elinewidth=1.25, label=r"ALICE ($\Delta\eta = 1.6$)", zorder=5)
    ax_a.plot(dq_grid, d_lqcd_loc, "-", color="red", lw=2.3, label=r"3+1D lQCD ($\sigma_{0Q}^\eta = 0.5$)")
    ax_a.plot(dq_grid, d_lqcd_glob, "--", color="black", lw=2.0, label=r"3+1D lQCD (global)")
    ax_a.plot(dq_grid, d_hg_loc, ":", color="blue", lw=2.35, label=r"3+1D HG ($\sigma_{0Q}^\eta = 0.5$)")
    ax_a.set_xlim(0.4, 6.2)
    ax_a.set_ylim(1.50, 4.65)
    ax_a.set_xlabel(r"$2\pi T D_Q$")
    ax_a.set_ylabel(r"$D^{\mathrm{corr}}(\Delta\eta = 1.6)$")
    ax_a.text(0.05, 0.91, "(a) Pb–Pb 2.76 TeV (0–5%)", transform=ax_a.transAxes, fontsize=13.0)
    ax_a.legend(loc="lower right", handlelength=2.1, labelspacing=0.33)
    style_ax(ax_a)

    # Panel (b): CMS Run 2 5.02 TeV (0.5 < p_T < 3.0 GeV/c) uncorrected D(Delta eta)
    cms = cached_json["pbpb_502_0_5"]["cms_05_30"]
    ax_b.plot(cms["lqcd_Dq2p3_loc"]["delta_eta"], cms["lqcd_Dq2p3_loc"]["D_uncorr"], "-", color="red", lw=2.3,
              label=r"3+1D lQCD ($2\pi T D_Q = 2.3$)")
    ax_b.plot(cms["lqcd_Dq4_loc"]["delta_eta"], cms["lqcd_Dq4_loc"]["D_uncorr"], "--", color="red", lw=2.0,
              label=r"3+1D lQCD ($2\pi T D_Q = 4.0$)")
    ax_b.plot(cms["hg_Dq2p3_loc"]["delta_eta"], cms["hg_Dq2p3_loc"]["D_uncorr"], ":", color="blue", lw=2.35,
              label=r"3+1D HG ($\omega_{\mathrm{HG}} = 1.1$)")
    ax_b.set_xlim(0.0, 4.9)
    ax_b.set_ylim(1.05, 4.30)
    ax_b.set_xlabel(r"$\Delta\eta = 2\tilde{\eta}_{\mathrm{cut}}$")
    ax_b.set_ylabel(r"$D(\Delta\eta)$ (uncorrected)")
    ax_b.text(0.05, 0.91, r"(b) CMS 5.02 TeV, $0.5 < p_T < 3.0$ GeV/$c$", transform=ax_b.transAxes, fontsize=12.4)
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.98, 0.86), handlelength=2.1, labelspacing=0.35)
    style_ax(ax_b)
    fig.tight_layout(pad=0.9, w_pad=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"prl_charge_diffusivity_and_cms.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    return {"dq_grid": dq_grid.tolist(), "d_lqcd_loc": d_lqcd_loc, "d_lqcd_glob": d_lqcd_glob, "d_hg_loc": d_hg_loc}


def render_supp_pratt_vs_kapusta(
    eos_lhc: TransportEOS, bg_276: jax.Array, taus_276: jax.Array, box_276: tuple, fig_dir: Path
) -> dict:
    """FIG. S1: (a) Pratt vs Kapusta-FDT (balanced Sigma_0 vs delta Psi_0 = 0); (b) T_kin vs T_chem & omega=0.36."""
    eta_cuts = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2], dtype=np.float64)
    common = dict(
        eos=eos_lhc, bg_traj=bg_276, tau_grid=taus_276, box_lengths=box_276,
        eta_cuts=eta_cuts, pt_window_gev=(0.20, 5.00), two_pi_T_Dq=2.3,
        sigma0_q_eta=0.50, T_freezeout_cut=0.69, hypervisc_strength=0.038,
    )
    r_kin = compute_3d_electric_charge_d_measure(**common, T_kin_mev=95.0, omega_mode="lqcd")
    r_chem = compute_3d_electric_charge_d_measure(**common, T_kin_mev=0.0, omega_mode="lqcd")
    r_qgp036 = compute_3d_electric_charge_d_measure(**common, T_kin_mev=95.0, omega_mode="const", omega_const=0.36, precomputed_acceptance=r_kin["acceptance_cache"])

    # Kapusta with zero initial state delta Psi_Q(tau_0) == 0: k2 = k2_binom + diag(cov_kap)
    n4_3d, p_acc_4d = r_kin["acceptance_cache"]
    nx, ny, neta = bg_276.shape[1:4]
    dV = (box_276[0] / nx) * (box_276[1] / ny) * (box_276[2] / neta)
    tauf = float(taus_276[-1])
    act_f = np.asarray(0.5 * (1.0 + jnp.tanh((eos_lhc.temperature(bg_276[-1, ..., 0]) - 0.69) / 0.01)), dtype=np.float64)
    w_q = jnp.asarray(dV * act_f[None, ...] * p_acc_4d, dtype=bg_276.dtype)
    _, cov_kap, _ = adjoint_charge_diffusion_variances(
        eos_lhc, bg_276, taus_276, w_q, box_276, two_pi_T_Dq=2.3, c_tau_q=2.0, s_over_nch=float(r_kin["s_over_nch"])
    )
    from spectralhydro.inhomogeneous import make_spectral_wavenumbers_and_filter, spectral_filter_field
    _, _, _, mask_f = make_spectral_wavenumbers_and_filter((nx, ny, neta), box_276, False, hypervisc_strength=0.038, dtype=bg_276.dtype)
    p_filt = np.asarray(jax.vmap(lambda f: spectral_filter_field(f, mask_f))(w_q / dV), dtype=np.float64)
    k2_binom = r_kin["N_ch_acc"] - np.sum((tauf * dV * n4_3d)[None, ...] * (p_filt ** 2), axis=(1, 2, 3))
    D_kap0 = 4.0 * (k2_binom + np.diag(np.asarray(cov_kap, dtype=np.float64))) / r_kin["N_ch_acc"]
    mp = r_kin["mean_p"]
    Dc_kap0 = 0.5 * ((D_kap0 + 4.0 * mp) + D_kap0 / (1.0 - mp))

    apply_savchuk_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.2, 4.65))
    fig.patch.set_facecolor("white")
    deta = r_kin["delta_eta"]
    for ax in (ax_a, ax_b):
        ax.errorbar(ALICE_276TEV_D_MEASURE_DATA["delta_eta"], ALICE_276TEV_D_MEASURE_DATA["D_corr"],
                    yerr=ALICE_276TEV_D_MEASURE_DATA["D_corr_err"], fmt="o", color="black",
                    markersize=5.6, capsize=3.0, elinewidth=1.2, label="ALICE 2.76 TeV (0–5%)", zorder=5)
    ax_a.plot(deta, r_kin["D_corr_pratt"], "-", color="red", lw=2.3, label=r"3+1D Pratt ($\sigma_{0Q}^\eta = 0.5$)")
    ax_a.plot(deta, r_kin["D_corr_kapusta"], "--", color="black", lw=2.0, label=r"3+1D Kapusta–FDT (balanced $\Sigma_0$)")
    ax_a.plot(deta, Dc_kap0, ":", color="blue", lw=2.35, label=r"3+1D Kapusta–FDT ($\delta\Psi_0 = 0$)")
    ax_a.set_xlim(0.0, 2.35)
    ax_a.set_ylim(1.30, 4.25)
    ax_a.set_xlabel(r"$\Delta\eta = 2\tilde{\eta}_{\mathrm{cut}}$")
    ax_a.set_ylabel(r"$D^{\mathrm{corr}}(\Delta\eta)$")
    ax_a.text(0.05, 0.91, "(a)", transform=ax_a.transAxes, fontsize=13.5)
    ax_a.legend(loc="lower left", handlelength=2.1, labelspacing=0.33)
    style_ax(ax_a)

    ax_b.plot(deta, r_kin["D_corr_pratt"], "-", color="red", lw=2.3, label=r"3+1D lQCD ($T_{\mathrm{kin}} = 95$ MeV)")
    ax_b.plot(deta, r_chem["D_corr_pratt"], "--", color="black", lw=2.0, label=r"3+1D lQCD ($T_{\mathrm{chem}} \approx 146$ MeV)")
    ax_b.plot(deta, r_qgp036["D_corr_pratt"], ":", color="blue", lw=2.35, label=r"3+1D static QGP ($\omega = 0.36$)")
    ax_b.set_xlim(0.0, 2.35)
    ax_b.set_ylim(1.05, 4.25)
    ax_b.set_xlabel(r"$\Delta\eta = 2\tilde{\eta}_{\mathrm{cut}}$")
    ax_b.set_ylabel(r"$D^{\mathrm{corr}}(\Delta\eta)$")
    ax_b.text(0.05, 0.91, "(b)", transform=ax_b.transAxes, fontsize=13.5)
    ax_b.legend(loc="lower left", handlelength=2.1, labelspacing=0.33)
    style_ax(ax_b)
    fig.tight_layout(pad=0.9, w_pad=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"supp_charge_pratt_vs_kapusta.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    return {"Dc_kap0_1p6": float(np.interp(1.6, deta, Dc_kap0)), "Dc_chem_1p6": float(np.interp(1.6, deta, r_chem["D_corr_pratt"]))}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    fig_dir = root / "paper_charge" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Copy FIG. 2 directly from paper/figures/prl_electric_charge_d_measure.{pdf,png}
    for ext in ("pdf", "png"):
        shutil.copy2(root / "paper" / "figures" / f"prl_electric_charge_d_measure.{ext}",
                     fig_dir / f"prl_electric_charge_d_measure.{ext}")

    cached_json = json.loads((root / "docs" / "figures" / "electric_charge_d_measure_results.json").read_text())
    eos_lhc = replace(
        TransportEOS.lattice_qcd(eta_over_s=0.24, zeta_over_s_max=0.042, eps_reg=0.18),
        c_tau_pi=2.6,
    )
    grid_276, box_276 = (32, 32, 48), (44.0, 44.0, 18.0)
    taus_276 = 0.42 + (10.1 - 0.42) * (jnp.linspace(0.0, 1.0, 161, dtype=jnp.float32) ** 1.5)
    gl_276 = optical_glauber_pbpb_3d(
        2.55, grid_276, box_276, eos=eos_lhc, kappa_eps=86.0, x_hard=0.145,
        eta_flat=2.55, sigma_eta=1.85, eps_floor=0.20, nucleon_smearing_fm=0.80,
        pre_eq_flow_coeff=0.24, dtype=jnp.float32,
    )
    bg_276 = evolve_nonlinear_background(
        eos_lhc, gl_276.phi_init, taus_276, box_276,
        use_two_thirds_dealias=False, regulate_halo=True, hypervisc_strength=0.038,
    )

    f1 = render_fig1_susc_and_two_wave(eos_lhc, bg_276, taus_276, fig_dir)
    f3 = render_fig3_diffusivity_and_cms(eos_lhc, bg_276, taus_276, box_276, cached_json, fig_dir)
    fs1 = render_supp_pratt_vs_kapusta(eos_lhc, bg_276, taus_276, box_276, fig_dir)
    print("FIG 1:", f1)
    print("FIG 3:", {k: [round(x, 3) for x in v] for k, v in f3.items()})
    print("FIG S1:", fs1)


if __name__ == "__main__":
    main()
