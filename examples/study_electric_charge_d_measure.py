"""(3+1)D Spectral Causal Hydrodynamic Investigation of Net-Electric-Charge D(Delta eta).

Investigates event-by-event net-charge fluctuations D(Delta eta) = 4 kappa_2[Q^acc] / <N_ch^acc>
and ALICE global-conservation-corrected D^corr(Delta eta) = (D' + D'') / 2 in (3+1)D causal
Israel-Stewart hydrodynamics + causal Cattaneo charge diffusion, comparing directly against:
  1. ALICE Collaboration, Phys. Rev. Lett. 110, 152301 (2013) [arXiv:1207.6068] (0-5% Pb-Pb 2.76 TeV).
  2. J. Parra, R. Poberezhniuk, V. Koch, C. Ratti, and V. Vovchenko,
     Phys. Rev. Lett. 135, 242302 (2025) [arXiv:2504.02085].
"""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import time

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
    compute_3d_electric_charge_d_measure,
    compute_two_gaussian_d_measure,
    evolve_nonlinear_background,
    optical_glauber_pbpb_3d,
)


def apply_savchuk_style() -> None:
    """Apply Matplotlib rcParams matching O. Savchuk (arXiv:2402.12504)."""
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
        "legend.fontsize": 11.8,
        "legend.frameon": False,
        "axes.grid": False,
    })


def style_ax(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which="both", direction="in", top=True, right=True)


def run_276tev_investigation(eos_lhc: TransportEOS) -> dict:
    """Evolve calibrated 0-5% Pb-Pb 2.76 TeV 3+1D hydro background and scan D(Delta eta) scenarios."""
    grid_276 = (32, 32, 48)
    box_276 = (44.0, 44.0, 18.0)
    u_grid = jnp.linspace(0.0, 1.0, 161, dtype=jnp.float32) ** 1.5
    taus_276 = 0.42 + (10.1 - 0.42) * u_grid

    gl_276 = optical_glauber_pbpb_3d(
        2.55, grid_276, box_276, eos=eos_lhc, kappa_eps=86.0, x_hard=0.145,
        eta_flat=2.55, sigma_eta=1.85, eps_floor=0.20, nucleon_smearing_fm=0.80,
        pre_eq_flow_coeff=0.24, dtype=jnp.float32,
    )
    bg_276 = evolve_nonlinear_background(
        eos_lhc, gl_276.phi_init, taus_276, box_276,
        use_two_thirds_dealias=False, regulate_halo=True, hypervisc_strength=0.038,
    )

    eta_cuts = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5], dtype=np.float64)
    common = dict(
        eos=eos_lhc, bg_traj=bg_276, tau_grid=taus_276, box_lengths=box_276,
        eta_cuts=eta_cuts, pt_window_gev=(0.20, 5.00), T_freezeout_cut=0.69, T_kin_mev=95.0, hypervisc_strength=0.038,
    )
    r0 = compute_3d_electric_charge_d_measure(**common, omega_mode="lqcd", two_pi_T_Dq=2.3, sigma0_q_eta=0.50)
    acc_276 = r0["acceptance_cache"]
    scenarios = {
        "lqcd_Dq2p3_loc": r0,
        "lqcd_Dq2_loc": compute_3d_electric_charge_d_measure(**common, omega_mode="lqcd", two_pi_T_Dq=2.0, sigma0_q_eta=0.50, precomputed_acceptance=acc_276),
        "lqcd_Dq1_loc": compute_3d_electric_charge_d_measure(**common, omega_mode="lqcd", two_pi_T_Dq=1.0, sigma0_q_eta=0.50, precomputed_acceptance=acc_276),
        "lqcd_Dq4_loc": compute_3d_electric_charge_d_measure(**common, omega_mode="lqcd", two_pi_T_Dq=4.0, sigma0_q_eta=0.50, precomputed_acceptance=acc_276),
        "lqcd_Dq6_loc": compute_3d_electric_charge_d_measure(**common, omega_mode="lqcd", two_pi_T_Dq=6.0, sigma0_q_eta=0.50, precomputed_acceptance=acc_276),
        "lqcd_Dq2p3_glob": compute_3d_electric_charge_d_measure(**common, omega_mode="lqcd", two_pi_T_Dq=2.3, sigma0_q_eta=100.0, sigma0_perp_fm=100.0, precomputed_acceptance=acc_276),
        "qgp_const_loc": compute_3d_electric_charge_d_measure(**common, omega_mode="const", omega_const=0.36, two_pi_T_Dq=2.3, sigma0_q_eta=0.50, precomputed_acceptance=acc_276),
        "hg_Dq2p3_loc": compute_3d_electric_charge_d_measure(**common, omega_mode="hg", two_pi_T_Dq=2.3, sigma0_q_eta=0.50, precomputed_acceptance=acc_276),
        "hg_Dq2p3_glob": compute_3d_electric_charge_d_measure(**common, omega_mode="hg", two_pi_T_Dq=2.3, sigma0_q_eta=100.0, sigma0_perp_fm=100.0, precomputed_acceptance=acc_276),
    }
    two_g = compute_two_gaussian_d_measure(
        eos_lhc, bg_276[-1], 10.1, box_276, eta_cuts=eta_cuts, pt_window_gev=(0.20, 5.00),
        omega_qgp=0.42, omega_hg=1.10, sigma_wide_eta=3.17, sigma_narrow_eta=0.52,
        T_freezeout_cut=0.69, T_kin_mev=95.0, precomputed_acceptance=acc_276,
    )
    return {"eta_cuts": eta_cuts, "scenarios": scenarios, "two_gaussian": two_g}


def run_502tev_predictions(eos_lhc: TransportEOS) -> dict:
    """Evolve 0-5% Pb-Pb 5.02 TeV 3+1D hydro background (dN_ch/deta ~ 1943) for ALICE & CMS Run 2."""
    grid_502 = (32, 32, 52)
    box_502 = (44.0, 44.0, 20.0)
    u_grid = jnp.linspace(0.0, 1.0, 161, dtype=jnp.float32) ** 1.5
    taus_502 = 0.40 + (10.8 - 0.40) * u_grid

    gl_502 = optical_glauber_pbpb_3d(
        2.55, grid_502, box_502, eos=eos_lhc, kappa_eps=108.0, x_hard=0.155,
        eta_flat=2.85, sigma_eta=1.95, eps_floor=0.20, nucleon_smearing_fm=0.80,
        pre_eq_flow_coeff=0.25, dtype=jnp.float32,
    )
    bg_502 = evolve_nonlinear_background(
        eos_lhc, gl_502.phi_init, taus_502, box_502,
        use_two_thirds_dealias=False, regulate_halo=True, hypervisc_strength=0.038,
    )

    eta_cuts = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 1.8, 2.1, 2.4], dtype=np.float64)
    cms_common = dict(
        eos=eos_lhc, bg_traj=bg_502, tau_grid=taus_502, box_lengths=box_502,
        eta_cuts=eta_cuts, pt_window_gev=(0.50, 3.00), T_freezeout_cut=0.69, T_kin_mev=90.0, hypervisc_strength=0.038,
    )
    alice_common = dict(
        eos=eos_lhc, bg_traj=bg_502, tau_grid=taus_502, box_lengths=box_502,
        eta_cuts=eta_cuts, pt_window_gev=(0.20, 5.00), T_freezeout_cut=0.69, T_kin_mev=90.0, hypervisc_strength=0.038,
    )
    ra0 = compute_3d_electric_charge_d_measure(**alice_common, omega_mode="lqcd", two_pi_T_Dq=2.3, sigma0_q_eta=0.50)
    rc0 = compute_3d_electric_charge_d_measure(**cms_common, omega_mode="lqcd", two_pi_T_Dq=2.3, sigma0_q_eta=0.50)
    return {
        "eta_cuts": eta_cuts,
        "alice_02_50": {
            "lqcd_Dq2p3_loc": ra0,
            "lqcd_Dq2p3_glob": compute_3d_electric_charge_d_measure(**alice_common, omega_mode="lqcd", two_pi_T_Dq=2.3, sigma0_q_eta=100.0, sigma0_perp_fm=100.0, precomputed_acceptance=ra0["acceptance_cache"]),
            "hg_Dq2p3_loc": compute_3d_electric_charge_d_measure(**alice_common, omega_mode="hg", two_pi_T_Dq=2.3, sigma0_q_eta=0.50, precomputed_acceptance=ra0["acceptance_cache"]),
        },
        "cms_05_30": {
            "lqcd_Dq2p3_loc": rc0,
            "lqcd_Dq4_loc": compute_3d_electric_charge_d_measure(**cms_common, omega_mode="lqcd", two_pi_T_Dq=4.0, sigma0_q_eta=0.50, precomputed_acceptance=rc0["acceptance_cache"]),
            "hg_Dq2p3_loc": compute_3d_electric_charge_d_measure(**cms_common, omega_mode="hg", two_pi_T_Dq=2.3, sigma0_q_eta=0.50, precomputed_acceptance=rc0["acceptance_cache"]),
        },
    }


def render_prl_d_measure_figure(res_276: dict, res_502: dict, out_paths: list[Path]) -> None:
    """Render 2-panel Savchuk-style figure (<= 3 model curves + data per panel)."""
    apply_savchuk_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.2, 4.7))
    fig.patch.set_facecolor("white")

    # Panel (a): 0-5% Pb-Pb 2.76 TeV D^corr(Delta eta) vs ALICE PRL 110, 152301 (2013)
    sc276 = res_276["scenarios"]
    deta_276 = sc276["lqcd_Dq2p3_loc"]["delta_eta"]
    ax_a.errorbar(
        ALICE_276TEV_D_MEASURE_DATA["delta_eta"],
        ALICE_276TEV_D_MEASURE_DATA["D_corr"],
        yerr=ALICE_276TEV_D_MEASURE_DATA["D_corr_err"],
        fmt="o", color="black", markersize=5.8, capsize=3.0, elinewidth=1.2,
        label=r"ALICE 2.76 TeV (0–5%)", zorder=5,
    )
    ax_a.plot(deta_276, sc276["lqcd_Dq2p3_loc"]["D_corr_pratt"], "-", color="red", lw=2.3,
              label=r"3+1D lQCD ($2\pi T D_Q = 2.3$)")
    ax_a.plot(deta_276, res_276["two_gaussian"]["D_corr_two_gauss"], "--", color="black", lw=2.0,
              label=r"Two-Gaussian ($\sigma_1 = 3.2,\,\sigma_2 = 0.52$)")
    ax_a.plot(deta_276, sc276["hg_Dq2p3_loc"]["D_corr_pratt"], ":", color="blue", lw=2.35,
              label=r"3+1D HG ($\omega_{\mathrm{HG}} = 1.1$)")
    ax_a.set_xlim(0.0, 2.5)
    ax_a.set_ylim(1.42, 4.35)
    ax_a.set_xlabel(r"$\Delta\eta = 2\tilde{\eta}_{\mathrm{cut}}$")
    ax_a.set_ylabel(r"$D^{\mathrm{corr}}(\Delta\eta)$")
    ax_a.text(0.05, 0.91, r"(a) $0.2 < p_T < 5.0$ GeV/$c$", transform=ax_a.transAxes, fontsize=13.0)
    ax_a.legend(loc="lower left", handlelength=2.2, labelspacing=0.35)
    style_ax(ax_a)

    # Panel (b): 0-5% Pb-Pb 5.02 TeV uncorrected D(Delta eta) (local vs global conservation & HG)
    sc502 = res_502["alice_02_50"]
    deta_502 = sc502["lqcd_Dq2p3_loc"]["delta_eta"]
    ax_b.plot(deta_502, sc502["lqcd_Dq2p3_loc"]["D_pratt"], "-", color="red", lw=2.3,
              label=r"3+1D lQCD ($\sigma_{0Q}^\eta = 0.5$)")
    ax_b.plot(deta_502, sc502["lqcd_Dq2p3_glob"]["D_pratt"], "--", color="black", lw=2.0,
              label=r"3+1D lQCD (global, $\sigma_{0Q}^\eta \to \infty$)")
    ax_b.plot(deta_502, sc502["hg_Dq2p3_loc"]["D_pratt"], ":", color="blue", lw=2.35,
              label=r"3+1D HG ($\sigma_{0Q}^\eta = 0.5$)")
    ax_b.set_xlim(0.0, 4.9)
    ax_b.set_ylim(0.60, 4.25)
    ax_b.set_xlabel(r"$\Delta\eta = 2\tilde{\eta}_{\mathrm{cut}}$")
    ax_b.set_ylabel(r"$D(\Delta\eta)$ (uncorrected)")
    ax_b.text(0.05, 0.91, r"(b) Pb–Pb 5.02 TeV (0–5%)", transform=ax_b.transAxes, fontsize=13.0)
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.98, 0.86), handlelength=2.2, labelspacing=0.38)
    style_ax(ax_b)

    fig.tight_layout(pad=0.9, w_pad=1.6)
    for path in out_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    print(f"Running 3+1D Spectral Causal Electric-Charge D(Delta eta) Study on {jax.devices()}...")
    eos_lhc = replace(
        TransportEOS.lattice_qcd(eta_over_s=0.24, zeta_over_s_max=0.042, eps_reg=0.18),
        c_tau_pi=2.6,
    )

    res_276 = run_276tev_investigation(eos_lhc)
    res_502 = run_502tev_predictions(eos_lhc)

    alice_deta = ALICE_276TEV_D_MEASURE_DATA["delta_eta"]
    alice_val = ALICE_276TEV_D_MEASURE_DATA["D_corr"]
    alice_err = ALICE_276TEV_D_MEASURE_DATA["D_corr_err"]

    summary = {"runtime_sec": round(time.perf_counter() - t0, 2), "pbpb_276_0_5": {}, "pbpb_502_0_5": {}}
    print("\n=== 0-5% Pb-Pb 2.76 TeV D^corr(Delta eta) vs ALICE (PRL 110, 152301) ===")
    for name, sc in res_276["scenarios"].items():
        pred_8 = np.interp(alice_deta, sc["delta_eta"], sc["D_corr_pratt"])
        chi2_n = float(np.mean(((pred_8 - alice_val) / alice_err) ** 2))
        max_pk = float(np.max(np.abs(sc["D_corr_pratt"] - sc["D_corr_kapusta"])))
        summary["pbpb_276_0_5"][name] = {
            "chi2_per_ndof_all8": round(chi2_n, 4),
            "chi2_2pt_endpoints": round(float(0.5 * sum(((pred_8[[0, -1]] - alice_val[[0, -1]]) / alice_err[[0, -1]]) ** 2)), 4),
            "max_pratt_kapusta_diff": round(max_pk, 5),
            "N_ch_tot": round(float(sc["N_ch_tot"]), 1),
            "s_over_nch": round(float(sc["s_over_nch"]), 3),
            "mean_p_at_0p8": round(float(np.interp(1.6, sc["delta_eta"], sc["mean_p"])), 4),
            "delta_eta": [round(float(x), 3) for x in sc["delta_eta"]],
            "D_uncorr": [round(float(x), 4) for x in sc["D_pratt"]],
            "D_corr": [round(float(x), 4) for x in sc["D_corr_pratt"]],
        }
        print(f"  {name:15s} | chi2/8={chi2_n:5.3f} | D^corr(0.2,1.0,1.6)=({pred_8[0]:.3f}, {pred_8[4]:.3f}, {pred_8[7]:.3f}) | max|Pratt-Kap|={max_pk:.4f} | <p>(0.8)={summary['pbpb_276_0_5'][name]['mean_p_at_0p8']:.3f}")

    for grp in ("alice_02_50", "cms_05_30"):
        summary["pbpb_502_0_5"][grp] = {
            k: {
                "delta_eta": [round(float(x), 3) for x in v["delta_eta"]],
                "D_uncorr": [round(float(x), 4) for x in v["D_pratt"]],
                "D_corr": [round(float(x), 4) for x in v["D_corr_pratt"]],
            }
            for k, v in res_502[grp].items()
        }

    tg = res_276["two_gaussian"]
    tg_8 = np.interp(alice_deta, tg["delta_eta"], tg["D_corr_two_gauss"])
    summary["pbpb_276_0_5"]["two_gaussian_3p17_0p52"] = {
        "chi2_per_ndof_all8": round(float(np.mean(((tg_8 - alice_val) / alice_err) ** 2)), 4),
        "delta_eta": [round(float(x), 3) for x in tg["delta_eta"]],
        "D_uncorr": [round(float(x), 4) for x in tg["D_two_gauss"]],
        "D_corr": [round(float(x), 4) for x in tg["D_corr_two_gauss"]],
    }

    root = Path(__file__).resolve().parents[1]
    json_path = root / "docs" / "figures" / "electric_charge_d_measure_results.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2))
    render_prl_d_measure_figure(res_276, res_502, [
        root / "docs" / "figures" / "prl_electric_charge_d_measure.png",
        root / "paper" / "figures" / "prl_electric_charge_d_measure.png",
        root / "paper" / "figures" / "prl_electric_charge_d_measure.pdf",
        root / "paper_charge" / "figures" / "prl_electric_charge_d_measure.png",
        root / "paper_charge" / "figures" / "prl_electric_charge_d_measure.pdf",
    ])
    print(f"\nSaved results to {json_path} in {time.perf_counter() - t0:.1f} s.")


if __name__ == "__main__":
    main()
