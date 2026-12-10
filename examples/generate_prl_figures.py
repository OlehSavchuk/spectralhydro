"""Generate all PRL & Appendix figures in Oleh Savchuk's original J. Phys. G / PRL style (arXiv:2402.12504).

Style rules matching `Sources.pdf` and `corr-normalizedto-yield-Pasi.pdf` of O. Savchuk (arXiv:2402.12504):
  1. Strictly AT MOST 3 curves in addition to experimental data in every panel.
  2. Pure white background (no gridlines), no top title banners; in-panel `(a)`, `(b)`, `(c)` labels.
  3. Inward major & minor ticks on all four spines (`top=True`, `right=True`, `direction="in"`).
  4. Zero-gap shared axes (`wspace=0` or `hspace=0`) where panels share axes.
  5. Frameless legends (`frameon=False`), concise labels, and bold primary colors (`red`, `blue`, `black`)
     with clean solid (`-`), dashed (`--`), and dotted (`:`) line styles.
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
from scipy.optimize import curve_fit

from spectralhydro import (
    ALICE_276TEV_G2_DATA,
    ALICE_276TEV_PT_FLUC_DATA,
    ALICE_276TEV_SOFT_HARMONICS_DATA,
    CMS_2024_CS2_DATA,
    HOTQCD_2014_EOS_DATA,
    STAR_200GEV_AUAU_DATA,
    TransportEOS,
    compute_3d_savchuk_g2_correlator,
    evaluate_eos_thermodynamics,
    evaluate_savchuk_susceptibilities,
    evolve_nonlinear_background,
    optical_glauber_pbpb_3d,
)
from spectralhydro.inhomogeneous import stress_energy_tetrad_point


def apply_savchuk_style() -> None:
    """Apply Matplotlib rcParams matching O. Savchuk, arXiv:2402.12504."""
    plt.rcParams.update(
        {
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
            "xtick.major.width": 1.15,
            "ytick.major.width": 1.15,
            "xtick.minor.width": 0.9,
            "ytick.minor.width": 0.9,
            "legend.fontsize": 12.2,
            "legend.frameon": False,
            "axes.grid": False,
        }
    )


def style_ax(ax: plt.Axes, log_x: bool = False, log_y: bool = False) -> None:
    """Enable inward major & minor ticks on all four spines with zero gridlines."""
    ax.grid(False)
    if not log_x:
        ax.xaxis.set_minor_locator(AutoMinorLocator())
    if not log_y:
        ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which="both", direction="in", top=True, right=True)


def get_or_compute_curves(cache_path: Path) -> dict[str, np.ndarray]:
    """Load cached 1D G_2 and conservation arrays, or compute on GPU in ~75 s and cache."""
    if cache_path.exists():
        data = np.load(cache_path)
        return {k: data[k] for k in data.files}

    print(f"Computing 6-centrality 3+1D G_2 profiles + Milne conservation on {jax.devices()}...")
    eos_lhc = replace(
        TransportEOS.lattice_qcd(eta_over_s=0.24, zeta_over_s_max=0.042, eps_reg=0.18),
        c_tau_pi=2.6,
    )
    grid_lhc = (32, 32, 40)
    box_lhc = (44.0, 44.0, 14.0)
    u_grid = jnp.linspace(0.0, 1.0, 161, dtype=jnp.float32) ** 1.5

    cent_specs = [
        ("0-5%", 2.55, 10.1, 1601.0, 86.0, 0.145, 0.24, 0.20, 0.69),
        ("10-20%", 6.05, 8.9, 966.0, 86.0, 0.145, 0.24, 0.20, 0.69),
        ("20-30%", 7.60, 8.2, 649.0, 86.0, 0.145, 0.24, 0.20, 0.69),
        ("30-40%", 8.85, 7.5, 426.0, 44.5, 0.50, 0.36, 0.14, 0.71),
        ("50-60%", 11.20, 4.3, 149.0, 86.0, 0.145, 0.24, 0.20, 0.69),
        ("70-80%", 13.05, 2.0, 35.0, 86.0, 0.145, 0.24, 0.20, 0.69),
    ]
    res_by_cent = {}
    cent_npart, cent_s2d, cent_s1d, cent_sphi, cent_skap = [], [], [], [], []
    res_05_nb = None

    for cname, b_fm, tauf, dN_tgt, kap_c, xh_c, pfl_c, ef_c, tcut_c in cent_specs:
        gl_c = optical_glauber_pbpb_3d(
            b_fm, grid_lhc, box_lhc, eos=eos_lhc, kappa_eps=kap_c, x_hard=xh_c, eta_flat=3.5, sigma_eta=2.1,
            eps_floor=ef_c, nucleon_smearing_fm=0.80, pre_eq_flow_coeff=pfl_c, dtype=jnp.float32,
        )
        taus_c = 0.42 + (tauf - 0.42) * u_grid
        bg_c = evolve_nonlinear_background(
            eos_lhc, gl_c.phi_init, taus_c, box_lhc,
            use_two_thirds_dealias=False, regulate_halo=True, hypervisc_strength=0.038,
        )
        res_c = compute_3d_savchuk_g2_correlator(
            eos_lhc, bg_c, taus_c, gl_c, box_lhc, pt_window_gev=(0.20, 2.00),
            n_etap_bins=13, m_max=4, T_freezeout_cut=tcut_c, target_alice_dN_deta=dN_tgt,
            flux_tube_kappa=2.04, flux_tube_sigma_perp_fm=0.46, flux_tube_xi_eta=5.5, hypervisc_strength=0.038,
        )
        res_by_cent[cname] = res_c
        s4c = res_c["by_sigma0"][4.0]
        cent_npart.append(res_c["N_part"])
        cent_s2d.append(s4c["sigma_deta"])
        cent_s1d.append(s4c["sigma_deta_1d_with_bg"])
        cent_sphi.append(s4c["sigma_dphi"])
        cent_skap.append(res_c["sigma_deta_kapusta"])
        print(f"  {cname:6s} | Npart={res_c['N_part']:5.1f} dN={res_c['dN_ch_deta_total']:6.1f} <pT>={res_c['mean_pt_mev']:5.1f} | s2D/1D/phi/kap={s4c['sigma_deta']:.3f}/{s4c['sigma_deta_1d_with_bg']:.3f}/{s4c['sigma_dphi']:.3f}/{res_c['sigma_deta_kapusta']:.3f}", flush=True)
        if cname == "0-5%":
            res_05_nb = compute_3d_savchuk_g2_correlator(
                eos_lhc, bg_c, taus_c, gl_c, box_lhc, pt_window_gev=(0.20, 2.00),
                n_etap_bins=13, m_max=4, T_freezeout_cut=0.69, target_alice_dN_deta=dN_tgt,
                flux_tube_kappa=2.04, flux_tube_sigma_perp_fm=0.46, flux_tube_xi_eta=5.5,
                hypervisc_strength=0.035, disable_transverse_flow_boost=True,
            )

    res_05 = res_by_cent["0-5%"]
    res_30 = res_by_cent["30-40%"]

    # 3. 3+1D Milne work-energy conservation curves (N_tau = 41, 81, 161)
    eos_c = TransportEOS(eta_over_s=0.10, zeta_over_s_max=0.03)
    grid_c, box_c = (16, 16, 20), (14.0, 14.0, 12.0)
    dV_c = (box_c[0] / grid_c[0]) * (box_c[1] / grid_c[1]) * (box_c[2] / grid_c[2])
    x = jnp.linspace(-7.0, 7.0, grid_c[0], endpoint=False)
    y = jnp.linspace(-7.0, 7.0, grid_c[1], endpoint=False)
    eta = jnp.linspace(-6.0, 6.0, grid_c[2], endpoint=False)
    X, Y, E = jnp.meshgrid(x, y, eta, indexing="ij")
    eps0 = 0.06 + 16.0 * jnp.exp(-((X - 0.4) ** 2 / 5.5 + (Y + 0.3) ** 2 / 8.5 + E ** 2 / 1.8))
    ux0 = (0.14 * (X / 3.0) + 0.05) * jnp.exp(-(X ** 2 + Y ** 2) / 7.5 - E ** 2 / 1.8)
    uy0 = (0.09 * (Y / 3.0) - 0.03) * jnp.exp(-(X ** 2 + Y ** 2) / 7.5 - E ** 2 / 1.8)
    ue0 = 0.04 * jnp.sin(2.0 * jnp.pi * E / 12.0) * jnp.exp(-(X ** 2 + Y ** 2) / 8.0)
    z = jnp.zeros_like(eps0)
    pi0 = -0.4 * jnp.exp(-(X ** 2 + Y ** 2) / 7.0 - E ** 2 / 2.0)
    phi0 = jnp.stack([eps0, ux0, uy0, ue0, z, pi0, z, z, z, z], axis=-1)
    vm_T = jax.jit(jax.vmap(jax.vmap(lambda p: stress_energy_tetrad_point(eos_c, p))))

    cons_arrays = {}
    for n_tau in (41, 81, 161):
        ts = jnp.linspace(0.6, 3.0, n_tau)
        tr = evolve_nonlinear_background(eos_c, phi0, ts, box_c, use_two_thirds_dealias=False)
        T_all = vm_T(tr.reshape(n_tau, -1, 10)).reshape(n_tau, *grid_c, 4, 4)
        E_m = ts * dV_c * jnp.sum(T_all[..., 0, 0], axis=(1, 2, 3))
        P_e = dV_c * jnp.sum(T_all[..., 3, 3], axis=(1, 2, 3))
        wk = jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (P_e[:-1] + P_e[1:]) * (ts[1:] - ts[:-1]))])
        cons_arrays[f"taus_{n_tau}"] = np.asarray(ts)
        cons_arrays[f"err_{n_tau}"] = np.asarray(jnp.abs((E_m + wk) - E_m[0]) / E_m[0])

    s4_05 = res_05["by_sigma0"][4.0]
    s4_nb = res_05_nb["by_sigma0"][4.0]
    print(
        f"  0-5% summary | <pT>={res_05['mean_pt_mev']:.1f} (noboost={res_05_nb['mean_pt_mev']:.1f}) MeV "
        f"| hyd0={1e4*np.max(s4_05['g2_deta_net']):.2f}e-4 (noboost={1e4*np.max(s4_nb['g2_deta_net']):.2f}e-4) "
        f"| kap0={1e4*np.max(res_05['g2_deta_kapusta_plus_decay']):.2f}e-4 "
        f"| a1..4(0-5)={np.round(1e4*s4_05['harmonics_full_a1_a4'], 2)} "
        f"| a1..4(30-40)={np.round(1e4*res_30['by_sigma0'][4.0]['harmonics_full_a1_a4'], 2)}"
    )
    out = {
        "deta": res_05["deta_grid"],
        "dphi": res_05["dphi_grid"],
        "kap_distinct_05": res_05["g2_deta_kapusta_distinct"],
        "decay_05": res_05["g2_deta_decay"],
        "kap_nopreeq_full_05": s4_05["g2_deta_kapusta_full_no_preeq"],
        "dphi_full_05": s4_05["g2_dphi_full"],
        "dphi_bg_05": s4_05["g2_dphi_bg_flow"],
        "dphi_full_30": res_30["by_sigma0"][4.0]["g2_dphi_full"],
        "cent_npart": np.asarray(cent_npart, dtype=np.float64),
        "cent_s2d": np.asarray(cent_s2d, dtype=np.float64),
        "cent_s1d": np.asarray(cent_s1d, dtype=np.float64),
        "cent_sphi": np.asarray(cent_sphi, dtype=np.float64),
        "cent_skap": np.asarray(cent_skap, dtype=np.float64),
        **cons_arrays,
    }
    for sig in (2.0, 4.0, 8.0):
        k = int(sig)
        s = res_05["by_sigma0"][sig]
        out[f"preeq_{k}"] = s["g2_deta_preeq"]
        out[f"net_{k}"] = s["g2_deta_net"]
        out[f"bg_{k}"] = s["g2_deta_bg_flow"]
        out[f"full_{k}"] = s["g2_deta_full"]

    np.savez(cache_path, **out)
    return out


def save_both(fig: plt.Figure, docs_dir: Path, paper_dir: Path, stem: str) -> None:
    for p in (docs_dir / f"{stem}.png", paper_dir / f"{stem}.png", paper_dir / f"{stem}.pdf"):
        fig.savefig(p, dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    apply_savchuk_style()
    root = Path(__file__).resolve().parents[1]
    docs_dir = root / "docs" / "figures"
    paper_dir = root / "paper" / "figures"
    docs_dir.mkdir(parents=True, exist_ok=True)
    paper_dir.mkdir(parents=True, exist_ok=True)

    curves = get_or_compute_curves(docs_dir / "prl_curves_cache.npz")
    res_json = json.loads((docs_dir / "soft_ridge_eos_responses_results.json").read_text())
    star_json = json.loads((docs_dir / "star_200gev_results.json").read_text())
    conv_json = json.loads((docs_dir / "speedup_and_conservation.json").read_text())

    # =========================================================================
    # FIG. 1: EoS c_s^2(T) & Conserved Susceptibilities (2 lines/panel, Sources.pdf style)
    # =========================================================================
    eos_lqcd = TransportEOS.lattice_qcd(eta_over_s=0.10, zeta_over_s_max=0.04, eps_reg=1e-6)
    eos_conf = TransportEOS(eta_over_s=0.10, zeta_over_s_max=0.0, eps_reg=1e-6)
    th_lqcd = evaluate_eos_thermodynamics(eos_lqcd, T_min_mev=125.0, T_max_mev=405.0)
    th_conf = evaluate_eos_thermodynamics(eos_conf, T_min_mev=125.0, T_max_mev=405.0)
    su_lqcd = evaluate_savchuk_susceptibilities(eos_lqcd, T_min_mev=125.0, T_max_mev=405.0)

    fig1, (ax1a, ax1b) = plt.subplots(2, 1, figsize=(5.4, 6.3), sharex=True)
    fig1.subplots_adjust(hspace=0.0)
    style_ax(ax1a)
    style_ax(ax1b)

    ax1a.errorbar(
        HOTQCD_2014_EOS_DATA["T_mev"][::3] * 1e-3,
        HOTQCD_2014_EOS_DATA["cs2"][::3],
        yerr=HOTQCD_2014_EOS_DATA["cs2_err"][::3],
        fmt="o", color="black", ms=4.6, lw=1.1, capsize=2.0, label="HotQCD",
    )
    ax1a.errorbar(
        [CMS_2024_CS2_DATA["T_eff_mev"] * 1e-3],
        [CMS_2024_CS2_DATA["cs2"]],
        xerr=[CMS_2024_CS2_DATA["T_eff_err_mev"] * 1e-3],
        yerr=[CMS_2024_CS2_DATA["cs2_err"]],
        fmt="s", color="red", ms=6.2, lw=1.3, capsize=2.5, zorder=6, label="CMS",
    )
    # 2 lines in Panel (a)
    ax1a.plot(th_lqcd["T_mev"] * 1e-3, th_lqcd["cs2"], "-", color="red", lw=2.4, label="lQCD EoS")
    ax1a.plot(th_conf["T_mev"] * 1e-3, th_conf["cs2"], "--", color="blue", lw=2.2, label="conformal")
    ax1a.set_ylabel(r"$c_s^2$")
    ax1a.set_ylim(0.08, 0.38)
    ax1a.legend(loc="lower right", ncol=2, columnspacing=0.9, handlelength=1.8)
    ax1a.text(0.05, 0.86, "(a)", transform=ax1a.transAxes, fontsize=15.5)

    ax1b.errorbar(
        HOTQCD_2014_EOS_DATA["T_mev"][::3] * 1e-3,
        0.10 * HOTQCD_2014_EOS_DATA["chi_EE_over_T4"][::3],
        yerr=0.10 * HOTQCD_2014_EOS_DATA["chi_EE_over_T4_err"][::3],
        fmt="o", color="red", ms=4.5, lw=1.0, capsize=1.8,
    )
    ax1b.errorbar(
        HOTQCD_2014_EOS_DATA["T_mev"][::3] * 1e-3,
        0.25 * HOTQCD_2014_EOS_DATA["chi_PP_over_T4"][::3],
        yerr=0.25 * HOTQCD_2014_EOS_DATA["chi_PP_over_T4_err"][::3],
        fmt="s", color="blue", ms=4.4, lw=1.0, capsize=1.8,
    )
    # 2 lines in Panel (b)
    ax1b.plot(su_lqcd["T_mev"] * 1e-3, 0.10 * su_lqcd["chi_EE_over_T4"], "-", color="red", lw=2.4, label=r"$0.1\,\chi_{EE}/T^4$")
    ax1b.plot(su_lqcd["T_mev"] * 1e-3, 0.25 * su_lqcd["chi_PP_over_T4"], "--", color="blue", lw=2.4, label=r"$0.25\,\chi_{PP}/T^4$")
    ax1b.set_xlim(0.125, 0.40)
    ax1b.set_ylim(0.2, 8.8)
    ax1b.set_xlabel(r"$T\ [\mathrm{GeV}]$")
    ax1b.set_ylabel(r"$\chi / T^4$")
    ax1b.legend(loc="upper left", handlelength=2.0)
    ax1b.text(0.88, 0.10, "(b)", transform=ax1b.transAxes, fontsize=15.5)
    save_both(fig1, docs_dir, paper_dir, "prl_sources_eos")

    # =========================================================================
    # FIG. 2: 3-Panel G_2(Delta eta) Continuation (3 lines/panel: no hydro fluc., hydro fluc., full + ALICE)
    # =========================================================================
    deta = curves["deta"]
    al_eta = ALICE_276TEV_G2_DATA["deta_0_5"]
    al_raw = ALICE_276TEV_G2_DATA["g2_deta_0_5"]
    al_wmask = np.abs(al_eta) >= 0.20
    p_al_1d, _ = curve_fit(
        lambda t, B, A0, s: B + A0 * np.exp(-0.5 * (t / s) ** 2),
        al_eta[al_wmask], al_raw[al_wmask], p0=[7.4e-4, 6e-4, 0.80],
    )
    B_alice_05 = float(p_al_1d[0])
    al_y = 1e3 * (al_raw - B_alice_05)

    mod_wmask = np.abs(deta) >= 0.15
    p_mod_1d, _ = curve_fit(
        lambda t, B, A0, s: B + A0 * np.exp(-0.5 * (t / s) ** 2),
        deta[mod_wmask], curves["full_4"][mod_wmask], p0=[5e-4, 6e-4, 0.75],
    )
    B_mod_05 = float(p_mod_1d[0])

    fig2, axes2 = plt.subplots(1, 3, figsize=(13.2, 4.15), sharey=True)
    fig2.subplots_adjust(wspace=0.0)

    for idx, (ax, sig_k, plab) in enumerate(zip(axes2, [8, 4, 2], ["(a)", "(b)", "(c)"])):
        style_ax(ax)
        y_bg_only = 1e3 * (curves[f"bg_{sig_k}"] - B_mod_05)
        y_hyd = 1e3 * curves[f"net_{sig_k}"]
        y_full = 1e3 * (curves[f"full_{sig_k}"] - B_mod_05)

        # Strictly 3 lines + ALICE data: pure background (no hydro fluc.), hydro fluc. only, and full!
        ax.plot(deta, y_bg_only, ":", color="black", lw=2.3, label="no hydro fluc.")
        ax.plot(deta, y_hyd, "--", color="blue", lw=2.3, label="hydro fluc.")
        ax.plot(deta, y_full, "-", color="blue", lw=2.4, label="full")
        ax.plot(al_eta, al_y, "o", color="red", ms=5.8, zorder=5, label="ALICE")

        ax.set_xlim(-1.68, 1.68)
        ax.set_ylim(-0.38, 1.05)
        ax.set_xticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
        ax.set_xlabel(r"$\Delta\eta$")
        ax.text(0.87, 0.89, plab, transform=ax.transAxes, fontsize=15.5)
        ax.text(0.41, 0.43, rf"$\sigma_0^\eta = {sig_k}$", transform=ax.transAxes, fontsize=15.0)

        if idx == 0:
            ax.set_ylabel(r"$G_2(\Delta\eta)$")
            ax.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax.transAxes, fontsize=13.5)
            ax.text(0.06, 0.16, r"$\eta_s/s = 0.24,\ \tau_0 = 0.42\,\mathrm{fm}/c$", transform=ax.transAxes, fontsize=12.2)
            ax.text(0.06, 0.05, r"$T_f = 140\,\mathrm{MeV},\ \tau_f = 10.1\,\mathrm{fm}/c$", transform=ax.transAxes, fontsize=12.2)
        elif idx == 1:
            ax.legend(loc="lower center", ncol=2, columnspacing=0.9, handlelength=1.8, fontsize=11.6, bbox_to_anchor=(0.5, 0.00))
        else:
            ax.text(0.08, 0.80, r"$\mathrm{PbPb}\ \sqrt{s_{NN}} = 2.76\,\mathrm{TeV},\ 0-5\%$", transform=ax.transAxes, fontsize=12.5)
            ax.text(0.08, 0.06, r"$0.2 < p_t[\mathrm{GeV}] < 2,\ |\Delta\phi| < \pi/2$", transform=ax.transAxes, fontsize=12.0)

    save_both(fig2, docs_dir, paper_dir, "prl_g2_deta_3panel")

    # =========================================================================
    # FIG. 3: Azimuthal G_2(Delta phi) & Centrality Widths (3 lines/panel)
    # =========================================================================
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(11.4, 4.3))
    fig3.subplots_adjust(wspace=0.22)
    style_ax(ax3a)
    style_ax(ax3b)

    dphi = curves["dphi"]
    al_p05 = ALICE_276TEV_G2_DATA["dphi_0_5"][::2]
    al_g05 = 1e3 * (ALICE_276TEV_G2_DATA["g2_dphi_0_5"] - np.mean(ALICE_276TEV_G2_DATA["g2_dphi_0_5"]))[::2]
    al_p30 = ALICE_276TEV_G2_DATA["dphi_30_40"][::2]
    al_g30 = 0.20 * 1e3 * (ALICE_276TEV_G2_DATA["g2_dphi_30_40"] - np.mean(ALICE_276TEV_G2_DATA["g2_dphi_30_40"]))[::2]

    m_05_full = 1e3 * (curves["dphi_full_05"] - np.mean(curves["dphi_full_05"]))
    m_05_bg = 1e3 * (curves["dphi_bg_05"] - np.mean(curves["dphi_bg_05"]))
    m_30_full = 0.20 * 1e3 * (curves["dphi_full_30"] - np.mean(curves["dphi_full_30"]))

    ax3a.plot(al_p05, al_g05, "o", color="blue", ms=5.0, label="ALICE 0-5%")
    ax3a.plot(al_p30, al_g30, "s", color="red", ms=4.8, label=r"$0.2\times$ ALICE 30-40%")
    # 3 lines in Panel (a)
    ax3a.plot(dphi, m_05_full, "-", color="blue", lw=2.4, label="0-5% full")
    ax3a.plot(dphi, m_05_bg, "--", color="blue", lw=2.1, label="0-5% no hydro fluc.")
    ax3a.plot(dphi, m_30_full, "-", color="red", lw=2.4, label=r"$0.2\times$ 30-40% full")
    ax3a.set_xlim(-0.5 * np.pi, 1.5 * np.pi)
    ax3a.set_ylim(-6.2, 11.2)
    ax3a.set_xticks([-0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi])
    ax3a.set_xticklabels([r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$"])
    ax3a.set_xlabel(r"$\Delta\phi\ [\mathrm{rad}]$")
    ax3a.set_ylabel(r"$G_2(\Delta\phi) - \langle G_2\rangle$")
    ax3a.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax3a.transAxes, fontsize=13.0)
    ax3a.text(0.05, 0.89, "(a)", transform=ax3a.transAxes, fontsize=15.5)
    ax3a.legend(loc="upper right", fontsize=10.8, handlelength=1.8)

    np_mod = curves["cent_npart"]
    s_eta_1d = curves["cent_s1d"]
    s_eta_2d = curves["cent_s2d"]
    s_phi = curves["cent_sphi"]

    ax3b.errorbar(
        ALICE_276TEV_G2_DATA["n_part"], ALICE_276TEV_G2_DATA["sigma_deta_1d"],
        yerr=ALICE_276TEV_G2_DATA["sigma_deta_1d_err"],
        fmt="o", mfc="white", mec="blue", ecolor="blue", mew=1.4, ms=5.4, capsize=2.0,
        label=r"ALICE $\sigma_{\Delta\eta}^{\mathrm{1D}}$",
    )
    ax3b.errorbar(
        ALICE_276TEV_G2_DATA["n_part"], ALICE_276TEV_G2_DATA["sigma_deta_2d"],
        yerr=[ALICE_276TEV_G2_DATA["sigma_deta_2d_err_minus"], ALICE_276TEV_G2_DATA["sigma_deta_2d_err_plus"]],
        fmt="o", color="blue", ms=5.4, capsize=2.0, label=r"ALICE $\sigma_{\Delta\eta}^{\mathrm{2D}}$",
    )
    ax3b.errorbar(
        ALICE_276TEV_G2_DATA["n_part"], ALICE_276TEV_G2_DATA["sigma_dphi"],
        yerr=ALICE_276TEV_G2_DATA["sigma_dphi_err"],
        fmt="s", color="red", ms=5.0, capsize=2.0, label=r"ALICE $\sigma_{\Delta\phi}$",
    )
    # 3 lines in Panel (b)
    ax3b.plot(np_mod, s_eta_1d, "--", color="blue", lw=2.3, label=r"$\sigma_{\Delta\eta}^{\mathrm{1D}}$ (+ flow bg)")
    ax3b.plot(np_mod, s_eta_2d, "-", color="blue", lw=2.4, label=r"$\sigma_{\Delta\eta}^{\mathrm{2D}}$ (flow-sub.)")
    ax3b.plot(np_mod, s_phi, "-", color="red", lw=2.4, label=r"$\sigma_{\Delta\phi}$")
    ax3b.set_xlim(0.0, 405.0)
    ax3b.set_ylim(0.38, 1.05)
    ax3b.set_xlabel(r"$\langle N_{\mathrm{part}}\rangle$")
    ax3b.set_ylabel(r"$\sigma_{\Delta\eta},\ \sigma_{\Delta\phi}\ [\mathrm{rad}]$")
    ax3b.text(0.89, 0.89, "(b)", transform=ax3b.transAxes, fontsize=15.5)
    ax3b.legend(loc="upper left", ncol=2, fontsize=10.8, columnspacing=0.8, handlelength=1.7)
    save_both(fig3, docs_dir, paper_dir, "prl_g2_dphi_and_widths")

    # =========================================================================
    # FIG. 4: STAR + ALICE [p_t] Fluctuations & Soft-to-Hard Harmonics V_{1..3}(p_t) (3 lines/panel)
    # =========================================================================
    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(11.4, 4.3))
    fig4.subplots_adjust(wspace=0.22)

    ax4a.set_yscale("log")
    style_ax(ax4a, log_y=True)
    ax4a.errorbar(
        ALICE_276TEV_PT_FLUC_DATA["n_part"],
        ALICE_276TEV_PT_FLUC_DATA["rel_dyn_sigma_pt_pct"],
        yerr=ALICE_276TEV_PT_FLUC_DATA["rel_dyn_sigma_pt_err_pct"],
        fmt="o", color="red", ms=5.0, capsize=2.0, label="ALICE 2.76 TeV",
    )
    ax4a.errorbar(
        STAR_200GEV_AUAU_DATA["n_part"],
        STAR_200GEV_AUAU_DATA["rel_dyn_corr_pct"],
        yerr=STAR_200GEV_AUAU_DATA["rel_syst_frac"] * STAR_200GEV_AUAU_DATA["rel_dyn_corr_pct"],
        fmt="s", color="blue", ms=5.0, capsize=2.0, label="STAR 200 GeV",
    )
    al_pts = res_json["alice_276tev_pt_fluctuations"]
    st_pts = star_json["eta_s_0.08"]
    # 3 lines in Panel (a)
    ax4a.plot([p["N_part"] for p in al_pts], [p["sigma_total_pct"] for p in al_pts], "-", color="red", lw=2.4, label="PbPb 2.76 TeV")
    ax4a.plot([p["n_part_glauber"] for p in st_pts], [p["sigma_total_pct"] for p in st_pts], "--", color="blue", lw=2.4, label="AuAu 200 GeV")
    ax4a.plot([p["N_part"] for p in al_pts], [p["sigma_hydro_pct"] for p in al_pts], ":", color="black", lw=2.3, label="thermal only")
    ax4a.set_xlim(0.0, 405.0)
    ax4a.set_ylim(0.22, 9.0)
    ax4a.set_xlabel(r"$\langle N_{\mathrm{part}}\rangle$")
    ax4a.set_ylabel(r"$\sqrt{C_m}/\langle p_t\rangle\ [\%]$")
    ax4a.text(0.05, 0.10, "(a)", transform=ax4a.transAxes, fontsize=15.5)
    ax4a.legend(loc="upper right", fontsize=11.0, handlelength=1.8)

    ax4b.set_yscale("log")
    style_ax(ax4b, log_y=True)
    pt_al = ALICE_276TEV_SOFT_HARMONICS_DATA["pt_center_gev"]
    v1_al = ALICE_276TEV_SOFT_HARMONICS_DATA["V1_delta"]
    v1_err = ALICE_276TEV_SOFT_HARMONICS_DATA["V1_delta_err"]
    pos_m = v1_al >= 0.0
    ax4b.errorbar(
        pt_al, 1e4 * ALICE_276TEV_SOFT_HARMONICS_DATA["V2_delta"],
        yerr=1e4 * ALICE_276TEV_SOFT_HARMONICS_DATA["V2_delta_err"],
        fmt="o", color="red", ms=5.3, capsize=2.0, label=r"ALICE $V_{2\Delta}$",
    )
    ax4b.errorbar(
        pt_al, 1e4 * ALICE_276TEV_SOFT_HARMONICS_DATA["V3_delta"],
        yerr=1e4 * ALICE_276TEV_SOFT_HARMONICS_DATA["V3_delta_err"],
        fmt="^", color="blue", ms=5.5, capsize=2.0, label=r"ALICE $V_{3\Delta}$",
    )
    ax4b.errorbar(
        pt_al[pos_m], 1e4 * np.abs(v1_al[pos_m]), yerr=1e4 * v1_err[pos_m],
        fmt="D", color="black", ms=5.0, capsize=2.0, label=r"ALICE $|V_{1\Delta}|$",
    )
    if np.any(~pos_m):
        ax4b.errorbar(
            pt_al[~pos_m], 1e4 * np.abs(v1_al[~pos_m]), yerr=1e4 * v1_err[~pos_m],
            fmt="D", mfc="white", mec="black", ecolor="black", mew=1.5, ms=5.4, capsize=2.0,
        )
    hm = res_json["alice_0_10_harmonics"]
    pt_m = np.array(hm["pt_center_gev"])
    v1_m = np.array(hm["V1_delta"])
    # 3 lines in Panel (b)
    ax4b.plot(pt_m, 1e4 * np.array(hm["V2_delta"]), "-", color="red", lw=2.4, label=r"$V_{2\Delta}$")
    ax4b.plot(pt_m, 1e4 * np.array(hm["V3_delta"]), "--", color="blue", lw=2.4, label=r"$V_{3\Delta}$")
    ax4b.plot(pt_m, 1e4 * np.abs(v1_m), ":", color="black", lw=2.4, label=r"$|V_{1\Delta}|$")
    if np.any(v1_m < 0.0):
        ax4b.plot(pt_m[v1_m < 0.0], 1e4 * np.abs(v1_m[v1_m < 0.0]), "D", mfc="white", mec="black", mew=1.4, ms=5.0)
    ax4b.set_xlim(0.20, 1.90)
    ax4b.set_ylim(0.06, 480.0)
    ax4b.set_xlabel(r"$p_t\ [\mathrm{GeV}/c]$")
    ax4b.set_ylabel(r"$10^4\,|V_{n\Delta}(p_t)|$")
    ax4b.text(0.88, 0.10, "(b)", transform=ax4b.transAxes, fontsize=15.5)
    ax4b.legend(loc="upper left", ncol=2, fontsize=10.6, columnspacing=0.8, handlelength=1.7)
    save_both(fig4, docs_dir, paper_dir, "prl_pt_and_harmonics")

    # =========================================================================
    # FIG. 5 (Appendix A): Pratt vs. Kapusta-FDT Comparison (3 lines/panel)
    # =========================================================================
    fig5, (ax5a, ax5b) = plt.subplots(1, 2, figsize=(11.4, 4.3))
    fig5.subplots_adjust(wspace=0.22)
    style_ax(ax5a)
    style_ax(ax5b)

    y_pratt = 1e3 * (curves["full_4"] - B_mod_05)
    y_kap0 = 1e3 * (curves["kap_nopreeq_full_05"] - B_mod_05)
    y_kap_tau0 = 1e3 * (
        curves["kap_distinct_05"] + curves["preeq_4"] + curves["decay_05"] + curves["bg_4"] - B_mod_05
    )

    ax5a.plot(al_eta, al_y, "o", color="red", ms=5.6, zorder=5, label="ALICE")
    # 3 lines in Panel (a)
    ax5a.plot(deta, y_pratt, "-", color="blue", lw=2.4, label=r"Pratt ($\sigma_0^\eta = 4$)")
    ax5a.plot(deta, y_kap0, "--", color="black", lw=2.3, label=r"Kapusta ($\delta\Phi_0 = 0$)")
    ax5a.plot(deta, y_kap_tau0, ":", color="blue", lw=2.4, label=r"Kapusta $+\ \Sigma(\tau_0)$")
    ax5a.set_xlim(-1.68, 1.68)
    ax5a.set_ylim(-0.28, 1.18)
    ax5a.set_xlabel(r"$\Delta\eta$")
    ax5a.set_ylabel(r"$G_2(\Delta\eta)$")
    ax5a.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax5a.transAxes, fontsize=13.0)
    ax5a.text(0.05, 0.89, "(a)", transform=ax5a.transAxes, fontsize=15.5)
    ax5a.legend(loc="upper right", fontsize=10.8, handlelength=1.8)

    s_eta_kap = curves["cent_skap"]
    ax5b.errorbar(
        ALICE_276TEV_G2_DATA["n_part"], ALICE_276TEV_G2_DATA["sigma_deta_1d"],
        yerr=ALICE_276TEV_G2_DATA["sigma_deta_1d_err"],
        fmt="o", mfc="white", mec="blue", ecolor="blue", mew=1.4, ms=5.4, capsize=2.0,
        label=r"ALICE $\sigma_{\Delta\eta}^{\mathrm{1D}}$",
    )
    ax5b.errorbar(
        ALICE_276TEV_G2_DATA["n_part"], ALICE_276TEV_G2_DATA["sigma_deta_2d"],
        yerr=[ALICE_276TEV_G2_DATA["sigma_deta_2d_err_minus"], ALICE_276TEV_G2_DATA["sigma_deta_2d_err_plus"]],
        fmt="o", color="blue", ms=5.4, capsize=2.0, label=r"ALICE $\sigma_{\Delta\eta}^{\mathrm{2D}}$",
    )
    # 3 lines in Panel (b)
    ax5b.plot(np_mod, s_eta_1d, "--", color="blue", lw=2.3, label=r"Pratt $\sigma_{\Delta\eta}^{\mathrm{1D}}$")
    ax5b.plot(np_mod, s_eta_2d, "-", color="blue", lw=2.4, label=r"Pratt $\sigma_{\Delta\eta}^{\mathrm{2D}}$")
    ax5b.plot(np_mod, s_eta_kap, ":", color="black", lw=2.4, label=r"Kapusta ($\delta\Phi_0 = 0$)")
    ax5b.set_xlim(0.0, 405.0)
    ax5b.set_ylim(0.22, 1.05)
    ax5b.set_xlabel(r"$\langle N_{\mathrm{part}}\rangle$")
    ax5b.set_ylabel(r"$\sigma_{\Delta\eta}$")
    ax5b.text(0.89, 0.89, "(b)", transform=ax5b.transAxes, fontsize=15.5)
    ax5b.legend(loc="upper left", ncol=2, fontsize=10.8, columnspacing=0.8, handlelength=1.7)
    save_both(fig5, docs_dir, paper_dir, "appendix_kapusta_vs_pratt")

    # =========================================================================
    # FIG. 6 (Appendix B): Spectral Convergence & 3+1D Energy Conservation (3 lines/panel)
    # =========================================================================
    fig6, (ax6a, ax6b) = plt.subplots(1, 2, figsize=(11.4, 4.3))
    fig6.subplots_adjust(wspace=0.22)

    ax6a.set_xscale("log")
    ax6a.set_yscale("log")
    style_ax(ax6a, log_x=True, log_y=True)
    sc = conv_json["spatial_convergence"]
    # 3 lines in Panel (a)
    ax6a.plot(sc["N_list"], sc["err_spectral"], "-", color="red", lw=2.4, label="spectral")
    ax6a.plot(sc["N_list"], sc["err_fd4"], "--", color="blue", lw=2.4, label="4th-order FD")
    ax6a.plot(sc["N_list"], sc["err_fd2"], ":", color="black", lw=2.4, label="2nd-order FD")
    ax6a.set_xlabel(r"$N$")
    ax6a.set_ylabel(r"$\|G - G_{\mathrm{exact}}\|/\|G_{\mathrm{exact}}\|$")
    ax6a.set_ylim(3e-10, 2.5)
    ax6a.text(0.88, 0.89, "(a)", transform=ax6a.transAxes, fontsize=15.5)
    ax6a.legend(loc="center left", bbox_to_anchor=(0.04, 0.44), fontsize=11.5, handlelength=1.9)

    style_ax(ax6b)
    # 3 lines in Panel (b)
    ax6b.plot(curves["taus_41"], 1e3 * curves["err_41"], ":", color="black", lw=2.4, label=r"$N_\tau = 41$")
    ax6b.plot(curves["taus_81"], 1e3 * curves["err_81"], "--", color="blue", lw=2.4, label=r"$N_\tau = 81$")
    ax6b.plot(curves["taus_161"], 1e3 * curves["err_161"], "-", color="red", lw=2.4, label=r"$N_\tau = 161$")
    ax6b.set_xlim(0.6, 3.0)
    ax6b.set_ylim(0.0, 2.7)
    ax6b.set_xlabel(r"$\tau\ [\mathrm{fm}/c]$")
    ax6b.set_ylabel(r"$|E(\tau) + W_L(\tau) - E_0|/E_0$")
    ax6b.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax6b.transAxes, fontsize=13.0)
    ax6b.text(0.05, 0.89, "(b)", transform=ax6b.transAxes, fontsize=15.5)
    ax6b.legend(loc="center right", bbox_to_anchor=(0.97, 0.48), fontsize=11.5, handlelength=1.9)
    save_both(fig6, docs_dir, paper_dir, "appendix_algorithm_verification")

    print(f"Generated all 6 Savchuk-style PRL & Appendix figures ({time.perf_counter() - t0:.1f}s).")


if __name__ == "__main__":
    main()
