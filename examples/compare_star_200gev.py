"""Comparison of 3+1D Spectral Adjoint Hydrodynamics against STAR 200 GeV Au+Au p_T Fluctuations.

Compares 3+1D Woods-Saxon Optical Glauber + Israel-Stewart Adjoint Green's function predictions
directly against published STAR Collaboration Au+Au sqrt(s_NN) = 200 GeV measurements
(Phys. Rev. C 99, 044918 (2019) [arXiv:1901.00837], |eta| < 0.5, 0.20 <= p_T <= 2.0 GeV/c)
across all 9 centrality classes (0-5% to 70-80%, N_part = 15.7 to 350.4).

Generates:
  - `docs/figures/star_200gev_pt_comparison.png` and `paper/figures/star_200gev_pt_comparison.pdf`
  - `docs/figures/star_200gev_results.json`
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

jax.config.update("jax_enable_x64", True)

from spectralhydro import (
    STAR_200GEV_AUAU_DATA,
    TransportEOS,
    compute_star_centrality_point,
    evolve_nonlinear_background,
    optical_glauber_auau_3d,
)


def run_centrality_sweep(
    eta_over_s: float,
    kappa_eps: float = 105.0,
    flux_tube_kappa: float = 0.78,
    c_tau_pi: float = 5.0,
) -> list[dict]:
    """Run all 9 STAR 200 GeV Au+Au centrality bins for a given specific shear viscosity eta/s."""
    eos = TransportEOS(
        cs2_val=0.31,
        eta_over_s=eta_over_s,
        c_tau_pi=c_tau_pi,
        zeta_over_s_max=0.025,
        T_peak=0.88,
        width_T=0.18,
        eps_reg=0.80,
    )
    grid = (24, 24, 20)
    box = (28.0, 28.0, 12.0)

    # Impact parameters tuned so Woods-Saxon Optical Glauber matches STAR's 9 MC-Glauber N_part bins
    b_calibrated = [2.22, 4.10, 5.62, 7.22, 8.38, 9.58, 10.62, 11.55, 12.38]

    results = []
    for idx, (cent, npart_star, b_val, star_pct) in enumerate(
        zip(
            STAR_200GEV_AUAU_DATA["centrality"],
            STAR_200GEV_AUAU_DATA["n_part"],
            b_calibrated,
            STAR_200GEV_AUAU_DATA["rel_dyn_corr_pct"],
        )
    ):
        gl = optical_glauber_auau_3d(
            b_val, grid, box, kappa_eps=kappa_eps, eps_floor=1.10, dtype=jnp.float32
        )
        # Centrality-dependent fireball lifetime cooling to freeze-out
        tau_f = max(1.80, 5.1 * (gl.n_part_total / 350.4) ** 0.31)
        taus = jnp.linspace(0.6, tau_f, 120, dtype=jnp.float32)

        bg = evolve_nonlinear_background(
            eos,
            gl.phi_init,
            taus,
            box,
            use_two_thirds_dealias=False,
            regulate_halo=True,
            hypervisc_strength=0.12,
        )
        pt_res = compute_star_centrality_point(
            eos,
            bg,
            taus,
            gl,
            box,
            T_freezeout_cut=0.70,
            flux_tube_kappa=flux_tube_kappa,
            flux_tube_sigma_perp_fm=0.50,
            hypervisc_strength=0.12,
        )
        pt_res["centrality"] = cent
        pt_res["n_part_star"] = float(npart_star)
        pt_res["star_pct"] = float(star_pct)
        pt_res["tau_f_fm"] = float(tau_f)
        results.append(pt_res)
        print(
            f"  [eta/s={eta_over_s:.2f}] {cent:6s} | N_part={pt_res['n_part_glauber']:5.1f} (STAR {npart_star:5.1f}) "
            f"| tau_f={tau_f:.2f} fm | dN_ch/deta={pt_res['dN_ch_deta']:5.1f} | <p_T>={pt_res['mean_pt_mev']:.0f} MeV "
            f"| hydro={pt_res['sigma_hydro_pct']:.3f}% + init={pt_res['sigma_init_pct']:.3f}% "
            f"-> tot={pt_res['sigma_total_pct']:.3f}% (STAR: {star_pct:.3f}%)"
        )
    return results


def main() -> None:
    t0 = time.perf_counter()
    docs_dir = Path(__file__).resolve().parents[1] / "docs" / "figures"
    paper_dir = Path(__file__).resolve().parents[1] / "paper" / "figures"
    docs_dir.mkdir(parents=True, exist_ok=True)
    paper_dir.mkdir(parents=True, exist_ok=True)

    print("=== STAR sqrt(s_NN) = 200 GeV Au+Au Transverse Momentum Fluctuation Comparison ===")
    json_out = docs_dir / "star_200gev_results.json"
    if "--replot-only" in sys.argv and json_out.exists():
        saved = json.loads(json_out.read_text())
        res_008 = saved["eta_s_0.08"]
        res_020 = saved["eta_s_0.20"]
        elapsed = saved["wall_time_18_runs_s"]
    else:
        res_008 = run_centrality_sweep(eta_over_s=0.08, kappa_eps=105.0, flux_tube_kappa=0.78)
        res_020 = run_centrality_sweep(eta_over_s=0.20, kappa_eps=105.0, flux_tube_kappa=0.78)
        elapsed = time.perf_counter() - t0
        print(f"\nCompleted 18 full 3+1D Optical Glauber + Adjoint centrality runs in {elapsed:.1f} s")

    npart_star = STAR_200GEV_AUAU_DATA["n_part"]
    star_val = STAR_200GEV_AUAU_DATA["rel_dyn_corr_pct"]
    star_err = star_val * STAR_200GEV_AUAU_DATA["rel_syst_frac"]

    np_model = np.array([r["n_part_glauber"] for r in res_008])
    tot_008 = np.array([r["sigma_total_pct"] for r in res_008])
    tot_020 = np.array([r["sigma_total_pct"] for r in res_020])
    init_008 = np.array([r["sigma_init_pct"] for r in res_008])
    hyd_008 = np.array([r["sigma_hydro_pct"] for r in res_008])
    hyd_020 = np.array([r["sigma_hydro_pct"] for r in res_020])
    dn_deta = np.array([r["dN_ch_deta"] for r in res_008])
    mean_pt = np.array([r["mean_pt_mev"] for r in res_008])

    # Sort in ascending N_part for clean plotting
    order = np.argsort(np_model)
    np_s = np_model[order]

    order_star = np.argsort(npart_star)
    np_st = npart_star[order_star]
    st_v = star_val[order_star]
    st_e = star_err[order_star]

    plt.rcParams.update({"font.size": 10.5, "axes.labelsize": 11, "axes.titlesize": 11.5})
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), constrained_layout=True)

    # Panel A: Log-log centrality dependence vs STAR 200 GeV data
    ax = axes[0]
    n_grid = np.geomspace(12.0, 400.0, 200)
    ax.loglog(
        n_grid,
        22.32 / np.sqrt(n_grid),
        "--",
        color="black",
        lw=1.3,
        alpha=0.7,
        label=r"STAR fit $22.32\%/\sqrt{N_{\mathrm{part}}}$",
    )
    ax.errorbar(
        np_st,
        st_v,
        yerr=st_e,
        fmt="o",
        color="#d62728",
        ms=6.5,
        capsize=3,
        lw=1.5,
        zorder=5,
        label="STAR Au+Au 200 GeV (PRC 99, 044918)",
    )
    ax.fill_between(
        np_s,
        np.minimum(tot_008[order], tot_020[order]),
        np.maximum(tot_008[order], tot_020[order]),
        color="#2b5c8f",
        alpha=0.25,
    )
    ax.loglog(
        np_s,
        tot_008[order],
        "-",
        color="#2b5c8f",
        lw=2.4,
        label=r"Full 3+1D Adjoint ($\eta/s = 0.08$--$0.20$)",
    )
    ax.loglog(
        np_s,
        init_008[order],
        ":",
        color="#1b9e77",
        lw=2.1,
        label=r"Initial flux tubes ($\tau_0 \to \tau_f$ response)",
    )
    ax.loglog(
        np_s,
        hyd_008[order],
        "-.",
        color="#d95f02",
        lw=2.0,
        label=r"In-medium FDT noise ($\eta/s = 0.08$)",
    )
    ax.loglog(
        np_s,
        hyd_020[order],
        "--",
        color="#e7298a",
        lw=1.9,
        label=r"In-medium FDT noise ($\eta/s = 0.20$)",
    )
    ax.set_xlabel(r"Participating nucleons $N_{\mathrm{part}}$")
    ax.set_ylabel(r"$\sqrt{\langle \Delta p_{t,i}\,\Delta p_{t,j}\rangle} / \langle\!\langle p_t\rangle\!\rangle\ \ [\%]$")
    ax.set_title(r"(a) STAR 200 GeV Au+Au ($|\eta|<0.5,\ 0.2\leq p_T\leq 2$ GeV)")
    ax.set_xlim(11.0, 430.0)
    ax.set_ylim(0.15, 10.0)
    ax.set_xticks([15, 30, 60, 120, 240, 400])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(frameon=True, fontsize=8.4, loc="lower left")
    ax.grid(True, which="both", alpha=0.25)

    # Panel B: Ratio to 22.32% / sqrt(N_part) baseline
    ax = axes[1]
    fit_st = 22.32 / np.sqrt(np_st)
    fit_m = 22.32 / np.sqrt(np_s)
    ax.axhline(1.0, color="black", ls="--", lw=1.2, alpha=0.7)
    ax.errorbar(
        np_st,
        st_v / fit_st,
        yerr=st_e / fit_st,
        fmt="o",
        color="#d62728",
        ms=6.5,
        capsize=3,
        lw=1.5,
        label="STAR Data / Power Law",
    )
    ax.plot(
        np_s,
        tot_008[order] / fit_m,
        "s-",
        color="#2b5c8f",
        lw=2.2,
        ms=5.0,
        label=r"3+1D Model ($\eta/s = 0.08$) / Power Law",
    )
    ax.plot(
        np_s,
        tot_020[order] / fit_m,
        "^-.",
        color="#7570b3",
        lw=2.1,
        ms=5.0,
        label=r"3+1D Model ($\eta/s = 0.20$) / Power Law",
    )
    ax.set_xscale("log")
    ax.set_xlabel(r"Participating nucleons $N_{\mathrm{part}}$")
    ax.set_ylabel(r"Ratio to $22.32\% / \sqrt{N_{\mathrm{part}}}$")
    ax.set_title(r"(b) $N_{\mathrm{part}}^{-1/2}$ Scaling & Viscosity Sensitivity")
    ax.set_xlim(11.0, 430.0)
    ax.set_ylim(0.65, 1.35)
    ax.set_xticks([15, 30, 60, 120, 240, 400])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(frameon=True, fontsize=8.8)
    ax.grid(True, which="both", alpha=0.25)

    # Panel C: Bulk observables & Thermal FDT variance share
    ax = axes[2]
    ax2 = ax.twinx()
    l1 = ax.plot(
        np_s,
        dn_deta[order],
        "o-",
        color="#2b5c8f",
        lw=2.2,
        label=r"$dN_{\mathrm{ch}}/d\eta|_{|\eta|<0.5}$ (left)",
    )
    l2 = ax2.plot(
        np_s,
        mean_pt[order],
        "s--",
        color="#1b9e77",
        lw=2.1,
        label=r"$\langle\!\langle p_T\rangle\!\rangle_{0.2\leq p_T\leq 2}$ [MeV] (right)",
    )
    l3 = ax2.plot(
        np_s,
        100.0 * (hyd_020[order] ** 2) / (tot_020[order] ** 2) * 10.0,
        "^:",
        color="#e7298a",
        lw=2.1,
        label=r"FDT variance share ($\eta/s=0.20$) $\times 10$ [%]",
    )
    ax.set_xlabel(r"Participating nucleons $N_{\mathrm{part}}$")
    ax.set_ylabel(r"Accepted tracks $dN_{\mathrm{ch}}/d\eta$ ($0.2\leq p_T\leq 2$ GeV)", color="#2b5c8f")
    ax2.set_ylabel(r"$\langle\!\langle p_T\rangle\!\rangle$ [MeV]  /  $10\times$ FDT Share [%]", color="#1b9e77")
    ax.set_title("(c) Multiplicity, Radial-Flow $\\langle p_T\\rangle$, & FDT Share")
    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, frameon=True, fontsize=8.6, loc="center right")
    ax.grid(True, alpha=0.25)

    png_path = docs_dir / "star_200gev_pt_comparison.png"
    pdf_path = paper_dir / "star_200gev_pt_comparison.pdf"
    fig.savefig(png_path, dpi=180)
    fig.savefig(pdf_path)
    fig.savefig(paper_dir / "star_200gev_pt_comparison.png", dpi=180)
    plt.close(fig)
    print(f"Saved {png_path} and {pdf_path}")

    summary = {
        "wall_time_18_runs_s": elapsed,
        "eta_s_0.08": res_008,
        "eta_s_0.20": res_020,
    }
    (docs_dir / "star_200gev_results.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
