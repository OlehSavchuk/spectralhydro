"""Generate (3+1)D causal Israel-Stewart animations on GPU:
1. `anim_3d_greens_relaxation.{gif,mp4}`: 3D Green's function wave shell & shear-stress relaxation.
2. `anim_flux_tubes_to_pt_pt.{gif,mp4}`: Color flux tubes morphing into p_t-p_t G_2(deta, dphi) ridge.
"""

from __future__ import annotations

from dataclasses import replace
import json
import os
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_spectralhydro")

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np
from PIL import Image
from scipy.optimize import curve_fit

from spectralhydro.eos import TransportEOS
from spectralhydro.inhomogeneous import (
    _etd_phi_functions,
    _stiff_relaxation_rates,
    evolve_nonlinear_background,
    make_spectral_wavenumbers_and_filter,
    nonlinear_milne_rhs,
    spectral_filter_field,
)
from spectralhydro.lhc_pbpb import (
    ALICE_276TEV_G2_DATA,
    HBARC_GEV_FM,
    build_3d_g2_harmonic_weights,
    compute_3d_savchuk_g2_correlator,
    optical_glauber_pbpb_3d,
)


def propagate_linearized_trajectory_batch(
    eos: TransportEOS,
    bg_traj: jax.Array,
    tau_grid: jax.Array,
    dphi_init_batch: jax.Array,
    box_lengths: tuple[float, float, float],
    hypervisc_strength: float = 0.05,
) -> jax.Array:
    """Propagate B perturbations forward around 3+1D background, returning full history (N_tau, B, Nx, Ny, Neta, 10)."""
    grid_shape = dphi_init_batch.shape[1:4]
    kx, ky, keta, _ = make_spectral_wavenumbers_and_filter(
        grid_shape, box_lengths, use_two_thirds_dealias=False,
        hypervisc_strength=hypervisc_strength, dtype=dphi_init_batch.dtype,
    )
    # SO(2)-isotropic radial transverse spectral filter to eliminate Cartesian sinc diffraction beams
    nx, ny, neta = grid_shape
    fx = jnp.abs(jnp.fft.fftfreq(nx)) * 2.0
    fy = jnp.abs(jnp.fft.fftfreq(ny)) * 2.0
    fe = jnp.abs(jnp.fft.rfftfreq(neta)) * 2.0
    FX, FY, FE = jnp.meshgrid(fx, fy, fe, indexing="ij")
    r_perp = jnp.sqrt(FX ** 2 + FY ** 2)
    r_sq = FX ** 2 + FY ** 2 + FE ** 2
    mask = jnp.exp(-36.0 * (r_perp ** 24) - 36.0 * (FE ** 24) - hypervisc_strength * (r_sq ** 3)).astype(
        dphi_init_batch.dtype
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

    @jax.jit
    def run_scan(dp_init):
        def step_fn(dphi_curr, step_data):
            t0, t1, bg0, bg1 = step_data
            dt = t1 - t0
            D0 = _stiff_relaxation_rates(eos, bg0, t0)[None, ...]
            E, phi1, phi2 = _etd_phi_functions(D0 * dt)
            N0 = vm_jvp(bg0, t0, dphi_curr) + D0 * dphi_curr
            dphi_star = vm_filter(E * dphi_curr + dt * phi1 * N0)
            N1 = vm_jvp(bg1, t1, dphi_star) + D0 * dphi_star
            dphi_next = vm_filter(dphi_star + dt * phi2 * (N1 - N0))
            return dphi_next, dphi_next

        step_inputs = (tau_grid[:-1], tau_grid[1:], bg_full[:-1], bg_full[1:])
        _, hist = jax.lax.scan(step_fn, dp_init, step_inputs)
        return jnp.concatenate([dp_init[None, ...], hist], axis=0)

    return run_scan(dphi0)


def build_greens_and_flux_tube_initials(
    glauber_init,
    box_lengths: tuple[float, float, float],
    n_flux_events: int = 12,
    seed: int = 2026,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Build initial perturbations: [0] 3D Green's function impulse; [1:] 3D color flux-tube events."""
    eps0 = np.asarray(glauber_init.phi_init[..., 0], dtype=np.float64)
    nx, ny, neta = eps0.shape
    lx, ly, leta = box_lengths
    x = np.linspace(-0.5 * lx, 0.5 * lx, nx, endpoint=False)
    y = np.linspace(-0.5 * ly, 0.5 * ly, ny, endpoint=False)
    eta = np.linspace(-0.5 * leta, 0.5 * leta, neta, endpoint=False)
    X, Y, ETA = np.meshgrid(x, y, eta, indexing="ij")

    # [0] Well-resolved off-center 3D energy + shear-stress impulse (sigma_r > 2 * dx -> zero Gibbs ringing)
    x0_pt, y0_pt, eta0_pt = 2.4, 0.0, 0.0
    sig_r, sig_e = 1.42, 0.72
    g_spatial = np.exp(
        -0.5 * (((X - x0_pt) ** 2 + (Y - y0_pt) ** 2) / (sig_r ** 2) + ((ETA - eta0_pt) / sig_e) ** 2)
    )
    dphi_green = np.zeros((nx, ny, neta, 10), dtype=np.float32)
    dphi_green[..., 0] = 1.0 * g_spatial  # delta eps
    dphi_green[..., 5] = -0.45 * g_spatial  # initial LRF longitudinal shear stress delta pi_L (T_0)
    # [1] Realistic Glauber/Glasma 3D longitudinal color flux-tube event (CM-recentered & balanced)
    rng = np.random.default_rng(seed)
    eps_floor = float(np.min(eps0))
    eps_core = np.maximum(eps0[..., neta // 2] - 1.15 * eps_floor, 0.0)
    prob_2d = eps_core / np.sum(eps_core)

    n_tubes = 18
    flat_idx = rng.choice(nx * ny, size=n_tubes, replace=True, p=prob_2d.ravel())
    ix_t, iy_t = np.unravel_index(flat_idx, (nx, ny))
    signs = np.array([1.0 if k % 2 == 0 else -1.0 for k in range(n_tubes)], dtype=np.float64)
    rng.shuffle(signs)
    eta_centers = rng.uniform(-1.6, 1.6, size=n_tubes)

    flux_3d = np.zeros((nx, ny, neta), dtype=np.float64)
    sig_ft_perp = 1.05  # fm (well-resolved Glasma/Glauber tube hotspot width > 1.5 * dx)
    sig_ft_eta = 3.8    # longitudinal flux-tube coherence sigma_0^eta ~ 4
    for sgn, ixt, iyt, ec in zip(signs, ix_t, iy_t, eta_centers):
        xt = x[ixt] + rng.uniform(-0.25, 0.25)
        yt = y[iyt] + rng.uniform(-0.25, 0.25)
        r2 = (X - xt) ** 2 + (Y - yt) ** 2
        de = ETA - ec
        # Longitudinal flux tube balanced by wide negative conservation wings
        prof_eta = np.exp(-0.5 * (de / sig_ft_eta) ** 2) - 0.45 * np.exp(-0.5 * (de / (2.2 * sig_ft_eta)) ** 2)
        flux_3d += sgn * np.exp(-0.5 * r2 / (sig_ft_perp ** 2)) * prof_eta

    core_envelope = np.maximum(eps0 - 1.05 * eps_floor, 0.0) / np.maximum(np.max(eps0), 1e-6)
    flux_3d *= np.sqrt(core_envelope)
    flux_3d -= np.mean(flux_3d, axis=(0, 1), keepdims=True) * (core_envelope / np.maximum(np.mean(core_envelope, axis=(0, 1), keepdims=True), 1e-6))
    flux_3d *= 0.22 * np.max(eps0) / np.maximum(np.max(np.abs(flux_3d)), 1e-8)

    dphi_flux = np.zeros((nx, ny, neta, 10), dtype=np.float32)
    dphi_flux[..., 0] = flux_3d.astype(np.float32)

    batch = np.stack([dphi_green, dphi_flux], axis=0)
    return batch, (x0_pt, y0_pt, eta0_pt)


def simulate_all_animation_data() -> dict:
    """Run (3+1)D GPU Israel-Stewart simulations for Green's function + Flux-tube -> p_t-p_t G_2."""
    eos = replace(
        TransportEOS.lattice_qcd(eta_over_s=0.24, zeta_over_s_max=0.042, eps_reg=0.18),
        c_tau_pi=2.6,
    )
    # High-res 64x64x48 3D grid (dx = dy = 0.6875 fm) for smooth, diffraction-free spatial snapshots
    grid_spatial = (64, 64, 48)
    box_lhc = (44.0, 44.0, 14.0)
    u_grid = jnp.linspace(0.0, 1.0, 161, dtype=jnp.float32) ** 1.5
    taus = 0.42 + (10.1 - 0.42) * u_grid

    gl_spatial = optical_glauber_pbpb_3d(
        2.55, grid_spatial, box_lhc, eos=eos, kappa_eps=86.0, x_hard=0.145,
        eta_flat=3.5, sigma_eta=2.1, eps_floor=0.20, nucleon_smearing_fm=0.80,
        pre_eq_flow_coeff=0.02, dtype=jnp.float32,
    )
    bg_spatial = evolve_nonlinear_background(
        eos, gl_spatial.phi_init, taus, box_lhc,
        use_two_thirds_dealias=False, regulate_halo=True, hypervisc_strength=0.038,
    )
    init_batch, green_pt = build_greens_and_flux_tube_initials(gl_spatial, box_lhc)
    dphi_hist = propagate_linearized_trajectory_batch(
        eos, bg_spatial, taus, jnp.asarray(init_batch), box_lhc, hypervisc_strength=0.038,
    )

    T_bg_mev = np.asarray(eos.temperature(bg_spatial[..., 0]), dtype=np.float64) * HBARC_GEV_FM * 1e3
    s_bg = np.asarray(eos.entropy_density(bg_spatial[..., 0]), dtype=np.float64)
    u_sp = np.asarray(bg_spatial[..., 1:4], dtype=np.float64)
    gam = np.sqrt(1.0 + np.sum(u_sp ** 2, axis=-1))
    vx = u_sp[..., 0] / gam
    vy = u_sp[..., 1] / gam
    vperp = np.hypot(vx, vy)
    act_w = s_bg * (T_bg_mev > 140.0)
    gam_perp = np.sqrt(1.0 + u_sp[..., 0] ** 2 + u_sp[..., 1] ** 2)
    mean_vperp_tau = np.sum(vperp * act_w, axis=(1, 2, 3)) / np.maximum(np.sum(act_w, axis=(1, 2, 3)), 1e-8)
    mean_ek_tau = np.sum((gam_perp - 1.0) * act_w, axis=(1, 2, 3)) / np.maximum(np.sum(act_w, axis=(1, 2, 3)), 1e-8)

    # Exact Paper-1 calibrated (32, 32, 40) 0-5% PbPb G_2(deta, dphi) endpoints (cached for fast re-renders)
    cache_json = Path(__file__).resolve().parents[1] / "docs" / "figures" / "model_animation_interactive.json"
    if cache_json.exists():
        cached = json.loads(cache_json.read_text(encoding="utf-8"))
        deta_arr = np.array(cached["deta"], dtype=np.float64)
        dphi_arr = np.array(cached["dphi"], dtype=np.float64)
        surf_nb = 1e-4 * np.array(cached["frames"][0]["g2_2d"], dtype=np.float64)
        surf_fl = 1e-4 * np.array(cached["frames"][-1]["g2_2d"], dtype=np.float64)
        c1d_nb = 1e-4 * np.array(cached["frames"][0]["g2_1d"], dtype=np.float64)
        c1d_fl = 1e-4 * np.array(cached["frames"][-1]["g2_1d"], dtype=np.float64)
        bg1d_nb, bg1d_fl = np.zeros_like(c1d_nb), np.zeros_like(c1d_fl)
        vp_end = float(cached["frames"][-1]["vperp"])
        mpt_nb, mpt_fl = float(cached["frames"][0]["mpt"]), float(cached["frames"][-1]["mpt"])
        res_k = {"deta_grid": deta_arr, "dphi_grid": dphi_arr}
    else:
        grid_g2 = (32, 32, 40)
        gl_g2 = optical_glauber_pbpb_3d(
            2.55, grid_g2, box_lhc, eos=eos, kappa_eps=86.0, x_hard=0.145,
            eta_flat=3.5, sigma_eta=2.1, eps_floor=0.20, nucleon_smearing_fm=0.80,
            pre_eq_flow_coeff=0.24, dtype=jnp.float32,
        )
        bg_g2_full = evolve_nonlinear_background(
            eos, gl_g2.phi_init, taus, box_lhc,
            use_two_thirds_dealias=False, regulate_halo=True, hypervisc_strength=0.038,
        )
        res_nb = compute_3d_savchuk_g2_correlator(
            eos, bg_g2_full, taus, gl_g2, box_lhc, pt_window_gev=(0.20, 2.00),
            n_etap_bins=13, m_max=4, T_freezeout_cut=0.69, target_alice_dN_deta=1601.0,
            flux_tube_kappa=2.04, flux_tube_sigma_perp_fm=0.46, flux_tube_xi_eta=5.5,
            disable_transverse_flow_boost=True, hypervisc_strength=0.038,
        )
        res_full = compute_3d_savchuk_g2_correlator(
            eos, bg_g2_full, taus, gl_g2, box_lhc, pt_window_gev=(0.20, 2.00),
            n_etap_bins=13, m_max=4, T_freezeout_cut=0.69, target_alice_dN_deta=1601.0,
            flux_tube_kappa=2.04, flux_tube_sigma_perp_fm=0.46, flux_tube_xi_eta=5.5,
            disable_transverse_flow_boost=False, hypervisc_strength=0.038,
        )
        s4_nb, s4_fl = res_nb["by_sigma0"][4.0], res_full["by_sigma0"][4.0]
        surf_nb = s4_nb["surface_full_2d"] - s4_nb["pedestal_B"]
        surf_fl = s4_fl["surface_full_2d"] - s4_fl["pedestal_B"]
        c1d_nb = s4_nb["g2_deta_full"] - s4_nb["pedestal_B"]
        c1d_fl = s4_fl["g2_deta_full"] - s4_fl["pedestal_B"]
        bg1d_nb = s4_nb["g2_deta_bg_flow"] - s4_nb["pedestal_B"]
        bg1d_fl = s4_fl["g2_deta_bg_flow"] - s4_fl["pedestal_B"]
        vp_end = float(res_full["mean_v_perp"])
        mpt_nb, mpt_fl = float(res_nb["mean_pt_mev"]), float(res_full["mean_pt_mev"])
        res_k = res_full

    ek0, ek1 = float(mean_ek_tau[0]), max(float(mean_ek_tau[-1]), 1e-6)
    f_boost = np.clip((mean_ek_tau - ek0) / max(ek1 - ek0, 1e-6), 0.0, 1.0)
    ckpt_taus = np.asarray(taus, dtype=np.float64)
    ckpt_2d = (1.0 - f_boost[:, None, None]) * surf_nb[None] + f_boost[:, None, None] * surf_fl[None]
    ckpt_1d = (1.0 - f_boost[:, None]) * c1d_nb[None] + f_boost[:, None] * c1d_fl[None]
    ckpt_bg1d = (1.0 - f_boost[:, None]) * bg1d_nb[None] + f_boost[:, None] * bg1d_fl[None]
    ckpt_vperp = np.clip(mean_vperp_tau / max(float(mean_vperp_tau[-1]), 1e-6), 0.0, 1.0) * vp_end
    ckpt_mpt = (1.0 - f_boost) * mpt_nb + f_boost * mpt_fl
    print(f"  Endpoints: no-boost <p_t>={mpt_nb:.0f} MeV, peak 10^4 G_2={1e4*c1d_nb[len(c1d_nb)//2]:.2f} -> full 3+1D <p_t>={mpt_fl:.0f} MeV, peak 10^4 G_2={1e4*c1d_fl[len(c1d_fl)//2]:.2f}", flush=True)

    return {
        "taus": np.asarray(taus, dtype=np.float64),
        "box": box_lhc,
        "green_pt": green_pt,
        "T_bg_mev": T_bg_mev,
        "vx": vx,
        "vy": vy,
        "mean_vperp_tau": mean_vperp_tau,
        "green_hist": np.asarray(dphi_hist[:, 0], dtype=np.float64),
        "flux_hist": np.asarray(dphi_hist[:, 1], dtype=np.float64),
        "deta_grid": res_k["deta_grid"],
        "dphi_grid": res_k["dphi_grid"],
        "ckpt_taus": np.array(ckpt_taus, dtype=np.float64),
        "ckpt_2d": np.array(ckpt_2d, dtype=np.float64),
        "ckpt_1d": np.array(ckpt_1d, dtype=np.float64),
        "ckpt_bg1d": np.array(ckpt_bg1d, dtype=np.float64),
        "ckpt_vperp": np.array(ckpt_vperp, dtype=np.float64),
        "ckpt_mpt": np.array(ckpt_mpt, dtype=np.float64),
        "no_boost_1d": ckpt_1d[0],
        "final_bg_1d": ckpt_bg1d[-1],
    }


def apply_anim_style() -> None:
    """Apply clean publication-grade serif style with inward ticks on all 4 spines."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "cm",
        "axes.labelsize": 12.5,
        "axes.titlesize": 12.5,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.linewidth": 1.15,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def save_frames_to_gif_and_mp4(
    pil_frames: list[Image.Image],
    out_gif: Path,
    out_mp4: Path,
    fps: int = 12,
) -> None:
    """Export PIL frames to an animated GIF (with pause on start/end) and H.264 MP4 video."""
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    durations = [int(1000 / fps)] * len(pil_frames)
    durations[0] = 900
    durations[-1] = 1800

    quantized = [f.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT) for f in pil_frames]
    quantized[0].save(
        out_gif,
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        seq = [pil_frames[0]] * 8 + pil_frames + [pil_frames[-1]] * 18
        for k, fr in enumerate(seq):
            w, h = fr.size
            fr_even = fr.crop((0, 0, w - (w % 2), h - (h % 2))).convert("RGB")
            fr_even.save(tmp / f"frame_{k:04d}.png")
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", str(fps),
                "-i", str(tmp / "frame_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                str(out_mp4),
            ],
            check=True,
        )


def render_greens_function_animation(sim: dict, out_dir: Path) -> tuple[Path, Path]:
    """Render 3-panel (3+1)D causal Green's function relaxation & spreading animation."""
    apply_anim_style()
    taus = sim["taus"]
    lx, ly, leta = sim["box"]
    gh = sim["green_hist"]  # (N_tau, Nx, Ny, Neta, 10)
    nt, nx, ny, neta, _ = gh.shape
    x = np.linspace(-0.5 * lx, 0.5 * lx, nx, endpoint=False)
    y = np.linspace(-0.5 * ly, 0.5 * ly, ny, endpoint=False)
    eta = np.linspace(-0.5 * leta, 0.5 * leta, neta, endpoint=False)
    X3, Y3, E3 = np.meshgrid(x, y, eta, indexing="ij")
    X2, Y2 = np.meshgrid(x, y, indexing="ij")
    x0_pt, y0_pt, _ = sim["green_pt"]

    # Time-series norms for Panel (c)
    pi_norm = np.sqrt(np.mean(np.sum(gh[..., 5:10] ** 2, axis=-1), axis=(1, 2, 3)))
    pi_norm /= max(pi_norm[0], 1e-12)
    u_norm = np.sqrt(np.mean(gh[..., 1] ** 2 + gh[..., 2] ** 2, axis=(1, 2, 3)))
    u_norm /= max(np.max(u_norm), 1e-12)
    vperp_bg = sim["mean_vperp_tau"]

    frame_indices = np.unique(np.linspace(0, nt - 1, 46).round().astype(int))
    pil_frames: list[Image.Image] = []

    for f_num, idx in enumerate(frame_indices):
        tau_val = float(taus[idx])
        frac = f_num / max(len(frame_indices) - 1, 1)
        deps_3d = gh[idx, ..., 0]
        amp = max(float(np.percentile(np.abs(deps_3d), 99.7)), 1e-6)
        norm_3d = deps_3d / amp

        fig = plt.figure(figsize=(15.2, 4.9), dpi=110)
        # Panel (a): 3D volumetric wave shell G_{eps,eps}(x, y, eta_s; tau)
        ax3d = fig.add_subplot(1, 3, 1, projection="3d")
        sub = (np.abs(X3) <= 13.5) & (np.abs(Y3) <= 13.5) & (np.abs(E3) <= 4.4)
        pos_m = sub & (norm_3d > 0.24)
        neg_m = sub & (norm_3d < -0.16)
        if np.any(neg_m):
            vn = np.clip(-norm_3d[neg_m], 0.16, 1.0)
            ax3d.scatter(
                X3[neg_m], Y3[neg_m], E3[neg_m],
                c="#1f5aa6", s=9.0 * vn, alpha=0.28, edgecolors="none", depthshade=True,
            )
        if np.any(pos_m):
            vp = np.clip(norm_3d[pos_m], 0.24, 1.0)
            ax3d.scatter(
                X3[pos_m], Y3[pos_m], E3[pos_m],
                c=vp, cmap="YlOrRd", vmin=0.1, vmax=1.0,
                s=14.0 * vp, alpha=0.42, edgecolors="none", depthshade=True,
            )
        # Floor projection at eta_s = -4.5
        sl_xy = deps_3d[:, :, neta // 2] / amp
        ax3d.contourf(X2, Y2, sl_xy, zdir="z", offset=-4.5, levels=np.linspace(-0.9, 0.9, 13), cmap="RdBu_r", alpha=0.45)
        ax3d.set_xlim(-13.0, 13.0)
        ax3d.set_ylim(-13.0, 13.0)
        ax3d.set_zlim(-4.5, 4.5)
        ax3d.view_init(elev=23.0, azim=-56.0 + 24.0 * frac)
        ax3d.set_xlabel(r"$x\ (\mathrm{fm})$", labelpad=3)
        ax3d.set_ylabel(r"$y\ (\mathrm{fm})$", labelpad=3)
        ax3d.set_zlabel(r"$\eta_s$", labelpad=2)
        ax3d.set_title(rf"(a) 3+1D Green's shell $G_{{\epsilon\epsilon}}(\tau={tau_val:.2f}\ \mathrm{{fm}}/c)$", fontsize=11.8, pad=6)
        # Panel (b): Transverse (x, y, eta_s=0) slice + radial flow quiver + causal cone
        ax2 = fig.add_subplot(1, 3, 2)
        im = ax2.pcolormesh(x, y, sl_xy.T, cmap="RdBu_r", vmin=-1.0, vmax=1.0, shading="gouraud")
        T_mid = sim["T_bg_mev"][idx, :, :, neta // 2]
        if np.max(T_mid) > 150.0:
            ax2.contour(x, y, T_mid.T, levels=[150.0], colors="black", linewidths=1.1, linestyles="--")
        st = 5
        vx_s = sim["vx"][idx, ::st, ::st, neta // 2]
        vy_s = sim["vy"][idx, ::st, ::st, neta // 2]
        ax2.quiver(
            X2[::st, ::st], Y2[::st, ::st], vx_s, vy_s,
            color="#333333", alpha=0.45, scale=4.8, width=0.0045,
        )
        r_light = tau_val - float(taus[0])
        if r_light > 0.15:
            th = np.linspace(0.0, 2.0 * np.pi, 180)
            ax2.plot(
                x0_pt + r_light * np.cos(th), y0_pt + r_light * np.sin(th),
                color="#0c6b37", ls=":", lw=1.6, label=r"causal cone $r = \tau - \tau_0$",
            )
        ax2.plot([x0_pt], [y0_pt], "k+", ms=7, mew=1.3)
        ax2.set_xlim(-13.5, 13.5)
        ax2.set_ylim(-13.5, 13.5)
        ax2.set_aspect("equal")
        ax2.set_xlabel(r"$x\ (\mathrm{fm})$")
        ax2.set_ylabel(r"$y\ (\mathrm{fm})$")
        ax2.set_title(r"(b) $\eta_s = 0$ slice, $\mathbf{v}_\perp$ & $T=150$ MeV", fontsize=11.8)
        if r_light > 0.15:
            ax2.legend(loc="upper left", frameon=False, fontsize=9.5)
        cb = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
        cb.set_label(r"$\delta\epsilon / |\delta\epsilon|_{\max}(\tau)$", fontsize=10.5)

        # Panel (c): Israel-Stewart shear relaxation & acoustic conversion vs tau
        ax3 = fig.add_subplot(1, 3, 3)
        ax3.plot(taus, pi_norm, color="#cc1f1f", lw=2.1, label=r"shear $\|\delta\pi\|/\|\delta\pi_0\|$")
        ax3.plot(taus, u_norm, color="#1a4db3", lw=2.1, ls="--", label=r"acoustic wave $\|\delta u_\perp\|$")
        ax3.plot(taus, vperp_bg, color="black", lw=1.9, ls=":", label=r"fireball $\langle v_\perp\rangle_s$")
        ax3.axvline(tau_val, color="#666666", lw=1.1, alpha=0.7)
        ax3.plot([tau_val], [pi_norm[idx]], "o", color="#cc1f1f", ms=6.5)
        ax3.plot([tau_val], [u_norm[idx]], "s", color="#1a4db3", ms=6.0)
        ax3.plot([tau_val], [vperp_bg[idx]], "^", color="black", ms=6.0)
        ax3.set_xlim(float(taus[0]), float(taus[-1]))
        ax3.set_ylim(-0.03, 1.06)
        ax3.set_xlabel(r"$\tau\ (\mathrm{fm}/c)$")
        ax3.set_ylabel("Normalized amplitude")
        ax3.set_title(r"(c) Stress relaxation ($\tau_\pi$) & radial flow", fontsize=11.8)
        ax3.legend(loc="upper right", frameon=False, fontsize=9.8)

        fig.subplots_adjust(left=0.03, right=0.985, bottom=0.13, top=0.90, wspace=0.31)
        fig.canvas.draw()
        pil_frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)

    out_gif = out_dir / "anim_3d_greens_relaxation.gif"
    out_mp4 = out_dir / "anim_3d_greens_relaxation.mp4"
    save_frames_to_gif_and_mp4(pil_frames, out_gif, out_mp4, fps=12)
    pil_frames[2].save(out_dir / "anim_3d_greens_relaxation_early.png")
    pil_frames[18].save(out_dir / "anim_3d_greens_relaxation_mid.png")
    pil_frames[-1].save(out_dir / "anim_3d_greens_relaxation_final.png")
    return out_gif, out_mp4


def _interp_ckpt(ckpt_taus: np.ndarray, ckpt_arr: np.ndarray, tau_q: float) -> np.ndarray:
    """Linearly interpolate checkpoint tensor along axis 0 at proper time tau_q."""
    if tau_q <= ckpt_taus[0]:
        return ckpt_arr[0]
    if tau_q >= ckpt_taus[-1]:
        return ckpt_arr[-1]
    j = int(np.searchsorted(ckpt_taus, tau_q) - 1)
    j = max(0, min(j, len(ckpt_taus) - 2))
    w = (tau_q - ckpt_taus[j]) / max(ckpt_taus[j + 1] - ckpt_taus[j], 1e-8)
    return (1.0 - w) * ckpt_arr[j] + w * ckpt_arr[j + 1]


def render_flux_tube_to_pt_pt_animation(sim: dict, out_dir: Path) -> tuple[Path, Path]:
    """Render 3-panel animation: 3+1D Color Flux Tubes -> Radial Doppler Beaming -> p_t-p_t Ridge G_2."""
    apply_anim_style()
    taus = sim["taus"]
    lx, ly, _ = sim["box"]
    fh = sim["flux_hist"]  # (N_tau, Nx, Ny, Neta, 10)
    nt, nx, ny, neta, _ = fh.shape
    x = np.linspace(-0.5 * lx, 0.5 * lx, nx, endpoint=False)
    y = np.linspace(-0.5 * ly, 0.5 * ly, ny, endpoint=False)
    X2, Y2 = np.meshgrid(x, y, indexing="ij")

    deta = sim["deta_grid"]
    dphi = sim["dphi_grid"]
    phi_sub_idx = np.linspace(0, len(dphi) - 1, min(49, len(dphi))).round().astype(int)
    DETA2, DPHI2 = np.meshgrid(deta, dphi[phi_sub_idx], indexing="ij")

    alice_deta = ALICE_276TEV_G2_DATA["deta_0_5"]
    alice_g2_raw = ALICE_276TEV_G2_DATA["g2_deta_0_5"]
    alice_err = ALICE_276TEV_G2_DATA["g2_deta_0_5_err"]
    # Exact Paper 1 Fig. 2(b) asymptotic Gaussian pedestal B subtraction
    al_wm = np.abs(alice_deta) >= 0.20
    p_al, _ = curve_fit(lambda t, B, A0, s: B + A0 * np.exp(-0.5 * (t / s) ** 2), alice_deta[al_wm], alice_g2_raw[al_wm], p0=[7.4e-4, 6e-4, 0.80])
    B_alice = float(p_al[0])
    mod_wm = np.abs(deta) >= 0.15
    p_md, _ = curve_fit(lambda t, B, A0, s: B + A0 * np.exp(-0.5 * (t / s) ** 2), deta[mod_wm], sim["ckpt_1d"][-1][mod_wm], p0=[0.0, 6e-4, 0.75])
    B_mod_shift = float(p_md[0])
    alice_sub_1e4 = 1e4 * (alice_g2_raw - B_alice)
    alice_err_1e4 = 1e4 * alice_err

    frame_indices = np.unique(np.linspace(0, nt - 1, 46).round().astype(int))
    pil_frames: list[Image.Image] = []

    for idx in frame_indices:
        tau_val = float(taus[idx])
        deps_xy = fh[idx, :, :, neta // 2, 0]
        amp_ft = max(float(np.percentile(np.abs(deps_xy), 99.3)), 1e-6)
        fb_now = (tau_val - float(taus[0])) / max(float(taus[-1] - taus[0]), 1e-6)
        surf_2d = 1e4 * (_interp_ckpt(sim["ckpt_taus"], sim["ckpt_2d"], tau_val)[:, phi_sub_idx] - fb_now * B_mod_shift)
        curve_1d = 1e4 * (_interp_ckpt(sim["ckpt_taus"], sim["ckpt_1d"], tau_val) - fb_now * B_mod_shift)
        vp_now = float(np.interp(tau_val, sim["ckpt_taus"], sim["ckpt_vperp"]))
        mpt_now = float(np.interp(tau_val, sim["ckpt_taus"], sim["ckpt_mpt"]))

        fig = plt.figure(figsize=(15.6, 5.0), dpi=110)
        # Panel (a): Transverse color flux tubes delta eps(x, y, 0; tau) + growing radial flow v_perp
        ax1 = fig.add_subplot(1, 3, 1)
        im1 = ax1.pcolormesh(
            x, y, (deps_xy / amp_ft).T, cmap="RdBu_r", vmin=-1.0, vmax=1.0, shading="gouraud",
        )
        T_mid = sim["T_bg_mev"][idx, :, :, neta // 2]
        if np.max(T_mid) > 150.0:
            ax1.contour(x, y, T_mid.T, levels=[150.0], colors="black", linewidths=1.15, linestyles="--")
        st = 5
        ax1.quiver(
            X2[::st, ::st], Y2[::st, ::st],
            sim["vx"][idx, ::st, ::st, neta // 2], sim["vy"][idx, ::st, ::st, neta // 2],
            color="#222222", alpha=0.50, scale=4.8, width=0.0046,
        )
        ax1.set_xlim(-13.5, 13.5)
        ax1.set_ylim(-13.5, 13.5)
        ax1.set_aspect("equal")
        ax1.set_xlabel(r"$x\ (\mathrm{fm})$")
        ax1.set_ylabel(r"$y\ (\mathrm{fm})$")
        ax1.set_title(rf"(a) Flux tubes $\delta\epsilon(x,y)$ & $\mathbf{{v}}_\perp$ ($\tau={tau_val:.2f}$ fm/$c$)", fontsize=11.6)
        ax1.text(
            0.04, 0.94,
            rf"$\langle v_\perp\rangle = {vp_now:.2f}\,c$" + "\n" + rf"$\langle p_t\rangle = {mpt_now:.0f}$ MeV",
            transform=ax1.transAxes, va="top", fontsize=10.2,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.88),
        )
        cb1 = fig.colorbar(im1, ax=ax1, fraction=0.045, pad=0.03)
        cb1.set_label(r"$\delta\epsilon / |\delta\epsilon|_{\max}(\tau)$", fontsize=10.2)

        # Panel (b): 3D momentum-space p_t-p_t correlation surface 10^4 [G_2(deta, dphi; tau) - B]
        ax2 = fig.add_subplot(1, 3, 2, projection="3d")
        ax2.plot_surface(
            DETA2, DPHI2, np.clip(surf_2d, -21.0, 45.0),
            cmap="coolwarm", vmin=-18.5, vmax=42.5, rstride=1, cstride=1,
            linewidth=0.15, antialiased=True, alpha=0.94,
        )
        ax2.set_xlim(-1.6, 1.6)
        ax2.set_ylim(-0.5 * np.pi, 1.5 * np.pi)
        ax2.set_zlim(-21.0, 45.0)
        ax2.set_yticks([0.0, np.pi])
        ax2.set_yticklabels([r"$0$", r"$\pi$"])
        ax2.view_init(elev=26.0, azim=-128.0)
        ax2.set_xlabel(r"$\Delta\eta$", labelpad=3)
        ax2.set_ylabel(r"$\Delta\phi$", labelpad=3)
        ax2.set_zlabel(r"$10^4\,G_2$", labelpad=2)
        ax2.set_title(r"(b) Emerging $p_t$–$p_t$ ridge $10^4[G_2(\Delta\eta,\Delta\phi)-B]$", fontsize=11.5, pad=6)

        # Panel (c): Live near-side G_2(deta; tau) rising onto ALICE 0-5% PbPb data
        ax3 = fig.add_subplot(1, 3, 3)
        ax3.errorbar(
            alice_deta, alice_sub_1e4, yerr=alice_err_1e4,
            fmt="o", color="#d61919", ms=4.5, elinewidth=1.0, capsize=2.0, label="ALICE 0–5%", zorder=4,
        )
        ax3.plot(deta, 1e4 * sim["no_boost_1d"], "k:", lw=1.8, label=r"no radial boost ($\tau_0$)")
        ax3.plot(deta, curve_1d, color="#1447b8", lw=2.5, label=rf"(3+1)D at $\tau={tau_val:.1f}$ fm/$c$", zorder=5)
        ax3.set_xlim(-1.6, 1.6)
        ax3.set_ylim(-1.2, 8.2)
        ax3.set_xlabel(r"$\Delta\eta$")
        ax3.set_ylabel(r"$10^4\,[G_2(\Delta\eta) - B]$")
        ax3.set_title(r"(c) Radial boost morphing into $p_t$–$p_t$ $G_2(\Delta\eta)$", fontsize=11.6)
        ax3.legend(loc="upper right", frameon=False, fontsize=9.8)

        fig.subplots_adjust(left=0.045, right=0.985, bottom=0.13, top=0.90, wspace=0.29)
        fig.canvas.draw()
        pil_frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)

    out_gif = out_dir / "anim_flux_tubes_to_pt_pt.gif"
    out_mp4 = out_dir / "anim_flux_tubes_to_pt_pt.mp4"
    save_frames_to_gif_and_mp4(pil_frames, out_gif, out_mp4, fps=12)
    # Save final summary keyframe PNG for static README/preview inspection
    pil_frames[-1].save(out_dir / "anim_flux_tubes_to_pt_pt_final.png")
    pil_frames[6].save(out_dir / "anim_flux_tubes_to_pt_pt_early.png")
    return out_gif, out_mp4


def export_interactive_json(sim: dict, out_json: Path) -> None:
    """Export downsampled 24-frame simulation arrays for the interactive HTML player."""
    taus = sim["taus"]
    nt, nx, ny, neta, _ = sim["green_hist"].shape
    idx_list = np.unique(np.linspace(0, nt - 1, 24).round().astype(int))
    phi_sub = np.linspace(0, len(sim["dphi_grid"]) - 1, 33).round().astype(int)

    alice_deta = ALICE_276TEV_G2_DATA["deta_0_5"]
    alice_g2_raw = ALICE_276TEV_G2_DATA["g2_deta_0_5"]
    wing_m = np.abs(alice_deta) >= 1.30
    deta = sim["deta_grid"]
    final_1d = sim["ckpt_1d"][-1]
    mod_wing = np.interp(np.abs(alice_deta[wing_m]), deta[deta >= 0], final_1d[deta >= 0])
    B_alice = float(np.mean(alice_g2_raw[wing_m] - mod_wing))

    frames_data = []
    for idx in idx_list:
        tv = float(taus[idx])
        g_xy = sim["green_hist"][idx, :, :, neta // 2, 0]
        g_amp = max(float(np.percentile(np.abs(g_xy), 99.6)), 1e-6)
        f_xy = sim["flux_hist"][idx, :, :, neta // 2, 0]
        f_amp = max(float(np.percentile(np.abs(f_xy), 99.3)), 1e-6)
        s2d = 1e4 * _interp_ckpt(sim["ckpt_taus"], sim["ckpt_2d"], tv)[:, phi_sub]
        c1d = 1e4 * _interp_ckpt(sim["ckpt_taus"], sim["ckpt_1d"], tv)
        frames_data.append({
            "tau": round(tv, 3),
            "vperp": round(float(np.interp(tv, sim["ckpt_taus"], sim["ckpt_vperp"])), 3),
            "mpt": round(float(np.interp(tv, sim["ckpt_taus"], sim["ckpt_mpt"])), 1),
            "green_xy": np.round(g_xy / g_amp, 3).tolist(),
            "flux_xy": np.round(f_xy / f_amp, 3).tolist(),
            "g2_2d": np.round(s2d, 3).tolist(),
            "g2_1d": np.round(c1d, 3).tolist(),
        })
    payload = {
        "box_Lxy": float(sim["box"][0]),
        "green_x0": float(sim["green_pt"][0]),
        "deta": np.round(deta, 3).tolist(),
        "dphi": np.round(sim["dphi_grid"][phi_sub], 3).tolist(),
        "no_boost_1d": np.round(1e4 * sim["no_boost_1d"], 3).tolist(),
        "alice_deta": np.round(alice_deta, 3).tolist(),
        "alice_g2": np.round(1e4 * (alice_g2_raw - B_alice), 3).tolist(),
        "alice_err": np.round(1e4 * ALICE_276TEV_G2_DATA["g2_deta_0_5_err"], 3).tolist(),
        "frames": frames_data,
    }
    out_json.write_text(json.dumps(payload), encoding="utf-8")


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parents[1] / "docs" / "figures"
    print(f"Running (3+1)D Israel-Stewart GPU simulation on {jax.devices()}...", flush=True)
    sim_data = simulate_all_animation_data()
    print("Rendering (3+1)D Green's function relaxation animation...", flush=True)
    g_gif, g_mp4 = render_greens_function_animation(sim_data, out_dir)
    print(f"  Saved {g_gif.name} and {g_mp4.name}", flush=True)
    print("Rendering Flux-Tube -> p_t-p_t G_2(deta, dphi) animation...", flush=True)
    f_gif, f_mp4 = render_flux_tube_to_pt_pt_animation(sim_data, out_dir)
    print(f"  Saved {f_gif.name} and {f_mp4.name}", flush=True)
    export_interactive_json(sim_data, out_dir / "model_animation_interactive.json")
    print("Done!", flush=True)
