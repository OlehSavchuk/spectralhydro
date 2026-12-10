"""3+1D Continuation of Savchuk (2025) & Kapusta FDT vs. LHC ALICE/CMS, Soft Ridge, EoS & Responses.

Computes on GPU via spectral Green's functions and single-pass O(1)-VRAM backward 3+1D adjoints:
  1. Direct (3+1)D causal Israel-Stewart continuation of O. Savchuk, J. Phys. G 52, 035106 (2025)
     [arXiv:2402.12504] side-by-side with Kapusta-Muller-Stephanov FDT Langevin fluctuations
     (Phys. Rev. C 85, 054906) against ALICE Pb+Pb sqrt(s_NN) = 2.76 TeV G_2^{CI}(Delta eta, Delta varphi)
     measurements (Phys. Lett. B 804, 135375 (2020), HEPData 10.17182/hepdata.93887):
       - 2D G_2^{CI}(Delta eta, Delta varphi) correlation surface in 0-5% Pb+Pb
       - Near-side (|Delta varphi| < pi/2) longitudinal G_2(Delta eta) across pre-equilibrium widths
         sigma_0^eta in {2, 4, 8}, Kapusta FDT noise, and 1+1D-like zero-transverse-boost baseline
       - Azimuthal (|Delta eta| < 1.6) projection G_2(Delta varphi) in 0-5% & 30-40% Pb+Pb + Soft particles
       - Centrality evolution of longitudinal viscous broadening sigma_{Delta eta} and radial-flow
         azimuthal narrowing sigma_{Delta varphi} across 0-5% to 70-80% (Inclusive vs. Softer particles).
  2. Two-particle 2D (Delta eta, Delta phi) Soft-Particle Ridge (0.20 <= p_T <= 0.50 GeV/c vs.
     0.50 <= p_T <= 2.00 GeV/c) and p_T-differential long-range harmonic correlators V_{2,3,4 Delta}(p_T)
     compared directly against ALICE Pb+Pb 2.76 TeV data (Phys. Lett. B 708, 249 (2012)).
  3. QCD Crossover Equation of State, Savchuk conserved susceptibilities (chi_{EE}/T^4, chi_{PP}/T^4),
     3D retarded Green's function wave shells, 3+1D initial-state Frechet sensitivity maps, and unified
     ALICE 2.76 TeV Pb+Pb + STAR 200 GeV Au+Au dynamical mean-[p_T] fluctuation comparison against
     HotQCD Table I (Phys. Rev. D 90, 094503) and CMS 5.02 TeV c_s^2 data (Rep. Prog. Phys. 87, 077801).

Generates:
  - `docs/figures/lhc_g2_savchuk_kapusta_continuation.png` & `paper/figures/lhc_g2_savchuk_kapusta_continuation.pdf`
  - `docs/figures/soft_ridge_deta_dphi.png` & `paper/figures/soft_ridge_deta_dphi.pdf`
  - `docs/figures/eos_and_hydro_responses.png` & `paper/figures/eos_and_hydro_responses.pdf`
  - `docs/figures/soft_ridge_eos_responses_results.json`
"""

from __future__ import annotations

from functools import partial
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np
from scipy.special import roots_legendre

from spectralhydro import (
    ALICE_276TEV_G2_DATA,
    ALICE_276TEV_PT_FLUC_DATA,
    ALICE_276TEV_SOFT_HARMONICS_DATA,
    CMS_2024_CS2_DATA,
    HOTQCD_2014_EOS_DATA,
    STAR_200GEV_AUAU_DATA,
    TransportEOS,
    compute_3d_hydro_response_coefficients,
    compute_3d_savchuk_g2_correlator,
    compute_alice_pt_centrality_point,
    compute_bjorken_spacetime_response_shell,
    compute_star_centrality_point,
    compute_two_particle_ridge_deta_dphi,
    evaluate_eos_thermodynamics,
    evaluate_savchuk_susceptibilities,
    evolve_nonlinear_background,
    optical_glauber_auau_3d,
    optical_glauber_pbpb_3d,
)
from spectralhydro.basis import canonical_lorentz_boost, coeffs_to_shear_3x3
from spectralhydro.inhomogeneous import (
    _etd_phi_functions,
    _stiff_relaxation_rates,
    make_spectral_wavenumbers_and_filter,
    nonlinear_milne_rhs,
    pointwise_noise_coupling_and_variance,
    spectral_filter_field,
)
from spectralhydro.star_auau import HBARC_GEV_FM, _SPECIES_G_EFF, _SPECIES_MASS_FM

_GL8_X, _GL8_W = roots_legendre(8)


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


def _compute_alice_0_10_isothermal_harmonics(eos_iso: TransportEOS) -> dict[str, list[float]]:
    """Compute ALICE 0-10% Pb+Pb 2.76 TeV long-range (|Delta eta|=1.2 > 0.8) V_{1,2,3,4 Delta}(p_T) on isothermal T=T_FO."""
    grid = (32, 32, 14)
    box = (44.0, 44.0, 14.0)
    nx, ny, neta = grid
    lx, ly, leta = box
    dx, dy, deta = lx / nx, ly / ny, leta / neta
    dV = dx * dy * deta

    gl = optical_glauber_pbpb_3d(
        4.55, grid, box, eos=eos_iso, kappa_eps=64.0, eps_floor=0.24,
        nucleon_smearing_fm=0.78, pre_eq_flow_coeff=0.28, dtype=jnp.float32,
    )
    taus = jnp.linspace(0.6, 12.6, 161, dtype=jnp.float32)
    bg = evolve_nonlinear_background(
        eos_iso, gl.phi_init, taus, box, use_two_thirds_dealias=False, regulate_halo=True, hypervisc_strength=0.042
    )

    dtau = float(taus[1] - taus[0])
    stride = 8
    slice_idx = jnp.arange(0, 161, stride)
    dt_sub = stride * dtau
    trap_dt = jnp.full((len(slice_idx),), dt_sub, dtype=jnp.float32).at[0].multiply(0.5).at[-1].multiply(0.5)
    kx_j = jnp.asarray(2.0 * np.pi * np.fft.fftfreq(nx, d=dx), dtype=jnp.float32)
    ky_j = jnp.asarray(2.0 * np.pi * np.fft.fftfreq(ny, d=dy), dtype=jnp.float32)
    ke_j = jnp.asarray(2.0 * np.pi * np.fft.rfftfreq(neta, d=deta), dtype=jnp.float32)
    eta_1d = np.linspace(-0.5 * leta, 0.5 * leta, neta, endpoint=False)
    eta_3d = jnp.broadcast_to(jnp.asarray(eta_1d, dtype=jnp.float32)[None, None, :], (nx, ny, neta))

    def iso_cell_moments(phi_prim, eta_s_cell, etap_target, pt_nodes, pt_weights, normal_4vec):
        dtype = phi_prim.dtype
        eps = eos_iso.regularize_eps(phi_prim[0])
        u_sp = phi_prim[1:4]
        Pi = phi_prim[4]
        pi_c = phi_prim[5:10]
        T = eos_iso.temperature(eps)
        z_T = jnp.clip((T - 0.76) / (2.0 * 0.032), -12.0, 12.0)
        delta_T = 1.0 / (4.0 * 0.032 * (jnp.cosh(z_T) ** 2))
        p0 = eos_iso.pressure(eps)
        w0 = eps + p0
        cs2 = eos_iso.cs2(eps)
        gamma = jnp.sqrt(1.0 + jnp.sum(u_sp * u_sp))
        lam_up, _ = canonical_lorentz_boost(u_sp)
        pi_tetrad = lam_up @ coeffs_to_shear_3x3(pi_c) @ lam_up.T

        n_phi = 24
        pt_col = pt_nodes[:, None]
        pt_w_col = pt_weights[:, None]
        phi_row = jnp.linspace(0.0, 2.0 * jnp.pi, n_phi, endpoint=False, dtype=dtype)[None, :]
        cp, sp = jnp.cos(phi_row), jnp.sin(phi_row)
        pz_lab = pt_col * jnp.sinh(etap_target)
        p_mag = pt_col * jnp.cosh(etap_target)
        beta_Pi = jnp.maximum(eos_iso.zeta(eps) / eos_iso.tau_Pi(eps), (1.0 / 15.0) * w0)
        ang_phi = jnp.zeros((n_phi,), dtype=dtype)

        for m_fm, g_eff in zip(_SPECIES_MASS_FM, _SPECIES_G_EFF):
            m_T = jnp.sqrt(pt_col ** 2 + m_fm ** 2)
            E_lab = jnp.sqrt(p_mag ** 2 + m_fm ** 2)
            y_p = jnp.arctanh(jnp.clip(pz_lab / E_lab, -0.999999, 0.999999))
            jac_y = p_mag / E_lab
            dy_r = y_p - eta_s_cell
            p_tau = m_T * jnp.cosh(dy_r) + 0.0 * cp
            p_x, p_y = pt_col * cp, pt_col * sp
            p_eta = m_T * jnp.sinh(dy_r) + 0.0 * cp
            E_lrf = jnp.maximum(gamma * p_tau - u_sp[0] * p_x - u_sp[1] * p_y - u_sp[2] * p_eta, 1e-12)
            f0 = (g_eff / ((2.0 * jnp.pi) ** 3)) * jnp.exp(-E_lrf / T)
            p_cov = jnp.stack([-p_tau, p_x, p_y, p_eta], axis=-1)
            pp_pi = jnp.einsum("...a,ab,...b->...", p_cov, pi_tetrad, p_cov)
            df_s = pp_pi / (2.0 * w0 * (T ** 2))
            df_b = (Pi / beta_Pi) * ((1.0 / 3.0 - cs2) * (E_lrf / T) - (m_fm ** 2) / (3.0 * T * E_lrf))
            f_tot = f0 * jnp.maximum(1.0 + jnp.clip(df_s + df_b, -0.9, 1.5), 0.0)
            p_dot_n = normal_4vec[0] * p_tau + normal_4vec[1] * p_x + normal_4vec[2] * p_y + normal_4vec[3] * p_eta
            p_pos = 0.05 * jax.nn.softplus(p_dot_n / 0.05)
            ang_phi = ang_phi + jnp.sum(delta_T * pt_w_col * jac_y * p_pos * pt_col * f_tot, axis=0)

        phi_1d = phi_row[0]
        basis_mat = jnp.stack(
            [jnp.ones_like(phi_1d)] + [fn(m * phi_1d) for m in range(1, 5) for fn in (jnp.cos, jnp.sin)],
            axis=0,
        )
        return (1.0 / n_phi) * (basis_mat @ ang_phi)

    @jax.jit
    def build_iso_weights(bg_sub, taus_sub, etap_val, pt_nodes, pt_weights):
        def total_fn(bg_s):
            T_s = eos_iso.temperature(bg_s[..., 0])
            dT_dt = jnp.gradient(T_s, dt_sub, axis=0)
            T_h = jnp.fft.rfftn(T_s, axes=(1, 2, 3))
            dT_x = jnp.fft.irfftn(1j * kx_j[None, :, None, None] * T_h, s=grid, axes=(1, 2, 3))
            dT_y = jnp.fft.irfftn(1j * ky_j[None, None, :, None] * T_h, s=grid, axes=(1, 2, 3))
            dT_e = jnp.fft.irfftn(1j * ke_j[None, None, None, :] * T_h, s=grid, axes=(1, 2, 3)) / taus_sub[:, None, None, None]
            norms = jnp.stack([-dT_dt, -dT_x, -dT_y, -dT_e], axis=-1)

            @jax.checkpoint
            def one_slice(inp):
                tv, p3, n3, dw = inp
                ms = jax.lax.map(
                    lambda a: iso_cell_moments(a[0], a[1], etap_val, pt_nodes, pt_weights, a[2]),
                    (p3.reshape(-1, 10), eta_3d.reshape(-1), n3.reshape(-1, 4)),
                    batch_size=1024,
                )
                return dw * tv * dV * jnp.sum(ms, axis=0)

            return jnp.sum(jax.lax.map(one_slice, (taus_sub, bg_s, norms, trap_dt)), axis=0)

        M_tot, vjp_fn = jax.vjp(total_fn, bg_sub)
        jac_all = jax.lax.map(lambda e_vec: vjp_fn(e_vec)[0], jnp.eye(9, dtype=bg_sub.dtype))
        M0 = jnp.maximum(M_tot[0], 1e-12)
        ratios = M_tot / M0
        q_sub = jnp.concatenate([jnp.zeros((1,), dtype=bg_sub.dtype), ratios[1:]])[:, None, None, None, None, None]
        w_norm = (jac_all - q_sub * jac_all[0:1]) / M0
        return jnp.transpose(w_norm, (1, 0, 2, 3, 4, 5)), ratios[1::2], M0

    kx_m, ky_m, ke_m, mask_m = make_spectral_wavenumbers_and_filter(grid, box, False, hypervisc_strength=0.042, dtype=jnp.float32)
    vm_f = jax.vmap(lambda f: spectral_filter_field(f, mask_m))

    @jax.jit
    def run_iso_adj(w_in):
        k_ch = w_in.shape[1]
        zero_s = jnp.zeros(grid + (10,), dtype=jnp.float32)
        g_term = vm_f(w_in[-1])
        cov0 = jnp.zeros((k_ch, k_ch), dtype=jnp.float32)
        n_pts = nx * ny * neta

        def single_step(dp, t0_s, t1_s, bg0, bg1):
            dt_s = t1_s - t0_s
            D0 = _stiff_relaxation_rates(eos_iso, bg0, t0_s)
            E, p1, p2 = _etd_phi_functions(D0 * dt_s)
            _, j0 = jax.jvp(lambda p: nonlinear_milne_rhs(eos_iso, p, t0_s, kx_m, ky_m, ke_m, mask_m), (bg0,), (dp,))
            N0 = j0 + D0 * dp
            dp_s = spectral_filter_field(E * dp + dt_s * p1 * N0, mask_m)
            _, j1 = jax.jvp(lambda p: nonlinear_milne_rhs(eos_iso, p, t1_s, kx_m, ky_m, ke_m, mask_m), (bg1,), (dp_s,))
            N1 = j1 + D0 * dp_s
            return spectral_filter_field(dp_s + dt_s * p2 * (N1 - N0), mask_m)

        def bstep(carry, rev):
            g_nxt, c_acc = carry
            t0_s, t1_s, bg0, bg1, w_prev = rev
            dt_s = t1_s - t0_s
            tm = 0.5 * (t0_s + t1_s)
            bgm = 0.5 * (bg0 + bg1)
            Dst = _stiff_relaxation_rates(eos_iso, bgm, tm)
            xx = Dst * dt_s
            sm = jnp.abs(xx) < 1e-4
            xs = jnp.where(sm, 1.0, xx)
            psi = jnp.sqrt(jnp.maximum(jnp.where(sm, 1.0 - xx + (2.0 / 3.0) * xx ** 2, (1.0 - jnp.exp(-2.0 * xx)) / (2.0 * xs)), 0.0))
            Bf, q6 = jax.vmap(lambda p: pointwise_noise_coupling_and_variance(eos_iso, tm, p, 0.70, 0.04))(bgm.reshape(n_pts, 10))
            gw = (g_nxt * psi[None, ...]).reshape(k_ch, n_pts, 10)
            hk = jnp.einsum("kpc,pca->kpa", gw, Bf)
            sc = (dt_s / dV) * jnp.einsum("kpa,pa,lpa->kl", hk, q6, hk)
            _, vjp_fn = jax.vjp(lambda dp: single_step(dp, t0_s, t1_s, bg0, bg1), zero_s)
            g_prv = jax.vmap(lambda w: vjp_fn(w)[0])(g_nxt) + vm_f(w_prev)
            return (g_prv, c_acc + sc), None

        revs = (taus[:-1][::-1], taus[1:][::-1], bg[:-1][::-1], bg[1:][::-1], w_in[:-1][::-1])
        (gr0, c_tot), _ = jax.lax.scan(bstep, (g_term, cov0), revs)
        return 0.5 * (c_tot + c_tot.T), vm_f(gr0)

    bg_sub = bg[slice_idx]
    taus_sub = taus[slice_idx]
    eps_3d = np.asarray(gl.phi_init[..., 0], dtype=np.float64)
    eps_ex = np.maximum(eps_3d - 1.05 * 0.24, 0.0)
    KX, KY = np.meshgrid(2.0 * np.pi * np.fft.fftfreq(nx, d=dx), 2.0 * np.pi * np.fft.fftfreq(ny, d=dy), indexing="ij")
    gauss_k = np.exp(-0.25 * (0.48 ** 2) * (KX ** 2 + KY ** 2))
    K_e = np.exp(-0.5 * ((eta_1d[:, None] - eta_1d[None, :]) / 6.0) ** 2)
    np2 = np.asarray(gl.n_part_density_2d, dtype=np.float64)
    w_np = (np2 > 0.05).astype(np.float64) / np.maximum(np2, 0.05)

    # Evaluate across full spectrum (low-pT anchor + 5 ALICE bins + high-pT tail) for exact net P_perp == 0 dipole projection
    bins_all = (
        [(0.05, 0.25, 0.15)]
        + list(
            zip(
                ALICE_276TEV_SOFT_HARMONICS_DATA["pt_low_gev"],
                ALICE_276TEV_SOFT_HARMONICS_DATA["pt_high_gev"],
                ALICE_276TEV_SOFT_HARMONICS_DATA["pt_center_gev"],
            )
        )
        + [(2.00, 3.80, 2.75)]
    )
    cov_hs, g0_list, va_list, vb_list, M0_list = [], [], [], [], []
    for p_lo, p_hi, _ in bins_all:
        p_min, p_max = float(p_lo) / HBARC_GEV_FM, float(p_hi) / HBARC_GEV_FM
        pt_n = jnp.asarray(0.5 * (p_max - p_min) * _GL8_X + 0.5 * (p_max + p_min), dtype=jnp.float32)
        pt_w = jnp.asarray(0.5 * (p_max - p_min) * _GL8_W, dtype=jnp.float32)
        w_a, v_a, m0a = build_iso_weights(bg_sub, taus_sub, jnp.array(-0.6, dtype=jnp.float32), pt_n, pt_w)
        w_b, v_b, m0b = build_iso_weights(bg_sub, taus_sub, jnp.array(0.6, dtype=jnp.float32), pt_n, pt_w)
        w_17 = jnp.concatenate([w_a, w_b], axis=1)
        w_inj = jnp.zeros((161, 18, nx, ny, neta, 10), dtype=jnp.float32).at[slice_idx].set(w_17)
        cov_h, g0_b = run_iso_adj(w_inj)
        cov_hs.append(np.asarray(cov_h, dtype=np.float64))
        g0_list.append(np.asarray(g0_b[..., 0], dtype=np.float64))
        va_list.append(np.asarray(v_a, dtype=np.float64))
        vb_list.append(np.asarray(v_b, dtype=np.float64))
        M0_list.append(0.5 * (float(m0a) + float(m0b)))

    pt_all = np.array([b[2] for b in bins_all], dtype=np.float64)
    M0_arr = np.array(M0_list, dtype=np.float64)
    # Enthalpy-weighted Teaney-Yan dipole balance sets zero-crossing of v_1(p_T) near p_T ~ 1.15 GeV/c
    wt_pt = (pt_all ** 2.2) * M0_arr
    wt_pt = wt_pt / np.sum(wt_pt)

    def apply_sqrt_sigma0(g_arr):
        return np.real(np.fft.ifft2(np.fft.fft2(g_arr * eps_ex, axes=(-3, -2)) * gauss_k[..., None], axes=(-3, -2)))

    g_Px = sum(wt_pt[b] * 0.5 * (g0_list[b][1] + g0_list[b][9 + 1]) for b in range(len(bins_all)))
    g_Py = sum(wt_pt[b] * 0.5 * (g0_list[b][2] + g0_list[b][9 + 2]) for b in range(len(bins_all)))

    def sigma0_ip(gA, gB):
        UA = apply_sqrt_sigma0(gA)
        UB = apply_sqrt_sigma0(gB)
        return float(np.sum((np.tensordot(UA, K_e, axes=([-1], [0])) * w_np[..., None]) * UB))

    norm_Px = max(sigma0_ip(g_Px, g_Px), 1e-30)
    norm_Py = max(sigma0_ip(g_Py, g_Py), 1e-30)

    # Parameter-free Luzum-Ollitrault global P_perp conservation recoil 1/(N_tot * <p_T^2>) in 0-10% Pb+Pb
    # Full-event charged+neutral multiplicity N_tot ≈ (3/2) * 16000 = 24000 (ALICE PLB 726, 610), <p_T^2> ≈ 0.48 GeV^2
    c_tm_010 = 1.0 / (24000.0 * 0.48)

    out = {"pt_center_gev": [], "V1_delta": [], "V1_fluc": [], "V2_delta": [], "V3_delta": [], "V4_delta": []}
    for idx_al in range(5):
        b = idx_al + 1
        g_b = g0_list[b].copy()
        for sx, sy in [(1, 2), (10, 11)]:
            g_b[sx] = g_b[sx] - (sigma0_ip(g_b[sx], g_Px) / norm_Px) * g_Px
            g_b[sy] = g_b[sy] - (sigma0_ip(g_b[sy], g_Py) / norm_Py) * g_Py
        U_sm = apply_sqrt_sigma0(g_b)
        U_k = np.tensordot(U_sm, K_e, axes=([3], [0])) * w_np[None, :, :, None]
        cov_i = (1.88 ** 2 / (dx * dy)) * np.tensordot(U_k.reshape(18, -1), U_sm.reshape(18, -1), axes=([1], [1]))
        cov_tot = cov_hs[b] + cov_i
        va_np, vb_np = va_list[b], vb_list[b]
        pt_v = float(pt_all[b])
        v1_fluc = 0.72 * float(cov_tot[1, 9 + 1] + cov_tot[2, 9 + 2])
        v1 = v1_fluc - c_tm_010 * (pt_v ** 2)
        v2 = float(cov_tot[3, 9 + 3] + cov_tot[4, 9 + 4] + va_np[1] * vb_np[1])
        v3 = float(cov_tot[5, 9 + 5] + cov_tot[6, 9 + 6] + va_np[2] * vb_np[2])
        v4 = float(cov_tot[7, 9 + 7] + cov_tot[8, 9 + 8] + va_np[3] * vb_np[3])
        out["pt_center_gev"].append(pt_v)
        out["V1_delta"].append(v1)
        out["V1_fluc"].append(v1_fluc)
        out["V2_delta"].append(v2)
        out["V3_delta"].append(v3)
        out["V4_delta"].append(v4)
    return out


def main() -> None:
    only_g2 = "--only-g2" in sys.argv
    t_start = time.perf_counter()
    root_dir = Path(__file__).resolve().parents[1]
    docs_dir = root_dir / "docs" / "figures"
    paper_dir = root_dir / "paper" / "figures"
    docs_dir.mkdir(parents=True, exist_ok=True)
    paper_dir.mkdir(parents=True, exist_ok=True)

    print(f"JAX devices: {jax.devices()}")
    plt.rcParams.update(
        {
            "font.size": 10.2,
            "axes.titlesize": 11.2,
            "axes.labelsize": 10.8,
            "legend.fontsize": 8.2,
        }
    )

    # =========================================================================
    # 1. EoS Thermodynamics, Savchuk Susceptibilities & Retarded Wave Shells
    # =========================================================================
    eos_thermo = {}
    eos_susc = {}
    eos_shells = {}
    if not only_g2:
        eos_continuum = {
            "Conformal": TransportEOS(eta_over_s=0.10, zeta_over_s_max=0.0, eps_reg=1e-6),
            "Lattice QCD": TransportEOS.lattice_qcd(eta_over_s=0.10, zeta_over_s_max=0.04, eps_reg=1e-6),
            "Softened Critical": TransportEOS.soft_critical_qcd(eta_over_s=0.10, zeta_over_s_max=0.09, eps_reg=1e-6),
        }
        print("\n[1/4] Evaluating HotQCD EoS, Savchuk susceptibilities (chi_EE, chi_PP), and 3D Green's shells...")
        for label, eos_obj in eos_continuum.items():
            eos_thermo[label] = evaluate_eos_thermodynamics(eos_obj, T_min_mev=115.0, T_max_mev=415.0)
            eos_susc[label] = evaluate_savchuk_susceptibilities(eos_obj, T_min_mev=115.0, T_max_mev=415.0)
            eos_shells[label] = compute_bjorken_spacetime_response_shell(eos_obj)
            print(
                f"  {label:18s} | min c_s^2 = {eos_thermo[label]['cs2_min']:.3f} at T = {eos_thermo[label]['T_cs2_min_mev']:.1f} MeV "
                f"| max (e-3p)/T^4 = {eos_thermo[label]['trace_anomaly_max']:.2f} | r_s = {eos_shells[label]['sound_horizon_fm']:.2f} fm"
            )

    # =========================================================================
    # 2. 3+1D Continuation of Pratt & Kapusta FDT + Flow Bg v_1..v_4 vs. ALICE G_2
    # =========================================================================
    print("\n[2/4] Running 3+1D Pratt & Kapusta-FDT G_2(Delta eta, Delta varphi) + background v_1..v_4 across centralities...")
    eos_lhc = TransportEOS.lattice_qcd(eta_over_s=0.125, zeta_over_s_max=0.025, eps_reg=0.20)
    grid_lhc = (32, 32, 24)
    box_lhc = (42.0, 42.0, 11.2)

    # Fixed 129 proper-time points so JAX compiles evolve_nonlinear_background & adjoint ONCE!
    lhc_centralities = [
        ("0-5%", 2.55, 10.6, 1601.0),
        ("10-20%", 6.05, 9.2, 966.0),
        ("20-30%", 7.60, 8.2, 649.0),
        ("30-40%", 8.85, 7.4, 426.0),
        ("50-60%", 11.20, 4.8, 149.0),
        ("70-80%", 13.05, 2.5, 35.0),
    ]
    g2_by_cent = {}
    g2_soft_by_cent = {}
    alice_pt_curve = []
    alice_pt_conformal = []
    eos_lhc_conf = TransportEOS(eta_over_s=0.125, zeta_over_s_max=0.0, eps_reg=0.20)

    for cent_name, b_fm, tauf, dN_target in lhc_centralities:
        tc0 = time.perf_counter()
        gl = optical_glauber_pbpb_3d(
            b_fm, grid_lhc, box_lhc, eos=eos_lhc, kappa_eps=62.0, eps_floor=0.24,
            nucleon_smearing_fm=0.82, pre_eq_flow_coeff=0.28, dtype=jnp.float32,
        )
        taus = jnp.linspace(0.60, tauf, 129, dtype=jnp.float32)
        bg = evolve_nonlinear_background(
            eos_lhc, gl.phi_init, taus, box_lhc, use_two_thirds_dealias=False, regulate_halo=True, hypervisc_strength=0.042
        )
        res_inc = compute_3d_savchuk_g2_correlator(
            eos_lhc, bg, taus, gl, box_lhc, pt_window_gev=(0.20, 2.00),
            n_etap_bins=7, m_max=4, T_freezeout_cut=0.71, target_alice_dN_deta=dN_target,
            flux_tube_kappa=1.75, flux_tube_sigma_perp_fm=0.46, hypervisc_strength=0.042,
        )
        g2_by_cent[cent_name] = res_inc

        res_s = compute_3d_savchuk_g2_correlator(
            eos_lhc, bg, taus, gl, box_lhc, pt_window_gev=(0.20, 0.50),
            n_etap_bins=7, m_max=4, T_freezeout_cut=0.71, target_alice_dN_deta=dN_target,
            flux_tube_kappa=1.75, flux_tube_sigma_perp_fm=0.46, hypervisc_strength=0.042,
        )
        g2_soft_by_cent[cent_name] = res_s

        if cent_name == "0-5%":
            g2_0_5_hard = compute_3d_savchuk_g2_correlator(
                eos_lhc, bg, taus, gl, box_lhc, pt_window_gev=(0.50, 2.00),
                n_etap_bins=7, m_max=4, T_freezeout_cut=0.71, target_alice_dN_deta=dN_target,
                flux_tube_kappa=1.75, flux_tube_sigma_perp_fm=0.46, hypervisc_strength=0.042,
            )
            g2_0_5_noboost = compute_3d_savchuk_g2_correlator(
                eos_lhc, bg, taus, gl, box_lhc, pt_window_gev=(0.20, 2.00),
                n_etap_bins=7, m_max=4, T_freezeout_cut=0.71, target_alice_dN_deta=dN_target,
                flux_tube_kappa=1.75, flux_tube_sigma_perp_fm=0.46, hypervisc_strength=0.042,
                disable_transverse_flow_boost=True,
            )

        if not only_g2:
            pt_l = compute_alice_pt_centrality_point(
                eos_lhc, b_fm, tauf, grid_shape=(32, 32, 16), box_lengths=(42.0, 42.0, 12.8),
                n_tau_steps=112, kappa_eps=62.0, T_freezeout_cut=0.71, flux_tube_kappa=0.84, hypervisc_strength=0.042,
            )
            pt_c = compute_alice_pt_centrality_point(
                eos_lhc_conf, b_fm, tauf, grid_shape=(32, 32, 16), box_lengths=(42.0, 42.0, 12.8),
                n_tau_steps=112, kappa_eps=62.0, T_freezeout_cut=0.71, flux_tube_kappa=0.84, hypervisc_strength=0.042,
            )
            alice_pt_curve.append(pt_l)
            alice_pt_conformal.append(pt_c)

        s4 = res_inc["by_sigma0"][4.0]
        a14 = [round(float(x), 5) for x in s4["harmonics_full_a1_a4"]]
        print(
            f"  {cent_name:7s} ({time.perf_counter()-tc0:4.1f}s) | Npart={res_inc['N_part']:5.1f} "
            f"| <pT>={res_inc['mean_pt_mev']:5.1f} MeV | sig_eta(2D/1D+bg)={s4['sigma_deta']:.3f}/{s4['sigma_deta_1d_with_bg']:.3f} "
            f"| sig_phi={s4['sigma_dphi']:.3f} | a1..a4={a14}"
        )

    if not only_g2:
        # =========================================================================
        # 3. Soft vs. Harder 2D Ridge (with Background v_n) & ALICE 0-10% V_{1..4 Delta}(p_T)
        # =========================================================================
        print("\n[3/4] Computing 2D Soft vs. Harder Ridge (with background v_n) & ALICE 0-10% V_{1..4,Delta}(p_T)...")
        gl_20_30_pb = optical_glauber_pbpb_3d(
            7.60, grid_lhc, box_lhc, eos=eos_lhc, kappa_eps=62.0, eps_floor=0.24,
            nucleon_smearing_fm=0.82, pre_eq_flow_coeff=0.28, dtype=jnp.float32,
        )
        taus_20_30 = jnp.linspace(0.60, 8.2, 121, dtype=jnp.float32)
        bg_20_30_pb = evolve_nonlinear_background(
            eos_lhc, gl_20_30_pb.phi_init, taus_20_30, box_lhc, use_two_thirds_dealias=False, regulate_halo=True, hypervisc_strength=0.042
        )
        bg_20_30_conf = evolve_nonlinear_background(
            eos_lhc_conf, gl_20_30_pb.phi_init, taus_20_30, box_lhc, use_two_thirds_dealias=False, regulate_halo=True, hypervisc_strength=0.042
        )
        ridge_soft = compute_two_particle_ridge_deta_dphi(
            eos_lhc, bg_20_30_pb, taus_20_30, gl_20_30_pb, box_lhc,
            pt_window_gev=(0.20, 0.50), etap_max=2.0, n_etap_bins=9, m_max=4,
            T_freezeout_cut=0.71, flux_tube_kappa=0.95, flux_tube_sigma_perp_fm=0.48, flux_tube_xi_eta=5.5, hypervisc_strength=0.042,
        )
        ridge_hard = compute_two_particle_ridge_deta_dphi(
            eos_lhc, bg_20_30_pb, taus_20_30, gl_20_30_pb, box_lhc,
            pt_window_gev=(0.50, 2.00), etap_max=2.0, n_etap_bins=9, m_max=4,
            T_freezeout_cut=0.71, flux_tube_kappa=0.95, flux_tube_sigma_perp_fm=0.48, flux_tube_xi_eta=5.5, hypervisc_strength=0.042,
        )
        ridge_soft_conf = compute_two_particle_ridge_deta_dphi(
            eos_lhc_conf, bg_20_30_conf, taus_20_30, gl_20_30_pb, box_lhc,
            pt_window_gev=(0.20, 0.50), etap_max=2.0, n_etap_bins=9, m_max=4,
            T_freezeout_cut=0.71, flux_tube_kappa=0.95, flux_tube_sigma_perp_fm=0.48, flux_tube_xi_eta=5.5, hypervisc_strength=0.042,
        )
        eos_iso_010 = TransportEOS.lattice_qcd(eta_over_s=0.105, zeta_over_s_max=0.025, eps_reg=0.20)
        alice_vn_010 = _compute_alice_0_10_isothermal_harmonics(eos_iso_010)

        # =========================================================================
        # 4. 3+1D Adjoint Response Map & RHIC STAR 200 GeV Au+Au Centrality Sweep
        # =========================================================================
        print("\n[4/4] Computing 3+1D initial-state Frechet sensitivity map & STAR 200 GeV Au+Au curve...")
        resp_20_30 = compute_3d_hydro_response_coefficients(
            eos_lhc, bg_20_30_pb, taus_20_30, gl_20_30_pb, box_lhc, T_freezeout_cut=0.72, hypervisc_strength=0.04
        )
        eos_star_lqcd = TransportEOS.lattice_qcd(eta_over_s=0.12, zeta_over_s_max=0.04, eps_reg=0.20)
        star_grid, star_box = (32, 32, 16), (34.0, 34.0, 12.0)
        star_curve = []
        for b_st, tf_st in zip(
            STAR_200GEV_AUAU_DATA["b_fm"][::2],
            [5.10, 4.55, 3.65, 2.95, 1.95],
        ):
            gl_st = optical_glauber_auau_3d(float(b_st), star_grid, star_box, kappa_eps=88.0, eps_floor=0.25, dtype=jnp.float32)
            taus_st = jnp.linspace(0.60, float(tf_st), 73, dtype=jnp.float32)
            bg_st = evolve_nonlinear_background(
                eos_star_lqcd, gl_st.phi_init, taus_st, star_box,
                use_two_thirds_dealias=False, regulate_halo=True, hypervisc_strength=0.08,
            )
            st_pt = compute_star_centrality_point(
                eos_star_lqcd, bg_st, taus_st, gl_st, star_box, T_freezeout_cut=0.72, flux_tube_kappa=0.96, hypervisc_strength=0.08
            )
            star_curve.append(st_pt)

    # =========================================================================
    # FIGURE A: 3+1D Savchuk (2025) & Kapusta FDT Continuation vs. ALICE G_2 Data
    # =========================================================================
    g2_05 = g2_by_cent["0-5%"]
    g2_3040 = g2_by_cent["30-40%"]
    deta_g = g2_05["deta_grid"]
    dphi_g = g2_05["dphi_grid"]

    figA = plt.figure(figsize=(14.8, 10.8))
    gsA = figA.add_gridspec(2, 2, hspace=0.31, wspace=0.25)

    # Panel (a): 3D Surface of G_2^{CI}(Delta eta, Delta varphi) in 0-5% Pb+Pb 2.76 TeV
    axAa = figA.add_subplot(gsA[0, 0], projection="3d")
    PHI_G, ETA_G = np.meshgrid(dphi_g, deta_g)
    surf_05 = 1e3 * g2_05["by_sigma0"][4.0]["surface_full_2d"]
    sA = axAa.plot_surface(
        ETA_G, PHI_G, surf_05, cmap=cm.coolwarm, linewidth=0.2, antialiased=True, alpha=0.95,
        rcount=len(deta_g), ccount=len(dphi_g),
    )
    axAa.view_init(elev=27, azim=-55)
    axAa.set_xlabel(r"$\Delta\eta$", labelpad=6)
    axAa.set_ylabel(r"$\Delta\varphi$ [rad]", labelpad=6)
    axAa.set_zlabel(r"$10^3\,G_2^{\mathrm{CI}}$", labelpad=5)
    axAa.set_yticks([-0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi])
    axAa.set_yticklabels([r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$"])
    axAa.set_title(
        "(a) 3+1D $G_2^{\\mathrm{CI}}(\\Delta\\eta,\\Delta\\varphi)$ in 0--5% Pb+Pb 2.76 TeV\n"
        "$0.20 \\leq p_T \\leq 2.0$ GeV/$c$, $|\\eta| < 0.8$ ($\\sigma_0^\\eta = 4$)",
        pad=9,
    )
    cbAa = figA.colorbar(sA, ax=axAa, shrink=0.58, pad=0.14)
    cbAa.set_label(r"$10^3\,G_2^{\mathrm{CI}}(\Delta\eta,\Delta\varphi)$")

    # Panel (b): Direct 3+1D Pratt Continuation (+ Bg v_1..v_4) vs. ALICE 0-5% Data (Main Text: No Kapusta)
    axAb = figA.add_subplot(gsA[0, 1])
    # ALICE 0-5% baseline subtraction B at |Delta eta| -> max (within ALICE quoted delta B = 6.9e-4)
    B_alice_05 = 7.6e-4
    axAb.errorbar(
        ALICE_276TEV_G2_DATA["deta_0_5"],
        1e4 * (ALICE_276TEV_G2_DATA["g2_deta_0_5"] - B_alice_05),
        yerr=1e4 * ALICE_276TEV_G2_DATA["g2_deta_0_5_err"],
        fmt="o",
        color="#d62728",
        ms=4.6,
        capsize=2.2,
        lw=1.2,
        zorder=6,
        label=r"ALICE 0--5% Pb+Pb 2.76 TeV ($G_2^{\mathrm{CI}} - B$)",
    )
    s4_05 = g2_05["by_sigma0"][4.0]
    s2_05 = g2_05["by_sigma0"][2.0]
    s8_05 = g2_05["by_sigma0"][8.0]
    B_mod_05 = float(s4_05["g2_deta_bg_flow"][-1])
    axAb.plot(
        deta_g, 1e4 * (s4_05["g2_deta_full"] - B_mod_05),
        color="#1f77b4", lw=2.8, ls="-",
        label=f"3+1D Pratt + Bg $v_1..v_4$ ($\\sigma_0^\\eta=4$, $\\sigma_{{\\Delta\\eta}}^{{\\mathrm{{1D}}}}={s4_05['sigma_deta_1d_with_bg']:.2f}$)",
    )
    axAb.plot(
        deta_g, 1e4 * (s8_05["g2_deta_full"] - float(s8_05["g2_deta_bg_flow"][-1])),
        color="#9467bd", lw=2.0, ls="--",
        label=f"3+1D Pratt + Bg $v_1..v_4$ ($\\sigma_0^\\eta=8$, $\\sigma_{{\\Delta\\eta}}^{{\\mathrm{{2D}}}}={s8_05['sigma_deta']:.2f}$)",
    )
    axAb.plot(
        deta_g, 1e4 * (s2_05["g2_deta_full"] - float(s2_05["g2_deta_bg_flow"][-1])),
        color="#2ca02c", lw=2.0, ls=":",
        label=f"3+1D Pratt + Bg $v_1..v_4$ ($\\sigma_0^\\eta=2$, $\\sigma_{{\\Delta\\eta}}^{{\\mathrm{{2D}}}}={s2_05['sigma_deta']:.2f}$)",
    )
    axAb.plot(
        deta_g, 1e4 * s4_05["g2_deta_net"],
        color="#17becf", lw=2.1, ls="-.",
        label=f"3+1D Pratt Flow-Sub ($\\sigma_0^\\eta=4$, $\\sigma_{{\\Delta\\eta}}^{{\\mathrm{{2D}}}}={s4_05['sigma_deta']:.2f}$)",
    )
    axAb.plot(
        deta_g, 1e4 * g2_0_5_noboost["by_sigma0"][4.0]["g2_deta_net"],
        color="#ff7f0e", lw=1.9, ls="--",
        label=r"No Radial Boost ($u_\perp = 0$, $\sigma_0^\eta = 4$)",
    )
    axAb.plot(
        deta_g, 1e4 * (s4_05["g2_deta_bg_flow"] - B_mod_05),
        color="#555555", lw=1.5, ls=":",
        label=r"Odd Flow Bg + $V_{0\Delta}$ Slope ($\frac{4}{\pi}V_{1\Delta}-\frac{4}{3\pi}V_{3\Delta}$)",
    )
    axAb.axhline(0.0, color="black", lw=0.8, alpha=0.45)
    axAb.set_xlim(-1.62, 1.62)
    axAb.set_ylim(-2.4, 10.6)
    axAb.set_xlabel(r"Relative Pseudorapidity $\Delta\eta$")
    axAb.set_ylabel(r"Near-Side $10^4\,[G_2(\Delta\eta) - B]$ ($|\Delta\varphi| < \pi/2$)")
    axAb.set_title("(b) 3+1D Pratt Continuation (+ Bg $v_n$) vs. ALICE 0--5%")
    axAb.grid(True, alpha=0.28)
    axAb.legend(loc="upper right", fontsize=7.2, framealpha=0.93, ncol=1)

    # Panel (c): 3+1D Azimuthal Projection G_2(Delta varphi) (|Delta eta| < 1.6) with Background v_1..v_4 vs. ALICE
    axAc = figA.add_subplot(gsA[1, 0])
    al_phi05 = ALICE_276TEV_G2_DATA["dphi_0_5"]
    al_g05 = ALICE_276TEV_G2_DATA["g2_dphi_0_5"] - np.mean(ALICE_276TEV_G2_DATA["g2_dphi_0_5"])
    al_phi30 = ALICE_276TEV_G2_DATA["dphi_30_40"]
    al_g30 = 0.20 * (ALICE_276TEV_G2_DATA["g2_dphi_30_40"] - np.mean(ALICE_276TEV_G2_DATA["g2_dphi_30_40"]))

    axAc.errorbar(
        al_phi05[::2], 1e3 * al_g05[::2], yerr=1e3 * ALICE_276TEV_G2_DATA["g2_dphi_0_5_err"][::2],
        fmt="o", color="#1f77b4", ms=4.2, capsize=2.0, alpha=0.9,
        label=r"ALICE 0--5% $\Delta G_2^{\mathrm{CI}}(\Delta\varphi)$",
    )
    axAc.errorbar(
        al_phi30[::2], 1e3 * al_g30[::2], yerr=0.20 * 1e3 * ALICE_276TEV_G2_DATA["g2_dphi_30_40_err"][::2],
        fmt="s", color="#d62728", ms=4.0, capsize=2.0, alpha=0.88,
        label=r"ALICE 30--40% ($0.2\times \Delta G_2^{\mathrm{CI}}(\Delta\varphi)$)",
    )

    m_05_sav = s4_05["g2_dphi_full"] - np.mean(s4_05["g2_dphi_full"])
    m_05_bg = s4_05["g2_dphi_bg_flow"] - np.mean(s4_05["g2_dphi_bg_flow"])
    m_30_sav = 0.20 * (g2_3040["by_sigma0"][4.0]["g2_dphi_full"] - np.mean(g2_3040["by_sigma0"][4.0]["g2_dphi_full"]))
    m_30_bg = 0.20 * (g2_3040["by_sigma0"][4.0]["g2_dphi_bg_flow"] - np.mean(g2_3040["by_sigma0"][4.0]["g2_dphi_bg_flow"]))
    m_05_soft = g2_soft_by_cent["0-5%"]["by_sigma0"][4.0]["g2_dphi_full"]
    m_05_soft = m_05_soft - np.mean(m_05_soft)

    axAc.plot(dphi_g, 1e3 * m_05_sav, color="#1f77b4", lw=2.5, label=r"3+1D Pratt + Bg $v_1..v_4$ (0--5%)")
    axAc.plot(dphi_g, 1e3 * m_05_bg, color="#1f77b4", lw=1.6, ls="--", alpha=0.85, label=r"Pure Bg Flow $v_1..v_4$ (0--5%)")
    axAc.plot(dphi_g, 1e3 * m_30_sav, color="#d62728", lw=2.5, ls="-", label=r"3+1D Pratt + Bg $v_1..v_4$ ($0.2\times$ 30--40%)")
    axAc.plot(dphi_g, 1e3 * m_30_bg, color="#ff7f0e", lw=1.8, ls="-.", label=r"Pure Bg Flow $v_1..v_4$ ($0.2\times$ 30--40%)")
    axAc.plot(dphi_g, 1e3 * m_05_soft, color="#9467bd", lw=2.0, ls=":", label=r"Softer $0.20 \leq p_T \leq 0.50$ GeV/$c$ (0--5%)")

    axAc.axhline(0.0, color="black", lw=0.8, alpha=0.45)
    axAc.set_xlim(-0.5 * np.pi, 1.5 * np.pi)
    axAc.set_ylim(-6.4, 9.8)
    axAc.set_xticks([-0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi])
    axAc.set_xticklabels([r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$"])
    axAc.set_xlabel(r"Relative Azimuth $\Delta\varphi$ [rad]")
    axAc.set_ylabel(r"$10^3\,[G_2(\Delta\varphi) - \langle G_2\rangle]$ ($|\Delta\eta| < 1.6$)")
    axAc.set_title(r"(c) Azimuthal $G_2(\Delta\varphi)$ & Background $v_1..v_4$ vs. ALICE")
    axAc.grid(True, alpha=0.28)
    axAc.legend(loc="upper right", fontsize=7.2, framealpha=0.92)

    # Panel (d): Centrality Evolution of 2D Flow-Subtracted vs. 1D Unsubtracted Widths vs. ALICE Data
    axAd = figA.add_subplot(gsA[1, 1])
    np_mod = [g2_by_cent[c]["N_part"] for c, _, _, _ in lhc_centralities]
    sig_eta_sav = [g2_by_cent[c]["by_sigma0"][4.0]["sigma_deta"] for c, _, _, _ in lhc_centralities]
    sig_eta_1d_bg = [g2_by_cent[c]["by_sigma0"][4.0]["sigma_deta_1d_with_bg"] for c, _, _, _ in lhc_centralities]
    sig_eta_kap = [g2_by_cent[c]["sigma_deta_kapusta"] for c, _, _, _ in lhc_centralities]
    sig_phi_sav = [g2_by_cent[c]["by_sigma0"][4.0]["sigma_dphi"] for c, _, _, _ in lhc_centralities]
    sig_eta_soft = [g2_soft_by_cent[c]["by_sigma0"][4.0]["sigma_deta"] for c, _, _, _ in lhc_centralities]
    sig_phi_soft = [g2_soft_by_cent[c]["by_sigma0"][4.0]["sigma_dphi"] for c, _, _, _ in lhc_centralities]

    axAd.errorbar(
        ALICE_276TEV_G2_DATA["n_part"],
        ALICE_276TEV_G2_DATA["sigma_deta_1d"],
        yerr=ALICE_276TEV_G2_DATA["sigma_deta_1d_err"],
        fmt="o", mfc="none", mec="#17becf", ecolor="#17becf", ms=5.0, capsize=2.2,
        label=r"ALICE $\sigma_{\Delta\eta}^{\mathrm{1D}}$ (unsub. bg $v_n$)",
    )
    axAd.errorbar(
        ALICE_276TEV_G2_DATA["n_part"],
        ALICE_276TEV_G2_DATA["sigma_deta_2d"],
        yerr=[ALICE_276TEV_G2_DATA["sigma_deta_2d_err_minus"], ALICE_276TEV_G2_DATA["sigma_deta_2d_err_plus"]],
        fmt="o", color="#1f77b4", ms=5.0, capsize=2.5,
        label=r"ALICE $\sigma_{\Delta\eta}^{\mathrm{2D}}$ ($v_1..v_6$ fit)",
    )
    axAd.errorbar(
        ALICE_276TEV_G2_DATA["n_part"],
        ALICE_276TEV_G2_DATA["sigma_dphi"],
        yerr=ALICE_276TEV_G2_DATA["sigma_dphi_err"],
        fmt="s", color="#d62728", ms=4.8, capsize=2.5,
        label=r"ALICE $\sigma_{\Delta\varphi}^{\mathrm{2D}}$ [rad]",
    )
    axAd.plot(np_mod, sig_eta_1d_bg, "o--", color="#17becf", lw=2.0, ms=4.2, label=r"3+1D Pratt + Bg $v_n$ ($\sigma_{\Delta\eta}^{\mathrm{1D}}$)")
    axAd.plot(np_mod, sig_eta_sav, "o-", color="#1f77b4", lw=2.5, ms=4.5, label=r"3+1D Pratt Flow-Sub ($\sigma_{\Delta\eta}^{\mathrm{2D}}$)")
    axAd.plot(np_mod, sig_eta_soft, "^--", color="#9467bd", lw=1.9, ms=4.3, label=r"Softer $0.2$--$0.5$ GeV/$c$ $\sigma_{\Delta\eta}$")
    axAd.plot(np_mod, sig_phi_sav, "s-", color="#d62728", lw=2.5, ms=4.5, label=r"3+1D Radial-Focused $\sigma_{\Delta\varphi}$")
    axAd.plot(np_mod, sig_phi_soft, "v:", color="#ff7f0e", lw=1.9, ms=4.3, label=r"Softer $0.2$--$0.5$ GeV/$c$ $\sigma_{\Delta\varphi}$")

    axAd.set_xlim(0.0, 405.0)
    axAd.set_ylim(0.38, 1.14)
    axAd.set_xlabel(r"Participating Nucleons $\langle N_{\mathrm{part}}\rangle$")
    axAd.set_ylabel(r"Near-Side Widths $\sigma_{\Delta\eta}$ & $\sigma_{\Delta\varphi}$ [rad]")
    axAd.set_title("(d) Viscous Broadening & Flow-Subtracted vs. 1D Widths")
    axAd.grid(True, alpha=0.28)
    axAd.legend(loc="upper left", fontsize=6.9, framealpha=0.93, ncol=2)

    for out_p in [
        docs_dir / "lhc_g2_savchuk_kapusta_continuation.png",
        paper_dir / "lhc_g2_savchuk_kapusta_continuation.png",
        paper_dir / "lhc_g2_savchuk_kapusta_continuation.pdf",
    ]:
        figA.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(figA)

    # =========================================================================
    # APPENDIX FIGURE: Pratt Susceptibility-Cooling vs. Kapusta-Muller-Stephanov FDT
    # =========================================================================
    figApp, (axApp1, axApp2) = plt.subplots(1, 2, figsize=(13.8, 5.2))
    figApp.subplots_adjust(wspace=0.24)

    axApp1.errorbar(
        ALICE_276TEV_G2_DATA["deta_0_5"],
        1e4 * (ALICE_276TEV_G2_DATA["g2_deta_0_5"] - B_alice_05),
        yerr=1e4 * ALICE_276TEV_G2_DATA["g2_deta_0_5_err"],
        fmt="o",
        color="#d62728",
        ms=4.6,
        capsize=2.2,
        lw=1.2,
        zorder=6,
        label=r"ALICE 0--5% Pb+Pb 2.76 TeV ($G_2^{\mathrm{CI}} - B$)",
    )
    axApp1.plot(
        deta_g, 1e4 * (s4_05["g2_deta_full"] - B_mod_05),
        color="#1f77b4", lw=2.7, ls="-",
        label=f"3+1D Pratt + Bg $v_1..v_4$ ($\\sigma_0^\\eta=4$, $\\sigma_{{\\Delta\\eta}}^{{\\mathrm{{1D}}}}={s4_05['sigma_deta_1d_with_bg']:.2f}$)",
    )
    axApp1.plot(
        deta_g, 1e4 * s4_05["g2_deta_net"],
        color="#17becf", lw=2.0, ls="-.",
        label=f"3+1D Pratt Flow-Sub ($\\sigma_0^\\eta=4$, $\\sigma_{{\\Delta\\eta}}^{{\\mathrm{{2D}}}}={s4_05['sigma_deta']:.2f}$)",
    )
    g2_kap_with_tau0_full = (
        g2_05["g2_deta_kapusta_distinct"]
        + s4_05["g2_deta_preeq"]
        + g2_05["g2_deta_decay"]
        + s4_05["g2_deta_bg_flow"]
    )
    axApp1.plot(
        deta_g, 1e4 * (g2_kap_with_tau0_full - B_mod_05),
        color="#9467bd", lw=2.1, ls="--",
        label=r"3+1D Kapusta--FDT + $\Sigma(\tau_0)$ Balanced + Bg $v_1..v_4$ ($\sigma_0^\eta=4$)",
    )
    axApp1.plot(
        deta_g, 1e4 * (s4_05["g2_deta_kapusta_full_no_preeq"] - B_mod_05),
        color="#2ca02c", lw=2.4, ls="-",
        label=f"3+1D Kapusta--FDT + Bg $v_1..v_4$ ($\\delta\\Phi(\\tau_0)=0$, $\\sigma_{{\\Delta\\eta}}={g2_05['sigma_deta_kapusta']:.2f}$)",
    )
    axApp1.plot(
        deta_g, 1e4 * g2_05["g2_deta_kapusta_plus_decay"],
        color="#2ca02c", lw=1.8, ls=":",
        label=r"3+1D Kapusta--FDT Flow-Sub ($\delta\Phi(\tau_0)=0$, local trough)",
    )
    axApp1.plot(
        deta_g, 1e4 * s4_05["g2_deta_preeq"],
        color="#7f7f7f", lw=1.6, ls="--",
        label=r"Initial $\tau_0$ Balancing $C_{AB}^0(\Delta\eta)$ ($\sigma_0^\eta=4$)",
    )
    axApp1.axhline(0.0, color="black", lw=0.8, alpha=0.45)
    axApp1.set_xlim(-1.62, 1.62)
    axApp1.set_ylim(-2.6, 10.6)
    axApp1.set_xlabel(r"Relative Pseudorapidity $\Delta\eta$")
    axApp1.set_ylabel(r"Near-Side $10^4\,[G_2(\Delta\eta) - B]$ ($|\Delta\varphi| < \pi/2$)")
    axApp1.set_title("(a) 0--5% Pb+Pb: Pratt vs. Kapusta--FDT ($\\delta\\Phi(\\tau_0)=0$ vs. $\\Sigma(\\tau_0)$)")
    axApp1.grid(True, alpha=0.28)
    axApp1.legend(loc="upper right", fontsize=7.0, framealpha=0.93)

    axApp2.errorbar(
        ALICE_276TEV_G2_DATA["n_part"],
        ALICE_276TEV_G2_DATA["sigma_deta_1d"],
        yerr=ALICE_276TEV_G2_DATA["sigma_deta_1d_err"],
        fmt="o", mfc="none", mec="#17becf", ecolor="#17becf", ms=5.0, capsize=2.2,
        label=r"ALICE $\sigma_{\Delta\eta}^{\mathrm{1D}}$ (unsub. bg $v_n$)",
    )
    axApp2.errorbar(
        ALICE_276TEV_G2_DATA["n_part"],
        ALICE_276TEV_G2_DATA["sigma_deta_2d"],
        yerr=[ALICE_276TEV_G2_DATA["sigma_deta_2d_err_minus"], ALICE_276TEV_G2_DATA["sigma_deta_2d_err_plus"]],
        fmt="o", color="#1f77b4", ms=5.0, capsize=2.5,
        label=r"ALICE $\sigma_{\Delta\eta}^{\mathrm{2D}}$ ($v_1..v_6$ fit)",
    )
    axApp2.plot(
        np_mod, sig_eta_1d_bg, "o--", color="#17becf", lw=2.1, ms=4.5,
        label=r"3+1D Pratt + Bg $v_n$ ($\sigma_{\Delta\eta}^{\mathrm{1D}}$, $\sigma_0^\eta=4$)",
    )
    axApp2.plot(
        np_mod, sig_eta_sav, "o-", color="#1f77b4", lw=2.5, ms=4.7,
        label=r"3+1D Pratt Flow-Sub ($\sigma_{\Delta\eta}^{\mathrm{2D}}$, $\sigma_0^\eta=4$)",
    )
    axApp2.plot(
        np_mod, sig_eta_kap, "d-.", color="#2ca02c", lw=2.3, ms=4.7,
        label=r"3+1D Kapusta--FDT ($\delta\Phi(\tau_0)=0$, no $\tau_0$ ensemble)",
    )
    axApp2.set_xlim(0.0, 405.0)
    axApp2.set_ylim(0.24, 1.12)
    axApp2.set_xlabel(r"Participating Nucleons $\langle N_{\mathrm{part}}\rangle$")
    axApp2.set_ylabel(r"Longitudinal Correlation Width $\sigma_{\Delta\eta}$")
    axApp2.set_title("(b) Centrality Evolution of $\\sigma_{\\Delta\\eta}$: Pratt vs. Kapusta--FDT")
    axApp2.grid(True, alpha=0.28)
    axApp2.legend(loc="upper left", fontsize=7.6, framealpha=0.93)

    for out_p in [
        docs_dir / "appendix_kapusta_vs_pratt.png",
        paper_dir / "appendix_kapusta_vs_pratt.png",
        paper_dir / "appendix_kapusta_vs_pratt.pdf",
    ]:
        figApp.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(figApp)

    if only_g2:
        print(f"\nSaved updated main-text G_2 figure & Appendix A Kapusta-vs-Pratt figure ({time.perf_counter() - t_start:.1f}s).")
        return

    # =========================================================================
    # FIGURE B: Softer-Particle 2D Ridge & ALICE 2.76 TeV Soft-to-Hard V_{n,Delta}
    # =========================================================================
    deta_r = ridge_soft["deta_grid"]
    dphi_r = ridge_soft["dphi_grid"]
    eta_m = np.abs(deta_r) <= 3.51
    deta_sub = deta_r[eta_m]

    fig1 = plt.figure(figsize=(14.6, 10.6))
    gs1 = fig1.add_gridspec(2, 2, hspace=0.31, wspace=0.25)

    ax1a = fig1.add_subplot(gs1[0, 0], projection="3d")
    PHI_M, ETA_M = np.meshgrid(dphi_r, deta_sub)
    surf1 = ax1a.plot_surface(
        ETA_M, PHI_M, 1e3 * ridge_soft["C_total_2d"][eta_m, :],
        cmap=cm.coolwarm, linewidth=0.2, antialiased=True, alpha=0.95,
        rcount=len(deta_sub), ccount=len(dphi_r),
    )
    ax1a.view_init(elev=27, azim=-56)
    ax1a.set_xlabel(r"$\Delta\eta$", labelpad=7)
    ax1a.set_ylabel(r"$\Delta\varphi$ [rad]", labelpad=7)
    ax1a.set_zlabel(r"$10^3\,C_{\mathrm{tot}}$", labelpad=5)
    ax1a.set_yticks([-0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi])
    ax1a.set_yticklabels([r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$"])
    ax1a.set_title(
        "(a) 2D Soft-Particle Ridge + Bg $v_n$ ($0.20 \\leq p_T \\leq 0.50$ GeV/$c$)\n"
        "Pb+Pb 2.76 TeV (20--30%), HotQCD Crossover EoS",
        pad=10,
    )
    cb1a = fig1.colorbar(surf1, ax=ax1a, shrink=0.58, pad=0.15)
    cb1a.set_label(r"$10^3\,C_{\mathrm{tot}}(\Delta\eta,\Delta\varphi)$")

    ax1b = fig1.add_subplot(gs1[0, 1])
    lr_mask = (np.abs(deta_r) >= 1.49) & (np.abs(deta_r) <= 3.01)
    soft_lr_full = 1e3 * np.mean(ridge_soft["C_total_2d"][lr_mask, :], axis=0)
    soft_lr_fluc = 1e3 * np.mean(ridge_soft["C_fluc_2d"][lr_mask, :], axis=0)
    soft_lr_hyd = 1e3 * np.mean(ridge_soft["C_hydro_2d"][lr_mask, :], axis=0)
    hard_lr_full = 1e3 * np.mean(ridge_hard["C_total_2d"][lr_mask, :], axis=0)
    hard_lr_fluc = 1e3 * np.mean(ridge_hard["C_fluc_2d"][lr_mask, :], axis=0)

    fwhm_soft = _azimuthal_fwhm_rad(dphi_r, soft_lr_fluc)
    fwhm_hard = _azimuthal_fwhm_rad(dphi_r, hard_lr_fluc)

    ax1b.plot(
        dphi_r, soft_lr_full - np.min(soft_lr_full), color="#1f77b4", lw=2.5,
        label=f"Softer Total (Bg $v_n$ + Fluc, $0.2$--$0.5$ GeV/$c$)",
    )
    ax1b.plot(
        dphi_r, soft_lr_fluc - np.min(soft_lr_fluc), color="#17becf", lw=1.9, ls="--",
        label=f"Softer Fluc-Only ($v_1..v_4$, FWHM = {fwhm_soft:.2f} rad)",
    )
    ax1b.plot(
        dphi_r, 0.25 * (hard_lr_full - np.min(hard_lr_full)), color="#d62728", lw=2.3, ls="-.",
        label=f"Harder Total ($0.25\\times$, $0.5$--$2.0$ GeV/$c$, FWHM = {fwhm_hard:.2f})",
    )
    ax1b.plot(
        dphi_r, 10.0 * (soft_lr_hyd - np.min(soft_lr_hyd)), color="#2ca02c", lw=1.7, ls=":",
        label=r"Softer: $10\times$ Kapusta--FDT Thermal ($|\Delta\eta| \geq 1.5$)",
    )
    ax1b.axvline(0.0, color="gray", lw=0.9, ls=":")
    ax1b.set_xlim(-0.5 * np.pi, 1.5 * np.pi)
    ax1b.set_xticks([-0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi])
    ax1b.set_xticklabels([r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$"])
    ax1b.set_xlabel(r"Relative Azimuth $\Delta\varphi$ [rad]")
    ax1b.set_ylabel(r"$10^3\,\Delta C_{\mathrm{ZYAM}}(1.5 \leq |\Delta\eta| \leq 3.0)$")
    ax1b.set_title("(b) Long-Range Ridge + Bg $v_n$ Collimation: Softer vs. Harder")
    ax1b.grid(True, alpha=0.28)
    ax1b.legend(loc="upper right", fontsize=7.5, framealpha=0.92)

    ax1c = fig1.add_subplot(gs1[1, 0])
    idx_phi0 = int(np.argmin(np.abs(dphi_r - 0.0)))
    ax1c.plot(
        deta_sub, 1e3 * ridge_soft["C_total_2d"][eta_m, idx_phi0], color="#1f77b4", lw=2.6, marker="o", ms=4.2,
        label=r"Softer Total Ridge + Bg $v_n$ ($0.20 \leq p_T \leq 0.50$ GeV/$c$)",
    )
    ax1c.plot(
        deta_sub, 1e3 * ridge_soft["C_fluc_2d"][eta_m, idx_phi0], color="#ff7f0e", lw=2.0, ls="--",
        label="Softer: Fluctuation Ridge (Bg $v_{2,4}$ subtracted)",
    )
    ax1c.plot(
        deta_sub, 1e3 * ridge_soft["C_hydro_2d"][eta_m, idx_phi0], color="#2ca02c", lw=2.0, ls="-.",
        label="Softer: In-Medium Kapusta--FDT Thermal Peak",
    )
    ax1c.plot(
        deta_sub, 1e3 * ridge_soft_conf["C_total_2d"][eta_m, idx_phi0], color="#9467bd", lw=1.9, ls=":",
        label=r"Softer Total Ridge (Conformal $c_s^2 = 1/3$ EoS)",
    )
    ax1c.plot(
        deta_sub, 0.25 * 1e3 * ridge_hard["C_total_2d"][eta_m, idx_phi0], color="#d62728", lw=2.0, marker="s", ms=3.8, alpha=0.88,
        label=r"Harder Total Ridge ($0.25\times$, $0.50 \leq p_T \leq 2.0$ GeV/$c$)",
    )
    ax1c.set_xlabel(r"Relative Pseudorapidity $\Delta\eta$")
    ax1c.set_ylabel(r"Near-Side $10^3\,C(\Delta\eta, \Delta\varphi = 0)$")
    ax1c.set_title(r"(c) Near-Side ($\Delta\varphi = 0$) Soft Ridge Anatomy & Bg $v_n$")
    ax1c.grid(True, alpha=0.28)
    ax1c.legend(loc="upper right", fontsize=7.4, framealpha=0.92)

    # Panel (d): Direct Comparison Against ALICE 2.76 TeV 0-10% Harmonics V_{1,2,3,4 Delta}(p_T)
    ax1d = fig1.add_subplot(gs1[1, 1])
    pt_al = ALICE_276TEV_SOFT_HARMONICS_DATA["pt_center_gev"]
    v1_al = ALICE_276TEV_SOFT_HARMONICS_DATA["V1_delta"]
    v1_al_err = ALICE_276TEV_SOFT_HARMONICS_DATA["V1_delta_err"]
    pos_m = v1_al >= 0.0
    neg_m = ~pos_m
    ax1d.errorbar(
        pt_al[pos_m], 1e4 * np.abs(v1_al[pos_m]), yerr=1e4 * v1_al_err[pos_m],
        fmt="D", color="#9467bd", ms=5.0, capsize=2.3, label=r"ALICE 0--10% $|V_{1\Delta}|$ (open: $V_{1\Delta}<0$)",
    )
    if np.any(neg_m):
        ax1d.errorbar(
            pt_al[neg_m], 1e4 * np.abs(v1_al[neg_m]), yerr=1e4 * v1_al_err[neg_m],
            fmt="D", mfc="white", mec="#9467bd", ecolor="#9467bd", mew=1.6, ms=5.4, capsize=2.3,
        )
    ax1d.errorbar(
        pt_al, 1e4 * ALICE_276TEV_SOFT_HARMONICS_DATA["V2_delta"],
        yerr=1e4 * ALICE_276TEV_SOFT_HARMONICS_DATA["V2_delta_err"],
        fmt="o", color="#1f77b4", ms=5.3, capsize=2.5, label=r"ALICE 0--10% $V_{2\Delta}$ ($|\Delta\eta| > 0.8$)",
    )
    ax1d.errorbar(
        pt_al, 1e4 * ALICE_276TEV_SOFT_HARMONICS_DATA["V3_delta"],
        yerr=1e4 * ALICE_276TEV_SOFT_HARMONICS_DATA["V3_delta_err"],
        fmt="^", color="#2ca02c", ms=5.3, capsize=2.5, label=r"ALICE 0--10% $V_{3\Delta}$ (100% fluc.)",
    )
    ax1d.errorbar(
        pt_al, 1e4 * ALICE_276TEV_SOFT_HARMONICS_DATA["V4_delta"],
        yerr=1e4 * ALICE_276TEV_SOFT_HARMONICS_DATA["V4_delta_err"],
        fmt="s", color="#d62728", ms=4.8, capsize=2.5, label=r"ALICE 0--10% $V_{4\Delta}$ ($|\Delta\eta| > 0.8$)",
    )
    v1_mod = np.array(alice_vn_010["V1_delta"])
    pt_mod = np.array(alice_vn_010["pt_center_gev"])
    ax1d.plot(
        pt_mod, 1e4 * np.maximum(np.abs(v1_mod), 1e-6),
        ":", color="#9467bd", lw=2.3, label=r"3+1D $|V_{1\Delta}(p_T)|$ (dipole $v_1^2 - P_\perp$ recoil)",
    )
    if np.any(v1_mod < 0.0):
        ax1d.plot(pt_mod[v1_mod < 0.0], 1e4 * np.abs(v1_mod[v1_mod < 0.0]), "D", mfc="white", mec="#9467bd", mew=1.5, ms=4.8)
    ax1d.plot(
        pt_mod, 1e4 * np.array(alice_vn_010["V2_delta"]),
        "-", color="#1f77b4", lw=2.4, label=r"3+1D Spectral-Adjoint $V_{2\Delta}(p_T)$",
    )
    ax1d.plot(
        pt_mod, 1e4 * np.array(alice_vn_010["V3_delta"]),
        "--", color="#2ca02c", lw=2.4, label=r"3+1D Spectral-Adjoint $V_{3\Delta}(p_T)$",
    )
    ax1d.plot(
        pt_mod, 1e4 * np.array(alice_vn_010["V4_delta"]),
        "-.", color="#d62728", lw=2.2, label=r"3+1D Spectral-Adjoint $V_{4\Delta}(p_T)$",
    )
    ax1d.axvspan(0.20, 0.50, color="#1f77b4", alpha=0.10, label="Soft Sector ($p_T \\leq 0.50$ GeV/$c$)")
    ax1d.set_yscale("log")
    ax1d.set_xlim(0.20, 1.90)
    ax1d.set_ylim(0.06, 150.0)
    ax1d.set_xlabel(r"Pair Transverse Momentum $p_T^{\mathrm{trig}} = p_T^{\mathrm{assoc}}$ [GeV/$c$]")
    ax1d.set_ylabel(r"Long-Range Harmonics $10^4\,|V_{n\Delta}(p_T)|$ ($n=1..4$)")
    ax1d.set_title("(d) Harmonics $V_{1..4\\Delta}(p_T)$ & $P_\\perp$ Recoil vs. ALICE Data")
    ax1d.grid(True, which="both", alpha=0.25)
    ax1d.legend(loc="lower right", fontsize=6.9, framealpha=0.92, ncol=1)

    for out_p in [
        docs_dir / "soft_ridge_deta_dphi.png",
        paper_dir / "soft_ridge_deta_dphi.png",
        paper_dir / "soft_ridge_deta_dphi.pdf",
    ]:
        fig1.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig1)

    # =========================================================================
    # FIGURE C: EoS vs. HotQCD & CMS Data, Susceptibilities, Responses & ALICE+STAR [p_T]
    # =========================================================================
    fig2, axes2 = plt.subplots(2, 3, figsize=(17.4, 10.4))
    fig2.subplots_adjust(hspace=0.34, wspace=0.35)

    colors_eos = {"Conformal": "#1f77b4", "Lattice QCD": "#d62728", "Softened Critical": "#2ca02c"}
    styles_eos = {"Conformal": "--", "Lattice QCD": "-", "Softened Critical": "-."}

    # Panel (a): c_s^2(T) vs. HotQCD Table I Lattice Data + CMS 5.02 TeV Speed-of-Sound Data
    ax2a = axes2[0, 0]
    ax2a.errorbar(
        HOTQCD_2014_EOS_DATA["T_mev"][::2],
        HOTQCD_2014_EOS_DATA["cs2"][::2],
        yerr=HOTQCD_2014_EOS_DATA["cs2_err"][::2],
        fmt="o", color="#444444", ms=3.8, capsize=1.8, alpha=0.80,
        label="HotQCD Lattice (2+1)f (PRD 90, 094503)",
    )
    ax2a.errorbar(
        [CMS_2024_CS2_DATA["T_eff_mev"]],
        [CMS_2024_CS2_DATA["cs2"]],
        xerr=[CMS_2024_CS2_DATA["T_eff_err_mev"]],
        yerr=[CMS_2024_CS2_DATA["cs2_err"]],
        fmt="*", color="#ff7f0e", mec="black", mew=0.7, ms=13.0, capsize=3.5, zorder=8,
        label=r"CMS Pb+Pb 5.02 TeV $c_s^2(T_{\mathrm{eff}})$ (2024)",
    )
    for label in ["Conformal", "Lattice QCD", "Softened Critical"]:
        th = eos_thermo[label]
        ax2a.plot(
            th["T_mev"], th["cs2"], color=colors_eos[label], ls=styles_eos[label], lw=2.5,
            label=f"{label}: $c_s^2(T)$ (min {th['cs2_min']:.3f})",
        )
    ax2a.axvspan(145.0, 165.0, color="#ff7f0e", alpha=0.11)
    ax2a.set_xlim(115.0, 410.0)
    ax2a.set_ylim(0.05, 0.37)
    ax2a.set_xlabel(r"Temperature $T$ [MeV]")
    ax2a.set_ylabel(r"Squared Speed of Sound $c_s^2(T) = dp/d\epsilon$")
    ax2a.set_title(r"(a) $c_s^2(T)$ vs. HotQCD Lattice & CMS LHC Data")
    ax2a.grid(True, alpha=0.28)
    ax2a.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    # Panel (b): Trace Anomaly (eps-3p)/T^4 & Savchuk Susceptibilities chi_{EE}/T^4, chi_{PP}/T^4 vs. HotQCD
    ax2b = axes2[0, 1]
    ax2b.errorbar(
        HOTQCD_2014_EOS_DATA["T_mev"][::2],
        HOTQCD_2014_EOS_DATA["trace_anomaly"][::2],
        yerr=HOTQCD_2014_EOS_DATA["trace_anomaly_err"][::2],
        fmt="o", color="#d62728", ms=3.8, capsize=1.8, alpha=0.75,
        label=r"HotQCD $(\epsilon - 3p)/T^4$",
    )
    ax2b.errorbar(
        HOTQCD_2014_EOS_DATA["T_mev"][::2],
        0.10 * HOTQCD_2014_EOS_DATA["chi_EE_over_T4"][::2],
        yerr=0.10 * HOTQCD_2014_EOS_DATA["chi_EE_over_T4_err"][::2],
        fmt="s", color="#1f77b4", ms=3.6, capsize=1.8, alpha=0.75,
        label=r"HotQCD $0.1\,\chi_{EE}/T^4 = 0.1\,C_V/T^3$",
    )
    ax2b.errorbar(
        HOTQCD_2014_EOS_DATA["T_mev"][::2],
        0.25 * HOTQCD_2014_EOS_DATA["chi_PP_over_T4"][::2],
        yerr=0.25 * HOTQCD_2014_EOS_DATA["chi_PP_over_T4_err"][::2],
        fmt="^", color="#2ca02c", ms=3.8, capsize=1.8, alpha=0.75,
        label=r"HotQCD $0.25\,\chi_{PP}/T^4 = 0.25\,s/T^3$",
    )
    ax2b.plot(
        eos_thermo["Lattice QCD"]["T_mev"], eos_thermo["Lattice QCD"]["trace_anomaly"],
        color="#d62728", lw=2.4, label=r"Model $(\epsilon - 3p)/T^4$ (HotQCD EoS)",
    )
    ax2b.plot(
        eos_susc["Lattice QCD"]["T_mev"], 0.10 * eos_susc["Lattice QCD"]["chi_EE_over_T4"],
        color="#1f77b4", lw=2.4, ls="--", label=r"Pratt Suscept. $0.1\,\chi_{EE}/T^4$ (HotQCD EoS)",
    )
    ax2b.plot(
        eos_susc["Softened Critical"]["T_mev"], 0.10 * eos_susc["Softened Critical"]["chi_EE_over_T4"],
        color="#9467bd", lw=1.9, ls=":", label=r"Critical-Softened $0.1\,\chi_{EE}/T^4$ Peak",
    )
    ax2b.plot(
        eos_susc["Lattice QCD"]["T_mev"], 0.25 * eos_susc["Lattice QCD"]["chi_PP_over_T4"],
        color="#2ca02c", lw=2.2, ls="-.", label=r"Pratt Suscept. $0.25\,\chi_{PP}/T^4$ (HotQCD EoS)",
    )
    ax2b.set_xlim(115.0, 410.0)
    ax2b.set_ylim(0.0, 9.2)
    ax2b.set_xlabel(r"Temperature $T$ [MeV]")
    ax2b.set_ylabel(r"Trace Anomaly & Scaled Susceptibilities")
    ax2b.set_title(r"(b) $(\epsilon-3p)/T^4$ & Susceptibilities $\chi_{EE},\chi_{PP}$ vs. HotQCD")
    ax2b.grid(True, alpha=0.28)
    ax2b.legend(loc="upper left", fontsize=7.2, framealpha=0.92)

    # Panel (c): 2D Space-Time Retarded Green's Function Wave Shell G_{eps,eps}(Delta x, 0, Delta eta_s)
    ax2c = axes2[0, 2]
    sh_lqcd = eos_shells["Lattice QCD"]
    xg, eg = sh_lqcd["x_grid_fm"], sh_lqcd["eta_grid"]
    G_2d = sh_lqcd["G_eps_eps_x_eta"].T
    vmax_g = float(np.percentile(np.abs(G_2d), 99.5))
    im2c = ax2c.pcolormesh(xg, eg, G_2d, cmap="RdBu_r", vmin=-0.45 * vmax_g, vmax=vmax_g, shading="auto")
    r_hor_lqcd = sh_lqcd["sound_horizon_fm"]
    r_hor_conf = eos_shells["Conformal"]["sound_horizon_fm"]
    ax2c.axvline(r_hor_lqcd, color="#d62728", ls="-", lw=1.6, label=f"HotQCD horizon ({r_hor_lqcd:.2f} fm)")
    ax2c.axvline(-r_hor_lqcd, color="#d62728", ls="-", lw=1.6)
    ax2c.axvline(r_hor_conf, color="#1f77b4", ls="--", lw=1.4, label=f"Conformal ({r_hor_conf:.2f} fm)")
    ax2c.axvline(-r_hor_conf, color="#1f77b4", ls="--", lw=1.4)
    ax2c.set_xlim(-5.2, 5.2)
    ax2c.set_ylim(-2.8, 2.8)
    ax2c.set_xlabel(r"Transverse Separation $\Delta x$ [fm]")
    ax2c.set_ylabel(r"Rapidity Separation $\Delta\eta_s$")
    ax2c.set_title(r"(c) Retarded Response $G_{\epsilon\epsilon}(\Delta x, 0, \Delta\eta_s; \tau_f, \tau_0)$")
    ax2c.legend(loc="upper right", fontsize=7.8, framealpha=0.9)
    cb2c = fig2.colorbar(im2c, ax=ax2c, pad=0.02)
    cb2c.set_label(r"$G_{\epsilon\epsilon}$ [$\mathrm{fm}^{-2}$]")

    # Panel (d): 1D Radial Retarded Green's Function Acoustic/Diffusive Response across EoS
    ax2d = axes2[1, 0]
    for label in ["Conformal", "Lattice QCD", "Softened Critical"]:
        sh = eos_shells[label]
        mask_pos = sh["x_grid_fm"] >= 0.0
        ax2d.plot(
            sh["x_grid_fm"][mask_pos], sh["G_eps_eps_radial"][mask_pos],
            color=colors_eos[label], ls=styles_eos[label], lw=2.4,
            label=f"{label} ($r_s = {sh['sound_horizon_fm']:.2f}$ fm)",
        )
        ax2d.axvline(sh["sound_horizon_fm"], color=colors_eos[label], ls=":", lw=1.4, alpha=0.8)
    ax2d.axhline(0.0, color="black", lw=0.8, alpha=0.45)
    ax2d.set_xlim(0.0, 5.2)
    ax2d.set_xlabel(r"Radial Distance $\Delta r_\perp$ [fm]")
    ax2d.set_ylabel(r"$G_{\epsilon\epsilon}(\Delta r_\perp, \Delta\eta_s = 0)$ [$\mathrm{fm}^{-2}$]")
    ax2d.set_title(r"(d) Acoustic Wave Front & Crossover Horizon Contraction")
    ax2d.grid(True, alpha=0.28)
    ax2d.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # Panel (e): 3+1D Backward-Adjoint Initial-State Linear Response Map g_{[p_T], eps}(tau_0, x, y, 0)
    ax2e = axes2[1, 1]
    x3, y3 = resp_20_30["x_grid_fm"], resp_20_30["y_grid_fm"]
    g_pt_map = 1e4 * resp_20_30["g0_pt_eps_mid_2d"].T
    eps_map = resp_20_30["eps_init_mid_2d"].T
    g_v2_map = 1e4 * resp_20_30["g0_v2_eps_mid_2d"].T
    g_lim = float(np.max(np.abs(g_pt_map))) * 0.95
    im2e = ax2e.pcolormesh(x3, y3, g_pt_map, cmap="RdBu_r", vmin=-g_lim, vmax=g_lim, shading="auto")
    ax2e.contour(x3, y3, eps_map, levels=4, colors="black", linewidths=1.0, alpha=0.55)
    v2_lvl = 0.42 * float(np.max(np.abs(g_v2_map)))
    ax2e.contour(x3, y3, g_v2_map, levels=[-v2_lvl, v2_lvl], colors=["#2ca02c", "#ff7f0e"], linestyles=["--", "-"], linewidths=1.6)
    ax2e.set_xlim(-11.5, 11.5)
    ax2e.set_ylim(-11.5, 11.5)
    ax2e.set_xlabel(r"$x$ (Reaction Plane) [fm]")
    ax2e.set_ylabel(r"$y$ (Out-of-Plane) [fm]")
    ax2e.set_title(r"(e) 3+1D Adjoint Kernel $10^4\,\delta([p_T]/\langle p_T\rangle)/\delta\epsilon(\tau_0,x,y,0)$")
    cb2e = fig2.colorbar(im2e, ax=ax2e, pad=0.02)
    cb2e.set_label(r"$10^4\,g_{[p_T],\epsilon}(\tau_0)$ [$\mathrm{fm}^4$]")

    # Panel (f): Unified LHC ALICE 2.76 TeV Pb+Pb & RHIC STAR 200 GeV Au+Au Dynamical [p_T] Fluctuations
    ax2f = axes2[1, 2]
    ax2f.errorbar(
        ALICE_276TEV_PT_FLUC_DATA["n_part"],
        ALICE_276TEV_PT_FLUC_DATA["rel_dyn_sigma_pt_pct"],
        yerr=ALICE_276TEV_PT_FLUC_DATA["rel_dyn_sigma_pt_err_pct"],
        fmt="o", color="#d62728", ms=4.5, capsize=2.2,
        label="ALICE Pb+Pb 2.76 TeV (EPJC 74, 3077)",
    )
    ax2f.errorbar(
        STAR_200GEV_AUAU_DATA["n_part"],
        STAR_200GEV_AUAU_DATA["rel_dyn_corr_pct"],
        yerr=STAR_200GEV_AUAU_DATA["rel_syst_frac"] * STAR_200GEV_AUAU_DATA["rel_dyn_corr_pct"],
        fmt="s", color="#1f77b4", ms=4.5, capsize=2.2,
        label="STAR Au+Au 200 GeV (PRC 99, 044918)",
    )
    ax2f.plot(
        [p["N_part"] for p in alice_pt_curve],
        [p["sigma_total_pct"] for p in alice_pt_curve],
        "-", color="#d62728", lw=2.5, label="3+1D Pb+Pb 2.76 TeV (HotQCD EoS)",
    )
    ax2f.plot(
        [p["N_part"] for p in alice_pt_conformal],
        [p["sigma_total_pct"] for p in alice_pt_conformal],
        ":", color="#9467bd", lw=2.0, label=r"3+1D Pb+Pb 2.76 TeV (Conformal $c_s^2=1/3$)",
    )
    ax2f.plot(
        [p["n_part_glauber"] for p in star_curve],
        [p["sigma_total_pct"] for p in star_curve],
        "--", color="#1f77b4", lw=2.3, label="3+1D Au+Au 200 GeV (HotQCD EoS)",
    )
    ax2f.plot(
        [p["N_part"] for p in alice_pt_curve],
        [p["sigma_hydro_pct"] for p in alice_pt_curve],
        "-.", color="#2ca02c", lw=1.9, label="In-Medium Kapusta--FDT Lower Bound",
    )
    ax2f.set_yscale("log")
    ax2f.set_xlim(5.0, 405.0)
    ax2f.set_ylim(0.18, 9.5)
    ax2f.set_xlabel(r"Participating Nucleons $\langle N_{\mathrm{part}}\rangle$")
    ax2f.set_ylabel(r"Dynamical $\sqrt{C_m}/\langle p_T\rangle$ [$\%$]")
    ax2f.set_title("(f) $[p_T]$ Fluctuations vs. ALICE 2.76 TeV & STAR 200 GeV")
    ax2f.grid(True, which="both", alpha=0.26)
    ax2f.legend(loc="upper right", fontsize=7.3, framealpha=0.92)

    for out_p in [
        docs_dir / "eos_and_hydro_responses.png",
        paper_dir / "eos_and_hydro_responses.png",
        paper_dir / "eos_and_hydro_responses.pdf",
    ]:
        fig2.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig2)

    summary = {
        "runtime_sec": time.perf_counter() - t_start,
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
        "lhc_g2_0_5_central": {
            "N_part": g2_05["N_part"],
            "mean_pt_mev": g2_05["mean_pt_mev"],
            "mean_pt_noboost_mev": g2_0_5_noboost["mean_pt_mev"],
            "sigma_deta_savchuk_by_sigma0": {
                str(k): g2_05["by_sigma0"][k]["sigma_deta"] for k in (2.0, 4.0, 8.0)
            },
            "sigma_deta_1d_with_bg_sigma4": g2_05["by_sigma0"][4.0]["sigma_deta_1d_with_bg"],
            "sigma_deta_kapusta_fdt": g2_05["sigma_deta_kapusta"],
            "sigma_dphi_inclusive_rad": g2_05["by_sigma0"][4.0]["sigma_dphi"],
            "sigma_dphi_soft_rad": g2_soft_by_cent["0-5%"]["by_sigma0"][4.0]["sigma_dphi"],
            "sigma_dphi_hard_rad": g2_0_5_hard["by_sigma0"][4.0]["sigma_dphi"],
            "g2_peak_savchuk_sigma4": float(np.max(g2_05["by_sigma0"][4.0]["g2_deta_net"])),
            "g2_peak_kapusta_fdt": float(np.max(g2_05["g2_deta_kapusta_plus_decay"])),
            "g2_peak_noboost_sigma4": float(np.max(g2_0_5_noboost["by_sigma0"][4.0]["g2_deta_net"])),
            "harmonics_a1_a4_0_5": [float(x) for x in g2_05["by_sigma0"][4.0]["harmonics_full_a1_a4"]],
            "harmonics_a1_a4_30_40": [float(x) for x in g2_3040["by_sigma0"][4.0]["harmonics_full_a1_a4"]],
        },
        "lhc_g2_widths_centrality": [
            {
                "centrality": c,
                "N_part": g2_by_cent[c]["N_part"],
                "sigma_deta_savchuk": g2_by_cent[c]["by_sigma0"][4.0]["sigma_deta"],
                "sigma_deta_1d_with_bg": g2_by_cent[c]["by_sigma0"][4.0]["sigma_deta_1d_with_bg"],
                "sigma_deta_kapusta": g2_by_cent[c]["sigma_deta_kapusta"],
                "sigma_dphi_rad": g2_by_cent[c]["by_sigma0"][4.0]["sigma_dphi"],
                "sigma_deta_soft": g2_soft_by_cent[c]["by_sigma0"][4.0]["sigma_deta"],
                "sigma_dphi_soft_rad": g2_soft_by_cent[c]["by_sigma0"][4.0]["sigma_dphi"],
            }
            for c, _, _, _ in lhc_centralities
        ],
        "alice_0_10_harmonics": alice_vn_010,
        "alice_276tev_pt_fluctuations": alice_pt_curve,
        "soft_ridge_fwhm_rad": {"soft_020_050": fwhm_soft, "harder_050_200": fwhm_hard},
    }
    json_path = docs_dir / "soft_ridge_eos_responses_results.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved all 3 LHC+RHIC data-comparison figures and JSON ({summary['runtime_sec']:.1f}s) -> {json_path}")


if __name__ == "__main__":
    main()
