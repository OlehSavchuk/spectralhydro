"""(3+1)D Spectral Causal Electric-Charge Diffusion & Net-Charge D(Delta eta) Correlator.

Investigates the event-by-event net-electric-charge D-measure D(Delta eta) = 4 kappa_2[Q^acc] / <N_ch^acc>
and ALICE global-conservation-corrected D^corr = (D' + D'') / 2 in (3+1)D causal relativistic hydrodynamics:
  - ALICE Collaboration, Phys. Rev. Lett. 110, 152301 (2013) [arXiv:1207.6068] (Pb-Pb 2.76 TeV, 0-5%).
  - J. Parra, R. Poberezhniuk, V. Koch, C. Ratti, and V. Vovchenko, Phys. Rev. Lett. 135, 242302 (2025)
    [arXiv:2504.02085] (density-correlation & local charge conservation analysis).
  - S. Pratt, Phys. Rev. Lett. 108, 212301 (2012); O. Savchuk and S. Pratt, Phys. Rev. C 109, 024910 (2024)
    (two-wave quark + hadronization susceptibility evolution).
"""

from __future__ import annotations

from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import roots_legendre

from spectralhydro.basis import canonical_lorentz_boost, coeffs_to_shear_3x3
from spectralhydro.eos import TransportEOS
from spectralhydro.inhomogeneous import make_spectral_wavenumbers_and_filter, spectral_filter_field
from spectralhydro.star_auau import HBARC_GEV_FM, _SPECIES_G_EFF, _SPECIES_MASS_FM

_GL16_X, _GL16_W = roots_legendre(16)

# ALICE Collaboration, Phys. Rev. Lett. 110, 152301 (2013), Fig. 3 / Fig. 4 (0-5% Pb-Pb 2.76 TeV, 0.2 < p_T < 5.0 GeV/c)
ALICE_276TEV_D_MEASURE_DATA = {
    "citation": "ALICE Collaboration, Phys. Rev. Lett. 110, 152301 (2013) [arXiv:1207.6068]",
    "acceptance": "0.2 < p_T < 5.0 GeV/c, |eta| < eta_cut, 0-5% Pb-Pb sqrt(s_NN) = 2.76 TeV",
    "eta_cut": np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], dtype=np.float64),
    "delta_eta": np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6], dtype=np.float64),
    "D_corr": np.array([3.5831, 3.2629, 2.9957, 2.7691, 2.6039, 2.4740, 2.3766, 2.3011], dtype=np.float64),
    "D_corr_err": np.array([0.0515, 0.0742, 0.1006, 0.1286, 0.1547, 0.1751, 0.1907, 0.2081], dtype=np.float64),
}

# Wuppertal-Budapest (2+1)-flavor Lattice QCD normalized electric charge variance
# omega(T) = (chi_2^Q(T) / s(T)) * (S / <N_ch>) * gamma_Q with S/<N_ch> = 6.7 +/- 0.8, gamma_Q = 1.67
# (Borsanyi et al., JHEP 01 (2012) 138 & Phys. Lett. B 730, 99 (2014); Parra et al., PRL 135, 242302, Fig. 1)
WB_LQCD_OMEGA_Q_DATA = {
    "T_mev": np.linspace(125.0, 400.0, 56, dtype=np.float64),
    "omega": np.array([
        1.0938, 1.0690, 1.0371, 0.9790, 0.9429, 0.8747, 0.8349, 0.7922, 0.7513, 0.7095, 0.6785, 0.6556,
        0.6208, 0.6024, 0.5895, 0.5746, 0.5607, 0.5477, 0.5408, 0.5400, 0.5315, 0.5226, 0.5176, 0.5082,
        0.5026, 0.4967, 0.4905, 0.4847, 0.4805, 0.4768, 0.4728, 0.4688, 0.4648, 0.4607, 0.4565, 0.4527,
        0.4503, 0.4482, 0.4460, 0.4437, 0.4412, 0.4391, 0.4380, 0.4372, 0.4364, 0.4352, 0.4327, 0.4303,
        0.4292, 0.4283, 0.4272, 0.4263, 0.4266, 0.4268, 0.4258, 0.4243,
    ], dtype=np.float64),
    "omega_err": np.array([
        0.3328, 0.2847, 0.2503, 0.2106, 0.1841, 0.1515, 0.1341, 0.1158, 0.1030, 0.0931, 0.0893, 0.0846,
        0.0786, 0.0750, 0.0729, 0.0716, 0.0700, 0.0682, 0.0670, 0.0660, 0.0651, 0.0640, 0.0635, 0.0624,
        0.0617, 0.0610, 0.0601, 0.0593, 0.0587, 0.0582, 0.0575, 0.0571, 0.0565, 0.0561, 0.0556, 0.0552,
        0.0549, 0.0547, 0.0545, 0.0542, 0.0540, 0.0537, 0.0535, 0.0535, 0.0534, 0.0532, 0.0530, 0.0527,
        0.0526, 0.0525, 0.0525, 0.0524, 0.0525, 0.0526, 0.0524, 0.0524,
    ], dtype=np.float64),
}

_WB_T_JNP = jnp.asarray(WB_LQCD_OMEGA_Q_DATA["T_mev"], dtype=jnp.float32)
_WB_W_JNP = jnp.asarray(WB_LQCD_OMEGA_Q_DATA["omega"], dtype=jnp.float32)


def omega_q_profile(T_mev: jax.Array, mode: str = "lqcd", omega_const: float = 0.36) -> jax.Array:
    """Normalized primordial charge susceptibility omega(T) = kappa_2[Q] / <N_ch^prim>."""
    if mode == "lqcd":
        return jnp.interp(jnp.clip(T_mev, 125.0, 400.0), _WB_T_JNP, _WB_W_JNP)
    if mode == "hg":
        return jnp.full_like(T_mev, 1.10)
    return jnp.full_like(T_mev, jnp.asarray(omega_const, dtype=T_mev.dtype))


def _charge_transport_fields(
    eos: TransportEOS,
    phi_3d: jax.Array,
    tau: jax.Array,
    two_pi_T_Dq: float,
    c_tau_q: float,
    s_over_nch: float,
    gamma_q: float,
    T_cut: float,
    omega_mode: str,
    omega_const: float,
) -> tuple[jax.Array, ...]:
    """Compute comoving susceptibility X_Q = tau*gamma*chi_2^Q, diffusivity D_Q, tau_Q, kappa_Q, and 3-velocity."""
    eps = eos.regularize_eps(phi_3d[..., 0])
    ux, uy, ue = phi_3d[..., 1], phi_3d[..., 2], phi_3d[..., 3]
    gam = jnp.sqrt(1.0 + ux ** 2 + uy ** 2 + ue ** 2)
    T_fm = jnp.maximum(eos.temperature(eps), 0.15)
    T_mev = T_fm * (HBARC_GEV_FM * 1e3)
    act = 0.5 * (1.0 + jnp.tanh((T_fm - T_cut) / 0.01))
    s_fm3 = jnp.maximum(eos.entropy_density(eps), 1e-4)

    om_T = omega_q_profile(T_mev, mode=omega_mode, omega_const=omega_const)
    chi_q = s_fm3 * om_T / (gamma_q * s_over_nch)
    X_q = jnp.maximum(tau * gam * chi_q, 1e-4)

    D_q = two_pi_T_Dq / (2.0 * jnp.pi * T_fm)
    tau_q = jnp.maximum(c_tau_q * D_q, 0.12)
    kap_q = act * D_q * chi_q
    vx, vy, ve = ux / gam, uy / gam, ue / gam
    return X_q, chi_q, D_q, tau_q, kap_q, gam, vx, vy, ve, act


def _charge_diffusion_rhs(
    psi: jax.Array,
    tau: jax.Array,
    X_q: jax.Array,
    tau_q: jax.Array,
    kap_q: jax.Array,
    gam: jax.Array,
    vx: jax.Array,
    vy: jax.Array,
    ve: jax.Array,
    kx: jax.Array,
    ky: jax.Array,
    keta: jax.Array,
    mask: jax.Array,
) -> jax.Array:
    """Linearized 3+1D causal Cattaneo/Israel-Stewart charge diffusion RHS conserving int Q d^3x == 0."""
    grid_s = psi.shape[:3]
    Q_c, j_vec = psi[..., 0], psi[..., 1:4]
    inv_tau = 1.0 / tau

    def d_xyz(f):
        fh = jnp.fft.rfftn(f, axes=(0, 1, 2)) * mask
        return (
            jnp.fft.irfftn(1j * kx * fh, s=grid_s, axes=(0, 1, 2)),
            jnp.fft.irfftn(1j * ky * fh, s=grid_s, axes=(0, 1, 2)),
            jnp.fft.irfftn(1j * keta * fh, s=grid_s, axes=(0, 1, 2)),
        )

    dFx, _, _ = d_xyz(vx * Q_c + tau * j_vec[..., 0])
    _, dFy, _ = d_xyz(vy * Q_c + tau * j_vec[..., 1])
    _, _, dFe = d_xyz(inv_tau * ve * Q_c + j_vec[..., 2])
    rhs_Q = -(dFx + dFy + dFe)

    mu_hat = Q_c / X_q
    dmx, dmy, dme = d_xyz(mu_hat)
    grad_mu = jnp.stack([dmx, dmy, inv_tau * dme], axis=-1)

    adv_list = []
    for c in range(3):
        jc = j_vec[..., c]
        djx, djy, dje = d_xyz(jc)
        dfjx, _, _ = d_xyz(vx * jc)
        _, dfjy, _ = d_xyz(vy * jc)
        _, _, dfje = d_xyz(inv_tau * ve * jc)
        adv_list.append(0.5 * (vx * djx + vy * djy + inv_tau * ve * dje + dfjx + dfjy + dfje))
    adv_j = jnp.stack(adv_list, axis=-1)

    rate = 1.0 / (gam * tau_q)[..., None]
    rhs_j = -adv_j - rate * j_vec - (kap_q[..., None] * rate) * grad_mu
    return jnp.concatenate([rhs_Q[..., None], rhs_j], axis=-1)


def _etd_phi12(z: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    small = jnp.abs(z) < 1e-4
    zs = jnp.where(small, 1.0, z)
    E = jnp.exp(-z)
    p1 = jnp.where(small, 1.0 - 0.5 * z + (z ** 2) / 6.0, (1.0 - E) / zs)
    p2 = jnp.where(small, 0.5 - z / 6.0 + (z ** 2) / 24.0, (1.0 - p1) / zs)
    return E, p1, p2


@partial(jax.jit, static_argnames=("omega_mode",))
def adjoint_charge_diffusion_variances(
    eos: TransportEOS,
    bg_traj: jax.Array,
    tau_grid: jax.Array,
    w_q_batch: jax.Array,
    box_lengths: tuple[float, float, float],
    two_pi_T_Dq: float = 2.0,
    c_tau_q: float = 3.0,
    s_over_nch: float = 6.7,
    gamma_q: float = 1.67,
    T_cut: float = 0.69,
    omega_mode: str = "lqcd",
    omega_const: float = 0.36,
    hypervisc_strength: float = 0.038,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """O(1)-VRAM backward ETD2RK discrete adjoint returning (cov_pratt_cooling, cov_kapusta_fdt, g0_batch)."""
    k_obs = w_q_batch.shape[0]
    grid_s = bg_traj.shape[1:4]
    nx, ny, neta = grid_s
    lx, ly, leta = box_lengths
    dV = (lx / nx) * (ly / ny) * (leta / neta)

    kx, ky, keta, mask = make_spectral_wavenumbers_and_filter(
        grid_s, box_lengths, False, hypervisc_strength=hypervisc_strength, dtype=bg_traj.dtype
    )
    z3 = jnp.zeros((k_obs,) + grid_s + (3,), dtype=bg_traj.dtype)
    vm_filt = jax.vmap(lambda f: spectral_filter_field(f, mask))
    g_term = vm_filt(jnp.concatenate([w_q_batch[..., None], z3], axis=-1))
    zero_psi = jnp.zeros(grid_s + (4,), dtype=bg_traj.dtype)
    cov0 = jnp.zeros((k_obs, k_obs), dtype=bg_traj.dtype)

    def tf_fields(phi_s, t_s):
        return _charge_transport_fields(
            eos, phi_s, t_s, two_pi_T_Dq, c_tau_q, s_over_nch, gamma_q, T_cut, omega_mode, omega_const
        )

    def single_step(psi, t0, t1, bg0, bg1):
        dt = t1 - t0
        Xq0, _, _, tq0, kq0, gm0, vx0, vy0, ve0, _ = tf_fields(bg0, t0)
        Xq1, _, _, tq1, kq1, gm1, vx1, vy1, ve1, _ = tf_fields(bg1, t1)
        r0 = 1.0 / (gm0 * tq0)
        D0 = jnp.stack([jnp.zeros_like(r0), r0, r0, r0], axis=-1)
        E, p1, p2 = _etd_phi12(D0 * dt)
        rhs0 = _charge_diffusion_rhs(psi, t0, Xq0, tq0, kq0, gm0, vx0, vy0, ve0, kx, ky, keta, mask)
        N0 = rhs0 + D0 * psi
        psi_s = spectral_filter_field(E * psi + dt * p1 * N0, mask)
        rhs1 = _charge_diffusion_rhs(psi_s, t1, Xq1, tq1, kq1, gm1, vx1, vy1, ve1, kx, ky, keta, mask)
        N1 = rhs1 + D0 * psi_s
        return spectral_filter_field(psi_s + dt * p2 * (N1 - N0), mask)

    def div_vX(Xq_f, vx_f, vy_f, ve_f, t_s):
        fx = jnp.fft.rfftn(vx_f * Xq_f, axes=(0, 1, 2)) * mask
        fy = jnp.fft.rfftn(vy_f * Xq_f, axes=(0, 1, 2)) * mask
        fe = jnp.fft.rfftn((ve_f / t_s) * Xq_f, axes=(0, 1, 2)) * mask
        return (
            jnp.fft.irfftn(1j * kx * fx, s=grid_s, axes=(0, 1, 2))
            + jnp.fft.irfftn(1j * ky * fy, s=grid_s, axes=(0, 1, 2))
            + jnp.fft.irfftn(1j * keta * fe, s=grid_s, axes=(0, 1, 2))
        )

    def bstep(carry, rev_data):
        g_next, c_pratt, c_kap = carry
        t0, t1, bg0, bg1 = rev_data
        dt = t1 - t0
        tm = 0.5 * (t0 + t1)
        bgm = 0.5 * (bg0 + bg1)

        _, vjp_fn = jax.vjp(lambda p: single_step(p, t0, t1, bg0, bg1), zero_psi)
        g_prev = jax.vmap(lambda w: vjp_fn(w)[0])(g_next)

        Xq0, _, _, tq0, kq0, gm0, _, _, _, _ = tf_fields(bg0, t0)
        Xq1, _, _, tq1, kq1, gm1, _, _, _, _ = tf_fields(bg1, t1)
        Xqm, _, _, tqm, kqm, gmm, vxm, vym, vem, _ = tf_fields(bgm, tm)

        dXq = ((Xq1 - Xq0) + dt * div_vX(Xqm, vxm, vym, vem, tm)) / dV
        Wj0 = kq0 / (t0 * gm0 * tq0 * dV)
        Wj1 = kq1 / (t1 * gm1 * tq1 * dV)
        Wjm = kqm / (tm * gmm * tqm * dV)
        dWj = (Wj1 - Wj0) + dt * div_vX(Wjm, vxm, vym, vem, tm)

        gQn = g_next[..., 0].reshape(k_obs, -1)
        gQp = g_prev[..., 0].reshape(k_obs, -1)
        gjn = g_next[..., 1:4].reshape(k_obs, -1, 3)
        gjp = g_prev[..., 1:4].reshape(k_obs, -1, 3)
        step_pratt = -0.5 * (
            jnp.einsum("kp,p,lp->kl", gQn, dXq.reshape(-1), gQn)
            + jnp.einsum("kp,p,lp->kl", gQp, dXq.reshape(-1), gQp)
            + jnp.einsum("kpc,p,lpc->kl", gjn, dWj.reshape(-1), gjn)
            + jnp.einsum("kpc,p,lpc->kl", gjp, dWj.reshape(-1), gjp)
        )

        var_j = (2.0 * kqm * dt) / (tm * (gmm ** 2) * (tqm ** 2) * dV)
        gjm = 0.5 * (gjn + gjp)
        step_kap = jnp.einsum("kpc,p,lpc->kl", gjm, var_j.reshape(-1), gjm)
        return (g_prev, c_pratt + step_pratt, c_kap + step_kap), None

    bg_full = jnp.broadcast_to(bg_traj, (tau_grid.shape[0],) + grid_s + (10,))
    revs = (tau_grid[:-1][::-1], tau_grid[1:][::-1], bg_full[:-1][::-1], bg_full[1:][::-1])
    (g0_raw, cov_p, cov_k), _ = jax.lax.scan(bstep, (g_term, cov0, cov0), revs)
    return 0.5 * (cov_p + cov_p.T), 0.5 * (cov_k + cov_k.T), vm_filt(g0_raw)


@jax.jit
def _cell_nch_total_and_accepted(
    eos: TransportEOS,
    phi_prim: jax.Array,
    eta_s_cell: jax.Array,
    eta_cuts: jax.Array,
    pt_min_fm: float,
    pt_max_fm: float,
    T_kin_fm: float,
) -> tuple[jax.Array, jax.Array]:
    """Return (n_ch_4pi, n_ch_acc_per_cut) for one 3D freeze-out fluid cell at kinetic freeze-out T_kin."""
    dtype = phi_prim.dtype
    eps = eos.regularize_eps(phi_prim[0])
    T_ch = eos.temperature(eps)
    T = jnp.where(T_kin_fm > 0.0, jnp.minimum(T_ch, T_kin_fm), T_ch)
    T_chem_cap = 0.160 / HBARC_GEV_FM
    bst = jnp.where(T_kin_fm > 0.0, jnp.maximum(jnp.minimum(T_ch, T_chem_cap) / T, 1.0), 1.0)
    u_sp = jnp.stack([bst * phi_prim[1], bst * phi_prim[2], phi_prim[3]])
    Pi, pi_c = phi_prim[4], phi_prim[5:10]
    p0 = eos.pressure(eps)
    w0, cs2 = eps + p0, eos.cs2(eps)
    gamma = jnp.sqrt(1.0 + jnp.sum(u_sp * u_sp))
    lam_up, _ = canonical_lorentz_boost(u_sp)
    pi_tet = lam_up @ coeffs_to_shear_3x3(pi_c) @ lam_up.T
    beta_Pi = jnp.maximum(eos.zeta(eps) / eos.tau_Pi(eps), (1.0 / 15.0) * w0)

    gl_x = jnp.asarray(_GL16_X, dtype=dtype)
    gl_w = jnp.asarray(_GL16_W, dtype=dtype)
    phi_n = jnp.linspace(0.0, 2.0 * jnp.pi, 16, endpoint=False, dtype=dtype)[None, None, :]
    dphi = 2.0 * jnp.pi / 16.0
    cp, sp = jnp.cos(phi_n), jnp.sin(phi_n)

    # 1. Exact 4pi charged multiplicity density via dy = y - eta_s in [-4.5, 4.5], p_T in [0.005, 6.0] GeV/c
    pt4_hi = 6.0 / HBARC_GEV_FM
    pt4 = (0.5 * pt4_hi * (gl_x + 1.0))[:, None, None]
    pt4_w = (0.5 * pt4_hi * gl_w)[:, None, None]
    dy4 = (4.5 * gl_x)[None, :, None]
    dy4_w = (4.5 * gl_w)[None, :, None]

    # 2. Accepted p_T nodes in [pt_min_fm, pt_max_fm]
    pta = (0.5 * (pt_max_fm - pt_min_fm) * gl_x + 0.5 * (pt_max_fm + pt_min_fm))[:, None, None]
    pta_w = (0.5 * (pt_max_fm - pt_min_fm) * gl_w)[:, None, None]

    def eval_f(m_fm, g_eff, pt_g, dy_g):
        m_T = jnp.sqrt(pt_g ** 2 + m_fm ** 2)
        p_tau = m_T * jnp.cosh(dy_g) + 0.0 * cp
        p_x, p_y = pt_g * cp + 0.0 * p_tau, pt_g * sp + 0.0 * p_tau
        p_eta = m_T * jnp.sinh(dy_g) + 0.0 * cp
        E_lrf = jnp.maximum(gamma * p_tau - u_sp[0] * p_x - u_sp[1] * p_y - u_sp[2] * p_eta, 1e-12)
        f0 = (g_eff / ((2.0 * jnp.pi) ** 3)) * jnp.exp(-E_lrf / T)
        p_cov = jnp.stack([-p_tau, p_x, p_y, p_eta], axis=-1)
        df_s = jnp.einsum("...a,ab,...b->...", p_cov, pi_tet, p_cov) / (2.0 * w0 * (T ** 2))
        df_b = (Pi / beta_Pi) * ((1.0 / 3.0 - cs2) * (E_lrf / T) - (m_fm ** 2) / (3.0 * T * E_lrf))
        return p_tau * f0 * jnp.maximum(1.0 + jnp.clip(df_s + df_b, -0.9, 1.5), 0.0)

    n_4pi = jnp.asarray(0.0, dtype=dtype)
    for m_fm, g_eff in zip(_SPECIES_MASS_FM, _SPECIES_G_EFF):
        n_4pi = n_4pi + jnp.sum(pt4_w * dy4_w * dphi * pt4 * eval_f(m_fm, g_eff, pt4, dy4))

    def one_cut(ecut):
        et_n = (ecut * gl_x)[None, :, None]
        et_w = (ecut * gl_w)[None, :, None]
        pz = pta * jnp.sinh(et_n)
        pm = pta * jnp.cosh(et_n)
        acc = jnp.asarray(0.0, dtype=dtype)
        for m_fm, g_eff in zip(_SPECIES_MASS_FM, _SPECIES_G_EFF):
            El = jnp.sqrt(pm ** 2 + m_fm ** 2)
            yp = jnp.arctanh(jnp.clip(pz / El, -0.999999, 0.999999))
            jac = pm / El
            acc = acc + jnp.sum(pta_w * et_w * dphi * jac * pta * eval_f(m_fm, g_eff, pta, yp - eta_s_cell))
        return acc

    return jnp.maximum(n_4pi, 1e-14), jax.vmap(one_cut)(eta_cuts)


def compute_3d_electric_charge_d_measure(
    eos: TransportEOS,
    bg_traj: jax.Array,
    tau_grid: jax.Array,
    box_lengths: tuple[float, float, float],
    eta_cuts: np.ndarray | tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5),
    pt_window_gev: tuple[float, float] = (0.20, 5.00),
    two_pi_T_Dq: float = 2.0,
    c_tau_q: float = 2.0,
    sigma0_q_eta: float = 0.50,
    sigma0_perp_fm: float = 0.55,
    gamma_q: float = 1.67,
    T_freezeout_cut: float = 0.69,
    T_kin_mev: float = 95.0,
    omega_mode: str = "lqcd",
    omega_const: float = 0.36,
    hypervisc_strength: float = 0.038,
    precomputed_acceptance: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, np.ndarray | float]:
    """Compute (3+1)D net-electric-charge D(Delta eta) and ALICE D^corr(Delta eta) via Pratt & Kapusta-FDT adjoints."""
    dtype = bg_traj.dtype
    nx, ny, neta = bg_traj.shape[1:4]
    lx, ly, leta = box_lengths
    dx, dy, deta = lx / nx, ly / ny, leta / neta
    dV = dx * dy * deta
    tau0, tauf = float(tau_grid[0]), float(tau_grid[-1])

    phi_f = bg_traj[-1]
    T_f = eos.temperature(phi_f[..., 0])
    act_f = 0.5 * (1.0 + jnp.tanh((T_f - T_freezeout_cut) / 0.01))
    gam_f = jnp.sqrt(1.0 + jnp.sum(phi_f[..., 1:4] ** 2, axis=-1))

    if precomputed_acceptance is None:
        ecuts_j = jnp.asarray(eta_cuts, dtype=dtype)
        pt_lo, pt_hi = pt_window_gev[0] / HBARC_GEV_FM, pt_window_gev[1] / HBARC_GEV_FM
        eta_1d = jnp.linspace(-0.5 * leta, 0.5 * leta, neta, endpoint=False, dtype=dtype)
        eta_3d = jnp.broadcast_to(eta_1d[None, None, :], (nx, ny, neta))
        T_kin_fm = (T_kin_mev * 1e-3) / HBARC_GEV_FM
        n4_fl, nacc_fl = jax.lax.map(
            lambda a: _cell_nch_total_and_accepted(eos, a[0], a[1], ecuts_j, pt_lo, pt_hi, T_kin_fm),
            (phi_f.reshape(-1, 10), eta_3d.reshape(-1)),
            batch_size=512,
        )
        n4_3d = np.asarray(n4_fl.reshape(nx, ny, neta), dtype=np.float64)
        p_acc_4d = np.clip(
            np.asarray(jnp.transpose(nacc_fl, (1, 0)).reshape(len(eta_cuts), nx, ny, neta), dtype=np.float64)
            / np.maximum(n4_3d[None, ...], 1e-14),
            0.0,
            1.0,
        )
    else:
        n4_3d, p_acc_4d = precomputed_acceptance
    act_f_np = np.asarray(act_f, dtype=np.float64)
    nch_cell = tauf * dV * act_f_np * n4_3d
    N_ch_tot = float(np.sum(nch_cell))
    S_tot = float(tauf * dV * jnp.sum(act_f * gam_f * eos.entropy_density(eos.regularize_eps(phi_f[..., 0]))))
    s_over_nch = max(S_tot / max(N_ch_tot, 1e-8), 1.0)

    p_eff_4d = act_f_np[None, ...] * p_acc_4d
    w_q_batch = jnp.asarray(dV * p_eff_4d, dtype=dtype)
    cov_pratt, cov_kap, g0_batch = adjoint_charge_diffusion_variances(
        eos, bg_traj, tau_grid, w_q_batch, box_lengths,
        two_pi_T_Dq=two_pi_T_Dq, c_tau_q=c_tau_q, s_over_nch=s_over_nch,
        gamma_q=gamma_q, T_cut=T_freezeout_cut, omega_mode=omega_mode,
        omega_const=omega_const, hypervisc_strength=hypervisc_strength,
    )

    Xq0, _, _, tq0, kq0, gm0, _, _, _, act0 = _charge_transport_fields(
        eos, bg_traj[0], jnp.asarray(tau0, dtype=dtype), two_pi_T_Dq, c_tau_q,
        s_over_nch, gamma_q, T_freezeout_cut, omega_mode, omega_const,
    )
    Xqf, _, _, _, _, _, _, _, _, _ = _charge_transport_fields(
        eos, phi_f, jnp.asarray(tauf, dtype=dtype), two_pi_T_Dq, c_tau_q,
        s_over_nch, gamma_q, T_freezeout_cut, omega_mode, omega_const,
    )
    Xq0_np = np.asarray(Xq0, dtype=np.float64) * dV
    Xq0_bal_np = np.asarray(act0 * Xq0, dtype=np.float64) * dV
    Xqf_np = np.asarray(Xqf, dtype=np.float64) * dV

    # Sinkhorn-balanced real-space Gaussian initial conservation kernel C_QQ^0(tau_0): strictly non-negative W >= 0
    # so C_QQ^0 is symmetric, negative-definite, and satisfies sum_{x2} C_QQ^0(x1, x2) == -Xq0_bal(x1) exactly!
    def _periodic_gauss_1d(n_pts: int, L_box: float, sig: float) -> np.ndarray:
        if sig > 50.0:
            return np.ones((n_pts, n_pts), dtype=np.float64)
        c = np.linspace(-0.5 * L_box, 0.5 * L_box, n_pts, endpoint=False, dtype=np.float64)
        diff = c[:, None] - c[None, :]
        diff = diff - L_box * np.round(diff / L_box)
        return np.exp(-0.5 * (diff / max(sig, 1e-4)) ** 2)

    K_x = _periodic_gauss_1d(nx, lx, sigma0_perp_fm)
    K_y = _periodic_gauss_1d(ny, ly, sigma0_perp_fm)
    K_eta = _periodic_gauss_1d(neta, leta, sigma0_q_eta)

    def smooth_W(arr3d: np.ndarray) -> np.ndarray:
        t1 = np.tensordot(K_x, arr3d, axes=([1], [0]))
        t2 = np.tensordot(t1, K_y, axes=([1], [1])).transpose(0, 2, 1)
        return np.tensordot(t2, K_eta, axes=([2], [1]))

    u_sk = np.sqrt(np.maximum(Xq0_bal_np, 0.0))
    for _ in range(12):
        u_sk = np.where(Xq0_bal_np > 1e-14, np.sqrt(u_sk * Xq0_bal_np / np.maximum(smooth_W(u_sk), 1e-30)), 0.0)

    g0_np = np.asarray(g0_batch, dtype=np.float64)
    g0_Q = g0_np[..., 0] / dV  # dimensionless propagated acceptance weight in [0, 1]
    ug = u_sk[None, ...] * g0_Q
    ug_sm = np.stack([smooth_W(ug[k]) for k in range(len(eta_cuts))], axis=0)
    k2_init_bal = -np.sum(ug * ug_sm, axis=(1, 2, 3))

    # Diagonal variances for Pratt (tau_f local) and Kapusta-FDT (tau_0 eq + FDT integral)
    _, _, _, mask_f = make_spectral_wavenumbers_and_filter(
        (nx, ny, neta), box_lengths, False, hypervisc_strength=hypervisc_strength, dtype=dtype
    )
    p_filt_4d = np.asarray(jax.vmap(lambda f: spectral_filter_field(f, mask_f))(w_q_batch / dV), dtype=np.float64)
    N_acc = np.sum(nch_cell[None, ...] * p_acc_4d, axis=(1, 2, 3))
    k2_binom = N_acc - np.sum((tauf * dV * n4_3d)[None, ...] * (p_filt_4d ** 2), axis=(1, 2, 3))
    k2_local_f = np.sum(Xqf_np[None, ...] * (p_filt_4d ** 2), axis=(1, 2, 3))
    k2_pratt = k2_binom + k2_local_f + k2_init_bal + np.diag(np.asarray(cov_pratt, dtype=np.float64))

    var_j0 = np.asarray(kq0 / (tau0 * gm0 * tq0 * dV), dtype=np.float64)
    k2_eq0 = np.sum(Xq0_np[None, ...] * (g0_Q ** 2), axis=(1, 2, 3)) + np.sum(
        var_j0[None, ..., None] * (g0_np[..., 1:4] ** 2), axis=(1, 2, 3, 4)
    )
    k2_kapusta = k2_binom + k2_eq0 + k2_init_bal + np.diag(np.asarray(cov_kap, dtype=np.float64))

    mean_p = N_acc / max(N_ch_tot, 1e-12)
    D_pratt = 4.0 * k2_pratt / np.maximum(N_acc, 1e-12)
    D_kap = 4.0 * k2_kapusta / np.maximum(N_acc, 1e-12)
    D_corr_pratt = 0.5 * ((D_pratt + 4.0 * mean_p) + D_pratt / np.maximum(1.0 - mean_p, 1e-6))
    D_corr_kap = 0.5 * ((D_kap + 4.0 * mean_p) + D_kap / np.maximum(1.0 - mean_p, 1e-6))

    return {
        "eta_cut": np.asarray(eta_cuts, dtype=np.float64),
        "delta_eta": 2.0 * np.asarray(eta_cuts, dtype=np.float64),
        "mean_p": mean_p,
        "N_ch_acc": N_acc,
        "N_ch_tot": N_ch_tot,
        "s_over_nch": s_over_nch,
        "D_pratt": D_pratt,
        "D_corr_pratt": D_corr_pratt,
        "D_kapusta": D_kap,
        "D_corr_kapusta": D_corr_kap,
        "k2_pratt": k2_pratt,
        "k2_kapusta": k2_kapusta,
        "acceptance_cache": (n4_3d, p_acc_4d),
    }



def compute_two_gaussian_d_measure(
    eos: TransportEOS,
    phi_freezeout_3d: jax.Array,
    tau_f: float,
    box_lengths: tuple[float, float, float],
    eta_cuts: np.ndarray | tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5),
    pt_window_gev: tuple[float, float] = (0.20, 5.00),
    omega_qgp: float = 0.42,
    omega_hg: float = 1.10,
    sigma_wide_eta: float = 3.17,
    sigma_narrow_eta: float = 0.52,
    gamma_q: float = 1.67,
    T_freezeout_cut: float = 0.69,
    T_kin_mev: float = 95.0,
    precomputed_acceptance: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, np.ndarray | float]:
    """Analytic Two-Gaussian (wide QGP wave + narrow HRG/crossover wave) D(Delta eta) model.

    Combines an early quark-gas balancing wave of weight omega_1 = omega_qgp and wide rapidity spread
    sigma_1 = sigma_wide_eta with a late crossover/HRG wave of weight omega_2 = omega_hg - omega_qgp
    and narrow spread sigma_2 = sigma_narrow_eta, so local freeze-out susceptibility equals omega_hg
    while global 4pi charge conservation holds identically.
    """
    dtype = phi_freezeout_3d.dtype
    nx, ny, neta = phi_freezeout_3d.shape[:3]
    lx, ly, leta = box_lengths
    dV = (lx / nx) * (ly / ny) * (leta / neta)
    act_f = np.asarray(0.5 * (1.0 + jnp.tanh((eos.temperature(phi_freezeout_3d[..., 0]) - T_freezeout_cut) / 0.01)), dtype=np.float64)

    if precomputed_acceptance is None:
        ecuts_j = jnp.asarray(eta_cuts, dtype=dtype)
        pt_lo, pt_hi = pt_window_gev[0] / HBARC_GEV_FM, pt_window_gev[1] / HBARC_GEV_FM
        eta_3d = jnp.broadcast_to(jnp.linspace(-0.5 * leta, 0.5 * leta, neta, endpoint=False, dtype=dtype)[None, None, :], (nx, ny, neta))
        n4_fl, nacc_fl = jax.lax.map(
            lambda a: _cell_nch_total_and_accepted(eos, a[0], a[1], ecuts_j, pt_lo, pt_hi, (T_kin_mev * 1e-3) / HBARC_GEV_FM),
            (phi_freezeout_3d.reshape(-1, 10), eta_3d.reshape(-1)), batch_size=512,
        )
        n4_3d = np.asarray(n4_fl.reshape(nx, ny, neta), dtype=np.float64)
        p_acc_4d = np.clip(np.asarray(jnp.transpose(nacc_fl, (1, 0)).reshape(len(eta_cuts), nx, ny, neta), dtype=np.float64) / np.maximum(n4_3d[None, ...], 1e-14), 0.0, 1.0)
    else:
        n4_3d, p_acc_4d = precomputed_acceptance

    n_cell = float(tau_f) * dV * act_f * n4_3d
    N_tot = max(float(np.sum(n_cell)), 1e-12)
    rho_eta = np.sum(n_cell, axis=(0, 1))
    p_1d = np.sum(n_cell[None, ...] * p_acc_4d, axis=(1, 2)) / np.maximum(rho_eta[None, :], 1e-14)
    mp = np.sum(rho_eta[None, :] * p_1d, axis=1) / N_tot
    mp2 = np.sum(rho_eta[None, :] * (p_1d ** 2), axis=1) / N_tot
    eta_1d = np.linspace(-0.5 * leta, 0.5 * leta, neta, endpoint=False, dtype=np.float64)

    def pair_moment(sig_eta: float) -> np.ndarray:
        if sig_eta < 1e-4:
            return mp2
        diff = eta_1d[:, None] - eta_1d[None, :]
        diff = diff - leta * np.round(diff / leta)
        K = np.ones((neta, neta), dtype=np.float64) if sig_eta > 50.0 else np.exp(-0.5 * (diff / sig_eta) ** 2)
        u = np.sqrt(np.maximum(rho_eta, 0.0))
        for _ in range(15):
            u = np.where(rho_eta > 1e-12, np.sqrt(u * rho_eta / np.maximum(K @ u, 1e-30)), 0.0)
        up = u[None, :] * p_1d
        return np.sum(up * (up @ K), axis=1) / N_tot

    w1, w2 = float(omega_qgp), float(omega_hg - omega_qgp)
    D = 4.0 * (1.0 - (1.0 - omega_hg / gamma_q) * (mp2 / np.maximum(mp, 1e-12))
               - (w1 / gamma_q) * (pair_moment(sigma_wide_eta) / np.maximum(mp, 1e-12))
               - (w2 / gamma_q) * (pair_moment(sigma_narrow_eta) / np.maximum(mp, 1e-12)))
    D_corr = 0.5 * ((D + 4.0 * mp) + D / np.maximum(1.0 - mp, 1e-6))
    return {"eta_cut": np.asarray(eta_cuts, dtype=np.float64), "delta_eta": 2.0 * np.asarray(eta_cuts, dtype=np.float64),
            "mean_p": mp, "D_two_gauss": D, "D_corr_two_gauss": D_corr}
