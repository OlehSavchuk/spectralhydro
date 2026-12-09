"""0th-order viscous Bjorken background evolution in Milne coordinates."""

from __future__ import annotations

from dataclasses import dataclass
import jax
import jax.numpy as jnp

from spectralhydro.eos import TransportEOS


@dataclass(frozen=True)
class BjorkenBackgroundTrajectory:
    """Precomputed viscous Bjorken background trajectory on tau_grid and Gauss-Legendre nodes.

    Attributes:
        tau: Proper-time grid of shape (N_tau,).
        eps: Energy density eps_0(tau) of shape (N_tau,).
        pi_L: Longitudinal shear stress pi_0^{\\hat{\\eta}\\hat{\\eta}}(tau) of shape (N_tau,).
        Pi: Bulk viscous pressure Pi_0(tau) of shape (N_tau,).
        tau_gl: 2-point Gauss-Legendre nodes per interval, shape (N_tau - 1, 2).
        eps_gl: Energy density at Gauss-Legendre nodes, shape (N_tau - 1, 2).
        pi_L_gl: Longitudinal shear stress at Gauss-Legendre nodes, shape (N_tau - 1, 2).
        Pi_gl: Bulk viscous pressure at Gauss-Legendre nodes, shape (N_tau - 1, 2).
    """

    tau: jax.Array
    eps: jax.Array
    pi_L: jax.Array
    Pi: jax.Array
    tau_gl: jax.Array
    eps_gl: jax.Array
    pi_L_gl: jax.Array
    Pi_gl: jax.Array


jax.tree_util.register_pytree_node(
    BjorkenBackgroundTrajectory,
    lambda b: ((b.tau, b.eps, b.pi_L, b.Pi, b.tau_gl, b.eps_gl, b.pi_L_gl, b.Pi_gl), None),
    lambda _, children: BjorkenBackgroundTrajectory(*children),
)


def bjorken_background_rhs(
    eos: TransportEOS, tau: jax.Array, state: jax.Array
) -> jax.Array:
    """RHS d/dtau (eps_0, pi_L, Pi_0) for 0th-order viscous Bjorken flow."""
    eps, pi_L, Pi = state[0], state[1], state[2]
    p = eos.pressure(eps)
    eta = eos.eta(eps)
    tau_pi = eos.tau_pi(eps)
    delta_pipi = eos.delta_pipi(eps)
    zeta = eos.zeta(eps)
    tau_Pi = eos.tau_Pi(eps)
    delta_PiPi = eos.delta_PiPi(eps)

    deps = -(eps + p + Pi + pi_L) / tau
    dpi_L = -((1.0 + delta_pipi / tau) * pi_L + (4.0 * eta) / (3.0 * tau)) / tau_pi
    dPi = -((1.0 + delta_PiPi / tau) * Pi + zeta / tau) / tau_Pi
    return jnp.stack([deps, dpi_L, dPi])


def _rk4_integrate_interval(
    eos: TransportEOS, y0: jax.Array, tau_start: jax.Array, tau_end: jax.Array, n_sub: int = 16
) -> jax.Array:
    """Integrate Bjorken background ODE from tau_start to tau_end using n_sub RK4 steps."""
    dt = (tau_end - tau_start) / n_sub

    def body(i, y):
        t = tau_start + i * dt
        k1 = bjorken_background_rhs(eos, t, y)
        k2 = bjorken_background_rhs(eos, t + 0.5 * dt, y + 0.5 * dt * k1)
        k3 = bjorken_background_rhs(eos, t + 0.5 * dt, y + 0.5 * dt * k2)
        k4 = bjorken_background_rhs(eos, t + dt, y + dt * k3)
        return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return jax.lax.fori_loop(0, n_sub, body, y0)


def solve_bjorken_background(
    eos: TransportEOS,
    tau_grid: jax.Array,
    eps0: float,
    pi_L0: float | None = None,
    Pi0: float = 0.0,
    n_sub: int = 16,
) -> BjorkenBackgroundTrajectory:
    """Integrate viscous Bjorken background across tau_grid and record 2-point Gauss nodes.

    Args:
        eos: TransportEOS instance.
        tau_grid: Strictly increasing 1D array of proper times tau in fm, shape (N_tau,).
        eps0: Initial energy density eps_0(tau_0) in fm^-4.
        pi_L0: Initial longitudinal shear stress pi_L(tau_0) in fm^-4. If None, defaults
            to 0.0 (chemical/thermal isotropic initialization; pass `"navier_stokes"`-equivalent
            value `-4 * eta0 / (3 * tau0)` if desired).
        Pi0: Initial bulk pressure Pi_0(tau_0) in fm^-4.
        n_sub: Number of RK4 substeps per interval.

    Returns:
        BjorkenBackgroundTrajectory evaluated at grid points and Gauss-Legendre nodes.
    """
    tau_grid = jnp.asarray(tau_grid)
    dtype = tau_grid.dtype
    if pi_L0 is None:
        pi_L0_val = jnp.asarray(0.0, dtype=dtype)
    else:
        pi_L0_val = jnp.asarray(pi_L0, dtype=dtype)

    y_init = jnp.stack(
        [
            jnp.asarray(eps0, dtype=dtype),
            pi_L0_val,
            jnp.asarray(Pi0, dtype=dtype),
        ]
    )

    c_minus = 0.5 - jnp.sqrt(3.0) / 6.0
    c_plus = 0.5 + jnp.sqrt(3.0) / 6.0

    def step_fn(y_curr, taus):
        t0, t1 = taus[0], taus[1]
        h = t1 - t0
        t_minus = t0 + c_minus * h
        t_plus = t0 + c_plus * h

        y_minus = _rk4_integrate_interval(eos, y_curr, t0, t_minus, n_sub=max(4, n_sub // 2))
        y_plus = _rk4_integrate_interval(eos, y_minus, t_minus, t_plus, n_sub=max(4, n_sub // 2))
        y_next = _rk4_integrate_interval(eos, y_plus, t_plus, t1, n_sub=max(4, n_sub // 2))
        return y_next, (y_next, jnp.stack([t_minus, t_plus]), jnp.stack([y_minus, y_plus]))

    tau_pairs = jnp.stack([tau_grid[:-1], tau_grid[1:]], axis=-1)
    _, (ys_next, tau_gl, ys_gl) = jax.lax.scan(step_fn, y_init, tau_pairs)
    ys_all = jnp.concatenate([y_init[None, :], ys_next], axis=0)

    return BjorkenBackgroundTrajectory(
        tau=tau_grid,
        eps=ys_all[:, 0],
        pi_L=ys_all[:, 1],
        Pi=ys_all[:, 2],
        tau_gl=tau_gl,
        eps_gl=ys_gl[:, :, 0],
        pi_L_gl=ys_gl[:, :, 1],
        Pi_gl=ys_gl[:, :, 2],
    )
