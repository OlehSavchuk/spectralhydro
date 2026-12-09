"""Equation of State (EOS) and Israel-Stewart transport coefficients in JAX.

Units convention:
    Natural relativistic heavy-ion units with hbar = c = k_B = 1:
    - Length / time tau in fm (or fm/c)
    - Temperature T in fm^-1 (1 GeV ≈ 5.06773 fm^-1, so T = 0.3 GeV ≈ 1.52 fm^-1)
    - Energy density eps, pressure p, shear stress pi in fm^-4
"""

from __future__ import annotations

from dataclasses import dataclass
import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class TransportEOS:
    """Smooth, differentiable relativistic EOS + 2nd-order Israel-Stewart transport.

    Supports both ideal/conformal QGP defaults (p = eps/3, zeta = 0, delta_pipi = 4/3 tau_pi)
    and non-conformal parameterized speed of sound / bulk viscosity peaks while keeping
    smooth vacuum regularization so autodiff (`jax.jvp` / `jax.vjp`) never produces NaNs.

    Attributes:
        g_dof: Effective massless degrees of freedom (e.g. 47.5 for 3-flavor QGP,
            so eps(T) = (pi^2 / 30) * g_dof * T^4).
        cs2_val: Constant squared speed of sound c_s^2 (default 1/3).
        eta_over_s: Specific shear viscosity eta / s (default 1 / (4*pi) ≈ 0.07958).
        c_tau_pi: Dimensionless shear relaxation constant tau_pi * T / (eta / s)
            (default 5.0 from relativistic kinetic theory / Denicol-Niemi-Molnar-Rischke).
        alpha_pipi: Ratio delta_pipi / tau_pi (default 4/3 for conformal Israel-Stewart;
            set 0.0 for minimal Israel-Stewart).
        zeta_over_s_max: Peak specific bulk viscosity zeta / s (default 0.0 for conformal;
            if > 0, uses a smooth Lorentzian peak around T_peak).
        T_peak: Peak temperature (in fm^-1) for bulk viscosity if zeta_over_s_max > 0.
        width_T: Width (in fm^-1) of bulk viscosity peak.
        c_tau_Pi: Dimensionless bulk relaxation constant tau_Pi * T (default 1.0).
        alpha_PiPi: Ratio delta_PiPi / tau_Pi (default 2/3).
        eps_reg: Smooth vacuum energy density floor (in fm^-4) preventing 0/0 in cold halo.
    """

    g_dof: float = 47.5
    cs2_val: float = 1.0 / 3.0
    eta_over_s: float = 1.0 / (4.0 * 3.141592653589793)
    c_tau_pi: float = 5.0
    alpha_pipi: float = 4.0 / 3.0
    zeta_over_s_max: float = 0.0
    T_peak: float = 0.90  # ~178 MeV in fm^-1
    width_T: float = 0.15
    c_tau_Pi: float = 1.0
    alpha_PiPi: float = 2.0 / 3.0
    eps_reg: float = 1e-6

    def regularize_eps(self, eps: jax.Array) -> jax.Array:
        """Smooth C^infty lower-bounded energy density eps >= eps_reg."""
        eps = jnp.asarray(eps)
        # Softplus transition of width 0.25 * eps_reg keeps eps strictly positive & smooth
        scale = 0.25 * self.eps_reg
        return self.eps_reg + scale * jax.nn.softplus((eps - self.eps_reg) / scale)

    def pressure(self, eps: jax.Array) -> jax.Array:
        """Equilibrium pressure p(eps)."""
        return self.cs2_val * eps

    def cs2(self, eps: jax.Array) -> jax.Array:
        """Squared speed of sound dp/deps."""
        return jnp.full_like( jnp.asarray(eps), self.cs2_val )

    def temperature(self, eps: jax.Array) -> jax.Array:
        """Temperature T(eps) in fm^-1."""
        eps_s = self.regularize_eps(eps)
        pref = (jnp.pi ** 2 / 30.0) * self.g_dof
        # For general constant cs2, T ~ eps^(cs2 / (1 + cs2)) reduces to eps^(1/4) at cs2=1/3
        exponent = self.cs2_val / (1.0 + self.cs2_val)
        return (eps_s / pref) ** exponent

    def entropy_density(self, eps: jax.Array) -> jax.Array:
        """Equilibrium entropy density s = (eps + p) / T in fm^-3."""
        eps_s = self.regularize_eps(eps)
        T = self.temperature(eps_s)
        return (1.0 + self.cs2_val) * eps_s / T

    def eta(self, eps: jax.Array) -> jax.Array:
        """Shear viscosity eta(eps) in fm^-3."""
        return self.eta_over_s * self.entropy_density(eps)

    def tau_pi(self, eps: jax.Array) -> jax.Array:
        """Shear relaxation time tau_pi(eps) in fm."""
        T = self.temperature(eps)
        tau_raw = jnp.maximum(self.c_tau_pi * self.eta_over_s, 1e-3) / T
        return tau_raw

    def delta_pipi(self, eps: jax.Array) -> jax.Array:
        """Second-order shear-expansion transport coefficient delta_pipi(eps)."""
        return self.alpha_pipi * self.tau_pi(eps)

    def zeta(self, eps: jax.Array) -> jax.Array:
        """Bulk viscosity zeta(eps) in fm^-3."""
        T = self.temperature(eps)
        s = self.entropy_density(eps)
        profile = 1.0 / (1.0 + ((T - self.T_peak) / self.width_T) ** 2)
        return self.zeta_over_s_max * profile * s

    def tau_Pi(self, eps: jax.Array) -> jax.Array:
        """Bulk relaxation time tau_Pi(eps) in fm."""
        T = self.temperature(eps)
        return jnp.maximum(self.c_tau_Pi, 1e-3) / T

    def delta_PiPi(self, eps: jax.Array) -> jax.Array:
        """Second-order bulk-expansion transport coefficient delta_PiPi(eps)."""
        return self.alpha_PiPi * self.tau_Pi(eps)


jax.tree_util.register_pytree_node(
    TransportEOS,
    lambda eos: (
        (
            eos.g_dof,
            eos.cs2_val,
            eos.eta_over_s,
            eos.c_tau_pi,
            eos.alpha_pipi,
            eos.zeta_over_s_max,
            eos.T_peak,
            eos.width_T,
            eos.c_tau_Pi,
            eos.alpha_PiPi,
            eos.eps_reg,
        ),
        None,
    ),
    lambda _, children: TransportEOS(*children),
)
