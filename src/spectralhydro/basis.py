"""Orthonormal Milne tetrad tensor basis, Lorentz boosts, and azimuthal rotations.

Cartesian Milne state ordering (10 unconstrained real components):
    0: delta_eps   (energy density perturbation)
    1: g_x         (momentum density delta T^{\\hat{\\tau}\\hat{x}}, or u^x in nonlinear state)
    2: g_y         (momentum density delta T^{\\hat{\\tau}\\hat{y}}, or u^y in nonlinear state)
    3: g_eta       (momentum density delta T^{\\hat{\\tau}\\hat{\\eta}}, or u^eta in nonlinear state)
    4: delta_Pi    (bulk viscous pressure perturbation)
    5: pi_0        (LRF shear component along T_0 = diag(-1, -1, 2) / sqrt(6)  [E_L])
    6: pi_1        (LRF shear component along T_1 = diag(1, -1, 0) / sqrt(2)   [xx - yy])
    7: pi_2        (LRF shear component along T_2 = (e_x e_eta + e_eta e_x)/sqrt(2))
    8: pi_3        (LRF shear component along T_3 = (e_x e_y + e_y e_x)/sqrt(2))
    9: pi_4        (LRF shear component along T_4 = (e_y e_eta + e_eta e_y)/sqrt(2))

Aligned cylindrical parity-split ordering (at azimuthal wavevector angle phi_k):
    Even block (7): [delta_eps, g_par, g_eta, delta_Pi, pi_L, pi_plus, pi_par_eta]
    Odd block  (3): [g_perp, pi_par_perp, pi_eta_perp]
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def get_traceless_basis() -> jax.Array:
    """Return the 5 orthonormal symmetric traceless 3x3 basis matrices T_A (shape (5, 3, 3)).

    Satisfies Tr(T_A @ T_B) = delta_{AB}, Tr(T_A) = 0, T_A^T = T_A.
    """
    inv_s6 = 1.0 / jnp.sqrt(6.0)
    inv_s2 = 1.0 / jnp.sqrt(2.0)

    t0 = jnp.array(
        [[-inv_s6, 0.0, 0.0], [0.0, -inv_s6, 0.0], [0.0, 0.0, 2.0 * inv_s6]]
    )
    t1 = jnp.array([[inv_s2, 0.0, 0.0], [0.0, -inv_s2, 0.0], [0.0, 0.0, 0.0]])
    t2 = jnp.array([[0.0, 0.0, inv_s2], [0.0, 0.0, 0.0], [inv_s2, 0.0, 0.0]])
    t3 = jnp.array([[0.0, inv_s2, 0.0], [inv_s2, 0.0, 0.0], [0.0, 0.0, 0.0]])
    t4 = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, inv_s2], [0.0, inv_s2, 0.0]])
    return jnp.stack([t0, t1, t2, t3, t4], axis=0)


def coeffs_to_shear_3x3(pi_coeffs: jax.Array) -> jax.Array:
    """Convert 5 orthonormal basis coefficients (..., 5) to 3x3 LRF shear tensor (..., 3, 3)."""
    basis = get_traceless_basis().astype(pi_coeffs.dtype)
    return jnp.einsum("...a,aij->...ij", pi_coeffs, basis)


def shear_3x3_to_coeffs(pi_3x3: jax.Array) -> jax.Array:
    """Project any 3x3 matrix (..., 3, 3) onto the 5 symmetric traceless basis coefficients (..., 5)."""
    basis = get_traceless_basis().astype(pi_3x3.dtype)
    return jnp.einsum("...ij,aij->...a", pi_3x3, basis)


def canonical_lorentz_boost(u_spatial: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return canonical boost matrices (Lambda_up, Lambda_inv_proj) for 3-part of 4-velocity u^i.

    Args:
        u_spatial: Spatial Milne tetrad components u^{\\hat{i}}, shape (..., 3).

    Returns:
        Lambda_spatial_to_tetrad: shape (..., 4, 3), maps LRF spatial index \\tilde{k} in {0,1,2}
            to Milne tetrad index \\hat{a} in {0,1,2,3}, i.e. Lambda^{\\hat{a}}_{\\ \\tilde{k}}.
        Lambda_tetrad_to_spatial: shape (..., 3, 4), maps Milne tetrad index \\hat{a}
            to LRF spatial index \\tilde{i}, i.e. Lambda_{\\hat{a}}^{\\ \\tilde{i}} = eta_{\\hat{a}\\hat{c}} Lambda^{\\hat{c}\\tilde{i}}.
            Satisfies Lambda_tetrad_to_spatial @ u^{\\hat{a}} = 0 and
            Lambda_tetrad_to_spatial @ Lambda_spatial_to_tetrad = I_3.
    """
    u2 = jnp.sum(u_spatial * u_spatial, axis=-1, keepdims=True)
    gamma = jnp.sqrt(1.0 + u2)  # (..., 1)
    denom = 1.0 + gamma  # >= 2 everywhere, C^infty smooth at u = 0

    eye3 = jnp.eye(3, dtype=u_spatial.dtype)
    # Spatial block: delta^i_k + u^i u_k / (1 + gamma)
    uu = u_spatial[..., :, None] * u_spatial[..., None, :]
    spatial_block = eye3 + uu / denom[..., None]  # (..., 3, 3)

    # Lambda^{\hat{\tau}}_{\ \tilde{k}} = u_k, shape (..., 1, 3)
    tau_row = u_spatial[..., None, :]
    lambda_up = jnp.concatenate([tau_row, spatial_block], axis=-2)  # (..., 4, 3)

    # Lambda_{\hat{\tau}}^{\ \tilde{i}} = -u^i, shape (..., 3, 1)
    tau_col = -u_spatial[..., :, None]
    lambda_proj = jnp.concatenate([tau_col, spatial_block], axis=-1)  # (..., 3, 4)
    return lambda_up, lambda_proj


def azimuthal_rotation_matrix(phi_k: jax.Array, dtype=jnp.float64) -> jax.Array:
    """Build orthogonal 10x10 matrix R(phi_k) mapping Phi_cart -> (Phi_even (7), Phi_odd (3)).

    Args:
        phi_k: Azimuthal angle atan2(k_y, k_x) of shape (...).
        dtype: Output dtype.

    Returns:
        R of shape (..., 10, 10) with R @ R^T = I_10.
    """
    phi_k = jnp.asarray(phi_k)
    c1 = jnp.cos(phi_k)
    s1 = jnp.sin(phi_k)
    c2 = jnp.cos(2.0 * phi_k)
    s2 = jnp.sin(2.0 * phi_k)
    z = jnp.zeros_like(c1)
    o = jnp.ones_like(c1)

    # Rows 0..6: Even block [delta_eps, g_par, g_eta, delta_Pi, pi_L, pi_plus, pi_par_eta]
    # Rows 7..9: Odd block  [g_perp, pi_par_perp, pi_eta_perp]
    # Columns:   Cart       [delta_eps(0), g_x(1), g_y(2), g_eta(3), delta_Pi(4),
    #                        pi_0(5), pi_1(6), pi_2(7), pi_3(8), pi_4(9)]
    rows = [
        jnp.stack([o, z, z, z, z, z, z, z, z, z], axis=-1),       # 0: delta_eps
        jnp.stack([z, c1, s1, z, z, z, z, z, z, z], axis=-1),     # 1: g_par
        jnp.stack([z, z, z, o, z, z, z, z, z, z], axis=-1),       # 2: g_eta
        jnp.stack([z, z, z, z, o, z, z, z, z, z], axis=-1),       # 3: delta_Pi
        jnp.stack([z, z, z, z, z, o, z, z, z, z], axis=-1),       # 4: pi_L
        jnp.stack([z, z, z, z, z, z, c2, z, s2, z], axis=-1),     # 5: pi_plus
        jnp.stack([z, z, z, z, z, z, z, c1, z, s1], axis=-1),     # 6: pi_par_eta
        jnp.stack([z, -s1, c1, z, z, z, z, z, z, z], axis=-1),    # 7: g_perp
        jnp.stack([z, z, z, z, z, z, -s2, z, c2, z], axis=-1),    # 8: pi_par_perp
        jnp.stack([z, z, z, z, z, z, z, -s1, z, c1], axis=-1),    # 9: pi_eta_perp
    ]
    return jnp.stack(rows, axis=-2).astype(dtype)
