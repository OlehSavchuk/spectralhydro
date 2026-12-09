# `spectralhydro`

**GPU-Accelerated 3+1D Spectral Linearized Relativistic Israel-Stewart Hydrodynamics, Fluctuation Correlators, and Green's Functions in Milne Coordinates**

`spectralhydro` is a JAX (`cuFFT` + `cuBLAS` + automatic differentiation) solver for studying **3+1D linearized causal relativistic viscous hydrodynamics (Israel-Stewart / DNMR)** with **thermal fluctuations** and **retarded space-time Green's functions** $G_{ab}(\mathbf{x}_1, \mathbf{x}_2; \tau_1, \tau_2)$ in Milne coordinates $x^\mu = (\tau, x, y, \eta_s)$.

Computing and storing $G_{ab}(\mathbf{x}_1, \mathbf{x}_2; \tau_1, \tau_2)$ directly in real space on a 3D grid of $N = N_x N_y N_\eta$ cells and $10$ hydrodynamic fields scales as $\mathcal{O}((10N)^2 N_\tau^2)$ in memory (hundreds of petabytes at $64^3 \times 100$) and requires $10N \cdot N_\tau$ separate 3+1D PDE evolutions. `spectralhydro` eliminates this bottleneck across both **spatially homogeneous expanding backgrounds** (viscous Bjorken flow) and **spatially inhomogeneous 3+1D moving fireballs** $\Phi_0(\tau, x, y, \eta_s)$.

---

## Architecture Overview

```mermaid
flowchart TD
    EOS["TransportEOS (Differentiable EOS + Shear/Bulk IS Coefficients)"]
    EOS --> BG1["0th-Order Viscous Bjorken Background (eps_0, pi_L, Pi_0)(tau)"]
    EOS --> BG3["3+1D Inhomogeneous Nonlinear Fireball Phi_0(tau, x, y, eta_s)"]

    BG1 --> S1["Stage 1: Exact Milne Parity-Split Spectral Solver (7x7 Even + 3x3 Odd)"]
    S1 --> VL["4th-Order Magnus + Degree-12 Paterson-Stockmeyer Van Loan expm"]
    VL --> G1["Retarded Propagator G(tau_1, tau_2; k_perp, k_eta) & Lyapunov Correlator Sigma(tau)"]
    G1 --> FFT1["Azimuthal Rotation R(phi_k) + Batched 3D cuFFT -> Real Space G(dx, dy, deta)"]

    BG3 --> S2["Stage 2: 3+1D Pseudo-Spectral LRF Quasilinear Solver (cuFFT + ETD2RK)"]
    S2 --> JVP["Forward Linearized Propagator G * dPhi via Batched jax.jvp"]
    S2 --> VJP["Backward Adjoint Freeze-Out Propagator G^T * w via Batched jax.vjp"]
    JVP --> RSVD["IR-Filtered Randomized Low-Rank SVD: G(tau_f, tau_0) ≈ U_r S_r V_r^T"]
    VJP --> RSVD
```

---

## Mathematical Formulation & Method Description

### 1. Relativistic Israel-Stewart Hydrodynamics with Fluctuations

We use metric signature $g_{\mu\nu} = \mathrm{diag}(-1, 1, 1, \tau^2)$ in Milne coordinates $(\tau, x, y, \eta_s)$ ($t = \tau\cosh\eta_s$, $z = \tau\sinh\eta_s$, $\sqrt{-g} = \tau$) and work in the Landau frame ($u_\mu u^\mu = -1$, $u_\mu \pi^{\mu\nu} = 0$, $\pi^\mu_{\ \mu} = 0$):

$$T^{\mu\nu} = \epsilon u^\mu u^\nu + (p + \Pi)\Delta^{\mu\nu} + \pi^{\mu\nu}, \qquad D_\mu T^{\mu\nu} = 0$$

$$\tau_\pi \Delta^{\mu\nu}_{\alpha\beta} u^\lambda D_\lambda \pi^{\alpha\beta} + (1 + \delta_{\pi\pi}\theta)\pi^{\mu\nu} = -2\eta \sigma^{\mu\nu} + \xi^{\mu\nu}$$

$$\tau_\Pi u^\lambda D_\lambda \Pi + (1 + \delta_{\Pi\Pi}\theta)\Pi = -\zeta \theta + \xi_\Pi$$

where $\Delta^{\mu\nu} = g^{\mu\nu} + u^\mu u^\nu$, $\theta = D_\mu u^\mu$, $\sigma^{\mu\nu} = \Delta^{\mu\nu}_{\alpha\beta} D^\alpha u^\beta$, and $\Delta^{\mu\nu\alpha\beta} = \frac{1}{2}(\Delta^{\mu\alpha}\Delta^{\nu\beta} + \Delta^{\mu\beta}\Delta^{\nu\alpha}) - \frac{1}{3}\Delta^{\mu\nu}\Delta^{\alpha\beta}$.

By the relativistic Fluctuation-Dissipation Theorem (FDT), the covariant Gaussian white noises satisfy (including the Milne Jacobian $1/\sqrt{-g} = 1/\tau$):

$$\langle \xi^{\mu\nu}(x_1)\xi^{\alpha\beta}(x_2) \rangle = \frac{4\eta T}{\tau_1}\,\Delta^{\mu\nu\alpha\beta}\delta(\tau_1 - \tau_2)\delta^{(3)}(\mathbf{x}_1 - \mathbf{x}_2)$$

$$\langle \xi_\Pi(x_1)\xi_\Pi(x_2) \rangle = \frac{2\zeta T}{\tau_1}\,\delta(\tau_1 - \tau_2)\delta^{(3)}(\mathbf{x}_1 - \mathbf{x}_2)$$

---

### 2. Orthonormal Milne Tetrad & Local-Rest-Frame (LRF) Basis

To eliminate $\tau^{\pm 2}$ coordinate singularities, all tensors are projected onto the **orthonormal Milne tetrad** $(e_{\hat{\tau}}, e_{\hat{x}}, e_{\hat{y}}, e_{\hat{\eta}}) = (\partial_\tau, \partial_x, \partial_y, \frac{1}{\tau}\partial_{\eta_s})$, whose only non-vanishing Cartan spin-connection component is $\omega_{\hat{\eta}\ \hat{\tau}}^{\ \hat{\eta}} = \omega_{\hat{\eta}\ \hat{\eta}}^{\ \hat{\tau}} = \frac{1}{\tau}$.

For an arbitrary 3+1D moving background $u^{\hat{a}} = (\gamma, \mathbf{u})$ with $\gamma = \sqrt{1 + |\mathbf{u}|^2}$, enforcing $u_{\hat{a}}\pi^{\hat{a}\hat{b}} = 0$ and $\eta_{\hat{a}\hat{b}}\pi^{\hat{a}\hat{b}} = 0$ algebraically at every grid point is handled cleanly by parameterizing $\pi^{\mu\nu}$ in the **local fluid rest frame** via the singularity-free canonical Lorentz boost $\Lambda^{\hat{a}}_{\ \tilde{k}}(\mathbf{u})$:

$$\Lambda^{\hat{\tau}}_{\ \tilde{k}} = u_k, \qquad \Lambda^{\hat{i}}_{\ \tilde{k}} = \delta^i_k + \frac{u^i u_k}{1 + \gamma}, \qquad \pi^{\hat{a}\hat{b}} = \Lambda^{\hat{a}}_{\ \tilde{k}}\Lambda^{\hat{b}}_{\ \tilde{l}}\pi^{\tilde{k}\tilde{l}}$$

In the LRF, $\pi^{\tilde{k}\tilde{l}} = \sum_{A=0}^{4} \tilde{\pi}_A T_A^{\tilde{k}\tilde{l}}$ is expanded in 5 fixed orthonormal symmetric traceless $3\times 3$ matrices ($\mathrm{Tr}(T_A T_B) = \delta_{AB}$):

$$T_0 = \frac{1}{\sqrt{6}}\mathrm{diag}(-1, -1, 2), \qquad T_1 = \frac{1}{\sqrt{2}}\mathrm{diag}(1, -1, 0), \qquad T_2 = \frac{1}{\sqrt{2}}(\hat{x}\hat{\eta} + \hat{\eta}\hat{x})$$

$$T_3 = \frac{1}{\sqrt{2}}(\hat{x}\hat{y} + \hat{y}\hat{x}), \qquad T_4 = \frac{1}{\sqrt{2}}(\hat{y}\hat{\eta} + \hat{\eta}\hat{y})$$

This yields **10 unconstrained real fields everywhere** ($\epsilon, u^{\hat{x}}, u^{\hat{y}}, u^{\hat{\eta}}, \Pi, \tilde{\pi}_0, \dots, \tilde{\pi}_4$), diagonalizes the FDT noise projector $\Delta^{\mu\nu\alpha\beta}$ identically into $\delta_{AB}$, and captures relativistic Thomas-Wigner spin rotation + Milne rapidity curvature via the antisymmetric LRF connection:

$$\Omega^{\tilde{i}}_{\ \tilde{k}} = \frac{(u^{\hat{e}} e_{\hat{e}} u^i) u_k - u^i (u^{\hat{e}} e_{\hat{e}} u_k)}{1 + \gamma} + \frac{u^{\hat{\eta}}}{\tau}\left(\delta^i_\eta u_k - u^i \delta^\eta_k\right)$$

---

### 3. Stage 1: Exact 3+1D Viscous Bjorken Spectral Solver (`bjorken_spectral.py`)

Around a cooling, viscously shearing Bjorken background $\Phi_0(\tau) = (\epsilon_0(\tau), \pi_L(\tau), \Pi_0(\tau))$ (where $\pi_0^{\hat{i}\hat{j}} = \mathrm{diag}(-\frac{1}{2}\pi_L, -\frac{1}{2}\pi_L, \pi_L) = \sqrt{\frac{3}{2}}\pi_L T_0^{\hat{i}\hat{j}}$):

1. **Spatial Decoupling & Anisotropic Enthalpy**: Since $g_{\mu\nu}(\tau)$ and $\Phi_0(\tau)$ depend only on $\tau$, spatial Fourier modes $e^{i(k_x x + k_y y + k_\eta \eta_s)}$ decouple completely with time-dependent longitudinal physical momentum $p_\eta(\tau) = k_\eta / \tau$. Because $\delta\pi^{\hat{\tau}\hat{i}} = \pi_0^{\hat{i}\hat{j}}\delta u_{\hat{j}} \neq 0$, momentum densities $g_{\hat{i}} = \delta T^{\hat{\tau}\hat{i}}$ carry anisotropic effective enthalpies $W_\perp(\tau) = \epsilon_0 + p_0 + \Pi_0 - \frac{1}{2}\pi_L$ and $W_L(\tau) = \epsilon_0 + p_0 + \Pi_0 + \pi_L$.
2. **$\tau$-Independent Cylindrical Parity Basis ($10\times 10 \to 7\times 7 \oplus 3\times 3$)**: Rotating by the azimuthal wavevector angle $\phi_k = \mathrm{atan2}(k_y, k_x)$ into the $\tau$-independent triad $\{\mathbf{e}_\parallel(\hat{\mathbf{k}}_\perp), \mathbf{e}_\perp(\hat{\mathbf{k}}_\perp), \mathbf{e}_\eta\}$ via orthogonal $\mathbf{R}(\phi_k)$, reflection parity $\mathbf{e}_\perp \to -\mathbf{e}_\perp$ splits the system into:
   - **Even-parity block ($7\times 7$)**: $\Phi_{\mathrm{even}} = (\delta\epsilon, g_\parallel, g_\eta, \delta\Pi, \tilde{\pi}_L, \tilde{\pi}_+, \tilde{\pi}_{\parallel\eta})^T$
   - **Odd-parity block ($3\times 3$)**: $\Phi_{\mathrm{odd}} = (g_\perp, \tilde{\pi}_{\parallel\perp}, \tilde{\pi}_{\eta\perp})^T$
   Both blocks depend **only on the 2D pair $(k_\perp, |k_\eta|)$**, reducing millions of 3D $\mathbf{k}$-modes to a compact 2D table of $\sim 6\times 10^3$ modes (~1,500$\times$ algorithmic compression).
3. **4th-Order Magnus + Scaled Van Loan Matrix Exponentials**: Naive fundamental-matrix inversion $\mathbf{U}(\tau_1)\mathbf{U}^{-1}(\tau_2)$ underflows/overflows when non-hydrodynamic shear modes decay by $e^{-\Delta\tau/\tau_\pi} \sim e^{-50}$. Instead, we compute single-step contractions $\mathbf{P}_n = \mathbf{G}(\tau_{n+1}, \tau_n)$ and exact finite-step integrated noise covariances $\Delta\mathbf{Q}_n$ simultaneously via a **2-point Gauss-Legendre 4th-order Magnus generator** inside **Van Loan's $2d\times 2d$ block matrix**, evaluated with $2^7$ scaling-and-squaring and a 5-matmul degree-12 Paterson-Stockmeyer Taylor kernel (`_taylor12_expm`, zero `cuSOLVER` LU overhead):

   $$\mathbf{\Omega}_n = \frac{\Delta\tau}{2}(\mathbf{L}_- + \mathbf{L}_+) - \frac{\sqrt{3}\Delta\tau^2}{12}[\mathbf{L}_+, \mathbf{L}_-], \qquad \exp\!\begin{pmatrix} -\mathbf{\Omega}_n & \mathbf{Q}_n\Delta\tau \\ \mathbf{0} & \mathbf{\Omega}_n^\dagger \end{pmatrix} = \begin{pmatrix} \mathbf{P}_n & \Delta\mathbf{Q}_n (\mathbf{P}_n^\dagger)^{-1} \\ \mathbf{0} & (\mathbf{P}_n^\dagger)^{-1} \end{pmatrix}$$

   - **Retarded Green's functions**: $\mathbf{G}(\tau_m, \tau_n) = \mathbf{P}_{m-1}\cdots\mathbf{P}_n$ (pure contraction $\|\mathbf{P}_n\| \le 1$, zero matrix inversions).
   - **Equal-time 2-point correlators**: $\mathbf{\Sigma}_{n+1} = \mathbf{P}_n \mathbf{\Sigma}_n \mathbf{P}_n^\dagger + \Delta\mathbf{Q}_n$ (unconditionally positive-semidefinite and exact even when $\Delta\tau \gg \tau_\pi$).
   - **Real-space 3D reconstruction**: Bilinearly interpolates $(k_\perp, |k_\eta|) \to (k_x, k_y, k_\eta \ge 0)$, applies $\mathbf{R}(\phi_k)^T (\cdot) \mathbf{R}(\phi_k)$, and executes batched 3D `cuFFT` (`jnp.fft.irfftn`).

---

### 4. Stage 2: 3+1D Spatially Inhomogeneous Fireball Solver (`inhomogeneous.py`)

When the background $\Phi_0(\tau, x, y, \eta_s)$ varies in 3D space (e.g., an event-by-event fireball with transverse eccentricity, radial flow, and rapidity gradients), spectral modes couple:

1. **Exact Quasilinear Pseudo-Spectral Operator**: At each collocation point, the nonlinear 3+1D Israel-Stewart equations retain all time-derivative couplings ($\partial_\tau \mathbf{u}$ inside $\theta$, $\sigma^{\mu\nu}$, and $\Omega^{\tilde{i}}_{\ \tilde{k}}$) in exact quasilinear form $\mathcal{E}(\Phi, \tau)\,\partial_\tau\Phi = \mathcal{R}(\Phi, \partial_x\Phi, \partial_y\Phi, \partial_{\eta_s}\Phi; \tau)$ with a closed-form $10\times 10$ local matrix $\mathcal{E}$, spatial derivatives evaluated via 3D `cuFFT`, and Orszag $2/3$ spectral dealiasing.
2. **ETD2RK Stiff Relaxation Integrator**: Pointwise stiff relaxation rates $\gamma_\pi / \gamma_0$ and $\gamma_\Pi / \gamma_0$ are integrated analytically with 2nd-order Exponential Time Differencing (`ETD2RK`), keeping timesteps limited only by causal wave propagation ($\le 1$) rather than small $\tau_\pi$.
3. **Exact `jax.jvp` Forward & `jax.vjp` Adjoint Green's Functions**:
   - Forward linearized propagation $\delta\Phi(\tau_f) = \mathbf{G}(\tau_f, \tau_0)\,\delta\Phi(\tau_0)$ is obtained automatically via forward-mode autodiff (`jax.jvp`) of the nonlinear operator around $\Phi_0(\tau, \mathbf{x})$, batched across columns on GPU via `jax.vmap`.
   - Backward adjoint propagation $\mathbf{g}(\tau_0) = \mathbf{G}^\dagger(\tau_f, \tau_0)\,\mathbf{w}$ is obtained to machine precision (`< 1e-11`) via reverse-mode autodiff (`jax.vjp`), enabling $\mathcal{O}(K)$ evaluation of $K$ freeze-out observables across the entire 3+1D space-time history without forming a dense $D\times D$ Green's matrix.
4. **IR-Filtered Randomized Low-Rank SVD**: Because shear and bulk viscosity exponentially damp high-$k$ modes, `randomized_svd_greens_function` sketches the infrared hydrodynamic subspace with $r + p$ band-limited random Gaussian probes (`jvp` forward $\to$ QR orthonormalization $\to$ `vjp` backward $\to$ SVD) to extract $\mathbf{G}(\tau_f, \tau_0) \approx \mathbf{U}_r \mathbf{\Sigma}_r \mathbf{V}_r^T$ in seconds on GPU.

---

## Benchmarks (NVIDIA GeForce RTX 3060, 12 GB VRAM)

| Workload | Resolution / Scale | Precision | Post-JIT Wall Time |
| :--- | :--- | :--- | :--- |
| **3+1D Viscous Bjorken** Magnus $G$ + Lyapunov $\Sigma$ + `128x128x64x10x10` 3D `cuFFT` (`N_tau = 200`) | `6,240` 2D modes $\to$ `2.1M` 3D cells | `complex64` / `float32` | **`3.81 s`** (`138 ms` for 3D `cuFFT`) |
| **3+1D Viscous Bjorken** (same setup, full double precision) | `6,240` 2D modes $\to$ `2.1M` 3D cells | `complex128` | **`13.89 s`** (`< 0.06%` diff vs FP32) |
| **Nonlinear 3+1D Inhomogeneous Moving Fireball** background (`N_tau = 80`) | `18 x 18 x 12 x 10` (`38,880` DOFs) | `float32` | **`0.14 s`** (`142.7 ms`) |
| **Batched `K = 64` Backward Adjoint Green's Functions** (`jax.vjp`) on 3+1D Fireball | `64` observables $\times$ `38,880` DOFs | `float32` | **`4.97 s`** (`~78 ms` / observable) |
| **Rank-32 Randomized SVD** of 3+1D Inhomogeneous Propagator $\mathbf{G}(\tau_f, \tau_0)$ | `40` fwd `jvp` + QR + `40` bwd `vjp` | `float32` | **`6.75 s`** |

---

## Installation & Usage

Requires Python $\ge 3.12$, `uv`, and an NVIDIA GPU (falls back transparently to CPU if no GPU is present):

```bash
# Install dependencies (including jax[cuda12]) into .venv
uv sync

# Run the physics & numerical verification test suite
uv run pytest -v

# Run the GPU wall-clock benchmark
uv run python examples/benchmark_gpu.py
```

### Repository Layout

```text
spectralhydro/
├── pyproject.toml
├── README.md
├── src/spectralhydro/
│   ├── __init__.py             # Public API exports
│   ├── eos.py                  # Differentiable EOS & 2nd-order IS transport coefficients
│   ├── basis.py                # 5-component LRF traceless basis, Lorentz boosts, R(phi_k)
│   ├── bjorken_background.py   # Sub-stepped RK4 viscous Bjorken background trajectory
│   ├── bjorken_spectral.py     # Exact 7x7 + 3x3 Magnus/Van Loan propagator, Lyapunov & 3D cuFFT
│   └── inhomogeneous.py        # 3+1D nonlinear Milne solver, ETD2RK, jvp/vjp & randomized SVD
├── tests/
│   └── test_spectralhydro.py   # Orthonormality, stiff FDT, Magnus-vs-jvp cross-check, adjoint duality
└── examples/
    └── benchmark_gpu.py        # End-to-end GPU timing benchmark
```
