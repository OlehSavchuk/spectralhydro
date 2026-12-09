# `spectralhydro`

**GPU-Accelerated 3+1D Spectral Linearized Relativistic Israel-Stewart Hydrodynamics, Fluctuation Correlators, and Green's Functions in Milne Coordinates**

`spectralhydro` is a JAX (`cuFFT` + `cuBLAS` + automatic differentiation) framework for studying **3+1D linearized causal relativistic viscous hydrodynamics (Israel-Stewart / DNMR)** with **thermal fluctuations**, **retarded space-time Green's functions** $G_{ab}(\mathbf{x}_1, \mathbf{x}_2; \tau_1, \tau_2)$, and **event-by-event Cooper-Frye hadron observables** in Milne coordinates $x^\mu = (\tau, x, y, \eta_s)$.

Computing and storing $G_{ab}(\mathbf{x}_1, \mathbf{x}_2; \tau_1, \tau_2)$ directly in real space on a 3D grid of $N = N_x N_y N_\eta$ cells and $10$ hydrodynamic fields scales as $\mathcal{O}((10N)^2 N_\tau^2)$ in memory (hundreds of petabytes at $64^3 \times 100$) and requires $10N \cdot N_\tau$ separate 3+1D PDE evolutions. `spectralhydro` overcomes this bottleneck across both **spatially homogeneous expanding backgrounds** (viscous Bjorken flow) and **spatially inhomogeneous 3+1D moving fireballs** $\Phi_0(\tau, x, y, \eta_s)$.

---

## Proof-of-Principle Physics Study: Event-by-Event Transverse Momentum $[p_T]$ Fluctuations

As a flagship demonstration (`examples/study_pt_fluctuations.py`), we compute the two-point longitudinal rapidity correlation function of event-by-event mean transverse momentum fluctuations,

$$C_{p_T}(y_1, y_2) \equiv \frac{\langle \delta [p_T](y_1)\,\delta [p_T](y_2) \rangle}{\langle p_T \rangle_0(y_1)\,\langle p_T \rangle_0(y_2)}, \qquad \frac{\delta [p_T](y)}{\langle p_T \rangle_0(y)} = \frac{\delta(dP_T/dy)}{\langle dP_T/dy \rangle_0} - \frac{\delta(dN/dy)}{\langle dN/dy \rangle_0}$$

for massive pions ($m_\pi = 139.57\ \mathrm{MeV}$) freezing out on an isochronous Milne hypersurface $\tau = \tau_f$, including full relativistic Boltzmann phase-space kinematics, Grad 14-moment shear $\delta f_{\mathrm{shear}}$, and Chapman-Enskog RTA bulk $\delta f_{\mathrm{bulk}}$.

### Part 1: 3+1D Viscous Bjorken Expansion — Acoustic Horizon, Viscosity, and Causal Memory

![3+1D Viscous Bjorken Longitudinal pT Rapidity Correlations](docs/figures/bjorken_pt_rapidity_correlator.png)

Using our exact $7\times 7 \oplus 3\times 3$ Magnus + Van Loan discrete Lyapunov solver ($\tau_0 = 0.6 \to \tau_f = 6.0\ \mathrm{fm}/c$, $T_0 \approx 360\ \mathrm{MeV} \to T_f \approx 160\ \mathrm{MeV}$, 11 parameter-scan curves computed in `23 s` on a single RTX 3060 GPU):

1. **Acoustic Sound Horizon & Viscous Conservation Trough (Panel a)**: Every correlation curve exhibits a short-range thermal peak at $\Delta y = 0$, an energy-momentum conservation anti-correlation trough around $\Delta y \approx 0.95$ that deepens with $\eta/s \in [0.04, 0.24]$, and a positive **acoustic wake peak** around $\Delta y \approx 1.8$ that terminates right at the causal longitudinal sound horizon $\Delta y_{\mathrm{sound}} = 2 c_s \ln(\tau_f / \tau_0) = 2.66$.
2. **Causal Israel-Stewart Relaxation Memory Suppression (Panel b)**: Varying the dimensionless causal relaxation time $c_{\tau_\pi} = \tau_\pi T / (\eta/s)$ from $2.5 \to 20.0$ at fixed $\eta/s = 0.16$ suppresses the zero-lag $[p_T]$ correlation amplitude by **$4.26\times$** ($41.6 \to 9.75 \times 10^{-3}\ \mathrm{fm}^2$). Because the local thermal shear-stress variance scales as $\langle \pi^2 \rangle_{\mathrm{eq}} = \frac{2\eta T}{\tau_\pi \tau} \propto \tau_\pi^{-1}$ and finite $\tau_\pi$ low-pass filters white thermal noise, $[p_T]$ rapidity correlations provide direct sensitivity to second-order causal relaxation times beyond $\eta/s$ alone.
3. **Dominance of Viscous $\delta f$ & Crossover Bulk Peak (Panel c)**: Including the Grad shear stress freeze-out correction $\delta f_{\mathrm{shear}}$ increases short-range $[p_T]$ fluctuations by **$6.2\times$** over equilibrium freeze-out ($4.4 \to 27.2 \times 10^{-3}\ \mathrm{fm}^2$), while adding a QCD crossover bulk viscosity peak ($(\zeta/s)_{\max} = 0.08$, $c_s^2 = 0.28$) injects an independent scalar FDT noise channel that enhances $\Delta y = 0$ correlations by $+6.6\%$ and shifts the acoustic shoulder inward.

### Part 2: 3+1D Inhomogeneous Moving Fireball — Radial-Flow Doppler Amplification via Backward Adjoints

![3+1D Inhomogeneous Moving Fireball pT Covariance](docs/figures/inhomogeneous_3d_fireball_pt_covariance.png)

In a spatially uniform Bjorken background ($\mathbf{u}_{0\perp} = \mathbf{0}$), transverse velocity fluctuations $\delta\mathbf{u}_\perp$ vanish at first order upon azimuthal integration $\int d\phi_p$. To capture realistic radial and elliptic expansion without computing a prohibitive dense 3+1D Green's matrix, we evolve an **anisotropic 3+1D fireball** ($R_x = 2.6\ \mathrm{fm}$, $R_y = 3.5\ \mathrm{fm}$, finite $\eta_s$ plateau, $\tau_0 = 0.6 \to \tau_f = 3.8\ \mathrm{fm}/c$, developing peak transverse flow $v_\perp^{\max} = 0.61\,c$, **Panel a**) and propagate $K = 15$ rapidity-bin Cooper-Frye weights backward from $\tau_f \to \tau_0$ via `jax.vjp` (`~6 s` per $15\times 15$ covariance matrix on RTX 3060):

1. **Non-Translation-Invariant 2D Rapidity Structure (Panel b)**: $C_{p_T}(y_1, y_2)$ breaks $y_1 - y_2$ translation symmetry due to the finite longitudinal fireball profile: the positive diagonal ridge ($y_1 \approx y_2$) is flanked by symmetric negative conservation troughs ($|y_1 - y_2| \approx 1.1$) and secondary acoustic wakes ($|y_1 - y_2| \approx 1.9$), while its overall amplitude rises toward $|y| \gtrsim 2$ as local multiplicity $dN/dy(y)$ drops ($\sigma_{[p_T]}^2 \propto (dN/dy)^{-1}$).
2. **$1.42\times$ Radial-Flow Doppler Amplification of $[p_T]$ Variance (Panel c)**: When background radial flow $\mathbf{v}_{0\perp}(\tau_f, x, y) \neq \mathbf{0}$ is present, hydrodynamic velocity fluctuations $\delta\mathbf{u}_\perp$ couple at **first order** ($\propto \mathbf{v}_{0\perp}\cdot\delta\mathbf{u}_\perp$) to particle transverse momenta via Lorentz blue-shift. Comparing the full linearized Cooper-Frye kernel against the same 3+1D fluctuating fireball with velocity coupling turned off demonstrates a **$1.42\times$ ($+42\%$) boost in midrapidity $[p_T]$ variance** ($\sigma_{[p_T]}/\langle p_T \rangle$ rising from $3.27\%$ to $3.90\%$, and **$2.68\times$** larger variance than ideal $\delta f = 0$ freeze-out).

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
    G1 --> CF1["Cooper-Frye Fourier Convolution -> Rapidity Correlator C_pT(Delta y)"]

    BG3 --> S2["Stage 2: 3+1D Pseudo-Spectral LRF Quasilinear Solver (cuFFT + ETD2RK)"]
    S2 --> JVP["Forward Linearized Propagator G * dPhi via Batched jax.jvp"]
    S2 --> VJP["Backward Adjoint Trajectory g(tau) = G^T(tau_f, tau) * w via jax.vjp"]
    VJP --> CF3["Energy-Momentum-Conserving Local FDT Contraction -> 2D Covariance C_pT(y_1, y_2)"]
    JVP --> RSVD["IR-Filtered Randomized Low-Rank SVD: G(tau_f, tau_0) ≈ U_r S_r V_r^T"]
    VJP --> RSVD
```

---

## Mathematical Formulation & Method Description

### 1. Relativistic Israel-Stewart Hydrodynamics with Fluctuations

We use metric signature $g_{\mu\nu} = \mathrm{diag}(-1, 1, 1, \tau^2)$ in Milne coordinates $(\tau, x, y, \eta_s)$ ($t = \tau\cosh\eta_s$, $z = \tau\sinh\eta_s$, $\sqrt{-g} = \tau$) in the Landau frame ($u_\mu u^\mu = -1$, $u_\mu \pi^{\mu\nu} = 0$, $\pi^\mu_{\ \mu} = 0$):

$$T^{\mu\nu} = \epsilon u^\mu u^\nu + (p + \Pi)\Delta^{\mu\nu} + \pi^{\mu\nu}, \qquad D_\mu T^{\mu\nu} = 0$$

$$\tau_\pi \Delta^{\mu\nu}_{\alpha\beta} u^\lambda D_\lambda \pi^{\alpha\beta} + (1 + \delta_{\pi\pi}\theta)\pi^{\mu\nu} = -2\eta \sigma^{\mu\nu} + \xi^{\mu\nu}$$

$$\tau_\Pi u^\lambda D_\lambda \Pi + (1 + \delta_{\Pi\Pi}\theta)\Pi = -\zeta \theta + \xi_\Pi$$

where $\Delta^{\mu\nu} = g^{\mu\nu} + u^\mu u^\nu$, $\theta = D_\mu u^\mu$, $\sigma^{\mu\nu} = \Delta^{\mu\nu}_{\alpha\beta} D^\alpha u^\beta$, and $\Delta^{\mu\nu\alpha\beta} = \frac{1}{2}(\Delta^{\mu\alpha}\Delta^{\nu\beta} + \Delta^{\mu\beta}\Delta^{\nu\alpha}) - \frac{1}{3}\Delta^{\mu\nu}\Delta^{\alpha\beta}$. By the relativistic Fluctuation-Dissipation Theorem (FDT), the covariant Gaussian white noises satisfy:

$$\langle \xi^{\mu\nu}(x_1)\xi^{\alpha\beta}(x_2) \rangle = \frac{4\eta T}{\tau_1}\,\Delta^{\mu\nu\alpha\beta}\delta(\tau_1 - \tau_2)\delta^{(3)}(\mathbf{x}_1 - \mathbf{x}_2), \qquad \langle \xi_\Pi(x_1)\xi_\Pi(x_2) \rangle = \frac{2\zeta T}{\tau_1}\,\delta(\tau_1 - \tau_2)\delta^{(3)}(\mathbf{x}_1 - \mathbf{x}_2)$$

---

### 2. Orthonormal Milne Tetrad & Local-Rest-Frame (LRF) Basis

Projecting onto the **orthonormal Milne tetrad** $(e_{\hat{\tau}}, e_{\hat{x}}, e_{\hat{y}}, e_{\hat{\eta}}) = (\partial_\tau, \partial_x, \partial_y, \frac{1}{\tau}\partial_{\eta_s})$ leaves only a single non-vanishing spin connection $\omega_{\hat{\eta}\ \hat{\tau}}^{\ \hat{\eta}} = \omega_{\hat{\eta}\ \hat{\eta}}^{\ \hat{\tau}} = \frac{1}{\tau}$. For an arbitrary 3+1D moving fluid $u^{\hat{a}} = (\gamma, \mathbf{u})$ ($\gamma = \sqrt{1 + |\mathbf{u}|^2}$), we parameterize $\pi^{\mu\nu}$ in the **local fluid rest frame** via the singularity-free canonical boost $\Lambda^{\hat{a}}_{\ \tilde{k}}(\mathbf{u})$:

$$\Lambda^{\hat{\tau}}_{\ \tilde{k}} = u_k, \qquad \Lambda^{\hat{i}}_{\ \tilde{k}} = \delta^i_k + \frac{u^i u_k}{1 + \gamma}, \qquad \pi^{\hat{a}\hat{b}} = \Lambda^{\hat{a}}_{\ \tilde{k}}\Lambda^{\hat{b}}_{\ \tilde{l}}\sum_{A=0}^{4} \tilde{\pi}_A T_A^{\tilde{k}\tilde{l}}$$

expanded in 5 fixed orthonormal symmetric traceless $3\times 3$ matrices ($\mathrm{Tr}(T_A T_B) = \delta_{AB}$):

$$T_0 = \frac{1}{\sqrt{6}}\mathrm{diag}(-1, -1, 2), \quad T_1 = \frac{1}{\sqrt{2}}\mathrm{diag}(1, -1, 0), \quad T_2 = \frac{1}{\sqrt{2}}(\hat{x}\hat{\eta} + \hat{\eta}\hat{x}), \quad T_3 = \frac{1}{\sqrt{2}}(\hat{x}\hat{y} + \hat{y}\hat{x}), \quad T_4 = \frac{1}{\sqrt{2}}(\hat{y}\hat{\eta} + \hat{\eta}\hat{y})$$

This maintains **10 unconstrained real fields everywhere** ($\epsilon, u^{\hat{x}}, u^{\hat{y}}, u^{\hat{\eta}}, \Pi, \tilde{\pi}_0, \dots, \tilde{\pi}_4$), diagonalizes the LRF FDT noise projector into $\delta_{AB}$, and captures relativistic Thomas-Wigner spin rotation + Milne curvature via the antisymmetric LRF connection:

$$\Omega^{\tilde{i}}_{\ \tilde{k}} = \frac{(u^{\hat{e}} e_{\hat{e}} u^i) u_k - u^i (u^{\hat{e}} e_{\hat{e}} u_k)}{1 + \gamma} + \frac{u^{\hat{\eta}}}{\tau}\left(\delta^i_\eta u_k - u^i \delta^\eta_k\right)$$

---

### 3. Stage 1: Exact 3+1D Viscous Bjorken Spectral Solver (`bjorken_spectral.py`)

1. **$\tau$-Independent Cylindrical Parity Basis ($10\times 10 \to 7\times 7 \oplus 3\times 3$)**: Rotating by $\phi_k = \mathrm{atan2}(k_y, k_x)$ into the $\tau$-independent triad $\{\mathbf{e}_\parallel(\hat{\mathbf{k}}_\perp), \mathbf{e}_\perp(\hat{\mathbf{k}}_\perp), \mathbf{e}_\eta\}$ via orthogonal $\mathbf{R}(\phi_k)$, reflection parity $\mathbf{e}_\perp \to -\mathbf{e}_\perp$ decouples the system into a **$7\times 7$ Even block** $(\delta\epsilon, g_\parallel, g_\eta, \delta\Pi, \tilde{\pi}_L, \tilde{\pi}_+, \tilde{\pi}_{\parallel\eta})^T$ and a **$3\times 3$ Odd block** $(g_\perp, \tilde{\pi}_{\parallel\perp}, \tilde{\pi}_{\eta\perp})^T$ depending only on $(k_\perp, |k_\eta|)$ (~1,500$\times$ compression over a 3D $\mathbf{k}$-grid).
2. **4th-Order Magnus + Scaled Van Loan Matrix Exponentials**: Single-step contractions $\mathbf{P}_n = \mathbf{G}(\tau_{n+1}, \tau_n)$ and finite-step integrated noise covariances $\Delta\mathbf{Q}_n$ are computed simultaneously via a 2-point Gauss-Legendre 4th-order Magnus generator inside Van Loan's $2d\times 2d$ block matrix ($2^7$ scaling-and-squaring + 5-matmul degree-12 Paterson-Stockmeyer Taylor exponential):

   $$\mathbf{\Omega}_n = \frac{\Delta\tau}{2}(\mathbf{L}_- + \mathbf{L}_+) - \frac{\sqrt{3}\Delta\tau^2}{12}[\mathbf{L}_+, \mathbf{L}_-], \qquad \mathbf{\Sigma}_{n+1} = \mathbf{P}_n \mathbf{\Sigma}_n \mathbf{P}_n^\dagger + \Delta\mathbf{Q}_n$$

---

### 4. Stage 2: 3+1D Spatially Inhomogeneous Fireball & Adjoint FDT Noise Integrator (`inhomogeneous.py`, `pt_fluctuations.py`)

1. **Exact Quasilinear Pseudo-Spectral Operator & ETD2RK**: At every collocation point, the nonlinear 3+1D equations solve $\mathcal{E}(\Phi, \tau)\,\partial_\tau\Phi = \mathcal{R}(\Phi, \nabla\Phi; \tau)$ with a closed-form $10\times 10$ local matrix $\mathcal{E}$, 3D `cuFFT` spatial derivatives, Orszag $2/3$ dealiasing, and 2nd-order Exponential Time Differencing (`ETD2RK`) for stiff relaxation.
2. **Energy-Momentum-Conserving Adjoint Fluctuation Covariance**: For any $K$ linear freeze-out observables $O_a = \langle \mathbf{w}_a, \delta\Phi(\tau_f) \rangle$ (such as $[p_T](y_a)$ across rapidity bins), evolving $K$ backward adjoint trajectories $\mathbf{g}_a(\tau) = \mathbf{G}^\dagger(\tau_f, \tau)\,\mathbf{w}_a$ via `jax.vjp` yields the exact $K\times K$ space-time noise-integrated covariance in a single backward GPU sweep:

   $$\langle O_a O_b \rangle = \int_{\tau_0}^{\tau_f} d\tau \int d^3x\,\mathbf{g}_a^T(\tau, \mathbf{x})\,\mathbf{B}\!\left(\Phi_0(\tau,\mathbf{x})\right)\mathbf{Q}_{\mathrm{LRF}}\!\left(\Phi_0(\tau,\mathbf{x})\right)\mathbf{B}^T\!\left(\Phi_0(\tau,\mathbf{x})\right)\mathbf{g}_b(\tau, \mathbf{x})$$

   where $\mathbf{B}(\Phi_0) = \mathcal{E}(\Phi_0)^{-1}\mathbf{B}_{\mathrm{raw}}(\Phi_0)$ enforces $\delta T^{\hat{\tau}\hat{b}}_{\mathrm{noise}} \equiv 0$ (exact local energy-momentum conservation on every stochastic kick even at relativistic 3D flow velocity $|\mathbf{v}_0| \sim 0.6\,c$).

---

## GPU Benchmarks (NVIDIA GeForce RTX 3060, 12 GB VRAM)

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
# Install dependencies (including jax[cuda12] and matplotlib) into .venv
uv sync

# Run the 5-test physics & cross-validation verification suite
uv run pytest -v

# Reproduce the [p_T] fluctuation physics study & figures in docs/figures/
MPLCONFIGDIR=/tmp/mpl uv run python examples/study_pt_fluctuations.py

# Run the GPU wall-clock benchmark
uv run python examples/benchmark_gpu.py
```

### Repository Layout

```text
spectralhydro/
├── pyproject.toml
├── README.md
├── docs/figures/
│   ├── bjorken_pt_rapidity_correlator.png
│   ├── inhomogeneous_3d_fireball_pt_covariance.png
│   └── pt_study_results.json
├── src/spectralhydro/
│   ├── __init__.py             # Public API exports
│   ├── eos.py                  # Differentiable EOS & 2nd-order IS transport coefficients
│   ├── basis.py                # 5-component LRF traceless basis, Lorentz boosts, R(phi_k)
│   ├── bjorken_background.py   # Sub-stepped RK4 viscous Bjorken background trajectory
│   ├── bjorken_spectral.py     # Exact 7x7 + 3x3 Magnus/Van Loan propagator, Lyapunov & 3D cuFFT
│   ├── inhomogeneous.py        # 3+1D nonlinear Milne solver, ETD2RK, jvp/vjp & randomized SVD
│   └── pt_fluctuations.py      # Cooper-Frye [p_T](y) weights, Fourier & 3+1D adjoint correlators
├── tests/
│   └── test_spectralhydro.py   # Orthonormality, stiff FDT, Magnus-vs-jvp & [p_T] cross-checks
└── examples/
    ├── benchmark_gpu.py        # End-to-end GPU timing benchmark
    └── study_pt_fluctuations.py# Transverse momentum fluctuation proof-of-principle study
```
