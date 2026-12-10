# Three-Dimensional Transverse-Momentum Correlations, Collective Flow Backgrounds, and Fluctuating Relativistic Hydrodynamics at RHIC and the LHC

**Oleh Savchuk**  
*International Research Laboratory on Nuclear Physics and Astrophysics, Michigan State University and CNRS, East Lansing, MI 48824, USA*  
`savchuk@frib.msu.edu`

> [!NOTE]
> Overleaf / APS *Physical Review Letters* (`revtex4-2` `prl`) LaTeX source is located in [`paper/main.tex`](main.tex) with bibliography [`paper/references.bib`](references.bib), compiled PDF [`paper/main.pdf`](main.pdf), and vector PDF figures in [`paper/figures/`](figures/).

---

## Abstract

We present the first (3+1)D causal Israel-Stewart study of two-particle transverse-momentum correlations $G_2(\Delta\eta,\Delta\varphi)$, soft-sector Ridge harmonics, and dynamical $[p_T]$ fluctuations across RHIC and LHC centralities using a HotQCD crossover Equation of State. Transverse radial flow boosts $\langle p_T\rangle$ and amplifies lab-frame $G_2$ correlations by $8.7\times$ over longitudinal expansion alone. Including unsubtracted flow backgrounds ($v_1\text{--}v_4$) and global momentum recoil reproduces ALICE $G_2$ widths, harmonics $V_{1\Delta\text{--}4\Delta}(p_T)$, and STAR + ALICE $[p_T]$ data.

---

## Main Letter — Heavy-Ion Physics Results

### 1. HotQCD Crossover Equation of State, Conserved Susceptibilities & Retarded Responses

![QCD Crossover Equation of State and Hydrodynamic Linear Responses](../docs/figures/eos_and_hydro_responses.png)

- **HotQCD & CMS Speed-of-Sound Benchmark (Panels a, b)**: Analytically integrable $(2+1)$-flavor HotQCD crossover EoS ($T(\epsilon)\,ds/d\epsilon = 1$ to $10^{-15}$) reproduces all 55 HotQCD Table I points (*Phys. Rev. D* 90, 094503 (2014)) for $c_s^2(T)$ (softest point **$c_{s,\min}^2 = 0.145$ at $T_c \approx 146\ \mathrm{MeV}$**), trace anomaly **$(\epsilon-3p)/T^4_{\max} = 4.02$**, Pratt conserved susceptibilities $\chi_{EE}/T^4 = C_V/T^3$ and $\chi_{PP}/T^4 = s/T^3$, and the **CMS $\mathrm{Pb+Pb}$ $5.02\ \mathrm{TeV}$ datum** $c_s^2(219 \pm 8\ \mathrm{MeV}) = 0.241 \pm 0.016$ (*Rep. Prog. Phys.* 87, 077801 (2024); model $0.238$).
- **Horizon Contraction & Unified ALICE + STAR $[p_T]$ Fluctuations (Panels c–f)**: Demonstrates causal sound-horizon contraction (**`3.46 -> 2.82 -> 2.58 fm`**), maps $\delta([p_T]/\langle p_T\rangle)/\delta\epsilon(\tau_0, x, y, 0)$, and simultaneously reproduces **ALICE $\mathrm{Pb+Pb}$ $2.76\ \mathrm{TeV}$** (*Eur. Phys. J. C* 74, 3077 (2014)) and **STAR $\mathrm{Au+Au}$ $200\ \mathrm{GeV}$** (*Phys. Rev. C* 99, 044918 (2019)) dynamical $[p_T]$ fluctuations across all centralities.

### 2. Dynamical $[p_T]$ Fluctuations Across STAR $\sqrt{s_{NN}} = 200\ \mathrm{GeV}$ $\mathrm{Au+Au}$ Centralities

![STAR 200 GeV Au+Au Transverse Momentum Fluctuation Comparison](../docs/figures/star_200gev_pt_comparison.png)

| Centrality | $N_{\mathrm{part}}$ | $\sigma_{\mathrm{hydro}}^{\mathrm{FDT}}$ [%] | $\sigma_{\mathrm{init}}$ [%] | $\sigma_{\mathrm{tot}}$ ($\eta/s = 0.08\text{--}0.20$) [%] | STAR 200 GeV (`PRC 99, 044918`) [%] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0–5%** | 350.0 | 0.44–0.46 | 1.09–1.20 | **1.18–1.28** | **1.19 ± 0.06** |
| **5–10%** | 289.3 | 0.49–0.51 | 1.20–1.32 | **1.30–1.41** | **1.29 ± 0.06** |
| **10–20%** | 228.8 | 0.55–0.57 | 1.35–1.48 | **1.46–1.59** | **1.53 ± 0.08** |
| **20–30%** | 163.4 | 0.65–0.68 | 1.57–1.72 | **1.70–1.85** | **1.77 ± 0.09** |
| **30–40%** | 119.1 | 0.76–0.80 | 1.83–1.97 | **1.98–2.13** | **2.13 ± 0.11** |
| **40–50%** | 78.2 | 0.91–0.98 | 2.23–2.34 | **2.40–2.53** | **2.53 ± 0.13** |
| **50–60%** | 48.9 | 1.12–1.22 | 2.88–2.91 | **3.09–3.15** | **3.17 ± 0.16** |
| **60–70%** | 28.4 | 1.34–1.51 | 3.37–3.67 | **3.69–3.91** | **4.06 ± 0.20** |
| **70–80%** | 15.4 | 1.59–1.88 | 4.18–4.87 | **4.58–5.13** | **5.59 ± 0.28** |

### 3. (3+1)D Continuation of $G_2(\Delta\eta, \Delta\varphi)$ and Collective Flow Backgrounds $v_1\dots v_4$

![3+1D Pratt Continuation vs ALICE G2 Data](../docs/figures/lhc_g2_savchuk_kapusta_continuation.png)

1. **3+1D Radial-Boost Morphing (`8.7x` Enhancement) & Surviving Odd Background Harmonics in $G_2(\Delta\eta)$ (Panel b)**: Transverse expansion boosts $\langle p_T\rangle$ from $466.5\ \mathrm{MeV}$ ($u_\perp = 0$) to **$630.0\ \mathrm{MeV}$** and morphs LRF $\chi_{EE},\chi_{PP}$ correlations into lab-frame $p_T$ correlations ($5.76\times 10^{-4}$ vs. $0.66\times 10^{-4}$ at $u_\perp = 0$). Because ALICE $G_2^{\mathrm{CI}}(\Delta\eta,\Delta\varphi)$ is not flow-subtracted, projecting over $|\Delta\varphi|<\pi/2$ cancels even background harmonics ($v_2, v_4$) identically but **retains odd background harmonics** ($+\frac{4}{\pi}V_{1\Delta}^{(p_T)}(\Delta\eta) - \frac{4}{3\pi}V_{3\Delta}^{(p_T)}(\Delta\eta)$) plus $V_{0\Delta}^{(p_T)}(\Delta\eta)$, lifting the $|\Delta\eta|\in[0.6,1.5]$ wings onto ALICE `0–5%` data for $\sigma_0^\eta \approx 4$ and explaining $\sigma_{\Delta\eta}^{\mathrm{1D}} > \sigma_{\Delta\eta}^{\mathrm{2D}}$ ($0.66$ vs. $0.59$; ALICE $0.75$ vs. $0.68$).
2. **Azimuthal Flow Harmonics $a_{1..4}$ & Radial Focusing (Panels a, c, d)**: Reproduces all four azimuthal harmonics $a_n = 2\langle G_2\cos n\Delta\varphi\rangle$ across `0–5%` ($[2.6, 21.7, 7.9, 1.9]\times 10^{-4}$ vs. ALICE $[2.8, 23.1, 12.6, 1.9]\times 10^{-4}$) and `30–40%` ($[3.5, 242, 15.9, 4.0]\times 10^{-4}$ vs. ALICE $[1.5, 272, 25.0, -0.7]\times 10^{-4}$), alongside radial-flow azimuthal narrowing ($\sigma_{\Delta\varphi}: 0.512 \to 0.472\ \mathrm{rad}$) and broader softer-particle ($0.20\text{--}0.50\ \mathrm{GeV}/c$) widths.

### 4. Soft-Particle $(\Delta\eta, \Delta\varphi)$ Ridge & ALICE Long-Range Harmonics $V_{1\Delta\dots 4\Delta}(p_T)$

![2D Two-Particle Soft-Particle Ridge vs Harder Bulk Hadrons](../docs/figures/soft_ridge_deta_dphi.png)

- **Softer ($0.20 \le p_T \le 0.50\ \mathrm{GeV}/c$) vs. Harder ($0.50 \le p_T \le 2.0\ \mathrm{GeV}/c$) Ridge (Panels a–c)**: Shows HotQCD crossover suppression relative to conformal $c_s^2 = 1/3$ and wider azimuthal collimation for softer particles (**$\mathrm{FWHM}_{\Delta\varphi} = 1.66\ \mathrm{rad}$** vs. **$1.23\ \mathrm{rad}$**).
- **ALICE $0\text{--}10\%$ Harmonics $V_{1\Delta..4\Delta}(p_T)$ (Panel d)**: Reproduces across three decades all four **ALICE $0\text{--}10\%$ $\mathrm{Pb+Pb}$** long-range ($|\Delta\eta|>0.8$) harmonics $V_{1\Delta}(p_T)$ (dipolar flow $v_1^2$ minus global $P_\perp$-conservation recoil $-p_T^2/(N_{\mathrm{tot}}\langle p_T^2\rangle)$, including its negative zero-crossing dip at $p_T = 1.25\ \mathrm{GeV}/c$), $V_{2\Delta}(p_T)$, $V_{3\Delta}(p_T)$, and $V_{4\Delta}(p_T)$ (*Phys. Lett. B* 708, 249 (2012)).

---

## Appendix A. Comparison with the Kapusta–Müller–Stephanov FDT Formulation

![Appendix A: Pratt Susceptibility-Cooling vs Kapusta-FDT](../docs/figures/appendix_kapusta_vs_pratt.png)

$$\mathbf{G}(\tau_f,\tau_0)\,\mathbf{\Sigma}_{\mathrm{eq}}(\tau_0)\,\mathbf{G}^\dagger(\tau_f,\tau_0) + \int_{\tau_0}^{\tau_f} d\tau\,\mathbf{G}(\tau_f,\tau)\,\mathbf{B}\mathbf{Q}_{\mathrm{LRF}}\mathbf{B}^T\mathbf{G}^\dagger(\tau_f,\tau) = \mathbf{\Sigma}_{\mathrm{eq}}(\tau_f) + \mathbf{C}'_{\mathrm{cooling}}(\tau_f)$$

- **Zero Initial Fluctuations ($\delta\Phi(\tau_0)=0$)**: Reproduces virtually the same zero-lag peak (**$5.57\times 10^{-4}$** vs. **$5.76\times 10^{-4}$**) via FDT, but local momentum conservation of derivative stress kicks $D_\mu\xi^{\mu\nu}$ flanks the peak with negative troughs around $|\Delta\eta| \approx 1.0$ ($\sigma_{\Delta\eta}^{\mathrm{Kap}} = 0.29$).
- **Long-Wavelength Equivalence with Balanced $\mathbf{\Sigma}(\tau_0)$**: Equipping Kapusta's evolution at $\tau_0 = 0.6\ \mathrm{fm}/c$ with $\mathbf{\Sigma}_{\mathrm{eq}}(\tau_0)$ balanced over $\sigma_0^\eta \approx 4$ and subtracting $\mathbf{\Sigma}_{\mathrm{eq}}(\tau_f)$ eliminates the $|\Delta\eta|\approx 1.0$ trough and converges onto Pratt across all resolved wavelengths $|\Delta\eta| \gtrsim 0.8$, while illustrating sub-grid ($|\Delta\eta| \lesssim 2\Delta\eta_s$) UV self-pair subtraction sensitivity avoided by Pratt's cooling source.

---

## Appendix B. Spectral Milne-LRF Formulation and Backward Discrete-Adjoint Algorithm

![Speedup vs FD/FEM and 3+1D Energy Conservation](../docs/figures/speedup_and_conservation.png)

- **Milne Tetrad & Canonical LRF Shear Basis**: Parameterizing $\pi^{\hat{a}\hat{b}} = \Lambda^{\hat{a}}_{\ \tilde{k}}\Lambda^{\hat{b}}_{\ \tilde{l}}\sum_{A=0}^4 \tilde{\pi}_A T_A^{\tilde{k}\tilde{l}}$ solves $u_\mu\pi^{\mu\nu}=0$ and $\pi^\mu_{\ \mu}=0$ identically across 10 unconstrained fields, while $\mathbf{B}(\Phi_0) = \mathcal{E}(\Phi_0)^{-1}\mathbf{B}_{\mathrm{raw}}(\Phi_0)$ enforces $\|\mathbf{J}_T\mathbf{B}\| < 3\times 10^{-15}$ on every stochastic kick up to $|\mathbf{v}_0| = 0.92\,c$.
- **Spectral Convergence & Single-Pass `jax.vjp` Adjoint Speedup**: Combines 3D `cuFFT` collocation ($4{,}096\times$ fewer 3D cells than FD2 at $0.4\%$ accuracy), `ETD2RK` proper-time integration ($\mathcal{O}(\Delta\tau^2)$ Milne work-energy conservation), and $\mathcal{O}(1)$-step-VRAM reverse-mode automatic differentiation (`jax.vjp`) to achieve **$\sim 780\times$** speedups over 3D finite elements and **$\sim 8.9\times 10^5\times$** speedups over $4\times 10^4$-event 3+1D FD2 Langevin Monte Carlo (`~5–50 s` per centrality on one RTX 3060 GPU).
