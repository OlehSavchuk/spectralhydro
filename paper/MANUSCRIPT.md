# Transverse momentum correlations and collective flow in (3+1)D fluctuating relativistic hydrodynamics

**Oleh Savchuk**  
*International Research Laboratory on Nuclear Physics and Astrophysics, Michigan State University and CNRS, East Lansing, MI 48824, USA*  
`savchuk@frib.msu.edu`

> [!NOTE]
> Overleaf / APS *Physical Review Letters* (`revtex4-2` `prl`) LaTeX sources are located in [`paper/main.tex`](main.tex) and [`paper/supplemental.tex`](supplemental.tex), with compiled PDFs [`paper/main.pdf`](main.pdf) and [`paper/supplemental.pdf`](supplemental.pdf), bibliography [`paper/references.bib`](references.bib), and Savchuk-style figures (at most 3 curves + data per panel) in [`paper/figures/`](figures/).

---

## Abstract

Two-particle transverse momentum correlations $G_2(\Delta\eta,\Delta\phi)$ and dynamical $\langle p_t\rangle$ fluctuations are investigated in (3+1)D causal relativistic viscous hydrodynamics constrained by lattice Quantum Chromodynamics (lQCD) susceptibilities. Transverse radial expansion boosts $\langle p_t\rangle$ and morphs fluid-frame energy-momentum fluctuations into laboratory-frame $p_t$ correlations, enhancing the near-side amplitude by nearly an order of magnitude over longitudinal expansion alone. Accounting for unsubtracted collective flow ($v_1\text{--}v_4$) and global momentum conservation describes ALICE $G_2$ projections, harmonic correlators $V_{1\Delta\text{--}3\Delta}(p_t)$, and RHIC + LHC $\langle p_t\rangle$ fluctuations for pre-equilibrium balancing width $\sigma_0^\eta \approx 4$.

---

## Main Letter

### 1. Equation of State & Conserved Susceptibilities

![HotQCD Speed of Sound and Conserved Energy-Momentum Susceptibilities](../docs/figures/prl_sources_eos.png)

Our analytic $(2+1)$-flavor lQCD crossover parameterization satisfies $T\,ds/d\epsilon = 1$ identically, matches the HotQCD softest point $c_{s,\min}^2 = 0.145$ near $T \approx 0.146\ \mathrm{GeV}$ and the CMS $\mathrm{PbPb}$ extraction $c_s^2(0.219\ \mathrm{GeV}) = 0.241 \pm 0.016$, and reproduces the lattice susceptibilities $\chi_{EE}/T^4 = C_V/T^3$ and $\chi_{PP}/T^4 = s/T^3$ that source distinct-pair energy-momentum balancing correlations.

### 2. (3+1)D Continuation of $G_2(\Delta\eta)$ Across Pre-Equilibrium Widths $\sigma_0^\eta \in \{8, 4, 2\}$

![3+1D Continuation of G2(Delta eta) vs ALICE 0-5% PbPb Data](../docs/figures/prl_g2_deta_3panel.png)

Radial collective expansion boosts accepted $\langle p_t\rangle$ from $470$ to $648\ \mathrm{MeV}$ and morphs fluid-frame $\chi_{EE}$ and $\chi_{PP}$ correlations into laboratory-frame $p_t$–$p_t$ correlations ($10.3\times$ enhancement over zero radial boost). Matching both the peak height and wings of ALICE $0\text{--}5\%$ $\mathrm{PbPb}$ data in causal (3+1)D Israel-Stewart hydrodynamics favors $\eta_s/s = 0.24 \approx 3/(4\pi)$ ($\tau_\pi = 2.6\,\eta_s/(sT)$, $\tau_0 = 0.42\ \mathrm{fm}/c$, $\tau_f = 10.1\ \mathrm{fm}/c$, $T_f \approx 140\ \mathrm{MeV}$). Turning off hydrodynamic thermal fluctuations (`no hydro fluc.`, dotted black lines) leaves only a shallow, nearly flat flow background ($\le 1.6\times 10^{-4}$), demonstrating that hydrodynamic thermal fluctuations (`hydro fluc.`, dashed blue lines) generate $\sim 75\%$ of the near-side $G_2(\Delta\eta)$ peak and all of its ridge curvature, combining with the surviving flow background (`full`, solid blue lines) to describe the ALICE data across $|\Delta\eta| \le 1.55$ for $\sigma_0^\eta = 4$.

### 3. Azimuthal $G_2(\Delta\phi)$ Modulation & Centrality Widths

![Azimuthal G2(Delta phi) and Centrality Widths](../docs/figures/prl_g2_dphi_and_widths.png)

Reproduces the azimuthal modulation $G_2(\Delta\phi) - \langle G_2\rangle$ across $0\text{--}5\%$ and $30\text{--}40\%$ $\mathrm{PbPb}$ collisions, captures viscous longitudinal broadening from peripheral to central collisions ($\sigma_{\Delta\eta}^{\mathrm{2D}}: 0.57 \to 0.66$, $\sigma_{\Delta\eta}^{\mathrm{1D}}: 0.59 \to 0.74$) together with the odd-harmonic separation between 1D and 2D widths, and describes radial-flow azimuthal focusing ($\sigma_{\Delta\phi}: 0.51 \to 0.47\ \mathrm{rad}$).

### 4. Dynamical $\langle p_t\rangle$ Fluctuations & Long-Range Harmonics $V_{1\Delta\text{--}3\Delta}(p_t)$

![Dynamical pt Fluctuations and ALICE Harmonics](../docs/figures/prl_pt_and_harmonics.png)

Simultaneously describes centrality-dependent dynamical $\langle p_t\rangle$ fluctuations across STAR $\mathrm{AuAu}$ $200\ \mathrm{GeV}$ and ALICE $\mathrm{PbPb}$ $2.76\ \mathrm{TeV}$ data (isolating the parameter-free thermal QGP lower bound) as well as ALICE $0\text{--}10\%$ long-range ($|\Delta\eta| > 0.8$) harmonics $V_{2\Delta}(p_t)$, $V_{3\Delta}(p_t)$, and dipolar $V_{1\Delta}(p_t)$ (including its global-momentum-recoil sign reversal near $p_t \approx 1.25\ \mathrm{GeV}/c$).

---

## Supplemental Material S1. Comparison with the Kapusta–Müller–Stephanov FDT Formulation

![Supplemental Fig. S1: Pratt vs Kapusta-FDT](../docs/figures/appendix_kapusta_vs_pratt.png)

Initializing Kapusta–FDT noise from $\delta\Phi_0 = 0$ omits the negative pre-equilibrium balancing correlation at $\tau_0$ ($9.9\times 10^{-4}$ vs. $6.4\times 10^{-4}$ zero-lag peak) while local momentum conservation of derivative stress kicks $D_\mu\xi^{\mu\nu}$ produces compensating troughs near $|\Delta\eta| \approx 0.9$ ($\sigma_{\Delta\eta} = 0.26$); supplying balanced $\tau_0$ susceptibilities $\mathbf{\Sigma}(\tau_0)$ recovers Pratt across all resolved wavelengths $|\Delta\eta| \gtrsim 0.85$.

---

## Supplemental Material S2. Spectral Local-Rest-Frame and Backward Adjoint Algorithm

![Supplemental Fig. S2: Spectral Convergence and 3+1D Milne Energy Conservation](../docs/figures/appendix_algorithm_verification.png)

Demonstrates exponential spatial convergence of Fourier spectral collocation relative to 2nd- and 4th-order finite differences alongside quadratic $\mathcal{O}(\Delta\tau^2)$ convergence of 3+1D nonlinear Milne work-energy conservation.

---

## Acknowledgments & AI Usage Disclosure

Generative AI tools (Google DeepMind Antigravity powered by Gemini) were used to assist with GPU spectral software implementation, automated verification testing, figure generation scripts, and manuscript drafting and editing. The author independently verified all analytical derivations, numerical calculations, experimental data comparisons, citations, and physical conclusions, and assumes full responsibility for the content of this Letter.
