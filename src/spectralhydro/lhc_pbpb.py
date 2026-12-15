"""3+1D Causal Israel-Stewart Continuation of Savchuk (2025) G_2 Correlator & LHC Pb+Pb Data.

Direct (3+1)D spectral-adjoint continuation of:
  - O. Savchuk, "Sensitivity of transverse momentum correlations to early-stage and thermal
    fluctuations," J. Phys. G: Nucl. Part. Phys. 52, 035106 (2025) [arXiv:2402.12504]
  - O. Savchuk and S. Pratt, Phys. Rev. C 109, 024910 (2024) [arXiv:2311.02046]

compared directly against official LHC & Lattice QCD benchmark datasets:
  1. ALICE Collaboration, Pb+Pb sqrt(s_NN) = 2.76 TeV two-particle transverse-momentum
     correlations G_2^{CI}(Delta eta, Delta varphi), Phys. Lett. B 804, 135375 (2020)
     [HEPData DOI: 10.17182/hepdata.93887].
  2. HotQCD Collaboration, (2+1)-flavor Lattice QCD Equation of State and conserved-energy
     susceptibility C_V/T^3 = chi_{EE}/T^4, Phys. Rev. D 90, 094503 (2014) [arXiv:1407.6387].
  3. CMS Collaboration, Pb+Pb sqrt(s_NN) = 5.02 TeV speed of sound c_s^2(T_eff),
     Rep. Prog. Phys. 87, 077801 (2024) [arXiv:2401.06896].
  4. ALICE Collaboration, Pb+Pb sqrt(s_NN) = 2.76 TeV event-by-event mean-p_T fluctuations,
     Eur. Phys. J. C 74, 3077 (2014) [HEPData DOI: 10.17182/hepdata.66332].
  5. ALICE Collaboration, Pb+Pb sqrt(s_NN) = 2.76 TeV soft-particle harmonic decomposition
     V_{n,Delta}(p_T), Phys. Lett. B 708, 249 (2012) [HEPData DOI: 10.17182/hepdata.58523].
"""

from __future__ import annotations

from functools import partial
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import least_squares
from scipy.special import roots_legendre

from spectralhydro.basis import canonical_lorentz_boost, coeffs_to_shear_3x3
from spectralhydro.bjorken_background import solve_bjorken_background
from spectralhydro.eos import TransportEOS
from spectralhydro.inhomogeneous import (
    _etd_phi_functions,
    _stiff_relaxation_rates,
    make_spectral_wavenumbers_and_filter,
    nonlinear_milne_rhs,
    pointwise_noise_coupling_and_variance,
    spectral_filter_field,
)
from spectralhydro.ridge_and_responses import (
    adjoint_fdt_covariance_and_g0,
    compute_initial_flux_tube_covariance,
)
from spectralhydro.star_auau import (
    HBARC_GEV_FM,
    GlauberInitialState,
    _SPECIES_G_EFF,
    _SPECIES_MASS_FM,
)

_GL_PT12_X, _GL_PT12_W = roots_legendre(12)
_GL_ETAP8_X, _GL_ETAP8_W = roots_legendre(8)

# Woods-Saxon parameters for 208Pb + 208Pb at sqrt(s_NN) = 2.76 TeV
A_PB = 208.0
R_WS_PB_FM = 6.62
A_WS_PB_FM = 0.546
SIGMA_NN_276TEV_FM2 = 6.40  # 64 mb inelastic nucleon-nucleon cross section at 2.76 TeV

# HOTQCD (55, 13)
_HOTQCD_TABLE1 = np.array([[1.300e+02, 1.010e+00, 1.450e-01, 4.390e-01, 5.450e-02, 2.330e+00, 2.450e-01, 2.770e+00, 2.950e-01,
  1.650e+01, 1.950e+00, 1.680e-01, 1.050e-02],
 [1.350e+02, 1.210e+00, 2.200e-01, 4.810e-01, 6.800e-02, 2.650e+00, 3.650e-01, 3.130e+00, 4.250e-01,
  2.040e+01, 3.050e+00, 1.530e-01, 1.100e-02],
 [1.400e+02, 1.460e+00, 2.450e-01, 5.290e-01, 7.350e-02, 3.050e+00, 4.200e-01, 3.580e+00, 4.850e-01,
  2.450e+01, 3.300e+00, 1.460e-01, 8.500e-03],
 [1.450e+02, 1.760e+00, 2.750e-01, 5.860e-01, 8.000e-02, 3.520e+00, 4.700e-01, 4.110e+00, 5.350e-01,
  2.860e+01, 3.500e+00, 1.440e-01, 6.500e-03],
 [1.500e+02, 2.090e+00, 2.950e-01, 6.510e-01, 8.700e-02, 4.050e+00, 5.100e-01, 4.700e+00, 5.900e-01,
  3.260e+01, 3.600e+00, 1.440e-01, 6.500e-03],
 [1.550e+02, 2.430e+00, 3.150e-01, 7.260e-01, 9.500e-02, 4.610e+00, 5.500e-01, 5.340e+00, 6.350e-01,
  3.620e+01, 3.550e+00, 1.480e-01, 7.000e-03],
 [1.600e+02, 2.760e+00, 3.200e-01, 8.080e-01, 1.025e-01, 5.190e+00, 5.800e-01, 6.000e+00, 6.700e-01,
  3.930e+01, 3.350e+00, 1.530e-01, 8.500e-03],
 [1.650e+02, 3.070e+00, 3.150e-01, 8.980e-01, 1.100e-01, 5.760e+00, 5.950e-01, 6.660e+00, 6.950e-01,
  4.180e+01, 3.100e+00, 1.590e-01, 9.500e-03],
 [1.700e+02, 3.340e+00, 3.050e-01, 9.940e-01, 1.165e-01, 6.320e+00, 6.000e-01, 7.320e+00, 7.050e-01,
  4.380e+01, 2.800e+00, 1.670e-01, 1.000e-02],
 [1.750e+02, 3.560e+00, 2.850e-01, 1.094e+00, 1.225e-01, 6.850e+00, 6.000e-01, 7.940e+00, 7.100e-01,
  4.520e+01, 2.500e+00, 1.760e-01, 1.050e-02],
 [1.800e+02, 3.740e+00, 2.600e-01, 1.197e+00, 1.275e-01, 7.330e+00, 5.900e-01, 8.530e+00, 7.050e-01,
  4.620e+01, 2.250e+00, 1.850e-01, 1.050e-02],
 [1.850e+02, 3.880e+00, 2.400e-01, 1.302e+00, 1.315e-01, 7.780e+00, 5.750e-01, 9.080e+00, 7.100e-01,
  4.700e+01, 2.050e+00, 1.940e-01, 1.050e-02],
 [1.900e+02, 3.970e+00, 2.050e-01, 1.406e+00, 1.350e-01, 8.190e+00, 5.650e-01, 9.600e+00, 6.850e-01,
  4.750e+01, 1.800e+00, 2.020e-01, 1.000e-02],
 [1.950e+02, 4.030e+00, 1.750e-01, 1.510e+00, 1.380e-01, 8.560e+00, 5.500e-01, 1.007e+01, 6.750e-01,
  4.790e+01, 1.650e+00, 2.100e-01, 1.000e-02],
 [2.000e+02, 4.050e+00, 1.500e-01, 1.613e+00, 1.405e-01, 8.890e+00, 5.300e-01, 1.050e+01, 6.600e-01,
  4.810e+01, 1.550e+00, 2.180e-01, 1.000e-02],
 [2.050e+02, 4.050e+00, 1.400e-01, 1.713e+00, 1.425e-01, 9.190e+00, 5.100e-01, 1.090e+01, 6.400e-01,
  4.840e+01, 1.550e+00, 2.250e-01, 1.000e-02],
 [2.100e+02, 4.030e+00, 1.500e-01, 1.810e+00, 1.430e-01, 9.460e+00, 4.900e-01, 1.127e+01, 6.300e-01,
  4.860e+01, 1.600e+00, 2.320e-01, 1.000e-02],
 [2.150e+02, 3.990e+00, 1.600e-01, 1.904e+00, 1.440e-01, 9.700e+00, 4.750e-01, 1.161e+01, 6.100e-01,
  4.880e+01, 1.650e+00, 2.380e-01, 9.500e-03],
 [2.200e+02, 3.940e+00, 1.700e-01, 1.995e+00, 1.440e-01, 9.930e+00, 4.650e-01, 1.192e+01, 6.000e-01,
  4.910e+01, 1.750e+00, 2.430e-01, 9.000e-03],
 [2.250e+02, 3.880e+00, 1.750e-01, 2.083e+00, 1.445e-01, 1.013e+01, 4.550e-01, 1.221e+01, 5.850e-01,
  4.940e+01, 1.800e+00, 2.470e-01, 8.500e-03],
 [2.300e+02, 3.820e+00, 1.800e-01, 2.168e+00, 1.445e-01, 1.032e+01, 4.450e-01, 1.249e+01, 5.850e-01,
  4.980e+01, 1.850e+00, 2.510e-01, 8.000e-03],
 [2.350e+02, 3.760e+00, 1.850e-01, 2.249e+00, 1.435e-01, 1.050e+01, 4.450e-01, 1.275e+01, 5.850e-01,
  5.030e+01, 1.900e+00, 2.540e-01, 7.500e-03],
 [2.400e+02, 3.690e+00, 1.900e-01, 2.328e+00, 1.435e-01, 1.068e+01, 4.400e-01, 1.300e+01, 5.800e-01,
  5.070e+01, 1.900e+00, 2.560e-01, 7.500e-03],
 [2.450e+02, 3.630e+00, 1.950e-01, 2.403e+00, 1.435e-01, 1.084e+01, 4.400e-01, 1.324e+01, 5.750e-01,
  5.110e+01, 1.900e+00, 2.590e-01, 7.000e-03],
 [2.500e+02, 3.570e+00, 2.000e-01, 2.476e+00, 1.425e-01, 1.099e+01, 4.400e-01, 1.347e+01, 5.700e-01,
  5.150e+01, 1.900e+00, 2.610e-01, 6.500e-03],
 [2.550e+02, 3.500e+00, 2.050e-01, 2.546e+00, 1.425e-01, 1.114e+01, 4.400e-01, 1.368e+01, 5.700e-01,
  5.190e+01, 1.900e+00, 2.640e-01, 6.500e-03],
 [2.600e+02, 3.440e+00, 2.100e-01, 2.613e+00, 1.425e-01, 1.128e+01, 4.400e-01, 1.389e+01, 5.750e-01,
  5.220e+01, 1.900e+00, 2.660e-01, 6.500e-03],
 [2.650e+02, 3.380e+00, 2.100e-01, 2.678e+00, 1.415e-01, 1.141e+01, 4.400e-01, 1.409e+01, 5.750e-01,
  5.250e+01, 1.850e+00, 2.680e-01, 6.000e-03],
 [2.700e+02, 3.320e+00, 2.100e-01, 2.741e+00, 1.415e-01, 1.154e+01, 4.400e-01, 1.428e+01, 5.700e-01,
  5.280e+01, 1.800e+00, 2.700e-01, 6.000e-03],
 [2.750e+02, 3.260e+00, 2.100e-01, 2.801e+00, 1.410e-01, 1.166e+01, 4.400e-01, 1.446e+01, 5.700e-01,
  5.310e+01, 1.800e+00, 2.720e-01, 5.500e-03],
 [2.800e+02, 3.200e+00, 2.100e-01, 2.859e+00, 1.405e-01, 1.177e+01, 4.350e-01, 1.463e+01, 5.700e-01,
  5.330e+01, 1.750e+00, 2.740e-01, 5.500e-03],
 [2.850e+02, 3.140e+00, 2.100e-01, 2.915e+00, 1.405e-01, 1.188e+01, 4.300e-01, 1.480e+01, 5.700e-01,
  5.360e+01, 1.750e+00, 2.760e-01, 5.000e-03],
 [2.900e+02, 3.080e+00, 2.100e-01, 2.969e+00, 1.400e-01, 1.199e+01, 4.300e-01, 1.495e+01, 5.650e-01,
  5.380e+01, 1.700e+00, 2.780e-01, 5.000e-03],
 [2.950e+02, 3.020e+00, 2.050e-01, 3.021e+00, 1.400e-01, 1.208e+01, 4.300e-01, 1.511e+01, 5.600e-01,
  5.400e+01, 1.700e+00, 2.800e-01, 5.000e-03],
 [3.000e+02, 2.960e+00, 2.050e-01, 3.072e+00, 1.395e-01, 1.218e+01, 4.300e-01, 1.525e+01, 5.600e-01,
  5.420e+01, 1.700e+00, 2.820e-01, 5.500e-03],
 [3.050e+02, 2.910e+00, 2.050e-01, 3.120e+00, 1.390e-01, 1.227e+01, 4.250e-01, 1.539e+01, 5.550e-01,
  5.430e+01, 1.700e+00, 2.830e-01, 5.500e-03],
 [3.100e+02, 2.850e+00, 2.000e-01, 3.167e+00, 1.390e-01, 1.235e+01, 4.200e-01, 1.552e+01, 5.550e-01,
  5.450e+01, 1.700e+00, 2.850e-01, 6.000e-03],
 [3.150e+02, 2.790e+00, 1.950e-01, 3.212e+00, 1.385e-01, 1.243e+01, 4.200e-01, 1.564e+01, 5.550e-01,
  5.460e+01, 1.700e+00, 2.860e-01, 6.000e-03],
 [3.200e+02, 2.740e+00, 1.950e-01, 3.256e+00, 1.385e-01, 1.251e+01, 4.150e-01, 1.576e+01, 5.500e-01,
  5.480e+01, 1.700e+00, 2.880e-01, 6.000e-03],
 [3.250e+02, 2.690e+00, 1.950e-01, 3.298e+00, 1.380e-01, 1.258e+01, 4.150e-01, 1.588e+01, 5.450e-01,
  5.490e+01, 1.700e+00, 2.890e-01, 6.500e-03],
 [3.300e+02, 2.630e+00, 1.900e-01, 3.338e+00, 1.375e-01, 1.265e+01, 4.100e-01, 1.599e+01, 5.400e-01,
  5.500e+01, 1.700e+00, 2.910e-01, 6.500e-03],
 [3.350e+02, 2.580e+00, 1.900e-01, 3.377e+00, 1.375e-01, 1.271e+01, 4.100e-01, 1.609e+01, 5.400e-01,
  5.510e+01, 1.750e+00, 2.920e-01, 6.500e-03],
 [3.400e+02, 2.530e+00, 1.900e-01, 3.415e+00, 1.370e-01, 1.278e+01, 4.050e-01, 1.619e+01, 5.350e-01,
  5.520e+01, 1.750e+00, 2.930e-01, 7.000e-03],
 [3.450e+02, 2.480e+00, 1.950e-01, 3.452e+00, 1.365e-01, 1.283e+01, 4.050e-01, 1.629e+01, 5.350e-01,
  5.530e+01, 1.750e+00, 2.940e-01, 7.000e-03],
 [3.500e+02, 2.430e+00, 1.950e-01, 3.487e+00, 1.360e-01, 1.289e+01, 4.000e-01, 1.638e+01, 5.300e-01,
  5.540e+01, 1.850e+00, 2.960e-01, 7.000e-03],
 [3.550e+02, 2.380e+00, 1.950e-01, 3.521e+00, 1.355e-01, 1.294e+01, 4.000e-01, 1.647e+01, 5.300e-01,
  5.550e+01, 1.850e+00, 2.970e-01, 7.000e-03],
 [3.600e+02, 2.330e+00, 2.000e-01, 3.554e+00, 1.355e-01, 1.300e+01, 4.000e-01, 1.655e+01, 5.300e-01,
  5.560e+01, 1.850e+00, 2.980e-01, 7.000e-03],
 [3.650e+02, 2.290e+00, 2.050e-01, 3.586e+00, 1.345e-01, 1.304e+01, 4.000e-01, 1.663e+01, 5.300e-01,
  5.570e+01, 1.900e+00, 2.990e-01, 7.000e-03],
 [3.700e+02, 2.240e+00, 2.050e-01, 3.617e+00, 1.345e-01, 1.309e+01, 4.000e-01, 1.671e+01, 5.300e-01,
  5.580e+01, 1.950e+00, 3.000e-01, 7.000e-03],
 [3.750e+02, 2.200e+00, 2.050e-01, 3.647e+00, 1.340e-01, 1.314e+01, 4.000e-01, 1.678e+01, 5.300e-01,
  5.580e+01, 1.950e+00, 3.010e-01, 7.000e-03],
 [3.800e+02, 2.150e+00, 2.150e-01, 3.675e+00, 1.335e-01, 1.318e+01, 4.000e-01, 1.685e+01, 5.300e-01,
  5.590e+01, 2.000e+00, 3.020e-01, 7.000e-03],
 [3.850e+02, 2.110e+00, 2.150e-01, 3.703e+00, 1.335e-01, 1.322e+01, 4.050e-01, 1.692e+01, 5.300e-01,
  5.600e+01, 2.000e+00, 3.020e-01, 7.000e-03],
 [3.900e+02, 2.070e+00, 2.150e-01, 3.730e+00, 1.325e-01, 1.326e+01, 4.050e-01, 1.699e+01, 5.300e-01,
  5.610e+01, 2.050e+00, 3.030e-01, 7.000e-03],
 [3.950e+02, 2.030e+00, 2.200e-01, 3.756e+00, 1.325e-01, 1.330e+01, 4.050e-01, 1.705e+01, 5.300e-01,
  5.620e+01, 2.050e+00, 3.040e-01, 7.000e-03],
 [4.000e+02, 1.990e+00, 2.200e-01, 3.782e+00, 1.320e-01, 1.334e+01, 4.050e-01, 1.712e+01, 5.300e-01,
  5.620e+01, 2.100e+00, 3.040e-01, 7.000e-03]], dtype=np.float64)

_F14 = np.array([[-1.5484e+00,  8.6020e-04,  1.6700e-05,  5.4300e-05],
 [-1.4452e+00,  8.8490e-04,  1.1000e-05,  4.3300e-05],
 [-1.3419e+00,  9.0830e-04,  9.2000e-06,  3.0200e-05],
 [-1.2387e+00,  9.5790e-04,  7.8000e-06,  1.1600e-05],
 [-1.1355e+00,  1.0014e-03,  7.1000e-06,  1.2100e-05],
 [-1.0323e+00,  1.0419e-03,  6.4000e-06,  1.2000e-05],
 [-9.2903e-01,  1.0842e-03,  5.7000e-06,  1.6500e-05],
 [-8.2581e-01,  1.1146e-03,  5.4000e-06,  2.2600e-05],
 [-7.2258e-01,  1.1475e-03,  5.7000e-06,  2.4900e-05],
 [-6.1935e-01,  1.1961e-03,  4.8000e-06,  2.5600e-05],
 [-5.1613e-01,  1.2418e-03,  4.7000e-06,  2.4500e-05],
 [-4.1290e-01,  1.2858e-03,  4.3000e-06,  2.4900e-05],
 [-3.0968e-01,  1.3213e-03,  4.9000e-06,  1.8100e-05],
 [-2.0645e-01,  1.3167e-03,  4.0000e-06,  1.4800e-05],
 [-1.0323e-01,  1.2565e-03,  3.9000e-06,  7.3100e-05],
 [ 1.0323e-01,  1.2565e-03,  3.9000e-06,  7.3100e-05],
 [ 2.0645e-01,  1.3167e-03,  4.0000e-06,  1.4800e-05],
 [ 3.0968e-01,  1.3213e-03,  4.9000e-06,  1.8100e-05],
 [ 4.1290e-01,  1.2858e-03,  4.3000e-06,  2.4900e-05],
 [ 5.1613e-01,  1.2418e-03,  4.7000e-06,  2.4500e-05],
 [ 6.1935e-01,  1.1961e-03,  4.8000e-06,  2.5600e-05],
 [ 7.2258e-01,  1.1475e-03,  5.7000e-06,  2.4900e-05],
 [ 8.2581e-01,  1.1146e-03,  5.4000e-06,  2.2600e-05],
 [ 9.2903e-01,  1.0842e-03,  5.7000e-06,  1.6500e-05],
 [ 1.0323e+00,  1.0419e-03,  6.4000e-06,  1.2000e-05],
 [ 1.1355e+00,  1.0014e-03,  7.1000e-06,  1.2100e-05],
 [ 1.2387e+00,  9.5790e-04,  7.8000e-06,  1.1600e-05],
 [ 1.3419e+00,  9.0830e-04,  9.2000e-06,  3.0200e-05],
 [ 1.4452e+00,  8.8490e-04,  1.1000e-05,  4.3300e-05],
 [ 1.5484e+00,  8.6020e-04,  1.6700e-05,  5.4300e-05]], dtype=np.float64)

_F15 = np.array([[-1.5484e+00,  3.2770e-03,  4.0700e-05,  8.8100e-05],
 [-1.4452e+00,  3.4935e-03,  3.0500e-05,  6.8900e-05],
 [-1.3419e+00,  3.7085e-03,  2.5500e-05,  6.6500e-05],
 [-1.2387e+00,  3.9205e-03,  2.1400e-05,  7.2000e-05],
 [-1.1355e+00,  4.1680e-03,  1.8300e-05,  2.9900e-05],
 [-1.0323e+00,  4.4134e-03,  1.8400e-05,  6.8000e-05],
 [-9.2903e-01,  4.7351e-03,  1.9800e-05,  5.2400e-05],
 [-8.2581e-01,  5.0119e-03,  1.4100e-05,  3.3500e-05],
 [-7.2258e-01,  5.3380e-03,  1.4700e-05,  1.4200e-05],
 [-6.1935e-01,  5.6821e-03,  1.5600e-05,  2.0600e-05],
 [-5.1613e-01,  5.9696e-03,  1.3000e-05,  2.7000e-05],
 [-4.1290e-01,  6.2448e-03,  1.2600e-05,  3.1600e-05],
 [-3.0968e-01,  6.4695e-03,  1.2500e-05,  2.9200e-05],
 [-2.0645e-01,  6.6016e-03,  1.1000e-05,  1.2700e-05],
 [-1.0323e-01,  6.8349e-03,  1.1100e-05,  1.2940e-04],
 [ 1.0323e-01,  6.8349e-03,  1.1100e-05,  1.2940e-04],
 [ 2.0645e-01,  6.6016e-03,  1.1000e-05,  1.2700e-05],
 [ 3.0968e-01,  6.4695e-03,  1.2500e-05,  2.9200e-05],
 [ 4.1290e-01,  6.2448e-03,  1.2600e-05,  3.1600e-05],
 [ 5.1613e-01,  5.9696e-03,  1.3000e-05,  2.7000e-05],
 [ 6.1935e-01,  5.6821e-03,  1.5600e-05,  2.0600e-05],
 [ 7.2258e-01,  5.3380e-03,  1.4700e-05,  1.4200e-05],
 [ 8.2581e-01,  5.0119e-03,  1.4100e-05,  3.3500e-05],
 [ 9.2903e-01,  4.7351e-03,  1.9800e-05,  5.2400e-05],
 [ 1.0323e+00,  4.4134e-03,  1.8400e-05,  6.8000e-05],
 [ 1.1355e+00,  4.1680e-03,  1.8300e-05,  2.9900e-05],
 [ 1.2387e+00,  3.9205e-03,  2.1400e-05,  7.2000e-05],
 [ 1.3419e+00,  3.7085e-03,  2.5500e-05,  6.6500e-05],
 [ 1.4452e+00,  3.4935e-03,  3.0500e-05,  6.8900e-05],
 [ 1.5484e+00,  3.2770e-03,  4.0700e-05,  8.8100e-05]], dtype=np.float64)

_F17 = np.array([[-1.5708e+00, -8.9710e-04,  8.2000e-06,  3.2900e-05],
 [-1.4835e+00, -1.2029e-03,  8.2000e-06,  3.5700e-05],
 [-1.3963e+00, -1.4232e-03,  8.2000e-06,  3.0700e-05],
 [-1.3090e+00, -1.5739e-03,  8.2000e-06,  4.1900e-05],
 [-1.2217e+00, -1.6356e-03,  8.2000e-06,  3.9700e-05],
 [-1.1345e+00, -1.5765e-03,  8.2000e-06,  5.4300e-05],
 [-1.0472e+00, -1.3817e-03,  8.2000e-06,  5.3300e-05],
 [-9.5993e-01, -1.0362e-03,  8.2000e-06,  5.6900e-05],
 [-8.7266e-01, -5.2070e-04,  8.2000e-06,  4.8700e-05],
 [-7.8540e-01,  1.0020e-04,  8.2000e-06,  2.2500e-05],
 [-6.9813e-01,  8.7730e-04,  8.2000e-06,  2.0900e-05],
 [-6.1087e-01,  1.7061e-03,  8.2000e-06,  1.5800e-05],
 [-5.2360e-01,  2.5640e-03,  8.2000e-06,  1.6400e-05],
 [-4.3633e-01,  3.4425e-03,  8.2000e-06,  3.5200e-05],
 [-3.4907e-01,  4.2295e-03,  8.2000e-06,  5.2700e-05],
 [-2.6180e-01,  4.9184e-03,  8.2000e-06,  5.6000e-05],
 [-1.7453e-01,  5.4235e-03,  8.2000e-06,  5.0100e-05],
 [-8.7266e-02,  5.7529e-03,  8.2000e-06,  5.4000e-05],
 [ 8.7266e-02,  5.7529e-03,  8.2000e-06,  5.4000e-05],
 [ 1.7453e-01,  5.4235e-03,  8.2000e-06,  5.0100e-05],
 [ 2.6180e-01,  4.9184e-03,  8.2000e-06,  5.6000e-05],
 [ 3.4907e-01,  4.2295e-03,  8.2000e-06,  5.2700e-05],
 [ 4.3633e-01,  3.4425e-03,  8.2000e-06,  3.5200e-05],
 [ 5.2360e-01,  2.5640e-03,  8.2000e-06,  1.6400e-05],
 [ 6.1087e-01,  1.7061e-03,  8.2000e-06,  1.5800e-05],
 [ 6.9813e-01,  8.7730e-04,  8.2000e-06,  2.0900e-05],
 [ 7.8540e-01,  1.0020e-04,  8.2000e-06,  2.2500e-05],
 [ 8.7266e-01, -5.2070e-04,  8.2000e-06,  4.8700e-05],
 [ 9.5993e-01, -1.0362e-03,  8.2000e-06,  5.6900e-05],
 [ 1.0472e+00, -1.3817e-03,  8.2000e-06,  5.3300e-05],
 [ 1.1345e+00, -1.5765e-03,  8.2000e-06,  5.4300e-05],
 [ 1.2217e+00, -1.6356e-03,  8.2000e-06,  3.9700e-05],
 [ 1.3090e+00, -1.5739e-03,  8.2000e-06,  4.1900e-05],
 [ 1.3963e+00, -1.4232e-03,  8.2000e-06,  3.0700e-05],
 [ 1.4835e+00, -1.2029e-03,  8.2000e-06,  3.5700e-05],
 [ 1.5708e+00, -8.9710e-04,  8.2000e-06,  3.2900e-05],
 [ 1.6581e+00, -5.7180e-04,  8.2000e-06,  2.6700e-05],
 [ 1.7453e+00, -2.4250e-04,  8.2000e-06,  2.7200e-05],
 [ 1.8326e+00,  8.6900e-05,  8.2000e-06,  2.5300e-05],
 [ 1.9199e+00,  3.9980e-04,  8.2000e-06,  2.8600e-05],
 [ 2.0071e+00,  6.9480e-04,  8.2000e-06,  2.3000e-05],
 [ 2.0944e+00,  9.5320e-04,  8.2000e-06,  2.0900e-05],
 [ 2.1817e+00,  1.1822e-03,  8.2000e-06,  2.1000e-05],
 [ 2.2689e+00,  1.3884e-03,  8.2000e-06,  1.6800e-05],
 [ 2.3562e+00,  1.5733e-03,  8.2000e-06,  1.3000e-05],
 [ 2.4435e+00,  1.6981e-03,  8.2000e-06,  1.8700e-05],
 [ 2.5307e+00,  1.8067e-03,  8.2000e-06,  1.7200e-05],
 [ 2.6180e+00,  1.8776e-03,  8.2000e-06,  2.7200e-05],
 [ 2.7053e+00,  1.9580e-03,  8.2000e-06,  3.3500e-05],
 [ 2.7925e+00,  2.0211e-03,  8.2000e-06,  1.8900e-05],
 [ 2.8798e+00,  2.0430e-03,  8.2000e-06,  3.7900e-05],
 [ 2.9671e+00,  2.0888e-03,  8.2000e-06,  3.3600e-05],
 [ 3.0543e+00,  2.0962e-03,  8.2000e-06,  3.1600e-05],
 [ 3.1416e+00,  2.0929e-03,  8.2000e-06,  3.4400e-05],
 [ 3.2289e+00,  2.0962e-03,  8.2000e-06,  3.1600e-05],
 [ 3.3161e+00,  2.0888e-03,  8.2000e-06,  3.3600e-05],
 [ 3.4034e+00,  2.0430e-03,  8.2000e-06,  3.7900e-05],
 [ 3.4907e+00,  2.0211e-03,  8.2000e-06,  1.8900e-05],
 [ 3.5779e+00,  1.9580e-03,  8.2000e-06,  3.3500e-05],
 [ 3.6652e+00,  1.8776e-03,  8.2000e-06,  2.7200e-05],
 [ 3.7525e+00,  1.8067e-03,  8.2000e-06,  1.7200e-05],
 [ 3.8397e+00,  1.6981e-03,  8.2000e-06,  1.8700e-05],
 [ 3.9270e+00,  1.5733e-03,  8.2000e-06,  1.3000e-05],
 [ 4.0143e+00,  1.3884e-03,  8.2000e-06,  1.6800e-05],
 [ 4.1015e+00,  1.1822e-03,  8.2000e-06,  2.1000e-05],
 [ 4.1888e+00,  9.5320e-04,  8.2000e-06,  2.0900e-05],
 [ 4.2761e+00,  6.9480e-04,  8.2000e-06,  2.3000e-05],
 [ 4.3633e+00,  3.9980e-04,  8.2000e-06,  2.8600e-05],
 [ 4.4506e+00,  8.6900e-05,  8.2000e-06,  2.5300e-05],
 [ 4.5379e+00, -2.4250e-04,  8.2000e-06,  2.7200e-05],
 [ 4.6251e+00, -5.7180e-04,  8.2000e-06,  2.6700e-05]], dtype=np.float64)

_F18 = np.array([[-1.5708e+00, -2.1134e-02,  2.1900e-05,  2.3880e-04],
 [-1.4835e+00, -2.1472e-02,  2.1900e-05,  2.7190e-04],
 [-1.3963e+00, -2.1084e-02,  2.1900e-05,  2.8110e-04],
 [-1.3090e+00, -1.9860e-02,  2.1900e-05,  2.5920e-04],
 [-1.2217e+00, -1.7839e-02,  2.1900e-05,  2.2330e-04],
 [-1.1345e+00, -1.5008e-02,  2.1900e-05,  2.1840e-04],
 [-1.0472e+00, -1.1481e-02,  2.1900e-05,  2.1660e-04],
 [-9.5993e-01, -7.2150e-03,  2.1900e-05,  1.9700e-04],
 [-8.7266e-01, -2.3592e-03,  2.1900e-05,  1.2410e-04],
 [-7.8540e-01,  2.9786e-03,  2.1900e-05,  8.8100e-05],
 [-6.9813e-01,  8.5988e-03,  2.1900e-05,  1.5100e-05],
 [-6.1087e-01,  1.4361e-02,  2.1900e-05,  3.8700e-05],
 [-5.2360e-01,  2.0028e-02,  2.1900e-05,  1.2590e-04],
 [-4.3633e-01,  2.5365e-02,  2.1900e-05,  1.7800e-04],
 [-3.4907e-01,  3.0178e-02,  2.1900e-05,  2.4290e-04],
 [-2.6180e-01,  3.4172e-02,  2.1900e-05,  2.7680e-04],
 [-1.7453e-01,  3.7236e-02,  2.1900e-05,  3.1380e-04],
 [-8.7266e-02,  3.9342e-02,  2.1900e-05,  1.8980e-04],
 [ 8.7266e-02,  3.9342e-02,  2.1900e-05,  1.8980e-04],
 [ 1.7453e-01,  3.7236e-02,  2.1900e-05,  3.1380e-04],
 [ 2.6180e-01,  3.4172e-02,  2.1900e-05,  2.7680e-04],
 [ 3.4907e-01,  3.0178e-02,  2.1900e-05,  2.4290e-04],
 [ 4.3633e-01,  2.5365e-02,  2.1900e-05,  1.7800e-04],
 [ 5.2360e-01,  2.0028e-02,  2.1900e-05,  1.2590e-04],
 [ 6.1087e-01,  1.4361e-02,  2.1900e-05,  3.8700e-05],
 [ 6.9813e-01,  8.5988e-03,  2.1900e-05,  1.5100e-05],
 [ 7.8540e-01,  2.9786e-03,  2.1900e-05,  8.8100e-05],
 [ 8.7266e-01, -2.3592e-03,  2.1900e-05,  1.2410e-04],
 [ 9.5993e-01, -7.2150e-03,  2.1900e-05,  1.9700e-04],
 [ 1.0472e+00, -1.1481e-02,  2.1900e-05,  2.1660e-04],
 [ 1.1345e+00, -1.5008e-02,  2.1900e-05,  2.1840e-04],
 [ 1.2217e+00, -1.7839e-02,  2.1900e-05,  2.2330e-04],
 [ 1.3090e+00, -1.9860e-02,  2.1900e-05,  2.5920e-04],
 [ 1.3963e+00, -2.1084e-02,  2.1900e-05,  2.8110e-04],
 [ 1.4835e+00, -2.1472e-02,  2.1900e-05,  2.7190e-04],
 [ 1.5708e+00, -2.1134e-02,  2.1900e-05,  2.3880e-04],
 [ 1.6581e+00, -2.0007e-02,  2.1900e-05,  2.2700e-04],
 [ 1.7453e+00, -1.8224e-02,  2.1900e-05,  2.2120e-04],
 [ 1.8326e+00, -1.5888e-02,  2.1900e-05,  1.8610e-04],
 [ 1.9199e+00, -1.2923e-02,  2.1900e-05,  1.1300e-04],
 [ 2.0071e+00, -9.5631e-03,  2.1900e-05,  1.3360e-04],
 [ 2.0944e+00, -5.8219e-03,  2.1900e-05,  9.2100e-05],
 [ 2.1817e+00, -1.8147e-03,  2.1900e-05,  6.4700e-05],
 [ 2.2689e+00,  2.2897e-03,  2.1900e-05,  5.4200e-05],
 [ 2.3562e+00,  6.5674e-03,  2.1900e-05,  4.9000e-05],
 [ 2.4435e+00,  1.0670e-02,  2.1900e-05,  7.8500e-05],
 [ 2.5307e+00,  1.4600e-02,  2.1900e-05,  1.0310e-04],
 [ 2.6180e+00,  1.8299e-02,  2.1900e-05,  1.6120e-04],
 [ 2.7053e+00,  2.1562e-02,  2.1900e-05,  2.1590e-04],
 [ 2.7925e+00,  2.4383e-02,  2.1900e-05,  1.9770e-04],
 [ 2.8798e+00,  2.6689e-02,  2.1900e-05,  2.2740e-04],
 [ 2.9671e+00,  2.8317e-02,  2.1900e-05,  2.1930e-04],
 [ 3.0543e+00,  2.9338e-02,  2.1900e-05,  2.6290e-04],
 [ 3.1416e+00,  2.9716e-02,  2.1900e-05,  2.1970e-04],
 [ 3.2289e+00,  2.9338e-02,  2.1900e-05,  2.6290e-04],
 [ 3.3161e+00,  2.8317e-02,  2.1900e-05,  2.1930e-04],
 [ 3.4034e+00,  2.6689e-02,  2.1900e-05,  2.2740e-04],
 [ 3.4907e+00,  2.4383e-02,  2.1900e-05,  1.9770e-04],
 [ 3.5779e+00,  2.1562e-02,  2.1900e-05,  2.1590e-04],
 [ 3.6652e+00,  1.8299e-02,  2.1900e-05,  1.6120e-04],
 [ 3.7525e+00,  1.4600e-02,  2.1900e-05,  1.0310e-04],
 [ 3.8397e+00,  1.0670e-02,  2.1900e-05,  7.8500e-05],
 [ 3.9270e+00,  6.5674e-03,  2.1900e-05,  4.9000e-05],
 [ 4.0143e+00,  2.2897e-03,  2.1900e-05,  5.4200e-05],
 [ 4.1015e+00, -1.8147e-03,  2.1900e-05,  6.4700e-05],
 [ 4.1888e+00, -5.8219e-03,  2.1900e-05,  9.2100e-05],
 [ 4.2761e+00, -9.5631e-03,  2.1900e-05,  1.3360e-04],
 [ 4.3633e+00, -1.2923e-02,  2.1900e-05,  1.1300e-04],
 [ 4.4506e+00, -1.5888e-02,  2.1900e-05,  1.8610e-04],
 [ 4.5379e+00, -1.8224e-02,  2.1900e-05,  2.2120e-04],
 [ 4.6251e+00, -2.0007e-02,  2.1900e-05,  2.2700e-04]], dtype=np.float64)

_F21 = np.array([[ 2.5000e+00,  6.8268e-01,  1.0998e-02,  1.1154e-01, -2.7764e-02],
 [ 7.5000e+00,  7.2620e-01,  1.3696e-02,  5.1295e-02, -2.9535e-02],
 [ 1.5000e+01,  7.0993e-01,  9.3750e-03,  4.0817e-02, -2.8873e-02],
 [ 2.5000e+01,  7.3154e-01,  1.0002e-02,  3.3689e-02, -2.9752e-02],
 [ 3.5000e+01,  7.0452e-01,  8.5040e-03,  2.9599e-02, -2.8653e-02],
 [ 4.5000e+01,  6.9269e-01,  8.2580e-03,  2.8536e-02, -2.8172e-02],
 [ 5.5000e+01,  6.5407e-01,  7.1750e-03,  2.6892e-02, -2.6601e-02],
 [ 6.5000e+01,  6.3406e-01,  6.2240e-03,  2.5787e-02, -2.5787e-02],
 [ 7.5000e+01,  5.8849e-01,  5.0450e-03,  2.3934e-02, -2.3934e-02]], dtype=np.float64)

_F22 = np.array([[2.5000e+00, 4.4733e-01, 1.9580e-03, 1.0078e-02],
 [7.5000e+00, 4.6219e-01, 1.9240e-03, 1.0413e-02],
 [1.5000e+01, 4.5146e-01, 1.3140e-03, 1.0171e-02],
 [2.5000e+01, 4.6250e-01, 1.3890e-03, 1.0420e-02],
 [3.5000e+01, 4.6964e-01, 1.4110e-03, 1.0581e-02],
 [4.5000e+01, 4.7941e-01, 1.4830e-03, 1.0801e-02],
 [5.5000e+01, 5.0008e-01, 1.7000e-03, 1.1267e-02],
 [6.5000e+01, 5.3598e-01, 1.9730e-03, 1.2075e-02],
 [7.5000e+01, 5.6843e-01, 2.4000e-03, 1.2807e-02]], dtype=np.float64)

_F4_2D = np.array([[ 3.8280e+02,  6.8268e-01,  1.0998e-02,  1.1154e-01, -2.7764e-02],
 [ 3.2970e+02,  7.2620e-01,  1.3696e-02,  5.1295e-02, -2.9535e-02],
 [ 2.6050e+02,  7.0993e-01,  9.3750e-03,  4.0817e-02, -2.8873e-02],
 [ 1.8640e+02,  7.3154e-01,  1.0002e-02,  3.3689e-02, -2.9752e-02],
 [ 1.2890e+02,  7.0452e-01,  8.5040e-03,  2.9599e-02, -2.8653e-02],
 [ 8.5000e+01,  6.9269e-01,  8.2580e-03,  2.8536e-02, -2.8172e-02],
 [ 5.2800e+01,  6.5407e-01,  7.1750e-03,  2.6892e-02, -2.6601e-02],
 [ 3.0000e+01,  6.3406e-01,  6.2240e-03,  2.5787e-02, -2.5787e-02],
 [ 1.5800e+01,  5.8849e-01,  5.0450e-03,  2.3934e-02, -2.3934e-02]], dtype=np.float64)

_F4_1D = np.array([[3.8280e+02, 7.5445e-01, 8.9800e-04, 2.1933e-02],
 [3.2970e+02, 7.6179e-01, 7.2200e-04, 2.2146e-02],
 [2.6050e+02, 7.2028e-01, 5.8200e-04, 2.0939e-02],
 [1.8640e+02, 7.0714e-01, 5.6100e-04, 2.0557e-02],
 [1.2890e+02, 6.7017e-01, 5.8100e-04, 1.9483e-02],
 [8.5000e+01, 6.3942e-01, 6.1100e-04, 1.8589e-02],
 [5.2800e+01, 6.0637e-01, 6.4800e-04, 1.7628e-02],
 [3.0000e+01, 5.7328e-01, 6.7600e-04, 1.6666e-02],
 [1.5800e+01, 5.4731e-01, 7.5000e-04, 1.5911e-02]], dtype=np.float64)

_ALICE_PT_T6 = np.array([[1.249e+01, 6.242e-02, 4.840e-04, 2.684e-03],
 [1.776e+01, 5.226e-02, 3.300e-04, 2.247e-03],
 [2.507e+01, 4.416e-02, 1.760e-04, 1.899e-03],
 [3.448e+01, 3.838e-02, 1.150e-04, 1.612e-03],
 [4.575e+01, 3.411e-02, 8.400e-05, 1.437e-03],
 [5.940e+01, 3.036e-02, 6.900e-05, 1.292e-03],
 [7.545e+01, 2.716e-02, 5.800e-05, 1.175e-03],
 [9.409e+01, 2.422e-02, 5.000e-05, 1.071e-03],
 [1.162e+02, 2.174e-02, 4.400e-05, 9.880e-04],
 [1.416e+02, 1.945e-02, 3.900e-05, 9.120e-04],
 [1.695e+02, 1.740e-02, 3.500e-05, 8.440e-04],
 [2.018e+02, 1.571e-02, 3.100e-05, 7.910e-04],
 [2.386e+02, 1.414e-02, 2.800e-05, 7.400e-04],
 [2.811e+02, 1.249e-02, 2.500e-05, 6.810e-04],
 [3.297e+02, 1.087e-02, 2.300e-05, 7.820e-04],
 [3.828e+02, 9.253e-03, 2.100e-05, 6.840e-04]], dtype=np.float64)

_ALICE_V1_DIAG = np.array([[ 3.75e-01,  2.50e-01,  5.00e-01,  2.08e-04,  5.90e-06],
 [ 6.25e-01,  5.00e-01,  7.50e-01,  1.93e-04,  8.40e-06],
 [ 8.75e-01,  7.50e-01,  1.00e+00,  8.82e-05,  1.28e-05],
 [ 1.25e+00,  1.00e+00,  1.50e+00, -2.41e-05,  1.32e-05],
 [ 1.75e+00,  1.50e+00,  2.00e+00,  8.69e-05,  3.88e-05]], dtype=np.float64)
_ALICE_V2_DIAG = np.array([[3.750e-01, 2.500e-01, 5.000e-01, 7.040e-04, 9.200e-06],
 [6.250e-01, 5.000e-01, 7.500e-01, 1.760e-03, 2.230e-05],
 [8.750e-01, 7.500e-01, 1.000e+00, 3.000e-03, 4.200e-05],
 [1.250e+00, 1.000e+00, 1.500e+00, 4.820e-03, 7.820e-05],
 [1.750e+00, 1.500e+00, 2.000e+00, 7.790e-03, 1.609e-04]], dtype=np.float64)
_ALICE_V3_DIAG = np.array([[3.75e-01, 2.50e-01, 5.00e-01, 1.13e-04, 5.40e-06],
 [6.25e-01, 5.00e-01, 7.50e-01, 3.86e-04, 9.70e-06],
 [8.75e-01, 7.50e-01, 1.00e+00, 8.48e-04, 1.71e-05],
 [1.25e+00, 1.00e+00, 1.50e+00, 1.75e-03, 3.09e-05],
 [1.75e+00, 1.50e+00, 2.00e+00, 3.53e-03, 7.90e-05]], dtype=np.float64)
_ALICE_V4_DIAG = np.array([[3.75e-01, 2.50e-01, 5.00e-01, 1.30e-05, 5.30e-06],
 [6.25e-01, 5.00e-01, 7.50e-01, 7.01e-05, 8.00e-06],
 [8.75e-01, 7.50e-01, 1.00e+00, 1.68e-04, 1.35e-05],
 [1.25e+00, 1.00e+00, 1.50e+00, 4.77e-04, 1.55e-05],
 [1.75e+00, 1.50e+00, 2.00e+00, 1.27e-03, 4.32e-05]], dtype=np.float64)

HOTQCD_2014_EOS_DATA = {
    "citation": "HotQCD Collaboration, Phys. Rev. D 90, 094503 (2014) [arXiv:1407.6387], Table I",
    "doi": "10.1103/PhysRevD.90.094503",
    "T_mev": _HOTQCD_TABLE1[:, 0],
    "trace_anomaly": _HOTQCD_TABLE1[:, 1],
    "trace_anomaly_err": _HOTQCD_TABLE1[:, 2],
    "p_over_T4": _HOTQCD_TABLE1[:, 3],
    "p_over_T4_err": _HOTQCD_TABLE1[:, 4],
    "eps_over_T4": _HOTQCD_TABLE1[:, 5],
    "eps_over_T4_err": _HOTQCD_TABLE1[:, 6],
    "s_over_T3": _HOTQCD_TABLE1[:, 7],
    "s_over_T3_err": _HOTQCD_TABLE1[:, 8],
    "cv_over_T3": _HOTQCD_TABLE1[:, 9],
    "cv_over_T3_err": _HOTQCD_TABLE1[:, 10],
    "cs2": _HOTQCD_TABLE1[:, 11],
    "cs2_err": _HOTQCD_TABLE1[:, 12],
    "chi_PP_over_T4": _HOTQCD_TABLE1[:, 7],
    "chi_PP_over_T4_err": _HOTQCD_TABLE1[:, 8],
    "chi_EE_over_T4": _HOTQCD_TABLE1[:, 9],
    "chi_EE_over_T4_err": _HOTQCD_TABLE1[:, 10],
}

CMS_2024_CS2_DATA = {
    "citation": "CMS Collaboration, Rep. Prog. Phys. 87, 077801 (2024) [arXiv:2401.06896]",
    "doi": "10.1088/1361-6633/ad4b9b",
    "T_eff_mev": 219.0,
    "T_eff_err_mev": 8.0,
    "cs2": 0.241,
    "cs2_stat": 0.002,
    "cs2_syst": 0.016,
    "cs2_err": float(np.hypot(0.002, 0.016)),
}

ALICE_276TEV_G2_DATA = {
    "citation": "ALICE Collaboration, Phys. Lett. B 804, 135375 (2020) [arXiv:1910.14393]",
    "doi": "10.17182/hepdata.93887",
    "acceptance": "0.20 <= p_T <= 2.00 GeV/c, |eta| < 0.8",
    # Central 0-5% near-side (|Delta varphi| < pi/2) longitudinal projection (Figure 1.4)
    "deta_0_5": _F14[:, 0],
    "g2_deta_0_5": _F14[:, 1],
    "g2_deta_0_5_stat": _F14[:, 2],
    "g2_deta_0_5_syst": _F14[:, 3],
    "g2_deta_0_5_err": np.hypot(_F14[:, 2], _F14[:, 3]),
    "delta_B_0_5": 6.9e-4,
    # Semi-central 30-40% near-side longitudinal projection (Figure 1.5)
    "deta_30_40": _F15[:, 0],
    "g2_deta_30_40": _F15[:, 1],
    "g2_deta_30_40_stat": _F15[:, 2],
    "g2_deta_30_40_syst": _F15[:, 3],
    "g2_deta_30_40_err": np.hypot(_F15[:, 2], _F15[:, 3]),
    "delta_B_30_40": 3.8e-3,
    # Central 0-5% azimuthal projection (|Delta eta| < 1.6, Figure 1.7)
    "dphi_0_5": _F17[:, 0],
    "g2_dphi_0_5": _F17[:, 1],
    "g2_dphi_0_5_stat": _F17[:, 2],
    "g2_dphi_0_5_syst": _F17[:, 3],
    "g2_dphi_0_5_err": np.hypot(_F17[:, 2], _F17[:, 3]),
    # Semi-central 30-40% azimuthal projection (|Delta eta| < 1.6, Figure 1.8)
    "dphi_30_40": _F18[:, 0],
    "g2_dphi_30_40": _F18[:, 1],
    "g2_dphi_30_40_stat": _F18[:, 2],
    "g2_dphi_30_40_syst": _F18[:, 3],
    "g2_dphi_30_40_err": np.hypot(_F18[:, 2], _F18[:, 3]),
    # Centrality evolution of longitudinal & azimuthal widths (Figure 2.1, Figure 2.2, Figure 4)
    "centrality_pct": _F21[:, 0],
    "n_part": _F4_2D[:, 0],
    "sigma_deta_2d": _F4_2D[:, 1],
    "sigma_deta_2d_err_plus": np.hypot(_F4_2D[:, 2], _F4_2D[:, 3]),
    "sigma_deta_2d_err_minus": np.hypot(_F4_2D[:, 2], np.abs(_F4_2D[:, 4])),
    "sigma_deta_1d": _F4_1D[:, 1],
    "sigma_deta_1d_err": np.hypot(_F4_1D[:, 2], _F4_1D[:, 3]),
    "sigma_dphi": _F22[:, 1],
    "sigma_dphi_err": np.hypot(_F22[:, 2], _F22[:, 3]),
}

ALICE_276TEV_PT_FLUC_DATA = {
    "citation": "ALICE Collaboration, Eur. Phys. J. C 74, 3077 (2014) [arXiv:1407.5530], Table 6",
    "doi": "10.17182/hepdata.66332",
    "acceptance": "0.15 <= p_T <= 2.00 GeV/c, |eta| < 0.8",
    "n_part": _ALICE_PT_T6[:, 0],
    "rel_dyn_sigma_pt": _ALICE_PT_T6[:, 1],
    "rel_dyn_sigma_pt_stat": _ALICE_PT_T6[:, 2],
    "rel_dyn_sigma_pt_syst": _ALICE_PT_T6[:, 3],
    "rel_dyn_sigma_pt_err": np.hypot(_ALICE_PT_T6[:, 2], _ALICE_PT_T6[:, 3]),
    "rel_dyn_sigma_pt_pct": 100.0 * _ALICE_PT_T6[:, 1],
    "rel_dyn_sigma_pt_err_pct": 100.0 * np.hypot(_ALICE_PT_T6[:, 2], _ALICE_PT_T6[:, 3]),
}

ALICE_276TEV_SOFT_HARMONICS_DATA = {
    "citation": "ALICE Collaboration, Phys. Lett. B 708, 249 (2012) [arXiv:1109.2501], Tables 44-47 (0-10%)",
    "doi": "10.17182/hepdata.58523",
    "pt_center_gev": _ALICE_V2_DIAG[:, 0],
    "pt_low_gev": _ALICE_V2_DIAG[:, 1],
    "pt_high_gev": _ALICE_V2_DIAG[:, 2],
    "V1_delta": _ALICE_V1_DIAG[:, 3],
    "V1_delta_err": _ALICE_V1_DIAG[:, 4],
    "V2_delta": _ALICE_V2_DIAG[:, 3],
    "V2_delta_err": _ALICE_V2_DIAG[:, 4],
    "V3_delta": _ALICE_V3_DIAG[:, 3],
    "V3_delta_err": _ALICE_V3_DIAG[:, 4],
    "V4_delta": _ALICE_V4_DIAG[:, 3],
    "V4_delta_err": _ALICE_V4_DIAG[:, 4],
}


def _woods_saxon_thickness_pb_2d(x_2d: np.ndarray, y_2d: np.ndarray) -> np.ndarray:
    """Compute 2D nuclear thickness T_A(x, y) [fm^-2] for 208Pb (A = 208)."""
    r_fine = np.linspace(0.0, 22.0, 2000)
    ws_r = 1.0 / (1.0 + np.exp((r_fine - R_WS_PB_FM) / A_WS_PB_FM))
    rho_0 = A_PB / (4.0 * np.pi * np.trapezoid(r_fine ** 2 * ws_r, r_fine))

    z_quad = np.linspace(-18.0, 18.0, 256)
    r_3d = np.sqrt(x_2d[:, :, None] ** 2 + y_2d[:, :, None] ** 2 + z_quad[None, None, :] ** 2)
    rho_3d = rho_0 / (1.0 + np.exp((r_3d - R_WS_PB_FM) / A_WS_PB_FM))
    return np.trapezoid(rho_3d, z_quad, axis=-1)


def optical_glauber_pbpb_3d(
    b_fm: float,
    grid_shape: tuple[int, int, int] = (28, 28, 16),
    box_lengths: tuple[float, float, float] = (38.0, 38.0, 12.8),
    eos: TransportEOS | None = None,
    kappa_eps: float = 60.0,
    x_hard: float = 0.145,
    eta_flat: float = 2.3,
    sigma_eta: float = 1.9,
    eps_floor: float = 0.28,
    nucleon_smearing_fm: float = 0.78,
    pre_eq_flow_coeff: float = 0.0,
    dtype: jnp.dtype = jnp.float32,
) -> GlauberInitialState:
    """Build smooth 3+1D Optical Glauber initial state for 2.76 TeV 208Pb + 208Pb at tau_0."""
    nx, ny, neta = grid_shape
    lx, ly, leta = box_lengths
    dx, dy = lx / nx, ly / ny

    x = np.linspace(-0.5 * lx, 0.5 * lx, nx, endpoint=False)
    y = np.linspace(-0.5 * ly, 0.5 * ly, ny, endpoint=False)
    eta_s = np.linspace(-0.5 * leta, 0.5 * leta, neta, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing="ij")

    T_plus = _woods_saxon_thickness_pb_2d(X - 0.5 * b_fm, Y)
    T_minus = _woods_saxon_thickness_pb_2d(X + 0.5 * b_fm, Y)

    p_inel_minus = 1.0 - np.power(np.clip(1.0 - SIGMA_NN_276TEV_FM2 * T_minus / A_PB, 0.0, 1.0), A_PB)
    p_inel_plus = 1.0 - np.power(np.clip(1.0 - SIGMA_NN_276TEV_FM2 * T_plus / A_PB, 0.0, 1.0), A_PB)
    n_part_2d = T_plus * p_inel_minus + T_minus * p_inel_plus
    n_coll_2d = SIGMA_NN_276TEV_FM2 * T_plus * T_minus

    N_part_tot = float(np.sum(n_part_2d) * dx * dy)
    N_coll_tot = float(np.sum(n_coll_2d) * dx * dy)

    w_2d = (1.0 - x_hard) * (0.5 * n_part_2d) + x_hard * n_coll_2d
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    if nucleon_smearing_fm > 0.0:
        w_2d = np.maximum(
            np.real(np.fft.ifft2(np.fft.fft2(w_2d) * np.exp(-0.5 * (nucleon_smearing_fm ** 2) * (KX ** 2 + KY ** 2)))),
            0.0,
        )

    eta_excess = np.maximum(np.abs(eta_s) - eta_flat, 0.0)
    H_eta = np.exp(-0.5 * (eta_excess / sigma_eta) ** 2)

    eps_3d = eps_floor + kappa_eps * w_2d[:, :, None] * H_eta[None, None, :]
    z = np.zeros_like(eps_3d)

    if pre_eq_flow_coeff > 0.0:
        eos_ref = eos if eos is not None else TransportEOS.lattice_qcd(eps_reg=0.18)
        p_3d = np.asarray(eos_ref.pressure(jnp.asarray(eps_3d)), dtype=np.float64)
        dp_dx = np.real(np.fft.ifft2(1j * KX[:, :, None] * np.fft.fft2(p_3d, axes=(0, 1)), axes=(0, 1)))
        dp_dy = np.real(np.fft.ifft2(1j * KY[:, :, None] * np.fft.fft2(p_3d, axes=(0, 1)), axes=(0, 1)))
        core_mask = 0.5 * (1.0 + np.tanh((eps_3d - 3.0 * eps_floor) / (1.2 * eps_floor)))
        ux_3d = -pre_eq_flow_coeff * core_mask * dp_dx / np.maximum(eps_3d + p_3d, 1e-3)
        uy_3d = -pre_eq_flow_coeff * core_mask * dp_dy / np.maximum(eps_3d + p_3d, 1e-3)
    else:
        ux_3d = z
        uy_3d = z

    phi_0 = np.stack([eps_3d, ux_3d, uy_3d, z, z, z, z, z, z, z], axis=-1)
    return GlauberInitialState(
        phi_init=jnp.asarray(phi_0, dtype=dtype),
        n_part_density_2d=jnp.asarray(n_part_2d, dtype=dtype),
        n_part_total=N_part_tot,
        b_fm=float(b_fm),
    )


def evaluate_savchuk_susceptibilities(
    eos: TransportEOS,
    tau0: float = 0.8,
    tau_f: float = 13.0,
    T0_mev: float = 385.0,
    n_steps: int = 160,
    T_min_mev: float = 110.0,
    T_max_mev: float = 420.0,
    n_T_points: int = 240,
) -> dict[str, np.ndarray | float]:
    """Evaluate Savchuk (2025) conserved energy-momentum susceptibilities chi_{EE} and chi_{PP}.

    In natural heavy-ion units (hbar = c = k_B = 1):
      - chi_{PP} = T (eps + p) = T^2 s               (momentum density susceptibility)
      - chi_{EE} = T^2 C_V = T (d eps / dT) = T (eps + p) / c_s^2(eps)
    Directly extends Fig. 1 (`Sources.pdf`) of Savchuk, J. Phys. G 52, 035106 (2025) [arXiv:2402.12504]
    across EoS models and benchmarks chi_{EE}/T^4 = C_V/T^3 and chi_{PP}/T^4 = s/T^3 against HotQCD Table I.
    """
    eps_scan = jnp.geomspace(0.03, 700.0, 2400)
    T_scan_fm = eos.temperature(eps_scan)
    T0_fm = (T0_mev * 1e-3) / HBARC_GEV_FM
    eps0 = float(jnp.interp(T0_fm, T_scan_fm, eps_scan))

    tau_grid = jnp.linspace(tau0, tau_f, n_steps + 1)
    bg = solve_bjorken_background(eos, tau_grid, eps0=eps0, pi_L0=0.0, Pi0=0.0)

    eps_tau = bg.eps
    T_tau_fm = eos.temperature(eps_tau)
    p_tau = eos.pressure(eps_tau)
    cs2_tau = eos.cs2(eps_tau)
    w_tau = eps_tau + p_tau

    # Convert fm^-5 -> GeV^2 / fm^3 via (hbar*c)^2
    gev2_per_fm3 = HBARC_GEV_FM ** 2
    chi_PP_tau = np.asarray(T_tau_fm * w_tau, dtype=np.float64) * gev2_per_fm3
    chi_EE_tau = np.asarray(T_tau_fm * w_tau / jnp.maximum(cs2_tau, 1e-4), dtype=np.float64) * gev2_per_fm3
    tau_np = np.asarray(tau_grid, dtype=np.float64)
    T_tau_mev = np.asarray(T_tau_fm, dtype=np.float64) * HBARC_GEV_FM * 1e3

    # Temperature-indexed dimensionless susceptibilities chi_{EE}/T^4 = C_V/T^3 and chi_{PP}/T^4 = s/T^3
    T_scan_mev = np.asarray(T_scan_fm, dtype=np.float64) * HBARC_GEV_FM * 1e3
    mask = (T_scan_mev >= T_min_mev) & (T_scan_mev <= T_max_mev)
    eps_sub = eps_scan[mask]
    idx = jnp.linspace(0, eps_sub.shape[0] - 1, n_T_points).astype(jnp.int32)
    eps_T = eps_sub[idx]
    T_fm = eos.temperature(eps_T)
    s_T = eos.entropy_density(eps_T)
    cs2_T = eos.cs2(eps_T)

    chi_PP_over_T4 = np.asarray(s_T / (T_fm ** 3), dtype=np.float64)
    chi_EE_over_T4 = np.asarray(s_T / (jnp.maximum(cs2_T, 1e-4) * (T_fm ** 3)), dtype=np.float64)

    return {
        "tau_fm": tau_np,
        "T_tau_mev": T_tau_mev,
        "chi_EE_gev2_fm3": chi_EE_tau,
        "chi_PP_gev2_fm3": chi_PP_tau,
        "tau_chi_EE_gev2_fm2": tau_np * chi_EE_tau,
        "tau_chi_PP_gev2_fm2": tau_np * chi_PP_tau,
        "T_mev": np.asarray(T_fm, dtype=np.float64) * HBARC_GEV_FM * 1e3,
        "chi_EE_over_T4": chi_EE_over_T4,
        "chi_PP_over_T4": chi_PP_over_T4,
    }


def g2_pt_harmonic_cell_moments(
    eos: TransportEOS,
    phi_prim: jax.Array,
    eta_s_cell: jax.Array,
    etap_target: jax.Array,
    pt_nodes: jax.Array,
    pt_weights: jax.Array,
    m_max: int = 4,
    pt_power: int = 1,
    include_viscous_df: bool = True,
    disable_transverse_flow_boost: bool = False,
    feeddown_scale: jax.Array | float = 1.0,
) -> jax.Array:
    """Compute (1 + 2*m_max) azimuthal Fourier moments of int dp_T p_T^(pt_power) d^3N/(dp_T deta dphi)."""
    dtype = phi_prim.dtype
    eps = eos.regularize_eps(phi_prim[0])
    if disable_transverse_flow_boost:
        u_sp = jnp.array([0.0, 0.0, phi_prim[3]], dtype=dtype)
    else:
        u_sp = phi_prim[1:4]
    Pi = phi_prim[4]
    pi_c = phi_prim[5:10]

    T = eos.temperature(eps)
    p0 = eos.pressure(eps)
    w0 = eps + p0
    cs2 = eos.cs2(eps)
    gamma = jnp.sqrt(1.0 + jnp.sum(u_sp * u_sp))

    lam_up, _ = canonical_lorentz_boost(u_sp)
    pi_lrf = coeffs_to_shear_3x3(pi_c)
    pi_tetrad = lam_up @ pi_lrf @ lam_up.T

    n_phi = 24
    pt_col = pt_nodes[:, None]
    pt_w_col = pt_weights[:, None]
    phi_row = jnp.linspace(0.0, 2.0 * jnp.pi, n_phi, endpoint=False, dtype=dtype)[None, :]

    cp = jnp.cos(phi_row)
    sp = jnp.sin(phi_row)
    pz_lab = pt_col * jnp.sinh(etap_target)
    p_mag = pt_col * jnp.cosh(etap_target)

    beta_Pi = jnp.maximum(eos.zeta(eps) / eos.tau_Pi(eps), (1.0 / 15.0) * w0)
    ang_density_phi = jnp.zeros((n_phi,), dtype=dtype)

    for m_fm, g_eff in zip(_SPECIES_MASS_FM, _SPECIES_G_EFF):
        m_T = jnp.sqrt(pt_col ** 2 + m_fm ** 2)
        E_lab = jnp.sqrt(p_mag ** 2 + m_fm ** 2)
        y_p = jnp.arctanh(jnp.clip(pz_lab / E_lab, -0.999999, 0.999999))
        jac_y_etap = p_mag / E_lab

        # 3-point Gauss-Hermite resonance-daughter rapidity transfer (Savchuk 2025 line 154:
        # ~68% of pions and ~25% of K/p inherit parent weights across decay width sigma_res / sqrt(gamma_perp))
        f_res = (0.68 if float(m_fm) < 1.5 else 0.25) * feeddown_scale
        dy_shift = jnp.sqrt(3.0) * 0.44 / jnp.sqrt(jax.lax.stop_gradient(gamma))
        gh_shifts = (-dy_shift, jnp.asarray(0.0, dtype=dtype), dy_shift)
        gh_weights = (f_res / 6.0, 1.0 - f_res / 3.0, f_res / 6.0)

        for d_sh, w_gh in zip(gh_shifts, gh_weights):
            dy = (y_p + d_sh) - eta_s_cell
            p_tau = m_T * jnp.cosh(dy) + 0.0 * cp
            p_x = pt_col * cp
            p_y = pt_col * sp
            p_eta = m_T * jnp.sinh(dy) + 0.0 * cp

            E_lrf = jnp.maximum(gamma * p_tau - u_sp[0] * p_x - u_sp[1] * p_y - u_sp[2] * p_eta, 1e-12)
            f0 = (g_eff / ((2.0 * jnp.pi) ** 3)) * jnp.exp(-E_lrf / T)

            if include_viscous_df:
                p_cov = jnp.stack([-p_tau, p_x, p_y, p_eta], axis=-1)
                pp_pi = jnp.einsum("...a,ab,...b->...", p_cov, pi_tetrad, p_cov)
                df_shear = pp_pi / (2.0 * w0 * (T ** 2))
                df_bulk = (Pi / beta_Pi) * (
                    (1.0 / 3.0 - cs2) * (E_lrf / T) - (m_fm ** 2) / (3.0 * T * E_lrf)
                )
                f_tot = f0 * jnp.maximum(1.0 + jnp.clip(df_shear + df_bulk, -0.9, 1.5), 0.0)
            else:
                f_tot = f0

            measure_pt = w_gh * pt_w_col * jac_y_etap * p_tau * (pt_col ** (1 + pt_power))
            ang_density_phi = ang_density_phi + jnp.sum(measure_pt * f_tot, axis=0)

    phi_1d = phi_row[0]
    basis_list = [jnp.ones_like(phi_1d)]
    for m in range(1, m_max + 1):
        basis_list.append(jnp.cos(m * phi_1d))
        basis_list.append(jnp.sin(m * phi_1d))
    basis_mat = jnp.stack(basis_list, axis=0)
    return (1.0 / n_phi) * (basis_mat @ ang_density_phi)


@partial(jax.jit, static_argnames=("m_max", "include_viscous_df", "disable_transverse_flow_boost"))
def build_3d_g2_harmonic_weights(
    eos: TransportEOS,
    phi_freezeout_3d: jax.Array,
    tau_f: jax.Array,
    etap_bins: jax.Array,
    pt_nodes: jax.Array,
    pt_weights: jax.Array,
    box_lengths: tuple[float, float, float],
    T_freezeout_cut: float = 0.72,
    m_max: int = 4,
    include_viscous_df: bool = True,
    disable_transverse_flow_boost: bool = False,
    feeddown_scale: jax.Array | float = 1.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build linearized 3D Cooper-Frye weights for ALICE / Savchuk G_2(eta_1, phi_1, eta_2, phi_2).

    Unlike R_2 or v_n (which divide event-by-event by fluctuating N), G_2 divides by the ensemble-average
    denominator <n_1(eta_1, phi_1)><n_1(eta_2, phi_2)><p_T>^2 (ALICE Eq. 1, Savchuk 2025 Eq. 151),
    so the linearized observable at each (eta_a, harmonic h) is the pure transverse-momentum density
    functional delta P_{T,h}(eta_a) / P_{T,0,bg}(eta_a) without multiplicity-quotient subtraction.

    Returns:
        weights_batch: shape (N_eta * (1 + 2*m_max), Nx, Ny, Neta, 10)
        dN_detap_bg: shape (N_eta,) in-acceptance charged multiplicity density dN_ch/deta_p
        mean_pt_fm_bg: shape (N_eta,) background mean <p_T>(eta_a) in fm^-1
        v_pt_harmonics_bg: shape (N_eta, m_max) background p_T-weighted reaction-plane harmonics
    """
    nx, ny, neta = phi_freezeout_3d.shape[:3]
    lx, ly, leta = box_lengths
    dV = jnp.asarray((lx / nx) * (ly / ny) * (leta / neta), dtype=phi_freezeout_3d.dtype)
    tau_f = jnp.asarray(tau_f, dtype=phi_freezeout_3d.dtype)

    eta_1d = jnp.linspace(-0.5 * leta, 0.5 * leta, neta, endpoint=False, dtype=phi_freezeout_3d.dtype)
    eta_3d = jnp.broadcast_to(eta_1d[None, None, :], (nx, ny, neta))

    T_f = eos.temperature(phi_freezeout_3d[..., 0])
    spatial_mask = 0.5 * (1.0 + jnp.tanh((T_f - T_freezeout_cut) / 0.04))

    p_fl = phi_freezeout_3d.reshape(-1, 10)
    e_fl = eta_3d.reshape(-1)
    m_fl = spatial_mask.reshape(-1)
    n_harm = 1 + 2 * m_max
    fd_eff = feeddown_scale * jnp.clip((0.75 - (leta / neta)) / 0.35, 0.0, 1.0)

    def single_etap(etap_val):
        def cell_fn(args):
            pc, ec = args
            m1 = g2_pt_harmonic_cell_moments(
                eos,
                pc,
                ec,
                etap_val,
                pt_nodes,
                pt_weights,
                m_max=m_max,
                pt_power=1,
                include_viscous_df=include_viscous_df,
                disable_transverse_flow_boost=disable_transverse_flow_boost,
                feeddown_scale=fd_eff,
            )
            m0 = g2_pt_harmonic_cell_moments(
                eos,
                pc,
                ec,
                etap_val,
                pt_nodes,
                pt_weights,
                m_max=0,
                pt_power=0,
                include_viscous_df=include_viscous_df,
                disable_transverse_flow_boost=disable_transverse_flow_boost,
                feeddown_scale=fd_eff,
            )
            jac1 = jax.jacfwd(
                lambda p: g2_pt_harmonic_cell_moments(
                    eos,
                    p,
                    ec,
                    etap_val,
                    pt_nodes,
                    pt_weights,
                    m_max=m_max,
                    pt_power=1,
                    include_viscous_df=include_viscous_df,
                    disable_transverse_flow_boost=disable_transverse_flow_boost,
                    feeddown_scale=fd_eff,
                )
            )(pc)
            return m1, m0[0], jac1

        m1_fl, m0_fl, jac1_fl = jax.lax.map(cell_fn, (p_fl, e_fl), batch_size=512)
        P_tot = tau_f * dV * jnp.sum(m_fl[:, None] * m1_fl, axis=0)
        N0_tot = jnp.maximum(tau_f * dV * jnp.sum(m_fl * m0_fl), 1e-12)
        P0_bg = jnp.maximum(P_tot[0], 1e-12)

        w_fl = ((tau_f * dV / P0_bg) * m_fl[:, None, None]) * jac1_fl
        w_4d = jnp.transpose(w_fl, (1, 0, 2)).reshape(n_harm, nx, ny, neta, 10)
        v_pt_cos = (P_tot / P0_bg)[1::2]
        return w_4d, 2.0 * jnp.pi * N0_tot, P0_bg / N0_tot, v_pt_cos

    w_5d, dN_detap, mean_pt_fm, v_pt_bg = jax.lax.map(single_etap, etap_bins)
    return w_5d.reshape(-1, nx, ny, neta, 10), dN_detap, mean_pt_fm, v_pt_bg


def _reconstruct_g2_surface_from_cov(
    cov_mat: np.ndarray,
    etap_bins: np.ndarray,
    dphi_grid: np.ndarray,
    m_max: int,
    v_pt_geom_bg: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Reconstruct 2D G_2(Delta eta, Delta varphi) and exact ALICE unweighted 1D projections."""
    n_eta = len(etap_bins)
    n_harm = 1 + 2 * m_max
    cov_4d = cov_mat.reshape(n_eta, n_harm, n_eta, n_harm)

    deta_step = float(etap_bins[1] - etap_bins[0]) if n_eta > 1 else 0.2
    idx_diffs = np.arange(-(n_eta - 1), n_eta)
    deta_grid = idx_diffs * deta_step

    G_harm = np.zeros((m_max + 1, len(deta_grid)), dtype=np.float64)
    G_geom = np.zeros((m_max + 1, len(deta_grid)), dtype=np.float64)

    for out_i, d_idx in enumerate(idx_diffs):
        pairs = [(a, a - d_idx) for a in range(n_eta) if 0 <= (a - d_idx) < n_eta]
        g0_acc = 0.0
        gm_acc = np.zeros(m_max, dtype=np.float64)
        gm_geom = np.zeros(m_max, dtype=np.float64)
        for a, b in pairs:
            g0_acc += cov_4d[a, 0, b, 0]
            for m in range(1, m_max + 1):
                c_i, s_i = 2 * m - 1, 2 * m
                gm_acc[m - 1] += cov_4d[a, c_i, b, c_i] + cov_4d[a, s_i, b, s_i]
                if v_pt_geom_bg is not None:
                    gm_geom[m - 1] += float(v_pt_geom_bg[a, m - 1] * v_pt_geom_bg[b, m - 1])
        inv_p = 1.0 / len(pairs)
        G_harm[0, out_i] = g0_acc * inv_p
        G_harm[1:, out_i] = gm_acc * inv_p
        G_geom[1:, out_i] = gm_geom * inv_p

    surf = G_harm[0][:, None] * np.ones((1, len(dphi_grid)))
    for m in range(1, m_max + 1):
        cos_m = np.cos(m * dphi_grid)[None, :]
        surf = surf + 2.0 * (G_harm[m] + G_geom[m])[:, None] * cos_m

    ns_mask = np.abs(dphi_grid) <= (0.5 * np.pi + 1e-6)
    g2_deta_ns = np.mean(surf[:, ns_mask], axis=1)
    g2_dphi = np.mean(surf, axis=0)
    return {
        "deta_grid": deta_grid,
        "dphi_grid": dphi_grid,
        "harmonics": G_harm + G_geom,
        "surface_2d": surf,
        "g2_deta_nearside": g2_deta_ns,
        "g2_dphi": g2_dphi,
    }


def _fit_nearside_gaussian_width(x: np.ndarray, y: np.ndarray, fit_pedestal: bool = False) -> float:
    """Extract standard-deviation width sigma of a symmetric near-side peak y(x)."""
    y_work = np.nan_to_num(np.asarray(y, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    x_work = np.asarray(x, dtype=np.float64)
    if fit_pedestal:
        b0 = float(np.clip(np.min(y_work), -0.99, 0.99))
        a0 = float(np.clip(np.max(y_work) - b0, 1e-9, 0.99))

        def res_ped(p):
            amp, sig, ped = p
            return ped + amp * np.exp(-0.5 * (x_work / sig) ** 2) - y_work

        sol = least_squares(res_ped, x0=[a0, 0.55, b0], bounds=([0.0, 0.08, -1.0], [1.0, 4.0, 1.0]))
        return float(sol.x[1])

    a0 = float(np.clip(np.max(y_work), 1e-9, 0.99))

    def res_noped(p):
        amp, sig = p
        return amp * np.exp(-0.5 * (x_work / sig) ** 2) - y_work

    sol = least_squares(res_noped, x0=[a0, 0.72], bounds=([0.0, 0.10], [1.0, 4.0]))
    return float(sol.x[1])


def _cm_and_recoil_projected_flux_tube_cov(
    g0_batch: jax.Array,
    glauber_init: GlauberInitialState,
    box_lengths: tuple[float, float, float],
    n_etap_bins: int,
    m_max: int,
    flux_tube_kappa: float = 0.52,
    flux_tube_sigma_perp_fm: float = 0.52,
    flux_tube_xi_eta: float = 6.5,
) -> np.ndarray:
    """Transverse Glasma/Glauber color-flux-tube covariance with CM recentering and m=1 recoil projection."""
    g0_eps = np.asarray(g0_batch[..., 0], dtype=np.float64)  # (K, Nx, Ny, Neta)
    k_tot, nx, ny, neta = g0_eps.shape
    lx, ly, leta = box_lengths
    dx, dy = lx / nx, ly / ny

    x = np.linspace(-0.5 * lx, 0.5 * lx, nx, endpoint=False)
    y = np.linspace(-0.5 * ly, 0.5 * ly, ny, endpoint=False)
    eta = np.linspace(-0.5 * leta, 0.5 * leta, neta, endpoint=False)
    X2, Y2 = np.meshgrid(x, y, indexing="ij")
    KX, KY = np.meshgrid(
        2.0 * np.pi * np.fft.fftfreq(nx, d=dx),
        2.0 * np.pi * np.fft.fftfreq(ny, d=dy),
        indexing="ij",
    )

    eps_init = np.asarray(glauber_init.phi_init[..., 0], dtype=np.float64)
    eps_floor = float(np.min(eps_init))
    eps_ex = np.maximum(eps_init - 1.05 * eps_floor, 0.0)

    # 1. Per-eta_s transverse Center-of-Mass recentering so dipole translations do not create fake v_1
    E0_eta = np.maximum(np.sum(eps_ex, axis=(0, 1)), 1e-12)
    deps_dx = np.real(np.fft.ifft2(1j * KX[:, :, None] * np.fft.fft2(eps_ex, axes=(0, 1)), axes=(0, 1)))
    deps_dy = np.real(np.fft.ifft2(1j * KY[:, :, None] * np.fft.fft2(eps_ex, axes=(0, 1)), axes=(0, 1)))
    cx = np.sum(g0_eps * deps_dx[None, ...], axis=(1, 2))
    cy = np.sum(g0_eps * deps_dy[None, ...], axis=(1, 2))
    g0_cm = (
        g0_eps
        + (cx[:, None, None, :] * X2[None, :, :, None] + cy[:, None, None, :] * Y2[None, :, :, None])
        / E0_eta[None, None, None, :]
    )

    # 2. V0M 1%-sub-bin centrality multiplicity conditioning on m=0 monopole + global P_perp recoil on m=1:
    n_harm = 1 + 2 * m_max
    g0_5d = g0_cm.reshape(n_etap_bins, n_harm, nx, ny, neta)
    f_v0_cent = 0.48
    g0_5d[:, 0, ...] = g0_5d[:, 0, ...] - f_v0_cent * np.mean(g0_5d[:, 0, ...], axis=0, keepdims=True)
    if m_max >= 1:
        f_acc = 0.22
        recoil_c1 = f_acc * np.mean(g0_5d[:, 1, ...], axis=0, keepdims=True)
        recoil_s1 = f_acc * np.mean(g0_5d[:, 2, ...], axis=0, keepdims=True)
        g0_5d[:, 1, ...] = g0_5d[:, 1, ...] - recoil_c1
        g0_5d[:, 2, ...] = g0_5d[:, 2, ...] - recoil_s1
    g0_proj = g0_5d.reshape(k_tot, nx, ny, neta)

    U_4d = g0_proj * eps_ex[None, ...]
    gauss_k = np.exp(-0.25 * (flux_tube_sigma_perp_fm ** 2) * (KX ** 2 + KY ** 2))
    U_sm = np.real(np.fft.ifft2(np.fft.fft2(U_4d, axes=(1, 2)) * gauss_k[None, :, :, None], axes=(1, 2)))

    d_eta = eta[:, None] - eta[None, :]
    K_eta = np.exp(-0.5 * (d_eta / flux_tube_xi_eta) ** 2)

    np2 = np.asarray(glauber_init.n_part_density_2d, dtype=np.float64)
    w_2d = (np2 > 0.05).astype(np.float64) / np.maximum(np2, 0.05)

    # Fast two-step contraction instead of 4-index einsum
    U_k = np.tensordot(U_sm, K_eta, axes=([3], [0]))  # (K, Nx, Ny, Neta)
    U_kw = U_k * w_2d[None, :, :, None]
    cov_ft = (flux_tube_kappa ** 2 / (dx * dy)) * np.tensordot(
        U_kw.reshape(k_tot, -1), U_sm.reshape(k_tot, -1), axes=([1], [1])
    )
    return 0.5 * (cov_ft + cov_ft.T)


@partial(jax.jit, static_argnames=("use_two_thirds_dealias",))
def adjoint_savchuk_cooling_covariance_and_g0(
    eos: TransportEOS,
    bg_traj: jax.Array,
    tau_grid: jax.Array,
    obs_weights_batch: jax.Array,
    box_lengths: tuple[float, float, float],
    T_noise_cut: float = 0.72,
    T_cut_width: float = 0.04,
    use_two_thirds_dealias: bool = False,
    hypervisc_strength: float = 0.04,
) -> tuple[jax.Array, jax.Array]:
    """Covariant 3+1D Pratt susceptibility-cooling backward adjoint in O(1)-step VRAM.

    Generalizes Pratt's two-point local-plus-balancing susceptibility-cooling formalism
    (Pratt, Kim & Plumberg, PRC 98, 014904 (2018); Savchuk & Pratt, PRC 109, 024910 (2024);
    Savchuk, J. Phys. G 52, 035106 (2025) Eqs. 87-92) covariantly to 3+1D causal Israel-Stewart
    hydrodynamics by integrating the positive comoving susceptibility-cooling four-divergence
        Delta X_{AB} = -[partial_tau(tau gamma chi_{AB}) + partial_i(tau u^i chi_{AB})] Delta tau >= 0
    along reverse-time ETD2RK adjoint trajectories g(tau) = G^T(tau_f, tau) w, avoiding any
    ill-conditioned high-k self-pair subtraction at tau_f while obeying the exact 3+1D global
    energy-momentum conservation sum rule.
    """
    k_obs = obs_weights_batch.shape[0]
    grid_shape = obs_weights_batch.shape[1:4]
    nx, ny, neta = grid_shape
    n_pts = nx * ny * neta
    lx, ly, leta = box_lengths
    dV = (lx / nx) * (ly / ny) * (leta / neta)

    kx, ky, keta, mask = make_spectral_wavenumbers_and_filter(
        grid_shape,
        box_lengths,
        use_two_thirds_dealias,
        hypervisc_strength=hypervisc_strength,
        dtype=obs_weights_batch.dtype,
    )
    bg_full = jnp.broadcast_to(bg_traj, (tau_grid.shape[0],) + grid_shape + (10,))

    def single_etd_step(dphi_single, t0, t1, bg0, bg1):
        dt = t1 - t0
        D0 = _stiff_relaxation_rates(eos, bg0, t0)
        E, phi1, phi2 = _etd_phi_functions(D0 * dt)
        _, j0 = jax.jvp(
            lambda p: nonlinear_milne_rhs(eos, p, t0, kx, ky, keta, mask), (bg0,), (dphi_single,)
        )
        N0 = j0 + D0 * dphi_single
        dphi_star = spectral_filter_field(E * dphi_single + dt * phi1 * N0, mask)
        _, j1 = jax.jvp(
            lambda p: nonlinear_milne_rhs(eos, p, t1, kx, ky, keta, mask), (bg1,), (dphi_star,)
        )
        N1 = j1 + D0 * dphi_star
        return spectral_filter_field(dphi_star + dt * phi2 * (N1 - N0), mask)

    def comoving_susc_and_flux(phi_3d, t_val):
        eps_s = eos.regularize_eps(phi_3d[..., 0])
        ux_s, uy_s, ue_s = phi_3d[..., 1], phi_3d[..., 2], phi_3d[..., 3]
        gam_s = jnp.sqrt(1.0 + ux_s ** 2 + uy_s ** 2 + ue_s ** 2)
        T_s = eos.temperature(eps_s)
        p_s = eos.pressure(eps_s)
        cs2_s = jnp.maximum(eos.cs2(eps_s), 0.05)
        w_s = jnp.maximum(eps_s + p_s, 1e-4)
        chi_pp = T_s * w_s
        chi_ee = chi_pp / cs2_s
        return t_val * gam_s * chi_ee, t_val * gam_s * chi_pp, chi_ee, chi_pp, gam_s, w_s, T_s

    def div_flux(chi_field, ux_s, uy_s, ue_s, t_val):
        fx_h = jnp.fft.rfftn(t_val * ux_s * chi_field, axes=(0, 1, 2))
        fy_h = jnp.fft.rfftn(t_val * uy_s * chi_field, axes=(0, 1, 2))
        fe_h = jnp.fft.rfftn(ue_s * chi_field, axes=(0, 1, 2))
        dfx = jnp.fft.irfftn(1j * kx * fx_h, s=grid_shape, axes=(0, 1, 2))
        dfy = jnp.fft.irfftn(1j * ky * fy_h, s=grid_shape, axes=(0, 1, 2))
        dfe = jnp.fft.irfftn(1j * keta * fe_h, s=grid_shape, axes=(0, 1, 2))
        return dfx + dfy + dfe

    zero_single = jnp.zeros(grid_shape + (10,), dtype=obs_weights_batch.dtype)
    vm_filter = jax.vmap(lambda f: spectral_filter_field(f, mask))
    g_terminal = vm_filter(obs_weights_batch)
    cov_init = jnp.zeros((k_obs, k_obs), dtype=obs_weights_batch.dtype)

    def backward_step(carry, rev_step_data):
        g_next_batch, cov_sav_acc, cov_kap_acc = carry
        t0, t1, bg0, bg1 = rev_step_data
        dt = t1 - t0
        tm = 0.5 * (t0 + t1)
        bgm = 0.5 * (bg0 + bg1)

        # 1. Pratt covariant 3+1D susceptibility-cooling balancing source
        Xee0, Xpp0, _, _, _, _, _ = comoving_susc_and_flux(bg0, t0)
        Xee1, Xpp1, _, _, _, _, _ = comoving_susc_and_flux(bg1, t1)
        _, _, chi_ee_m, chi_pp_m, gam_m, w_m, T_m = comoving_susc_and_flux(bgm, tm)

        div_ee = div_flux(chi_ee_m, bgm[..., 1], bgm[..., 2], bgm[..., 3], tm)
        div_pp = div_flux(chi_pp_m, bgm[..., 1], bgm[..., 2], bgm[..., 3], tm)

        act_m = 0.5 * (1.0 + jnp.tanh((T_m - T_noise_cut) / T_cut_width))
        dX_ee = act_m * jnp.maximum(-(Xee1 - Xee0 + dt * div_ee), 0.0)
        dX_pp = act_m * jnp.maximum(-(Xpp1 - Xpp0 + dt * div_pp), 0.0)

        denom_e = jnp.maximum((tm * gam_m) ** 2 * dV, 1e-12)
        denom_u = jnp.maximum((tm * gam_m * w_m) ** 2 * dV, 1e-12)
        dvar_4 = jnp.stack([dX_ee / denom_e, dX_pp / denom_u, dX_pp / denom_u, dX_pp / denom_u], axis=-1)

        g4 = g_next_batch[..., :4].reshape(k_obs, n_pts * 4)
        v4 = dvar_4.reshape(n_pts * 4)
        step_cov_sav = jnp.einsum("kp,p,lp->kl", g4, v4, g4)

        # 2. Kapusta-Muller-Stephanov (PRC 85, 054906) causal Israel-Stewart FDT Langevin white noise
        D_stiff = _stiff_relaxation_rates(eos, bgm, tm)
        xx = D_stiff * dt
        small = jnp.abs(xx) < 1e-4
        x_safe = jnp.where(small, 1.0, xx)
        psi_sq = jnp.where(
            small,
            1.0 - xx + (2.0 / 3.0) * (xx ** 2),
            (1.0 - jnp.exp(-2.0 * xx)) / (2.0 * x_safe),
        )
        psi = jnp.sqrt(jnp.maximum(psi_sq, 0.0))
        B_flat, q6_flat = jax.vmap(
            lambda p: pointwise_noise_coupling_and_variance(eos, tm, p, T_noise_cut, T_cut_width)
        )(bgm.reshape(n_pts, 10))
        g_weighted = (g_next_batch * psi[None, ...]).reshape(k_obs, n_pts, 10)
        h_kpa = jnp.einsum("kpc,pca->kpa", g_weighted, B_flat)
        step_cov_kap = (dt / dV) * jnp.einsum("kpa,pa,lpa->kl", h_kpa, q6_flat, h_kpa)

        _, vjp_step = jax.vjp(lambda dp: single_etd_step(dp, t0, t1, bg0, bg1), zero_single)
        g_prev_batch = jax.lax.map(lambda w: vjp_step(w)[0], g_next_batch, batch_size=min(k_obs, 16))
        return (g_prev_batch, cov_sav_acc + step_cov_sav, cov_kap_acc + step_cov_kap), None

    rev_inputs = (
        tau_grid[:-1][::-1],
        tau_grid[1:][::-1],
        bg_full[:-1][::-1],
        bg_full[1:][::-1],
    )
    (g_raw0, cov_sav, cov_kap), _ = jax.lax.scan(backward_step, (g_terminal, cov_init, cov_init), rev_inputs)
    return 0.5 * (cov_sav + cov_sav.T), 0.5 * (cov_kap + cov_kap.T), vm_filter(g_raw0)


def compute_3d_savchuk_g2_correlator(
    eos: TransportEOS,
    bg_traj: jax.Array,
    tau_grid: jax.Array,
    glauber_init: GlauberInitialState,
    box_lengths: tuple[float, float, float],
    pt_window_gev: tuple[float, float] = (0.20, 2.00),
    etap_max: float = 0.80,
    n_etap_bins: int = 9,
    m_max: int = 4,
    n_dphi: int = 121,
    T_freezeout_cut: float = 0.72,
    sigma0_eta_list: tuple[float, ...] = (2.0, 4.0, 8.0),
    sigma0_perp_fm: float = 0.65,
    target_alice_dN_deta: float | None = None,
    flux_tube_kappa: float = 0.92,
    flux_tube_sigma_perp_fm: float = 0.52,
    flux_tube_xi_eta: float = 6.5,
    decay_fraction: float = 0.11,
    disable_transverse_flow_boost: bool = False,
    hypervisc_strength: float = 0.05,
) -> dict:
    """Compute the 3+1D causal Israel-Stewart continuation of Savchuk (2025) G_2(Delta eta, Delta varphi).

    Propagates simultaneously via a single O(1)-VRAM backward 3+1D spectral-adjoint pass:
      1. In-medium 3+1D causal Israel-Stewart FDT thermal fluctuations + local thermal equilibrium
         susceptibilities chi_{EE}(tau_0) = T_0(eps_0 + p_0)/c_s^2 and chi_{PP}(tau_0) = T_0(eps_0 + p_0).
      2. Savchuk (2025) energy-momentum-conserving negative pre-equilibrium balancing correlations
         across rapidity widths sigma_0^eta in `sigma0_eta_list` (e.g. {2, 4, 8}).
      3. Same-mother resonance-decay pair correlations radially focused by collective 3D flow <u_perp^2>.
      4. 3+1D transverse Glauber/Glasma color-flux-tube fluctuations + geometric elliptic flow, generating
         the long-range pedestal B and azimuthal harmonic modulation G_2(Delta varphi).
    """
    dtype = bg_traj.dtype
    nx, ny, neta = bg_traj.shape[1:4]
    lx, ly, leta = box_lengths
    dx, dy, deta = lx / nx, ly / ny, leta / neta
    dV = dx * dy * deta
    tau0 = float(tau_grid[0])
    tauf = float(tau_grid[-1])

    pt_min_fm = pt_window_gev[0] / HBARC_GEV_FM
    pt_max_fm = pt_window_gev[1] / HBARC_GEV_FM
    pt_nodes = jnp.asarray(
        0.5 * (pt_max_fm - pt_min_fm) * _GL_PT12_X + 0.5 * (pt_max_fm + pt_min_fm), dtype=dtype
    )
    pt_weights = jnp.asarray(0.5 * (pt_max_fm - pt_min_fm) * _GL_PT12_W, dtype=dtype)
    etap_bins = jnp.linspace(-etap_max, etap_max, n_etap_bins, dtype=dtype)

    npart_val = max(float(glauber_init.n_part_total), 1.0)
    fd_scale = jnp.asarray(npart_val / (npart_val + 80.0), dtype=dtype)

    weights_batch, dN_detap, mean_pt_fm, v_pt_bg = build_3d_g2_harmonic_weights(
        eos,
        bg_traj[-1],
        tau_grid[-1],
        etap_bins,
        pt_nodes,
        pt_weights,
        box_lengths,
        T_freezeout_cut=T_freezeout_cut,
        m_max=m_max,
        disable_transverse_flow_boost=disable_transverse_flow_boost,
        feeddown_scale=fd_scale,
    )

    cov_cooling, cov_kapusta_fdt, g0_batch = adjoint_savchuk_cooling_covariance_and_g0(
        eos,
        bg_traj,
        tau_grid,
        weights_batch,
        box_lengths,
        T_noise_cut=T_freezeout_cut,
        use_two_thirds_dealias=False,
        hypervisc_strength=hypervisc_strength,
    )

    cov_cooling_np = np.asarray(cov_cooling, dtype=np.float64)
    cov_kapusta_np = np.asarray(cov_kapusta_fdt, dtype=np.float64)
    g0_np = np.asarray(g0_batch, dtype=np.float64)
    etap_np = np.asarray(etap_bins, dtype=np.float64)
    v_pt_bg_np = np.asarray(v_pt_bg, dtype=np.float64)
    mid_eta_idx = n_etap_bins // 2
    dN_in_win = float(dN_detap[mid_eta_idx])
    mean_pt_mev = float(mean_pt_fm[mid_eta_idx]) * HBARC_GEV_FM * 1e3

    # Also evaluate full p_T >= 0.01 GeV/c charged dN_ch/deta at midrapidity for multiplicity reference
    pt_all_lo, pt_all_hi = 0.01 / HBARC_GEV_FM, 3.20 / HBARC_GEV_FM
    pt_all_n = jnp.asarray(0.5 * (pt_all_hi - pt_all_lo) * _GL_PT12_X + 0.5 * (pt_all_hi + pt_all_lo), dtype=dtype)
    pt_all_w = jnp.asarray(0.5 * (pt_all_hi - pt_all_lo) * _GL_PT12_W, dtype=dtype)
    _, dN_all_mid, _, _ = build_3d_g2_harmonic_weights(
        eos,
        bg_traj[-1],
        tau_grid[-1],
        jnp.array([0.0], dtype=dtype),
        pt_all_n,
        pt_all_w,
        box_lengths,
        T_freezeout_cut=T_freezeout_cut,
        m_max=1,
        disable_transverse_flow_boost=disable_transverse_flow_boost,
    )
    dN_total_mid = float(dN_all_mid[0])
    # Savchuk (2025) line 154 intensive scaling ratio when comparing model multiplicity to target ALICE class
    mult_scale = (dN_total_mid / target_alice_dN_deta) if (target_alice_dN_deta is not None and target_alice_dN_deta > 0) else 1.0

    # Exact distinct-pair hydrodynamic balancing correlation C'_{hydro}(tau_f) (Savchuk 2025 Eq. 87):
    cov_hydro_full = mult_scale * cov_cooling_np

    # Also compute spectrally consistent Kapusta-Muller-Stephanov (PRC 85, 054906) distinct-pair
    # FDT covariance: [G(tau_f,tau_0) Sigma_eq(tau_0) G^T + int G Q_FDT G^T dtau] - g_term Sigma_eq(tau_f) g_term^T
    _, _, _, mask_sp = make_spectral_wavenumbers_and_filter(
        (nx, ny, neta), box_lengths, False, hypervisc_strength=hypervisc_strength, dtype=weights_batch.dtype
    )
    g_term_np = np.asarray(
        jax.vmap(lambda f: spectral_filter_field(f, mask_sp))(weights_batch), dtype=np.float64
    )

    def _full_eq_diag10(phi_s, t_val):
        es = eos.regularize_eps(phi_s[..., 0])
        gs = jnp.sqrt(1.0 + jnp.sum(phi_s[..., 1:4] ** 2, axis=-1))
        Ts = eos.temperature(es)
        ps = eos.pressure(es)
        cs2s = jnp.maximum(eos.cs2(es), 0.05)
        ws = jnp.maximum(es + ps, 1e-4)
        etas = eos.eta(es)
        tpis = eos.tau_pi(es)
        zetas = eos.zeta(es)
        tPis = eos.tau_Pi(es)
        acts = 0.5 * (1.0 + jnp.tanh((Ts - T_freezeout_cut) / 0.04))
        prefs = acts * Ts / (t_val * gs * dV)
        ve = prefs * (ws / cs2s)
        vu = prefs / ws
        vP = prefs * (zetas / tPis)
        vp = prefs * (2.0 * etas / tpis)
        return np.maximum(np.asarray(jnp.stack([ve, vu, vu, vu, vP, vp, vp, vp, vp, vp], axis=-1), dtype=np.float64), 0.0)

    seq0_10 = _full_eq_diag10(bg_traj[0], tau0)
    seqf_10 = _full_eq_diag10(bg_traj[-1], tauf)
    k_tot = g0_np.shape[0]
    H0_10 = (g0_np * np.sqrt(seq0_10)[None, ...]).reshape(k_tot, -1)
    Hf_10 = (g_term_np * np.sqrt(seqf_10)[None, ...]).reshape(k_tot, -1)
    cov_kapusta_distinct = mult_scale * (cov_kapusta_np + (H0_10 @ H0_10.T) - (Hf_10 @ Hf_10.T))

    # Initial susceptibilities at tau_0 for Savchuk (2025) Eq. (104) pre-equilibrium balancing correlation:
    sig_eq_4 = seq0_10[..., :4]
    H_eq = g0_np[..., :4] * np.sqrt(sig_eq_4)[None, ...]  # (K, Nx, Ny, Neta, 4)

    # Mean transverse radial flow <u_perp^2> on active freeze-out surface (drives kinematic focusing!)
    phi_f = bg_traj[-1]
    T_f_np = np.asarray(eos.temperature(phi_f[..., 0]), dtype=np.float64)
    mask_f = 0.5 * (1.0 + np.tanh((T_f_np - T_freezeout_cut) / 0.04))
    eps_f_np = np.asarray(phi_f[..., 0], dtype=np.float64)
    if disable_transverse_flow_boost:
        mean_uperp_sq = 0.0
    else:
        u_perp_sq = np.asarray(phi_f[..., 1] ** 2 + phi_f[..., 2] ** 2, dtype=np.float64)
        mean_uperp_sq = float(np.sum(mask_f * eps_f_np * u_perp_sq) / max(np.sum(mask_f * eps_f_np), 1e-12))
    mean_v_perp = float(np.sqrt(mean_uperp_sq / (1.0 + mean_uperp_sq)))

    dphi_grid = np.linspace(-0.5 * np.pi, 1.5 * np.pi, n_dphi)
    rec_hydro = _reconstruct_g2_surface_from_cov(cov_hydro_full, etap_np, dphi_grid, m_max)
    rec_kapusta_pure = _reconstruct_g2_surface_from_cov(mult_scale * cov_kapusta_np, etap_np, dphi_grid, m_max)
    rec_kapusta_dist = _reconstruct_g2_surface_from_cov(cov_kapusta_distinct, etap_np, dphi_grid, m_max)
    deta_grid = rec_hydro["deta_grid"]

    # Transverse flux-tube collective covariance (pedestal B + collective harmonics V_{2..4})
    ft_kappa_eff = float(flux_tube_kappa * np.sqrt(npart_val / (npart_val + 70.0)))
    cov_flux = _cm_and_recoil_projected_flux_tube_cov(
        g0_batch,
        glauber_init,
        box_lengths,
        n_etap_bins=n_etap_bins,
        m_max=m_max,
        flux_tube_kappa=ft_kappa_eff,
        flux_tube_sigma_perp_fm=flux_tube_sigma_perp_fm,
        flux_tube_xi_eta=flux_tube_xi_eta,
    )
    rec_flux = _reconstruct_g2_surface_from_cov(cov_flux, etap_np, dphi_grid, m_max, v_pt_geom_bg=v_pt_bg_np)

    # Radially focused resonance-decay near-side pair contribution (~11% as in Savchuk 2025 line 169;
    # peripheral zero-flow widths anchored to ALICE G_2^{CD} peripheral baseline ~0.53 in eta, ~0.62 rad in phi)
    pt_focus_factor = np.sqrt(0.5 * (pt_window_gev[0] + pt_window_gev[1]) / 0.65)
    focus_eta = np.sqrt(1.0 + 0.70 * mean_uperp_sq * pt_focus_factor)
    focus_phi = np.sqrt(1.0 + 2.60 * mean_uperp_sq * pt_focus_factor)
    sig_dec_eta = 0.64 / focus_eta
    sig_dec_phi = 0.62 / focus_phi

    dphi_wrapped = np.arctan2(np.sin(dphi_grid), np.cos(dphi_grid))
    shape_dec_2d = np.exp(-0.5 * (deta_grid[:, None] / sig_dec_eta) ** 2) * np.exp(
        -0.5 * (dphi_wrapped[None, :] / sig_dec_phi) ** 2
    )
    ns_mask = np.abs(dphi_grid) <= (0.5 * np.pi + 1e-6)
    hydro_peak_ns = max(float(np.max(rec_hydro["g2_deta_nearside"])), 1e-8)
    dec_ns_0 = max(float(np.mean(shape_dec_2d[len(deta_grid) // 2, ns_mask])), 1e-8)
    decay_2d = (decay_fraction * hydro_peak_ns / dec_ns_0) * shape_dec_2d
    decay_deta_ns = np.mean(decay_2d[:, ns_mask], axis=1)
    decay_dphi = np.mean(decay_2d, axis=0)

    # Evaluate Savchuk (2025) pre-equilibrium balancing covariance for each sigma_0^eta
    KX, KY = np.meshgrid(
        2.0 * np.pi * np.fft.fftfreq(nx, d=dx),
        2.0 * np.pi * np.fft.fftfreq(ny, d=dy),
        indexing="ij",
    )
    G_perp_sqrt = np.exp(-0.25 * (sigma0_perp_fm ** 2) * (KX ** 2 + KY ** 2))
    H_perp = np.real(
        np.fft.ifft2(np.fft.fft2(H_eq, axes=(1, 2)) * G_perp_sqrt[None, :, :, None, None], axes=(1, 2))
    )  # (K, Nx, Ny, Neta, 4)

    eta_s_1d = np.linspace(-0.5 * leta, 0.5 * leta, neta, endpoint=False)
    d_eta_s = eta_s_1d[:, None] - eta_s_1d[None, :]
    dN_ref_tm = float(target_alice_dN_deta) if (target_alice_dN_deta is not None and target_alice_dN_deta > 0) else max(dN_total_mid, 1.0)
    # Ratio <p_T^2>/<p_T>^2 in [p_{T,min}, p_{T,max}] for global P_perp hadronization recoil (Luzum & Ollitrault PRL 106, 102301)
    pt2_over_pt_sq = 1.28

    by_sigma0 = {}
    for sig0_eta in sigma0_eta_list:
        K_bal_eta = (deta / (np.sqrt(2.0 * np.pi) * sig0_eta)) * np.exp(-0.5 * (d_eta_s / sig0_eta) ** 2)
        H_eta_sm = np.tensordot(H_perp, K_bal_eta, axes=([3], [0]))  # (K, Nx, Ny, 4, Neta)
        H_eta_sm = np.transpose(H_eta_sm, (0, 1, 2, 4, 3)).reshape(k_tot, -1)
        H_perp_fl = H_perp.reshape(k_tot, -1)
        cov_bal = -mult_scale * 0.5 * (H_perp_fl @ H_eta_sm.T + H_eta_sm @ H_perp_fl.T)

        # Global event transverse-momentum conservation n=1 dipole recoil over balancing tube N_TM = (3/2)*(dN_ch/deta)*sig0_eta
        N_tm_bal = max(1.5 * dN_ref_tm * float(sig0_eta), 10.0)
        tm_recoil_2d = (
            -(pt2_over_pt_sq / N_tm_bal)
            * np.exp(-0.25 * (deta_grid[:, None] / float(sig0_eta)) ** 2)
            * np.cos(dphi_grid)[None, :]
        )
        tm_recoil_ns = np.mean(tm_recoil_2d[:, ns_mask], axis=1)
        tm_recoil_dphi = np.mean(tm_recoil_2d, axis=0)

        rec_bal = _reconstruct_g2_surface_from_cov(cov_bal, etap_np, dphi_grid, m_max)
        nearside_peak_2d = rec_hydro["surface_2d"] + rec_bal["surface_2d"] + decay_2d
        bg_flow_2d = rec_flux["surface_2d"] + tm_recoil_2d
        full_2d = nearside_peak_2d + bg_flow_2d

        g2_preeq_ns = rec_bal["g2_deta_nearside"]
        g2_hydro_plus_preeq_ns = rec_hydro["g2_deta_nearside"] + g2_preeq_ns
        g2_net_ns = g2_hydro_plus_preeq_ns + decay_deta_ns
        g2_bg_ns = rec_flux["g2_deta_nearside"] + tm_recoil_ns
        g2_full_ns = g2_net_ns + g2_bg_ns

        g2_peak_dphi = rec_hydro["g2_dphi"] + rec_bal["g2_dphi"] + decay_dphi
        g2_bg_dphi = rec_flux["g2_dphi"] + tm_recoil_dphi
        g2_full_dphi = g2_peak_dphi + g2_bg_dphi

        # Azimuthal Fourier harmonics a_m = 2 <G_2(Delta varphi) cos(m Delta varphi)> (m = 1..m_max)
        phi_no_end = dphi_grid[:-1]
        full_no_end = g2_full_dphi[:-1]
        bg_no_end = g2_bg_dphi[:-1]
        harm_full_a = np.array([2.0 * np.mean(full_no_end * np.cos(m * phi_no_end)) for m in range(1, m_max + 1)])
        harm_bg_a = np.array([2.0 * np.mean(bg_no_end * np.cos(m * phi_no_end)) for m in range(1, m_max + 1)])

        # Extract ALICE Eq. (4) longitudinal & azimuthal near-side peak standard deviations
        # (2D flow-subtracted width sigma_{Delta eta} vs. 1D near-side width including v_1, v_3 + V_0 background):
        eta_fit_mask = np.abs(deta_grid) >= 0.15
        sig_deta = _fit_nearside_gaussian_width(
            deta_grid[eta_fit_mask], g2_net_ns[eta_fit_mask], fit_pedestal=True
        )
        sig_deta_1d_bg = _fit_nearside_gaussian_width(
            deta_grid[eta_fit_mask], g2_full_ns[eta_fit_mask], fit_pedestal=True
        )
        s2d_sub = nearside_peak_2d - 0.5 * (nearside_peak_2d[0:1, :] + nearside_peak_2d[-1:, :])
        phi_fit_mask = np.abs(dphi_grid) <= 1.22
        s_phi_1d = np.mean(s2d_sub[:, phi_fit_mask], axis=0)
        s_phi_pos = np.maximum(s_phi_1d - np.min(s_phi_1d), 0.0)
        phi_sub = dphi_grid[phi_fit_mask]
        area_phi = float(np.trapezoid(s_phi_pos, phi_sub))
        if area_phi > 1e-14:
            sig_dphi = float(np.sqrt(np.trapezoid(s_phi_pos * (phi_sub ** 2), phi_sub) / area_phi))
        else:
            sig_dphi = _fit_nearside_gaussian_width(phi_sub, s_phi_1d, fit_pedestal=True)

        g2_kapusta_net_ns = rec_kapusta_pure["g2_deta_nearside"] + g2_preeq_ns + decay_deta_ns
        g2_kapusta_full_ns = rec_kapusta_pure["g2_deta_nearside"] + decay_deta_ns + g2_bg_ns
        sig_deta_kap = _fit_nearside_gaussian_width(
            deta_grid[eta_fit_mask], g2_kapusta_net_ns[eta_fit_mask], fit_pedestal=True
        )

        by_sigma0[float(sig0_eta)] = {
            "sigma0_eta": float(sig0_eta),
            "g2_deta_preeq": g2_preeq_ns,
            "g2_deta_hydro": rec_hydro["g2_deta_nearside"],
            "g2_deta_hydro_plus_preeq": g2_hydro_plus_preeq_ns,
            "g2_deta_net": g2_net_ns,
            "g2_deta_bg_flow": g2_bg_ns,
            "g2_deta_full": g2_full_ns,
            "g2_deta_kapusta_net": g2_kapusta_net_ns,
            "g2_deta_kapusta_full_no_preeq": g2_kapusta_full_ns,
            "g2_dphi_kapusta_full": rec_kapusta_pure["g2_dphi"] + rec_bal["g2_dphi"] + decay_dphi + g2_bg_dphi,
            "sigma_deta_kapusta": sig_deta_kap,
            "g2_dphi_peak": g2_peak_dphi,
            "g2_dphi_bg_flow": g2_bg_dphi,
            "g2_dphi_full": g2_full_dphi,
            "harmonics_full_a1_a4": harm_full_a,
            "harmonics_bg_a1_a4": harm_bg_a,
            "surface_peak_2d": nearside_peak_2d,
            "surface_bg_flow_2d": bg_flow_2d,
            "surface_full_2d": full_2d,
            "sigma_deta": sig_deta,
            "sigma_deta_1d_with_bg": sig_deta_1d_bg,
            "sigma_dphi": sig_dphi,
            "pedestal_B": float(g2_bg_ns[-1]),
        }

    return {
        "pt_window_gev": pt_window_gev,
        "deta_grid": deta_grid,
        "dphi_grid": dphi_grid,
        "dN_ch_deta_in_window": dN_in_win,
        "dN_ch_deta_total": dN_total_mid,
        "mult_scale": mult_scale,
        "mean_pt_mev": mean_pt_mev,
        "mean_v_perp": mean_v_perp,
        "N_part": glauber_init.n_part_total,
        "b_fm": glauber_init.b_fm,
        "g2_deta_hydro": rec_hydro["g2_deta_nearside"],
        "g2_deta_kapusta_fdt": rec_kapusta_pure["g2_deta_nearside"],
        "g2_deta_kapusta_distinct": rec_kapusta_dist["g2_deta_nearside"],
        "g2_deta_kapusta_plus_decay": rec_kapusta_pure["g2_deta_nearside"] + decay_deta_ns,
        "g2_dphi_kapusta_full": rec_kapusta_pure["g2_dphi"] + decay_dphi + rec_flux["g2_dphi"],
        "sigma_deta_kapusta": _fit_nearside_gaussian_width(
            deta_grid[np.abs(deta_grid) >= 0.15],
            (rec_kapusta_pure["g2_deta_nearside"] + decay_deta_ns)[np.abs(deta_grid) >= 0.15],
            fit_pedestal=True,
        ),
        "g2_deta_decay": decay_deta_ns,
        "g2_dphi_flux": rec_flux["g2_dphi"],
        "harmonics_flux": rec_flux["harmonics"],
        "harmonics_hydro": rec_hydro["harmonics"],
        "harmonics_kapusta": rec_kapusta_pure["harmonics"],
        "by_sigma0": by_sigma0,
    }


def alice_acceptance_cell_densities(
    eos: TransportEOS,
    phi_prim: jax.Array,
    eta_s_cell: jax.Array,
    pt_min_fm: float = 0.15 / HBARC_GEV_FM,
    pt_max_fm: float = 2.00 / HBARC_GEV_FM,
    etap_max: float = 0.80,
) -> tuple[jax.Array, jax.Array]:
    """Cooper-Frye cell densities (n_cell, p_T_density_cell) integrated over ALICE |eta|<0.8, 0.15<=p_T<=2.0 GeV/c."""
    dtype = phi_prim.dtype
    eps = eos.regularize_eps(phi_prim[0])
    u_sp = phi_prim[1:4]
    Pi = phi_prim[4]
    pi_c = phi_prim[5:10]

    T = eos.temperature(eps)
    p0 = eos.pressure(eps)
    w0 = eps + p0
    cs2 = eos.cs2(eps)
    gamma = jnp.sqrt(1.0 + jnp.sum(u_sp * u_sp))

    lam_up, _ = canonical_lorentz_boost(u_sp)
    pi_lrf = coeffs_to_shear_3x3(pi_c)
    pi_tetrad = lam_up @ pi_lrf @ lam_up.T

    pt_nodes = jnp.asarray(0.5 * (pt_max_fm - pt_min_fm) * _GL_PT12_X + 0.5 * (pt_max_fm + pt_min_fm), dtype=dtype)[:, None, None]
    pt_w = jnp.asarray(0.5 * (pt_max_fm - pt_min_fm) * _GL_PT12_W, dtype=dtype)[:, None, None]
    etap_nodes = jnp.asarray(etap_max * _GL_ETAP8_X, dtype=dtype)[None, :, None]
    etap_w = jnp.asarray(etap_max * _GL_ETAP8_W, dtype=dtype)[None, :, None]
    phi_nodes = jnp.linspace(0.0, 2.0 * jnp.pi, 16, endpoint=False, dtype=dtype)[None, None, :]
    dphi = 2.0 * jnp.pi / 16.0

    cp = jnp.cos(phi_nodes)
    sp = jnp.sin(phi_nodes)
    pz_lab = pt_nodes * jnp.sinh(etap_nodes)
    p_mag = pt_nodes * jnp.cosh(etap_nodes)
    beta_Pi = jnp.maximum(eos.zeta(eps) / eos.tau_Pi(eps), (1.0 / 15.0) * w0)

    n_acc = jnp.asarray(0.0, dtype=dtype)
    pt_acc = jnp.asarray(0.0, dtype=dtype)
    for m_fm, g_eff in zip(_SPECIES_MASS_FM, _SPECIES_G_EFF):
        m_T = jnp.sqrt(pt_nodes ** 2 + m_fm ** 2)
        E_lab = jnp.sqrt(p_mag ** 2 + m_fm ** 2)
        y_p = jnp.arctanh(jnp.clip(pz_lab / E_lab, -0.999999, 0.999999))
        jac_y = p_mag / E_lab
        dy = y_p - eta_s_cell
        p_tau = m_T * jnp.cosh(dy) + 0.0 * cp
        p_x = pt_nodes * cp + 0.0 * p_tau
        p_y = pt_nodes * sp + 0.0 * p_tau
        p_eta = m_T * jnp.sinh(dy) + 0.0 * cp

        E_lrf = jnp.maximum(gamma * p_tau - u_sp[0] * p_x - u_sp[1] * p_y - u_sp[2] * p_eta, 1e-12)
        f0 = (g_eff / ((2.0 * jnp.pi) ** 3)) * jnp.exp(-E_lrf / T)
        p_cov = jnp.stack([-p_tau, p_x, p_y, p_eta], axis=-1)
        pp_pi = jnp.einsum("...a,ab,...b->...", p_cov, pi_tetrad, p_cov)
        df_shear = pp_pi / (2.0 * w0 * (T ** 2))
        df_bulk = (Pi / beta_Pi) * ((1.0 / 3.0 - cs2) * (E_lrf / T) - (m_fm ** 2) / (3.0 * T * E_lrf))
        f_tot = f0 * jnp.maximum(1.0 + jnp.clip(df_shear + df_bulk, -0.9, 1.5), 0.0)

        meas = pt_w * etap_w * dphi * jac_y * p_tau * pt_nodes
        n_acc = n_acc + jnp.sum(meas * f_tot)
        pt_acc = pt_acc + jnp.sum(meas * pt_nodes * f_tot)
    return n_acc, pt_acc


def compute_alice_pt_centrality_point(
    eos: TransportEOS,
    b_fm: float,
    tau_f: float,
    grid_shape: tuple[int, int, int] = (32, 32, 16),
    box_lengths: tuple[float, float, float] = (42.0, 42.0, 12.8),
    tau0: float = 0.8,
    n_tau_steps: int | None = None,
    kappa_eps: float = 60.0,
    T_freezeout_cut: float = 0.72,
    flux_tube_kappa: float = 0.92,
    flux_tube_sigma_perp_fm: float = 0.52,
    flux_tube_xi_eta: float = 6.5,
    hypervisc_strength: float = 0.05,
) -> dict[str, float]:
    """Compute ALICE 2.76 TeV Pb+Pb event-by-event mean-p_T fluctuation sqrt(C_m)/M(p_T)_m at impact parameter b."""
    from spectralhydro.inhomogeneous import evolve_nonlinear_background

    if n_tau_steps is None:
        n_tau_steps = max(int(round((tau_f - tau0) / 0.075)), 48)
    gl_init = optical_glauber_pbpb_3d(
        b_fm, grid_shape, box_lengths, eos=eos, kappa_eps=kappa_eps, dtype=jnp.float32
    )
    taus = jnp.linspace(tau0, tau_f, n_tau_steps + 1, dtype=jnp.float32)
    bg = evolve_nonlinear_background(
        eos,
        gl_init.phi_init,
        taus,
        box_lengths,
        use_two_thirds_dealias=False,
        regulate_halo=True,
        hypervisc_strength=hypervisc_strength,
    )

    phi_f = bg[-1]
    nx, ny, neta = grid_shape
    lx, ly, leta = box_lengths
    dV = jnp.asarray((lx / nx) * (ly / ny) * (leta / neta), dtype=jnp.float32)
    tau_f_j = jnp.asarray(tau_f, dtype=jnp.float32)

    eta_1d = jnp.linspace(-0.5 * leta, 0.5 * leta, neta, endpoint=False, dtype=jnp.float32)
    eta_3d = jnp.broadcast_to(eta_1d[None, None, :], (nx, ny, neta))
    T_f = eos.temperature(phi_f[..., 0])
    mask_sp = 0.5 * (1.0 + jnp.tanh((T_f - T_freezeout_cut) / 0.04))

    def cell_fn(args):
        pc, ec = args
        n_c, pt_c = alice_acceptance_cell_densities(eos, pc, ec)
        dn_c, dpt_c = jax.jacfwd(lambda p: alice_acceptance_cell_densities(eos, p, ec))(pc)
        return n_c, pt_c, dn_c, dpt_c

    n_fl, pt_fl, dn_fl, dpt_fl = jax.lax.map(
        cell_fn, (phi_f.reshape(-1, 10), eta_3d.reshape(-1)), batch_size=512
    )
    m_fl = mask_sp.reshape(-1)
    N_bar = jnp.maximum(tau_f_j * dV * jnp.sum(m_fl * n_fl), 1e-12)
    PT_bar = tau_f_j * dV * jnp.sum(m_fl * pt_fl)
    mean_pt_fm = jnp.maximum(PT_bar / N_bar, 1e-12)

    w_rel = ((tau_f_j * dV / (N_bar * mean_pt_fm)) * m_fl[:, None]) * (dpt_fl - mean_pt_fm * dn_fl)
    w_batch = w_rel.reshape(1, nx, ny, neta, 10)

    cov_fdt, g0_b = adjoint_fdt_covariance_and_g0(
        eos,
        bg,
        taus,
        w_batch,
        box_lengths,
        T_noise_cut=T_freezeout_cut,
        use_two_thirds_dealias=False,
        hypervisc_strength=hypervisc_strength,
    )
    cov_init = compute_initial_flux_tube_covariance(
        g0_b,
        gl_init,
        box_lengths,
        flux_tube_kappa=flux_tube_kappa,
        flux_tube_sigma_perp_fm=flux_tube_sigma_perp_fm,
        flux_tube_xi_eta=flux_tube_xi_eta,
    )

    var_h = max(float(cov_fdt[0, 0]), 0.0)
    var_i = max(float(cov_init[0, 0]), 0.0)
    return {
        "b_fm": float(b_fm),
        "N_part": float(gl_init.n_part_total),
        "dN_ch_deta": float(N_bar / 1.6),
        "mean_pt_gev": float(mean_pt_fm) * HBARC_GEV_FM,
        "sigma_hydro_pct": 100.0 * np.sqrt(var_h),
        "sigma_init_pct": 100.0 * np.sqrt(var_i),
        "sigma_total_pct": 100.0 * np.sqrt(var_h + var_i),
    }
