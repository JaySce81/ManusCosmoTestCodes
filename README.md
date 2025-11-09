# Curvion Genesis Verification Suite

A comprehensive Python-based testing suite for the **Curvion Genesis** cosmological theory. This package implements the mathematical framework of Curvion Genesis and provides tools to test the theory against observational data from multiple cosmological domains.

## Overview

The Curvion Genesis theory proposes a unified framework for dark matter and dark energy through an **Information Field ($\Phi_I$)** derived from loop quantum cosmology and coarse-grained quantum entanglement. This suite provides modules to test the theory's predictions in:

- **Rotation Curves**: Galactic rotation curves without dark matter
- **Large Scale Structure (LSS)**: Matter density perturbations and growth rates
- **Baryon Acoustic Oscillations (BAO)**: Sound horizon and expansion history
- **Gravitational Lensing**: Angular diameter distances and Einstein radii
- **MCMC Parameter Estimation**: Bayesian inference of theory parameters

## Installation

### Requirements

- Python 3.7 or higher
- NumPy
- SciPy
- Matplotlib

### Setup on Chromebook (Linux Crostini)

1. **Open a Linux terminal** in Crostini
2. **Install Python and pip** (if not already installed):
   ```bash
   sudo apt update
   sudo apt install python3 python3-pip
   ```

3. **Clone or download this repository**:
   ```bash
   git clone https://github.com/yourusername/CurvionGenesis_Verifier.git
   cd CurvionGenesis_Verifier
   ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

### 1. Test Rotation Curves

```python
from rotation_curves import RotationCurveTester

# Create a tester instance
tester = RotationCurveTester()

# Generate synthetic galaxy data
r, v = tester.synthetic_rotation_curve(r_max=20e3*3.086e16, num_points=40)

# Compare Curvion Genesis with Newtonian predictions
results = tester.compare_models(r, v, galaxy_name="Test Galaxy")

# Plot the results
tester.plot_rotation_curve(
    results['r_data'], results['v_data'],
    v_model=results['v_newtonian'],
    v_model_cg=results['v_cg'],
    title="Test Galaxy",
    savefile="rotation_curve.png"
)
```

### 2. Test BAO and Large Scale Structure

```python
from lss_bao import LSS_BAO_Tester

# Create a tester instance
tester = LSS_BAO_Tester()

# Calculate BAO predictions at different redshifts
z_values = [0.5, 1.0, 1.5]
for z in z_values:
    bao_data = tester.bao_peak_scale(z)
    print(f"z={z}: r_s = {bao_data['r_s']/3.086e22:.2f} Mpc")

# Plot comparison with LCDM
z_comparison = np.linspace(0, 2, 10)
tester.plot_comparison(z_comparison, savefile="lss_bao_comparison.png")
```

### 3. Test Gravitational Lensing

```python
from lensing import GravitationalLensingTester

# Create a tester instance
tester = GravitationalLensingTester()

# Compare with LCDM
comparison = tester.compare_with_lcdm(z_l=0.5, z_s=2.0)
print(f"d_A difference: {comparison['difference_percent']:.2f}%")

# Plot lensing geometry
tester.plot_lensing_geometry(z_l=0.5, z_s=2.0, savefile="lensing.png")
```

### 4. Run MCMC Parameter Estimation

```python
from mcmc import run_mcmc_analysis

# Run MCMC
results = run_mcmc_analysis()

# Results include posterior distributions and parameter constraints
print(f"α = {results['means'][0]:.2f} ± {results['stds'][0]:.2f}")
```

## Module Documentation

### `curvion_core.py`

Core mathematical implementation of Curvion Genesis theory.

**Main Class**: `CurvionGenesis`

**Key Methods**:
- `information_field(rho)`: Calculate Information Field as function of density
- `effective_G(rho)`: Calculate density-dependent gravitational constant
- `friedmann_equation(a, z, rho_m)`: Modified Friedmann equation
- `equation_of_state_w(z)`: Dark energy equation of state
- `image_mediated_gravity(M_baryons, rho)`: Effective dark matter from modified gravity

### `rotation_curves.py`

Test rotation curve predictions.

**Main Class**: `RotationCurveTester`

**Key Methods**:
- `rotation_curve_newtonian(r, M_bulge, M_disk)`: Standard Newtonian prediction
- `rotation_curve_cg(r, rho_bulge_profile, rho_disk_profile)`: CG prediction
- `compare_models(r_data, v_data, galaxy_name)`: Compare models against data
- `plot_rotation_curve(...)`: Visualize rotation curves

### `lss_bao.py`

Test large-scale structure and BAO predictions.

**Main Class**: `LSS_BAO_Tester`

**Key Methods**:
- `comoving_distance(z)`: Comoving distance via Friedmann integration
- `growth_rate_perturbations(z)`: Growth factor D(z) from perturbation equations
- `bao_scale(z_drag)`: Sound horizon at drag epoch
- `bao_peak_scale(z_obs)`: Observed BAO peak scale
- `matter_power_spectrum(k, z)`: Matter power spectrum P(k,z)
- `compare_with_lcdm(z_values)`: Compare with LCDM predictions

### `lensing.py`

Test gravitational lensing predictions.

**Main Class**: `GravitationalLensingTester`

**Key Methods**:
- `angular_diameter_distance(z_l, z_s)`: Angular diameter distance between lens and source
- `einstein_radius(M_lens, z_l, z_s)`: Einstein radius for point mass lens
- `deflection_angle(b, M_lens, z_l, z_s)`: Deflection angle
- `lensing_magnification(b, M_lens, z_l, z_s)`: Magnification factor
- `compare_with_lcdm(z_l, z_s)`: Compare with LCDM

### `mcmc.py`

MCMC parameter estimation.

**Main Classes**:
- `SimplifiedLikelihood`: Likelihood function combining multiple constraints
- `MetropolisHastingsMCMC`: MCMC sampler

**Key Methods**:
- `run(initial_params, proposal_sigma, n_iterations, burn_in)`: Run MCMC chain
- `plot_results(savefile)`: Plot trace plots and posteriors
- `corner_plot(savefile)`: Create corner plot of parameter correlations

## Theory Parameters

The Curvion Genesis theory is characterized by four main parameters:

| Parameter | Symbol | Value | Uncertainty | Description |
| :--- | :--- | :--- | :--- | :--- |
| Coupling Constant | $\alpha$ | 52.6 | ±2.7 | Effective coupling in density-dependent G |
| Rotation Curve Parameter | $\beta$ | 0.30 | ±0.03 | Rotation curve amplitude |
| Oscillation Amplitude | $\gamma$ | 0.43 | ±0.04 | Bounce dynamics parameter |
| Neutrino Coupling | $\kappa$ | 0.07 | ±0.02 | Neutrino coupling strength |

## Running Tests

### Run All Tests

```bash
python curvion_core.py
python rotation_curves.py
python lss_bao.py
python lensing.py
python mcmc.py
```

### Run Individual Tests

Each module can be executed independently:

```bash
python rotation_curves.py  # Tests rotation curves
python lss_bao.py         # Tests BAO and LSS
python lensing.py         # Tests gravitational lensing
python mcmc.py            # Runs MCMC parameter estimation
```

## Output

All test modules generate:

1. **Console Output**: Summary statistics and comparison metrics
2. **PNG Plots**: Visualizations of predictions vs. observations
3. **Data Files**: Numerical results for further analysis

Example output files:
- `rotation_curve_synthetic.png`
- `lss_bao_comparison.png`
- `lensing_geometry.png`
- `mcmc_traces.png`
- `mcmc_corner.png`

## Physical Constants and Units

The suite uses SI units throughout:

- **Distance**: meters (m), with conversions to Mpc and kpc
- **Mass**: kilograms (kg), with conversions to solar masses
- **Velocity**: meters per second (m/s)
- **Density**: kg/m³
- **Time**: seconds (s)

Key constants:
- Speed of light: $c = 2.998 \times 10^8$ m/s
- Gravitational constant: $G = 6.674 \times 10^{-11}$ m³ kg⁻¹ s⁻²
- Solar mass: $M_{\odot} = 1.989 \times 10^{30}$ kg
- Megaparsec: 1 Mpc = $3.086 \times 10^{22}$ m

## Customization

### Modify Theory Parameters

```python
from curvion_core import CurvionGenesis

# Create model with custom parameters
cg = CurvionGenesis(
    alpha=55.0,
    beta=0.32,
    gamma=0.45,
    kappa=0.08
)
```

### Adjust Observational Constraints

Edit the `SimplifiedLikelihood` class in `mcmc.py` to change observational constraints:

```python
class SimplifiedLikelihood:
    def __init__(self):
        self.H0_obs = 73.0  # Modify observed H0
        self.sigma8_obs = 0.81  # Modify clustering amplitude
        # ... etc
```

## Limitations and Future Work

### Current Limitations

1. **Simplified Likelihoods**: MCMC uses simplified likelihood functions; full likelihood requires access to actual observational data
2. **Numerical Integration**: Some calculations use approximate transfer functions; full calculations would use CLASS or CAMB
3. **Perturbation Theory**: Uses linearized perturbations; nonlinear regime requires N-body simulations

### Future Enhancements

1. Integration with CLASS or CAMB for more accurate predictions
2. N-body simulations for nonlinear structure formation
3. Real observational data from SDSS, DESI, Planck, etc.
4. Bayesian model comparison with proper evidence calculations
5. Parallel MCMC chains for faster convergence

## References

- Curvion Genesis Theory Document (Version 3.0)
- Planck 2018 Results: Cosmological Parameters
- Riess et al. (2022): H0 measurements
- SDSS, DESI: Large-scale structure data
- Einstein Toolkit: Gravitational lensing calculations

## License

This code is provided for research and educational purposes.

## Contact

For questions or suggestions, please contact the development team.

---

**Last Updated**: November 2025
**Version**: 1.0
**Author**: Manus AI
