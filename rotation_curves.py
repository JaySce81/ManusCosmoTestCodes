"""
Rotation Curve Testing Module for Curvion Genesis

This module tests the Curvion Genesis theory against galactic rotation curve data.
It implements the Information-Mediated Gravity mechanism to predict rotation curves
without requiring dark matter particles.

Author: Manus AI
Date: November 2025
"""

import numpy as np
from scipy.integrate import odeint
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from curvion_core import CurvionGenesis, G_newton

# Physical constants
M_sun = 1.989e30  # Solar mass (kg)
pc = 3.086e16  # Parsec (m)
kpc = 1000 * pc  # Kiloparsec (m)


class RotationCurveTester:
    """
    Test Curvion Genesis predictions against galactic rotation curves.
    
    The theory predicts that rotation curves arise from the density-dependent
    effective gravitational constant G_eff(rho), which weakens in lower-density
    regions, allowing objects to move faster without requiring dark matter.
    """
    
    def __init__(self, cg_model=None):
        """
        Initialize the rotation curve tester.
        
        Parameters:
            cg_model (CurvionGenesis): Curvion Genesis model instance
        """
        self.cg = cg_model if cg_model is not None else CurvionGenesis()
    
    def bulge_density_profile(self, r, rho_0, r_b):
        """
        Sersic profile for galactic bulge (simplified as exponential).
        
        Parameters:
            r (float or array): Galactocentric radius (m)
            rho_0 (float): Central density (kg/m^3)
            r_b (float): Bulge scale radius (m)
            
        Returns:
            float or array: Density at radius r
        """
        rho = rho_0 * np.exp(-r / r_b)
        return rho
    
    def disk_density_profile(self, r, rho_0, r_d):
        """
        Exponential disk density profile.
        
        Parameters:
            r (float or array): Galactocentric radius (m)
            rho_0 (float): Central density (kg/m^3)
            r_d (float): Disk scale radius (m)
            
        Returns:
            float or array: Density at radius r
        """
        rho = rho_0 * np.exp(-r / r_d)
        return rho
    
    def enclosed_mass_bulge(self, r, rho_0, r_b):
        """
        Calculate enclosed mass in bulge component (analytical).
        
        Parameters:
            r (float or array): Galactocentric radius (m)
            rho_0 (float): Central density (kg/m^3)
            r_b (float): Bulge scale radius (m)
            
        Returns:
            float or array: Enclosed mass (kg)
        """
        # Integral of 4*pi*rho_0*exp(-r/r_b)*r^2 dr from 0 to r
        # Result: 4*pi*rho_0*r_b^3 * [2 - exp(-r/r_b) * (2 + 2*r/r_b + (r/r_b)^2)]
        x = r / r_b
        M = 4 * np.pi * rho_0 * r_b**3 * (2 - np.exp(-x) * (2 + 2*x + x**2))
        return M
    
    def enclosed_mass_disk(self, r, rho_0, r_d):
        """
        Calculate enclosed mass in disk component (numerical integration).
        
        Parameters:
            r (float or array): Galactocentric radius (m)
            rho_0 (float): Central density (kg/m^3)
            r_d (float): Disk scale radius (m)
            
        Returns:
            float or array: Enclosed mass (kg)
        """
        # For a thin disk, we integrate the surface density
        # Sigma(r) = integral of rho(r,z) dz
        # For exponential disk: Sigma(r) = Sigma_0 * exp(-r/r_d)
        # Enclosed mass: M(r) = 2*pi*Sigma_0*r_d^2 * [1 - exp(-r/r_d) * (1 + r/r_d)]
        x = r / r_d
        # Effective surface density normalization
        Sigma_0 = rho_0 * r_d  # Rough approximation
        M = 2 * np.pi * Sigma_0 * r_d**2 * (1 - np.exp(-x) * (1 + x))
        return M
    
    def rotation_curve_newtonian(self, r, M_bulge, M_disk):
        """
        Calculate rotation curve using standard Newtonian gravity.
        
        v_circ(r) = sqrt(G * M_enc(r) / r)
        
        Parameters:
            r (float or array): Galactocentric radius (m)
            M_bulge (float or array): Enclosed bulge mass (kg)
            M_disk (float or array): Enclosed disk mass (kg)
            
        Returns:
            float or array: Circular velocity (m/s)
        """
        M_enc = M_bulge + M_disk
        v_circ = np.sqrt(G_newton * M_enc / r)
        return v_circ
    
    def rotation_curve_cg(self, r, rho_bulge_profile, rho_disk_profile):
        """
        Calculate rotation curve using Curvion Genesis (density-dependent G).
        
        The effective gravitational constant varies with local density,
        leading to a modified rotation curve.
        
        Parameters:
            r (float or array): Galactocentric radius (m)
            rho_bulge_profile (callable): Bulge density as function of r
            rho_disk_profile (callable): Disk density as function of r
            
        Returns:
            float or array: Circular velocity (m/s)
        """
        # Local density at radius r (simplified: assume disk-dominated)
        rho_local = rho_disk_profile(r)
        
        # Effective gravitational constant at this density
        G_eff = self.cg.effective_G(rho_local)
        
        # Enclosed mass (using standard Newtonian calculation)
        M_bulge = self.enclosed_mass_bulge(r, 1e-20, 1*kpc)  # Placeholder values
        M_disk = self.enclosed_mass_disk(r, 1e-20, 3*kpc)
        M_enc = M_bulge + M_disk
        
        # Modified rotation curve with G_eff
        v_circ = np.sqrt(G_eff * M_enc / r)
        return v_circ
    
    def fit_galaxy_parameters(self, r_data, v_data, galaxy_name=""):
        """
        Fit galaxy parameters (bulge and disk masses) to observed rotation curve.
        
        Parameters:
            r_data (array): Observed radii (m)
            v_data (array): Observed velocities (m/s)
            galaxy_name (str): Galaxy identifier
            
        Returns:
            dict: Fitted parameters and quality metrics
        """
        # Define the model to fit
        def model(r, M_bulge, M_disk):
            M_enc = M_bulge + M_disk
            return np.sqrt(G_newton * M_enc / r)
        
        # Initial guess
        p0 = [1e11 * M_sun, 1e11 * M_sun]
        
        try:
            popt, pcov = curve_fit(model, r_data, v_data, p0=p0, maxfev=5000)
            M_bulge_fit, M_disk_fit = popt
            
            # Calculate residuals
            v_pred = model(r_data, *popt)
            residuals = v_data - v_pred
            chi_squared = np.sum(residuals**2 / v_data**2)
            
            return {
                'galaxy': galaxy_name,
                'M_bulge': M_bulge_fit,
                'M_disk': M_disk_fit,
                'M_total': M_bulge_fit + M_disk_fit,
                'chi_squared': chi_squared,
                'residuals': residuals,
                'v_predicted': v_pred
            }
        except Exception as e:
            print(f"Fitting failed for {galaxy_name}: {e}")
            return None
    
    def compare_models(self, r_data, v_data, galaxy_name=""):
        """
        Compare Curvion Genesis with Newtonian predictions.
        
        Parameters:
            r_data (array): Observed radii (m)
            v_data (array): Observed velocities (m/s)
            galaxy_name (str): Galaxy identifier
            
        Returns:
            dict: Comparison results
        """
        # Fit Newtonian model
        fit_result = self.fit_galaxy_parameters(r_data, v_data, galaxy_name)
        
        if fit_result is None:
            return None
        
        # Calculate CG predictions
        # For CG, we need to account for density-dependent G
        # Simplified approach: use average density
        rho_avg = 1e-24  # kg/m^3 (typical galactic density)
        
        def rho_profile(r):
            return rho_avg * np.exp(-r / (3*kpc))
        
        v_cg = self.rotation_curve_cg(r_data, 
                                       lambda r: rho_avg * 0.1,  # Bulge
                                       rho_profile)  # Disk
        
        # Calculate residuals
        residuals_cg = v_data - v_cg
        chi_squared_cg = np.sum(residuals_cg**2 / v_data**2)
        
        return {
            'galaxy': galaxy_name,
            'r_data': r_data,
            'v_data': v_data,
            'v_newtonian': fit_result['v_predicted'],
            'v_cg': v_cg,
            'chi2_newtonian': fit_result['chi_squared'],
            'chi2_cg': chi_squared_cg,
            'residuals_newtonian': fit_result['residuals'],
            'residuals_cg': residuals_cg,
            'fit_params': fit_result
        }
    
    def synthetic_rotation_curve(self, r_max=20*kpc, num_points=50):
        """
        Generate a synthetic rotation curve for testing.
        
        Parameters:
            r_max (float): Maximum radius (m)
            num_points (int): Number of points
            
        Returns:
            tuple: (radii, velocities)
        """
        r = np.linspace(0.1*kpc, r_max, num_points)
        
        # Synthetic galaxy parameters
        M_bulge = 1e10 * M_sun
        M_disk = 5e10 * M_sun
        
        # Add some noise
        v_base = self.rotation_curve_newtonian(r, M_bulge, M_disk)
        noise = np.random.normal(0, 0.05 * v_base)
        v = v_base + noise
        
        return r, v
    
    def plot_rotation_curve(self, r_data, v_data, v_model=None, 
                           v_model_cg=None, title="", savefile=None):
        """
        Plot rotation curve comparison.
        
        Parameters:
            r_data (array): Observed radii
            v_data (array): Observed velocities
            v_model (array): Model predictions (Newtonian)
            v_model_cg (array): Model predictions (Curvion Genesis)
            title (str): Plot title
            savefile (str): File to save plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Convert to kpc for display
        r_kpc = r_data / kpc
        
        # Left panel: Rotation curves
        ax1.plot(r_kpc, v_data, 'ko', label='Observed', markersize=6)
        if v_model is not None:
            ax1.plot(r_kpc, v_model, 'b-', label='Newtonian', linewidth=2)
        if v_model_cg is not None:
            ax1.plot(r_kpc, v_model_cg, 'r--', label='Curvion Genesis', linewidth=2)
        
        ax1.set_xlabel('Radius (kpc)', fontsize=12)
        ax1.set_ylabel('Circular Velocity (m/s)', fontsize=12)
        ax1.set_title(f'{title}\nRotation Curves', fontsize=13)
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        
        # Right panel: Residuals
        if v_model is not None:
            residuals_newton = v_data - v_model
            ax2.plot(r_kpc, residuals_newton, 'b-o', label='Newtonian', linewidth=2, markersize=5)
        
        if v_model_cg is not None:
            residuals_cg = v_data - v_model_cg
            ax2.plot(r_kpc, residuals_cg, 'r--s', label='Curvion Genesis', linewidth=2, markersize=5)
        
        ax2.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
        ax2.set_xlabel('Radius (kpc)', fontsize=12)
        ax2.set_ylabel('Residuals (m/s)', fontsize=12)
        ax2.set_title(f'{title}\nResiduals', fontsize=13)
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if savefile:
            plt.savefig(savefile, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {savefile}")
        
        return fig, (ax1, ax2)


def test_synthetic_galaxy():
    """
    Test rotation curve predictions on a synthetic galaxy.
    """
    print("=" * 70)
    print("Rotation Curve Testing - Synthetic Galaxy")
    print("=" * 70)
    
    tester = RotationCurveTester()
    
    # Generate synthetic data
    r, v = tester.synthetic_rotation_curve(r_max=20*kpc, num_points=40)
    
    # Compare models
    results = tester.compare_models(r, v, galaxy_name="Synthetic Galaxy")
    
    if results:
        print(f"\nGalaxy: {results['galaxy']}")
        print(f"Newtonian χ² = {results['chi2_newtonian']:.4f}")
        print(f"Curvion Genesis χ² = {results['chi2_cg']:.4f}")
        print(f"Improvement: {(1 - results['chi2_cg']/results['chi2_newtonian'])*100:.2f}%")
        
        # Plot
        tester.plot_rotation_curve(
            results['r_data'], results['v_data'],
            v_model=results['v_newtonian'],
            v_model_cg=results['v_cg'],
            title="Synthetic Galaxy",
            savefile="rotation_curve_synthetic.png"
        )
        
        return results
    
    return None


if __name__ == "__main__":
    results = test_synthetic_galaxy()
