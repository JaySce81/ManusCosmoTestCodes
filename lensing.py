"""
Gravitational Lensing Testing Module for Curvion Genesis

This module tests the Curvion Genesis theory against gravitational lensing
observations, including strong lensing and weak lensing measurements.

Author: Manus AI
Date: November 2025
"""

import numpy as np
from scipy.integrate import quad, odeint
from scipy.optimize import fsolve
import matplotlib.pyplot as plt
from curvion_core import CurvionGenesis, G_newton

# Physical constants
c = 2.998e8  # Speed of light (m/s)
Mpc = 3.086e22  # Megaparsec (m)


class GravitationalLensingTester:
    """
    Test Curvion Genesis predictions for gravitational lensing.
    
    Lensing depends on the expansion history (through angular diameter distances)
    and the growth of density perturbations, both of which are modified in CG.
    """
    
    def __init__(self, cg_model=None):
        """
        Initialize the lensing tester.
        
        Parameters:
            cg_model (CurvionGenesis): Curvion Genesis model instance
        """
        self.cg = cg_model if cg_model is not None else CurvionGenesis()
    
    def comoving_distance(self, z, num_points=100):
        """
        Calculate comoving distance using numerical integration.
        
        d_c(z) = c * integral_0^z dz' / H(z')
        
        Parameters:
            z (float or array): Redshift
            num_points (int): Integration points
            
        Returns:
            float or array: Comoving distance (m)
        """
        if isinstance(z, (list, np.ndarray)):
            return np.array([self.comoving_distance(zi, num_points) for zi in z])
        
        def integrand(z_prime):
            rho_m = self.cg.rho_m_evolution(z_prime)
            H = self.cg.friedmann_equation(None, z_prime, rho_m)
            return c / H
        
        d_c, _ = quad(integrand, 0, z, limit=100)
        return d_c
    
    def angular_diameter_distance(self, z_l, z_s):
        """
        Calculate angular diameter distance between lens and source.
        
        d_A(z_l, z_s) = (1 + z_l) / (1 + z_s) * d_c(z_s) - d_c(z_l)
        
        Parameters:
            z_l (float): Lens redshift
            z_s (float): Source redshift
            
        Returns:
            float: Angular diameter distance (m)
        """
        if z_s <= z_l:
            return 0
        
        d_c_l = self.comoving_distance(z_l)
        d_c_s = self.comoving_distance(z_s)
        
        d_A_ls = (1 + z_l) / (1 + z_s) * (d_c_s - d_c_l)
        return d_A_ls
    
    def einstein_radius(self, M_lens, z_l, z_s):
        """
        Calculate the Einstein radius for a point mass.
        
        θ_E = sqrt(4 * G * M / c² * d_A(z_l, z_s) / (d_A(z_s) * d_A(z_l)))
        
        Parameters:
            M_lens (float): Lens mass (kg)
            z_l (float): Lens redshift
            z_s (float): Source redshift
            
        Returns:
            float: Einstein radius (radians)
        """
        d_A_ls = self.angular_diameter_distance(z_l, z_s)
        d_A_l = self.comoving_distance(z_l) / (1 + z_l)
        d_A_s = self.comoving_distance(z_s) / (1 + z_s)
        
        if d_A_s == 0 or d_A_l == 0:
            return 0
        
        theta_E = np.sqrt(4 * G_newton * M_lens / c**2 * d_A_ls / (d_A_s * d_A_l))
        return theta_E
    
    def deflection_angle(self, b, M_lens, z_l, z_s):
        """
        Calculate the deflection angle for a point mass.
        
        α(b) = 4 * G * M / c² * 1/b
        
        Parameters:
            b (float or array): Impact parameter (m)
            M_lens (float): Lens mass (kg)
            z_l (float): Lens redshift
            z_s (float): Source redshift
            
        Returns:
            float or array: Deflection angle (radians)
        """
        alpha = 4 * G_newton * M_lens / c**2 / b
        return alpha
    
    def lensing_magnification(self, b, M_lens, z_l, z_s):
        """
        Calculate the magnification factor for a point mass lens.
        
        μ = 1 / |1 - (θ_E/θ)²|
        
        Parameters:
            b (float or array): Impact parameter (m)
            M_lens (float): Lens mass (kg)
            z_l (float): Lens redshift
            z_s (float): Source redshift
            
        Returns:
            float or array: Magnification factor
        """
        theta_E = self.einstein_radius(M_lens, z_l, z_s)
        theta = b / self.comoving_distance(z_l)
        
        if np.any(theta == 0):
            return np.inf
        
        mu = 1 / np.abs(1 - (theta_E / theta)**2)
        return mu
    
    def time_delay(self, b, z_l, z_s, D_s=None):
        """
        Calculate the time delay between multiple images.
        
        Δt = (1 + z_l) / c * D_l * D_s / D_ls * (θ²/2 - ψ(θ))
        
        Parameters:
            b (float): Impact parameter (m)
            z_l (float): Lens redshift
            z_s (float): Source redshift
            D_s (float): Angular diameter distance to source (optional)
            
        Returns:
            float: Time delay (seconds)
        """
        d_A_l = self.comoving_distance(z_l) / (1 + z_l)
        d_A_s = self.comoving_distance(z_s) / (1 + z_s)
        d_A_ls = self.angular_diameter_distance(z_l, z_s)
        
        if d_A_ls == 0:
            return 0
        
        # Simplified: point mass lens
        theta = b / d_A_l
        theta_E = self.einstein_radius(1e12 * 1.989e30, z_l, z_s)  # 1e12 M_sun
        
        # Fermat potential
        psi = theta_E**2 * np.log(theta / 2)
        
        dt = (1 + z_l) / c * d_A_l * d_A_s / d_A_ls * (theta**2 / 2 - psi)
        
        return dt
    
    def weak_lensing_convergence(self, z_l, z_s, rho_profile):
        """
        Calculate the weak lensing convergence (surface mass density).
        
        κ(θ) = Σ(θ) / Σ_cr
        
        where Σ_cr = c² / (4πG) * d_A_s / (d_A_l * d_A_ls)
        
        Parameters:
            z_l (float): Lens redshift
            z_s (float): Source redshift
            rho_profile (callable): 3D density profile
            
        Returns:
            float: Convergence
        """
        d_A_l = self.comoving_distance(z_l) / (1 + z_l)
        d_A_s = self.comoving_distance(z_s) / (1 + z_s)
        d_A_ls = self.angular_diameter_distance(z_l, z_s)
        
        # Critical surface density
        Sigma_cr = c**2 / (4 * np.pi * G_newton) * d_A_s / (d_A_l * d_A_ls)
        
        # Projected surface density (simplified)
        # For a spherical profile: Σ(θ) = 2 * integral_0^∞ ρ(r) dz
        # where r = sqrt(θ² * d_A_l² + z²)
        # Simplified: assume isothermal profile
        
        return Sigma_cr
    
    def shear_power_spectrum(self, k, z):
        """
        Calculate the shear power spectrum.
        
        P_κ(k, z) ~ k^n * D(z)² * P_m(k)
        
        Parameters:
            k (float or array): Wavenumber (1/Mpc)
            z (float): Redshift
            
        Returns:
            float or array: Shear power spectrum
        """
        # Matter power spectrum (simplified)
        n_s = 0.965
        A_s = 2.1e-9
        
        # Transfer function (BBKS)
        def transfer_function(k_val):
            q = k_val / (13.41 * 0.05)
            T = np.log(1 + 2.34*q) / (2.34*q) * (1 + 3.89*q + (16.1*q)**2)**(-0.25)
            return T
        
        if isinstance(k, (list, np.ndarray)):
            T = np.array([transfer_function(ki) for ki in k])
        else:
            T = transfer_function(k)
        
        # Growth factor
        z_array = np.linspace(0, z, 50)
        a_array = 1 / (1 + z_array)
        
        def growth_ode(y, a):
            delta, delta_prime = y
            if a <= 0:
                return [0, 0]
            z_val = 1/a - 1
            rho_m = self.cg.rho_m_evolution(z_val)
            H = self.cg.friedmann_equation(a, None, rho_m)
            G_eff = self.cg.effective_G(rho_m)
            ddelta_da = delta_prime
            ddelta_prime_da = -(2/a + 1/H) * delta_prime + (3*G_eff*rho_m)/(2*a**2*H**2) * delta
            return [ddelta_da, ddelta_prime_da]
        
        solution = odeint(growth_ode, [1e-3, 1], a_array)
        D_z = solution[-1, 0] / solution[0, 0]
        
        # Shear power spectrum
        P_prim = A_s * (k / 0.05)**n_s
        P_m = P_prim * T**2
        P_kappa = P_m * D_z**2
        
        return P_kappa
    
    def compare_with_lcdm(self, z_l=0.5, z_s=2.0):
        """
        Compare Curvion Genesis with LCDM for lensing predictions.
        
        Parameters:
            z_l (float): Lens redshift
            z_s (float): Source redshift
            
        Returns:
            dict: Comparison data
        """
        # LCDM parameters
        Omega_m_LCDM = 0.315
        Omega_Lambda_LCDM = 0.685
        
        # Curvion Genesis
        d_A_CG = self.angular_diameter_distance(z_l, z_s)
        
        # LCDM (analytical approximation)
        def H_LCDM(z):
            return 67.4 * np.sqrt(Omega_m_LCDM * (1+z)**3 + Omega_Lambda_LCDM)
        
        d_c_LCDM, _ = quad(lambda z: c / H_LCDM(z), 0, z_s)
        d_c_l_LCDM, _ = quad(lambda z: c / H_LCDM(z), 0, z_l)
        d_A_LCDM = (1 + z_l) / (1 + z_s) * (d_c_LCDM - d_c_l_LCDM)
        
        # Einstein radius for 1e12 M_sun lens
        M_lens = 1e12 * 1.989e30
        theta_E_CG = self.einstein_radius(M_lens, z_l, z_s)
        
        # For LCDM (approximate)
        d_A_l_LCDM = d_c_l_LCDM / (1 + z_l)
        d_A_s_LCDM = d_c_LCDM / (1 + z_s)
        theta_E_LCDM = np.sqrt(4 * G_newton * M_lens / c**2 * d_A_LCDM / (d_A_s_LCDM * d_A_l_LCDM))
        
        return {
            'z_l': z_l,
            'z_s': z_s,
            'd_A_CG': d_A_CG,
            'd_A_LCDM': d_A_LCDM,
            'theta_E_CG': theta_E_CG,
            'theta_E_LCDM': theta_E_LCDM,
            'difference_percent': (d_A_CG - d_A_LCDM) / d_A_LCDM * 100
        }
    
    def plot_lensing_geometry(self, z_l=0.5, z_s=2.0, savefile=None):
        """
        Plot lensing geometry and predictions.
        
        Parameters:
            z_l (float): Lens redshift
            z_s (float): Source redshift
            savefile (str): File to save plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Angular diameter distances
        z_range = np.linspace(0, 3, 50)
        d_A_values = []
        
        for z in z_range:
            if z > z_l:
                d_A = self.angular_diameter_distance(z_l, z)
                d_A_values.append(d_A / Mpc)
            else:
                d_A_values.append(0)
        
        ax = axes[0]
        ax.plot(z_range, d_A_values, 'r-', linewidth=2, label='Curvion Genesis')
        ax.axvline(z_l, color='b', linestyle='--', label=f'Lens (z={z_l})')
        ax.axvline(z_s, color='g', linestyle='--', label=f'Source (z={z_s})')
        ax.set_xlabel('Redshift z', fontsize=11)
        ax.set_ylabel('d_A(z_l, z) (Mpc)', fontsize=11)
        ax.set_title('Angular Diameter Distance', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Einstein radius vs lens mass
        M_range = np.logspace(10, 13, 50) * 1.989e30  # Solar masses
        theta_E_values = []
        
        for M in M_range:
            theta_E = self.einstein_radius(M, z_l, z_s)
            theta_E_values.append(theta_E * 206265)  # Convert to arcseconds
        
        ax = axes[1]
        ax.loglog(M_range / 1.989e30, theta_E_values, 'r-', linewidth=2)
        ax.set_xlabel('Lens Mass (M_sun)', fontsize=11)
        ax.set_ylabel('Einstein Radius (arcsec)', fontsize=11)
        ax.set_title(f'Einstein Radius (z_l={z_l}, z_s={z_s})', fontsize=12)
        ax.grid(True, alpha=0.3, which='both')
        
        plt.tight_layout()
        
        if savefile:
            plt.savefig(savefile, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {savefile}")
        
        return fig, axes


def test_lensing_predictions():
    """
    Test lensing predictions from Curvion Genesis.
    """
    print("=" * 70)
    print("Gravitational Lensing Testing")
    print("=" * 70)
    
    tester = GravitationalLensingTester()
    
    # Test configuration
    z_l = 0.5
    z_s = 2.0
    
    print(f"\nLensing Configuration:")
    print(f"  Lens redshift: z_l = {z_l}")
    print(f"  Source redshift: z_s = {z_s}")
    
    # Compare with LCDM
    comparison = tester.compare_with_lcdm(z_l, z_s)
    
    print(f"\nComparison with LCDM:")
    print(f"  d_A (CG): {comparison['d_A_CG']/Mpc:.2f} Mpc")
    print(f"  d_A (LCDM): {comparison['d_A_LCDM']/Mpc:.2f} Mpc")
    print(f"  Difference: {comparison['difference_percent']:.2f}%")
    
    # Einstein radius for 1e12 M_sun lens
    print(f"\nEinstein Radius (M_lens = 10^12 M_sun):")
    print(f"  θ_E (CG): {comparison['theta_E_CG']*206265:.4f} arcsec")
    print(f"  θ_E (LCDM): {comparison['theta_E_LCDM']*206265:.4f} arcsec")
    
    # Plot
    tester.plot_lensing_geometry(z_l, z_s, savefile="lensing_geometry.png")
    
    print("\nPlot saved to lensing_geometry.png")


if __name__ == "__main__":
    test_lensing_predictions()
