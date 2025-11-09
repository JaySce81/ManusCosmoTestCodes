"""
Large Scale Structure and BAO Testing Module for Curvion Genesis

This module tests the Curvion Genesis theory against large-scale structure
observations, including Baryon Acoustic Oscillations (BAO) measurements.

Author: Manus AI
Date: November 2025
"""

import numpy as np
from scipy.integrate import odeint, quad
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
from curvion_core import CurvionGenesis, G_newton, H0_SI

# Physical constants
c = 2.998e8  # Speed of light (m/s)
Mpc = 3.086e22  # Megaparsec (m)
H0_Planck = 67.4  # km/s/Mpc


class LSS_BAO_Tester:
    """
    Test Curvion Genesis predictions for large-scale structure and BAO.
    
    The theory's modified Friedmann equation and density-dependent gravity
    affect the growth of density perturbations and the expansion history,
    which in turn affect BAO measurements.
    """
    
    def __init__(self, cg_model=None):
        """
        Initialize the LSS/BAO tester.
        
        Parameters:
            cg_model (CurvionGenesis): Curvion Genesis model instance
        """
        self.cg = cg_model if cg_model is not None else CurvionGenesis()
    
    def comoving_distance(self, z, num_points=1000):
        """
        Calculate comoving distance using numerical integration of Friedmann equation.
        
        d_c(z) = c * integral_0^z dz' / H(z')
        
        Parameters:
            z (float or array): Redshift
            num_points (int): Number of integration points
            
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
    
    def angular_diameter_distance(self, z):
        """
        Calculate angular diameter distance.
        
        d_A(z) = d_c(z) / (1 + z)
        
        Parameters:
            z (float or array): Redshift
            
        Returns:
            float or array: Angular diameter distance (m)
        """
        d_c = self.comoving_distance(z)
        d_A = d_c / (1 + z)
        return d_A
    
    def luminosity_distance(self, z):
        """
        Calculate luminosity distance.
        
        d_L(z) = (1 + z) * d_c(z)
        
        Parameters:
            z (float or array): Redshift
            
        Returns:
            float or array: Luminosity distance (m)
        """
        d_c = self.comoving_distance(z)
        d_L = (1 + z) * d_c
        return d_L
    
    def growth_rate_perturbations(self, z, num_steps=100):
        """
        Integrate the growth of density perturbations using the linearized equation.
        
        d²δ/dt² + 2H(dδ/dt) = 4πG_eff * ρ_m * δ
        
        Parameters:
            z (float or array): Redshift range
            num_steps (int): Number of integration steps
            
        Returns:
            tuple: (redshift array, growth factor D(z))
        """
        # Convert redshift to scale factor
        if isinstance(z, (list, np.ndarray)):
            a = 1 / (1 + np.array(z))
        else:
            a = 1 / (1 + z)
        
        # ODE system for growth factor
        def growth_ode(y, a):
            delta, delta_prime = y
            
            if a <= 0:
                return [0, 0]
            
            z_val = 1/a - 1
            rho_m = self.cg.rho_m_evolution(z_val)
            H = self.cg.friedmann_equation(a, None, rho_m)
            G_eff = self.cg.effective_G(rho_m)
            
            # d²δ/da² + (2/a + H'/H²) * dδ/da - 3/(2*a²*H²) * G_eff/G_0 * rho_m * δ = 0
            # Rewrite as first-order system
            ddelta_da = delta_prime
            ddelta_prime_da = -(2/a + 1/H) * delta_prime + (3*G_eff*rho_m)/(2*a**2*H**2) * delta
            
            return [ddelta_da, ddelta_prime_da]
        
        # Initial conditions (early universe)
        a_init = 1e-3
        y0 = [a_init, 1]  # delta ~ a in matter-dominated era
        
        # Integration
        a_eval = np.linspace(a_init, 1, num_steps)
        solution = odeint(growth_ode, y0, a_eval)
        
        z_eval = 1/a_eval - 1
        D = solution[:, 0]
        
        # Normalize to D(z=0) = 1
        D = D / D[-1]
        
        return z_eval, D
    
    def growth_rate_f(self, z):
        """
        Calculate the growth rate f(z) = d(ln D)/d(ln a).
        
        Parameters:
            z (float or array): Redshift
            
        Returns:
            float or array: Growth rate f(z)
        """
        z_array, D_array = self.growth_rate_perturbations(z if isinstance(z, (list, np.ndarray)) else [z])
        
        # Numerical derivative
        if isinstance(z, (list, np.ndarray)):
            f_values = []
            for zi in z:
                idx = np.argmin(np.abs(z_array - zi))
                if idx > 0 and idx < len(z_array) - 1:
                    dD_dz = (D_array[idx+1] - D_array[idx-1]) / (z_array[idx+1] - z_array[idx-1])
                    a = 1 / (1 + zi)
                    f = -(1 + zi) * dD_dz / D_array[idx]
                    f_values.append(f)
                else:
                    f_values.append(0.5)  # Default value
            return np.array(f_values)
        else:
            idx = np.argmin(np.abs(z_array - z))
            if idx > 0 and idx < len(z_array) - 1:
                dD_dz = (D_array[idx+1] - D_array[idx-1]) / (z_array[idx+1] - z_array[idx-1])
                a = 1 / (1 + z)
                f = -(1 + z) * dD_dz / D_array[idx]
                return f
            else:
                return 0.5
    
    def bao_scale(self, z_drag=1090):
        """
        Calculate the BAO scale (sound horizon at drag epoch).
        
        r_s = c * integral_0^z_drag dz / (H(z) * sqrt(1 + 3*rho_b/4*rho_gamma))
        
        Parameters:
            z_drag (float): Redshift of baryon drag epoch
            
        Returns:
            float: Sound horizon at drag epoch (m)
        """
        def integrand(z):
            rho_m = self.cg.rho_m_evolution(z)
            H = self.cg.friedmann_equation(None, z, rho_m)
            # Simplified: assume sound speed ~ c/sqrt(3) in radiation era
            return c / (H * np.sqrt(3))
        
        r_s, _ = quad(integrand, 0, z_drag, limit=100)
        return r_s
    
    def bao_peak_scale(self, z_obs):
        """
        Calculate the observed BAO peak scale.
        
        θ_BAO = r_s / d_A(z)  (angular scale)
        d_BAO = r_s / (1 + z) * H(z) / c  (redshift scale)
        
        Parameters:
            z_obs (float): Observation redshift
            
        Returns:
            dict: BAO scales
        """
        r_s = self.bao_scale()
        d_A = self.angular_diameter_distance(z_obs)
        rho_m = self.cg.rho_m_evolution(z_obs)
        H = self.cg.friedmann_equation(None, z_obs, rho_m)
        
        theta_BAO = r_s / d_A  # Angular scale (radians)
        d_BAO = r_s * H / (c * (1 + z_obs))  # Redshift scale
        
        return {
            'r_s': r_s,
            'd_A': d_A,
            'H': H,
            'theta_BAO': theta_BAO,
            'd_BAO': d_BAO,
            'theta_BAO_arcmin': np.degrees(theta_BAO) * 60,  # Convert to arcmin
        }
    
    def matter_power_spectrum(self, k, z=0):
        """
        Calculate the matter power spectrum P(k,z).
        
        P(k,z) ~ k^n_s * T(k)² * D(z)²
        
        where T(k) is the transfer function and D(z) is the growth factor.
        
        Parameters:
            k (float or array): Wavenumber (1/Mpc)
            z (float): Redshift
            
        Returns:
            float or array: Power spectrum P(k,z)
        """
        # Primordial spectral index
        n_s = 0.965
        
        # Growth factor
        _, D_array = self.growth_rate_perturbations([0, z])
        D_z = D_array[-1]
        
        # Transfer function (BBKS approximation, simplified)
        def transfer_function(k_val):
            q = k_val / (13.41 * 0.05)  # Normalized wavenumber
            T = np.log(1 + 2.34*q) / (2.34*q) * (1 + 3.89*q + (16.1*q)**2 + (5.46*q)**3 + (6.71*q)**4)**(-0.25)
            return T
        
        if isinstance(k, (list, np.ndarray)):
            T = np.array([transfer_function(ki) for ki in k])
        else:
            T = transfer_function(k)
        
        # Primordial power spectrum
        A_s = 2.1e-9  # Amplitude
        P_prim = A_s * (k / 0.05)**n_s
        
        # Matter power spectrum
        P_k = P_prim * T**2 * D_z**2
        
        return P_k
    
    def compare_with_lcdm(self, z_values):
        """
        Compare Curvion Genesis with LCDM predictions.
        
        Parameters:
            z_values (array): Redshift values
            
        Returns:
            dict: Comparison data
        """
        results = {
            'z': z_values,
            'H_CG': [],
            'H_LCDM': [],
            'd_A_CG': [],
            'd_A_LCDM': [],
            'f_CG': [],
        }
        
        # LCDM parameters
        Omega_m_LCDM = 0.315
        Omega_Lambda_LCDM = 0.685
        
        for z in z_values:
            # Curvion Genesis
            rho_m = self.cg.rho_m_evolution(z)
            H_CG = self.cg.friedmann_equation(None, z, rho_m)
            d_A_CG = self.angular_diameter_distance(z)
            f_CG = self.growth_rate_f(z)
            
            # LCDM
            H_LCDM = H0_SI * np.sqrt(Omega_m_LCDM * (1+z)**3 + Omega_Lambda_LCDM)
            # LCDM comoving distance (analytical approximation)
            d_c_LCDM = c / H0_SI * quad(lambda zp: 1/np.sqrt(Omega_m_LCDM*(1+zp)**3 + Omega_Lambda_LCDM), 0, z)[0]
            d_A_LCDM = d_c_LCDM / (1 + z)
            
            results['H_CG'].append(H_CG)
            results['H_LCDM'].append(H_LCDM)
            results['d_A_CG'].append(d_A_CG)
            results['d_A_LCDM'].append(d_A_LCDM)
            results['f_CG'].append(f_CG)
        
        return results
    
    def plot_comparison(self, z_values, savefile=None):
        """
        Plot comparison between Curvion Genesis and LCDM.
        
        Parameters:
            z_values (array): Redshift values
            savefile (str): File to save plot
        """
        results = self.compare_with_lcdm(z_values)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Hubble parameter
        ax = axes[0, 0]
        ax.plot(results['z'], results['H_CG'], 'r-', label='Curvion Genesis', linewidth=2)
        ax.plot(results['z'], results['H_LCDM'], 'b--', label='LCDM', linewidth=2)
        ax.set_xlabel('Redshift z', fontsize=11)
        ax.set_ylabel('H(z) (1/s)', fontsize=11)
        ax.set_title('Hubble Parameter', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Angular diameter distance
        ax = axes[0, 1]
        d_A_CG_Mpc = np.array(results['d_A_CG']) / Mpc
        d_A_LCDM_Mpc = np.array(results['d_A_LCDM']) / Mpc
        ax.plot(results['z'], d_A_CG_Mpc, 'r-', label='Curvion Genesis', linewidth=2)
        ax.plot(results['z'], d_A_LCDM_Mpc, 'b--', label='LCDM', linewidth=2)
        ax.set_xlabel('Redshift z', fontsize=11)
        ax.set_ylabel('d_A(z) (Mpc)', fontsize=11)
        ax.set_title('Angular Diameter Distance', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Growth rate
        ax = axes[1, 0]
        ax.plot(results['z'], results['f_CG'], 'r-o', label='Curvion Genesis', linewidth=2, markersize=5)
        ax.set_xlabel('Redshift z', fontsize=11)
        ax.set_ylabel('f(z)', fontsize=11)
        ax.set_title('Growth Rate', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Matter power spectrum
        ax = axes[1, 1]
        k_values = np.logspace(-2, 1, 50)  # 1/Mpc
        P_z0 = self.matter_power_spectrum(k_values, z=0)
        P_z1 = self.matter_power_spectrum(k_values, z=1)
        ax.loglog(k_values, P_z0, 'r-', label='CG (z=0)', linewidth=2)
        ax.loglog(k_values, P_z1, 'r--', label='CG (z=1)', linewidth=2)
        ax.set_xlabel('Wavenumber k (1/Mpc)', fontsize=11)
        ax.set_ylabel('P(k) (Mpc³)', fontsize=11)
        ax.set_title('Matter Power Spectrum', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, which='both')
        
        plt.tight_layout()
        
        if savefile:
            plt.savefig(savefile, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {savefile}")
        
        return fig, axes


def test_bao_predictions():
    """
    Test BAO predictions from Curvion Genesis.
    """
    print("=" * 70)
    print("BAO and Large Scale Structure Testing")
    print("=" * 70)
    
    tester = LSS_BAO_Tester()
    
    # Test BAO at different redshifts
    z_bao = [0.5, 1.0, 1.5]
    print("\nBAO Predictions:")
    print(f"{'z':<6} {'r_s (Mpc)':<15} {'d_A (Mpc)':<15} {'θ_BAO (arcmin)':<15}")
    print("-" * 51)
    
    for z in z_bao:
        bao_data = tester.bao_peak_scale(z)
        r_s_Mpc = bao_data['r_s'] / Mpc
        d_A_Mpc = bao_data['d_A'] / Mpc
        theta_arcmin = bao_data['theta_BAO_arcmin']
        print(f"{z:<6.1f} {r_s_Mpc:<15.2f} {d_A_Mpc:<15.2f} {theta_arcmin:<15.2f}")
    
    # Compare with LCDM
    z_comparison = np.linspace(0, 2, 10)
    tester.plot_comparison(z_comparison, savefile="lss_bao_comparison.png")
    
    print("\nPlot saved to lss_bao_comparison.png")


if __name__ == "__main__":
    test_bao_predictions()
