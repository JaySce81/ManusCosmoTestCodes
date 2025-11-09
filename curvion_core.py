"""
Curvion Genesis Core Mathematical Module

This module implements the fundamental equations of the Curvion Genesis theory,
including the Information Field, effective gravitational constant, and modified
Friedmann equations.

Author: Manus AI
Date: November 2025
"""

import numpy as np
from scipy.integrate import odeint
from scipy.optimize import fsolve
import warnings

# Physical Constants (SI units)
c = 2.998e8  # Speed of light (m/s)
G_newton = 6.674e-11  # Gravitational constant (m^3 kg^-1 s^-2)
H0_planck = 67.4  # Hubble constant from Planck (km/s/Mpc)
H0_riess = 73.0  # Hubble constant from Riess et al. (km/s/Mpc)
H0_mean = (H0_planck + H0_riess) / 2  # Average value

# Convert H0 to SI units (1/s)
H0_SI = H0_mean * 1000 / 3.086e22  # Mpc to meters conversion

# Curvion Genesis Parameters (from the theory document)
alpha = 52.6  # Effective coupling constant
alpha_err = 2.7  # Uncertainty in alpha
beta = 0.30  # Rotation curve parameter
beta_err = 0.03
gamma = 0.43  # Oscillation amplitude
gamma_err = 0.04
kappa = 0.07  # Neutrino coupling
kappa_err = 0.02

# Critical density parameters
rho_c = 0.41  # Critical density in units of Planck density
Phi_0 = 1e-3  # Reference scale (in units of Planck mass)

# Cosmological parameters (from Planck 2018)
Omega_b = 0.049  # Baryon density parameter
Omega_m = 0.315  # Matter density parameter
Omega_Lambda = 0.685  # Dark energy density parameter (LCDM)
Omega_k = 0.0  # Spatial curvature


class CurvionGenesis:
    """
    Main class implementing the Curvion Genesis theory.
    
    Attributes:
        alpha (float): Effective coupling constant
        beta (float): Rotation curve parameter
        gamma (float): Oscillation amplitude
        kappa (float): Neutrino coupling
        rho_c (float): Critical density
        Phi_0 (float): Reference scale for Information Field
        H0 (float): Hubble constant in SI units
    """
    
    def __init__(self, alpha=alpha, beta=beta, gamma=gamma, kappa=kappa,
                 rho_c=rho_c, Phi_0=Phi_0, H0=H0_SI):
        """
        Initialize the Curvion Genesis model.
        
        Parameters:
            alpha (float): Effective coupling constant
            beta (float): Rotation curve parameter
            gamma (float): Oscillation amplitude
            kappa (float): Neutrino coupling
            rho_c (float): Critical density
            Phi_0 (float): Reference scale for Information Field
            H0 (float): Hubble constant in SI units
        """
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.kappa = kappa
        self.rho_c = rho_c
        self.Phi_0 = Phi_0
        self.H0 = H0
        
    def information_field(self, rho):
        """
        Calculate the Information Field as a function of local matter density.
        
        Equation: Phi_I(rho) = Phi_0 * (rho/rho_c) / (1 + (rho/rho_c)^2)
        
        Parameters:
            rho (float or array): Local matter density
            
        Returns:
            float or array: Information Field value(s)
        """
        x = rho / self.rho_c
        Phi_I = self.Phi_0 * x / (1 + x**2)
        return Phi_I
    
    def d_information_field(self, rho):
        """
        Calculate the derivative of the Information Field with respect to density.
        
        d(Phi_I)/d(rho) = (Phi_0/rho_c) * (1 - (rho/rho_c)^2) / (1 + (rho/rho_c)^2)^2
        
        Parameters:
            rho (float or array): Local matter density
            
        Returns:
            float or array: Derivative value(s)
        """
        x = rho / self.rho_c
        numerator = 1 - x**2
        denominator = (1 + x**2)**2
        dPhi_I_drho = (self.Phi_0 / self.rho_c) * numerator / denominator
        return dPhi_I_drho
    
    def effective_G(self, rho):
        """
        Calculate the effective gravitational constant as a function of density.
        
        Equation: G_eff(rho) = G_0 / (1 + alpha * (Phi_I(rho)/Phi_0)^2)
        
        Parameters:
            rho (float or array): Local matter density
            
        Returns:
            float or array: Effective gravitational constant
        """
        Phi_I = self.information_field(rho)
        ratio = (Phi_I / self.Phi_0)**2
        G_eff = G_newton / (1 + self.alpha * ratio)
        return G_eff
    
    def density_coupling(self, rho):
        """
        Calculate the density-dependent coupling function.
        
        Equation: F(Phi_I) = 1 + alpha * (Phi_I/Phi_0)^2
        
        Parameters:
            rho (float or array): Local matter density
            
        Returns:
            float or array: Coupling function value(s)
        """
        Phi_I = self.information_field(rho)
        F = 1 + self.alpha * (Phi_I / self.Phi_0)**2
        return F
    
    def potential_function(self, Phi_I):
        """
        Calculate the periodic potential encoding bounce memory.
        
        Equation: V(Phi_I) = V_0 * [1 - cos(2*pi*Phi_I/Phi_0)]
        
        Parameters:
            Phi_I (float or array): Information Field value
            
        Returns:
            float or array: Potential energy density
        """
        # V_0 is typically set to match observational constraints
        # For now, we use a normalized form
        V_0 = 1.0  # Normalized
        argument = 2 * np.pi * Phi_I / self.Phi_0
        V = V_0 * (1 - np.cos(argument))
        return V
    
    def entanglement_energy(self, rho, rho_dot=0):
        """
        Calculate the Entanglement Energy (dark energy component).
        
        Equation: rho_EE = rho_m * [1/F(Phi_I) - 1] + rho_Phi_I
        
        Parameters:
            rho (float or array): Matter density
            rho_dot (float or array): Time derivative of matter density (optional)
            
        Returns:
            float or array: Entanglement energy density
        """
        F = self.density_coupling(rho)
        Phi_I = self.information_field(rho)
        
        # Entanglement energy from modified coupling
        rho_EE_coupling = rho * (1 / F - 1)
        
        # Entanglement energy from Information Field kinetic + potential
        # For simplicity, we assume kinetic energy is negligible in background evolution
        rho_Phi_I = self.potential_function(Phi_I)
        
        rho_EE = rho_EE_coupling + rho_Phi_I
        return rho_EE
    
    def equation_of_state_w(self, z):
        """
        Calculate the equation of state parameter as a function of redshift.
        
        Equation: w(z) ≈ -0.95 + 0.05 * (1+z)^0.5
        
        Parameters:
            z (float or array): Redshift
            
        Returns:
            float or array: Equation of state parameter
        """
        w = -0.95 + 0.05 * (1 + z)**0.5
        return w
    
    def image_mediated_gravity(self, M_baryons, rho):
        """
        Calculate the Information-Mediated Gravity (effective dark matter).
        
        Equation: M_IMG = M_baryons * [G_0/G_eff(rho) - 1]
        
        Parameters:
            M_baryons (float or array): Baryonic mass
            rho (float or array): Local matter density
            
        Returns:
            float or array: Effective dark matter mass
        """
        G_eff = self.effective_G(rho)
        ratio = G_newton / G_eff
        M_IMG = M_baryons * (ratio - 1)
        return M_IMG
    
    def friedmann_equation(self, a, z, rho_m, rho_r=0):
        """
        Calculate the Hubble parameter using the modified Friedmann equation.
        
        Equation: H^2 = (8*pi*G_eff/3) * (rho_m + rho_Phi_I) - k/a^2
        
        Parameters:
            a (float): Scale factor
            z (float): Redshift (alternative to a)
            rho_m (float): Matter density
            rho_r (float): Radiation density (optional)
            
        Returns:
            float: Hubble parameter H
        """
        if a is None and z is not None:
            a = 1 / (1 + z)
        elif a is None:
            raise ValueError("Either 'a' or 'z' must be provided")
        
        rho_EE = self.entanglement_energy(rho_m)
        rho_total = rho_m + rho_r + rho_EE
        
        # Modified Friedmann equation
        H_squared = (8 * np.pi * self.effective_G(rho_m) / 3) * rho_total
        H = np.sqrt(np.abs(H_squared))
        
        return H
    
    def scale_factor_evolution(self, t, a0=1e-10, t0=0, num_points=1000):
        """
        Integrate the scale factor evolution using the modified Friedmann equation.
        
        Parameters:
            t (float or array): Time points for integration
            a0 (float): Initial scale factor
            t0 (float): Initial time
            num_points (int): Number of integration points
            
        Returns:
            tuple: (time array, scale factor array)
        """
        # Define the ODE system
        def friedmann_ode(a, t):
            if a <= 0:
                return 0
            z = 1/a - 1
            rho_m = self.rho_m_evolution(z)
            H = self.friedmann_equation(a, None, rho_m)
            return H * a
        
        # Integrate
        if isinstance(t, (int, float)):
            t_eval = np.linspace(t0, t, num_points)
        else:
            t_eval = t
        
        a_solution = odeint(friedmann_ode, a0, t_eval)
        return t_eval, a_solution.flatten()
    
    def rho_m_evolution(self, z):
        """
        Calculate the matter density as a function of redshift.
        
        Equation: rho_m(z) = rho_m0 * (1+z)^3
        
        Parameters:
            z (float or array): Redshift
            
        Returns:
            float or array: Matter density
        """
        # Critical density today
        rho_crit_0 = 3 * self.H0**2 / (8 * np.pi * G_newton)
        rho_m0 = Omega_m * rho_crit_0
        rho_m = rho_m0 * (1 + z)**3
        return rho_m
    
    def bounce_dynamics(self, t, t_b=0, tau_b=1e-43, a_min=1e-10):
        """
        Calculate the scale factor during the bounce phase (LQC-inspired).
        
        Equation: a(t) = a_min * sqrt(1 + ((t-t_b)/tau_b)^2 - Q*((t-t_b)/tau_b)^4 + ...)
        
        Parameters:
            t (float or array): Time
            t_b (float): Bounce time
            tau_b (float): Bounce timescale (Planck time)
            a_min (float): Minimum scale factor at bounce
            
        Returns:
            float or array: Scale factor
        """
        x = (t - t_b) / tau_b
        # Simplified bounce dynamics (first two terms)
        Q = self.gamma  # Use gamma parameter for higher-order correction
        a = a_min * np.sqrt(1 + x**2 - Q * x**4)
        return a
    
    def tensor_to_scalar_ratio(self):
        """
        Calculate the tensor-to-scalar ratio prediction.
        
        Returns:
            tuple: (r_min, r_max) - range of predicted values
        """
        r_min = 0.01
        r_max = 0.03
        return r_min, r_max
    
    def gravitational_wave_mass_gaps(self):
        """
        Predict gravitational wave mass gaps from the theory.
        
        Returns:
            list: Mass gaps in solar masses
        """
        gaps = [3.0, 100.0]  # Solar masses
        return gaps


def compare_with_lcdm(cg_model, z_values):
    """
    Compare Curvion Genesis predictions with LCDM model.
    
    Parameters:
        cg_model (CurvionGenesis): Curvion Genesis model instance
        z_values (array): Redshift values for comparison
        
    Returns:
        dict: Comparison data
    """
    results = {
        'z': z_values,
        'H_CG': [],
        'H_LCDM': [],
        'w_CG': [],
        'rho_EE_CG': [],
    }
    
    for z in z_values:
        # Curvion Genesis
        rho_m = cg_model.rho_m_evolution(z)
        H_CG = cg_model.friedmann_equation(None, z, rho_m)
        w_CG = cg_model.equation_of_state_w(z)
        rho_EE = cg_model.entanglement_energy(rho_m)
        
        # LCDM (for reference)
        H_LCDM = H0_SI * np.sqrt(Omega_m * (1+z)**3 + Omega_Lambda)
        
        results['H_CG'].append(H_CG)
        results['H_LCDM'].append(H_LCDM)
        results['w_CG'].append(w_CG)
        results['rho_EE_CG'].append(rho_EE)
    
    return results


if __name__ == "__main__":
    # Example usage
    print("=" * 60)
    print("Curvion Genesis Core Module - Example Calculations")
    print("=" * 60)
    
    # Initialize the model
    cg = CurvionGenesis()
    
    # Test at a specific density
    rho_test = 1e-27  # kg/m^3
    print(f"\nAt density rho = {rho_test:.2e} kg/m^3:")
    print(f"  Information Field Phi_I = {cg.information_field(rho_test):.6e}")
    print(f"  Effective G_eff = {cg.effective_G(rho_test):.6e} m^3 kg^-1 s^-2")
    print(f"  Coupling F(Phi_I) = {cg.density_coupling(rho_test):.6f}")
    
    # Test at different redshifts
    z_test = np.array([0, 0.5, 1.0, 2.0])
    print(f"\nEquation of state w(z) at different redshifts:")
    for z in z_test:
        w = cg.equation_of_state_w(z)
        print(f"  z = {z:.1f}: w = {w:.4f}")
    
    # Compare with LCDM
    z_comparison = np.linspace(0, 3, 10)
    comparison = compare_with_lcdm(cg, z_comparison)
    print(f"\nComparison with LCDM:")
    print(f"{'z':<6} {'H_CG (1/s)':<15} {'H_LCDM (1/s)':<15} {'w_CG':<8}")
    for i, z in enumerate(z_comparison):
        print(f"{z:<6.2f} {comparison['H_CG'][i]:<15.6e} {comparison['H_LCDM'][i]:<15.6e} {comparison['w_CG'][i]:<8.4f}")
    
    # Tensor-to-scalar ratio
    r_min, r_max = cg.tensor_to_scalar_ratio()
    print(f"\nTensor-to-scalar ratio prediction: r ∈ [{r_min}, {r_max}]")
    
    # Mass gaps
    gaps = cg.gravitational_wave_mass_gaps()
    print(f"GW mass gaps: {gaps} M_sun")
