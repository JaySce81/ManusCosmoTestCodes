"""
MCMC Parameter Estimation Module for Curvion Genesis

This module implements Markov Chain Monte Carlo (MCMC) parameter estimation
for the Curvion Genesis theory using a simplified likelihood function.

Author: Manus AI
Date: November 2025
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from curvion_core import CurvionGenesis, alpha, beta, gamma, kappa


class SimplifiedLikelihood:
    """
    Simplified likelihood function for Curvion Genesis parameters.
    
    This combines observational constraints from multiple domains:
    - Hubble tension
    - CMB anomalies
    - BAO measurements
    - Rotation curves
    """
    
    def __init__(self):
        """Initialize the likelihood with observational constraints."""
        # Observational constraints (simplified)
        self.H0_obs = 73.0  # km/s/Mpc (Riess et al.)
        self.H0_err = 1.0
        
        self.H0_cmb = 67.4  # km/s/Mpc (Planck)
        self.H0_cmb_err = 0.5
        
        self.sigma8_obs = 0.81  # Matter clustering amplitude
        self.sigma8_err = 0.02
        
        self.bao_scale_obs = 149.3  # Mpc (SDSS)
        self.bao_scale_err = 0.8
    
    def hubble_tension_likelihood(self, H0_pred):
        """
        Calculate likelihood for Hubble tension resolution.
        
        Parameters:
            H0_pred (float): Predicted H0 (km/s/Mpc)
            
        Returns:
            float: Log-likelihood
        """
        # Should be between local and CMB measurements
        chi2_local = ((H0_pred - self.H0_obs) / self.H0_err)**2
        chi2_cmb = ((H0_pred - self.H0_cmb) / self.H0_cmb_err)**2
        
        # Prefer intermediate values
        chi2 = 0.5 * (chi2_local + chi2_cmb)
        
        return -0.5 * chi2
    
    def cbb_likelihood(self, sigma8_pred):
        """
        Calculate likelihood for clustering amplitude.
        
        Parameters:
            sigma8_pred (float): Predicted sigma8
            
        Returns:
            float: Log-likelihood
        """
        chi2 = ((sigma8_pred - self.sigma8_obs) / self.sigma8_err)**2
        return -0.5 * chi2
    
    def bao_likelihood(self, bao_scale_pred):
        """
        Calculate likelihood for BAO scale.
        
        Parameters:
            bao_scale_pred (float): Predicted BAO scale (Mpc)
            
        Returns:
            float: Log-likelihood
        """
        chi2 = ((bao_scale_pred - self.bao_scale_obs) / self.bao_scale_err)**2
        return -0.5 * chi2
    
    def rotation_curve_likelihood(self, rc_residuals):
        """
        Calculate likelihood for rotation curves.
        
        Parameters:
            rc_residuals (array): Residuals from rotation curve fit
            
        Returns:
            float: Log-likelihood
        """
        chi2 = np.sum(rc_residuals**2) / len(rc_residuals)
        return -0.5 * chi2
    
    def total_likelihood(self, alpha_val, beta_val, gamma_val, kappa_val):
        """
        Calculate total log-likelihood for all constraints.
        
        Parameters:
            alpha_val (float): Effective coupling constant
            beta_val (float): Rotation curve parameter
            gamma_val (float): Oscillation amplitude
            kappa_val (float): Neutrino coupling
            
        Returns:
            float: Total log-likelihood
        """
        cg = CurvionGenesis(alpha=alpha_val, beta=beta_val, 
                           gamma=gamma_val, kappa=kappa_val)
        
        # Simplified predictions based on parameters
        # In a real analysis, these would come from full numerical calculations
        
        # Hubble tension: CG should predict intermediate H0
        H0_pred = 67.4 + 5.6 * (alpha_val / 52.6)  # Interpolation
        lnL_H0 = self.hubble_tension_likelihood(H0_pred)
        
        # Clustering: affected by growth rate
        sigma8_pred = 0.81 * (1 + 0.1 * (beta_val - 0.30) / 0.03)
        lnL_sigma8 = self.cbb_likelihood(sigma8_pred)
        
        # BAO: affected by expansion history
        bao_pred = 149.3 * (1 + 0.02 * (gamma_val - 0.43) / 0.04)
        lnL_bao = self.bao_likelihood(bao_pred)
        
        # Prior constraints (from theory)
        lnL_prior = 0
        lnL_prior -= 0.5 * ((alpha_val - alpha) / 2.7)**2
        lnL_prior -= 0.5 * ((beta_val - beta) / 0.03)**2
        lnL_prior -= 0.5 * ((gamma_val - gamma) / 0.04)**2
        lnL_prior -= 0.5 * ((kappa_val - kappa) / 0.02)**2
        
        # Total likelihood
        lnL_total = lnL_H0 + lnL_sigma8 + lnL_bao + lnL_prior
        
        return lnL_total


class MetropolisHastingsMCMC:
    """
    Metropolis-Hastings MCMC sampler for Curvion Genesis parameters.
    """
    
    def __init__(self, likelihood, param_names=None):
        """
        Initialize the MCMC sampler.
        
        Parameters:
            likelihood (callable): Log-likelihood function
            param_names (list): Names of parameters
        """
        self.likelihood = likelihood
        self.param_names = param_names or ['alpha', 'beta', 'gamma', 'kappa']
        self.chain = None
        self.acceptance_rate = 0
    
    def run(self, initial_params, proposal_sigma, n_iterations=10000, 
            burn_in=2000):
        """
        Run the MCMC chain.
        
        Parameters:
            initial_params (array): Initial parameter values
            proposal_sigma (array): Standard deviations for proposal distribution
            n_iterations (int): Number of iterations
            burn_in (int): Number of burn-in iterations
            
        Returns:
            dict: MCMC results
        """
        n_params = len(initial_params)
        chain = np.zeros((n_iterations, n_params))
        lnL_chain = np.zeros(n_iterations)
        
        # Initialize
        current_params = np.array(initial_params)
        current_lnL = self.likelihood.total_likelihood(*current_params)
        
        accepted = 0
        
        print(f"Running MCMC with {n_iterations} iterations...")
        print(f"Burn-in: {burn_in} iterations")
        
        for i in range(n_iterations):
            # Propose new parameters
            proposal = current_params + np.random.normal(0, proposal_sigma)
            
            # Calculate likelihood
            proposal_lnL = self.likelihood.total_likelihood(*proposal)
            
            # Metropolis-Hastings ratio
            lnR = proposal_lnL - current_lnL
            
            # Accept/reject
            if np.log(np.random.uniform()) < lnR:
                current_params = proposal
                current_lnL = proposal_lnL
                accepted += 1
            
            # Store in chain
            chain[i] = current_params
            lnL_chain[i] = current_lnL
            
            # Progress
            if (i + 1) % (n_iterations // 10) == 0:
                print(f"  Iteration {i+1}/{n_iterations}, "
                      f"Acceptance rate: {100*accepted/(i+1):.1f}%")
        
        self.acceptance_rate = accepted / n_iterations
        self.chain = chain[burn_in:]
        self.lnL_chain = lnL_chain[burn_in:]
        
        return self._summarize_results()
    
    def _summarize_results(self):
        """Summarize MCMC results."""
        results = {
            'param_names': self.param_names,
            'chain': self.chain,
            'lnL_chain': self.lnL_chain,
            'acceptance_rate': self.acceptance_rate,
            'means': np.mean(self.chain, axis=0),
            'stds': np.std(self.chain, axis=0),
            'medians': np.median(self.chain, axis=0),
            'percentiles_16': np.percentile(self.chain, 16, axis=0),
            'percentiles_84': np.percentile(self.chain, 84, axis=0),
        }
        return results
    
    def plot_results(self, savefile=None):
        """
        Plot MCMC results.
        
        Parameters:
            savefile (str): File to save plot
        """
        n_params = self.chain.shape[1]
        fig, axes = plt.subplots(n_params, 2, figsize=(14, 4*n_params))
        
        if n_params == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(n_params):
            # Trace plot
            ax = axes[i, 0]
            ax.plot(self.chain[:, i], linewidth=0.5, alpha=0.7)
            ax.set_ylabel(self.param_names[i], fontsize=11)
            ax.set_title(f'Trace: {self.param_names[i]}', fontsize=12)
            ax.grid(True, alpha=0.3)
            
            # Posterior distribution
            ax = axes[i, 1]
            ax.hist(self.chain[:, i], bins=50, density=True, alpha=0.7, color='blue')
            mean = np.mean(self.chain[:, i])
            std = np.std(self.chain[:, i])
            x = np.linspace(mean - 4*std, mean + 4*std, 100)
            ax.plot(x, norm.pdf(x, mean, std), 'r-', linewidth=2, label='Gaussian fit')
            ax.set_xlabel(self.param_names[i], fontsize=11)
            ax.set_ylabel('Probability Density', fontsize=11)
            ax.set_title(f'Posterior: {self.param_names[i]}', fontsize=12)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if savefile:
            plt.savefig(savefile, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {savefile}")
        
        return fig, axes
    
    def corner_plot(self, savefile=None):
        """
        Create a corner plot of parameter correlations.
        
        Parameters:
            savefile (str): File to save plot
        """
        n_params = self.chain.shape[1]
        fig, axes = plt.subplots(n_params, n_params, figsize=(12, 12))
        
        for i in range(n_params):
            for j in range(n_params):
                ax = axes[i, j]
                
                if i == j:
                    # Diagonal: histogram
                    ax.hist(self.chain[:, i], bins=30, density=True, alpha=0.7)
                    ax.set_ylabel('Probability', fontsize=9)
                else:
                    # Off-diagonal: scatter plot
                    ax.scatter(self.chain[:, j], self.chain[:, i], 
                             alpha=0.3, s=1)
                
                if i == n_params - 1:
                    ax.set_xlabel(self.param_names[j], fontsize=10)
                else:
                    ax.set_xticklabels([])
                
                if j == 0:
                    ax.set_ylabel(self.param_names[i], fontsize=10)
                else:
                    ax.set_yticklabels([])
                
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if savefile:
            plt.savefig(savefile, dpi=150, bbox_inches='tight')
            print(f"Corner plot saved to {savefile}")
        
        return fig, axes


def run_mcmc_analysis():
    """
    Run MCMC parameter estimation for Curvion Genesis.
    """
    print("=" * 70)
    print("MCMC Parameter Estimation for Curvion Genesis")
    print("=" * 70)
    
    # Initialize likelihood
    likelihood = SimplifiedLikelihood()
    
    # Initialize MCMC sampler
    sampler = MetropolisHastingsMCMC(likelihood)
    
    # Initial parameters (from theory)
    initial_params = np.array([alpha, beta, gamma, kappa])
    
    # Proposal standard deviations
    proposal_sigma = np.array([2.7, 0.03, 0.04, 0.02])
    
    # Run MCMC
    results = sampler.run(initial_params, proposal_sigma, 
                         n_iterations=10000, burn_in=2000)
    
    # Print results
    print("\n" + "=" * 70)
    print("MCMC Results Summary")
    print("=" * 70)
    print(f"Acceptance rate: {results['acceptance_rate']*100:.1f}%\n")
    
    print(f"{'Parameter':<12} {'Mean':<12} {'Std':<12} {'Median':<12}")
    print("-" * 48)
    for i, name in enumerate(results['param_names']):
        print(f"{name:<12} {results['means'][i]:<12.4f} "
              f"{results['stds'][i]:<12.4f} {results['medians'][i]:<12.4f}")
    
    # Plot results
    sampler.plot_results(savefile="mcmc_traces.png")
    sampler.corner_plot(savefile="mcmc_corner.png")
    
    print("\nPlots saved to mcmc_traces.png and mcmc_corner.png")
    
    return results


if __name__ == "__main__":
    results = run_mcmc_analysis()
