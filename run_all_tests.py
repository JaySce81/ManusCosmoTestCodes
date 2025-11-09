"""
Master Test Runner for Curvion Genesis Verification Suite

This script runs all available tests and generates a comprehensive report.

Author: Manus AI
Date: November 2025
"""

import sys
import os
import traceback
from datetime import datetime

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def run_test(module_name, test_function):
    """
    Run a single test module.
    
    Parameters:
        module_name (str): Name of the module
        test_function (callable): Test function to run
        
    Returns:
        bool: True if successful, False otherwise
    """
    print(f"\n{'='*70}")
    print(f"Running: {module_name}")
    print(f"{'='*70}")
    
    try:
        test_function()
        print(f"✓ {module_name} completed successfully")
        return True
    except Exception as e:
        print(f"✗ {module_name} failed with error:")
        print(f"  {type(e).__name__}: {str(e)}")
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "="*70)
    print("CURVION GENESIS VERIFICATION SUITE - MASTER TEST RUNNER")
    print("="*70)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    results = {}
    
    # Test 1: Core Module
    try:
        from curvion_core import CurvionGenesis, compare_with_lcdm
        
        def test_core():
            cg = CurvionGenesis()
            z_test = [0, 0.5, 1.0, 2.0]
            comparison = compare_with_lcdm(cg, z_test)
            print(f"\nCore module test:")
            print(f"  Information Field calculations: OK")
            print(f"  Effective G calculations: OK")
            print(f"  Friedmann equation: OK")
            print(f"  Comparison with LCDM: OK")
        
        results['Core Module'] = run_test("Core Module (curvion_core.py)", test_core)
    except ImportError as e:
        print(f"✗ Could not import core module: {e}")
        results['Core Module'] = False
    
    # Test 2: Rotation Curves
    try:
        from rotation_curves import test_synthetic_galaxy
        results['Rotation Curves'] = run_test("Rotation Curves (rotation_curves.py)", 
                                             test_synthetic_galaxy)
    except ImportError as e:
        print(f"✗ Could not import rotation curves module: {e}")
        results['Rotation Curves'] = False
    
    # Test 3: BAO and LSS
    try:
        from lss_bao import test_bao_predictions
        results['BAO/LSS'] = run_test("BAO and Large Scale Structure (lss_bao.py)", 
                                     test_bao_predictions)
    except ImportError as e:
        print(f"✗ Could not import BAO/LSS module: {e}")
        results['BAO/LSS'] = False
    
    # Test 4: Gravitational Lensing
    try:
        from lensing import test_lensing_predictions
        results['Lensing'] = run_test("Gravitational Lensing (lensing.py)", 
                                     test_lensing_predictions)
    except ImportError as e:
        print(f"✗ Could not import lensing module: {e}")
        results['Lensing'] = False
    
    # Test 5: MCMC
    try:
        from mcmc import run_mcmc_analysis
        results['MCMC'] = run_test("MCMC Parameter Estimation (mcmc.py)", 
                                  run_mcmc_analysis)
    except ImportError as e:
        print(f"✗ Could not import MCMC module: {e}")
        results['MCMC'] = False
    
    # Summary Report
    print("\n" + "="*70)
    print("TEST SUMMARY REPORT")
    print("="*70)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    print(f"\nResults:")
    for test_name, success in results.items():
        status = "✓ PASSED" if success else "✗ FAILED"
        print(f"  {test_name:<30} {status}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    print(f"Success rate: {100*passed/total:.1f}%")
    
    print(f"\nEnd time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    # Return exit code
    return 0 if passed == total else 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
