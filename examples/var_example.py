#!/usr/bin/env python3
"""
Example usage of the VAR (Vector Autoregression) library with long-run identification.

This script demonstrates:
1. Generating synthetic time series data
2. Estimating a VAR model
3. Applying long-run identification restrictions
4. Computing impulse response functions (IRF)
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, r'C:\Development\VAR-Toolbox\VAR-Toolbox')

from vartoolbox.var import VARmodel, VARoption

# Set random seed for reproducibility
np.random.seed(42)

def generate_synthetic_var_data(n_samples=500, n_vars=3):
    """
    Generate synthetic VAR(1) data for testing.
    
    Parameters:
    -----------
    n_samples : int
        Number of time periods to generate
    n_vars : int
        Number of variables in the system
        
    Returns:
    --------
    data : ndarray
        Generated time series data (n_samples x n_vars)
    true_coefficients : ndarray
        True VAR coefficients used for generation
    """
    # True VAR(1) coefficients (n_vars x n_vars)
    # Creating a stable system (eigenvalues < 1)
    true_coefficients = np.array([
        [0.5, 0.2, 0.1],
        [0.1, 0.5, 0.2],
        [0.2, 0.1, 0.5]
    ])
    
    # Structural shock covariance matrix (identity for simplicity)
    Sigma = np.eye(n_vars)
    
    # Initialize data array
    data = np.zeros((n_samples, n_vars))
    
    # Generate data
    for t in range(1, n_samples):
        # VAR(1) process: Y_t = A * Y_{t-1} + epsilon_t
        data[t] = true_coefficients @ data[t-1] + np.random.multivariate_normal(np.zeros(n_vars), Sigma)
    
    return data, true_coefficients

def main():
    print("=" * 60)
    print("VAR Model with Long-Run Identification - Example")
    print("=" * 60)
    
    # Step 1: Generate synthetic data
    print("\n1. Generating synthetic VAR(1) data...")
    n_samples = 500
    n_vars = 3
    data, true_coeffs = generate_synthetic_var_data(n_samples, n_vars)
    
    print(f"   - Generated {n_samples} observations")
    print(f"   - Number of variables: {n_vars}")
    print(f"   - Variable names: ['Y1', 'Y2', 'Y3']")
    print(f"   - Data shape: {data.shape}")
    print(f"\n   First 5 observations:\n{data[:5]}")
    
    # Step 2: Estimate VAR model
    print("\n2. Estimating VAR(1) model...")
    var_lags = 1
    
    # Create options structure
    VARopt = VARoption()
    VARopt.ident = 'long'  # Use long-run identification
    VARopt.nsteps = 15     # Number of steps for IRFs
    
    # Estimate VAR model (VARmodel computes everything internally when ident is set)
    VAR = VARmodel(data, var_lags, const=1, VARopt=VARopt)
    
    print(f"   - Estimated coefficients shape: {VAR['F'].shape}")
    print(f"   - Residual covariance matrix shape: {VAR['sigma'].shape}")
    print(f"\n   Estimated coefficients (first block):\n{VAR['F'][:, :n_vars]}")
    
    # Step 3: Apply long-run identification and compute IRFs
    print("\n3. Applying long-run identification restrictions...")
    print("   Restriction: Lower triangular long-run multiplier matrix")
    print("   (Blanchard-Quah type identification)")
    
    # The B matrix and IRFs are already computed in VARmodel when ident='long'
    B_matrix = VAR.get('B', None)
    irf_tensor = VAR.get('IR', None)
    
    if B_matrix is None or irf_tensor is None:
        raise ValueError("B matrix or IRFs not computed. Check identification scheme.")
    
    print(f"\n   Structural impact matrix (B) shape: {B_matrix.shape}")
    print(f"   Impulse response tensor shape: {irf_tensor.shape}")
    print(f"\n   Estimated B matrix:\n{B_matrix}")
    
    # Step 4: Visualize Impulse Response Functions
    print("\n4. Plotting Impulse Response Functions...")
    
    var_names = ['Y1', 'Y2', 'Y3']
    steps = irf_tensor.shape[0]
    horizon = np.arange(steps)
    
    fig, axes = plt.subplots(n_vars, n_vars, figsize=(12, 10))
    fig.suptitle('Impulse Response Functions', fontsize=14, fontweight='bold')
    
    for i in range(n_vars):  # Response variable
        for j in range(n_vars):  # Shock variable
            ax = axes[i, j]
            ax.plot(horizon, irf_tensor[:, i, j], 'b-', linewidth=2, label=f'IRF')
            ax.axhline(y=0, color='k', linestyle='--', linewidth=0.5)
            ax.set_title(f'Response of {var_names[i]} to shock in {var_names[j]}')
            ax.grid(True, alpha=0.3)
            ax.set_xlabel('Periods')
            ax.set_ylabel('Response')
            
            if i == 0:
                ax.set_title(f'Shock: {var_names[j]}', fontweight='bold')
            if j == 0:
                ax.set_ylabel(f'{var_names[i]}')
    
    plt.tight_layout()
    plt.savefig('impulse_responses.png', dpi=150, bbox_inches='tight')
    print("   - Saved plot to 'impulse_responses.png'")
    
    # Step 5: Print summary statistics
    print("\n5. Summary Statistics:")
    print("-" * 60)
    print(f"Model: VAR({var_lags})")
    print(f"Sample size: {n_samples}")
    print(f"Variables: {var_names}")
    print(f"\nLong-run identification results:")
    print(f"  - B matrix determinant: {np.linalg.det(B_matrix):.6f}")
    print(f"  - B matrix condition number: {np.linalg.cond(B_matrix):.6f}")
    
    # Verify identification restrictions
    F_sum = np.sum(VAR['Fp'], axis=2)
    long_run_effect = np.linalg.inv(np.eye(n_vars) - F_sum) @ B_matrix
    print(f"\n  - Long-run multiplier matrix (LR = (I-A)^(-1) * B):")
    print(long_run_effect)
    print(f"\n  - Lower triangular check (upper triangle should be ≈ 0):")
    print(f"    Upper triangle max absolute value: {np.max(np.abs(np.triu(long_run_effect, 1))):.6f}")
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()
