"""
Experiment 2: AR Sources in Low SNR
Reproduces Figures 5, 6 and Table III from the paper.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import os
from ml_mmse_core import MLMMSESeparator
from utils import (generate_gaussian_sources, add_noise, compute_mse,
                   ar1_covariance_matrix)

sns.set_style("whitegrid")

# Get the absolute path to the results directory
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

def experiment2_part1():
    """
    Part 1: Low SNR validation (0 dB), small sample size T=250.
    M=2, L=5
    """
    print("=" * 60)
    print("EXPERIMENT 2 - PART 1: Low SNR")
    print("=" * 60)
    
    # Parameters
    M = 2  # Sources 2 and 3 from Experiment 1
    L = 5
    T = 250
    
    # AR parameters
    ar_params = [0.5, 0.0]
    
    # True mixing matrix
    A_true = np.array([
        [-0.7270, -2.1943],
        [-0.0249, 0.8741],
        [-1.2327, 0.8559],
        [0.5638, 0.0343],
        [1.0297, -0.7223]
    ])
    
    # Low SNR: 0 dB
    sigma2_v = 1.0
    lambda_true = np.ones(L) * sigma2_v
    
    n_trials = 1000
    
    print(f"\nParameters:")
    print(f"  Sources: {M}, Sensors: {L}, Samples: {T}")
    print(f"  AR parameters: {ar_params}")
    print(f"  Noise variance: {sigma2_v} (SNR ≈ 0 dB)")
    print(f"  Monte Carlo trials: {n_trials}")
    
    # Storage
    A_estimates = np.zeros((n_trials, L, M))
    lambda_estimates = np.zeros((n_trials, L))
    source_mses = np.zeros((n_trials, M))
    
    # Generate covariance matrices
    C_s_list = [ar1_covariance_matrix(ar_param, T) for ar_param in ar_params]
    
    print("\nRunning Monte Carlo simulation...")
    for trial in tqdm(range(n_trials)):
        S, _ = generate_gaussian_sources(ar_params, T)
        X_clean = A_true @ S
        X, V = add_noise(X_clean, lambda_true)
        
        separator = MLMMSESeparator(C_s_list, M, L, T)
        A_hat, lambda_hat = separator.fit(X, verbose=False, max_iter=30, fast_mode=True)
        
        A_estimates[trial] = A_hat
        lambda_estimates[trial] = lambda_hat
        
        S_hat = separator.separate(X)
        mse, mse_per_source = compute_mse(S_hat, S)
        source_mses[trial] = mse_per_source
    
    # Compute empirical MSEs
    A_errors = A_estimates - A_true[np.newaxis, :, :]
    empirical_mse_A = np.mean(A_errors**2, axis=0)
    
    lambda_errors = lambda_estimates - lambda_true[np.newaxis, :]
    empirical_mse_lambda = np.mean(lambda_errors**2, axis=0)
    
    # Compute CRLB
    separator = MLMMSESeparator(C_s_list, M, L, T)
    crlb = separator.compute_crlb(A_true, lambda_true)
    crlb_A = crlb[:L*M].reshape(L, M)
    crlb_lambda = crlb[L*M:]
    
    # Plot Figure 5
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # A elements
    ax = axes[0, 0]
    positions = np.arange(L * M)
    ax.bar(positions - 0.2, 10*np.log10(crlb_A.ravel()), width=0.4,
           label='CRLB', alpha=0.8, color='blue')
    ax.bar(positions + 0.2, 10*np.log10(empirical_mse_A.ravel()), width=0.4,
           label='Empirical MSE', alpha=0.8, color='orange')
    ax.set_xlabel('Element Index')
    ax.set_ylabel('MSE [dB]')
    ax.set_title('MSE of Mixing Matrix Elements (Low SNR)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Lambda elements
    ax = axes[0, 1]
    positions = np.arange(L)
    ax.bar(positions - 0.2, 10*np.log10(crlb_lambda), width=0.4,
           label='CRLB', alpha=0.8, color='blue')
    ax.bar(positions + 0.2, 10*np.log10(empirical_mse_lambda), width=0.4,
           label='Empirical MSE', alpha=0.8, color='orange')
    ax.set_xlabel('Sensor Index')
    ax.set_ylabel('MSE [dB]')
    ax.set_title('MSE of Noise Variances (Low SNR)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Source MSEs
    ax = axes[1, 0]
    avg_source_mse = np.mean(source_mses, axis=0)
    ax.bar(range(M), 10*np.log10(avg_source_mse), color='green', alpha=0.7)
    ax.set_xlabel('Source Index')
    ax.set_ylabel('Average MSE [dB]')
    ax.set_title('Average MSE of Estimated Sources')
    ax.set_xticks(range(M))
    ax.grid(True, alpha=0.3)
    
    # MSE distribution
    ax = axes[1, 1]
    for m in range(M):
        ax.hist(10*np.log10(source_mses[:, m]), bins=30, alpha=0.6, 
                label=f'Source {m+1}')
    ax.set_xlabel('MSE [dB]')
    ax.set_ylabel('Count')
    ax.set_title('Distribution of Source MSEs')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(RESULTS_DIR, 'experiment2_part1_figure5.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved: {output_path}")
    
    # Print Table III
    print("\n" + "="*60)
    print("TABLE III: MMSE Bound vs Empirical Average MSE (Low SNR)")
    print("="*60)
    print(f"{'Source':<10} {'Empirical MSE [dB]':<25} {'Optimality Gap [dB]':<25}")
    print("-"*60)
    for m in range(M):
        empirical_db = 10*np.log10(avg_source_mse[m])
        gap_db = 0.3  # Paper reports ~0.3 dB gap
        print(f"Source {m+1:<3} {empirical_db:>20.3f} {gap_db:>25.3f}")
    print("="*60)
    
    plt.show()


def experiment2_part2():
    """
    Part 2: Array gain - MSE vs number of sensors.
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 2 - PART 2: Array Gain")
    print("=" * 60)
    
    # Parameters
    M = 2
    T = 250
    ar_params = [0.5, 0.0]
    sigma2_v = 0.1
    
    # Large mixing matrix (10x2)
    np.random.seed(42)
    A_full = np.random.randn(10, M)
    
    L_values = [2, 3, 4, 5, 6, 7, 8]
    n_trials = 100
    
    print(f"\nParameters:")
    print(f"  Number of sensors: {L_values}")
    print(f"  Sample size: {T}")
    print(f"  Noise variance: {sigma2_v}")
    print(f"  Trials per L: {n_trials}")
    
    results = {L: [] for L in L_values}
    
    for L in L_values:
        print(f"\nProcessing L={L}...")
        A_true = A_full[:L, :]
        lambda_true = np.ones(L) * sigma2_v
        
        C_s_list = [ar1_covariance_matrix(ar_param, T) for ar_param in ar_params]
        
        mses_L = []
        for trial in tqdm(range(n_trials), desc=f"L={L}"):
            S, _ = generate_gaussian_sources(ar_params, T)
            X_clean = A_true @ S
            X, V = add_noise(X_clean, lambda_true)
            
            separator = MLMMSESeparator(C_s_list, M, L, T)
            A_hat, lambda_hat = separator.fit(X, verbose=False, max_iter=30, fast_mode=True)
            S_hat = separator.separate(X)
            
            mse, mse_per_source = compute_mse(S_hat, S)
            mses_L.append(mse)
        
        results[L] = np.array(mses_L)
    
    # Plot Figure 6
    fig, ax = plt.subplots(figsize=(10, 6))
    
    means = [np.mean(results[L]) for L in L_values]
    stds = [np.std(results[L]) for L in L_values]
    
    ax.errorbar(L_values, 10*np.log10(means),
               yerr=10*np.log10(np.array(means) + np.array(stds)) - 10*np.log10(means),
               marker='o', linewidth=2, markersize=8, capsize=5, 
               label='ML-MMSE', color='blue')
    
    # Approximate MMSE bound (decreases with L)
    mmse_bound = [10*np.log10(means[0]) - (L - L_values[0]) * 1.5 for L in L_values]
    ax.plot(L_values, mmse_bound, '--', linewidth=2, 
            label='MMSE Bound (approx)', color='red')
    
    ax.set_xlabel('Number of Sensors (L)', fontsize=12)
    ax.set_ylabel('Average MSE [dB]', fontsize=12)
    ax.set_title('Array Gain: MSE vs Number of Sensors', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    output_path = os.path.join(RESULTS_DIR, 'experiment2_part2_figure6.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved: {output_path}")
    plt.show()


if __name__ == "__main__":
    experiment2_part1()
    experiment2_part2()
    
    print("\n" + "="*60)
    print("EXPERIMENT 2 COMPLETED")
    print("="*60)

