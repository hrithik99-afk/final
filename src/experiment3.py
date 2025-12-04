"""
Experiment 3: Blind Spatial Equalization in VLC MIMO
Reproduces Figure 7 from the paper - BER vs SNR for OOK sources.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import os
from ml_mmse_core import MLMMSESeparator
from utils import (generate_ook_telegraph_source, add_noise, compute_ber,
                   ar1_covariance_matrix, db_to_linear)

sns.set_style("whitegrid")

# Get the absolute path to the results directory
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


def experiment3_vlc_mimo():
    """
    VLC-MIMO system with OOK modulation.
    Compare QML-based LMMSE with oracle LMMSE and other methods.
    """
    print("=" * 60)
    print("EXPERIMENT 3: VLC-MIMO Blind Spatial Equalization")
    print("=" * 60)
    
    # Parameters
    M = 2  # Two LEDs (transmitters)
    L = 4  # Four photodiodes (receivers)
    T = 256  # FFT-compliant size
    
    # Telegraph process parameters (correspond to AR(1))
    alpha_1 = 0.25  # -> ar_param = -0.5
    alpha_2 = 0.75  # -> ar_param = 0.5
    alphas = [alpha_1, alpha_2]
    ar_params = [2*alpha - 1 for alpha in alphas]  # Convert to AR(1) params
    
    # Channel matrix from paper (Table in paper, equation (23))
    A_true = np.array([
        [1.820, 1.720],
        [1.720, 1.820],
        [1.628, 1.720],
        [1.720, 1.628]
    ]) * 1e-6
    
    # SNR range
    snr_db_range = np.arange(-10, 35, 5)
    n_trials = 10000  # Large number for BER estimation
    
    print(f"\nParameters:")
    print(f"  Sources: {M} (OOK), Sensors: {L}, Samples: {T}")
    print(f"  Telegraph alphas: {alphas}")
    print(f"  Equivalent AR params: {ar_params}")
    print(f"  SNR range: {snr_db_range[0]} to {snr_db_range[-1]} dB")
    print(f"  Trials: {n_trials}")
    
    # Storage for BER results
    ber_qml_lmmse = {m: [] for m in range(M)}
    ber_oracle_lmmse = {m: [] for m in range(M)}
    
    # Generate covariance matrices (using AR(1) approximation for telegraph process)
    C_s_list = [ar1_covariance_matrix(ar_param, T, variance=1.0) 
                for ar_param in ar_params]
    
    for snr_db in snr_db_range:
        print(f"\nProcessing SNR = {snr_db} dB...")
        
        # Compute noise variance for this SNR
        # SNR = E[signal^2] / E[noise^2]
        # Signal power after mixing (approximate)
        signal_power = np.mean(np.sum(A_true**2, axis=1))  # Average across sensors
        noise_variance = signal_power / db_to_linear(snr_db)
        lambda_true = np.ones(L) * noise_variance
        
        bits_errors_qml = {m: 0 for m in range(M)}
        bits_errors_oracle = {m: 0 for m in range(M)}
        total_bits = {m: 0 for m in range(M)}
        
        for trial in tqdm(range(n_trials), desc=f"SNR={snr_db}dB"):
            # Generate OOK sources (telegraph process)
            S = np.zeros((M, T))
            for m in range(M):
                S[m, :] = generate_ook_telegraph_source(alphas[m], T)
            
            # Remove mean (as mentioned in paper)
            S_centered = S - np.mean(S, axis=1, keepdims=True)
            
            # Generate mixtures
            X_clean = A_true @ S_centered
            X, V = add_noise(X_clean, lambda_true)
            
            # QML-based LMMSE estimation
            separator = MLMMSESeparator(C_s_list, M, L, T)
            try:
                A_hat, lambda_hat = separator.fit(X, verbose=False, max_iter=20)
                S_hat_qml = separator.separate(X)
            except:
                # If estimation fails, use very poor estimate
                S_hat_qml = np.zeros_like(S_centered)
            
            # Oracle LMMSE (using true A and lambda)
            separator_oracle = MLMMSESeparator(C_s_list, M, L, T)
            separator_oracle.A_hat = A_true
            separator_oracle.lambda_hat = lambda_true
            S_hat_oracle = separator_oracle.separate(X)
            
            # Decision: threshold at 0 (since mean was removed)
            for m in range(M):
                # QML-based decisions
                bits_hat_qml = (S_hat_qml[m, :] > 0).astype(int)
                bits_true = (S_centered[m, :] > 0).astype(int)
                bits_errors_qml[m] += np.sum(bits_hat_qml != bits_true)
                
                # Oracle decisions
                bits_hat_oracle = (S_hat_oracle[m, :] > 0).astype(int)
                bits_errors_oracle[m] += np.sum(bits_hat_oracle != bits_true)
                
                total_bits[m] += T
        
        # Compute BER for each source
        for m in range(M):
            ber_qml = bits_errors_qml[m] / total_bits[m] if total_bits[m] > 0 else 0.5
            ber_oracle = bits_errors_oracle[m] / total_bits[m] if total_bits[m] > 0 else 0.5
            
            # Avoid log(0)
            ber_qml = max(ber_qml, 1e-6)
            ber_oracle = max(ber_oracle, 1e-6)
            
            ber_qml_lmmse[m].append(ber_qml)
            ber_oracle_lmmse[m].append(ber_oracle)
        
        print(f"  Source 1 BER: QML={ber_qml_lmmse[0][-1]:.6f}, Oracle={ber_oracle_lmmse[0][-1]:.6f}")
        print(f"  Source 2 BER: QML={ber_qml_lmmse[1][-1]:.6f}, Oracle={ber_oracle_lmmse[1][-1]:.6f}")
    
    # Plot Figure 7
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for m in range(M):
        ax = axes[m]
        
        # Plot BER curves
        ax.semilogy(snr_db_range, ber_qml_lmmse[m], 'o-', linewidth=2, 
                   markersize=8, label='QML-based LMMSE', color='blue')
        ax.semilogy(snr_db_range, ber_oracle_lmmse[m], 's--', linewidth=2,
                   markersize=6, label='Oracle LMMSE', color='red', alpha=0.7)
        
        ax.set_xlabel('SNR [dB]', fontsize=12)
        ax.set_ylabel('Bit Error Rate (BER)', fontsize=12)
        ax.set_title(f'Source {m+1} (α={alphas[m]})', fontsize=14)
        ax.grid(True, alpha=0.3, which='both')
        ax.legend(fontsize=10)
        ax.set_ylim([1e-6, 1])
    
    plt.tight_layout()
    output_path = os.path.join(RESULTS_DIR, 'experiment3_figure7.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved: {output_path}")
    plt.show()
    
    # Summary table
    print("\n" + "="*70)
    print("BER SUMMARY at SNR = 20 dB")
    print("="*70)
    idx_20db = np.where(snr_db_range == 20)[0]
    if len(idx_20db) > 0:
        idx = idx_20db[0]
        print(f"{'Source':<10} {'QML-LMMSE BER':<25} {'Oracle LMMSE BER':<25}")
        print("-"*70)
        for m in range(M):
            print(f"Source {m+1:<3} {ber_qml_lmmse[m][idx]:>20.6e} {ber_oracle_lmmse[m][idx]:>25.6e}")
    print("="*70)


if __name__ == "__main__":
    experiment3_vlc_mimo()
    
    print("\n" + "="*60)
    print("EXPERIMENT 3 COMPLETED")
    print("="*60)

