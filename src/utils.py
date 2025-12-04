"""
Utility functions for signal generation and evaluation.
"""

import numpy as np
from scipy.linalg import toeplitz
from typing import Tuple, List

def generate_ar1_source(ar_param: float, T: int, variance: float = 1.0) -> np.ndarray:
    """
    Generate AR(1) process: s[t] = a * s[t-1] + w[t]
    where w[t] ~ N(0, sigma_w^2) and sigma_w^2 is chosen to give unit variance.
    """
    sigma_w = np.sqrt(variance * (1 - ar_param**2))
    s = np.zeros(T)
    s[0] = np.random.randn() * np.sqrt(variance)
    
    for t in range(1, T):
        s[t] = ar_param * s[t-1] + sigma_w * np.random.randn()
    
    return s

def ar1_covariance_matrix(ar_param: float, T: int, variance: float = 1.0) -> np.ndarray:
    """
    Generate theoretical covariance matrix for AR(1) process.
    C[i,j] = variance * ar_param^|i-j|
    """
    r = variance * ar_param ** np.arange(T)
    return toeplitz(r)

def generate_gaussian_sources(ar_params: List[float], T: int) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Generate multiple Gaussian AR(1) sources.
    
    Returns:
    --------
    S : ndarray (M, T)
        Source signals
    C_s_list : list of ndarray
        Covariance matrices for each source
    """
    M = len(ar_params)
    S = np.zeros((M, T))
    C_s_list = []
    
    for m, ar_param in enumerate(ar_params):
        S[m, :] = generate_ar1_source(ar_param, T)
        C_s = ar1_covariance_matrix(ar_param, T)
        C_s_list.append(C_s)
    
    return S, C_s_list

def generate_ook_telegraph_source(alpha: float, T: int) -> np.ndarray:
    """
    Generate OOK telegraph process for VLC experiment.
    
    Parameters:
    -----------
    alpha : float
        Switching probability (0 < alpha < 1)
    T : int
        Length of signal
    
    Returns:
    --------
    s : ndarray (T,)
        OOK signal in {0, 2}
    """
    s = np.zeros(T)
    s[0] = np.random.choice([0, 2])
    
    for t in range(1, T):
        if np.random.rand() < alpha:
            # Switch state
            s[t] = (s[t-1] + 2) % 4  # 0 -> 2, 2 -> 0
        else:
            # Keep state
            s[t] = s[t-1]
    
    return s

def add_noise(X_clean: np.ndarray, noise_variances: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Add white Gaussian noise to mixtures.
    
    Parameters:
    -----------
    X_clean : ndarray (L, T)
        Clean mixtures
    noise_variances : ndarray (L,)
        Noise variance for each sensor
    
    Returns:
    --------
    X_noisy : ndarray (L, T)
        Noisy mixtures
    V : ndarray (L, T)
        Noise signals
    """
    L, T = X_clean.shape
    V = np.zeros((L, T))
    
    for ell in range(L):
        V[ell, :] = np.random.randn(T) * np.sqrt(noise_variances[ell])
    
    X_noisy = X_clean + V
    return X_noisy, V

def compute_mse(S_hat: np.ndarray, S_true: np.ndarray, 
                resolve_permutation: bool = True) -> Tuple[float, np.ndarray]:
    """
    Compute MSE between estimated and true sources.
    Handles sign ambiguity.
    
    Returns:
    --------
    mse : float
        Mean squared error
    mse_per_source : ndarray
        MSE for each source
    """
    M, T = S_true.shape
    
    if resolve_permutation:
        # For now, assume correct order, just resolve sign
        S_hat_corrected = S_hat.copy()
        for m in range(M):
            # Check sign based on correlation
            corr_pos = np.corrcoef(S_hat[m], S_true[m])[0, 1]
            corr_neg = np.corrcoef(-S_hat[m], S_true[m])[0, 1]
            if corr_neg > corr_pos:
                S_hat_corrected[m] = -S_hat[m]
    else:
        S_hat_corrected = S_hat
    
    errors = S_hat_corrected - S_true
    mse_per_source = np.mean(errors**2, axis=1)
    mse = np.mean(mse_per_source)
    
    return mse, mse_per_source

def compute_snr_db(signal_power: float, noise_variance: float) -> float:
    """Compute SNR in dB."""
    return 10 * np.log10(signal_power / noise_variance)

def compute_isr(S_hat: np.ndarray, S_true: np.ndarray) -> np.ndarray:
    """
    Compute Interference-to-Source Ratio for each source.
    ISR = E[interference^2] / E[signal^2]
    """
    M, T = S_true.shape
    isr = np.zeros(M)
    
    for m in range(M):
        signal_power = np.var(S_true[m])
        interference = S_hat[m] - S_true[m]
        interference_power = np.var(interference)
        isr[m] = interference_power / (signal_power + 1e-10)
    
    return isr

def compute_ber(bits_hat: np.ndarray, bits_true: np.ndarray) -> float:
    """Compute Bit Error Rate."""
    return np.mean(bits_hat != bits_true)

def db_to_linear(db: float) -> float:
    """Convert dB to linear scale."""
    return 10 ** (db / 10)

def linear_to_db(linear: float) -> float:
    """Convert linear scale to dB."""
    return 10 * np.log10(linear + 1e-10)

