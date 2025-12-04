"""
ML-based MMSE Separation and Estimation of Stationary Gaussian Sources
Implementation based on the paper by Weiss & Yeredor (2019)
"""

import numpy as np
from scipy.linalg import toeplitz, block_diag
from typing import Tuple, List, Optional
import warnings

class MLMMSESeparator:
    """
    Maximum Likelihood-based Minimum Mean Square Error separator for
    stationary Gaussian sources from noisy mixtures.
    """
    
    def __init__(self, source_covariances: List[np.ndarray], 
                 n_sources: int, n_sensors: int, sample_size: int):
        """
        Initialize the ML-MMSE separator.
        
        Parameters:
        -----------
        source_covariances : list of ndarray
            List of source covariance matrices C_s^(m), each of shape (T, T)
        n_sources : int
            Number of sources (M)
        n_sensors : int
            Number of sensors (L)
        sample_size : int
            Sample size (T)
        """
        self.M = n_sources
        self.L = n_sensors
        self.T = sample_size
        self.C_s_list = source_covariances
        
        # Compute source spectra (diagonal matrices in frequency domain)
        self.P_s = self._compute_spectra()
        
        # Initialize parameters
        self.A_hat = None
        self.lambda_hat = None
        
    def _compute_spectra(self) -> List[np.ndarray]:
        """Compute power spectral densities of sources via DFT."""
        P_s = []
        for C_s in self.C_s_list:
            # Get first row of Toeplitz covariance matrix
            r = C_s[0, :]
            # Compute DFT of autocorrelation
            spectrum = np.fft.fft(r)
            # Keep only non-negative frequencies
            P_s.append(np.real(spectrum[:self.T//2 + 1]))
        return P_s
    
    def _compute_Ck(self, A: np.ndarray, lambda_vec: np.ndarray, k: int) -> np.ndarray:
        """
        Compute C_k = A * P_s^k * A^T + Lambda
        
        Parameters:
        -----------
        A : ndarray (L, M)
            Mixing matrix
        lambda_vec : ndarray (L,)
            Noise variances
        k : int
            Frequency bin index
        
        Returns:
        --------
        C_k : ndarray (L, L)
            Covariance matrix at frequency k
        """
        Lambda = np.diag(lambda_vec)
        P_s_k = np.diag([self.P_s[m][k] for m in range(self.M)])
        C_k = A @ P_s_k @ A.T + Lambda
        return C_k
    
    def _compute_Ck_inv(self, A: np.ndarray, lambda_vec: np.ndarray, k: int) -> np.ndarray:
        """Compute C_k^{-1} using Woodbury matrix identity for efficiency."""
        Lambda = np.diag(lambda_vec)
        Lambda_inv = np.diag(1.0 / lambda_vec)
        P_s_k = np.diag([self.P_s[m][k] for m in range(self.M)])
        P_s_k_inv = np.diag([1.0 / self.P_s[m][k] if self.P_s[m][k] > 1e-10 else 0 
                             for m in range(self.M)])
        
        # Woodbury: C_k^{-1} = Lambda^{-1} - Lambda^{-1} * A * (P_s_k^{-1} + A^T * Lambda^{-1} * A)^{-1} * A^T * Lambda^{-1}
        inner = P_s_k_inv + A.T @ Lambda_inv @ A
        try:
            inner_inv = np.linalg.inv(inner)
            C_k_inv = Lambda_inv - Lambda_inv @ A @ inner_inv @ A.T @ Lambda_inv
        except:
            # Fallback to direct inversion
            C_k = self._compute_Ck(A, lambda_vec, k)
            C_k_inv = np.linalg.inv(C_k + 1e-8 * np.eye(self.L))
        
        return C_k_inv
    
    def _compute_score_A(self, X_fft: np.ndarray, A: np.ndarray, 
                         lambda_vec: np.ndarray) -> np.ndarray:
        """
        Compute gradient of log-likelihood w.r.t. A.
        Following equation (18) in the paper.
        """
        grad_A = np.zeros_like(A)
        
        for k in range(1, self.T//2 + 1):
            # alpha_k weights
            if k == 1 or k == self.T//2 + 1:
                alpha_k = 0.5
            else:
                alpha_k = 1.0
            
            # Get frequency component
            x_k = X_fft[:, k-1]
            chi_k = np.outer(x_k, x_k.conj())
            
            # Compute C_k^{-1}
            C_k_inv = self._compute_Ck_inv(A, lambda_vec, k)
            
            # For each element of A
            for i in range(self.L):
                for j in range(self.M):
                    P_s_j_k = self.P_s[j][k]
                    
                    sum_term = 0.0
                    for ell in range(self.L):
                        xi_k_ell = C_k_inv[:, ell]
                        xi_k_i = C_k_inv[:, i]
                        
                        term1 = xi_k_ell.conj() @ np.real(chi_k) @ xi_k_i
                        term2 = C_k_inv[i, ell]
                        
                        sum_term += A[ell, j] * (term1 - term2)
                    
                    grad_A[i, j] += 2 * alpha_k * P_s_j_k * sum_term
        
        return np.real(grad_A)
    
    def _compute_score_lambda(self, X_fft: np.ndarray, A: np.ndarray,
                              lambda_vec: np.ndarray) -> np.ndarray:
        """
        Compute gradient of log-likelihood w.r.t. lambda (noise variances).
        Following equation (20) in the paper.
        """
        grad_lambda = np.zeros(self.L)
        
        for k in range(1, self.T//2 + 1):
            if k == 1 or k == self.T//2 + 1:
                alpha_k = 0.5
            else:
                alpha_k = 1.0
            
            x_k = X_fft[:, k-1]
            chi_k = np.outer(x_k, x_k.conj())
            C_k_inv = self._compute_Ck_inv(A, lambda_vec, k)
            
            for ell in range(self.L):
                xi_k_ell = C_k_inv[:, ell]
                term1 = xi_k_ell.conj() @ chi_k @ xi_k_ell
                term2 = C_k_inv[ell, ell]
                grad_lambda[ell] += alpha_k * (term1 - term2)
        
        return np.real(grad_lambda)
    
    def _compute_fisher_information(self, A: np.ndarray, 
                                    lambda_vec: np.ndarray) -> np.ndarray:
        """
        Compute Fisher Information Matrix following equations (22)-(24).
        """
        n_params = self.L * self.M + self.L
        I_matrix = np.zeros((n_params, n_params))
        
        for k in range(1, self.T//2 + 1):
            if k == 1 or k == self.T//2 + 1:
                alpha_k = 0.5
            else:
                alpha_k = 1.0
            
            C_k_inv = self._compute_Ck_inv(A, lambda_vec, k)
            P_s_k = np.diag([self.P_s[m][k] for m in range(self.M)])
            
            # Compute derivatives
            # dC_k/dA_ij = E_ij * P_s_k * A^T + A * P_s_k * E_ji
            # dC_k/dsigma^2_v_ell = E_ell,ell
            
            idx = 0
            # Fisher info for A parameters
            for i1 in range(self.L):
                for j1 in range(self.M):
                    dC_A1 = np.zeros((self.L, self.L))
                    dC_A1[i1, :] = P_s_k[j1, j1] * A[:, j1]
                    dC_A1[:, i1] += P_s_k[j1, j1] * A[:, j1]
                    
                    idx2 = 0
                    for i2 in range(self.L):
                        for j2 in range(self.M):
                            dC_A2 = np.zeros((self.L, self.L))
                            dC_A2[i2, :] = P_s_k[j2, j2] * A[:, j2]
                            dC_A2[:, i2] += P_s_k[j2, j2] * A[:, j2]
                            
                            I_matrix[idx, idx2] += alpha_k * np.trace(C_k_inv @ dC_A1 @ C_k_inv @ dC_A2)
                            idx2 += 1
                    
                    # Cross terms with lambda
                    for ell in range(self.L):
                        dC_lambda = np.zeros((self.L, self.L))
                        dC_lambda[ell, ell] = 1.0
                        I_matrix[idx, self.L*self.M + ell] += alpha_k * np.trace(C_k_inv @ dC_A1 @ C_k_inv @ dC_lambda)
                    
                    idx += 1
            
            # Fisher info for lambda parameters
            for ell1 in range(self.L):
                for ell2 in range(self.L):
                    I_matrix[self.L*self.M + ell1, self.L*self.M + ell2] += alpha_k * (C_k_inv[ell1, ell2])**2
        
        # Make symmetric
        I_matrix = (I_matrix + I_matrix.T) / 2
        return I_matrix
    
    def fisher_scoring_step(self, X_fft: np.ndarray, A: np.ndarray,
                           lambda_vec: np.ndarray, use_gradient_descent: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform one Fisher Scoring Algorithm iteration (equation 27).
        """
        # Compute score (gradient)
        grad_A = self._compute_score_A(X_fft, A, lambda_vec)
        grad_lambda = self._compute_score_lambda(X_fft, A, lambda_vec)
        score = np.concatenate([grad_A.ravel(), grad_lambda])
        
        if use_gradient_descent:
            # Simple gradient ascent (much faster, no FIM computation)
            learning_rate = 0.01
            delta_A = learning_rate * grad_A
            delta_lambda = learning_rate * grad_lambda
        else:
            # Compute Fisher Information Matrix (slow but accurate)
            FIM = self._compute_fisher_information(A, lambda_vec)
            
            # Add regularization for numerical stability
            FIM += 1e-6 * np.eye(FIM.shape[0])
            
            # Fisher scoring update: theta_new = theta_old + FIM^{-1} * score
            try:
                delta = np.linalg.solve(FIM, score)
            except:
                warnings.warn("Fisher information matrix is singular, using pseudo-inverse")
                delta = np.linalg.lstsq(FIM, score, rcond=None)[0]
            
            # Update parameters
            delta_A = delta[:self.L*self.M].reshape(self.L, self.M)
            delta_lambda = delta[self.L*self.M:]
        
        A_new = A + delta_A
        lambda_new = lambda_vec + delta_lambda
        lambda_new = np.maximum(lambda_new, 1e-8)  # Ensure positive
        
        return A_new, lambda_new
    
    def fit(self, X: np.ndarray, max_iter: int = 15, tol: float = 1e-5,
            verbose: bool = True, fast_mode: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estimate mixing matrix A and noise variances lambda using Fisher Scoring Algorithm.
        
        Parameters:
        -----------
        X : ndarray (L, T)
            Observed mixtures
        max_iter : int
            Maximum number of iterations (default: 15, reduced from 50)
        tol : float
            Convergence tolerance
        verbose : bool
            Print progress
        fast_mode : bool
            If True, use gradient descent instead of full Fisher scoring (10x faster)
        
        Returns:
        --------
        A_hat : ndarray (L, M)
            Estimated mixing matrix
        lambda_hat : ndarray (L,)
            Estimated noise variances
        """
        # Compute DFT of observations
        X_fft = np.fft.fft(X, axis=1)[:, :self.T//2 + 1]
        
        # Initialize parameters
        # A0 = [I_M; 0]^T
        A = np.vstack([np.eye(self.M), np.zeros((self.L - self.M, self.M))])
        
        # lambda0 = smallest eigenvalue of (1/T) * X * X^T
        C_x = (X @ X.T) / self.T
        eigvals = np.linalg.eigvalsh(C_x)
        lambda_vec = np.ones(self.L) * np.maximum(eigvals[0], 1e-6)
        
        if verbose:
            print("Starting Fisher Scoring Algorithm...")
            print(f"Initial noise variance: {lambda_vec[0]:.6f}")
        
        for iteration in range(max_iter):
            A_old = A.copy()
            lambda_old = lambda_vec.copy()
            
            # Fisher scoring step
            A, lambda_vec = self.fisher_scoring_step(X_fft, A, lambda_vec, 
                                                     use_gradient_descent=fast_mode)
            
            # Check convergence
            delta_A = np.linalg.norm(A - A_old, 'fro') / (np.linalg.norm(A_old, 'fro') + 1e-10)
            delta_lambda = np.linalg.norm(lambda_vec - lambda_old) / (np.linalg.norm(lambda_old) + 1e-10)
            
            if verbose and (iteration + 1) % 5 == 0:
                print(f"Iter {iteration+1}: ||ΔA||={delta_A:.6e}, ||Δλ||={delta_lambda:.6e}")
            
            if delta_A < tol and delta_lambda < tol:
                if verbose:
                    print(f"Converged at iteration {iteration+1}")
                break
        
        self.A_hat = A
        self.lambda_hat = lambda_vec
        
        return A, lambda_vec
    
    def separate(self, X: np.ndarray) -> np.ndarray:
        """
        Compute ML-based MMSE estimate of sources (Algorithm 1).
        
        Parameters:
        -----------
        X : ndarray (L, T)
            Observed mixtures
        
        Returns:
        --------
        S_hat : ndarray (M, T)
            Estimated sources
        """
        if self.A_hat is None or self.lambda_hat is None:
            raise ValueError("Must call fit() before separate()")
        
        # Step 1: Compute DFT of mixtures
        X_fft = np.fft.fft(X, axis=1)
        
        # Step 2: Compute source estimates in frequency domain
        S_hat_fft = np.zeros((self.M, self.T), dtype=complex)
        
        for k in range(self.T):
            # Get frequency component
            x_k = X_fft[:, k]
            
            # Compute C_k and C_k^{-1}
            k_idx = min(k, self.T - k)  # Use symmetry
            if k_idx >= len(self.P_s[0]):
                k_idx = len(self.P_s[0]) - 1
            
            C_k_inv = self._compute_Ck_inv(self.A_hat, self.lambda_hat, k_idx)
            
            # Compute C_sx = C_s * A^T (in frequency domain it's diagonal)
            P_s_k = np.diag([self.P_s[m][k_idx] for m in range(self.M)])
            C_sx_k = P_s_k @ self.A_hat.T
            
            # ML-MMSE estimate: s_hat[k] = C_sx * C_k^{-1} * x[k]
            S_hat_fft[:, k] = C_sx_k @ C_k_inv @ x_k
        
        # Step 3: Inverse DFT
        S_hat = np.real(np.fft.ifft(S_hat_fft, axis=1))
        
        return S_hat
    
    def compute_crlb(self, A_true: np.ndarray, lambda_true: np.ndarray) -> np.ndarray:
        """
        Compute Cramér-Rao Lower Bound for the parameter estimates.
        
        Returns:
        --------
        CRLB : ndarray
            Diagonal elements of FIM^{-1} (variances)
        """
        FIM = self._compute_fisher_information(A_true, lambda_true)
        try:
            CRLB = np.diag(np.linalg.inv(FIM))
        except:
            CRLB = np.diag(np.linalg.pinv(FIM))
        return CRLB

