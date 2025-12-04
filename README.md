# ML-based MMSE Separation of Stationary Gaussian Sources

Implementation of the paper:
**"A Maximum Likelihood-Based Minimum Mean Square Error Separation and Estimation of Stationary Gaussian Sources From Noisy Mixtures"**
by Amir Weiss and Arie Yeredor (IEEE Transactions on Signal Processing, 2019)

## Overview

This implementation reproduces all three experiments from the paper, demonstrating:
- Maximum Likelihood estimation of mixing matrix and noise variances
- ML-based MMSE source estimation
- Validation of Cramér-Rao Lower Bound (CRLB)
- Asymptotic optimality analysis
- Application to VLC-MIMO systems

## Project Structure

```
.
├── README.md
├── requirements.txt
├── run_all_experiments.py       # Main script to run experiments
├── src/
│   ├── ml_mmse_core.py          # Core ML-MMSE algorithm
│   ├── utils.py                 # Utility functions
│   ├── experiment1.py           # Experiment 1: High SNR
│   ├── experiment2.py           # Experiment 2: Low SNR
│   └── experiment3.py           # Experiment 3: VLC-MIMO
├── data/                        # Data directory (auto-generated)
└── results/                     # Results directory (figures saved here)
```

## Installation

All dependencies have been installed in the virtual environment. If you need to reinstall:

```bash
pip install -r requirements.txt
```

## Usage

### Run All Experiments (Interactive)

```bash
python run_all_experiments.py
```

This will present a menu:
1. Experiment 1: High SNR AR sources
2. Experiment 2: Low SNR AR sources  
3. Experiment 3: VLC-MIMO application
4. Run all experiments

### Run Individual Experiments

```bash
# Experiment 1: High SNR (30 dB), T=1000
python src/experiment1.py

# Experiment 2: Low SNR (0 dB), T=250
python src/experiment2.py

# Experiment 3: VLC-MIMO with OOK modulation
python src/experiment3.py
```

## Experiments Description

### Experiment 1: AR Sources in High SNR

**Part 1**: CRLB Validation (Figure 3, Table II)
- **Parameters**: M=3 sources, L=4 sensors, T=1000, SNR=30 dB
- **Sources**: AR(1) processes with parameters [-0.5, 0.5, 0.0]
- **Output**: 
  - Figure 3: CRLB vs empirical MSE for all parameters
  - Table II: MMSE bound vs empirical MSE
  - Convergence plot of Fisher Scoring Algorithm

**Part 2**: Asymptotic Optimality (Figure 4)
- **Varies**: Sample size T ∈ {100, 200, 400, 800, 1600}
- **Different noise variance per sensor**
- **Output**: MSE vs T showing convergence to MMSE bound

**Runtime**: ~10-15 minutes for Part 1, ~20-30 minutes for Part 2

### Experiment 2: AR Sources in Low SNR

**Part 1**: Low SNR Validation (Figure 5, Table III)
- **Parameters**: M=2 sources, L=5 sensors, T=250, SNR=0 dB
- **Output**:
  - Figure 5: CRLB validation at low SNR
  - Table III: Shows ~0.3 dB optimality gap (negligible)

**Part 2**: Array Gain Demonstration (Figure 6)
- **Varies**: Number of sensors L ∈ {2, 3, 4, 5, 6, 7, 8}
- **Fixed**: T=250, SNR=10 dB
- **Output**: MSE decreases as L increases (array gain effect)

**Runtime**: ~10 minutes for Part 1, ~15 minutes for Part 2

### Experiment 3: VLC-MIMO Blind Equalization

**Application**: Visible Light Communication system
- **Parameters**: M=2 LEDs, L=4 photodiodes, T=256
- **Modulation**: On-Off Keying (OOK)
- **Sources**: Telegraph processes (α₁=0.25, α₂=0.75)
- **SNR Range**: -10 to 30 dB
- **Output**: 
  - Figure 7: BER vs SNR for both sources
  - Comparison: QML-based LMMSE vs Oracle LMMSE

**Runtime**: ~60-90 minutes (10,000 trials for accurate BER estimation)

## Key Algorithms Implemented

### 1. Fisher Scoring Algorithm (FSA)
Iteratively estimates mixing matrix A and noise variances λ:
```
θ^(n) = θ^(n-1) + I^(-1)(θ^(n-1)) · ∇L(θ^(n-1))
```

### 2. ML-based MMSE Estimation
Computes optimal source estimates in frequency domain:
```
ŝ_ML-MMSE = Ĉ_sx · Ĉ_x^(-1) · x
```

### 3. CRLB Computation
Computes Fisher Information Matrix and its inverse for theoretical bounds.

## Expected Results

### Experiment 1
- **CRLB validation**: Empirical MSE should match CRLB within ~0.5 dB
- **Source MSE**: ~1-5 dB above MMSE bound (high SNR regime)
- **Convergence**: FSA converges in ~10-20 iterations

### Experiment 2
- **Low SNR**: Empirical MSE close to CRLB even with T=250
- **Optimality gap**: ~0.3 dB (negligible compared to total MSE)
- **Array gain**: ~1.5 dB improvement per additional sensor

### Experiment 3
- **QML-LMMSE**: Should closely match Oracle LMMSE performance
- **BER at 20 dB**: ~10^(-4) to 10^(-5) for both sources
- **Threshold SNR**: BER starts improving around 0-5 dB

## Customization

### Change Experiment Parameters

Edit the experiment files directly:

```python
# In experiment1.py
T = 1000  # Change sample size
sigma2_v = 0.001  # Change noise variance (SNR)
ar_params = [-0.5, 0.5, 0.0]  # Change AR parameters
```

### Use Your Own Mixing Matrix

```python
A_custom = np.random.randn(L, M)  # Your mixing matrix
```

### Test Different Source Models

The framework supports any stationary Gaussian sources - just provide their covariance matrices:

```python
from utils import ar1_covariance_matrix

# Create covariance matrix for your source
C_s = ar1_covariance_matrix(ar_param=0.7, T=500, variance=1.0)
```

## Performance Notes

- **Memory**: Requires ~1-2 GB RAM for typical experiments
- **Speed**: Fisher Scoring converges quickly (10-30 iterations)
- **Accuracy**: Use more trials for smoother empirical curves
- **Frequency domain**: Efficiently exploits stationarity via FFT

## Troubleshooting

### Fisher Scoring doesn't converge
- Try different initialization (currently uses [I; 0]^T)
- Increase max_iter parameter
- Check that sources have distinct spectra

### Numerical instability
- Increase regularization in Fisher Information Matrix
- Ensure noise variances are positive and not too small
- Check conditioning of mixing matrix

### Memory issues
- Reduce number of trials (n_trials)
- Reduce sample size T
- Process experiments sequentially

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{weiss2019maximum,
  title={A Maximum Likelihood-Based Minimum Mean Square Error Separation and Estimation of Stationary Gaussian Sources From Noisy Mixtures},
  author={Weiss, Amir and Yeredor, Arie},
  journal={IEEE Transactions on Signal Processing},
  volume={67},
  number={19},
  pages={5032--5045},
  year={2019},
  publisher={IEEE}
}
```

## Authors

- **Implementation**: Based on paper by Amir Weiss and Arie Yeredor
- **Paper**: IEEE Transactions on Signal Processing, Vol. 67, No. 19, October 2019

## License

This implementation is for research and educational purposes.

---

**Last Updated**: December 2025
