"""
Main script to run all three experiments from the paper:
"A Maximum Likelihood-Based Minimum Mean Square Error Separation and 
Estimation of Stationary Gaussian Sources From Noisy Mixtures"
by Weiss & Yeredor (2019)
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.experiment1 import experiment1_part1, experiment1_part2
from src.experiment2 import experiment2_part1, experiment2_part2
from src.experiment3 import experiment3_vlc_mimo

def main():
    """Run all experiments."""
    print("\n" + "="*80)
    print("REPRODUCING RESULTS FROM WEISS & YEREDOR (2019)")
    print("ML-based MMSE Separation of Stationary Gaussian Sources")
    print("="*80)
    
    choice = input("\nSelect experiment to run:\n"
                   "  1 - Experiment 1: High SNR AR sources\n"
                   "  2 - Experiment 2: Low SNR AR sources\n"
                   "  3 - Experiment 3: VLC-MIMO application\n"
                   "  4 - Run all experiments\n"
                   "Enter choice (1-4): ")
    
    if choice == '1':
        print("\n" + "="*80)
        print("Running Experiment 1...")
        print("="*80)
        experiment1_part1()
        experiment1_part2()
        
    elif choice == '2':
        print("\n" + "="*80)
        print("Running Experiment 2...")
        print("="*80)
        experiment2_part1()
        experiment2_part2()
        
    elif choice == '3':
        print("\n" + "="*80)
        print("Running Experiment 3...")
        print("="*80)
        experiment3_vlc_mimo()
        
    elif choice == '4':
        print("\n" + "="*80)
        print("Running ALL Experiments...")
        print("="*80)
        
        print("\n[1/3] Starting Experiment 1...")
        experiment1_part1()
        experiment1_part2()
        
        print("\n[2/3] Starting Experiment 2...")
        experiment2_part1()
        experiment2_part2()
        
        print("\n[3/3] Starting Experiment 3...")
        experiment3_vlc_mimo()
        
    else:
        print("Invalid choice. Exiting.")
        return
    
    print("\n" + "="*80)
    print("ALL SELECTED EXPERIMENTS COMPLETED!")
    print("Results saved in ./results/ directory")
    print("="*80)

if __name__ == "__main__":
    main()
