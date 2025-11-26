"""
Example usage of PAGAN for sparse antenna array synthesis.

This script demonstrates synthesizing a 10-element sparse array
that approximates a 20-element Chebyshev-weighted reference pattern.
"""

import matplotlib.pyplot as plt
import numpy as np
from pagan import PAGAN, set_seed


def main():
    # Set seed for reproducibility
    set_seed(42)

    # Create PAGAN synthesizer
    print("Initializing PAGAN synthesizer...")
    pagan = PAGAN(n_max=20, theta_samples=1000)

    # Create target: 20-element Chebyshev array with -25dB sidelobes
    print("Creating target pattern (20-element Chebyshev, -25dB SLL)...")
    target = pagan.create_chebyshev_target(n_elements=20, spacing=0.5, sll_db=25.0)

    # Synthesize sparse 10-element array
    print("\nSynthesizing sparse 10-element array...")
    print("-" * 50)
    result = pagan.synthesize(
        target_pattern=target,
        n_required=10,
        num_iterations=3000,
        learning_rate=0.015,
        seed=42,
        verbose=True,
    )

    # Print results
    print("-" * 50)
    print("\nSynthesis Results:")
    print(f"  Elements: {result.n_elements}")
    print(f"  MSE: {result.mse:.6f}")
    print(f"  SLL: {result.sll:.2f} dB")
    print(f"  Max Error: {result.max_error_db:.2f} dB")

    print("\nElement Configuration:")
    print("  Position (λ)  |  Excitation  |  Phase (rad)")
    print("  " + "-" * 44)
    for i in range(result.n_elements):
        print(f"  {result.d[i]:12.4f}  |  {result.r[i]:10.4f}  |  {result.phi[i]:11.4f}")

    # Plot results
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Plot 1: Target vs Synthesized pattern
    ax1 = axes[0, 0]
    theta_deg = pagan.theta_deg
    target_db = 20 * np.log10(target.numpy() / np.max(target.numpy()) + 1e-10)

    # Compute synthesized pattern
    import torch

    r_t = torch.tensor(result.r, dtype=torch.float32)
    d_t = torch.tensor(result.d, dtype=torch.float32)
    phi_t = torch.tensor(result.phi, dtype=torch.float32)
    af = pagan.af_calc.compute(r_t, d_t, pagan.theta, phi_t)
    synth_db = pagan.af_calc.amplitude_db(af).numpy()

    ax1.plot(theta_deg, target_db, "b-", label="Target (20-elem Chebyshev)", alpha=0.7)
    ax1.plot(theta_deg, synth_db, "r--", label=f"Synthesized ({result.n_elements}-elem)", alpha=0.7)
    ax1.set_xlabel("Angle (degrees)")
    ax1.set_ylabel("Normalized Pattern (dB)")
    ax1.set_title("Beam Pattern Comparison")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(-60, 5)

    # Plot 2: Element positions
    ax2 = axes[0, 1]
    ax2.stem(result.d, result.r, basefmt=" ")
    ax2.set_xlabel("Position (wavelengths)")
    ax2.set_ylabel("Excitation Amplitude")
    ax2.set_title("Sparse Array Configuration")
    ax2.grid(True, alpha=0.3)

    # Plot 3: Loss history
    ax3 = axes[1, 0]
    ax3.semilogy(result.loss_history)
    ax3.set_xlabel("Iteration")
    ax3.set_ylabel("Loss (log scale)")
    ax3.set_title("Optimization Convergence")
    ax3.grid(True, alpha=0.3)

    # Plot 4: Pattern error
    ax4 = axes[1, 1]
    target_norm = target.numpy() / np.max(target.numpy())
    synth_norm = np.abs(af.numpy()) / np.max(np.abs(af.numpy()))
    error = np.abs(synth_norm - target_norm)
    ax4.plot(theta_deg, 20 * np.log10(error + 1e-10))
    ax4.set_xlabel("Angle (degrees)")
    ax4.set_ylabel("Error (dB)")
    ax4.set_title("Pattern Matching Error")
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("example_results.png", dpi=150)
    print("\nResults saved to example_results.png")


if __name__ == "__main__":
    main()
