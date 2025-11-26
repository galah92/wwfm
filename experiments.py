"""
Reproducible Experiments with Multiple Seeds

This script runs systematic experiments with different random seeds to:
1. Ensure reproducibility with fixed seeds
2. Measure variance across different initializations
3. Provide statistically meaningful comparisons with the paper
"""

import torch
import torch.nn as nn
import numpy as np
import random
from scipy.signal.windows import chebwin
from scipy.signal import find_peaks
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import time
import json
import matplotlib.pyplot as plt


def set_all_seeds(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # Make PyTorch deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================================
# Core Components (with seeding support)
# ============================================================================

class ArrayFactorCalculator:
    """Computes array factor for linear antenna arrays."""

    @staticmethod
    def compute(r: torch.Tensor, d: torch.Tensor, theta: torch.Tensor,
                phi: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute complex array factor (Equation 1)."""
        k = 2 * np.pi
        cos_theta = torch.cos(theta).unsqueeze(1)
        d_expanded = d.unsqueeze(0)
        phase_spatial = k * cos_theta * d_expanded

        if phi is not None:
            phase_total = phase_spatial + phi.unsqueeze(0)
        else:
            phase_total = phase_spatial

        r_expanded = r.unsqueeze(0)
        af_complex = torch.sum(r_expanded * torch.exp(1j * phase_total), dim=1)
        return af_complex

    @staticmethod
    def amplitude(af_complex: torch.Tensor) -> torch.Tensor:
        return torch.abs(af_complex)

    @staticmethod
    def amplitude_db(af_complex: torch.Tensor) -> torch.Tensor:
        af = torch.abs(af_complex)
        af_norm = af / (torch.max(af) + 1e-10)
        return 20 * torch.log10(af_norm + 1e-10)


class MaskEncoder:
    """Masking and encoding for sparse array synthesis."""

    @staticmethod
    def encode_excitations(r: torch.Tensor) -> torch.Tensor:
        """Equation 32: Sigmoid encoding."""
        return 1.5 * torch.sigmoid(r)

    @staticmethod
    def create_amplitude_mask(r_soft: torch.Tensor, n_required: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create binary mask for top-k selection."""
        _, indices = torch.topk(r_soft, min(n_required, len(r_soft)))
        indices = indices.sort()[0]
        m_r = torch.zeros_like(r_soft)
        m_r[indices] = 1.0
        return m_r, indices


def compute_sll(af_db: np.ndarray, theta_deg: np.ndarray,
                mainlobe_half_width: float = 20) -> float:
    """Compute sidelobe level properly."""
    peak_idx = np.argmax(af_db)
    peak_theta = theta_deg[peak_idx]
    sidelobe_mask = np.abs(theta_deg - peak_theta) > mainlobe_half_width

    if np.any(sidelobe_mask):
        return np.max(af_db[sidelobe_mask])
    return -np.inf


def chebyshev_weights(n_elements: int, sll_db: float = 25.0) -> np.ndarray:
    """Generate Chebyshev window weights."""
    weights = chebwin(n_elements, at=sll_db)
    return weights / np.max(weights)


# ============================================================================
# Seeded Synthesis Function
# ============================================================================

def run_synthesis(
    target_pattern: torch.Tensor,
    n_max: int,
    n_required: int,
    seed: int,
    num_iterations: int = 2000,
    learning_rate: float = 0.015,
    device: torch.device = None
) -> Dict:
    """
    Run a single synthesis experiment with a specific seed.

    Args:
        target_pattern: Target beam pattern to match
        n_max: Maximum number of elements
        n_required: Required number of elements (sparse)
        seed: Random seed for reproducibility
        num_iterations: Number of optimization iterations
        learning_rate: Learning rate for Adam optimizer
        device: Torch device

    Returns:
        Dictionary with results and metrics
    """
    if device is None:
        device = torch.device('cpu')

    # Set seed for this experiment
    set_all_seeds(seed)

    af_calc = ArrayFactorCalculator()
    mask_encoder = MaskEncoder()

    theta = torch.linspace(0.001, np.pi - 0.001, len(target_pattern), device=device)
    theta_deg = theta.cpu().numpy() * 180 / np.pi

    # Normalize target
    target_norm = target_pattern / (torch.max(target_pattern) + 1e-10)

    # Initialize learnable parameters with seeded randomness
    r_raw = nn.Parameter(torch.randn(n_max, device=device) * 0.5)
    d_raw = nn.Parameter(torch.rand(n_max, device=device) * 0.3 + 0.3)
    phi_raw = nn.Parameter(torch.zeros(n_max, device=device))

    optimizer = torch.optim.Adam([r_raw, d_raw, phi_raw], lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_iterations, eta_min=1e-5
    )

    best_loss = float('inf')
    best_state = None
    loss_history = []

    start_time = time.time()

    for iteration in range(num_iterations):
        optimizer.zero_grad()

        # Encode and mask
        r_soft = mask_encoder.encode_excitations(r_raw)
        m_r, indices = mask_encoder.create_amplitude_mask(r_soft, n_required)
        r_masked = r_soft * m_r

        # Ensure positions are positive and increasing
        d_positive = torch.abs(d_raw)
        d_sorted = torch.cumsum(d_positive, dim=0)
        d_masked = d_sorted * m_r

        # Phase
        phi = phi_raw * m_r

        # Compute array factor
        af_complex = af_calc.compute(r_masked, d_masked, theta, phi)
        af_pred = af_calc.amplitude(af_complex)
        af_pred_norm = af_pred / (torch.max(af_pred) + 1e-10)

        # Loss (MSE)
        loss = torch.mean((af_pred_norm - target_norm) ** 2)

        # Add regularization
        active_r = r_masked[indices]
        if len(active_r) > 1:
            reg_loss = 0.01 * torch.var(active_r)
            loss = loss + reg_loss

        loss_history.append(loss.item())

        loss.backward()
        optimizer.step()
        scheduler.step()

        # Track best
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = {
                'r_masked': r_masked.detach().clone(),
                'd_masked': d_masked.detach().clone(),
                'phi': phi.detach().clone(),
                'indices': indices.detach().clone()
            }

    elapsed_time = time.time() - start_time

    # Extract final results
    final_indices = best_state['indices']
    r_final = best_state['r_masked'][final_indices].cpu().numpy()
    d_final = best_state['d_masked'][final_indices].cpu().numpy()
    phi_final = best_state['phi'][final_indices].cpu().numpy()

    # Compute metrics
    r_tensor = torch.tensor(r_final, dtype=torch.float32, device=device)
    d_tensor = torch.tensor(d_final, dtype=torch.float32, device=device)
    phi_tensor = torch.tensor(phi_final, dtype=torch.float32, device=device)

    af_final = af_calc.compute(r_tensor, d_tensor, theta, phi_tensor)
    af_final_norm = af_calc.amplitude(af_final) / torch.max(af_calc.amplitude(af_final))
    af_final_db = af_calc.amplitude_db(af_final).cpu().numpy()

    # MSE
    mse = torch.mean((af_final_norm - target_norm) ** 2).item()

    # Max error in dB
    error = torch.abs(af_final_norm - target_norm)
    max_error = torch.max(error).item()
    max_error_db = 10 * np.log10(max_error + 1e-10)

    # SLL
    sll = compute_sll(af_final_db, theta_deg)

    return {
        'seed': seed,
        'n_max': n_max,
        'n_required': n_required,
        'r': r_final,
        'd': d_final,
        'phi': phi_final,
        'mse': mse,
        'max_error': max_error,
        'max_error_db': max_error_db,
        'sll': sll,
        'final_loss': best_loss,
        'time': elapsed_time,
        'loss_history': loss_history
    }


# ============================================================================
# Experiment Runner
# ============================================================================

@dataclass
class ExperimentConfig:
    """Configuration for a set of experiments."""
    name: str
    n_max: int
    n_required: int
    num_seeds: int = 10
    seeds: List[int] = field(default_factory=lambda: list(range(42, 52)))
    num_iterations: int = 2000
    learning_rate: float = 0.015
    theta_samples: int = 1000


def run_experiment_suite(config: ExperimentConfig, device: torch.device = None) -> Dict:
    """
    Run a suite of experiments with multiple seeds.

    Args:
        config: Experiment configuration
        device: Torch device

    Returns:
        Dictionary with all results and statistics
    """
    if device is None:
        device = torch.device('cpu')

    print(f"\n{'='*70}")
    print(f"EXPERIMENT: {config.name}")
    print(f"N_max={config.n_max}, N_required={config.n_required}, Seeds={config.num_seeds}")
    print(f"{'='*70}")

    # Generate target pattern (Chebyshev with uniform spacing)
    set_all_seeds(0)  # Fixed seed for target generation
    cheb_w = chebyshev_weights(config.n_max, sll_db=25.0)
    r_target = torch.tensor(cheb_w, dtype=torch.float32, device=device)
    d_target = torch.arange(config.n_max, dtype=torch.float32, device=device) * 0.5

    theta = torch.linspace(0.001, np.pi - 0.001, config.theta_samples, device=device)

    af_calc = ArrayFactorCalculator()
    af_target = af_calc.compute(r_target, d_target, theta)
    target_pattern = af_calc.amplitude(af_target)

    # Compute target metrics for reference
    target_db = af_calc.amplitude_db(af_target).cpu().numpy()
    theta_deg = theta.cpu().numpy() * 180 / np.pi
    target_sll = compute_sll(target_db, theta_deg)

    print(f"Target: Chebyshev {config.n_max} elements, SLL={target_sll:.2f} dB")

    # Run experiments
    results = []
    seeds_to_run = config.seeds[:config.num_seeds]

    for i, seed in enumerate(seeds_to_run):
        print(f"\n[{i+1}/{config.num_seeds}] Running with seed={seed}...", end=" ")

        result = run_synthesis(
            target_pattern=target_pattern,
            n_max=config.n_max,
            n_required=config.n_required,
            seed=seed,
            num_iterations=config.num_iterations,
            learning_rate=config.learning_rate,
            device=device
        )
        results.append(result)

        print(f"MSE={result['mse']:.6f}, SLL={result['sll']:.2f}dB, "
              f"MaxErr={result['max_error_db']:.2f}dB, Time={result['time']:.2f}s")

    # Compute statistics
    mse_values = [r['mse'] for r in results]
    sll_values = [r['sll'] for r in results]
    max_error_db_values = [r['max_error_db'] for r in results]
    time_values = [r['time'] for r in results]

    stats = {
        'mse': {
            'mean': np.mean(mse_values),
            'std': np.std(mse_values),
            'min': np.min(mse_values),
            'max': np.max(mse_values),
            'values': mse_values
        },
        'sll': {
            'mean': np.mean(sll_values),
            'std': np.std(sll_values),
            'min': np.min(sll_values),
            'max': np.max(sll_values),
            'values': sll_values
        },
        'max_error_db': {
            'mean': np.mean(max_error_db_values),
            'std': np.std(max_error_db_values),
            'min': np.min(max_error_db_values),
            'max': np.max(max_error_db_values),
            'values': max_error_db_values
        },
        'time': {
            'mean': np.mean(time_values),
            'std': np.std(time_values),
            'min': np.min(time_values),
            'max': np.max(time_values),
            'values': time_values
        }
    }

    # Print summary
    print(f"\n{'-'*70}")
    print(f"STATISTICS (n={config.num_seeds} seeds)")
    print(f"{'-'*70}")
    print(f"{'Metric':<20} {'Mean':<15} {'Std':<15} {'Min':<15} {'Max':<15}")
    print(f"{'-'*70}")
    print(f"{'MSE':<20} {stats['mse']['mean']:<15.6f} {stats['mse']['std']:<15.6f} "
          f"{stats['mse']['min']:<15.6f} {stats['mse']['max']:<15.6f}")
    print(f"{'SLL (dB)':<20} {stats['sll']['mean']:<15.2f} {stats['sll']['std']:<15.2f} "
          f"{stats['sll']['min']:<15.2f} {stats['sll']['max']:<15.2f}")
    print(f"{'Max Error (dB)':<20} {stats['max_error_db']['mean']:<15.2f} {stats['max_error_db']['std']:<15.2f} "
          f"{stats['max_error_db']['min']:<15.2f} {stats['max_error_db']['max']:<15.2f}")
    print(f"{'Time (s)':<20} {stats['time']['mean']:<15.2f} {stats['time']['std']:<15.2f} "
          f"{stats['time']['min']:<15.2f} {stats['time']['max']:<15.2f}")

    return {
        'config': config,
        'target_sll': target_sll,
        'results': results,
        'stats': stats
    }


def run_all_experiments():
    """Run all experiments from the paper."""

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Define experiment configurations based on paper's test cases
    experiments = [
        # Table III and Figure 6 case
        ExperimentConfig(
            name="Figure 6 / Table III: N_max=8, N_required=6",
            n_max=8,
            n_required=6,
            num_seeds=10,
            seeds=list(range(42, 52)),
            num_iterations=3000,
            learning_rate=0.015
        ),
        # Table III case
        ExperimentConfig(
            name="Table III: N_max=8, N_required=4",
            n_max=8,
            n_required=4,
            num_seeds=10,
            seeds=list(range(42, 52)),
            num_iterations=3000,
            learning_rate=0.015
        ),
        # Table III case
        ExperimentConfig(
            name="Table III: N_max=10, N_required=8",
            n_max=10,
            n_required=8,
            num_seeds=10,
            seeds=list(range(42, 52)),
            num_iterations=3000,
            learning_rate=0.015
        ),
        # Table III case
        ExperimentConfig(
            name="Table III: N_max=10, N_required=6",
            n_max=10,
            n_required=6,
            num_seeds=10,
            seeds=list(range(42, 52)),
            num_iterations=3000,
            learning_rate=0.015
        ),
        # Figure 10 case
        ExperimentConfig(
            name="Figure 10: N_max=20, N_required=10",
            n_max=20,
            n_required=10,
            num_seeds=10,
            seeds=list(range(42, 52)),
            num_iterations=4000,
            learning_rate=0.012
        ),
    ]

    all_results = {}

    for exp_config in experiments:
        result = run_experiment_suite(exp_config, device)
        all_results[exp_config.name] = result

    # ========================================================================
    # Generate comparison with paper's claims
    # ========================================================================
    print("\n" + "=" * 70)
    print("COMPARISON WITH PAPER'S CLAIMS")
    print("=" * 70)

    paper_claims = {
        "Figure 6 / Table III: N_max=8, N_required=6": {"max_error_db": -4.0, "time": 3.321},
        "Table III: N_max=8, N_required=4": {"max_error_db": -60.021, "time": 7.592},
        "Table III: N_max=10, N_required=8": {"max_error_db": -60.011, "time": 6.092},
        "Table III: N_max=10, N_required=6": {"max_error_db": -18.0, "time": 54.088},
        "Figure 10: N_max=20, N_required=10": {"max_error_db": -4.986, "time": 38.088},
    }

    print(f"\n{'Experiment':<45} {'Paper MaxErr':<15} {'Our MaxErr (mean±std)':<25} {'Status'}")
    print("-" * 100)

    for name, result in all_results.items():
        paper = paper_claims.get(name, {})
        paper_err = paper.get('max_error_db', 'N/A')
        our_mean = result['stats']['max_error_db']['mean']
        our_std = result['stats']['max_error_db']['std']

        # Check if we're better (more negative = better for error)
        if isinstance(paper_err, float):
            if our_mean <= paper_err:
                status = "✓ BETTER"
            elif our_mean <= paper_err + 10:
                status = "≈ SIMILAR"
            else:
                status = "✗ WORSE"
        else:
            status = "?"

        print(f"{name:<45} {str(paper_err):<15} {our_mean:>8.2f} ± {our_std:<8.2f} dB   {status}")

    # ========================================================================
    # Generate plots
    # ========================================================================
    print("\n" + "=" * 70)
    print("GENERATING PLOTS")
    print("=" * 70)

    # Plot 1: Box plots for all experiments
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # MSE box plot
    ax1 = axes[0, 0]
    mse_data = [all_results[name]['stats']['mse']['values'] for name in all_results.keys()]
    labels = [name.split(":")[1].strip() for name in all_results.keys()]
    ax1.boxplot(mse_data, labels=labels)
    ax1.set_ylabel('MSE')
    ax1.set_title('MSE Distribution Across Seeds')
    ax1.tick_params(axis='x', rotation=45)
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)

    # SLL box plot
    ax2 = axes[0, 1]
    sll_data = [all_results[name]['stats']['sll']['values'] for name in all_results.keys()]
    ax2.boxplot(sll_data, labels=labels)
    ax2.set_ylabel('SLL (dB)')
    ax2.set_title('Sidelobe Level Distribution')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)

    # Max error box plot
    ax3 = axes[1, 0]
    err_data = [all_results[name]['stats']['max_error_db']['values'] for name in all_results.keys()]
    ax3.boxplot(err_data, labels=labels)
    ax3.set_ylabel('Max Error (dB)')
    ax3.set_title('Max Point-wise Error Distribution')
    ax3.tick_params(axis='x', rotation=45)
    ax3.grid(True, alpha=0.3)

    # Add paper's claims as reference lines
    for i, name in enumerate(all_results.keys()):
        paper_err = paper_claims.get(name, {}).get('max_error_db')
        if paper_err:
            ax3.axhline(y=paper_err, color='r', linestyle='--', alpha=0.3)

    # Time box plot
    ax4 = axes[1, 1]
    time_data = [all_results[name]['stats']['time']['values'] for name in all_results.keys()]
    ax4.boxplot(time_data, labels=labels)
    ax4.set_ylabel('Time (s)')
    ax4.set_title('Computation Time Distribution')
    ax4.tick_params(axis='x', rotation=45)
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('experiment_boxplots.png', dpi=150, bbox_inches='tight')
    print("Saved: experiment_boxplots.png")
    plt.close()

    # Plot 2: Best result for each experiment
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, (name, result) in enumerate(all_results.items()):
        if idx >= len(axes):
            break

        ax = axes[idx]

        # Find best result (lowest MSE)
        best_idx = np.argmin([r['mse'] for r in result['results']])
        best_result = result['results'][best_idx]

        # Recreate the pattern
        device_cpu = torch.device('cpu')
        theta = torch.linspace(0.001, np.pi - 0.001, 1000, device=device_cpu)
        theta_deg = theta.numpy() * 180 / np.pi

        # Target
        config = result['config']
        cheb_w = chebyshev_weights(config.n_max, sll_db=25.0)
        r_target = torch.tensor(cheb_w, dtype=torch.float32)
        d_target = torch.arange(config.n_max, dtype=torch.float32) * 0.5

        af_calc = ArrayFactorCalculator()
        af_target = af_calc.compute(r_target, d_target, theta)
        target_db = af_calc.amplitude_db(af_target).numpy()

        # Best result
        r_best = torch.tensor(best_result['r'], dtype=torch.float32)
        d_best = torch.tensor(best_result['d'], dtype=torch.float32)
        phi_best = torch.tensor(best_result['phi'], dtype=torch.float32)

        af_best = af_calc.compute(r_best, d_best, theta, phi_best)
        best_db = af_calc.amplitude_db(af_best).numpy()

        ax.plot(theta_deg, target_db, 'r--', label=f'Target (N={config.n_max})', linewidth=1)
        ax.plot(theta_deg, best_db, 'b-', label=f'Best (N={config.n_required})', linewidth=1)
        ax.set_xlabel('Angle (deg)')
        ax.set_ylabel('Magnitude (dB)')
        ax.set_title(f'{name.split(":")[1].strip()}\nSeed={best_result["seed"]}, MSE={best_result["mse"]:.6f}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([-50, 5])

    # Hide unused subplots
    for idx in range(len(all_results), len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()
    plt.savefig('experiment_best_patterns.png', dpi=150, bbox_inches='tight')
    print("Saved: experiment_best_patterns.png")
    plt.close()

    # ========================================================================
    # Final Summary
    # ========================================================================
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    print("\nKey findings from multi-seed experiments:")
    print("-" * 70)

    for name, result in all_results.items():
        stats = result['stats']
        config = result['config']
        paper = paper_claims.get(name, {})

        print(f"\n{name}:")
        print(f"  Element reduction: {config.n_max} → {config.n_required} "
              f"({(1 - config.n_required/config.n_max)*100:.0f}%)")
        print(f"  MSE: {stats['mse']['mean']:.6f} ± {stats['mse']['std']:.6f}")
        print(f"  SLL: {stats['sll']['mean']:.2f} ± {stats['sll']['std']:.2f} dB")
        print(f"  Max Error: {stats['max_error_db']['mean']:.2f} ± {stats['max_error_db']['std']:.2f} dB")

        if 'max_error_db' in paper:
            print(f"  Paper claims: {paper['max_error_db']} dB")
            if stats['max_error_db']['mean'] <= paper['max_error_db']:
                print(f"  → We achieve BETTER results!")
            else:
                print(f"  → Paper claims better results (possible reasons: different hyperparameters)")

    return all_results


if __name__ == "__main__":
    results = run_all_experiments()

    # Save results to JSON (excluding non-serializable items)
    serializable_results = {}
    for name, result in results.items():
        serializable_results[name] = {
            'config': {
                'name': result['config'].name,
                'n_max': result['config'].n_max,
                'n_required': result['config'].n_required,
                'num_seeds': result['config'].num_seeds,
            },
            'target_sll': result['target_sll'],
            'stats': {
                k: {kk: vv for kk, vv in v.items() if kk != 'values'}
                for k, v in result['stats'].items()
            }
        }

    with open('experiment_results.json', 'w') as f:
        json.dump(serializable_results, f, indent=2)
    print("\nResults saved to: experiment_results.json")
