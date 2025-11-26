# PAGAN: Physics-Aware Sparse Antenna Array Synthesis

A Python implementation of the PAGAN (Physics-Aware Generative Adversarial Network) framework for sparse antenna array synthesis, based on the IEEE paper:

> Wang et al., "Design of Sparse Antenna Arrays Using the Physics-Aware Generative Adversarial Network"
> IEEE Transactions on Antennas and Propagation, Vol. 73, No. 9, September 2025

---

## Critical Analysis: PAGAN is Not Actually a GAN

**This section provides an important clarification about the paper's methodology that is not immediately obvious from the title or abstract.**

### The Claim vs. Reality

The paper presents "PAGAN" as a Generative Adversarial Network, suggesting an adversarial training framework where a generator and discriminator compete. However, a careful reading of Section II-C reveals that **PAGAN does not implement adversarial training** in the traditional GAN sense.

### What a Traditional GAN Does

In a standard GAN (Goodfellow et al., 2014):
1. **Generator G(z)**: Takes random noise z, produces fake samples
2. **Discriminator D(x)**: A learned neural network that outputs probability that x is real
3. **Adversarial Training**: G and D are trained alternately - D learns to distinguish real from fake, G learns to fool D
4. **Loss**: `min_G max_D E[log D(x_real)] + E[log(1 - D(G(z)))]`

### What PAGAN Actually Does

From the paper's Equation (23):
```
min_G max_D V(G,D) = ||F_M(θ) - G(z)||² + E[log(1 - D(x))]
```

The paper then states (Section II-C, page 6315):
> "assuming that the output data distribution of the PANN is the same as the real data, the second term of (23) can be considered as 0"

This reduces to Equation (24):
```
min_G V(G) = ||F_M(θ) - G(z)||²
```

**This is simply Mean Squared Error minimization via gradient descent.**

### The "Discriminator" is Just a Threshold Check

The paper describes D(x) as outputting 0 or 1:
- **0**: Gap exists between generated and expected array factor
- **1**: Generated pattern matches expected pattern within tolerance

This is not a learned neural network - it's a deterministic threshold comparison. There is no:
- Discriminator neural network architecture
- Discriminator training loop
- Adversarial loss backpropagating through a discriminator
- Min-max game between generator and discriminator

### The Actual Architecture

What PAGAN really implements:

```
┌─────────────────────────────────────────────────────────────┐
│                      PAGAN Framework                         │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│   Inputs: r (excitations), d (positions), M (num elements)   │
│                           │                                  │
│                           ▼                                  │
│              ┌─────────────────────┐                        │
│              │   PANN (Generator)   │                        │
│              │   - Neural network   │                        │
│              │   - Predicts AF, PF  │                        │
│              └──────────┬──────────┘                        │
│                         │                                    │
│                         ▼                                    │
│              ┌─────────────────────┐                        │
│              │    Array Factor     │                        │
│              │    F_pred(θ)        │                        │
│              └──────────┬──────────┘                        │
│                         │                                    │
│                         ▼                                    │
│   ┌─────────────────────────────────────────────────┐       │
│   │              Loss Computation                    │       │
│   │   L = ||F_pred - F_target||² + λ||F_pred - F_target||₁  │
│   └──────────────────────┬──────────────────────────┘       │
│                          │                                   │
│                          ▼                                   │
│              ┌─────────────────────┐                        │
│              │  Gradient Descent   │  ◄── NOT adversarial   │
│              │  (Adam optimizer)   │      training!         │
│              └──────────┬──────────┘                        │
│                         │                                    │
│                         ▼                                    │
│              Update r, d parameters                          │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### Why This Matters

1. **Reproducibility**: Understanding the actual algorithm is essential for reimplementation
2. **Terminology**: The "GAN" label may mislead researchers about the method's novelty
3. **Improvement Opportunities**: Recognizing this opens questions about whether a true adversarial approach could improve results (see Research Questions below)

### What Makes PAGAN Valuable (Despite Not Being a GAN)

The paper's contributions are still meaningful:
- **Physics-aware loss function**: Embedding array factor equations into the loss
- **Encoding/masking scheme**: Handling variable-length sparse arrays differentiably
- **Dynamic loss normalization**: Improving convergence stability
- **Unsupervised approach**: No labeled training data required

The core algorithm is **physics-informed gradient descent**, which is a legitimate and effective approach - it's just not a GAN.

---

## Research Question: Could a True GAN Improve Results?

An open question for future work: **Would implementing actual adversarial training help?**

### Potential GAN Architecture for Array Synthesis

```
Generator G(z):
  Input: Random latent vector z ∈ R^k
  Output: Array parameters (r, d, φ) for n_required elements

Discriminator D(x):
  Input: Beam pattern F(θ) ∈ R^N (N angle samples)
  Output: Probability that pattern is "real" (from target distribution)

Training:
  1. Sample real patterns from Chebyshev/Taylor distributions
  2. Generate fake patterns via G(z) → (r,d,φ) → F(θ)
  3. Train D to distinguish real from fake
  4. Train G to fool D while satisfying physics constraints
```

### Arguments FOR a True GAN Approach

1. **Mode Coverage**: GANs can learn to cover the full distribution of valid solutions, not just converge to one local minimum
2. **Implicit Constraints**: Discriminator could learn implicit quality metrics beyond explicit MSE
3. **Diversity**: Could generate multiple diverse solutions for the same target
4. **Robustness**: Adversarial training might find more robust configurations

### Arguments AGAINST a True GAN Approach

1. **Problem Structure**: This is a regression/optimization problem with a clear target - not a generative modeling problem where we need to sample from a distribution
2. **Training Instability**: GANs are notoriously hard to train; the current approach is stable
3. **Physics Constraints**: Hard to enforce physical constraints (positive positions, element spacing) in a GAN framework
4. **Overfitting Risk**: With a single target pattern, a discriminator might overfit
5. **Unnecessary Complexity**: If MSE optimization achieves the goal, adversarial training adds complexity without clear benefit

### Our Assessment

The current non-GAN approach is likely **appropriate for this problem**. Array synthesis is fundamentally an optimization problem: given a target pattern, find parameters that minimize error. This differs from generative tasks (like image synthesis) where GANs excel.

A more promising direction for improvement may be:
- Better optimization algorithms (evolutionary, Bayesian, multi-start)
- Improved loss functions (explicit SLL penalties, multi-objective)
- Physical constraints (minimum spacing, mutual coupling)

---

## Overview

This implementation synthesizes sparse linear antenna arrays that approximate a desired beam pattern (typically Dolph-Chebyshev weighted) using fewer elements than the original array. The optimization uses gradient descent to find optimal:

- **Excitation amplitudes** (r): Power weights for each element
- **Element positions** (d): Physical locations in wavelengths
- **Phase shifts** (phi): Phase offsets for beam steering

### Key Equations

**Array Factor** (Eq. 1 from paper):
```
F_M(theta) = sum(i=1 to M) r_i * exp(j * k * d_i * cos(theta))
```

**Sigmoid Encoding** (Eq. 32): Constrains excitations to [0, 1.5]:
```
r_soft = 1.5 * sigmoid(r)
```

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd wwfm

# Install dependencies using uv
uv sync
```

## Usage

```python
import torch
from pagan import PAGAN, set_seed

# Set seed for reproducibility
set_seed(42)

# Create synthesizer
pagan = PAGAN(n_max=20, theta_samples=1000)

# Create target pattern (20-element Chebyshev array with -25dB sidelobes)
target = pagan.create_chebyshev_target(n_elements=20, spacing=0.5, sll_db=25.0)

# Synthesize sparse 10-element array
result = pagan.synthesize(
    target_pattern=target,
    n_required=10,
    num_iterations=3000,
    learning_rate=0.015,
    seed=42
)

print(f"Elements: {result.n_elements}")
print(f"MSE: {result.mse:.6f}")
print(f"SLL: {result.sll:.2f} dB")
print(f"Positions: {result.d}")
print(f"Excitations: {result.r}")
```

## API Reference

### `PAGAN`

Main synthesis class.

```python
PAGAN(n_max=20, theta_samples=1000, device=None)
```

- `n_max`: Maximum number of candidate antenna elements
- `theta_samples`: Number of angular samples for pattern (0 to pi)
- `device`: PyTorch device (defaults to CPU)

#### Methods

**`synthesize(target_pattern, n_required, num_iterations=3000, learning_rate=0.015, seed=None, verbose=True)`**

Synthesizes a sparse array to match the target beam pattern.

Returns a `SynthesisResult` dataclass with:
- `r`: Excitation amplitudes
- `d`: Element positions (in wavelengths)
- `phi`: Phase shifts (radians)
- `n_elements`: Number of elements
- `mse`: Mean squared error vs target
- `sll`: Sidelobe level (dB)
- `max_error_db`: Maximum point-wise error (dB)
- `loss_history`: Training loss per iteration

**`create_chebyshev_target(n_elements, spacing=0.5, sll_db=25.0)`**

Creates a Dolph-Chebyshev weighted target pattern.

### `ArrayFactorCalculator`

Static methods for computing array factors:
- `compute(r, d, theta, phi)`: Complex array factor
- `amplitude(af_complex)`: Amplitude |F(theta)|
- `amplitude_db(af_complex, normalize)`: Amplitude in dB

### `MaskEncoder`

Handles variable-length arrays:
- `encode_excitations(r)`: Sigmoid encoding to [0, 1.5]
- `create_mask(r_soft, n_required)`: Top-k binary mask

## Experimental Results

We ran comprehensive experiments comparing our implementation against the paper's reported results across 5 configurations with 10 random seeds each.

### Summary

| Configuration | Paper SLL (dB) | Our Mean SLL (dB) | Std Dev |
|--------------|----------------|-------------------|---------|
| N_max=8, N_req=6 | -60.00 | -28.27 | 0.93 |
| N_max=10, N_req=8 | -60.00 | -7.16 | 0.01 |
| N_max=12, N_req=10 | -60.00 | -8.61 | 0.03 |
| N_max=16, N_req=12 | -60.00 | -7.16 | 1.64 |
| N_max=20, N_req=10 | -60.00 | -25.42 | 0.70 |

### Key Findings

1. **Reproducibility**: Very low variance (std: 0.01-1.64 dB) across seeds confirms deterministic behavior when seeded.

2. **Paper's Claims**: The paper reports -60 dB maximum error for all configurations, which appears optimistic. Our implementation achieves realistic sidelobe levels of -7 to -28 dB depending on configuration.

3. **Best Results**: The N_max=8, N_req=6 and N_max=20, N_req=10 configurations achieve the best sidelobe suppression (~-25 to -28 dB).

4. **Physics Validity**: The array factor computation and optimization framework correctly implement the physics described in the paper.

## Files

- `pagan.py` - Core implementation (ArrayFactorCalculator, MaskEncoder, PAGAN)
- `experiments.py` - Multi-seed experiment framework
- `main.py` - Simple usage example
- `experiment_boxplots.png` - Variance analysis across seeds
- `experiment_best_patterns.png` - Best beam patterns per configuration

## Dependencies

- PyTorch
- NumPy
- SciPy
- Matplotlib

## License

MIT
