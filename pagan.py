"""
PAGAN: Physics-Aware Generative Adversarial Network for Sparse Antenna Array Synthesis

Implementation based on:
    "Design of Sparse Antenna Arrays Using the Physics-Aware Generative Adversarial Network"
    Wang et al., IEEE Transactions on Antennas and Propagation, Vol. 73, No. 9, September 2025

This module provides the core components for sparse antenna array synthesis:
    - ArrayFactorCalculator: Computes array factor from antenna configuration
    - MaskEncoder: Handles variable-length arrays via masking
    - PAGAN: Main synthesis framework using gradient-based optimization
"""

import torch
import torch.nn as nn
import numpy as np
import random
from scipy.signal.windows import chebwin
from typing import Tuple, Optional, Dict
from dataclasses import dataclass


def set_seed(seed: int) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ArrayFactorCalculator:
    """
    Computes the array factor for a linear antenna array.

    Based on Equation (1) from the paper:
        F_M(θ) = Σ(i=1 to M) r_i * exp(j * k * d_i * cos(θ))

    Where:
        r_i: excitation amplitude of element i
        d_i: position of element i (in wavelengths)
        k: wavenumber (2π/λ)
        θ: observation angle
    """

    @staticmethod
    def compute(
        r: torch.Tensor,
        d: torch.Tensor,
        theta: torch.Tensor,
        phi: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute the complex array factor.

        Args:
            r: (M,) excitation amplitudes
            d: (M,) element positions in wavelengths
            theta: (N,) observation angles in radians
            phi: (M,) optional phase shifts per element

        Returns:
            (N,) complex array factor values
        """
        k = 2 * np.pi  # wavenumber for λ=1

        # Phase from spatial positions: k * d_i * cos(θ)
        cos_theta = torch.cos(theta).unsqueeze(1)  # (N, 1)
        phase_spatial = k * cos_theta * d.unsqueeze(0)  # (N, M)

        # Add element phases if provided
        if phi is not None:
            phase_total = phase_spatial + phi.unsqueeze(0)
        else:
            phase_total = phase_spatial

        # Sum contributions: F(θ) = Σ r_i * exp(j * phase_i)
        af_complex = torch.sum(r.unsqueeze(0) * torch.exp(1j * phase_total), dim=1)
        return af_complex

    @staticmethod
    def amplitude(af_complex: torch.Tensor) -> torch.Tensor:
        """Compute amplitude: AF = |F_M(θ)|"""
        return torch.abs(af_complex)

    @staticmethod
    def amplitude_db(af_complex: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """Compute amplitude in dB, optionally normalized to peak."""
        af = torch.abs(af_complex)
        if normalize:
            af = af / (torch.max(af) + 1e-10)
        return 20 * torch.log10(af + 1e-10)


class MaskEncoder:
    """
    Handles variable-length arrays through encoding and masking.

    Based on Section II-D of the paper:
        - Sigmoid encoding constrains excitations to [0, 1.5]
        - Top-k selection creates sparse arrays
        - Masks maintain differentiability during optimization
    """

    @staticmethod
    def encode_excitations(r: torch.Tensor) -> torch.Tensor:
        """
        Equation (32): Sigmoid encoding to limit range to [0, 1.5].

        r_soft = 1.5 * sigmoid(r)
        """
        return 1.5 * torch.sigmoid(r)

    @staticmethod
    def create_mask(
        r_soft: torch.Tensor,
        n_required: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Create binary mask selecting top n_required elements.

        Args:
            r_soft: Encoded excitations
            n_required: Number of elements to keep

        Returns:
            mask: Binary mask (1 for selected, 0 otherwise)
            indices: Indices of selected elements
        """
        _, indices = torch.topk(r_soft, min(n_required, len(r_soft)))
        indices = indices.sort()[0]

        mask = torch.zeros_like(r_soft)
        mask[indices] = 1.0

        return mask, indices


def chebyshev_weights(n_elements: int, sll_db: float = 25.0) -> np.ndarray:
    """
    Generate Dolph-Chebyshev weights for sidelobe suppression.

    Args:
        n_elements: Number of array elements
        sll_db: Desired sidelobe level in dB (positive value)

    Returns:
        Normalized excitation weights
    """
    weights = chebwin(n_elements, at=sll_db)
    return weights / np.max(weights)


def compute_sll(af_db: np.ndarray, theta_deg: np.ndarray, mainlobe_width: float = 40) -> float:
    """
    Compute sidelobe level (SLL) from beam pattern.

    Args:
        af_db: Array factor in dB
        theta_deg: Angles in degrees
        mainlobe_width: Width to exclude around mainlobe peak

    Returns:
        Maximum sidelobe level in dB
    """
    peak_idx = np.argmax(af_db)
    peak_theta = theta_deg[peak_idx]

    sidelobe_mask = np.abs(theta_deg - peak_theta) > mainlobe_width / 2

    if np.any(sidelobe_mask):
        return float(np.max(af_db[sidelobe_mask]))
    return -np.inf


@dataclass
class SynthesisResult:
    """Results from sparse array synthesis."""
    r: np.ndarray           # Excitation amplitudes
    d: np.ndarray           # Element positions (wavelengths)
    phi: np.ndarray         # Phase shifts (radians)
    n_elements: int         # Number of elements
    mse: float              # Mean squared error vs target
    sll: float              # Sidelobe level (dB)
    max_error_db: float     # Maximum point-wise error (dB)
    loss_history: list      # Training loss history


class PAGAN:
    """
    Physics-Aware Generative Adversarial Network for sparse array synthesis.

    This implements the core optimization from the paper:
        1. Initialize random excitations and positions
        2. Apply masking to enforce sparsity
        3. Optimize via gradient descent to match target pattern

    The "GAN" aspect is simplified: we directly optimize the generator
    (array parameters) to minimize pattern matching error.
    """

    def __init__(
        self,
        n_max: int = 20,
        theta_samples: int = 1000,
        device: Optional[torch.device] = None
    ):
        """
        Initialize PAGAN synthesizer.

        Args:
            n_max: Maximum number of antenna elements
            theta_samples: Number of angle samples for pattern
            device: Torch device (defaults to CPU)
        """
        self.n_max = n_max
        self.theta_samples = theta_samples
        self.device = device or torch.device('cpu')

        # Observation angles: 0 to π (excluding endpoints for numerical stability)
        self.theta = torch.linspace(0.001, np.pi - 0.001, theta_samples, device=self.device)
        self.theta_deg = self.theta.cpu().numpy() * 180 / np.pi

        self.af_calc = ArrayFactorCalculator()
        self.mask_encoder = MaskEncoder()

    def synthesize(
        self,
        target_pattern: torch.Tensor,
        n_required: int,
        num_iterations: int = 3000,
        learning_rate: float = 0.015,
        seed: Optional[int] = None,
        verbose: bool = True
    ) -> SynthesisResult:
        """
        Synthesize a sparse array to match the target beam pattern.

        Args:
            target_pattern: (theta_samples,) desired beam pattern amplitude
            n_required: Number of elements in sparse array
            num_iterations: Optimization iterations
            learning_rate: Adam optimizer learning rate
            seed: Random seed for reproducibility
            verbose: Print progress

        Returns:
            SynthesisResult with optimized array configuration
        """
        if seed is not None:
            set_seed(seed)

        target_pattern = target_pattern.to(self.device)
        target_norm = target_pattern / (torch.max(target_pattern) + 1e-10)

        # Initialize learnable parameters
        r_raw = nn.Parameter(torch.randn(self.n_max, device=self.device) * 0.5)
        d_raw = nn.Parameter(torch.rand(self.n_max, device=self.device) * 0.3 + 0.3)
        phi_raw = nn.Parameter(torch.zeros(self.n_max, device=self.device))

        optimizer = torch.optim.Adam([r_raw, d_raw, phi_raw], lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_iterations, eta_min=1e-5
        )

        best_loss = float('inf')
        best_state = None
        loss_history = []

        for iteration in range(num_iterations):
            optimizer.zero_grad()

            # Encode excitations and create mask
            r_soft = self.mask_encoder.encode_excitations(r_raw)
            mask, indices = self.mask_encoder.create_mask(r_soft, n_required)
            r_masked = r_soft * mask

            # Ensure positions are positive and increasing
            d_positive = torch.abs(d_raw)
            d_sorted = torch.cumsum(d_positive, dim=0)
            d_masked = d_sorted * mask

            # Phase shifts
            phi = phi_raw * mask

            # Compute array factor
            af_complex = self.af_calc.compute(r_masked, d_masked, self.theta, phi)
            af_pred = self.af_calc.amplitude(af_complex)
            af_pred_norm = af_pred / (torch.max(af_pred) + 1e-10)

            # MSE loss
            loss = torch.mean((af_pred_norm - target_norm) ** 2)

            # Regularization: encourage similar magnitudes for active elements
            active_r = r_masked[indices]
            if len(active_r) > 1:
                loss = loss + 0.01 * torch.var(active_r)

            loss_history.append(loss.item())
            loss.backward()
            optimizer.step()
            scheduler.step()

            # Track best result
            if loss.item() < best_loss:
                best_loss = loss.item()
                best_state = {
                    'r_masked': r_masked.detach().clone(),
                    'd_masked': d_masked.detach().clone(),
                    'phi': phi.detach().clone(),
                    'indices': indices.detach().clone()
                }

            if verbose and (iteration + 1) % 500 == 0:
                print(f"Iteration {iteration+1}/{num_iterations}, Loss: {loss.item():.6f}")

        # Extract final sparse array
        indices = best_state['indices']
        r_final = best_state['r_masked'][indices].cpu().numpy()
        d_final = best_state['d_masked'][indices].cpu().numpy()
        phi_final = best_state['phi'][indices].cpu().numpy()

        # Compute final metrics
        r_tensor = torch.tensor(r_final, dtype=torch.float32, device=self.device)
        d_tensor = torch.tensor(d_final, dtype=torch.float32, device=self.device)
        phi_tensor = torch.tensor(phi_final, dtype=torch.float32, device=self.device)

        af_final = self.af_calc.compute(r_tensor, d_tensor, self.theta, phi_tensor)
        af_final_norm = self.af_calc.amplitude(af_final) / torch.max(self.af_calc.amplitude(af_final))
        af_final_db = self.af_calc.amplitude_db(af_final).cpu().numpy()

        mse = torch.mean((af_final_norm - target_norm) ** 2).item()
        max_error = torch.max(torch.abs(af_final_norm - target_norm)).item()
        max_error_db = 10 * np.log10(max_error + 1e-10)
        sll = compute_sll(af_final_db, self.theta_deg)

        return SynthesisResult(
            r=r_final,
            d=d_final,
            phi=phi_final,
            n_elements=n_required,
            mse=mse,
            sll=sll,
            max_error_db=max_error_db,
            loss_history=loss_history
        )

    def create_chebyshev_target(self, n_elements: int, spacing: float = 0.5, sll_db: float = 25.0) -> torch.Tensor:
        """
        Create a Chebyshev-weighted target pattern.

        Args:
            n_elements: Number of elements in target array
            spacing: Element spacing in wavelengths
            sll_db: Sidelobe level in dB

        Returns:
            Target pattern amplitude
        """
        weights = chebyshev_weights(n_elements, sll_db)
        r = torch.tensor(weights, dtype=torch.float32, device=self.device)
        d = torch.arange(n_elements, dtype=torch.float32, device=self.device) * spacing

        af = self.af_calc.compute(r, d, self.theta)
        return self.af_calc.amplitude(af)
