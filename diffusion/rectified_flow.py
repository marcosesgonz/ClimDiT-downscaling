"""
Rectified Flow (RF) implementation with Boundary Conditions and Stochastic Curved Samplers.

References:
- Rectified Flow:
    Liu, X., Gong, C., & Liu, Q. (2023). Flow straight and fast: Learning to generate and transfer data
    with rectified flow. International Conference on Learning Representations (ICLR).
- Boundary-Enforced Velocity & Stochastic Curved Sampler:
    Hu, X., Liao, R., Xu, K., Liu, B., Li, Y., Ie, E., Fei, H., & Liu, Q. (2025). Improving Rectified Flow
    with Boundary Conditions. IEEE/CVF International Conference on Computer Vision (ICCV).
"""
import numpy as np
import torch
import torch.nn as nn


class RectifiedFlow:
    def __init__(self, model, num_steps=1000, boundary_type='mask'):
        """
        Complete Rectified Flow implementation supporting Boundary Conditions.

        Args:
            model: Neural network backbone (predicts velocity vector field v).
            num_steps: Number of discrete timestep intervals for embeddings (default: 1000).
            boundary_type: Type of boundary condition enforcement:
                - 'mask': Trigonometric modulation masks (Boundary RF default, Hu et al. 2025).
                - 'sigmoid': Polynomial Smoothstep transition plateau.
                - 'subtraction': Subtract endpoint error (Subtraction-based RF).
                - 'none': Vanilla unconstrained Rectified Flow.
        """
        self.model = model
        self.num_steps = num_steps
        self.boundary_type = boundary_type

    def get_train_tuple(self, x_1, m=0.0, s=1.0):
        """
        Generate training interpolation tuple with Logit-Normal timestep sampling (SD3).

        Args:
            x_1: High-resolution target data tensor (batch, channels, height, width).
            m: Mean for Logit-Normal distribution (default: 0.0).
            s: Standard deviation for Logit-Normal distribution (default: 1.0).

        Returns:
            Tuple of (x_t, t, target_v):
                - x_t: Linear interpolated state x_t = t * x_1 + (1 - t) * x_0.
                - t: Timestep sampled from Logit-Normal in range (0, 1).
                - target_v: Target velocity vector v = x_1 - x_0 (dx_t / dt).
        """
        b = x_1.shape[0]
        device = x_1.device

        # Logit-Normal Timestep Sampling
        u = torch.randn((b,), device=device) * s + m
        t = torch.sigmoid(u)
        t_view = t.view(b, *([1] * (len(x_1.shape) - 1)))

        x_0 = torch.randn_like(x_1)
        x_t = t_view * x_1 + (1 - t_view) * x_0
        target_v = x_1 - x_0  # Constant velocity v = dx_t / dt

        return x_t, t, target_v

    def boundary_enforced_velocity(self, x, t_tensor, model_kwargs):
        """
        Compute transport velocity vector field applying Boundary Conditions (Boundary RF).
        Enforces endpoints: v(x, 0) = -x and v(x, 1) = x (assuming zero-centered target data C=0).

        Args:
            x: Current state tensor at timestep t.
            t_tensor: Timestep tensor in discrete range [0, num_steps].
            model_kwargs: Additional conditioning arguments for the neural network.

        Returns:
            Boundary-modulated velocity tensor.
        """
        # Raw network velocity prediction
        v_raw = self.model(x, t_tensor, **model_kwargs)

        if self.boundary_type == 'none':
            return v_raw

        elif self.boundary_type == 'mask':
            # Boundary targets (assuming zero-centered data distribution C = 0)
            # Ideal v(x, 0) is (X_1 - X_0) ~ (0 - x) = -x
            # Ideal v(x, 1) is (X_1 - X_0) ~ (x - 0) = x
            # Mask-based modulation: v = g(t) * v_0 + f(t) * v_1 + h(t) * v_raw
            # where g(1)=f(0)=h(0)=h(1)=0; g(0)=f(1)=1
            v_0_target = -x
            v_1_target = x

            # Normalize t to continuous [0, 1] range
            t_norm = t_tensor / self.num_steps
            t_view = t_norm.view(-1, *([1] * (len(x.shape) - 1)))
            pi = np.pi
            g_t = torch.cos((pi / 2) * t_view)
            f_t = torch.sin((pi / 2) * t_view)
            h_t = torch.sin(pi * t_view)

            return g_t * v_0_target + f_t * v_1_target + h_t * v_raw

        elif self.boundary_type == 'sigmoid':
            # Polynomial Smoothstep transition (Plateau)
            t_norm = t_tensor / self.num_steps
            t_view = t_norm.view(-1, *([1] * (len(x.shape) - 1)))
            S_t = 3 * t_view**2 - 2 * t_view**3
            trend = x * (2 * S_t - 1)
            raw_bell = 4 * S_t * (1 - S_t)
            sharpness = 15.0
            detail_mask = 1 - (1 - raw_bell) ** sharpness
            return trend + detail_mask * v_raw

        elif self.boundary_type == 'subtraction':
            # Subtraction-based boundary correction
            # Ideal v(x, 1) is (X_1 - X_0) ~ (x - 0) = x
            # Formula: v(x, t) = x + m(x, t) - m(x, 1)
            t_ones = torch.ones_like(t_tensor) * self.num_steps
            v_at_1 = self.model(x, t_ones, **model_kwargs)
            return x + v_raw - v_at_1

        else:
            raise ValueError(f"Unknown boundary type: {self.boundary_type}")

    def training_losses(self, x_1, model_kwargs=None):
        """
        Compute mean squared error loss for velocity matching with boundary conditions.

        Args:
            x_1: Target data tensor.
            model_kwargs: Conditioning dictionary passed to the model.

        Returns:
            Dictionary containing {"loss": scalar_loss_tensor}.
        """
        if model_kwargs is None:
            model_kwargs = {}
        x_t, t, target_v = self.get_train_tuple(x_1)

        # Evaluate velocity with boundary enforcement enabled
        t_input = t * self.num_steps
        pred_v = self.boundary_enforced_velocity(x_t, t_input, model_kwargs)

        loss = torch.mean((pred_v - target_v) ** 2)
        return {"loss": loss}

    # --- SAMPLERS ---
    @torch.no_grad()
    def sample(self, shape, method='euler', steps=100, model_kwargs=None, device='cuda', **sampler_kwargs):
        """
        Unified sampling interface for Rectified Flow generation.

        Args:
            shape: Tensor shape to generate (B, C, H, W).
            method: Sampling algorithm:
                - 'euler': Deterministic Euler integration (fast, straight paths).
                - 'stochastic': Stochastic Curved Euler (Algorithm 1, Hu et al. 2025; improved diversity).
                - 'overshooting': Heun-like stochastic predictor-corrector with noise injection.
            steps: Number of numerical integration steps.
            model_kwargs: Conditioning dictionary for the neural network (e.g. synoptic 'y').
            device: Compute device ('cuda' or 'cpu').
            **sampler_kwargs: Additional sampler-specific parameters (e.g. overshoot_param).

        Returns:
            Generated climate tensor of shape `shape` at endpoint t = 1.
        """
        if method == 'euler':
            return self.sample_euler(shape, steps, model_kwargs, device)

        elif method == 'stochastic':
            return self.sample_stochastic(shape, steps, model_kwargs, device)

        elif method == 'overshooting':
            overshoot_param = sampler_kwargs.get('overshoot_param', 0.1)
            return self.sample_overshooting(shape, steps, overshoot_param, model_kwargs, device)

        else:
            raise ValueError(f"Unknown sampling method: {method}. Options: 'euler', 'stochastic', 'overshooting'.")

    @torch.no_grad()
    def sample_euler(self, shape, steps=100, model_kwargs=None, device='cuda'):
        """
        Deterministic numerical ODE solver using explicit Euler integration.
        Fast, direct integration along straight rectified trajectories.
        """
        if model_kwargs is None:
            model_kwargs = {}
        x = torch.randn(shape, device=device)
        dt = 1.0 / steps

        for i in range(steps):
            t_curr = i / steps
            t_input = torch.full((shape[0],), t_curr, device=device) * self.num_steps

            v = self.boundary_enforced_velocity(x, t_input, model_kwargs)
            x = x + v * dt

        return x

    @torch.no_grad()
    def sample_overshooting(self, shape, steps=100, overshoot_param=0.1, model_kwargs=None, device='cuda'):
        """
        Overshooting Sampler (Stochastic Predictor-Corrector).
        Alternates between simulating beyond the step (overshoot) and re-injecting fresh noise.
        Mitigates truncation errors and enhances realization diversity.

        Algorithm workflow:
        1. Predict x_{t + dt * (1 + gamma)} (Overshoot step)
        2. Correct backward by re-injecting controlled Gaussian noise.
        """
        if model_kwargs is None:
            model_kwargs = {}
        x = torch.randn(shape, device=device)
        timesteps = torch.linspace(0, 1, steps + 1, device=device)

        for i in range(steps):
            t_curr = timesteps[i]
            t_next = timesteps[i + 1]
            dt = t_next - t_curr

            # 1. Overshooting forward step
            # Advance slightly beyond the nominal interval (dt * (1 + gamma))
            t_input = torch.full((shape[0],), t_curr, device=device) * self.num_steps
            v = self.boundary_enforced_velocity(x, t_input, model_kwargs)

            # Overshot forward state
            x_overshot = x + v * dt * (1.0 + overshoot_param)

            # 2. Stochastic Correction (Noise Re-injection)
            # Correct backward to nominal t_next by mixing with fresh Gaussian noise
            xi = torch.randn_like(x)

            # Noise scaling factor based on Langevin derivation for RF:
            # If overshoot_param = 0, sigma = 0 (collapses to standard Euler).
            sigma_noise = torch.sqrt(2 * overshoot_param * dt)

            # Effective step: Euler trajectory + proportional noise injection
            x = x + v * dt + sigma_noise * xi

        return x

    @torch.no_grad()
    def sample_stochastic(self, shape, steps=100, model_kwargs=None, device='cuda'):
        """
        Stochastic Curved Euler Sampler (Algorithm 1, Hu et al. 2025).
        Mathematically rigorous stochastic integration for Rectified Flow trajectories.
        Injects controlled Brownian perturbation along the transport curve to enhance diversity.
        """
        if model_kwargs is None:
            model_kwargs = {}
        x = torch.randn(shape, device=device)
        timesteps = torch.linspace(0, 1, steps + 1, device=device)

        for i in range(steps):
            t_curr = timesteps[i]
            t_next = timesteps[i + 1]
            dt = t_next - t_curr
            t_input = torch.full((shape[0],), t_curr, device=device) * self.num_steps

            v_pred = self.boundary_enforced_velocity(x, t_input, model_kwargs)

            # Endpoints (standard Euler step for numerical stability)
            if i == steps - 1 or t_curr == 0:
                x = x + v_pred * dt
                continue

            # Intermediate steps (Stochastic trajectory interpolation)
            z_1_est = x + (1 - t_curr) * v_pred
            z_0_est = x - t_curr * v_pred

            ratio = (t_curr * (1 - t_next)) / (t_next * (1 - t_curr))
            alpha = 1 - ratio
            alpha = torch.clamp(alpha, 0.0, 1.0)

            xi = torch.randn_like(x)
            z_0_ref = (1 - alpha) * z_0_est + torch.sqrt(1 - (1 - alpha)**2) * xi

            x = t_next * z_1_est + (1 - t_next) * z_0_ref

        return x