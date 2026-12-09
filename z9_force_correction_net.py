"""Full force-compensation model (Conv1d with attitude derivatives + legacy MLP) for V11."""

from __future__ import annotations

import torch
import torch.nn as nn


class ForceCorrectionNet(nn.Module):
    """Predict the full aerodynamic plus attitude-maneuver compensation."""

    def __init__(
        self,
        hidden_dim: int = 64,
        force_limit: float = 8.0,
        arch: str = "conv1d",
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.force_limit = float(force_limit)
        self.arch = str(arch)
        if self.arch == "conv1d":
            self.net = nn.Sequential(
                nn.Conv1d(16, hidden_dim, kernel_size=3, padding=1), nn.Tanh(),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1), nn.Tanh(),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1), nn.Tanh(),
                nn.Conv1d(hidden_dim, 3, kernel_size=1),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        elif self.arch == "mlp":
            self.net = nn.Sequential(
                nn.Linear(11, hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, 3),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        else:
            raise ValueError(f"unsupported ForceCorrectionNet arch: {self.arch}")

    @staticmethod
    def _finite_diff(values: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        # values: (B, C, K), dt: (B, 1, 1)
        first = (values[:, :, 1:2] - values[:, :, 0:1]) / dt
        middle = (values[:, :, 2:] - values[:, :, :-2]) / (2.0 * dt)
        last = (values[:, :, -1:] - values[:, :, -2:-1]) / dt
        return torch.cat((first, middle, last), dim=2)

    @classmethod
    def _features_conv1d(cls, X: torch.Tensor, U: torch.Tensor, sigma: torch.Tensor):
        single = X.ndim == 2
        if single:
            X, U, sigma = X.unsqueeze(0), U.unsqueeze(0), sigma.reshape(1)
        batch, _, nodes = X.shape
        state_scale = X.new_tensor([4.0, 2.0, 1.0, 1.0, 1.0, 0.5, 0.5]).view(1, 7, 1)
        control_scale = X.new_tensor([8.0, 1.0, 1.0]).view(1, 3, 1)
        sigma_t = sigma.reshape(batch, 1, 1).clamp_min(1e-3)
        sigma_channel = (sigma_t / 6.0).expand(batch, 1, nodes)
        tau = torch.linspace(0.0, 1.0, nodes, dtype=X.dtype, device=X.device).view(1, 1, nodes).expand(batch, 1, nodes)
        dt = sigma_t / float(max(nodes - 1, 1))
        eta = U[:, 1:3, :]
        eta_dot = cls._finite_diff(eta, dt) / 1.5
        eta_ddot = cls._finite_diff(eta_dot * 1.5, dt) / 7.0
        features = torch.cat(
            (X / state_scale, U / control_scale, sigma_channel, tau, eta_dot, eta_ddot),
            dim=1,
        )
        return features, single

    @staticmethod
    def _features_mlp(X: torch.Tensor, U: torch.Tensor, sigma: torch.Tensor):
        single = X.ndim == 2
        if single:
            X, U, sigma = X.unsqueeze(0), U.unsqueeze(0), sigma.reshape(1)
        state_scale = X.new_tensor([4.0, 2.0, 1.0, 1.0, 1.0, 0.5, 0.5]).view(1, 7, 1)
        control_scale = X.new_tensor([8.0, 1.0, 1.0]).view(1, 3, 1)
        sigma_channel = sigma.reshape(-1, 1, 1) / 6.0 * torch.ones_like(X[:, :1])
        features = torch.cat((X / state_scale, U / control_scale, sigma_channel), dim=1)
        return features.transpose(1, 2), single

    def forward(self, X: torch.Tensor, U: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        if self.arch == "conv1d":
            features, single = self._features_conv1d(X, U, sigma)
            force = self.force_limit * torch.tanh(self.net(features))
        else:
            features, single = self._features_mlp(X, U, sigma)
            force = self.force_limit * torch.tanh(self.net(features)).transpose(1, 2)
        return force.squeeze(0) if single else force
