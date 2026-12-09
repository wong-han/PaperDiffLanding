"""Time-varying attitude smoothness weights predicted from the nominal plan."""

from __future__ import annotations

import math
import torch
import torch.nn as nn


class WeightNet(nn.Module):
    """Predict bounded nonnegative angle-rate and angle-acceleration weights."""

    def __init__(
        self,
        hidden_dim: int = 64,
        angle_rate_max: float = 0.2,
        angle_acceleration_max: float = 0.5,
        initial_angle_rate: float = 0.01,
        initial_angle_acceleration: float = 0.01,
        weight_min: float = 1e-5,
        parameterization: str = "log_sigmoid",
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.weight_min = float(weight_min)
        self.parameterization = str(parameterization)
        if self.parameterization not in ("sigmoid", "log_sigmoid"):
            raise ValueError(f"unsupported parameterization: {self.parameterization}")
        self.weight_limits = (
            float(angle_rate_max),
            float(angle_acceleration_max),
        )
        initial = (
            float(initial_angle_rate),
            float(initial_angle_acceleration),
        )
        if any(limit <= 0.0 for limit in self.weight_limits):
            raise ValueError("weight limits must be positive")
        if self.parameterization == "log_sigmoid":
            if self.weight_min <= 0.0:
                raise ValueError("weight_min must be positive for log_sigmoid")
            if any(not self.weight_min < value < limit for value, limit in zip(initial, self.weight_limits)):
                raise ValueError("initial weights must lie strictly inside (weight_min, weight_limit)")
        elif any(not 0.0 < value < limit for value, limit in zip(initial, self.weight_limits)):
            raise ValueError("initial weights must lie strictly inside their bounds")

        self.encoder = nn.Sequential(
            nn.Linear(11, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        )
        self.rate_head = nn.Linear(hidden_dim, 1)
        self.acceleration_head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.rate_head.weight)
        nn.init.zeros_(self.acceleration_head.weight)
        with torch.no_grad():
            self.rate_head.bias.fill_(
                self._logit(self._initial_fraction(initial[0], self.weight_limits[0]))
            )
            self.acceleration_head.bias.fill_(
                self._logit(self._initial_fraction(initial[1], self.weight_limits[1]))
            )

    def _initial_fraction(self, initial: float, limit: float) -> float:
        if self.parameterization == "log_sigmoid":
            return math.log(initial / self.weight_min) / math.log(limit / self.weight_min)
        return initial / limit

    def _map_weights(self, logits: torch.Tensor, limit: float) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        if self.parameterization == "log_sigmoid":
            log_min = math.log(self.weight_min)
            log_span = math.log(limit) - log_min
            return torch.exp(log_min + prob * log_span)
        return limit * prob

    @staticmethod
    def _logit(probability: float) -> float:
        return float(torch.logit(torch.tensor(probability, dtype=torch.float64)))

    @staticmethod
    def _features(X: torch.Tensor, U: torch.Tensor, sigma: torch.Tensor):
        single = X.ndim == 2
        if single:
            X, U, sigma = X.unsqueeze(0), U.unsqueeze(0), sigma.reshape(1)
        state_scale = X.new_tensor([4.0, 2.0, 1.0, 1.0, 1.0, 0.5, 0.5]).view(1, 7, 1)
        control_scale = X.new_tensor([8.0, 1.0, 1.0]).view(1, 3, 1)
        sigma_channel = sigma.reshape(-1, 1, 1) / 6.0 * torch.ones_like(X[:, :1])
        features = torch.cat((X / state_scale, U / control_scale, sigma_channel), dim=1)
        return features.transpose(1, 2), single

    def forward(self, X: torch.Tensor, U: torch.Tensor, sigma: torch.Tensor):
        features, single = self._features(X, U, sigma)
        encoded = self.encoder(features)
        edge = 0.5 * (encoded[:, :-1] + encoded[:, 1:])
        angle_rate = self._map_weights(self.rate_head(edge).squeeze(-1), self.weight_limits[0])
        acceleration = (encoded[:, :-2] + encoded[:, 1:-1] + encoded[:, 2:]) / 3.0
        acceleration_weight = self._map_weights(
            self.acceleration_head(acceleration).squeeze(-1), self.weight_limits[1]
        )
        if single:
            return angle_rate[0], acceleration_weight[0]
        return angle_rate, acceleration_weight
