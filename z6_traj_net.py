"""SO(2) rotationally equivariant ZEM/ZEV + TFC trajectory network (V12)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from z1_planner_diff_gem import ReducedMoreConfig

torch.set_default_dtype(torch.float64)


class SO2EquivariantTrajNet(nn.Module):
    """Physics-informed SO(2)-equivariant ZEM/ZEV + TFC trajectory network.

    Exploits exact SO(2) rotational symmetry around the vertical gravity axis
    (inertial x-axis) together with four physically decoupled pointwise Tanh
    branches and exact endpoint hard constraints:
      1. time_net   : flight time predictor from 7-D canonical initial state.
      2. g_nn       : 7-D canonical state residual (mass, pos, vel) around ZEM/ZEV.
      3. thrust_net : bounded thrust magnitude predictor in [T_min, T_max].
      4. angle_net  : canonical attitude residual around linear TFC baseline.
    """

    architecture = "so2_equivariant_trajnet"

    def __init__(self, hidden_dim: int = 128, latent_dim: int = 64):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.time_net = nn.Sequential(
            nn.Linear(7, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 1),
        )
        self.g_nn = self._pointwise_branch(9, 7)
        self.thrust_net = self._pointwise_branch(9, 1)
        self.angle_net = self._pointwise_branch(9, 2)
        self.reset_parameters()

    def _pointwise_branch(self, input_dim: int, output_dim: int) -> nn.Sequential:
        h = self.hidden_dim
        return nn.Sequential(
            nn.Linear(input_dim, h),
            nn.Tanh(),
            nn.Linear(h, h),
            nn.Tanh(),
            nn.Linear(h, h),
            nn.Tanh(),
            nn.Linear(h, output_dim),
        )

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                module.reset_parameters()
        with torch.no_grad():
            self.time_net[-1].bias.fill_(0.5)
            self.thrust_net[-1].bias.zero_()
            self.g_nn[-1].weight.zero_()
            self.g_nn[-1].bias.zero_()
            self.angle_net[-1].weight.zero_()
            self.angle_net[-1].bias.zero_()

    @staticmethod
    def _normalize_context(context: torch.Tensor) -> torch.Tensor:
        center = context.new_tensor([1.5, 0.7, -0.5, 0.0, 0.0, 0.0, 0.0])
        scale = context.new_tensor([
            1.0, 0.5, 0.5, 0.5, 0.5,
            math.radians(30.0), math.radians(30.0),
        ])
        return (context - center) / scale

    @staticmethod
    def zem_zev_baseline(
        r0: torch.Tensor,
        v0: torch.Tensor,
        sigma: torch.Tensor,
        tau: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Closed-form cubic ZEM/ZEV powered-descent polynomial."""
        remaining = sigma.unsqueeze(1) * (1.0 - tau)
        sig_sq = sigma.unsqueeze(1) ** 2
        sig_cb = sigma.unsqueeze(1) ** 3
        c2 = 3.0 * r0 / sig_sq + v0 / sigma.unsqueeze(1)
        c3 = 2.0 * r0 / sig_cb + v0 / sig_sq
        position = c2 * (remaining ** 2) - c3 * (remaining ** 3)
        velocity = -2.0 * c2 * remaining + 3.0 * c3 * (remaining ** 2)
        return position, velocity

    @staticmethod
    def _sigma_tensor(value: Any, context: torch.Tensor) -> torch.Tensor:
        sigma = torch.as_tensor(value, dtype=context.dtype, device=context.device)
        if sigma.ndim == 0:
            sigma = sigma.reshape(1, 1)
        elif sigma.ndim == 1:
            sigma = sigma.unsqueeze(-1)
        return sigma

    def forward(
        self,
        context: torch.Tensor,
        cfg: ReducedMoreConfig,
        sigma_override=None,
        detach_sigma: bool = False,
    ):
        single = context.ndim == 1
        if single:
            context = context.unsqueeze(0)
        if context.shape[-1] == 11:
            context = context[..., :8]
        if context.shape[-1] != 8:
            raise ValueError(f"expected 8-D context, got shape {tuple(context.shape)}")

        r0 = context[:, 0:3]
        v0 = context[:, 3:6]
        eta0 = context[:, 6:8]

        # 1. Rotate into canonical SO(2) downrange frame (r0_c_z == 0, r0_c_y >= 0)
        rho0 = torch.sqrt(r0[:, 1:2] ** 2 + r0[:, 2:3] ** 2)
        valid = rho0 > 1e-8
        cos_p = torch.where(valid, r0[:, 1:2] / rho0.clamp(min=1e-8), torch.ones_like(rho0))
        sin_p = torch.where(valid, r0[:, 2:3] / rho0.clamp(min=1e-8), torch.zeros_like(rho0))

        r0_c = torch.cat((r0[:, 0:1], rho0, torch.zeros_like(rho0)), dim=-1)
        v0_c = torch.cat((
            v0[:, 0:1],
            v0[:, 1:2] * cos_p + v0[:, 2:3] * sin_p,
            -v0[:, 1:2] * sin_p + v0[:, 2:3] * cos_p,
        ), dim=-1)

        th0, ps0 = eta0[:, 0:1], eta0[:, 1:2]
        u0_x = torch.cos(ps0) * torch.cos(th0)
        u0_y = torch.sin(ps0) * torch.cos(th0)
        u0_z = -torch.sin(th0)
        u0_c_x = u0_x
        u0_c_y = u0_y * cos_p + u0_z * sin_p
        u0_c_z = -u0_y * sin_p + u0_z * cos_p
        th0_c = torch.atan2(-u0_c_z, torch.sqrt(u0_c_x ** 2 + u0_c_y ** 2 + 1e-12))
        ps0_c = torch.atan2(u0_c_y, u0_c_x)
        eta0_c = torch.cat((th0_c, ps0_c), dim=-1)

        # 2. Canonical 7-D context -> time & 3 trajectory branches
        ctx_c = torch.cat((r0_c[:, 0:2], v0_c, eta0_c), dim=-1)
        ctx_c_norm = self._normalize_context(ctx_c)
        sigma_pred = 4.0 + 3.0 * torch.tanh(self.time_net(ctx_c_norm) / 3.0)
        if sigma_override is not None:
            sigma_used = self._sigma_tensor(sigma_override, context)
        else:
            sigma_used = sigma_pred.detach() if detach_sigma else sigma_pred

        batch = context.shape[0]
        tau = torch.linspace(
            0.0, 1.0, cfg.K, dtype=context.dtype, device=context.device
        ).view(1, cfg.K, 1).expand(batch, -1, -1)
        tau_norm = 2.0 * tau - 1.0
        sigma_norm = ((sigma_used - 5.0) / 3.0).unsqueeze(1).expand(-1, cfg.K, -1)
        ctx_expand = ctx_c_norm.unsqueeze(1).expand(-1, cfg.K, -1)
        point_in = torch.cat((ctx_expand, sigma_norm, tau_norm), dim=-1)

        g_out = self.g_nn(point_in)
        thrust_out = self.thrust_net(point_in)
        angle_out = self.angle_net(point_in)

        # 3. Canonical ZEM/ZEV + TFC physics baselines & endpoint gate
        pos_c, vel_c = self.zem_zev_baseline(r0_c.unsqueeze(1), v0_c.unsqueeze(1), sigma_used, tau)
        gate = 4.0 * tau * (1.0 - tau)
        pos_c = pos_c + gate * g_out[..., 1:4]
        vel_c = vel_c + gate * g_out[..., 4:7]
        mass_base = cfg.m_wet + tau * (cfg.m_dry - cfg.m_wet) * 0.20
        mass = mass_base + tau * g_out[..., 0:1]
        thrust = cfg.T_min + (cfg.T_max - cfg.T_min) * torch.sigmoid(thrust_out)
        angles_c = (1.0 - tau) * eta0_c.unsqueeze(1) + gate * angle_out

        # 4. Inverse SO(2) rotation back to inertial frame
        c = cos_p.unsqueeze(1)
        s = sin_p.unsqueeze(1)
        position = torch.cat((
            pos_c[..., 0:1],
            pos_c[..., 1:2] * c - pos_c[..., 2:3] * s,
            pos_c[..., 1:2] * s + pos_c[..., 2:3] * c,
        ), dim=-1)
        velocity = torch.cat((
            vel_c[..., 0:1],
            vel_c[..., 1:2] * c - vel_c[..., 2:3] * s,
            vel_c[..., 1:2] * s + vel_c[..., 2:3] * c,
        ), dim=-1)

        th_c, ps_c = angles_c[..., 0:1], angles_c[..., 1:2]
        u_c_x = torch.cos(ps_c) * torch.cos(th_c)
        u_c_y = torch.sin(ps_c) * torch.cos(th_c)
        u_c_z = -torch.sin(th_c)
        u_x = u_c_x
        u_y = u_c_y * c - u_c_z * s
        u_z = u_c_y * s + u_c_z * c
        theta = torch.atan2(-u_z, torch.sqrt(u_x ** 2 + u_y ** 2 + 1e-12))
        psi = torch.atan2(u_y, u_x)
        angles = torch.cat((theta, psi), dim=-1)

        X = torch.cat((mass, position, velocity), dim=-1).transpose(1, 2)
        U = torch.cat((thrust, angles), dim=-1).transpose(1, 2)
        sigma = sigma_pred.squeeze(-1)

        if single:
            return X.squeeze(0), U.squeeze(0), sigma.squeeze(0)
        return X, U, sigma


TrajectoryNet = SO2EquivariantTrajNet
