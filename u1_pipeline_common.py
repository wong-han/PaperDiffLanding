"""U1: shared utilities for the compact V11 fixed-point learning pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from z1_planner_diff_gem import ReducedMoreConfig


torch.set_default_dtype(torch.float64)

BASE_R = np.array([1.5, -0.5, -0.5])
BASE_V = np.array([-0.5, 0.1, 0.1])
BASE_ETA = np.deg2rad(np.array([10.0, -10.0]))


def sample_scene(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "seed": int(seed),
        "r_init": BASE_R + rng.normal(size=3) * 0.2,
        "v_init": BASE_V + rng.normal(size=3) * 0.2,
        "eta_init": BASE_ETA + rng.normal(size=2) * np.deg2rad(10.0),
        "environment": {
            "k_drag": 3.0,
            "H_scale": 8.4,
            "gust_alt_min": 0.5,
            "gust_alt_max": 1.0,
            "wind_y": 0.0,
            "wind_std": 0.0,
            "state_noise_std": np.zeros(13),
            "ctrl_noise_std": np.zeros(3),
        },
    }


def configure_scene(cfg: ReducedMoreConfig, scene: dict) -> None:
    cfg.update_init_state(scene["r_init"], scene["v_init"], scene["eta_init"])


def scene_context(scene: dict, *, like: torch.Tensor | None = None) -> torch.Tensor:
    values = np.concatenate((scene["r_init"], scene["v_init"], scene["eta_init"]))
    dtype = like.dtype if like is not None else torch.float64
    device = like.device if like is not None else None
    return torch.as_tensor(values, dtype=dtype, device=device)


def fuel_only_weights(cfg: ReducedMoreConfig, *, like: torch.Tensor | None = None):
    dtype = like.dtype if like is not None else torch.float64
    device = like.device if like is not None else None
    return (
        torch.zeros(cfg.K - 1, dtype=dtype, device=device),
        torch.zeros(cfg.K - 2, dtype=dtype, device=device),
    )


def fixed_attitude_weights(
    cfg: ReducedMoreConfig,
    angle_rate: float,
    angle_acc: float,
    *,
    like: torch.Tensor | None = None,
):
    dtype = like.dtype if like is not None else torch.float64
    device = like.device if like is not None else None
    return (
        torch.full((cfg.K - 1,), float(angle_rate), dtype=dtype, device=device),
        torch.full((cfg.K - 2,), float(angle_acc), dtype=dtype, device=device),
    )


def known_drag(X: torch.Tensor, environment: dict) -> torch.Tensor:
    alt = X[..., 1, :]
    vel = X[..., 4:7, :]
    k_drag = X.new_tensor(environment.get("k_drag", 0.0))
    h_scale = X.new_tensor(environment.get("H_scale", 8.4))
    wind_y = X.new_tensor(environment.get("wind_y", 0.0))
    wind = torch.zeros_like(vel)
    gust = ((alt > environment.get("gust_alt_min", 0.5))
            & (alt < environment.get("gust_alt_max", 1.0))).to(X.dtype)
    wind[..., 1, :] = wind_y * gust
    relative = vel - wind
    speed = torch.sqrt(torch.sum(relative.square(), dim=-2, keepdim=True) + 1e-12)
    density = torch.exp(-torch.clamp(alt, min=0.0) / max(float(h_scale), 1e-3))
    coefficient = k_drag * density * (1.0 + 0.5 * speed.squeeze(-2))
    return -coefficient.unsqueeze(-2) * speed * relative


def sample_force_at_nodes(force: torch.Tensor, tau: torch.Tensor, nodes: int) -> torch.Tensor:
    targets = torch.linspace(0.0, 1.0, nodes, dtype=force.dtype, device=force.device)
    right = torch.searchsorted(tau, targets).clamp(1, tau.numel() - 1)
    left = right - 1
    fraction = (targets - tau[left]) / torch.clamp(tau[right] - tau[left], min=1e-12)
    return force[:, left] + fraction.unsqueeze(0) * (force[:, right] - force[:, left])


def vector_rms(value: torch.Tensor) -> float:
    return torch.sqrt(torch.mean(torch.sum(value.square(), dim=-2))).item()


def closed_loop_metrics(result, sigma: torch.Tensor) -> dict[str, float]:
    final = result.y[:, -1]
    return {
        "position_error_m": torch.linalg.vector_norm(final[1:4]).item(),
        "velocity_error_mps": torch.linalg.vector_norm(final[4:7]).item(),
        "attitude_error_deg": np.rad2deg(torch.linalg.vector_norm(final[8:10]).item()),
        "rate_error_deg_s": np.rad2deg(torch.linalg.vector_norm(final[11:13]).item()),
        "term_pos_x": float(final[1].item()),
        "term_pos_y": float(final[2].item()),
        "term_pos_z": float(final[3].item()),
        "term_vel_x": float(final[4].item()),
        "term_vel_y": float(final[5].item()),
        "term_vel_z": float(final[6].item()),
        "term_pitch_deg": float(np.rad2deg(final[8].item())),
        "term_yaw_deg": float(np.rad2deg(final[9].item())),
        "term_rate_q_deg_s": float(np.rad2deg(final[11].item())),
        "term_rate_r_deg_s": float(np.rad2deg(final[12].item())),
        "fuel_kg": (result.y[0, 0] - result.y[0, -1]).item(),
        "flight_time_s": float(sigma.detach()),
        "max_gimbal_deg": np.rad2deg(torch.max(result.gimbal_angles).item()),
    }


def task_loss(X: torch.Tensor, result) -> torch.Tensor:
    final = result.y[:, -1]
    terminal = (
        torch.sum((final[1:4] / 0.003) ** 2)
        + torch.sum((final[4:7] / 0.01) ** 2)
        + torch.sum((final[8:10] / np.deg2rad(2.0)) ** 2)
        + torch.sum((final[11:13] / np.deg2rad(10.0)) ** 2)
    )
    reference = result.tracker.reference_state(result.tau)
    tracking = torch.mean(
        torch.sum(((result.y[1:4] - reference[1:4]) / 0.10) ** 2, dim=0)
        + torch.sum(((result.y[4:7] - reference[4:7]) / 0.10) ** 2, dim=0)
    )
    fuel = (result.y[0, 0] - result.y[0, -1]) / 0.4
    return terminal + 1.0 * tracking + 1.0 * fuel


def save_csv(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_json(value, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def load_dataset(path: str | Path) -> dict:
    data = torch.load(path, map_location="cpu", weights_only=False)
    if data.get("schema") != "v11_full_force_teacher_v2":
        raise RuntimeError("dataset is not a V11 full-force teacher dataset")
    return data
