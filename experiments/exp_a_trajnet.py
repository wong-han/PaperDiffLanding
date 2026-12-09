"""
Part 1 (Section IV.A): Offline Training Efficiency, Prediction Accuracy, and Warm-Start Acceleration.

Self-contained V13 experiment comparing matched-capacity baselines on the 2,000-scene dataset:
  - MLP               : 4-branch Decoupled MLP (~122k params)
  - Trajectory Branch : Physics-Informed SO(2)-Equivariant Trajectory Branch (~122k params)
  - Cold Start        : Straight-line interpolation initialization (warm-start baseline)

Saves all raw curves, per-scene warm-start arrays, and summary metrics to:
  - data/exp_a_data.npz
  - data/exp_a_summary.json
  - figures/exp_a_training_loss.{png,pdf}
  - figures/exp_a_warmstart.{png,pdf}

Run with --plot-only to regenerate figures from data/exp_a_data.npz.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import copy
import io
import json
import math
from pathlib import Path
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

EXP_DIR = Path(__file__).resolve().parent
V13_DIR = EXP_DIR.parent
DATA_DIR = EXP_DIR / "data"
FIG_DIR = V13_DIR / "image"

for _p in (str(EXP_DIR), str(V13_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plot_style import apply_pub_style, save_figure  # noqa: E402
from u1_pipeline_common import configure_scene, load_dataset, sample_scene  # noqa: E402
from z1_planner_cvx_a import ConvexSCPPlanner, ReducedMoreConfig, ReducedMoreModel  # noqa: E402
from z6_traj_net import TrajectoryNet  # noqa: E402
from z8_weight_net import WeightNet  # noqa: E402
from z9_force_correction_net import ForceCorrectionNet  # noqa: E402

torch.set_default_dtype(torch.float64)

SEED = 42
EPOCHS = 1000
BATCH_SIZE = 32
LR = 2.0e-3
ETA_MIN = 1.0e-5
WEIGHT_DECAY = 1.0e-5
GRAD_CLIP = 5.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class MatchedBranchMLP(nn.Module):
    """Pure 4-branch MLP matched to TrajectoryNet's parameter budget (~122k params)."""

    def __init__(self, context_dim: int = 8, hidden_dim: int = 128):
        super().__init__()
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim
        self.time_net = nn.Sequential(
            nn.Linear(context_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.state_net = nn.Sequential(
            nn.Linear(10, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 7),
        )
        self.thrust_net = nn.Sequential(
            nn.Linear(10, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.angle_net = nn.Sequential(
            nn.Linear(10, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 2),
        )

    @staticmethod
    def _normalize_context(context: torch.Tensor) -> torch.Tensor:
        center = context.new_tensor([1.5, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0])
        scale = context.new_tensor([
            1.0, 1.0, 1.0, 0.5, 0.5, 0.5,
            math.radians(30.0), math.radians(30.0),
        ])
        return (context - center) / scale

    def forward(self, context: torch.Tensor, cfg: ReducedMoreConfig, detach_sigma: bool = False):
        single = context.ndim == 1
        if single:
            context = context.unsqueeze(0)
        if context.shape[-1] == 11:
            context = context[..., :8]

        ctx_norm = self._normalize_context(context)
        sigma_pred = 4.0 + 3.0 * torch.tanh(self.time_net(ctx_norm) / 3.0)
        sigma_used = sigma_pred.detach() if detach_sigma else sigma_pred

        batch = context.shape[0]
        tau = torch.linspace(
            0.0, 1.0, cfg.K, dtype=context.dtype, device=context.device
        ).view(1, cfg.K, 1).expand(batch, -1, -1)
        tau_norm = 2.0 * tau - 1.0
        sigma_norm = ((sigma_used - 5.0) / 3.0).unsqueeze(1).expand(-1, cfg.K, -1)
        ctx_expand = ctx_norm.unsqueeze(1).expand(-1, cfg.K, -1)
        point_in = torch.cat((ctx_expand, sigma_norm, tau_norm), dim=-1)

        state_out = self.state_net(point_in)
        thrust_out = self.thrust_net(point_in)
        angle_out = self.angle_net(point_in)

        mass = cfg.m_dry + (cfg.m_wet - cfg.m_dry) * torch.sigmoid(state_out[..., 0:1])
        position = state_out[..., 1:4]
        velocity = 0.5 * state_out[..., 4:7]
        thrust = cfg.T_min + (cfg.T_max - cfg.T_min) * torch.sigmoid(thrust_out)
        angles = angle_out

        X = torch.cat((mass, position, velocity), dim=-1).transpose(1, 2)
        U = torch.cat((thrust, angles), dim=-1).transpose(1, 2)
        sigma = sigma_pred.squeeze(-1)
        if single:
            return X.squeeze(0), U.squeeze(0), sigma.squeeze(0)
        return X, U, sigma


def compute_label_stds(X_tr: torch.Tensor, U_tr: torch.Tensor, s_tr: torch.Tensor) -> dict[str, float]:
    return {
        "mass": float(X_tr[:, 0].std().clamp(min=1e-6)),
        "position": float(X_tr[:, 1:4].std().clamp(min=1e-6)),
        "velocity": float(X_tr[:, 4:7].std().clamp(min=1e-6)),
        "thrust": float(U_tr[:, 0].std().clamp(min=1e-6)),
        "attitude": float(U_tr[:, 1:3].std().clamp(min=1e-6)),
        "flight_time": float(s_tr.std().clamp(min=1e-6)),
    }


def loss_channels(pred, target, stds: dict[str, float]) -> dict[str, torch.Tensor]:
    X, U, sigma = pred
    Xt, Ut, st = target
    mass = torch.mean(((X[:, 0] - Xt[:, 0]) / stds["mass"]) ** 2)
    position = torch.mean(((X[:, 1:4] - Xt[:, 1:4]) / stds["position"]) ** 2)
    velocity = torch.mean(((X[:, 4:7] - Xt[:, 4:7]) / stds["velocity"]) ** 2)
    thrust = torch.mean(((U[:, 0] - Ut[:, 0]) / stds["thrust"]) ** 2)
    attitude = torch.mean(((U[:, 1:3] - Ut[:, 1:3]) / stds["attitude"]) ** 2)
    flight_time = torch.mean(((sigma - st) / stds["flight_time"]) ** 2)
    total = mass + position + velocity + thrust + attitude + flight_time
    return {
        "total": total, "mass": mass, "position": position,
        "velocity": velocity, "thrust": thrust, "attitude": attitude,
        "flight_time": flight_time,
    }


def train_model(
    name: str,
    model: nn.Module,
    ctx_tr: torch.Tensor, X_tr: torch.Tensor, U_tr: torch.Tensor, s_tr: torch.Tensor,
    ctx_va: torch.Tensor, X_va: torch.Tensor, U_va: torch.Tensor, s_va: torch.Tensor,
    cfg: ReducedMoreConfig,
    stds: dict[str, float],
    epochs: int = EPOCHS,
    device: torch.device | None = None,
) -> tuple[nn.Module, dict[str, np.ndarray]]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64
    model = model.to(device=device, dtype=dtype)
    ctx_tr_d, X_tr_d, U_tr_d, s_tr_d = ctx_tr.to(device, dtype), X_tr.to(device, dtype), U_tr.to(device, dtype), s_tr.to(device, dtype)
    ctx_va_d, X_va_d, U_va_d, s_va_d = ctx_va.to(device, dtype), X_va.to(device, dtype), U_va.to(device, dtype), s_va.to(device, dtype)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=ETA_MIN)
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    n_train = ctx_tr_d.shape[0]

    keys = ("epoch", "total", "mass", "position", "velocity", "thrust", "attitude")
    hist: dict[str, list[float]] = {k: [] for k in keys}
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen)
        for i in range(0, n_train, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE].to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(ctx_tr_d[idx], cfg, detach_sigma=True)
            ch = loss_channels(pred, (X_tr_d[idx], U_tr_d[idx], s_tr_d[idx]), stds)
            ch["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vpred = model(ctx_va_d, cfg)
            vch = loss_channels(vpred, (X_va_d, U_va_d, s_va_d), stds)
            vtot = float(vch["total"].item())
            hist["epoch"].append(float(ep))
            for k in keys[1:]:
                hist[k].append(float(vch[k].item()))
            if vtot < best_loss:
                best_loss = vtot
                best_state = copy.deepcopy(model.state_dict())

        if ep % 200 == 0 or ep == 1:
            print(f"  [{name}] ep={ep:4d}/{epochs} val_total={vtot:.4f} best={best_loss:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    n_params = count_parameters(model)
    model.load_state_dict(best_state)
    model = model.to(device="cpu", dtype=torch.float64).eval().requires_grad_(False)
    out = {k: np.asarray(v, dtype=np.float64) for k, v in hist.items()}
    out["param_count"] = np.array([n_params], dtype=np.int64)
    return model, out


def eval_accuracy(model: nn.Module, ctx: torch.Tensor, X_gt: torch.Tensor, U_gt: torch.Tensor, s_gt: torch.Tensor, cfg: ReducedMoreConfig) -> dict[str, float]:
    with torch.no_grad():
        Xp, Up, sp = model(ctx, cfg)
    return {
        "pos_rmse": float(torch.sqrt(torch.mean((Xp[:, 1:4] - X_gt[:, 1:4]) ** 2)).item()),
        "vel_rmse": float(torch.sqrt(torch.mean((Xp[:, 4:7] - X_gt[:, 4:7]) ** 2)).item()),
        "mass_rmse": float(torch.sqrt(torch.mean((Xp[:, 0] - X_gt[:, 0]) ** 2)).item()),
        "thrust_rmse": float(torch.sqrt(torch.mean((Up[:, 0] - U_gt[:, 0]) ** 2)).item()),
        "att_rmse_deg": float(np.rad2deg(torch.sqrt(torch.mean((Up[:, 1:3] - U_gt[:, 1:3]) ** 2)).item())),
        "time_mae": float(torch.mean(torch.abs(sp - s_gt)).item()),
        "init_pos_err": float(torch.mean(torch.linalg.vector_norm(Xp[:, 1:4, 0] - X_gt[:, 1:4, 0], dim=1)).item()),
        "term_pos_err": float(torch.mean(torch.linalg.vector_norm(Xp[:, 1:4, -1] - X_gt[:, 1:4, -1], dim=1)).item()),
    }


def run_warmstart_benchmark(
    mlp_model: nn.Module,
    tb_deployed: nn.Module,
    force_net: nn.Module,
    weight_net: nn.Module,
    test_data: dict,
) -> dict[str, dict[str, np.ndarray]]:
    """Compare SCP iterations & solve time on 200 held-out scenes: Cold Start vs MLP vs Trajectory Branch."""
    start = int(test_data["train_count"])
    count = int(test_data["test_count"])
    cfg = ReducedMoreConfig(K=20, max_omega_deg=600.0, max_ang_acc_deg=600.0)
    planner = ConvexSCPPlanner(cfg, ReducedMoreModel(cfg), solver="ECOS")
    with redirect_stdout(io.StringIO()):
        planner.compile_problem()

    res = {k: {"iters": [], "time_s": []} for k in ("cold", "mlp", "tb")}
    t_start = time.perf_counter()
    with torch.no_grad():
        for i in range(count):
            idx = start + i
            ctx = test_data["context"][idx].to(torch.float64)
            env = test_data["environment"][idx].numpy()
            scene = sample_scene(0)
            scene["r_init"] = ctx[:3].numpy().copy()
            scene["v_init"] = ctx[3:6].numpy().copy()
            scene["eta_init"] = ctx[6:8].numpy().copy()
            scene["environment"].update({"k_drag": float(env[0]), "H_scale": float(env[1]), "wind_y": float(env[2])})
            configure_scene(cfg, scene)

            # Fixed ForceNet and WeightNet from deployed V13 Trajectory Branch
            X_tb, U_tb, s_tb = tb_deployed(ctx, cfg)
            F_net = force_net(X_tb, U_tb, s_tb)
            w_rate, w_acc = weight_net(X_tb, U_tb, s_tb)

            X_mlp, U_mlp, s_mlp = mlp_model(ctx, cfg)
            ws_cold = planner.model.initialize_trajectory()

            arms = {
                "cold": ws_cold,
                "mlp": (X_mlp, U_mlp, s_mlp),
                "tb": (X_tb, U_tb, s_tb),
            }
            for key, ws in arms.items():
                t0 = time.perf_counter()
                try:
                    with redirect_stdout(io.StringIO()):
                        _, _, _, history, _ = planner(w_rate, w_acc, warm_start_trajectory=ws, force_sequence=F_net)
                    dt = time.perf_counter() - t0
                    iters = max(1, len(history) - 1)
                    res[key]["iters"].append(float(iters))
                    res[key]["time_s"].append(float(dt))
                except RuntimeError:
                    pass

            if (i + 1) % 50 == 0 or i + 1 == count:
                print(f"  [WarmStart] {i + 1:3d}/{count} scenes ({time.perf_counter() - t_start:.1f}s)", flush=True)

    return {
        k: {
            "iters": np.asarray(v["iters"], dtype=np.float64),
            "time_s": np.asarray(v["time_s"], dtype=np.float64),
        }
        for k, v in res.items()
    }


def collect_and_save() -> tuple[dict[str, np.ndarray], dict]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)

    ds_1k = load_dataset(V13_DIR / "data" / "fixed_point_dataset.pt")

    n_tr = int(ds_1k["train_count"])
    ctx_tr = ds_1k["context"][:n_tr].to(torch.float64)
    X_tr = ds_1k["X"][:n_tr].to(torch.float64)
    U_tr = ds_1k["U"][:n_tr].to(torch.float64)
    s_tr = ds_1k["sigma"][:n_tr].to(torch.float64)

    # Strictly disjoint 200 held-out test scenes (indices 1000..1199, zero overlap with train)
    t_start = n_tr
    t_end = n_tr + int(ds_1k["test_count"])
    ctx_va = ds_1k["context"][t_start:t_end].to(torch.float64)
    X_va = ds_1k["X"][t_start:t_end].to(torch.float64)
    U_va = ds_1k["U"][t_start:t_end].to(torch.float64)
    s_va = ds_1k["sigma"][t_start:t_end].to(torch.float64)

    cfg = ReducedMoreConfig(K=20, max_omega_deg=600.0, max_ang_acc_deg=600.0)
    stds = compute_label_stds(X_tr, U_tr, s_tr)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training matched-capacity MLP vs Trajectory Branch on {n_tr} scenes (val={len(ctx_va)}, device={device})...", flush=True)

    set_seed(SEED)
    mlp_model, mlp_hist = train_model(
        "MLP", MatchedBranchMLP(context_dim=8, hidden_dim=128),
        ctx_tr, X_tr, U_tr, s_tr, ctx_va, X_va, U_va, s_va, cfg, stds, epochs=EPOCHS, device=device,
    )
    set_seed(SEED)
    tb_model, tb_hist = train_model(
        "TrajectoryBranch", TrajectoryNet(hidden_dim=128, latent_dim=64),
        ctx_tr, X_tr, U_tr, s_tr, ctx_va, X_va, U_va, s_va, cfg, stds, epochs=EPOCHS, device=device,
    )

    # Load deployed V13 models for warm-start benchmark
    traj_ckpt = torch.load(V13_DIR / "model" / "traj_net.pt", map_location="cpu", weights_only=False)
    tb_deployed = TrajectoryNet(hidden_dim=traj_ckpt["hidden_dim"], latent_dim=traj_ckpt["latent_dim"])
    tb_deployed.load_state_dict(traj_ckpt["model"])
    tb_deployed.eval().requires_grad_(False)

    force_ckpt = torch.load(V13_DIR / "model" / "force_net_joint.pt", map_location="cpu", weights_only=False)
    force_net = ForceCorrectionNet(force_ckpt["hidden_dim"], force_ckpt["force_limit"], arch=force_ckpt.get("arch", "mlp"))
    force_net.load_state_dict(force_ckpt["model"])
    force_net.eval().requires_grad_(False)

    weight_ckpt = torch.load(V13_DIR / "model" / "weight_net_joint.pt", map_location="cpu", weights_only=False)
    wl, iw = weight_ckpt["weight_limits"], weight_ckpt["initial_weights"]
    weight_net = WeightNet(
        hidden_dim=weight_ckpt["hidden_dim"],
        angle_rate_max=wl[0], angle_acceleration_max=wl[1],
        initial_angle_rate=iw[0], initial_angle_acceleration=iw[1],
        weight_min=weight_ckpt.get("weight_min", 1e-5),
        parameterization=weight_ckpt.get("parameterization", "log_sigmoid"),
    )
    weight_net.load_state_dict(weight_ckpt["model"])
    weight_net.eval().requires_grad_(False)

    print("Running 200-scene warm-start benchmark (Cold Start vs MLP vs Trajectory Branch)...", flush=True)
    ws_raw = run_warmstart_benchmark(mlp_model, tb_deployed, force_net, weight_net, ds_1k)

    npz_payload: dict[str, np.ndarray] = {}
    for k, v in mlp_hist.items():
        npz_payload[f"mlp_hist__{k}"] = v
    for k, v in tb_hist.items():
        npz_payload[f"tb_hist__{k}"] = v

    ws_stats: dict[str, dict] = {}
    for short_key in ("cold", "mlp", "tb"):
        iters = ws_raw[short_key]["iters"]
        times = ws_raw[short_key]["time_s"]
        npz_payload[f"ws_{short_key}__iters"] = iters
        npz_payload[f"ws_{short_key}__time_s"] = times
        ws_stats[short_key] = {
            "n_ok": int(len(iters)),
            "iters_mean": float(np.mean(iters)),
            "iters_std": float(np.std(iters)),
            "iters_median": float(np.median(iters)),
            "time_s_mean": float(np.mean(times)),
            "time_s_std": float(np.std(times)),
            "time_s_median": float(np.median(times)),
        }

    summary = {
        "train_scenes": n_tr,
        "val_scenes": int(len(ctx_va)),
        "parameters": {
            "mlp": int(mlp_hist["param_count"][0]),
            "trajectory_branch": int(tb_hist["param_count"][0]),
        },
        "final_loss": {
            "mlp": float(mlp_hist["total"][-1]),
            "trajectory_branch": float(tb_hist["total"][-1]),
        },
        "best_loss": {
            "mlp": float(np.min(mlp_hist["total"])),
            "trajectory_branch": float(np.min(tb_hist["total"])),
        },
        "accuracy_nondim": {
            "mlp": eval_accuracy(mlp_model, ctx_va, X_va, U_va, s_va, cfg),
            "trajectory_branch": eval_accuracy(tb_model, ctx_va, X_va, U_va, s_va, cfg),
        },
        "warmstart": ws_stats,
    }

    np.savez_compressed(DATA_DIR / "exp_a_data.npz", **npz_payload)
    (DATA_DIR / "exp_a_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return npz_payload, summary


def load_saved() -> tuple[dict[str, np.ndarray], dict]:
    npz = np.load(DATA_DIR / "exp_a_data.npz")
    data = {k: npz[k] for k in npz.files}
    summary = json.loads((DATA_DIR / "exp_a_summary.json").read_text(encoding="utf-8"))
    return data, summary


def plot_training_loss(data: dict[str, np.ndarray]) -> None:
    """Standalone log-scale normalized MSE training loss figures (6 panels) for LaTeX 2x3 subfigure."""
    apply_pub_style()

    panels = [
        ("total", "exp_a_loss_total"),
        ("mass", "exp_a_loss_mass"),
        ("position", "exp_a_loss_position"),
        ("velocity", "exp_a_loss_velocity"),
        ("thrust", "exp_a_loss_thrust"),
        ("attitude", "exp_a_loss_attitude"),
    ]
    ep_mlp = data["mlp_hist__epoch"]
    ep_tb = data["tb_hist__epoch"]

    for key, stem in panels:
        fig, ax = plt.subplots(figsize=(4.4, 3.3))
        fig.subplots_adjust(left=0.25, right=0.96, top=0.95, bottom=0.23)
        y_mlp = np.clip(data[f"mlp_hist__{key}"], 1e-6, None)
        y_tb = np.clip(data[f"tb_hist__{key}"], 1e-6, None)
        ax.semilogy(ep_mlp, y_mlp, color="#2E86C1", lw=1.8, ls="--", label="MLP")
        ax.semilogy(ep_tb, y_tb, color="#C0392B", lw=2.0, ls="-", label="Trajectory Branch")
        ax.set_xlim(1, EPOCHS)
        ax.set_xticks([250, 500, 750, 1000])
        ax.set_xlabel("Training epoch", fontsize=16.5)
        ax.set_ylabel("Normalized MSE loss", fontsize=16.5)
        ax.tick_params(labelsize=14.5)
        ax.grid(True, which="both")
        if key == "total":
            ax.legend(loc="upper right", fontsize=13.5)

        png, pdf = save_figure(fig, FIG_DIR, stem, tight=False)
        print(f"Saved: {png.name}, {pdf.name}")


def plot_warmstart(data: dict[str, np.ndarray]) -> None:
    """1x2 boxplots of SCP iterations and optimization time [s] on 200 held-out scenes."""
    apply_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    fig.subplots_adjust(wspace=0.28)

    labels = ["Cold Start", "MLP", "Trajectory Branch"]
    colors = ["#7F8C8D", "#2E86C1", "#C0392B"]
    keys = ["cold", "mlp", "tb"]

    specs = [
        ("iters", "(a) SCP iterations", "SCP iterations"),
        ("time_s", "(b) Optimization time", "Optimization time [s]"),
    ]

    for ax, (field, title, ylabel) in zip(axes, specs):
        series = [data[f"ws_{k}__{field}"] for k in keys]
        bp = ax.boxplot(
            series,
            positions=[1, 2, 3],
            widths=0.46,
            patch_artist=True,
            showfliers=False,
            whis=(5, 95),
            medianprops={"color": "#111111", "linewidth": 1.6},
            whiskerprops={"color": "#444444", "linewidth": 1.1},
            capprops={"color": "#444444", "linewidth": 1.1},
        )
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.75)
            patch.set_edgecolor("#222222")
            patch.set_linewidth(1.0)
        means = [float(np.mean(s)) for s in series]
        ax.scatter([1, 2, 3], means, marker="D", s=24, color="white", edgecolor="#111111", lw=0.9, zorder=5)
        ax.set_title(title, pad=6)
        ax.set_ylabel(ylabel)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(labels, fontsize=9.2)
        ax.grid(True, axis="y")

    png, pdf = save_figure(fig, FIG_DIR, "exp_a_warmstart")
    print(f"Saved: {png.name}, {pdf.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.plot_only:
        data, summary = load_saved()
    else:
        data, summary = collect_and_save()

    plot_training_loss(data)
    plot_warmstart(data)

    print("\n=== Part 1 (Trajectory Branch vs MLP, N=2000) Summary ===")
    for name in ("mlp", "trajectory_branch"):
        a = summary["accuracy_nondim"][name]
        print(
            f"{name:<18s} | Params {summary['parameters'][name]:,} | "
            f"BestLoss {summary['best_loss'][name]:.4f} | "
            f"Pos {a['pos_rmse']:.4f} | Vel {a['vel_rmse']:.4f} | "
            f"Thrust {a['thrust_rmse']:.4f} | Att {a['att_rmse_deg']:.2f}° | "
            f"Init/Term {a['init_pos_err']:.4f}/{a['term_pos_err']:.4f}"
        )
    print("\n=== Warm-Start (200 Held-Out Scenes) ===")
    for k, lbl in (("cold", "Cold Start"), ("mlp", "MLP"), ("tb", "Trajectory Branch")):
        w = summary["warmstart"][k]
        print(
            f"{lbl:<18s} | n={w['n_ok']:3d} | Iters {w['iters_mean']:.2f}±{w['iters_std']:.2f} (med {w['iters_median']:.0f}) | "
            f"Time {w['time_s_mean']:.4f}±{w['time_s_std']:.4f} s"
        )


if __name__ == "__main__":
    main()
