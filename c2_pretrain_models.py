"""Supervised pretraining of TrajNet-SO2 and ForceCorrectionNet (V12)."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch

from u1_pipeline_common import load_dataset, save_json
from z1_planner_diff_gem import ReducedMoreConfig
from z6_traj_net import TrajectoryNet
from z9_force_correction_net import ForceCorrectionNet


torch.set_default_dtype(torch.float64)


def batches(indices: torch.Tensor, size: int, generator=None):
    if generator is not None:
        indices = indices[torch.randperm(indices.numel(), generator=generator)]
    for start in range(0, indices.numel(), size):
        yield indices[start:start + size]


def compute_label_stds(data: dict, train_idx: torch.Tensor) -> dict[str, float]:
    return {
        "mass": float(data["X"][train_idx, 0].std()),
        "position": float(data["X"][train_idx, 1:4].std()),
        "velocity": float(data["X"][train_idx, 4:7].std()),
        "thrust": float(data["U"][train_idx, 0].std()),
        "attitude": float(data["U"][train_idx, 1:3].std()),
        "flight_time": float(data["sigma"][train_idx].std()),
    }


def trajectory_loss(prediction, target, label_stds: dict[str, float]) -> torch.Tensor:
    """Training-set label-std normalized equal-weight 6-channel MSE."""
    X, U, sigma = prediction
    Xt, Ut, st = target
    return (
        torch.mean(((X[:, 0] - Xt[:, 0]) / label_stds["mass"]) ** 2)
        + torch.mean(((X[:, 1:4] - Xt[:, 1:4]) / label_stds["position"]) ** 2)
        + torch.mean(((X[:, 4:7] - Xt[:, 4:7]) / label_stds["velocity"]) ** 2)
        + torch.mean(((U[:, 0] - Ut[:, 0]) / label_stds["thrust"]) ** 2)
        + torch.mean(((U[:, 1:3] - Ut[:, 1:3]) / label_stds["attitude"]) ** 2)
        + torch.mean(((sigma - st) / label_stds["flight_time"]) ** 2)
    )


def train(args):
    torch.manual_seed(args.seed)
    data = load_dataset(args.dataset)
    cfg = ReducedMoreConfig(K=data["X"].shape[-1])
    train_idx = torch.arange(data["train_count"])
    val_idx = torch.arange(data["train_count"], len(data["context"]))
    if val_idx.numel() == 0:
        raise ValueError("teacher dataset must contain held-out scenes")

    label_stds = compute_label_stds(data, train_idx)
    generator = torch.Generator().manual_seed(args.seed)
    traj_history = []

    if args.freeze_traj_model:
        traj_ckpt = torch.load(args.freeze_traj_model, map_location="cpu", weights_only=False)
        traj = TrajectoryNet(hidden_dim=traj_ckpt["hidden_dim"], latent_dim=traj_ckpt.get("latent_dim", 64))
        traj.load_state_dict(traj_ckpt["model"])
        traj.eval().requires_grad_(False)
        print(f"loaded frozen TrajNet-SO2 from {args.freeze_traj_model}", flush=True)
    else:
        traj = TrajectoryNet(hidden_dim=args.traj_hidden_dim, latent_dim=args.latent_dim)
        optimizer = torch.optim.AdamW(traj.parameters(), lr=args.traj_lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.traj_epochs, eta_min=args.traj_eta_min
        )
        best, best_state = float("inf"), None
        for epoch in range(1, args.traj_epochs + 1):
            traj.train()
            train_total = 0.0
            for index in batches(train_idx, args.batch_size, generator):
                prediction = traj(
                    data["context"][index], cfg, sigma_override=None, detach_sigma=True
                )
                loss = trajectory_loss(
                    prediction,
                    (data["X"][index], data["U"][index], data["sigma"][index]),
                    label_stds,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(traj.parameters(), args.grad_clip)
                optimizer.step()
                train_total += float(loss.detach()) * index.numel()
            scheduler.step()
            traj.eval()
            with torch.no_grad():
                prediction = traj(data["context"][val_idx], cfg)
                val_loss = float(trajectory_loss(
                    prediction,
                    (data["X"][val_idx], data["U"][val_idx], data["sigma"][val_idx]),
                    label_stds,
                ))
            train_loss = train_total / train_idx.numel()
            traj_history.append({"epoch": epoch, "train": train_loss, "validation": val_loss})
            if val_loss < best:
                best, best_state = val_loss, copy.deepcopy(traj.state_dict())
            if epoch == 1 or epoch % args.log_every == 0 or epoch == args.traj_epochs:
                print(f"traj epoch={epoch:04d} train={train_loss:.6g} val={val_loss:.6g}", flush=True)
        traj.load_state_dict(best_state)
        traj.eval().requires_grad_(False)

    force = ForceCorrectionNet(args.force_hidden_dim, args.force_limit, arch=args.force_arch)
    optimizer = torch.optim.AdamW(force.parameters(), lr=args.force_lr, weight_decay=1e-5)
    best, best_state, force_history = float("inf"), None, []

    def force_loss(index):
        with torch.no_grad():
            Xp, Up, sp = traj(data["context"][index], cfg)
        prediction = force(Xp, Up, sp)
        return torch.mean(((prediction - data["force"][index]) / args.force_loss_scale) ** 2)

    for epoch in range(1, args.force_epochs + 1):
        force.train()
        train_total = 0.0
        for index in batches(train_idx, args.batch_size, generator):
            loss = force_loss(index)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(force.parameters(), args.grad_clip)
            optimizer.step()
            train_total += float(loss.detach()) * index.numel()
        force.eval()
        with torch.no_grad():
            val_loss = float(force_loss(val_idx))
        train_loss = train_total / train_idx.numel()
        force_history.append({"epoch": epoch, "train": train_loss, "validation": val_loss})
        if val_loss < best:
            best, best_state = val_loss, copy.deepcopy(force.state_dict())
        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.force_epochs:
            print(f"force epoch={epoch:04d} train={train_loss:.6g} val={val_loss:.6g}", flush=True)
    force.load_state_dict(best_state)

    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    if not args.freeze_traj_model:
        torch.save({
            "schema": "v12_traj_net_so2_v1",
            "architecture": "so2_equivariant_trajnet",
            "model": traj.state_dict(),
            "hidden_dim": args.traj_hidden_dim,
            "latent_dim": args.latent_dim,
            "label_stds": label_stds,
            "dataset": args.dataset,
        }, Path(args.model_dir) / "traj_net.pt")

    force_output = Path(args.force_output) if args.force_output else Path(args.model_dir) / "force_net_pretrained.pt"
    force_output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "schema": "v12_force_net_full_v1",
        "model": force.state_dict(),
        "arch": args.force_arch,
        "hidden_dim": args.force_hidden_dim,
        "force_limit": args.force_limit,
        "force_loss_scale": args.force_loss_scale,
        "dataset": args.dataset,
        "stage": "supervised",
        "target": "full_compensation",
    }, force_output)
    save_json({"label_stds": label_stds, "trajectory": traj_history, "force": force_history}, args.history)
    print(f"saved traj_net.pt and {force_output}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/fixed_point_dataset.pt")
    parser.add_argument("--model-dir", default="model")
    parser.add_argument("--freeze-traj-model", default=None)
    parser.add_argument("--force-output", default=None)
    parser.add_argument("--history", default="data/pretrain_history.json")
    parser.add_argument("--traj-epochs", type=int, default=1000)
    parser.add_argument("--force-epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--traj-hidden-dim", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--force-hidden-dim", type=int, default=64)
    parser.add_argument("--force-arch", choices=("conv1d", "mlp"), default="conv1d")
    parser.add_argument("--force-limit", type=float, default=8.0)
    parser.add_argument("--force-loss-scale", type=float, default=4.0)
    parser.add_argument("--traj-lr", type=float, default=2e-3)
    parser.add_argument("--traj-eta-min", type=float, default=1e-5)
    parser.add_argument("--force-lr", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
