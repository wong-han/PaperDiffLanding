"""Jointly train WeightNet and fine-tune ForceCorrectionNet with closed-loop gradients."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import copy
import gc
import io
import multiprocessing as mp
import os
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from u1_pipeline_common import (
    closed_loop_metrics, configure_scene, load_dataset, sample_scene, save_json, task_loss,
)
from z1_planner_diff_gem import DifferentiableSCPPlanner, ReducedMoreConfig, ReducedMoreModel
from z3_sim_env_diff import Rocket6DoFDiff, simulate_tracking
from z6_traj_net import TrajectoryNet
from z8_weight_net import WeightNet
from z9_force_correction_net import ForceCorrectionNet


torch.set_default_dtype(torch.float64)
_WORKER: dict = {}


def _parse_fixed_weights(spec: str | None, nodes: int):
    if not spec:
        return None
    parts = [float(v.strip()) for v in spec.split(",")]
    if len(parts) != 2:
        raise ValueError("--fixed-weights must have 2 comma-separated floats: angle_rate,angle_acc")
    return (
        torch.full((nodes - 1,), parts[0], dtype=torch.float64),
        torch.full((nodes - 2,), parts[1], dtype=torch.float64),
    )


def build_weight_net(args) -> WeightNet:
    init_path = getattr(args, "init_weight_model", None)
    if init_path:
        ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
        limits = ckpt["weight_limits"]
        init_w = ckpt.get("initial_weights", [args.initial_angle_rate, args.initial_angle_acceleration])
        net = WeightNet(
            hidden_dim=ckpt["hidden_dim"],
            angle_rate_max=limits[0],
            angle_acceleration_max=limits[1],
            initial_angle_rate=init_w[0],
            initial_angle_acceleration=init_w[1],
            weight_min=ckpt.get("weight_min", args.weight_min),
            parameterization=ckpt.get("parameterization", args.parameterization),
        )
        net.load_state_dict(ckpt["model"])
        return net
    return WeightNet(
        hidden_dim=args.hidden_dim,
        angle_rate_max=args.angle_rate_max,
        angle_acceleration_max=args.angle_acceleration_max,
        initial_angle_rate=args.initial_angle_rate,
        initial_angle_acceleration=args.initial_angle_acceleration,
        weight_min=args.weight_min,
        parameterization=args.parameterization,
    )


def load_pretrained_models(args, finetune_force: bool):
    traj_checkpoint = torch.load(args.traj_model, map_location="cpu", weights_only=False)
    force_checkpoint = torch.load(args.force_model, map_location="cpu", weights_only=False)
    traj = TrajectoryNet(
        hidden_dim=traj_checkpoint["hidden_dim"], latent_dim=traj_checkpoint["latent_dim"]
    )
    traj.load_state_dict(traj_checkpoint["model"])
    force = ForceCorrectionNet(
        force_checkpoint["hidden_dim"],
        force_checkpoint["force_limit"],
        arch=force_checkpoint.get("arch", "mlp"),
    )
    force.load_state_dict(force_checkpoint["model"])
    traj.eval().requires_grad_(False)
    if finetune_force:
        force.train().requires_grad_(True)
    else:
        force.eval().requires_grad_(False)
    return traj, force, force_checkpoint


def _initialize_worker(config: dict, initialization_lock) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    try:
        from threadpoolctl import threadpool_limits
        _WORKER["thread_limiter"] = threadpool_limits(limits=1)
    except ImportError:
        pass

    # CvxpyLayer canonicalization has a large temporary sparse-memory peak.
    # Serialize only worker initialization; scene solves remain fully parallel.
    with initialization_lock:
        args = SimpleNamespace(**config)
        data = load_dataset(args.dataset)
        traj, force, _ = load_pretrained_models(args, args.finetune_force)
        cfg = ReducedMoreConfig(K=data["X"].shape[-1])
        _WORKER.update({
            "args": args,
            "data": data,
            "traj": traj,
            "force": force,
            "cfg": cfg,
            "planner": DifferentiableSCPPlanner(cfg, ReducedMoreModel(cfg)),
            "weight_net": build_weight_net(args),
        })


def _extract_gradients(module: torch.nn.Module) -> list[np.ndarray]:
    gradients = [
        np.zeros(tuple(parameter.shape), dtype=np.float64)
        if parameter.grad is None else parameter.grad.detach().cpu().numpy().copy()
        for parameter in module.parameters()
    ]
    if not all(np.all(np.isfinite(gradient)) for gradient in gradients):
        raise FloatingPointError(f"non-finite {type(module).__name__} gradient")
    return gradients


def _scene_gradient(job) -> dict:
    weight_state, force_state, index = job
    args = _WORKER["args"]
    data = _WORKER["data"]
    traj = _WORKER["traj"]
    force = _WORKER["force"]
    cfg = _WORKER["cfg"]
    planner = _WORKER["planner"]
    weight_net = _WORKER["weight_net"]
    weight_net.load_state_dict(weight_state)
    weight_net.zero_grad(set_to_none=True)
    if args.finetune_force and force_state is not None:
        force.load_state_dict(force_state)
        force.zero_grad(set_to_none=True)

    try:
        context = data["context"][index]
        scene = sample_scene(0)
        scene["r_init"] = context[:3].numpy()
        scene["v_init"] = context[3:6].numpy()
        scene["eta_init"] = context[6:8].numpy()
        environment = data["environment"][index]
        scene["environment"].update({
            "k_drag": float(environment[0]),
            "H_scale": float(environment[1]),
            "wind_y": float(environment[2]),
        })
        configure_scene(cfg, scene)

        with torch.no_grad():
            X0, U0, sigma0 = traj(context, cfg)
        if args.finetune_force:
            predicted_force = force(X0, U0, sigma0)
        else:
            with torch.no_grad():
                predicted_force = force(X0, U0, sigma0)
        fixed_weights = _parse_fixed_weights(getattr(args, "fixed_weights", ""), cfg.K)
        weights = fixed_weights if fixed_weights is not None else weight_net(X0, U0, sigma0)
        # Avoid flushing thousands of per-scene SCP convergence messages when
        # persistent workers exit; the parent prints one aggregate line per step.
        with redirect_stdout(io.StringIO()):
            X, U, sigma, _, _ = planner(
                *weights,
                warm_start_trajectory=(X0, U0, sigma0),
                force_sequence=predicted_force,
            )
        result = simulate_tracking(
            X, U, sigma,
            control_rate=args.control_rate,
            sim_rate=args.sim_rate,
            rocket=Rocket6DoFDiff(env_params=scene["environment"]),
        )
        loss = task_loss(X, result)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite task loss")
        loss_value = float(loss.detach())
        if args.max_scene_loss > 0.0 and loss_value > args.max_scene_loss:
            return {
                "ok": False,
                "filtered": True,
                "scene_index": int(index),
                "loss": loss_value,
                "error": f"OutlierLoss: {loss_value:.2f} > {args.max_scene_loss:.2f}",
            }
        loss.backward()
        weight_gradients = None if fixed_weights is not None else _extract_gradients(weight_net)
        force_gradients = _extract_gradients(force) if args.finetune_force else None
        detached = tuple(weight.detach() for weight in weights)
        return {
            "ok": True,
            "filtered": False,
            "scene_index": int(index),
            "loss": loss_value,
            "mean_angle_rate_weight": float(detached[0].mean()),
            "mean_angle_acceleration_weight": float(detached[1].mean()),
            "weight_gradients": weight_gradients,
            "force_gradients": force_gradients,
        }
    except Exception as exc:
        return {
            "ok": False,
            "filtered": False,
            "scene_index": int(index),
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        weight_net.zero_grad(set_to_none=True)
        if args.finetune_force:
            force.zero_grad(set_to_none=True)
        _WORKER["calls"] = _WORKER.get("calls", 0) + 1
        if _WORKER["calls"] % 4 == 0:
            gc.collect()


def _scene_eval(job) -> dict:
    """Gradient-free evaluation on one fixed validation scene."""
    weight_state, force_state, index = job
    args = _WORKER["args"]
    data = _WORKER["data"]
    traj = _WORKER["traj"]
    force = _WORKER["force"]
    cfg = _WORKER["cfg"]
    planner = _WORKER["planner"]
    weight_net = _WORKER["weight_net"]
    weight_net.load_state_dict(weight_state)
    if args.finetune_force and force_state is not None:
        force.load_state_dict(force_state)

    try:
        context = data["context"][index]
        scene = sample_scene(0)
        scene["r_init"] = context[:3].numpy()
        scene["v_init"] = context[3:6].numpy()
        scene["eta_init"] = context[6:8].numpy()
        environment = data["environment"][index]
        scene["environment"].update({
            "k_drag": float(environment[0]),
            "H_scale": float(environment[1]),
            "wind_y": float(environment[2]),
        })
        configure_scene(cfg, scene)
        with torch.no_grad():
            X0, U0, sigma0 = traj(context, cfg)
            predicted_force = force(X0, U0, sigma0)
            fixed_weights = _parse_fixed_weights(getattr(args, "fixed_weights", ""), cfg.K)
            weights = fixed_weights if fixed_weights is not None else weight_net(X0, U0, sigma0)
            with redirect_stdout(io.StringIO()):
                X, U, sigma, _, _ = planner(
                    *weights,
                    warm_start_trajectory=(X0, U0, sigma0),
                    force_sequence=predicted_force,
                )
            result = simulate_tracking(
                X, U, sigma,
                control_rate=args.control_rate,
                sim_rate=args.sim_rate,
                rocket=Rocket6DoFDiff(env_params=scene["environment"]),
            )
            loss_val = float(task_loss(X, result))
            m = closed_loop_metrics(result, sigma)
            landed = bool(
                m["position_error_m"] <= 0.05
                and m["velocity_error_mps"] <= 0.10
                and m["attitude_error_deg"] <= 10.0
            )
        return {
            "ok": True,
            "scene_index": int(index),
            "loss": loss_val,
            "position_error_mm": float(m["position_error_m"] * 1000.0),
            "velocity_error_mps": float(m["velocity_error_mps"]),
            "attitude_error_deg": float(m["attitude_error_deg"]),
            "rate_error_deg_s": float(m["rate_error_deg_s"]),
            "fuel_kg": float(m["fuel_kg"]),
            "landed": landed,
            "mean_angle_rate_weight": float(weights[0].mean()),
            "mean_angle_acceleration_weight": float(weights[1].mean()),
        }
    except Exception as exc:
        return {
            "ok": False,
            "scene_index": int(index),
            "error": f"{type(exc).__name__}: {exc}",
        }


def _plot_training_curves(
    history: list[dict],
    val_history: list[dict],
    best_step: int,
    stopped_early: bool,
    history_path: str | Path,
    finetune_force: bool,
) -> Path:
    hp = Path(history_path)
    out_png = hp.with_name(hp.stem + "_curves.png")
    out_pdf = hp.with_name(hp.stem + "_curves.pdf")
    out_png.parent.mkdir(parents=True, exist_ok=True)

    steps = [r["step"] for r in history]
    train_loss = [r["mean_loss"] for r in history]
    ema_loss = [r["ema_loss"] for r in history]
    w_rate = [r["mean_angle_rate_weight"] for r in history]
    w_acc = [r["mean_angle_acceleration_weight"] for r in history]
    w_grad = [r["gradient_norm"] for r in history]
    f_grad = [r["force_gradient_norm"] for r in history]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    # 1. Loss curves
    ax = axes[0, 0]
    ax.plot(steps, train_loss, color="tab:blue", alpha=0.28, linewidth=1.2, label="Train batch loss")
    ax.plot(steps, ema_loss, color="tab:blue", linewidth=2.0, label="Train EMA loss")
    if val_history:
        v_steps = [v["step"] for v in val_history]
        v_loss = [v["val_loss"] for v in val_history]
        ax.plot(v_steps, v_loss, "o-", color="tab:red", linewidth=2.0, markersize=4.5, label="Fixed-val loss")
        if best_step >= 0:
            best_rows = [v for v in val_history if v["step"] == best_step]
            if best_rows:
                ax.scatter([best_step], [best_rows[0]["val_loss"]], color="gold", edgecolor="k",
                           s=110, marker="*", zorder=6, label=f"Best val (step {best_step})")
                ax.axvline(best_step, color="tab:red", linestyle="--", alpha=0.45)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Closed-loop task loss")
    ax.set_title("Training & Validation Loss" + (" (Early Stopped)" if stopped_early else ""))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 2. Validation landing rate & position error
    ax = axes[0, 1]
    if val_history:
        v_steps = [v["step"] for v in val_history]
        v_pos = [v["val_pos_mm"] for v in val_history]
        v_att = [v["val_att_deg"] for v in val_history]
        v_land = [v["val_landing_rate"] * 100.0 for v in val_history]
        ax.plot(v_steps, v_pos, "o-", color="tab:blue", linewidth=2.0, label="Val pos error [mm]")
        ax.plot(v_steps, v_att, "s--", color="tab:orange", linewidth=1.8, label="Val att error [deg]")
        ax.set_ylabel("Error (mm / deg)")
        ax2 = ax.twinx()
        ax2.plot(v_steps, v_land, "^:", color="tab:green", linewidth=1.8, label="Val landing [%]")
        ax2.set_ylabel("Landing success [%]", color="tab:green")
        ax2.set_ylim(max(0.0, min(v_land) - 10.0), 102.0)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="best")
    ax.set_xlabel("Training step")
    ax.set_title("Fixed-Validation Accuracy & Success Rate")
    ax.grid(True, alpha=0.3)

    # 3. Learned weights trajectory
    ax = axes[1, 0]
    ax.plot(steps, w_rate, color="tab:blue", linewidth=2.0, label="Mean angle-rate weight")
    ax.plot(steps, w_acc, color="tab:red", linewidth=2.0, label="Mean angle-acc weight")
    if best_step > 0:
        ax.axvline(best_step, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Smoothness weight")
    ax.set_title("Evolution of Learned Smoothness Weights")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 4. Gradient norms
    ax = axes[1, 1]
    ax.plot(steps, w_grad, color="tab:purple", linewidth=1.6, label="WeightNet grad norm")
    if finetune_force:
        ax.plot(steps, f_grad, color="tab:brown", linewidth=1.6, label="ForceNet grad norm")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Gradient L2 norm")
    ax.set_title("Gradient Norms")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    mode_str = "Joint ForceNet + WeightNet" if finetune_force else "WeightNet Only (Frozen ForceNet)"
    fig.suptitle(f"Closed-Loop Differentiable Training Curves — {mode_str}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=240)
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_png


def _next_indices(generator: torch.Generator, train_count: int, batch_size: int) -> list[int]:
    return torch.randperm(train_count, generator=generator)[:batch_size].tolist()


def _checkpoint(
    args, weight_net, force, force_checkpoint, optimizer, history, step, successful_scenes,
    output_path: str | Path | None = None, force_output_path: str | Path | None = None,
) -> None:
    output = Path(output_path if output_path is not None else args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    force_target = str(force_output_path if force_output_path is not None else args.force_output)
    if args.finetune_force:
        Path(force_target).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "schema": "v11_force_net_full_v1",
            "model": force.state_dict(),
            "arch": force_checkpoint.get("arch", "mlp"),
            "hidden_dim": force_checkpoint["hidden_dim"],
            "force_limit": force_checkpoint["force_limit"],
            "force_loss_scale": force_checkpoint.get("force_loss_scale", 4.0),
            "dataset": args.dataset,
            "stage": "joint_closed_loop_finetuned",
            "target": "full_compensation",
            "pretrained_source": args.force_model,
            "steps": step,
        }, force_target)

    torch.save({
        "schema": "v11_weight_net_attitude_only_v5",
        "model": weight_net.state_dict(),
        "optimizer": optimizer.state_dict(),
        "hidden_dim": args.hidden_dim,
        "weight_limits": [
            args.angle_rate_max, args.angle_acceleration_max,
        ],
        "weight_min": args.weight_min,
        "parameterization": args.parameterization,
        "initial_weights": [
            args.initial_angle_rate,
            args.initial_angle_acceleration,
        ],
        "traj_model": args.traj_model,
        "force_model": force_target if args.finetune_force else args.force_model,
        "finetune_force": bool(args.finetune_force),
        "steps": step,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "successful_scene_gradients": successful_scenes,
        "loss": "terminal_pos_0p001_vel_0p005_plus_0p2_tracking",
        "weight_decay": 0.0,
        "weight_regularization": False,
        "weight_anchor": None,
        "objective_reference_values": {
            "fuel_kg": 0.4,
            "time_s": 3.0,
            "angle_rate_rad_s": 1.5,
            "angle_acceleration_rad_s2": 7.0,
        },
        "gradient_aggregation": "synchronous_mean_over_successful_scenes",
        "gradient_scope": (
            "final_variational_rk4_plus_cvxpy_subproblem_plus_reduced_rollout_plus_6dof_tracking"
            if args.finetune_force
            else "final_cvxpy_subproblem_plus_reduced_rollout_plus_6dof_tracking"
        ),
        "history": history,
    }, output)
    save_json(history, args.history)


def _clip_scene_gradients(grads: list[np.ndarray], max_norm: float) -> list[np.ndarray]:
    if max_norm <= 0.0:
        return grads
    total_sq = sum(float(np.sum(g * g)) for g in grads)
    norm = float(np.sqrt(total_sq))
    if norm > max_norm and norm > 0.0:
        scale = max_norm / norm
        return [g * scale for g in grads]
    return grads


def _apply_averaged_gradients(
    module: torch.nn.Module,
    grad_lists: list[list[np.ndarray]],
    clip: float,
    scene_clip: float = 0.0,
) -> float:
    clipped_lists = [_clip_scene_gradients(grads, scene_clip) for grads in grad_lists]
    for parameter_index, parameter in enumerate(module.parameters()):
        averaged = np.mean([grads[parameter_index] for grads in clipped_lists], axis=0)
        parameter.grad = torch.from_numpy(averaged).to(parameter)
    return float(torch.nn.utils.clip_grad_norm_(module.parameters(), clip, error_if_nonfinite=True))


def run(args):
    torch.manual_seed(args.seed)
    data = load_dataset(args.dataset)
    weight_net = build_weight_net(args)
    _, force, force_checkpoint = load_pretrained_models(args, args.finetune_force)
    use_fixed_weights = bool(getattr(args, "fixed_weights", ""))
    if use_fixed_weights and not args.finetune_force:
        raise ValueError("--fixed-weights requires --finetune-force (otherwise nothing is trainable)")
    param_groups = []
    if not use_fixed_weights:
        param_groups.append({"params": weight_net.parameters(), "lr": args.lr})
    if args.finetune_force:
        param_groups.append({"params": force.parameters(), "lr": args.force_lr})
    optimizer = torch.optim.Adam(param_groups, weight_decay=0.0)
    scheduler = None
    if args.lr_min_ratio < 1.0:
        min_ratio = max(float(args.lr_min_ratio), 1e-4)
        total_steps = max(int(args.steps), 1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda s: min_ratio + 0.5 * (1.0 - min_ratio) * (
                1.0 + float(np.cos(np.pi * min(s, total_steps) / total_steps))
            ),
        )
    generator = torch.Generator().manual_seed(args.seed)
    history: list[dict] = []
    val_history: list[dict] = []
    successful_scenes = 0
    config = vars(args).copy()
    context = mp.get_context("spawn")
    initialization_lock = context.Lock()

    total_train = int(data["train_count"])
    val_count = min(max(int(args.val_scenes), 0), max(total_train - args.batch_size, 0))
    train_pool = total_train - val_count
    val_indices = list(range(train_pool, total_train))

    best_ema = float("inf")
    ema_loss = None
    best_val_loss = float("inf")
    no_improve_evals = 0
    stopped_early = False
    best_weight_state = copy.deepcopy(weight_net.state_dict())
    best_force_state = copy.deepcopy(force.state_dict()) if args.finetune_force else None
    best_step = 0
    last_step = 0

    def _run_validation(pool, step_idx: int) -> dict | None:
        if not val_indices:
            return None
        w_state = {name: value.detach().cpu() for name, value in weight_net.state_dict().items()}
        f_state = (
            {name: value.detach().cpu() for name, value in force.state_dict().items()}
            if args.finetune_force else None
        )
        eval_results = pool.map(
            _scene_eval,
            [(w_state, f_state, idx) for idx in val_indices],
            chunksize=1,
        )
        ok_eval = [r for r in eval_results if r["ok"]]
        if not ok_eval:
            return None
        vrow = {
            "step": step_idx,
            "val_scenes": len(val_indices),
            "val_ok": len(ok_eval),
            "val_loss": float(np.mean([r["loss"] for r in ok_eval])),
            "val_median_loss": float(np.median([r["loss"] for r in ok_eval])),
            "val_landing_rate": float(sum(1 for r in ok_eval if r["landed"]) / len(val_indices)),
            "val_pos_mm": float(np.mean([r["position_error_mm"] for r in ok_eval])),
            "val_vel_mps": float(np.mean([r["velocity_error_mps"] for r in ok_eval])),
            "val_att_deg": float(np.mean([r["attitude_error_deg"] for r in ok_eval])),
            "val_rate_deg_s": float(np.mean([r["rate_error_deg_s"] for r in ok_eval])),
            "val_fuel_kg": float(np.mean([r["fuel_kg"] for r in ok_eval])),
            "val_angle_rate_weight": float(np.mean([r["mean_angle_rate_weight"] for r in ok_eval])),
            "val_angle_acceleration_weight": float(np.mean([r["mean_angle_acceleration_weight"] for r in ok_eval])),
        }
        val_history.append(vrow)
        print(
            f"  [VAL step={step_idx:04d}] loss={vrow['val_loss']:.4f} "
            f"land={vrow['val_landing_rate']*100:5.1f}% pos={vrow['val_pos_mm']:.2f}mm "
            f"vel={vrow['val_vel_mps']:.4f} att={vrow['val_att_deg']:.2f}deg "
            f"rate={vrow['val_rate_deg_s']:.2f} fuel={vrow['val_fuel_kg']:.4f}kg",
            flush=True,
        )
        return vrow

    print(
        f"starting {args.workers} persistent workers; train_pool={train_pool}, val={val_count}, "
        f"batch={args.batch_size}, max_steps={args.steps}, finetune_force={args.finetune_force}, "
        f"lr={args.lr}, force_lr={args.force_lr}, eval_every={args.eval_every}, "
        f"min_steps={args.min_steps}, patience={args.patience}",
        flush=True,
    )
    with context.Pool(
        processes=args.workers,
        initializer=_initialize_worker,
        initargs=(config, initialization_lock),
        maxtasksperchild=40,
    ) as pool:
        if val_indices:
            v0 = _run_validation(pool, 0)
            if v0 is not None:
                best_val_loss = v0["val_loss"]
                best_step = 0
                best_weight_state = copy.deepcopy(weight_net.state_dict())
                if args.finetune_force:
                    best_force_state = copy.deepcopy(force.state_dict())

        for step in range(1, args.steps + 1):
            last_step = step
            indices = _next_indices(generator, train_pool, args.batch_size)
            weight_state = {name: value.detach().cpu() for name, value in weight_net.state_dict().items()}
            force_state = (
                {name: value.detach().cpu() for name, value in force.state_dict().items()}
                if args.finetune_force else None
            )
            results = pool.map(
                _scene_gradient,
                [(weight_state, force_state, index) for index in indices],
                chunksize=1,
            )
            valid = [result for result in results if result["ok"]]
            filtered = [result for result in results if result.get("filtered")]
            failures = [result for result in results if not result["ok"] and not result.get("filtered")]
            if not valid:
                print(
                    f"step={step:04d} skipped: ok=0/{len(results)} "
                    f"(filtered={len(filtered)}, failed={len(failures)})",
                    flush=True,
                )
                for item in filtered + failures:
                    print(f"  scene={item['scene_index']} {item['error']}", flush=True)
                continue

            optimizer.zero_grad(set_to_none=True)
            gradient_norm = 0.0
            if not use_fixed_weights:
                gradient_norm = _apply_averaged_gradients(
                    weight_net, [result["weight_gradients"] for result in valid],
                    args.grad_clip, scene_clip=args.scene_grad_clip,
                )
            force_grad_norm = 0.0
            if args.finetune_force:
                force_grad_norm = _apply_averaged_gradients(
                    force, [result["force_gradients"] for result in valid],
                    args.force_grad_clip, scene_clip=args.force_scene_grad_clip,
                )
            current_lr = float(optimizer.param_groups[0]["lr"])
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            successful_scenes += len(valid)

            def average(key: str) -> float:
                return float(np.mean([result[key] for result in valid]))

            mean_loss = average("loss")
            ema_loss = mean_loss if ema_loss is None else 0.9 * ema_loss + 0.1 * mean_loss
            if not val_indices and step >= 10 and ema_loss < best_ema:
                best_ema = ema_loss
                best_step = step
                best_weight_state = copy.deepcopy(weight_net.state_dict())
                if args.finetune_force:
                    best_force_state = copy.deepcopy(force.state_dict())

            row = {
                "step": step,
                "lr": current_lr,
                "mean_loss": mean_loss,
                "ema_loss": ema_loss,
                "min_loss": min(result["loss"] for result in valid),
                "max_loss": max(result["loss"] for result in valid),
                "gradient_norm": gradient_norm,
                "force_gradient_norm": force_grad_norm,
                "successful_scenes": len(valid),
                "filtered_scenes": len(filtered),
                "failed_scenes": len(failures),
                "scene_indices": indices,
                "mean_angle_rate_weight": average("mean_angle_rate_weight"),
                "mean_angle_acceleration_weight": average("mean_angle_acceleration_weight"),
            }
            history.append(row)
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                print(
                    f"step={step:04d} lr={current_lr:.2e} loss={mean_loss:.6g} ema={ema_loss:.6g} "
                    f"w_grad={gradient_norm:.4g} f_grad={force_grad_norm:.4g} "
                    f"ok={len(valid)}/{len(results)} filt={len(filtered)} "
                    f"weights=({row['mean_angle_rate_weight']:.3e}, "
                    f"{row['mean_angle_acceleration_weight']:.3e})",
                    flush=True,
                )
                for item in filtered + failures:
                    print(f"  scene={item['scene_index']} {item['error']}", flush=True)
            if step % args.save_every == 0:
                _checkpoint(args, weight_net, force, force_checkpoint, optimizer, history, step, successful_scenes)

            if val_indices and args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps):
                vrow = _run_validation(pool, step)
                if vrow is not None:
                    improved = vrow["val_loss"] < best_val_loss * (1.0 - args.min_rel_improve)
                    if improved:
                        best_val_loss = vrow["val_loss"]
                        best_step = step
                        no_improve_evals = 0
                        best_weight_state = copy.deepcopy(weight_net.state_dict())
                        if args.finetune_force:
                            best_force_state = copy.deepcopy(force.state_dict())
                        best_weight_path = Path(args.output).with_name(Path(args.output).stem + "_best.pt")
                        best_force_path = Path(args.force_output).with_name(Path(args.force_output).stem + "_best.pt")
                        _checkpoint(
                            args, weight_net, force, force_checkpoint, optimizer, history, best_step, successful_scenes,
                            output_path=best_weight_path, force_output_path=best_force_path,
                        )
                    else:
                        if step >= args.min_steps:
                            no_improve_evals += 1
                    if args.patience > 0 and step >= args.min_steps and no_improve_evals >= args.patience:
                        stopped_early = True
                        print(
                            f"early stopping triggered at step={step:04d} "
                            f"(best_step={best_step}, best_val_loss={best_val_loss:.4f}, "
                            f"no_improve_evals={no_improve_evals}/{args.patience})",
                            flush=True,
                        )
                        break

    _checkpoint(args, weight_net, force, force_checkpoint, optimizer, history, last_step, successful_scenes)
    if val_history:
        val_path = Path(args.history).with_name(Path(args.history).stem + "_val.json")
        save_json(val_history, val_path)
    if history:
        curve_path = _plot_training_curves(
            history, val_history, best_step, stopped_early, args.history, args.finetune_force
        )
        print(f"saved training curves to {curve_path}", flush=True)
    if best_step > 0 or (val_indices and best_val_loss < float("inf")):
        weight_net.load_state_dict(best_weight_state)
        if args.finetune_force and best_force_state is not None:
            force.load_state_dict(best_force_state)
        best_weight_path = Path(args.output).with_name(Path(args.output).stem + "_best.pt")
        best_force_path = Path(args.force_output).with_name(Path(args.force_output).stem + "_best.pt")
        _checkpoint(
            args, weight_net, force, force_checkpoint, optimizer, history, best_step, successful_scenes,
            output_path=best_weight_path, force_output_path=best_force_path,
        )
        metric_str = f"val_loss={best_val_loss:.4f}" if val_indices else f"ema={best_ema:.4f}"
        print(f"saved best checkpoint (step={best_step}, {metric_str}) to {best_weight_path}", flush=True)
    print(f"saved final WeightNet to {args.output}", flush=True)
    return history


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/fixed_point_dataset.pt")
    parser.add_argument("--traj-model", default="model/traj_net.pt")
    parser.add_argument("--force-model", default="model/force_net_pretrained.pt")
    parser.add_argument("--init-weight-model", default=None)
    parser.add_argument("--output", default="model/weight_net.pt")
    parser.add_argument("--force-output", default="model/force_net_finetuned.pt")
    parser.add_argument("--history", default="data/weight_train_history.json")
    parser.add_argument("--finetune-force", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--fixed-weights", default="")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--lr-min-ratio", type=float, default=0.1)
    parser.add_argument("--force-lr", type=float, default=4e-5)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--weight-min", type=float, default=1e-5)
    parser.add_argument("--parameterization", choices=("sigmoid", "log_sigmoid"), default="log_sigmoid")
    parser.add_argument("--angle-rate-max", type=float, default=0.2)
    parser.add_argument("--angle-acceleration-max", type=float, default=0.5)
    parser.add_argument("--initial-angle-rate", type=float, default=0.01)
    parser.add_argument("--initial-angle-acceleration", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--scene-grad-clip", type=float, default=20.0)
    parser.add_argument("--force-grad-clip", type=float, default=10.0)
    parser.add_argument("--force-scene-grad-clip", type=float, default=50.0)
    parser.add_argument("--max-scene-loss", type=float, default=30000.0)
    parser.add_argument("--control-rate", type=int, default=100)
    parser.add_argument("--sim-rate", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--val-scenes", type=int, default=48)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--min-steps", type=int, default=40)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-rel-improve", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    mp.freeze_support()
    run(parse_args())
