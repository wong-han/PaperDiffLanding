"""Validate frozen TrajNet/ForceNet plus learned WeightNet on held-out scenes."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
import multiprocessing as mp
import os
from pathlib import Path
import time
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch

from u1_pipeline_common import (
    closed_loop_metrics, configure_scene, load_dataset,
    sample_force_at_nodes, sample_scene, save_csv, save_json, task_loss,
)
from z1_planner_cvx_a import ConvexSCPPlanner, ReducedMoreConfig, ReducedMoreModel
from z3_sim_env_diff import Rocket6DoFDiff, simulate_tracking
from z6_traj_net import TrajectoryNet
from z8_weight_net import WeightNet
from z9_force_correction_net import ForceCorrectionNet


torch.set_default_dtype(torch.float64)
_WORKER: dict = {}


def plot_representative(case: dict, output: Path) -> None:
    X, U, sigma, result = case["X"], case["U"], case["sigma"], case["result"]
    node_time = np.linspace(0.0, sigma.item(), X.shape[1])
    time = result.t.detach().cpu().numpy()
    colors = ("#1f77b4", "#ff7f0e", "#2ca02c")
    xyz = ("x", "y", "z")

    fig = plt.figure(figsize=(8, 6.5))
    axis = fig.add_subplot(111, projection="3d")
    axis.plot(X[2].cpu(), X[3].cpu(), X[1].cpu(), "k--", linewidth=2.5, label="planned")
    axis.plot(result.y[2].cpu(), result.y[3].cpu(), result.y[1].cpu(),
              color="#d62728", linewidth=2, label="6-DOF tracked")
    axis.scatter(0.0, 0.0, 0.0, marker="*", s=120, color="#2ca02c", label="target")
    axis.set_xlabel("y [m]")
    axis.set_ylabel("z [m]")
    axis.set_zlabel("altitude x [m]")
    axis.set_title(f"Representative held-out scene {case['row']['scene']}")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / "representative_trajectory_3d.png", dpi=220)
    fig.savefig(output / "representative_trajectory_3d.pdf")
    plt.close(fig)

    reference = result.tracker.reference_state(result.tau)
    desired_attitude = torch.stack([
        result.tracker.desired_attitude_and_rate(value)[0] for value in result.tau
    ], dim=1)
    fig, axes = plt.subplots(3, 2, figsize=(15, 11))
    axes[0, 0].plot(node_time, X[0].cpu(), "k--", linewidth=2, label="planned")
    axes[0, 0].plot(time, result.y[0].cpu(), color="#d62728", label="tracked")
    for index, (name, color) in enumerate(zip(xyz, colors)):
        axes[0, 1].plot(node_time, X[1 + index].cpu(), "--", color=color,
                        linewidth=2, label=f"planned {name}")
        axes[0, 1].plot(time, result.y[1 + index].cpu(), color=color,
                        linewidth=1.5, label=f"tracked {name}")
        axes[1, 0].plot(node_time, X[4 + index].cpu(), "--", color=color,
                        linewidth=2, label=f"planned {name}")
        axes[1, 0].plot(time, result.y[4 + index].cpu(), color=color,
                        linewidth=1.5, label=f"tracked {name}")
        axes[1, 1].plot(time, torch.rad2deg(desired_attitude[index]).cpu(), "--",
                        color=color, linewidth=2, label=f"reference {('roll','pitch','yaw')[index]}")
        axes[1, 1].plot(time, torch.rad2deg(result.y[7 + index]).cpu(), color=color,
                        label=f"tracked {('roll','pitch','yaw')[index]}")
        axes[2, 0].plot(time, torch.rad2deg(result.omega_d[index]).cpu(), "--",
                        color=color, linewidth=2, label=f"reference {('p','q','r')[index]}")
        axes[2, 0].plot(time, torch.rad2deg(result.y[10 + index]).cpu(), color=color,
                        label=f"tracked {('p','q','r')[index]}")
    position_error = torch.linalg.vector_norm(result.y[1:4] - reference[1:4], dim=0)
    velocity_error = torch.linalg.vector_norm(result.y[4:7] - reference[4:7], dim=0)
    axes[2, 1].plot(time, position_error.cpu(), label="position error")
    axes[2, 1].plot(time, velocity_error.cpu(), label="velocity error")
    labels = ("Mass [kg]", "Position [m]", "Velocity [m/s]",
              "Attitude [deg]", "Angular rate [deg/s]", "Tracking-error norm")
    for axis, label in zip(axes.flat, labels):
        axis.set_xlabel("Time [s]")
        axis.set_ylabel(label)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=7, ncol=2)
    fig.suptitle("Representative one-shot planned and tracked states")
    fig.tight_layout()
    fig.savefig(output / "representative_state_profiles.png", dpi=220)
    fig.savefig(output / "representative_state_profiles.pdf")
    plt.close(fig)

    body_force = result.u[0:3]
    thrust = torch.linalg.vector_norm(body_force, dim=0)
    inertial_force = torch.stack([
        result.rocket.rotation_matrix(result.y[7:10, i]) @ body_force[:, i]
        for i in range(body_force.shape[1])
    ], dim=1)
    actual_psi = torch.atan2(inertial_force[1], inertial_force[0])
    actual_theta = torch.atan2(
        -inertial_force[2], torch.sqrt(inertial_force[0].square() + inertial_force[1].square())
    )
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes[0, 0].plot(node_time, U[0].cpu(), "k--", linewidth=2, label="planned")
    axes[0, 0].plot(time, thrust.cpu(), color="#d62728", label="actual")
    axes[0, 1].plot(node_time, torch.rad2deg(U[1]).cpu(), "--", color=colors[0], label="planned theta")
    axes[0, 1].plot(node_time, torch.rad2deg(U[2]).cpu(), "--", color=colors[1], label="planned psi")
    axes[0, 1].plot(time, torch.rad2deg(actual_theta).cpu(), color=colors[0], label="actual theta")
    axes[0, 1].plot(time, torch.rad2deg(actual_psi).cpu(), color=colors[1], label="actual psi")
    for index, (name, color) in enumerate(zip(xyz, colors)):
        axes[1, 0].plot(time, body_force[index].cpu(), color=color, label=f"F{name}")
    axes[1, 1].plot(time, torch.rad2deg(result.gimbal_angles).cpu(), color="#9467bd", label="gimbal")
    axes[1, 1].axhline(result.rocket.max_gimbal_deg, color="k", linestyle="--", label="limit")
    labels = ("Thrust magnitude [N]", "Inertial thrust direction [deg]",
              "Actual body thrust [N]", "Gimbal angle [deg]")
    for axis, label in zip(axes.flat, labels):
        axis.set_xlabel("Time [s]")
        axis.set_ylabel(label)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    fig.suptitle("Representative one-shot control profiles")
    fig.tight_layout()
    fig.savefig(output / "representative_control_profiles.png", dpi=220)
    fig.savefig(output / "representative_control_profiles.pdf")
    plt.close(fig)

    drag = sample_force_at_nodes(result.drag_force_inertial, result.tau, X.shape[1])
    attitude = sample_force_at_nodes(result.attitude_force_inertial, result.tau, X.shape[1])
    identified = drag + attitude
    tau_nodes = np.linspace(0.0, 1.0, X.shape[1])
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    for index, axis in enumerate(axes.flat[:3]):
        axis.plot(tau_nodes, case["compensation"][index].cpu(), color="#d62728",
                  linewidth=2, label="network prediction")
        axis.plot(tau_nodes, identified[index].cpu(), "--", color="#1f77b4",
                  linewidth=2, label="closed-loop identified")
        axis.set_ylabel(f"F{xyz[index]} [N]")
        axis.grid(True, alpha=0.3)
    axes.flat[3].plot(tau_nodes, torch.linalg.vector_norm(case["compensation"], dim=0).cpu(),
                      color="#d62728", linewidth=2, label="network prediction")
    axes.flat[3].plot(tau_nodes, torch.linalg.vector_norm(identified, dim=0).cpu(), "--",
                      color="#1f77b4", linewidth=2, label="closed-loop identified")
    axes.flat[3].set_ylabel("Magnitude [N]")
    axes.flat[3].grid(True, alpha=0.3)
    for axis in axes[1]:
        axis.set_xlabel("Normalized flight time")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Representative force-compensation profiles")
    fig.tight_layout()
    fig.savefig(output / "representative_compensation_profiles.png", dpi=220)
    fig.savefig(output / "representative_compensation_profiles.pdf")
    plt.close(fig)


def _load_pipeline_components(args):
    data = load_dataset(args.dataset)
    traj_ckpt = torch.load(args.traj_model, map_location="cpu", weights_only=False)
    traj = TrajectoryNet(hidden_dim=traj_ckpt["hidden_dim"], latent_dim=traj_ckpt["latent_dim"])
    traj.load_state_dict(traj_ckpt["model"])
    traj.eval().requires_grad_(False)

    fixed_weights_tuple = None
    weight_ckpt: dict = {}
    weight_net = None
    if args.fixed_weights:
        parts = [float(value.strip()) for value in args.fixed_weights.split(",")]
        if len(parts) != 2:
            raise ValueError("--fixed-weights must have 2 comma-separated floats: angle_rate,angle_acc")
        fixed_weights_tuple = (
            torch.full((data["X"].shape[-1] - 1,), parts[0], dtype=torch.float64),
            torch.full((data["X"].shape[-1] - 2,), parts[1], dtype=torch.float64),
        )
        force_model_path = (
            "model/force_net_pretrained.pt" if args.force_model == "auto" else args.force_model
        )
    else:
        weight_ckpt = torch.load(args.weight_model, map_location="cpu", weights_only=False)
        if weight_ckpt.get("schema") != "v11_weight_net_attitude_only_v5":
            raise RuntimeError(
                "WeightNet checkpoint predates the attitude-only formulation; "
                "rerun c3_train_weight_net.py before validation"
            )
        weight_limits = weight_ckpt["weight_limits"]
        initial_weights = weight_ckpt["initial_weights"]
        weight_net = WeightNet(
            hidden_dim=weight_ckpt["hidden_dim"],
            angle_rate_max=weight_limits[0],
            angle_acceleration_max=weight_limits[1],
            initial_angle_rate=initial_weights[0],
            initial_angle_acceleration=initial_weights[1],
            weight_min=weight_ckpt.get("weight_min", 1e-5),
            parameterization=weight_ckpt.get("parameterization", "log_sigmoid"),
        )
        weight_net.load_state_dict(weight_ckpt["model"])
        weight_net.eval().requires_grad_(False)
        force_model_path = (
            weight_ckpt.get("force_model", "model/force_net_pretrained.pt")
            if args.force_model == "auto" else args.force_model
        )

    if getattr(args, "no_force_net", False):
        force = None
        force_model_path = "none"
    else:
        force_ckpt = torch.load(force_model_path, map_location="cpu", weights_only=False)
        force = ForceCorrectionNet(
            force_ckpt["hidden_dim"],
            force_ckpt["force_limit"],
            arch=force_ckpt.get("arch", "mlp"),
        )
        force.load_state_dict(force_ckpt["model"])
        force.eval().requires_grad_(False)
    return data, traj, force, weight_net, fixed_weights_tuple, weight_ckpt, force_model_path


def _evaluate_single_scene(
    local: int,
    index: int,
    data: dict,
    traj: TrajectoryNet,
    force: ForceCorrectionNet,
    weight_net: WeightNet,
    fixed_weights_tuple,
    cfg: ReducedMoreConfig,
    planner: ConvexSCPPlanner,
    control_rate: int,
    sim_rate: int,
    return_case: bool = False,
):
    context = data["context"][index]
    scene = sample_scene(0)
    scene["r_init"], scene["v_init"], scene["eta_init"] = (
        context[:3].numpy(), context[3:6].numpy(), context[6:8].numpy()
    )
    env_values = data["environment"][index]
    scene["environment"].update({
        "k_drag": float(env_values[0]), "H_scale": float(env_values[1]),
        "wind_y": float(env_values[2]),
    })
    configure_scene(cfg, scene)
    start = time.perf_counter()
    try:
        with torch.no_grad():
            X0, U0, sigma0 = traj(context, cfg)
            compensation = (
                torch.zeros((3, cfg.K), dtype=torch.float64)
                if force is None else force(X0, U0, sigma0)
            )
            weights = fixed_weights_tuple if fixed_weights_tuple is not None else weight_net(X0, U0, sigma0)
            with redirect_stdout(io.StringIO()):
                X, U, sigma, history, _ = planner(
                    *weights, warm_start_trajectory=(X0, U0, sigma0),
                    force_sequence=None if force is None else compensation,
                )
            planning_time = time.perf_counter() - start
            result = simulate_tracking(
                X, U, sigma, control_rate=control_rate, sim_rate=sim_rate,
                rocket=Rocket6DoFDiff(env_params=scene["environment"]),
            )
            row = closed_loop_metrics(result, sigma)
            row.update({
                "scene": local, "status": "ok", "planning_time_s": planning_time,
                "scp_iterations": len(history) - 1,
                "task_loss": float(task_loss(X, result).detach()),
                "mean_angle_rate_weight": float(weights[0].mean()),
                "mean_angle_acceleration_weight": float(weights[1].mean()),
            })
            if return_case:
                return row, {
                    "row": row, "X": X.detach(), "U": U.detach(), "sigma": sigma.detach(),
                    "result": result, "compensation": compensation.detach(),
                }
            return row, None
    except Exception as exc:
        return {"scene": local, "status": f"{type(exc).__name__}: {exc}"}, None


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

    with initialization_lock:
        args = SimpleNamespace(**config)
        data, traj, force, weight_net, fixed_weights_tuple, _, _ = _load_pipeline_components(args)
        cfg = ReducedMoreConfig(
            K=data["X"].shape[-1],
            max_omega_deg=args.max_omega_deg,
            max_ang_acc_deg=args.max_ang_acc_deg,
        )
        planner = ConvexSCPPlanner(cfg, ReducedMoreModel(cfg), solver=args.solver)
        compilation_time = planner.compile_problem()
        _WORKER.update({
            "args": args,
            "data": data,
            "traj": traj,
            "force": force,
            "weight_net": weight_net,
            "fixed_weights_tuple": fixed_weights_tuple,
            "cfg": cfg,
            "planner": planner,
            "compilation_time": compilation_time,
        })


def _worker_eval(job: tuple[int, int]) -> dict:
    local, index = job
    args = _WORKER["args"]
    row, _ = _evaluate_single_scene(
        local, index, _WORKER["data"], _WORKER["traj"], _WORKER["force"],
        _WORKER["weight_net"], _WORKER["fixed_weights_tuple"],
        _WORKER["cfg"], _WORKER["planner"], args.control_rate, args.sim_rate,
        return_case=False,
    )
    return row


def run(args):
    data, traj, force, weight_net, fixed_weights_tuple, weight_ckpt, force_model_path = (
        _load_pipeline_components(args)
    )
    cfg = ReducedMoreConfig(
        K=data["X"].shape[-1],
        max_omega_deg=args.max_omega_deg,
        max_ang_acc_deg=args.max_ang_acc_deg,
    )
    planner = ConvexSCPPlanner(cfg, ReducedMoreModel(cfg), solver=args.solver)
    compilation_time = planner.compile_problem()

    start_index = data["train_count"]
    test_count = data["test_count"]
    if getattr(args, "max_scenes", 0) > 0:
        test_count = min(test_count, int(args.max_scenes))
    jobs = [(local, start_index + local) for local in range(test_count)]
    rows = [None] * test_count

    if args.workers <= 1:
        for local, index in jobs:
            row, _ = _evaluate_single_scene(
                local, index, data, traj, force, weight_net, fixed_weights_tuple,
                cfg, planner, args.control_rate, args.sim_rate, return_case=False,
            )
            rows[local] = row
            print(f"validation {local + 1:03d}/{test_count}: {row['status']}", flush=True)
    else:
        context = mp.get_context("spawn")
        initialization_lock = context.Lock()
        config = vars(args).copy()
        print(f"running {test_count} validation scenes across {args.workers} workers...", flush=True)
        with context.Pool(
            processes=args.workers,
            initializer=_initialize_worker,
            initargs=(config, initialization_lock),
        ) as pool:
            completed = 0
            for row in pool.imap_unordered(_worker_eval, jobs, chunksize=4):
                rows[row["scene"]] = row
                completed += 1
                if completed % 25 == 0 or completed == test_count or row["status"] != "ok":
                    print(
                        f"validation {completed:03d}/{test_count} (scene {row['scene']}): {row['status']}",
                        flush=True,
                    )

    valid = [row for row in rows if row["status"] == "ok"]
    landed = [row for row in valid if row["position_error_m"] <= args.position_success
              and row["velocity_error_mps"] <= args.velocity_success]
    mean = lambda key: sum(row[key] for row in valid) / len(valid) if valid else float("nan")
    summary = {
        "planning_success_rate": len(valid) / len(rows),
        "landing_success_rate": len(landed) / len(rows),
        "mean_position_error_m": mean("position_error_m"),
        "mean_velocity_error_mps": mean("velocity_error_mps"),
        "mean_attitude_error_deg": mean("attitude_error_deg"),
        "mean_rate_error_deg_s": mean("rate_error_deg_s"),
        "mean_task_loss": mean("task_loss"),
        "mean_fuel_kg": mean("fuel_kg"),
        "mean_flight_time_s": mean("flight_time_s"),
        "mean_planning_time_s": mean("planning_time_s"),
        "mean_scp_iterations": mean("scp_iterations"),
        "mean_angle_rate_weight": mean("mean_angle_rate_weight"),
        "mean_angle_acceleration_weight": mean("mean_angle_acceleration_weight"),
        "precompilation_time_s_excluded": compilation_time,
        "force_model": str(force_model_path),
        "weight_model": "fixed:" + args.fixed_weights if args.fixed_weights else str(args.weight_model),
        "online_pipeline": (
            "frozen TrajNet + joint-finetuned ForceNet + WeightNet + one SCP"
            if weight_ckpt.get("finetune_force") and not args.fixed_weights
            else "frozen TrajNet + full ForceNet + one SCP"
        ),
    }
    output = Path(args.output_dir)
    save_csv(rows, output / "one_shot_metrics.csv")
    save_json(summary, output / "summary.json")
    if valid:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for axis, key, label in zip(axes.flat,
            ("position_error_m", "velocity_error_mps", "fuel_kg", "flight_time_s"),
            ("Position error [m]", "Velocity error [m/s]", "Fuel [kg]", "Flight time [s]")):
            axis.plot([row[key] for row in valid], "o-")
            axis.set_xlabel("Held-out scene")
            axis.set_ylabel(label)
            axis.grid(True, alpha=0.3)
        fig.suptitle("V11 one-shot held-out validation")
        fig.tight_layout()
        output.mkdir(parents=True, exist_ok=True)
        fig.savefig(output / "one_shot_summary.png", dpi=200)
        plt.close(fig)
        rep_row = sorted(valid, key=lambda item: item["position_error_m"])[len(valid) // 2]
        _, representative = _evaluate_single_scene(
            rep_row["scene"], start_index + rep_row["scene"],
            data, traj, force, weight_net, fixed_weights_tuple,
            cfg, planner, args.control_rate, args.sim_rate, return_case=True,
        )
        if representative is not None:
            plot_representative(representative, output)
            save_json(representative["row"], output / "representative_scene.json")
    print(summary)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/fixed_point_dataset.pt")
    parser.add_argument("--traj-model", default="model/traj_net.pt")
    parser.add_argument("--force-model", default="auto")
    parser.add_argument("--no-force-net", action="store_true")
    parser.add_argument("--weight-model", default="model/weight_net.pt")
    parser.add_argument("--fixed-weights", default="")
    parser.add_argument("--max-scenes", type=int, default=0)
    parser.add_argument("--output-dir", default="validation/weight_net")
    parser.add_argument("--solver", choices=("ECOS", "CLARABEL"), default="ECOS")
    parser.add_argument("--control-rate", type=int, default=100)
    parser.add_argument("--sim-rate", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-omega-deg", type=float, default=600.0)
    parser.add_argument("--max-ang-acc-deg", type=float, default=600.0)
    parser.add_argument("--position-success", type=float, default=0.05)
    parser.add_argument("--velocity-success", type=float, default=0.10)
    return parser.parse_args()


if __name__ == "__main__":
    mp.freeze_support()
    run(parse_args())
