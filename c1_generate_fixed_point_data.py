"""Generate offline teacher data by exact per-scene force fixed-point iteration."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import io
from pathlib import Path

import numpy as np
import torch

from u1_pipeline_common import (
    closed_loop_metrics, configure_scene, fixed_attitude_weights, sample_force_at_nodes,
    sample_scene, save_csv, save_json, scene_context, vector_rms,
)
from z1_planner_cvx_a import ConvexSCPPlanner, ReducedMoreConfig, ReducedMoreModel
from z3_sim_env_diff import Rocket6DoFDiff, simulate_tracking
from z6_traj_net import TrajectoryNet
from z8_weight_net import WeightNet


torch.set_default_dtype(torch.float64)

# Each ProcessPool worker handles many scenes.  Reuse its DPP/SCP graph so the
# expensive CVXPY compilation and optional-solver discovery happen only once
# per worker instead of once per scene.
_WORKER_PLANNERS: dict[tuple[int, str], tuple[ReducedMoreConfig, ConvexSCPPlanner]] = {}
_WORKER_MODELS: dict[tuple[str, str], tuple[TrajectoryNet, WeightNet]] = {}


def _load_worker_models(traj_model_path: str, weight_model_path: str) -> tuple[TrajectoryNet, WeightNet]:
    key = (traj_model_path, weight_model_path)
    cached = _WORKER_MODELS.get(key)
    if cached is not None:
        return cached
    traj_ckpt = torch.load(traj_model_path, map_location="cpu", weights_only=False)
    traj = TrajectoryNet(hidden_dim=traj_ckpt["hidden_dim"], latent_dim=traj_ckpt["latent_dim"])
    traj.load_state_dict(traj_ckpt["model"])
    traj.eval().requires_grad_(False)

    w_ckpt = torch.load(weight_model_path, map_location="cpu", weights_only=False)
    limits = w_ckpt["weight_limits"]
    init_w = w_ckpt.get("initial_weights", [0.01, 0.01])
    weight_net = WeightNet(
        hidden_dim=w_ckpt["hidden_dim"],
        angle_rate_max=limits[0],
        angle_acceleration_max=limits[1],
        initial_angle_rate=init_w[0],
        initial_angle_acceleration=init_w[1],
        weight_min=w_ckpt.get("weight_min", 1e-5),
        parameterization=w_ckpt.get("parameterization", "log_sigmoid"),
    )
    weight_net.load_state_dict(w_ckpt["model"])
    weight_net.eval().requires_grad_(False)
    _WORKER_MODELS[key] = (traj, weight_net)
    return traj, weight_net


def generate_scene(job: tuple) -> dict:
    (
        seed, nodes, solver, max_iterations, tolerance,
        control_rate, sim_rate, angle_rate_weight, angle_acc_weight,
        weight_model_path, traj_model_path,
    ) = job
    torch.set_num_threads(1)
    scene = sample_scene(seed)
    cache_key = (nodes, solver)
    cached = _WORKER_PLANNERS.get(cache_key)
    if cached is None:
        cfg = ReducedMoreConfig(K=nodes)
        planner = ConvexSCPPlanner(cfg, ReducedMoreModel(cfg), solver=solver)
        planner.compile_problem()
        _WORKER_PLANNERS[cache_key] = (cfg, planner)
    else:
        cfg, planner = cached
    configure_scene(cfg, scene)
    applied = torch.zeros((3, nodes), dtype=torch.float64)
    converged = False
    if weight_model_path:
        traj, weight_net = _load_worker_models(traj_model_path, weight_model_path)
        with torch.no_grad():
            X0, U0, sigma0 = traj(scene_context(scene), cfg)
            weights = weight_net(X0, U0, sigma0)
        warm_start = (X0.detach(), U0.detach(), sigma0.detach())
    else:
        warm_start = planner.model.initialize_trajectory()
        weights = fixed_attitude_weights(cfg, angle_rate_weight, angle_acc_weight)

    for iteration in range(max_iterations):
        with redirect_stdout(io.StringIO()):
            solution = planner(
                *weights, warm_start_trajectory=warm_start,
                force_sequence=None if iteration == 0 else applied,
            )
        X, U, sigma, _, _ = solution
        result = simulate_tracking(
            X, U, sigma, control_rate=control_rate, sim_rate=sim_rate,
            rocket=Rocket6DoFDiff(env_params=scene["environment"]),
        )
        drag = sample_force_at_nodes(result.drag_force_inertial, result.tau, nodes)
        attitude = sample_force_at_nodes(result.attitude_force_inertial, result.tau, nodes)
        measured = drag + attitude
        change = vector_rms(measured - applied)
        if iteration > 0 and change <= tolerance:
            converged = True
            break
        applied = measured.detach()
        warm_start = (X.detach(), U.detach(), sigma.detach())

    if not converged:
        raise RuntimeError(f"force fixed point did not converge in {max_iterations} iterations")
    metrics = closed_loop_metrics(result, sigma)
    metrics.update({"seed": seed, "fixed_point_iterations": iteration + 1,
                    "force_change_rms_n": change})
    return {
        "context": scene_context(scene), "X": X.detach().cpu(), "U": U.detach().cpu(),
        "sigma": sigma.detach().cpu().reshape(()), "force": measured.detach().cpu(),
        "environment": torch.tensor([
            scene["environment"]["k_drag"], scene["environment"]["H_scale"],
            scene["environment"]["wind_y"],
        ], dtype=torch.float64),
        "metrics": metrics,
    }


def run(args) -> dict:
    target = args.train_scenes + args.test_scenes
    jobs = [
        (args.seed + index, args.nodes, args.solver, args.max_iterations,
         args.tolerance, args.control_rate, args.sim_rate,
         args.angle_rate_weight, args.angle_acc_weight,
         args.weight_model, args.traj_model)
        for index in range(target * args.max_attempt_factor)
    ]
    samples, failures = [], []
    if args.workers == 1:
        iterator = jobs
        for job in iterator:
            try:
                samples.append(generate_scene(job))
                print(f"teacher {len(samples):04d}/{target}; seed={job[0]}", flush=True)
            except Exception as exc:
                failures.append({"seed": job[0], "error": f"{type(exc).__name__}: {exc}"})
            if len(samples) == target:
                break
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            future_to_seed = {pool.submit(generate_scene, job): job[0] for job in jobs}
            for future in as_completed(future_to_seed):
                seed = future_to_seed[future]
                try:
                    samples.append(future.result())
                    print(f"teacher {len(samples):04d}/{target}; seed={seed}", flush=True)
                except Exception as exc:
                    failures.append({"seed": seed, "error": f"{type(exc).__name__}: {exc}"})
                if len(samples) == target:
                    for pending in future_to_seed:
                        pending.cancel()
                    break
    if len(samples) < target:
        raise RuntimeError(f"generated only {len(samples)}/{target} converged scenes")
    samples.sort(key=lambda item: item["metrics"]["seed"])
    data = {
        "schema": "v11_full_force_teacher_v2",
        "context": torch.stack([item["context"] for item in samples]),
        "X": torch.stack([item["X"] for item in samples]),
        "U": torch.stack([item["U"] for item in samples]),
        "sigma": torch.stack([item["sigma"] for item in samples]),
        "force": torch.stack([item["force"] for item in samples]),
        "environment": torch.stack([item["environment"] for item in samples]),
        "train_count": args.train_scenes,
        "test_count": args.test_scenes,
        "metadata": {
            "objective": "fuel_plus_weight_net_attitude_smoothness" if args.weight_model else "fuel_plus_fixed_attitude_smoothness",
            "teacher_weights": args.weight_model if args.weight_model else [args.angle_rate_weight, args.angle_acc_weight],
            "direct_force_update": True,
            "force_label": "full_6dof_drag_plus_attitude",
            "tolerance_n": args.tolerance, "max_iterations": args.max_iterations,
            "failures": failures,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, output)
    rows = [item["metrics"] for item in samples]
    save_csv(rows, output.with_suffix(".csv"))
    save_json(data["metadata"], output.with_suffix(".json"))
    print(f"saved {target} converged teacher scenes to {output}")
    return data


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-scenes", type=int, default=1000)
    parser.add_argument("--test-scenes", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--nodes", type=int, default=20)
    parser.add_argument("--angle-rate-weight", type=float, default=0.01)
    parser.add_argument("--angle-acc-weight", type=float, default=0.01)
    parser.add_argument("--weight-model", default=None)
    parser.add_argument("--traj-model", default="model/traj_net.pt")
    parser.add_argument("--max-iterations", type=int, default=25)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--max-attempt-factor", type=int, default=3)
    parser.add_argument("--solver", choices=("ECOS", "CLARABEL"), default="ECOS")
    parser.add_argument("--control-rate", type=int, default=100)
    parser.add_argument("--sim-rate", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data/fixed_point_dataset.pt")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
