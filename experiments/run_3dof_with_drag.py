"""
Run 200-scene held-out Monte Carlo evaluation for the 3-DOF (with Aerodynamic Drag) baseline.

Uses exact state-dependent aerodynamic drag linearization (z7_drag_model.py + VectorizedRK4Integrator)
inside the 3-DOF fuel-optimal SCP planner (zero attitude-rate/acceleration weights, no ForceNet,
cold-start initialization), then evaluates closed-loop tracking in the full 6-DOF simulator.

Saves:
  - v12/validation/ablation/g1_3dof_drag/one_shot_metrics.csv
  - v12/validation/ablation/g1_3dof_drag/summary.json
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
V12_DIR = EXP_DIR.parent
if str(V12_DIR) not in sys.path:
    sys.path.insert(0, str(V12_DIR))

from u1_pipeline_common import (  # noqa: E402
    closed_loop_metrics,
    configure_scene,
    fuel_only_weights,
    load_dataset,
    sample_scene,
    save_csv,
    save_json,
    task_loss,
)
from z1_planner_cvx_a import (  # noqa: E402
    ConvexSCPPlanner,
    Integrator,
    ReducedMoreConfig,
    ReducedMoreModel,
    VectorizedRK4Integrator,
)
from z3_sim_env_diff import Rocket6DoFDiff, simulate_tracking  # noqa: E402
from z7_drag_model import drag_environment  # noqa: E402

torch.set_default_dtype(torch.float64)
_WORKER: dict = {}


def verify_vectorized_drag_linearization() -> None:
    """Verify exact agreement between VectorizedRK4Integrator and odeint Integrator with drag."""
    cfg = ReducedMoreConfig(K=20)
    model = ReducedMoreModel(cfg)
    model.drag_env = drag_environment({"k_drag": 3.0, "H_scale": 8.4, "wind_y": 0.0})
    X0, U0, sig0 = model.initialize_trajectory()

    ode_res = Integrator(model, cfg.K).calculate_discretization(X0, U0, sig0, None)
    rk4_res = VectorizedRK4Integrator(model, cfg.K, substeps=4).calculate_discretization(X0, U0, sig0, None)
    names = ("A_bar", "B_bar", "C_bar", "S_bar", "z_bar")
    max_err = max(float(np.max(np.abs(a - b))) for a, b in zip(ode_res, rk4_res))
    print(f"[Verify] VectorizedRK4 vs odeint max abs diff across {names}: {max_err:.3e}", flush=True)
    if max_err > 1e-4:
        raise RuntimeError(f"Drag discretization mismatch: {max_err:.3e}")


def _init_worker(dataset_path: str, control_rate: int, sim_rate: int, solver: str, init_lock) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    with init_lock:
        data = load_dataset(dataset_path)
        cfg = ReducedMoreConfig(K=data["X"].shape[-1], max_omega_deg=600.0, max_ang_acc_deg=600.0)
        model = ReducedMoreModel(cfg)
        planner = ConvexSCPPlanner(cfg, model, solver=solver)
        with redirect_stdout(io.StringIO()):
            planner.compile_problem()
        _WORKER.update({
            "data": data,
            "cfg": cfg,
            "model": model,
            "planner": planner,
            "zero_w": fuel_only_weights(cfg),
            "control_rate": control_rate,
            "sim_rate": sim_rate,
        })


def _eval_scene(job: tuple[int, int]) -> dict:
    local, index = job
    data = _WORKER["data"]
    cfg = _WORKER["cfg"]
    model = _WORKER["model"]
    planner = _WORKER["planner"]
    zero_w = _WORKER["zero_w"]

    ctx = data["context"][index]
    env_vals = data["environment"][index]
    scene = sample_scene(0)
    scene["r_init"] = ctx[:3].numpy()
    scene["v_init"] = ctx[3:6].numpy()
    scene["eta_init"] = ctx[6:8].numpy()
    scene["environment"].update({
        "k_drag": float(env_vals[0]),
        "H_scale": float(env_vals[1]),
        "wind_y": float(env_vals[2]),
    })
    configure_scene(cfg, scene)

    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            cold_ws = model.initialize_trajectory()
            with redirect_stdout(io.StringIO()):
                X, U, sigma, history, _ = planner(
                    *zero_w,
                    warm_start_trajectory=cold_ws,
                    force_sequence=None,
                    drag_env=scene["environment"],
                )
            plan_time = time.perf_counter() - t0
            result = simulate_tracking(
                X, U, sigma,
                control_rate=_WORKER["control_rate"],
                sim_rate=_WORKER["sim_rate"],
                rocket=Rocket6DoFDiff(env_params=scene["environment"]),
            )
            row = closed_loop_metrics(result, sigma)
            row.update({
                "scene": local,
                "status": "ok",
                "planning_time_s": plan_time,
                "scp_iterations": len(history) - 1,
                "task_loss": float(task_loss(X, result).detach()),
                "mean_angle_rate_weight": 0.0,
                "mean_angle_acceleration_weight": 0.0,
            })
            return row
    except Exception as exc:
        return {"scene": local, "status": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(V12_DIR / "data" / "fixed_point_dataset.pt"))
    parser.add_argument("--output-dir", default=str(V12_DIR / "validation" / "ablation" / "g1_3dof_drag"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--control-rate", type=int, default=100)
    parser.add_argument("--sim-rate", type=int, default=500)
    parser.add_argument("--solver", default="ECOS")
    args = parser.parse_args()

    verify_vectorized_drag_linearization()

    data = load_dataset(args.dataset)
    start_idx = int(data["train_count"])
    total_test = int(data["X"].shape[0]) - start_idx
    jobs = [(local, start_idx + local) for local in range(total_test)]
    rows: list[dict] = [{} for _ in range(total_test)]

    print(f"Running {total_test} scenes for 3-DOF (w/ Drag) across {args.workers} workers...", flush=True)
    ctx = mp.get_context("spawn")
    init_lock = ctx.Lock()
    t_all = time.perf_counter()
    with ctx.Pool(
        processes=args.workers,
        initializer=_init_worker,
        initargs=(args.dataset, args.control_rate, args.sim_rate, args.solver, init_lock),
    ) as pool:
        done = 0
        for row in pool.imap_unordered(_eval_scene, jobs, chunksize=4):
            rows[row["scene"]] = row
            done += 1
            if done % 25 == 0 or done == total_test or row["status"] != "ok":
                print(f"  progress {done:03d}/{total_test} (scene {row['scene']}): {row['status']}", flush=True)

    valid = [r for r in rows if r["status"] == "ok"]
    landed = [r for r in valid if r["position_error_m"] <= 0.05 and r["velocity_error_mps"] <= 0.05]
    mean = lambda k: sum(r[k] for r in valid) / len(valid) if valid else float("nan")
    summary = {
        "method": "3-DOF (w/ Drag)",
        "scenes": total_test,
        "planning_success_rate": len(valid) / total_test,
        "landing_success_rate": len(landed) / total_test,
        "mean_position_error_m": mean("position_error_m"),
        "mean_velocity_error_mps": mean("velocity_error_mps"),
        "mean_attitude_error_deg": mean("attitude_error_deg"),
        "mean_rate_error_deg_s": mean("rate_error_deg_s"),
        "mean_fuel_kg": mean("fuel_kg"),
        "mean_flight_time_s": mean("flight_time_s"),
        "mean_planning_time_s": mean("planning_time_s"),
        "mean_scp_iterations": mean("scp_iterations"),
        "wall_time_s": time.perf_counter() - t_all,
    }
    out = Path(args.output_dir)
    save_csv(rows, out / "one_shot_metrics.csv")
    save_json(summary, out / "summary.json")
    print("\n=== 3-DOF (w/ Drag) Summary ===")
    print(summary)


if __name__ == "__main__":
    main()
