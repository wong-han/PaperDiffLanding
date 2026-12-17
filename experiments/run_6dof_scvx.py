"""Run the full 6-DOF SCP baseline on the held-out scenes.

Each row uses a single RK4-discretized plan for timing and closed-loop tracking.
The CSV follows the normalized validation convention. Summary units match Table 3.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from datetime import datetime
import io
from pathlib import Path
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scvx_6dof import SCvxPlanner, SixDoFConfig, summarize_result
from u1_pipeline_common import closed_loop_metrics, load_dataset, save_csv, save_json, task_loss
from z3_sim_env_diff import Rocket6DoFDiff, simulate_tracking

CONTROL_RATE = 100
SIM_RATE = 200
_PLANNER: SCvxPlanner | None = None


def _init_worker() -> None:
    torch.set_num_threads(1)
    threadpool_limits(limits=1)


@torch.no_grad()
def _evaluate(job: tuple[int, np.ndarray, np.ndarray]) -> dict:
    global _PLANNER
    scene, context, environment = job
    env = dict(zip(("k_drag", "H_scale", "wind_y"), map(float, environment)))
    cfg = SixDoFConfig(
        K=20, max_iterations=200, solver="ECOS", use_rk4=True, rk4_substeps=4,
        tilt_margin_deg=0.2, max_gimbal_deg=10.0, fail_on_nonconvergence=False,
        r_init=context[:3], v_init=context[3:6],
        eta_init=np.array([0.0, context[6], context[7]]), omega_init=np.zeros(3),
        **env,
    )
    row = {
        "scene": scene, "status": "failed", "converged": False,
        "continuous_constraints_satisfied": False,
        "planning_success": False, "landing_success": False, "error": "",
    }
    try:
        compile_s = 0.0
        if _PLANNER is None:
            planner = SCvxPlanner(cfg)
            compile_s = planner.compile_problem()
            _PLANNER = planner
        else:
            _PLANNER.update_scene(cfg)

        with redirect_stdout(io.StringIO()):
            start = time.perf_counter()
            plan = _PLANNER.solve(compute_rollout=False)
            planning_s = time.perf_counter() - start

        row.update(
            planning_time_s=planning_s, compile_time_s=compile_s,
            scp_iterations=len(plan.history), converged=bool(plan.converged),
            planning_success=bool(plan.converged),
        )
        # Replay the same first-order-hold thrust for constraint checks and
        # the dense reference, outside the planning timer, as in the baseline.
        checks = summarize_result(plan, cfg)
        row["continuous_constraints_satisfied"] = checks["continuous_constraints_satisfied"]
        substeps = max(25, int(np.ceil(plan.sigma * SIM_RATE / (cfg.K - 1))))
        _, states, thrust = _PLANNER.dynamics.dense_rollout(
            plan.U, plan.sigma, substeps_per_interval=substeps,
        )
        X_ref = torch.as_tensor(states, dtype=torch.float64)
        U_ref = torch.as_tensor(thrust, dtype=torch.float64)
        sigma = torch.as_tensor(plan.sigma, dtype=torch.float64)
        rocket = Rocket6DoFDiff(env_params=env)
        rocket.max_gimbal_deg = cfg.max_gimbal_deg
        sim = simulate_tracking(
            X_ref, U_ref, sigma, control_rate=CONTROL_RATE, sim_rate=SIM_RATE, rocket=rocket,
        )
        metrics = closed_loop_metrics(sim, sigma)
        if not np.isfinite(list(metrics.values())).all():
            raise ValueError("Nonfinite closed-loop metrics")
        row.update(metrics)
        row["task_loss"] = float(task_loss(X_ref, sim))
        row["status"] = "ok" if plan.converged else "nonconverged"
        row["landing_success"] = bool(
            plan.converged and metrics["position_error_m"] <= 0.05
            and metrics["velocity_error_mps"] <= 0.10 and metrics["attitude_error_deg"] <= 10.0
        )
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _summary(csv_path: Path, workers: int) -> dict:
    # Use the same unit conversions and stability limit as the paper plots.
    from exp_c_monte_carlo import _load_csv_arrays

    data = _load_csv_arrays(csv_path)
    columns = (
        "pos_err_m", "vel_err_mps", "att_err_deg", "rate_err_deg_s",
        "fuel_t", "flight_time_s", "plan_time_s",
    )
    valid = (data["plan_ok"] > 0.5) & (data["att_err_deg"] <= 60.0)
    for name in columns:
        valid &= np.isfinite(data[name])
    summary = {
        "method": "6-DOF SCP (RK4)",
        "workers": workers,
        "control_rate": CONTROL_RATE, "sim_rate": SIM_RATE,
        "n_total": len(valid), "n_stable": int(valid.sum()),
        "excluded_scenes": np.flatnonzero(~valid).tolist(),
        "plan_success_pct": 100.0 * float(data["plan_ok"].mean()),
        "land_success_pct": 100.0 * float(data["land_ok"].mean()),
    }
    for name in columns:
        values = data[name][valid]
        if values.size:
            summary[name] = {"mean": float(values.mean()), "std": float(values.std())}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "fixed_point_dataset.pt")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-scenes", type=int, help="Evaluate only the first N held-out scenes")
    parser.add_argument("--output-dir", type=Path, help="Default: runs/g6_rk4/<timestamp>")
    args = parser.parse_args()
    data = load_dataset(args.dataset)
    start = int(data["train_count"])
    total = int(data["test_count"])
    count = total if args.max_scenes is None else args.max_scenes
    if not 1 <= count <= total or args.workers < 1:
        parser.error(f"Expected 1 to {total} scenes and at least one worker")
    out = args.output_dir or ROOT / "runs" / "g6_rk4" / datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out / "one_shot_metrics.csv"
    if csv_path.exists() or (out / "summary.json").exists():
        parser.error(f"Results already exist in {out}. Choose a new --output-dir.")
    jobs = [
        (i, data["context"][start + i].numpy(), data["environment"][start + i].numpy())
        for i in range(count)
    ]
    workers = min(args.workers, count)
    rows = []
    print(f"6-DOF SCP (RK4): {count} scenes, {workers} workers, output: {out}", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        for row in pool.map(_evaluate, jobs):
            rows.append(row)
            if row["status"] != "ok":
                print(f"Scene {row['scene']}: {row['status']} {row['error']}", flush=True)
            if len(rows) % 25 == 0 or len(rows) == count:
                print(f"Completed {len(rows)}/{count}", flush=True)
    save_csv(rows, csv_path)
    summary = _summary(csv_path, workers)
    save_json(summary, out / "summary.json")
    if not summary["n_stable"]:
        raise RuntimeError(f"No valid closed-loop scenes. See {csv_path}")
    print(f"Stable: {summary['n_stable']}/{count}, "
          f"position: {summary['pos_err_m']['mean']:.3f} m, "
          f"planning: {summary['plan_time_s']['mean']:.3f} s")


if __name__ == "__main__":
    main()
