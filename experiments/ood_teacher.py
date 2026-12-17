"""Build the rotated OOD test set by solving from the prescribed initial conditions."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from functools import lru_cache
import hashlib
import io
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments" / "data"
BASE = DATA / "exp_a_gen_ood_dataset_n200.pt"
ROTATED = DATA / "exp_a_gen_ood_rotated_n200.pt"
PROGRESS = DATA / "exp_a_ood_labels.partial.pt"
sys.path.insert(0, str(ROOT))

from u1_pipeline_common import fixed_attitude_weights, sample_force_at_nodes, sample_scene, vector_rms
from z1_planner_cvx_a import ConvexSCPPlanner, ReducedMoreConfig, ReducedMoreModel
from z3_sim_env_diff import Rocket6DoFDiff, simulate_tracking

SEED = 2026
N = 200
K = 20
FORCE_TOL = 0.05
MAX_UPDATES = 25
WEIGHTS = (0.01, 0.01)
COLD_DAMPING = 0.4
SOURCE_DAMPING = 0.5


class FixedPointError(RuntimeError):
    """The SCP solves succeeded but the outer force iteration did not converge."""


def rotated_inputs(context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the seeded azimuth rotations in the original scene order."""
    if context.shape != (N, 8) or not torch.isfinite(context).all():
        raise ValueError("Expected 200 finite initial conditions with 8 components")
    phi = torch.rand(N, generator=torch.Generator().manual_seed(SEED),
                     dtype=torch.float64) * (2 * math.pi)
    c, s = phi.cos(), phi.sin()

    def rotate(y, z):
        return y * c - z * s, y * s + z * c

    out = context.double().clone()
    out[:, 1], out[:, 2] = rotate(context[:, 1], context[:, 2])
    out[:, 4], out[:, 5] = rotate(context[:, 4], context[:, 5])
    theta, psi = context[:, 6], context[:, 7]
    ux = psi.cos() * theta.cos()
    uy, uz = rotate(psi.sin() * theta.cos(), -theta.sin())
    out[:, 6] = torch.atan2(-uz, torch.sqrt(ux.square() + uy.square() + 1e-12))
    out[:, 7] = torch.atan2(uy, ux)
    return out, phi


@lru_cache(maxsize=1)
def _planner():
    """Reuse only the compiled problem within a worker."""
    torch.set_num_threads(1)
    cfg = ReducedMoreConfig(K=K)
    planner = ConvexSCPPlanner(cfg, ReducedMoreModel(cfg), solver="ECOS")
    planner.compile_problem()
    return planner


def _measure(x, u, sigma, rocket):
    sim = simulate_tracking(x, u, sigma, control_rate=100, sim_rate=200, rocket=rocket)
    return (sample_force_at_nodes(sim.drag_force_inertial, sim.tau, K)
            + sample_force_at_nodes(sim.attitude_force_inertial, sim.tau, K))


@torch.no_grad()
def solve_scene(context: np.ndarray, initial_force=None, relaxation=1.0) -> dict:
    """Run the fixed-weight teacher from c1 on one prescribed OOD context."""
    planner = _planner()
    cfg = planner.cfg
    cfg.update_init_state(context[:3], context[3:6], context[6:8])
    rocket = Rocket6DoFDiff(env_params=sample_scene(0)["environment"])
    weights = fixed_attitude_weights(cfg, *WEIGHTS)
    warm = planner.model.initialize_trajectory()
    applied = initial_force if initial_force is not None else torch.zeros((3, K), dtype=torch.float64)
    for step in range(1, MAX_UPDATES + 1):
        with redirect_stdout(io.StringIO()):
            x, u, sigma, _, _ = planner(*weights, warm_start_trajectory=warm, force_sequence=applied)
        measured = _measure(x, u, sigma, rocket)
        # Test the full residual, including on a relaxed iteration.
        delta = vector_rms(measured - applied)
        if step > 1 and delta <= FORCE_TOL:
            # The last angular-acceleration constraint uses the preceding SCP duration.
            history = planner.iteration_history
            sigma_ref = history[-2]["sigma"] if len(history) > 1 else float(warm[2])
            return dict(X=x.numpy(), U=u.numpy(), sigma=sigma.item(), sigma_ref=sigma_ref,
                        relaxation=relaxation, source_init=initial_force is not None,
                        force=applied.numpy(), measured_force=measured.numpy(), force_rms=delta,
                        updates=step, scp_iterations=len(history), virtual_control=history[-1]["virtual_control_inf"])
        warm = x, u, sigma
        applied = (applied + relaxation * (measured - applied)) if relaxation < 1 else measured
    raise FixedPointError(f"no force fixed point after {MAX_UPDATES} solves, last RMS={delta:.6g}")


@torch.no_grad()
def restart_scene(context, phi, source):
    """Use the source simulation only to initialize force. Re-solve every node."""
    _planner()
    rocket = Rocket6DoFDiff(env_params=sample_scene(0)["environment"])
    fx, fy, fz = _measure(*(torch.as_tensor(t) for t in source), rocket)
    c, s = math.cos(phi), math.sin(phi)
    initial = torch.stack((fx, c * fy - s * fz, s * fy + c * fz))
    return solve_scene(context, initial, SOURCE_DAMPING)


def _solve_with_restart(context, phi, source):
    try:
        try:
            return solve_scene(context)
        except FixedPointError:
            return solve_scene(context, relaxation=COLD_DAMPING)
    except RuntimeError:
        return restart_scene(context, phi, source)


def save_tensor_file(payload: dict, path: Path) -> None:
    temp = path.with_suffix(".pt.tmp")
    torch.save(payload, temp)
    temp.replace(path)


def generate(context: torch.Tensor, phi: torch.Tensor, base: dict, workers: int) -> dict:
    """Keep input order and fail the build if any prescribed scene is unsolved."""
    signature = hashlib.sha256(Path(__file__).read_bytes() + BASE.read_bytes() + context.numpy().tobytes()).hexdigest()
    rows = {}
    if PROGRESS.exists():
        prev = torch.load(PROGRESS, map_location="cpu", weights_only=True)
        if prev["signature"] != signature:
            raise ValueError(f"Incompatible partial data in {PROGRESS}")
        rows = prev["rows"]
        print(f"Resuming with {len(rows)} solved scenes", flush=True)
    failures = {}
    pending = [i for i in range(len(context)) if i not in rows]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        for i in pending:
            source = tuple(base[key][i].numpy() for key in ("X", "U", "sigma"))
            jobs[pool.submit(_solve_with_restart, context[i].numpy(), phi[i].item(), source)] = i
        for count, future in enumerate(as_completed(jobs), 1):
            i = jobs[future]
            try:
                rows[i] = {k: torch.as_tensor(value) for k, value in future.result().items()}
            except Exception as exc:
                failures[i] = f"{type(exc).__name__}: {exc}"
                print(f"Scene {i} failed: {failures[i]}", flush=True)
            if count % 10 == 0 or count == len(pending):
                save_tensor_file({"signature": signature, "rows": rows, "failures": failures}, PROGRESS)
                print(f"Solved {len(rows)}/{len(context)}, failures {len(failures)}", flush=True)
    if failures:
        raise RuntimeError(f"Missing OOD labels for indices {sorted(failures)}. No data published.")
    return {
        "context": context, "phi_rad": phi,
        **{key: torch.stack([rows[i][key] for i in range(len(context))]) for key in rows[0]},
    }
