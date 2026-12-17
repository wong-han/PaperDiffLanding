"""Generate, audit and evaluate the 200 multi-azimuth OOD cases without training."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from ood_teacher import (
    BASE, COLD_DAMPING, DATA, FORCE_TOL, K, MAX_UPDATES, N, PROGRESS, ROOT, ROTATED, SEED,
    SOURCE_DAMPING, WEIGHTS,
    generate, rotated_inputs, save_tensor_file,
)
from exp_a_trajnet import MatchedBranchMLP, eval_accuracy
from u1_pipeline_common import save_csv
from z1_planner_cvx_a import ReducedMoreConfig
from z6_traj_net import TrajectoryNet

MLP = DATA / "exp_a_mlp_n1000.pt"
TRAJ = ROOT / "model" / "traj_net.pt"
TRAIN = ROOT / "data" / "fixed_point_dataset.pt"
SUMMARY = DATA / "exp_a_ood_n200_summary.json"
AUDIT = DATA / "exp_a_ood_n200_checks.csv"
TOL = 1e-6  # absolute tolerance in solver units (angles in radians)


def load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def azimuth(ctx):
    return torch.rad2deg(torch.atan2(ctx[:, 2], ctx[:, 1])).remainder(360)


def check_inputs(ctx):
    train = load(TRAIN)
    n_train = train["train_count"]
    other = train["context"]
    if len(torch.unique(ctx.round(decimals=9), dim=0)) != N:
        raise ValueError("Duplicate OOD initial states")
    distances = torch.cdist(ctx, other, p=float("inf"))
    if (distances <= 1e-9).any():
        raise ValueError("OOD initial states overlap the training or held-out split")
    angles, train_angles = azimuth(ctx), azimuth(other[:n_train])
    counts = torch.bincount((angles / 90).long(), minlength=4)
    if (counts == 0).any():
        raise ValueError("Missing azimuth quadrant")
    return {
        "quadrant_counts": counts.tolist(),
        "azimuth_range_deg": [angles.min().item(), angles.max().item()],
        "outside_train_azimuth_range": int(((angles < train_angles.min()) |
                                            (angles > train_angles.max())).sum()),
        "unique": len(ctx), "overlap_train": 0, "overlap_held_out": 0,
    }


def audit_labels(ds, cfg, context, phi):
    """Check the exact inequalities of the last convex subproblem, per scene."""
    if not torch.equal(ds["context"], context) or not torch.equal(ds["phi_rad"], phi):
        raise ValueError("Cached OOD inputs or order differ from the seeded inputs")
    shapes = {
        "X": (N, 7, K), "U": (N, 3, K), "force": (N, 3, K), "measured_force": (N, 3, K),
        **{k: (N,) for k in ("sigma", "sigma_ref", "updates", "force_rms",
                              "scp_iterations", "virtual_control", "relaxation", "source_init")},
    }
    for key, shape in shapes.items():
        if key not in ds or ds[key].shape != shape or not torch.isfinite(ds[key]).all():
            raise ValueError(f"Invalid {key} in OOD labels. Run with --rebuild")
    x, u, sigma, ref = ds["X"], ds["U"], ds["sigma"], ds["sigma_ref"]
    eta = u[:, 1:]
    d1 = eta.diff(dim=2)
    def norm(t):
        return torch.linalg.vector_norm(t, dim=1)

    tilt = norm(eta).amax(dim=1)
    rate = norm(d1).amax(dim=1)
    accel = norm(d1.diff(dim=2)).amax(dim=1)
    rate_limit = math.radians(cfg.max_omega_deg) * cfg.dtau * sigma
    accel_limit = math.radians(cfg.max_ang_acc_deg) * cfg.dtau**2 * sigma * ref
    # Reconstruct the original finite difference separately from the SCP bound.
    accel_at_sigma = torch.rad2deg(accel) / (cfg.dtau * sigma).square()
    rms = norm(ds["measured_force"] - ds["force"]).square().mean(dim=1).sqrt()
    init = torch.cat([x[:, 1:, 0], eta[:, :, 0]], dim=1)
    terminal = torch.cat([x[:, 1:, -1], eta[:, :, -1]], dim=1)
    errors = {
        "initial": (init - context).abs().amax(dim=1),
        "terminal": terminal.abs().amax(dim=1),
        "initial_mass": (x[:, 0, 0] - cfg.m_wet).abs(),
        "mass": cfg.m_dry - x[:, 0].amin(dim=1),
        "altitude": -x[:, 1].amin(dim=1),
        "glide_slope": (norm(x[:, 2:4]) - x[:, 1] / cfg.tan_gamma_gs).amax(dim=1),
        "low_thrust": cfg.T_min - u[:, 0].amin(dim=1),
        "high_thrust": u[:, 0].amax(dim=1) - cfg.T_max,
        "min_duration": cfg.sigma_min - sigma, "max_duration": sigma - cfg.sigma_max,
        "tilt": tilt - cfg.max_tilt, "rate": rate - rate_limit,
        "acceleration": accel - accel_limit,
        "endpoint_rates": norm(d1[:, :, [0, -1]]).amax(dim=1),
        "force_rms_mismatch": (rms - ds["force_rms"]).abs(),
    }
    failed = {k: v > TOL for k, v in errors.items()}
    failed["force_convergence"] = (rms > FORCE_TOL) | (ds["updates"] < 2) | (ds["updates"] > MAX_UPDATES)
    failed["scp_convergence"] = ((sigma - ref).abs() >= cfg.convergence_tol) | (
        ds["virtual_control"] >= cfg.convergence_tol)
    invalid = {k: mask.nonzero().flatten().tolist() for k, mask in failed.items() if mask.any()}
    if invalid:
        raise ValueError(f"OOD audit failed (zero-based indices): {invalid}")
    columns = {
        "azimuth_deg": azimuth(context), "sigma": sigma, "sigma_ref": ref,
        "source_force_init": ds["source_init"], "relaxation": ds["relaxation"],
        "force_updates": ds["updates"], "force_change_rms": rms,
        "scp_iterations": ds["scp_iterations"], "virtual_control": ds["virtual_control"],
        "peak_angle_norm_deg": torch.rad2deg(tilt), "rate_limit_ratio": rate / rate_limit,
        "acceleration_limit_ratio": accel / accel_limit,
        "peak_accel_deg_per_time_unit_sq_at_sigma": accel_at_sigma,
        "start_error": errors["initial"], "end_error": errors["terminal"],
    }
    rows = [{"scene": i, **{k: v[i].item() for k, v in columns.items()}} for i in range(N)]
    return {
        "valid_scenes": len(rows), "constraint_tolerance": TOL,
        "restart_indices": (ds["relaxation"] < 1).nonzero().flatten().tolist(),
        "source_force_init_indices": ds["source_init"].nonzero().flatten().tolist(),
        "max_peak_angle_norm_deg": torch.rad2deg(tilt).max().item(),
        "max_rate_limit_ratio": (rate / rate_limit).max().item(),
        "max_acceleration_limit_ratio": (accel / accel_limit).max().item(),
        "final_duration_diagnostic": {
            "peak_deg_per_time_unit_sq": accel_at_sigma.max().item(),
            "nominal_bound": cfg.max_ang_acc_deg,
            "above_nominal_bound": int((accel_at_sigma > cfg.max_ang_acc_deg).sum()),
            "max_relative_excess": max(0.0, accel_at_sigma.max().item() / cfg.max_ang_acc_deg - 1),
        },
        "max_force_change_rms": rms.max().item(),
        "max_violation_by_constraint": {k: v.max().clamp_min(0).item() for k, v in errors.items()},
    }, rows


def evaluate(ds, base, cfg):
    mlp = MatchedBranchMLP(8, 128)
    mlp.load_state_dict(load(MLP)["model"])
    ck = load(TRAJ)
    tb = TrajectoryNet(hidden_dim=ck["hidden_dim"], latent_dim=ck.get("latent_dim", 64))
    tb.load_state_dict(ck["model"])
    metrics = {}
    for suffix, data in [("ood", ds), ("ood_unrotated", base)]:
        for name, model in [("mlp", mlp), ("tb", tb)]:
            metrics[f"{name}_{suffix}"] = eval_accuracy(
                model.eval(), data["context"], data["X"], data["U"], data["sigma"], cfg)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rebuild", action="store_true", help="Re-solve the same 200 input scenes")
    args = parser.parse_args()
    torch.set_num_threads(1)
    base = load(BASE)
    ctx, phi = rotated_inputs(base["context"])
    inputs = check_inputs(ctx)
    cfg = ReducedMoreConfig(K=K)
    rebuild = args.rebuild or not ROTATED.exists()
    ds = generate(ctx, phi, base, args.workers) if rebuild else load(ROTATED)
    audit, rows = audit_labels(ds, cfg, ctx, phi)
    metrics = evaluate(ds, base, cfg)
    if rebuild:
        save_tensor_file(ds, ROTATED)
    summary = {
        "n_ood": N, "rotation_seed": SEED, "ood_dataset_rotated": ROTATED.name,
        "teacher": {"initialization": "cold", "fixed_point_retry_relaxation": COLD_DAMPING,
                    "source_force_retry_relaxation": SOURCE_DAMPING,
                    "weights": list(WEIGHTS), "force_tol": FORCE_TOL,
                    "max_updates": MAX_UPDATES, "control_rate": 100, "sim_rate": 200},
        "inputs": inputs, "label_audit": audit, **metrics,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in [BASE, ROTATED, MLP, TRAJ, TRAIN]},
    }
    report = json.dumps(summary, indent=2, allow_nan=False)
    save_csv(rows, AUDIT)
    SUMMARY.write_text(report + "\n", encoding="utf-8")
    if rebuild:
        PROGRESS.unlink(missing_ok=True)
    print(report)


if __name__ == "__main__":
    main()
