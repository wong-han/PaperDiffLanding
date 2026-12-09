"""
Part 2 (Section IV.B): Single-Scene Mechanistic Analysis on Planar Z=0 Descent.

Part 2A — Residual-Force Compensation (matching reference 2x2 layout):
  (a) 3-DOF Fuel-Only
  (b) Drag Comp. Only         (outer fixed-point iteration with F_drag only)
  (c) Drag + Attitude Comp.   (outer fixed-point iteration with F_drag + F_att)
  (d) Full 6-DOF SCvx         (exact 6-DOF SCvx benchmark)
  -> exp_b_force_tracking.{png,pdf}
  -> exp_b_force_comparison.{png,pdf}

Part 2B — Adaptive Trackability Weights (2x2 attitude causal analysis):
  1. Force Comp. (Fuel-Only)     : V12 ForceNet + zero weights
  2. Force Comp. + Fixed Weights : V12 ForceNet + fixed weights (0.01)
  3. Proposed Co-Opt.            : V12 Joint WeightNet + ForceNet + Trajectory Branch
  4. Full 6-DOF SCvx             : Exact 6-DOF SCvx benchmark
  -> exp_b_attitude_causal.{png,pdf}

Saves all raw trajectories, forces, weights, and metrics to:
  - data/exp_b_data.npz
  - data/exp_b_summary.json

Run with --plot-only to regenerate figures from data/exp_b_data.npz without re-simulating.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
V13_DIR = EXP_DIR.parent
DATA_DIR = EXP_DIR / "data"
FIG_DIR = V13_DIR / "image"

for _p in (str(EXP_DIR), str(V13_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plot_style import F_REF_MN, L_REF_M, PALETTE, T_REF_S, apply_pub_style, save_figure  # noqa: E402
from u1_pipeline_common import (  # noqa: E402
    closed_loop_metrics,
    configure_scene,
    fixed_attitude_weights,
    fuel_only_weights,
    sample_force_at_nodes,
    sample_scene,
    scene_context,
    vector_rms,
)
from z1_planner_cvx_a import ConvexSCPPlanner, ReducedMoreConfig, ReducedMoreModel  # noqa: E402
from z3_sim_env_diff import Rocket6DoFDiff, simulate_tracking  # noqa: E402
from z6_traj_net import TrajectoryNet  # noqa: E402
from z8_weight_net import WeightNet  # noqa: E402
from z9_force_correction_net import ForceCorrectionNet  # noqa: E402
from scvx_6dof import SCvxPlanner, SixDoFConfig, SixDoFDynamics  # noqa: E402

torch.set_default_dtype(torch.float64)

T_SCALE_S = 10.0  # 1 nondim time unit = 10 s (g_nd = 0.981, L_scale = 1000 m)


def _np(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _interp_nodes_to_tau(node_vals: np.ndarray, tau_grid: np.ndarray) -> np.ndarray:
    tau_nodes = np.linspace(0.0, 1.0, node_vals.shape[1])
    return np.vstack([np.interp(tau_grid, tau_nodes, node_vals[c]) for c in range(node_vals.shape[0])])


def _build_planar_scene() -> dict:
    scene = sample_scene(0)
    scene["r_init"] = np.array([1.40, -0.78, 0.0], dtype=float)
    scene["v_init"] = np.array([-0.42, 0.28, 0.0], dtype=float)
    scene["eta_init"] = np.deg2rad(np.array([0.0, -18.0], dtype=float))
    scene["environment"].update({"k_drag": 3.0, "H_scale": 8.4, "wind_y": 0.0})
    return scene


def _pack_case(
    X_ref,
    sigma,
    result,
    comp_drag_nodes: torch.Tensor | None = None,
    comp_att_nodes: torch.Tensor | None = None,
) -> dict:
    tau = _np(result.tau)
    y = _np(result.y)
    ref = _np(result.tracker.reference_state(result.tau))
    sigma_val = float(sigma.detach()) if isinstance(sigma, torch.Tensor) else float(sigma)
    t_phys = tau * sigma_val * T_SCALE_S

    actual_drag = _np(result.drag_force_inertial)
    actual_att = _np(result.attitude_force_inertial)
    actual_force = actual_drag + actual_att

    comp_drag = (
        _interp_nodes_to_tau(_np(comp_drag_nodes), tau)
        if comp_drag_nodes is not None
        else np.zeros_like(actual_drag)
    )
    comp_att = (
        _interp_nodes_to_tau(_np(comp_att_nodes), tau)
        if comp_att_nodes is not None
        else np.zeros_like(actual_att)
    )
    comp_force = comp_drag + comp_att

    # Yaw rate (omega_z = y[12]) in physical deg/s and yaw angular acceleration in deg/s^2
    yaw_rate_deg_s = np.rad2deg(y[12]) / T_SCALE_S
    yaw_acc_deg_s2 = np.gradient(yaw_rate_deg_s, t_phys)
    gimbal_deg = np.rad2deg(_np(result.gimbal_angles))
    pos_err_curve = np.linalg.norm(y[1:4] - ref[1:4], axis=0)

    metrics = closed_loop_metrics(result, torch.as_tensor(sigma_val))
    metrics["rate_error_deg_s_phys"] = metrics["rate_error_deg_s"] / T_SCALE_S
    metrics["max_yaw_rate_deg_s"] = float(np.max(np.abs(yaw_rate_deg_s)))
    metrics["max_yaw_acc_deg_s2"] = float(np.max(np.abs(yaw_acc_deg_s2)))
    metrics["max_pos_track_err"] = float(np.max(pos_err_curve))
    metrics["rms_pos_track_err"] = float(np.sqrt(np.mean(pos_err_curve ** 2)))
    metrics["gimbal_sat_pct"] = float(100.0 * np.mean(gimbal_deg >= 9.95))

    return {
        "tau": tau,
        "y": y,
        "ref": ref,
        "actual_force": actual_force,
        "comp_force": comp_force,
        "yaw_rate_deg_s": yaw_rate_deg_s,
        "yaw_acc_deg_s2": yaw_acc_deg_s2,
        "gimbal_deg": gimbal_deg,
        "pos_err_curve": pos_err_curve,
        "sigma": np.array([sigma_val], dtype=np.float64),
        "metrics": metrics,
    }


def _run_fixed_point(
    planner: ConvexSCPPlanner,
    cfg: ReducedMoreConfig,
    weights,
    init_traj,
    init_res,
    scene: dict,
    include_attitude: bool,
    max_iters: int = 12,
    tol: float = 0.015,
    control_rate: int = 100,
    sim_rate: int = 500,
):
    X_cur, U_cur, sig_cur = init_traj
    res_cur = init_res
    applied_drag = sample_force_at_nodes(res_cur.drag_force_inertial, res_cur.tau, cfg.K).detach()
    applied_att = (
        sample_force_at_nodes(res_cur.attitude_force_inertial, res_cur.tau, cfg.K).detach()
        if include_attitude
        else torch.zeros_like(applied_drag)
    )
    applied = applied_drag + applied_att

    for it in range(1, max_iters + 1):
        try:
            with redirect_stdout(io.StringIO()):
                X_next, U_next, sig_next, _, _ = planner(
                    *weights,
                    warm_start_trajectory=(X_cur, U_cur, sig_cur),
                    force_sequence=applied,
                )
        except RuntimeError:
            break

        res_next = simulate_tracking(
            X_next, U_next, sig_next,
            control_rate=control_rate, sim_rate=sim_rate,
            rocket=Rocket6DoFDiff(env_params=scene["environment"]),
        )
        measured_drag = sample_force_at_nodes(res_next.drag_force_inertial, res_next.tau, cfg.K).detach()
        measured_att = (
            sample_force_at_nodes(res_next.attitude_force_inertial, res_next.tau, cfg.K).detach()
            if include_attitude
            else torch.zeros_like(measured_drag)
        )
        measured = measured_drag + measured_att
        change = vector_rms(measured - applied)
        X_cur, U_cur, sig_cur, res_cur = X_next, U_next, sig_next, res_next
        applied_drag, applied_att, applied = measured_drag, measured_att, measured
        if change <= tol:
            break

    return X_cur, sig_cur, res_cur, applied_drag, applied_att


def run_simulations(control_rate: int = 100, sim_rate: int = 500) -> tuple[dict, dict]:
    scene = _build_planar_scene()
    cfg = ReducedMoreConfig(K=20, max_omega_deg=600.0, max_ang_acc_deg=600.0)
    configure_scene(cfg, scene)
    planner = ConvexSCPPlanner(cfg, ReducedMoreModel(cfg), solver="ECOS")
    with redirect_stdout(io.StringIO()):
        planner.compile_problem()

    zero_w = fuel_only_weights(cfg)
    fixed_w = fixed_attitude_weights(cfg, 0.01, 0.01)
    cold_ws = planner.model.initialize_trajectory()

    # Load V13 trained networks (2000-scene TrajNet + 1000-step jointly fine-tuned ForceNet/WeightNet)
    traj_ckpt = torch.load(V13_DIR / "model" / "traj_net.pt", map_location="cpu", weights_only=False)
    traj_net = TrajectoryNet(hidden_dim=traj_ckpt["hidden_dim"], latent_dim=traj_ckpt["latent_dim"])
    traj_net.load_state_dict(traj_ckpt["model"])
    traj_net.eval().requires_grad_(False)

    force_ckpt = torch.load(V13_DIR / "model" / "force_net_joint.pt", map_location="cpu", weights_only=False)
    force_net = ForceCorrectionNet(
        force_ckpt["hidden_dim"],
        force_ckpt["force_limit"],
        arch=force_ckpt.get("arch", "mlp"),
    )
    force_net.load_state_dict(force_ckpt["model"])
    force_net.eval().requires_grad_(False)

    weight_ckpt = torch.load(V13_DIR / "model" / "weight_net_joint.pt", map_location="cpu", weights_only=False)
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

    cases: dict[str, dict] = {}

    with torch.no_grad():
        # --- Part 2A: Force Compensation ---
        # (a) 3-DOF Fuel-Only
        with redirect_stdout(io.StringIO()):
            X1, U1, sig1, _, _ = planner(*zero_w, warm_start_trajectory=cold_ws, force_sequence=None)
        res1 = simulate_tracking(X1, U1, sig1, control_rate=control_rate, sim_rate=sim_rate,
                                 rocket=Rocket6DoFDiff(env_params=scene["environment"]))
        cases["p2a_fuel_only"] = _pack_case(X1, sig1, res1, None, None)

        # (b) Drag Comp. Only
        X2, sig2, res2, cd2, ca2 = _run_fixed_point(
            planner, cfg, zero_w, (X1, U1, sig1), res1, scene,
            include_attitude=False, control_rate=control_rate, sim_rate=sim_rate,
        )
        cases["p2a_drag_only"] = _pack_case(X2, sig2, res2, cd2, ca2)

        # (c) Drag + Attitude Comp.
        X3, sig3, res3, cd3, ca3 = _run_fixed_point(
            planner, cfg, zero_w, (X1, U1, sig1), res1, scene,
            include_attitude=True, control_rate=control_rate, sim_rate=sim_rate,
        )
        cases["p2a_drag_att"] = _pack_case(X3, sig3, res3, cd3, ca3)

        # --- Part 2B: Adaptive Trackability Weights (with V12 ForceNet) ---
        ctx = scene_context(scene)
        X_pred, U_pred, sig_pred = traj_net(ctx, cfg)
        F_net = force_net(X_pred, U_pred, sig_pred)
        w_rate_net, w_acc_net = weight_net(X_pred, U_pred, sig_pred)
        ws_net = (X_pred, U_pred, sig_pred)

        # 1. Force Comp. (Fuel-Only)
        with redirect_stdout(io.StringIO()):
            Xb1, Ub1, sigb1, _, _ = planner(*zero_w, warm_start_trajectory=ws_net, force_sequence=F_net)
        resb1 = simulate_tracking(Xb1, Ub1, sigb1, control_rate=control_rate, sim_rate=sim_rate,
                                  rocket=Rocket6DoFDiff(env_params=scene["environment"]))
        cases["p2b_force_fuel"] = _pack_case(Xb1, sigb1, resb1, F_net, None)

        # 2. Force Comp. + Fixed Weights (0.01)
        with redirect_stdout(io.StringIO()):
            Xb2, Ub2, sigb2, _, _ = planner(*fixed_w, warm_start_trajectory=ws_net, force_sequence=F_net)
        resb2 = simulate_tracking(Xb2, Ub2, sigb2, control_rate=control_rate, sim_rate=sim_rate,
                                  rocket=Rocket6DoFDiff(env_params=scene["environment"]))
        cases["p2b_force_fixed"] = _pack_case(Xb2, sigb2, resb2, F_net, None)

        # 3. Proposed Co-Opt. (V12 WeightNet + ForceNet)
        with redirect_stdout(io.StringIO()):
            Xb3, Ub3, sigb3, _, _ = planner(w_rate_net, w_acc_net, warm_start_trajectory=ws_net, force_sequence=F_net)
        resb3 = simulate_tracking(Xb3, Ub3, sigb3, control_rate=control_rate, sim_rate=sim_rate,
                                  rocket=Rocket6DoFDiff(env_params=scene["environment"]))
        cases["p2b_proposed"] = _pack_case(Xb3, sigb3, resb3, F_net, None)

    # 4. Full 6-DOF SCvx (shared by Part 2A and Part 2B)
    env = scene["environment"]
    scvx_cfg = SixDoFConfig(
        K=20, max_iterations=200, solver="ECOS",
        tilt_margin_deg=0.2, max_gimbal_deg=10.0,
        k_drag=float(env.get("k_drag", 3.0)),
        H_scale=float(env.get("H_scale", 8.4)),
        wind_y=float(env.get("wind_y", 0.0)),
        gust_alt_min=float(env.get("gust_alt_min", 0.5)),
        gust_alt_max=float(env.get("gust_alt_max", 1.0)),
        fail_on_nonconvergence=False,
        r_init=np.asarray(scene["r_init"], dtype=float),
        v_init=np.asarray(scene["v_init"], dtype=float),
        eta_init=np.array([0.0, float(scene["eta_init"][0]), float(scene["eta_init"][1])], dtype=float),
        omega_init=np.zeros(3, dtype=float),
    )
    scvx_planner = SCvxPlanner(scvx_cfg)
    with redirect_stdout(io.StringIO()):
        scvx_planner.compile_problem()
        scvx_res = scvx_planner.solve(compute_rollout=False)
    substeps = max(25, int(np.ceil(scvx_res.sigma * sim_rate / (scvx_cfg.K - 1))))
    _, X_dense, U_dense = SixDoFDynamics(scvx_cfg).dense_rollout(
        scvx_res.U, scvx_res.sigma, substeps_per_interval=substeps,
    )
    X6_red = torch.as_tensor(X_dense, dtype=torch.float64)
    U6_red = torch.as_tensor(U_dense, dtype=torch.float64)
    sig6 = torch.as_tensor(float(scvx_res.sigma), dtype=torch.float64)
    rocket6 = Rocket6DoFDiff(env_params=env)
    rocket6.max_gimbal_deg = 10.0
    res6_cl = simulate_tracking(
        X6_red, U6_red, sig6, control_rate=control_rate, sim_rate=sim_rate, rocket=rocket6,
    )
    cases["scvx_6dof"] = _pack_case(X6_red, sig6, res6_cl, None, None)

    # Save raw data to .npz and summary to .json
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    npz_payload: dict[str, np.ndarray] = {
        "w_rate_net": _np(w_rate_net),
        "w_acc_net": _np(w_acc_net),
        "tau_w_rate": np.linspace(0.0, 1.0, len(w_rate_net)),
        "tau_w_acc": np.linspace(0.0, 1.0, len(w_acc_net)),
    }
    summary: dict[str, dict] = {}
    for key, pack in cases.items():
        summary[key] = pack["metrics"]
        for field, arr in pack.items():
            if field != "metrics":
                npz_payload[f"{key}__{field}"] = np.asarray(arr, dtype=np.float64)

    np.savez_compressed(DATA_DIR / "exp_b_data.npz", **npz_payload)
    (DATA_DIR / "exp_b_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return npz_payload, summary


def load_saved() -> tuple[dict[str, np.ndarray], dict]:
    npz = np.load(DATA_DIR / "exp_b_data.npz")
    data = {k: npz[k] for k in npz.files}
    summary = json.loads((DATA_DIR / "exp_b_summary.json").read_text(encoding="utf-8"))
    return data, summary


def plot_part2a_tracking(data: dict[str, np.ndarray]) -> None:
    """Standalone position tracking plots in physical units [m] vs physical time [s]."""
    apply_pub_style()

    panels = [
        ("p2a_fuel_only", "ss_track_fuel"),
        ("p2a_drag_only", "ss_track_drag"),
        ("p2a_drag_att", "ss_track_drag_att"),
        ("scvx_6dof", "ss_track_6dof"),
    ]
    comp_colors = [PALETTE["red"], PALETTE["blue"], PALETTE["green"]]
    comp_names = [r"$r_x$", r"$r_y$", r"$r_z$"]

    for key, stem in panels:
        fig, ax = plt.subplots(figsize=(4.8, 3.1))
        t_s = data[f"{key}__tau"] * float(data[f"{key}__sigma"][0]) * T_REF_S
        y_m = data[f"{key}__y"][1:4] * L_REF_M
        ref_m = data[f"{key}__ref"][1:4] * L_REF_M

        # Plot Tracked first (col 1) and Ref second (col 2) for clean 2-column legend alignment
        for i in range(3):
            ax.plot(t_s, y_m[i], color=comp_colors[i], lw=1.35, ls="-", label=f"Tracked {comp_names[i]}")
        for i in range(3):
            ax.plot(t_s, ref_m[i], color=comp_colors[i], lw=1.1, ls="--", alpha=0.88, label=f"Ref {comp_names[i]}")

        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Position [m]")
        ax.set_xlim(0.0, float(t_s[-1]))
        ax.set_ylim(-900.0, 1550.0)
        ax.grid(True)
        ax.legend(ncol=2, loc="upper right", fontsize=9.8, handlelength=2.1, columnspacing=0.9)

        save_figure(fig, FIG_DIR, stem)
        print(f"Saved: {stem}.png/.pdf")


def plot_part2a_forces(data: dict[str, np.ndarray]) -> None:
    """Standalone residual-force plots in physical units [MN] vs physical time [s]."""
    apply_pub_style()

    panels = [
        ("p2a_fuel_only", "ss_force_fuel", False),
        ("p2a_drag_only", "ss_force_drag", True),
        ("p2a_drag_att", "ss_force_drag_att", True),
        ("scvx_6dof", "ss_force_6dof", False),
    ]
    comp_colors = [PALETTE["red"], PALETTE["blue"], PALETTE["green"]]
    axes_lbl = ["x", "y", "z"]

    for key, stem, show_comp in panels:
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        t_s = data[f"{key}__tau"] * float(data[f"{key}__sigma"][0]) * T_REF_S
        f_act = data[f"{key}__actual_force"] * F_REF_MN
        f_cmp = data[f"{key}__comp_force"] * F_REF_MN

        # Plot Actual first (col 1) and Comp. second (col 2) for clean 2-column legend alignment
        for i in range(3):
            ax.plot(
                t_s, f_act[i], color=comp_colors[i], lw=1.35, ls="-",
                label=rf"Actual $F_{{\mathrm{{res}},{axes_lbl[i]}}}$",
            )
        if show_comp:
            for i in range(3):
                ax.plot(
                    t_s, f_cmp[i], color=comp_colors[i], lw=1.1, ls="--", alpha=0.88,
                    label=rf"Comp. $\hat{{F}}_{{\mathrm{{res}},{axes_lbl[i]}}}$",
                )

        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Residual force [MN]")
        ax.set_xlim(0.0, float(t_s[-1]))
        ax.set_ylim(-2.6, 4.5)
        ax.grid(True)
        ax.legend(
            ncol=2 if show_comp else 1,
            loc="upper right",
            fontsize=9.4,
            handlelength=2.1,
            columnspacing=0.9,
        )

        save_figure(fig, FIG_DIR, stem)
        print(f"Saved: {stem}.png/.pdf")


def plot_part2b_attitude_causal(data: dict[str, np.ndarray]) -> None:
    """Standalone attitude causal figures: weights, yaw rate, yaw accel, and gimbal deflection."""
    apply_pub_style()

    # 1. Learned vs fixed trackability weights
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.plot(data["tau_w_rate"], data["w_rate_net"], color=PALETTE["red"], lw=1.35, marker="o", ms=3.0,
            label=r"Learned $w_\omega(\tau)$")
    ax.plot(data["tau_w_acc"], data["w_acc_net"], color=PALETTE["blue"], lw=1.35, marker="s", ms=3.0,
            label=r"Learned $w_\alpha(\tau)$")
    ax.axhline(0.01, color=PALETTE["gray"], lw=1.1, ls="--", label="Fixed weight")
    ax.set_xlabel("Normalized time")
    ax.set_ylabel("Penalty weight")
    ax.set_xlim(0.0, 1.0)
    w_ymax = max(float(np.max(data["w_rate_net"])), float(np.max(data["w_acc_net"])), 0.05) * 1.15
    ax.set_ylim(-0.002, w_ymax)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=9.8)
    save_figure(fig, FIG_DIR, "ss_att_weights")
    print("Saved: ss_att_weights.png/.pdf")

    methods_2b = [
        ("p2b_force_fuel", "Fuel-Only", PALETTE["gray"], ":", 1.25),
        ("p2b_force_fixed", "Fixed Weights", PALETTE["blue"], "--", 1.25),
        ("p2b_proposed", "Learned Weights", PALETTE["red"], "-", 1.45),
        ("scvx_6dof", "6-DOF SCP", PALETTE["orange"], "-.", 1.25),
    ]

    # 2. Yaw angular rate [deg/s]
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for key, lbl, col, ls, lw in methods_2b:
        ax.plot(data[f"{key}__tau"], data[f"{key}__yaw_rate_deg_s"], color=col, ls=ls, lw=lw, label=lbl)
    ax.set_xlabel("Normalized time")
    ax.set_ylabel("Yaw rate [deg/s]")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-21.0, 34.0)
    ax.grid(True)
    ax.legend(loc="upper right", ncol=2, fontsize=8.4, columnspacing=0.8, handlelength=2.0)
    save_figure(fig, FIG_DIR, "ss_att_rate")
    print("Saved: ss_att_rate.png/.pdf")

    # 3. Yaw angular acceleration [deg/s^2]
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for key, lbl, col, ls, lw in methods_2b:
        ax.plot(data[f"{key}__tau"], data[f"{key}__yaw_acc_deg_s2"], color=col, ls=ls, lw=lw, label=lbl)
    ax.set_xlabel("Normalized time")
    ax.set_ylabel(r"Yaw accel. [deg/s$^2$]")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-14.0, 19.5)
    ax.grid(True)
    ax.legend(loc="upper center", ncol=2, fontsize=8.4, columnspacing=0.8, handlelength=2.0)
    save_figure(fig, FIG_DIR, "ss_att_acc")
    print("Saved: ss_att_acc.png/.pdf")

    # 4. Engine gimbal deflection [deg]
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for key, lbl, col, ls, lw in methods_2b:
        ax.plot(data[f"{key}__tau"], data[f"{key}__gimbal_deg"], color=col, ls=ls, lw=lw, label=lbl)
    ax.axhline(10.0, color="#1A202C", lw=0.95, ls="-", alpha=0.65, label=r"Limit ($10^\circ$)")
    ax.set_xlabel("Normalized time")
    ax.set_ylabel("Gimbal angle [deg]")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.4, 15.2)
    ax.set_yticks([0, 2, 4, 6, 8, 10, 12, 14])
    ax.grid(True)
    ax.legend(loc="upper center", ncol=2, fontsize=8.2, columnspacing=0.8, handlelength=2.0)
    save_figure(fig, FIG_DIR, "ss_att_gimbal")
    print("Saved: ss_att_gimbal.png/.pdf")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.plot_only:
        data, summary = load_saved()
    else:
        data, summary = run_simulations()

    plot_part2a_tracking(data)
    plot_part2a_forces(data)
    plot_part2b_attitude_causal(data)

    print("\n=== Part 2 (Single Planar Scene) Summary ===")
    for k, m in summary.items():
        print(
            f"{k:<18s} | Pos {m['position_error_m']:.5f} | Vel {m['velocity_error_mps']:.5f} | "
            f"Att {m['attitude_error_deg']:.2f}° | Rate {m['rate_error_deg_s_phys']:.2f}°/s | "
            f"Max|w_z| {m['max_yaw_rate_deg_s']:.2f}°/s | Max|a_z| {m['max_yaw_acc_deg_s2']:.2f}°/s² | "
            f"MaxGimbal {m['max_gimbal_deg']:.2f}° (sat {m['gimbal_sat_pct']:.1f}%) | "
            f"Fuel {m['fuel_kg']:.4f}"
        )


if __name__ == "__main__":
    main()
