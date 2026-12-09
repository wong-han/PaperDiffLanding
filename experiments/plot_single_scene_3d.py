"""
Generate four standalone publication-quality 3D PLANNED trajectory subfigures
matching the four configurations of Section IV.B (Part 2A):
  (a) 3-DOF Fuel-Only          -> ss_plan_3d_fuel.{png,pdf}
  (b) Drag Comp. Only          -> ss_plan_3d_drag.{png,pdf}
  (c) Drag + Attitude Comp.    -> ss_plan_3d_drag_att.{png,pdf}
  (d) Full 6-DOF SCvx          -> ss_plan_3d_6dof.{png,pdf}

All four panels use dense continuous-time dynamics integration (RK4 FOH rollout for
the three 3-DOF planners; SixDoFDynamics.dense_rollout for Full 6-DOF SCvx), and
display:
  - Smooth 3D planned trajectory + ground projection
  - Rocket attitude arrows (+x_B, dark navy) and lengthened thrust plume arrows (-T_I, orange)
  - Lower-left 2D Terminal Zoom inset (r_y vs r_x, altitude <= 105 m) also showing
    rocket attitude and thrust direction arrows.

Saves PNG/PDF to image/.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
V13_DIR = EXP_DIR.parent
FIG_DIR = V13_DIR / "image"
CACHE_PATH = EXP_DIR / "data" / "ss_plan_3d_v2_cache.npz"

for _p in (str(EXP_DIR), str(V13_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plot_style import L_REF_M, PALETTE, apply_pub_style, save_figure  # noqa: E402
from u1_pipeline_common import (  # noqa: E402
    configure_scene,
    fuel_only_weights,
    sample_force_at_nodes,
    sample_scene,
    vector_rms,
)
from z1_planner_cvx_a import ConvexSCPPlanner, ReducedMoreConfig, ReducedMoreModel  # noqa: E402
from z3_sim_env_diff import Rocket6DoFDiff, simulate_tracking  # noqa: E402
from scvx_6dof import SCvxPlanner, SixDoFConfig, SixDoFDynamics  # noqa: E402

torch.set_default_dtype(torch.float64)


def _np(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _build_planar_scene() -> dict:
    scene = sample_scene(0)
    scene["r_init"] = np.array([1.40, -0.78, 0.0], dtype=float)
    scene["v_init"] = np.array([-0.42, 0.28, 0.0], dtype=float)
    scene["eta_init"] = np.deg2rad(np.array([0.0, -18.0], dtype=float))
    scene["environment"].update({"k_drag": 3.0, "H_scale": 8.4, "wind_y": 0.0})
    return scene


def _rotation_matrix_np(phi: float, theta: float, psi: float) -> np.ndarray:
    c_phi, s_phi = np.cos(phi), np.sin(phi)
    c_th, s_th = np.cos(theta), np.sin(theta)
    c_psi, s_psi = np.cos(psi), np.sin(psi)
    R_x = np.array([[1.0, 0.0, 0.0], [0.0, c_phi, -s_phi], [0.0, s_phi, c_phi]])
    R_y = np.array([[c_th, 0.0, s_th], [0.0, 1.0, 0.0], [-s_th, 0.0, c_th]])
    R_z = np.array([[c_psi, -s_psi, 0.0], [s_psi, c_psi, 0.0], [0.0, 0.0, 1.0]])
    return R_z @ R_y @ R_x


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
    applied_used = applied.clone()

    for _ in range(1, max_iters + 1):
        try:
            with redirect_stdout(io.StringIO()):
                X_next, U_next, sig_next, _, _ = planner(
                    *weights,
                    warm_start_trajectory=(X_cur, U_cur, sig_cur),
                    force_sequence=applied,
                )
        except RuntimeError:
            break

        applied_used = applied.clone()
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
        applied = measured
        if change <= tol:
            break

    return X_cur, U_cur, sig_cur, applied_used


def _rollout_3dof_plan(
    model: ReducedMoreModel,
    X_plan: torch.Tensor,
    U_plan: torch.Tensor,
    sigma: torch.Tensor | float,
    force_sequence: torch.Tensor | None = None,
    substeps_per_interval: int = 15,
) -> dict[str, np.ndarray]:
    """Dense RK4 continuous-time dynamics rollout for the 3-DOF FOH planned trajectory."""
    X = _np(X_plan)  # (7, K)
    U = _np(U_plan)  # (3, K): [tx, theta, psi]
    sig = float(sigma.detach()) if isinstance(sigma, torch.Tensor) else float(sigma)
    K = X.shape[1]
    F_seq = _np(force_sequence) if force_sequence is not None else np.zeros((3, K), dtype=np.float64)

    N_dense = (K - 1) * substeps_per_interval + 1
    X_dense = np.zeros((7, N_dense), dtype=np.float64)
    U_dense = np.zeros((3, N_dense), dtype=np.float64)
    tau_dense = np.linspace(0.0, 1.0, N_dense)

    dt = sig / ((K - 1) * substeps_per_interval)
    x_cur = X[:, 0].copy()
    X_dense[:, 0] = x_cur
    U_dense[:, 0] = U[:, 0]

    idx = 0
    for k in range(K - 1):
        u0, u1 = U[:, k], U[:, k + 1]
        f0, f1 = F_seq[:, k], F_seq[:, k + 1]
        for s in range(substeps_per_interval):
            a0 = s / substeps_per_interval
            am = (s + 0.5) / substeps_per_interval
            a1 = (s + 1.0) / substeps_per_interval

            u_a0 = (1.0 - a0) * u0 + a0 * u1
            u_am = (1.0 - am) * u0 + am * u1
            u_a1 = (1.0 - a1) * u0 + a1 * u1

            f_a0 = (1.0 - a0) * f0 + a0 * f1
            f_am = (1.0 - am) * f0 + am * f1
            f_a1 = (1.0 - a1) * f0 + a1 * f1

            k1 = model.f(x_cur, u_a0, f_a0)
            k2 = model.f(x_cur + 0.5 * dt * k1, u_am, f_am)
            k3 = model.f(x_cur + 0.5 * dt * k2, u_am, f_am)
            k4 = model.f(x_cur + dt * k3, u_a1, f_a1)
            x_cur = x_cur + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            idx += 1
            X_dense[:, idx] = x_cur
            U_dense[:, idx] = u_a1

    # Convert U_dense = [tx, theta, psi] into exact body axis +x_B and inertial thrust T_I
    tx = U_dense[0]
    th = U_dense[1]
    psi = U_dense[2]
    body_axis_I = np.vstack([
        np.cos(psi) * np.cos(th),
        np.sin(psi) * np.cos(th),
        -np.sin(th),
    ])
    thrust_I = body_axis_I * tx[None, :]

    return {
        "r_m": X_dense[1:4] * L_REF_M,
        "body_axis_I": body_axis_I,
        "thrust_I": thrust_I,
        "tau": tau_dense,
    }


def _pack_6dof_plan(X_dense: np.ndarray, U_dense: np.ndarray) -> dict[str, np.ndarray]:
    N = X_dense.shape[1]
    tau = np.linspace(0.0, 1.0, N)
    body_axis_I = np.zeros((3, N), dtype=np.float64)
    thrust_I = np.zeros((3, N), dtype=np.float64)
    for k in range(N):
        R_IB = _rotation_matrix_np(X_dense[7, k], X_dense[8, k], X_dense[9, k])
        body_axis_I[:, k] = R_IB @ np.array([1.0, 0.0, 0.0])
        thrust_I[:, k] = R_IB @ U_dense[:, k]

    return {
        "r_m": X_dense[1:4] * L_REF_M,
        "body_axis_I": body_axis_I,
        "thrust_I": thrust_I,
        "tau": tau,
    }


def compute_planned_cases(control_rate: int = 100, sim_rate: int = 500) -> dict[str, dict[str, np.ndarray]]:
    scene = _build_planar_scene()
    cfg = ReducedMoreConfig(K=20, max_omega_deg=600.0, max_ang_acc_deg=600.0)
    configure_scene(cfg, scene)
    model = ReducedMoreModel(cfg)
    planner = ConvexSCPPlanner(cfg, model, solver="ECOS")
    with redirect_stdout(io.StringIO()):
        planner.compile_problem()

    zero_w = fuel_only_weights(cfg)
    cold_ws = planner.model.initialize_trajectory()

    out: dict[str, dict[str, np.ndarray]] = {}
    with torch.no_grad():
        # (a) 3-DOF Fuel-Only
        with redirect_stdout(io.StringIO()):
            X1, U1, sig1, _, _ = planner(*zero_w, warm_start_trajectory=cold_ws, force_sequence=None)
        res1 = simulate_tracking(
            X1, U1, sig1, control_rate=control_rate, sim_rate=sim_rate,
            rocket=Rocket6DoFDiff(env_params=scene["environment"]),
        )
        out["fuel"] = _rollout_3dof_plan(model, X1, U1, sig1, None, substeps_per_interval=15)

        # (b) Drag Comp. Only
        X2, U2, sig2, F2 = _run_fixed_point(
            planner, cfg, zero_w, (X1, U1, sig1), res1, scene,
            include_attitude=False, control_rate=control_rate, sim_rate=sim_rate,
        )
        out["drag"] = _rollout_3dof_plan(model, X2, U2, sig2, F2, substeps_per_interval=15)

        # (c) Drag + Attitude Comp.
        X3, U3, sig3, F3 = _run_fixed_point(
            planner, cfg, zero_w, (X1, U1, sig1), res1, scene,
            include_attitude=True, control_rate=control_rate, sim_rate=sim_rate,
        )
        out["drag_att"] = _rollout_3dof_plan(model, X3, U3, sig3, F3, substeps_per_interval=15)

    # (d) Full 6-DOF SCvx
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
    _, X_dense, U_dense = SixDoFDynamics(scvx_cfg).dense_rollout(
        scvx_res.U, scvx_res.sigma, substeps_per_interval=15,
    )
    out["6dof"] = _pack_6dof_plan(X_dense, U_dense)

    for name, pack in out.items():
        r = pack["r_m"]
        mask = r[0] <= 120.0
        print(
            f"{name:10s} | start=({r[0,0]:.1f}, {r[1,0]:.1f}, {r[2,0]:.1f}) m "
            f"| end=({r[0,-1]:.2f}, {r[1,-1]:.2f}, {r[2,-1]:.2f}) m "
            f"| max_ry(alt<=120)={np.max(r[1, mask]):.2f} m"
        )
    return out


def plot_single_panel(pack: dict[str, np.ndarray], stem: str, traj_color: str) -> None:
    apply_pub_style()
    plt.rcParams.update({
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "axes.labelsize": 11.5,
    })

    fig = plt.figure(figsize=(5.4, 4.5))
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.02, right=0.87, bottom=0.14, top=0.97)

    r = pack["r_m"]
    b = pack["body_axis_I"]
    t = pack["thrust_I"]
    tau = pack["tau"]

    # Planned trajectory + subtle ground shadow
    ax.plot(r[1], r[2], r[0], color=traj_color, ls="-", lw=2.1, zorder=4)
    ax.plot(r[1], r[2], np.zeros_like(r[0]), color=traj_color, ls=":", lw=0.9, alpha=0.38, zorder=1)

    # Sample 9 well-spaced points from start down to touchdown
    sample_taus = [0.0, 0.12, 0.24, 0.36, 0.48, 0.60, 0.72, 0.84, 0.99]
    sample_idx = [int(np.argmin(np.abs(tau - st))) for st in sample_taus]

    body_len = 140.0       # rocket attitude arrow length [m]
    thrust_scale = 45.0    # lengthened thrust plume arrow scale [m / nondim force]

    for idx in sample_idx:
        px, py, pz = r[1, idx], r[2, idx], r[0, idx]
        bx, by, bz = b[1, idx], b[2, idx], b[0, idx]
        tx, ty, tz = t[1, idx], t[2, idx], t[0, idx]

        ax.scatter([px], [py], [pz], color="#1A202C", s=13, zorder=6)

        # Rocket attitude arrow (+x_B, nose-up)
        ax.quiver(
            px, py, pz,
            bx * body_len, by * body_len, bz * body_len,
            color="#1A202C",
            linewidth=1.55,
            arrow_length_ratio=0.28,
            zorder=7,
        )

        # Thrust plume arrow (-T_I, scaled by |T|), clipped above ground at very last node
        plume_vec = np.array([-tx, -ty, -tz]) * thrust_scale
        if pz > 50.0:
            if pz + plume_vec[2] < 0.0 and plume_vec[2] < -1e-6:
                scale_clip = (pz - 5.0) / (-plume_vec[2])
                plume_vec = plume_vec * max(scale_clip, 0.25)
            ax.quiver(
                px, py, pz,
                plume_vec[0], plume_vec[1], plume_vec[2],
                color=PALETTE["orange"],
                linewidth=1.55,
                arrow_length_ratio=0.22,
                zorder=6,
            )

    ax.set_xlabel(r"$r_y$ [m]", labelpad=7)
    ax.set_ylabel(r"$r_z$ [m]", labelpad=7)
    ax.set_zlabel(r"$r_x$ [m]", labelpad=6)

    ax.set_xlim(-860.0, 140.0)
    ax.set_ylim(-250.0, 250.0)
    ax.set_zlim(0.0, 1580.0)
    ax.set_xticks([-800, -600, -400, -200, 0])
    ax.set_yticks([-200, 0, 200])
    ax.set_zticks([0, 300, 600, 900, 1200, 1500])

    ax.set_box_aspect((1.15, 0.50, 1.15), zoom=0.79)
    ax.view_init(elev=17, azim=-66)

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((0.97, 0.98, 0.99, 0.65))
        axis.pane.set_edgecolor("#CBD5E0")
        axis._axinfo["grid"]["color"] = "#DCE2E8"
        axis._axinfo["grid"]["linestyle"] = "--"
        axis._axinfo["grid"]["linewidth"] = 0.55

    # 2D Terminal Zoom-In Inset (r_y vs r_x, altitude <= 105 m) in the upper-right empty region
    ax_in = fig.add_axes([0.46, 0.61, 0.185, 0.22])
    ax_in.axvline(0.0, color="#64748B", ls="--", lw=0.8, alpha=0.85, zorder=1)
    ax_in.plot(r[1], r[0], color=traj_color, lw=1.85, zorder=3)

    # Compact rocket attitude and thrust plume arrows inside the terminal zoom inset
    target_alts = [84.0, 56.0, 30.0, 8.0]
    term_indices = [int(np.argmin(np.abs(r[0] - h_tgt))) for h_tgt in target_alts]
    for tidx in term_indices:
        ry_pt, rx_pt = r[1, tidx], r[0, tidx]
        by_pt, bx_pt = b[1, tidx], b[0, tidx]
        ty_pt, tx_pt = t[1, tidx], t[0, tidx]

        ax_in.scatter([ry_pt], [rx_pt], color="#1A202C", s=8, zorder=6)
        # Compact rocket attitude arrow (+x_B)
        ax_in.quiver(
            ry_pt, rx_pt, by_pt, bx_pt,
            angles="uv", scale_units="inches", scale=6.2,
            color="#1A202C", width=0.015, headwidth=3.5, headlength=4.0, zorder=6,
        )
        # Compact thrust plume direction arrow (-T_I)
        if rx_pt > 12.0:
            ax_in.quiver(
                ry_pt, rx_pt, -ty_pt, -tx_pt,
                angles="uv", scale_units="inches", scale=32.0,
                color=PALETTE["orange"], width=0.014, headwidth=3.4, headlength=3.8, zorder=5,
            )

    ax_in.set_xlim(-16.0, 6.0)
    ax_in.set_ylim(-2.0, 108.0)
    ax_in.set_xticks([-15, 0, 5])
    ax_in.set_yticks([0, 50, 100])
    ax_in.tick_params(labelsize=10.0, pad=2.5)
    ax_in.set_xlabel(r"$r_y$ [m]", fontsize=11.0, labelpad=2.0)
    ax_in.set_ylabel(r"$r_x$ [m]", fontsize=11.0, labelpad=2.0)
    ax_in.set_title("Terminal Zoom", fontsize=10.5, pad=3.5)
    ax_in.grid(True, lw=0.4, alpha=0.65)
    ax_in.set_facecolor("white")
    for spine in ax_in.spines.values():
        spine.set_edgecolor("#475569")
        spine.set_linewidth(0.8)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    # Tight custom crop box (in inches on the 5.4 x 4.5 figure) to remove excess top/left/bottom whitespace
    crop_box = Bbox.from_extents(1.12, 0.72, 4.25, 4.00)
    fig.savefig(png_path, dpi=300, bbox_inches=crop_box)
    fig.savefig(pdf_path, bbox_inches=crop_box)
    plt.close(fig)
    print(f"Saved: {png_path.name}, {pdf_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true", help="Re-solve trajectories instead of using cache.")
    args = parser.parse_args()

    if CACHE_PATH.exists() and not args.recompute:
        npz = np.load(CACHE_PATH)
        cases = {
            k: {f: npz[f"{k}__{f}"] for f in ("r_m", "body_axis_I", "thrust_I", "tau")}
            for k in ("fuel", "drag", "drag_att", "6dof")
        }
    else:
        cases = compute_planned_cases()
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {f"{k}__{f}": arr for k, pack in cases.items() for f, arr in pack.items()}
        np.savez_compressed(CACHE_PATH, **payload)

    panel_specs = [
        ("fuel", "ss_plan_3d_fuel", PALETTE["blue"]),
        ("drag", "ss_plan_3d_drag", PALETTE["purple"]),
        ("drag_att", "ss_plan_3d_drag_att", PALETTE["red"]),
        ("6dof", "ss_plan_3d_6dof", PALETTE["green"]),
    ]
    for key, stem, color in panel_specs:
        plot_single_panel(cases[key], stem, color)


if __name__ == "__main__":
    main()
