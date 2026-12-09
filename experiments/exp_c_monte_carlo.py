"""
Monte Carlo 200-scene comparison of four guidance strategies in physical units (starship.md).

Generates standalone individual figures (PNG + PDF) for LaTeX subfigure assembly:
  - mc_err_pos, mc_err_vel, mc_err_att, mc_err_rate
  - mc_disp_pos, mc_disp_vel, mc_disp_att, mc_disp_rate
  - mc_fuel, mc_flight_time, mc_plan_time

Saves raw arrays to data/exp_c_data.npz and physical-unit summary to data/exp_c_summary.json.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Ellipse, Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.pyplot as plt
import numpy as np

from plot_style import (
    L_REF_M,
    M_REF_T,
    PALETTE,
    T_REF_S,
    V_REF_MPS,
    apply_pub_style,
    save_figure,
)

EXP_DIR = Path(__file__).resolve().parent
V13_DIR = EXP_DIR.parent
DATA_DIR = EXP_DIR / "data"
FIG_DIR = V13_DIR / "image"

METHODS = [
    {
        "key": "fuel_only",
        "label": "3-DOF w. Drag",
        "short": "3-DOF\nw. Drag",
        "color": PALETTE["gray"],
        "csv": V13_DIR / "validation" / "ablation" / "g1_3dof_drag" / "one_shot_metrics.csv",
    },
    {
        "key": "fixed_forcenet",
        "label": "Proposed w. Fixed Weights",
        "short": "Proposed w.\nFixed Weights",
        "color": PALETTE["blue"],
        "csv": V13_DIR / "validation" / "ablation" / "g3_fixed_weights" / "one_shot_metrics.csv",
    },
    {
        "key": "proposed",
        "label": "Proposed Full Method",
        "short": "Proposed\nFull Method",
        "color": PALETTE["red"],
        "csv": V13_DIR / "validation" / "one_shot_metrics.csv",
    },
    {
        "key": "scvx_6dof",
        "label": "6-DOF SCP",
        "short": "6-DOF\nSCP",
        "color": PALETTE["orange"],
        "csv": V13_DIR / "validation" / "ablation" / "g6_full_6dof_scvx" / "one_shot_metrics.csv",
    },
]


def _load_csv_arrays(csv_path: Path) -> dict[str, np.ndarray]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"Empty CSV: {csv_path}")

    def _col(names: tuple[str, ...], default: float = np.nan) -> np.ndarray:
        vals = []
        for r in rows:
            v = None
            for n in names:
                if n in r and r[n] != "":
                    v = r[n]
                    break
            if v is None:
                vals.append(default)
            elif v in ("True", "true"):
                vals.append(1.0)
            elif v in ("False", "false"):
                vals.append(0.0)
            else:
                vals.append(float(v))
        return np.asarray(vals, dtype=np.float64)

    if "status" in rows[0]:
        plan_ok = np.asarray([1.0 if r.get("status", "") == "ok" else 0.0 for r in rows], dtype=np.float64)
    else:
        plan_ok = _col(("plan_success", "success"), default=1.0)

    pos_nd = _col(("position_error_m",))
    vel_nd = _col(("velocity_error_mps",))
    att_deg = _col(("attitude_error_deg",))
    rate_deg_s = _col(("rate_error_deg_s",)) / T_REF_S

    if any(k in rows[0] for k in ("landing_success", "landed")):
        land_ok = _col(("landing_success", "landed"), default=0.0)
    else:
        land_ok = ((plan_ok > 0.5) & np.isfinite(pos_nd) & np.isfinite(vel_nd)
                   & (pos_nd <= 0.05) & (vel_nd <= 0.05)).astype(np.float64)

    return {
        "plan_ok": plan_ok,
        "land_ok": land_ok,
        "pos_err_m": pos_nd * L_REF_M,
        "vel_err_mps": vel_nd * V_REF_MPS,
        "att_err_deg": att_deg,
        "rate_err_deg_s": rate_deg_s,
        "term_pos_y_m": _col(("term_pos_y",)) * L_REF_M,
        "term_pos_z_m": _col(("term_pos_z",)) * L_REF_M,
        "term_vel_y_mps": _col(("term_vel_y",)) * V_REF_MPS,
        "term_vel_z_mps": _col(("term_vel_z",)) * V_REF_MPS,
        "term_pitch_deg": _col(("term_pitch_deg",)),
        "term_yaw_deg": _col(("term_yaw_deg",)),
        "term_rate_q_deg_s": _col(("term_rate_q_deg_s",)) / T_REF_S,
        "term_rate_r_deg_s": _col(("term_rate_r_deg_s",)) / T_REF_S,
        "fuel_t": _col(("fuel_kg",)) * M_REF_T,
        "flight_time_s": _col(("flight_time_s",)) * T_REF_S,
        "plan_time_s": _col(("planning_time_s", "solve_time_s")),
        "scp_iters": _col(("scp_iterations", "scp_iters", "iterations"), default=np.nan),
    }


def collect_and_save() -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw: dict[str, dict[str, np.ndarray]] = {}
    npz_payload: dict[str, np.ndarray] = {}
    summary: dict[str, dict] = {}

    for m in METHODS:
        key = m["key"]
        arrs = _load_csv_arrays(m["csv"])
        raw[key] = arrs
        for field, val in arrs.items():
            npz_payload[f"{key}__{field}"] = val

        ok = (
            (arrs["plan_ok"] > 0.5)
            & np.isfinite(arrs["pos_err_m"])
            & np.isfinite(arrs["att_err_deg"])
            & (arrs["att_err_deg"] <= 60.0)
        )
        n_total = int(len(arrs["plan_ok"]))
        n_plan = int(np.sum(arrs["plan_ok"] > 0.5))
        n_stable = int(np.sum(ok))
        n_land = int(np.sum(arrs["land_ok"] > 0.5))

        def _stats(a: np.ndarray) -> dict[str, float]:
            v = a[ok & np.isfinite(a)]
            return {
                "mean": float(np.mean(v)),
                "std": float(np.std(v)),
                "median": float(np.median(v)),
                "p5": float(np.percentile(v, 5)),
                "p95": float(np.percentile(v, 95)),
            }

        summary[key] = {
            "label": m["label"],
            "n_total": n_total,
            "n_stable": n_stable,
            "plan_success_pct": 100.0 * n_plan / max(n_total, 1),
            "land_success_pct": 100.0 * n_land / max(n_total, 1),
            "pos_err_m": _stats(arrs["pos_err_m"]),
            "vel_err_mps": _stats(arrs["vel_err_mps"]),
            "att_err_deg": _stats(arrs["att_err_deg"]),
            "rate_err_deg_s": _stats(arrs["rate_err_deg_s"]),
            "fuel_t": _stats(arrs["fuel_t"]),
            "flight_time_s": _stats(arrs["flight_time_s"]),
            "plan_time_s": _stats(arrs["plan_time_s"]),
        }

    np.savez_compressed(DATA_DIR / "exp_c_data.npz", **npz_payload)
    (DATA_DIR / "exp_c_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return raw, summary


def load_saved() -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    npz = np.load(DATA_DIR / "exp_c_data.npz")
    raw: dict[str, dict[str, np.ndarray]] = {m["key"]: {} for m in METHODS}
    for k in npz.files:
        mkey, field = k.split("__", 1)
        if mkey in raw:
            raw[mkey][field] = npz[k]
    summary = json.loads((DATA_DIR / "exp_c_summary.json").read_text(encoding="utf-8"))
    return raw, summary


def _draw_styled_boxplot(ax: plt.Axes, data_list: list[np.ndarray], colors: list[str], widths: float = 0.48):
    bp = ax.boxplot(
        data_list,
        positions=np.arange(1, len(data_list) + 1),
        widths=widths,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        medianprops={"color": "#1A202C", "linewidth": 1.25},
        whiskerprops={"color": "#4A5568", "linewidth": 0.9},
        capprops={"color": "#4A5568", "linewidth": 0.9},
    )
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.72)
        patch.set_edgecolor("#2D3748")
        patch.set_linewidth(0.85)
    means = [float(np.mean(d)) for d in data_list]
    ax.scatter(
        np.arange(1, len(data_list) + 1),
        means,
        marker="D",
        s=18,
        color="white",
        edgecolor="#1A202C",
        linewidth=0.8,
        zorder=5,
    )
    return bp


def plot_terminal_errors(raw: dict[str, dict[str, np.ndarray]]) -> None:
    """Standalone boxplots for terminal position, velocity, attitude, and angular rate."""
    apply_pub_style()
    colors = [m["color"] for m in METHODS]
    xlabels = [m["short"] for m in METHODS]

    # (stem, field, ylabel, low_lim, high_lim) — high_lim=None uses a single continuous axis
    specs = [
        ("mc_err_pos", "pos_err_m", "Position error [m]", (0.0, 38.0), (50.0, 300.0)),
        ("mc_err_vel", "vel_err_mps", "Velocity error [m/s]", (0.0, 3.0), (3.2, 42.0)),
        ("mc_err_att", "att_err_deg", "Attitude error [deg]", (0.0, 14.0), None),
        ("mc_err_rate", "rate_err_deg_s", "Body rate [deg/s]", (0.0, 5.5), None),
    ]

    for stem, field, ylabel, low_lim, high_lim in specs:
        data_list = []
        for m in METHODS:
            arrs = raw[m["key"]]
            ok = (
                (arrs["plan_ok"] > 0.5)
                & np.isfinite(arrs[field])
                & np.isfinite(arrs["att_err_deg"])
                & (arrs["att_err_deg"] <= 60.0)
            )
            data_list.append(arrs[field][ok])

        if high_lim is None:
            fig, ax = plt.subplots(figsize=(4.8, 3.4))
            _draw_styled_boxplot(ax, data_list, colors)
            ax.set_ylim(*low_lim)
            ax.set_xticks(np.arange(1, len(METHODS) + 1))
            ax.set_xticklabels(xlabels, fontsize=9.8)
            ax.set_ylabel(ylabel, labelpad=6, fontsize=13.5)
            ax.grid(True, axis="y")
        else:
            fig = plt.figure(figsize=(4.8, 3.4))
            gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 2.0], hspace=0.08)
            ax_top = fig.add_subplot(gs[0])
            ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

            _draw_styled_boxplot(ax_top, data_list, colors)
            _draw_styled_boxplot(ax_bot, data_list, colors)

            ax_top.set_ylim(*high_lim)
            ax_bot.set_ylim(*low_lim)

            ax_top.spines["bottom"].set_visible(False)
            ax_bot.spines["top"].set_visible(False)
            ax_top.tick_params(axis="x", which="both", bottom=False, top=True, labelbottom=False)
            ax_bot.tick_params(axis="x", which="both", top=False)

            ax_top.grid(True, axis="y")
            ax_bot.grid(True, axis="y")

            d = 0.014
            kw = dict(transform=ax_top.transAxes, color="#2D3748", clip_on=False, linewidth=0.85)
            ax_top.plot((-d, +d), (-d * 1.8, +d * 1.8), **kw)
            ax_top.plot((1 - d, 1 + d), (-d * 1.8, +d * 1.8), **kw)
            kw.update(transform=ax_bot.transAxes)
            ax_bot.plot((-d, +d), (1 - d, 1 + d), **kw)
            ax_bot.plot((1 - d, 1 + d), (1 - d, 1 + d), **kw)

            ax_bot.set_xticks(np.arange(1, len(METHODS) + 1))
            ax_bot.set_xticklabels(xlabels, fontsize=9.8)
            ax_bot.set_ylabel(ylabel, labelpad=6, fontsize=13.5)
            ax_bot.yaxis.set_label_coords(-0.15, 0.72)

        save_figure(fig, FIG_DIR, stem)
        print(f"Saved: {stem}.png/.pdf")


def _draw_cov_ellipse(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str, n_std: float = 3.0, ls: str = "-", lw: float = 1.2):
    if len(x) < 3:
        return
    cov = np.cov(x, y)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = eigvals.argsort()[::-1]
    eigvals = np.maximum(eigvals[order], 1e-12)
    eigvecs = eigvecs[:, order]
    angle = np.rad2deg(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    width, height = 2.0 * n_std * np.sqrt(eigvals)
    ax.add_patch(Ellipse(
        xy=(float(np.mean(x)), float(np.mean(y))),
        width=float(width), height=float(height), angle=float(angle),
        facecolor=color, alpha=0.08, edgecolor="none", zorder=3,
    ))
    ax.add_patch(Ellipse(
        xy=(float(np.mean(x)), float(np.mean(y))),
        width=float(width), height=float(height), angle=float(angle),
        facecolor="none", edgecolor=color, linewidth=lw, linestyle=ls, zorder=5,
    ))


def plot_dispersions(raw: dict[str, dict[str, np.ndarray]]) -> None:
    """Standalone 2D dispersion plots: 1:1 full-scale main view with lower-right Zoomed View."""
    apply_pub_style()

    all_methods = [
        ("fuel_only", "3-DOF w. Drag", PALETTE["gray"], "x", ":", 2),
        ("fixed_forcenet", "Proposed w. Fixed Weights", PALETTE["blue"], "o", "--", 3),
        ("proposed", "Proposed Full Method", PALETTE["red"], "^", "-", 4),
        ("scvx_6dof", "6-DOF SCP", PALETTE["orange"], "s", "-.", 5),
    ]

    # Equal X/Y span for strict 1:1 scale; shifted bounds reduce legend/inset occlusion
    # (stem, fx, fy, xlabel, ylabel, xlim, ylim, tick_step, zlim, ztick)
    specs = [
        ("mc_disp_pos", "term_pos_y_m", "term_pos_z_m",
         r"$r_y$ [m]", r"$r_z$ [m]", (-115.0, 125.0), (-125.0, 115.0), 50.0, 22.0, 15.0),
        ("mc_disp_vel", "term_vel_y_mps", "term_vel_z_mps",
         r"$v_y$ [m/s]", r"$v_z$ [m/s]", (-22.0, 22.0), (-22.0, 22.0), 10.0, 3.2, 2.0),
        ("mc_disp_att", "term_pitch_deg", "term_yaw_deg",
         r"Pitch $\theta$ [deg]", r"Yaw $\psi$ [deg]", (-16.0, 16.0), (-14.0, 18.0), 8.0, 5.2, 4.0),
        ("mc_disp_rate", "term_rate_q_deg_s", "term_rate_r_deg_s",
         r"$\omega_y$ [deg/s]", r"$\omega_z$ [deg/s]", (-8.0, 8.0), (-8.0, 8.0), 4.0, 2.8, 2.0),
    ]

    for stem, fx, fy, xl, yl, xlim, ylim, tstep, zlim, ztick in specs:
        fig, ax = plt.subplots(figsize=(5.0, 4.8))
        ax.axhline(0.0, color="#A0AEC0", lw=0.65, ls=":", zorder=1)
        ax.axvline(0.0, color="#A0AEC0", lw=0.65, ls=":", zorder=1)

        for key, lbl, col, mk, ls, zo in all_methods:
            arrs = raw[key]
            if key == "fuel_only":
                ok = (
                    (arrs["plan_ok"] > 0.5)
                    & np.isfinite(arrs[fx])
                    & np.isfinite(arrs[fy])
                    & (arrs["att_err_deg"] <= 60.0)
                )
            else:
                ok = (arrs["land_ok"] > 0.5) & np.isfinite(arrs[fx]) & np.isfinite(arrs[fy])
            x, y = arrs[fx][ok], arrs[fy][ok]
            kw = dict(s=10 if key == "fuel_only" else 7.5, color=col, marker=mk, alpha=0.45, label=lbl, zorder=zo)
            if mk == "x":
                kw["linewidths"] = 0.75
            else:
                kw["edgecolors"] = "none"
            ax.scatter(x, y, **kw)
            _draw_cov_ellipse(ax, x, y, color=col, n_std=2.5 if key == "fuel_only" else 3.0, ls=ls, lw=1.1)

        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        # Identical major tick spacing on both axes for strict 1:1 visual aspect
        xt_start = np.ceil(xlim[0] / tstep) * tstep
        yt_start = np.ceil(ylim[0] / tstep) * tstep
        ax.set_xticks(np.arange(xt_start, xlim[1] + 1e-6, tstep))
        ax.set_yticks(np.arange(yt_start, ylim[1] + 1e-6, tstep))
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True)
        ax.legend(loc="upper left", fontsize=9.2, markerscale=1.35)

        save_figure(fig, FIG_DIR, stem)
        print(f"Saved: {stem}.png/.pdf")


def plot_cost_efficiency(raw: dict[str, dict[str, np.ndarray]]) -> None:
    """Standalone linear-scale boxplots starting at zero with identical canvas dimensions."""
    apply_pub_style()
    colors = [m["color"] for m in METHODS]
    xlabels = [m["short"] for m in METHODS]

    specs = [
        ("mc_fuel", "fuel_t", "Fuel consumption [t]", 55.0),
        ("mc_flight_time", "flight_time_s", "Flight duration [s]", 38.0),
        ("mc_plan_time", "plan_time_s", "Planning time [s]", 2.6),
    ]

    for stem, field, ylabel, ymax in specs:
        fig, ax = plt.subplots(figsize=(4.6, 3.8))
        fig.subplots_adjust(left=0.22, right=0.97, top=0.96, bottom=0.22)
        data_list = []
        for m in METHODS:
            arrs = raw[m["key"]]
            ok = (
                (arrs["plan_ok"] > 0.5)
                & np.isfinite(arrs[field])
                & np.isfinite(arrs["att_err_deg"])
                & (arrs["att_err_deg"] <= 60.0)
            )
            data_list.append(arrs[field][ok])

        _draw_styled_boxplot(ax, data_list, colors, widths=0.48)
        ax.set_ylim(0.0, ymax)
        ax.set_ylabel(ylabel, fontsize=15.5)
        ax.set_xticks(np.arange(1, len(METHODS) + 1))
        ax.set_xticklabels(xlabels, fontsize=10.2)
        ax.tick_params(axis="y", labelsize=13.5)
        ax.grid(True, axis="y")

        save_figure(fig, FIG_DIR, stem, tight=False)
        print(f"Saved: {stem}.png/.pdf")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.plot_only:
        raw, summary = load_saved()
    else:
        raw, summary = collect_and_save()

    plot_terminal_errors(raw)
    plot_dispersions(raw)
    plot_cost_efficiency(raw)

    print("\n=== Monte Carlo (N=200, Physical Units) Summary ===")
    for m in METHODS:
        s = summary[m["key"]]
        print(
            f"{s['label']:<26s} | Land {s['land_success_pct']:5.1f}% | "
            f"Pos {s['pos_err_m']['mean']:.2f}±{s['pos_err_m']['std']:.2f} m | "
            f"Vel {s['vel_err_mps']['mean']:.2f}±{s['vel_err_mps']['std']:.2f} m/s | "
            f"Att {s['att_err_deg']['mean']:.2f}±{s['att_err_deg']['std']:.2f}° | "
            f"Rate {s['rate_err_deg_s']['mean']:.2f}±{s['rate_err_deg_s']['std']:.2f}°/s | "
            f"Fuel {s['fuel_t']['mean']:.1f} t | t_f {s['flight_time_s']['mean']:.1f} s | "
            f"t_plan {s['plan_time_s']['mean']:.3f} s"
        )


if __name__ == "__main__":
    main()
