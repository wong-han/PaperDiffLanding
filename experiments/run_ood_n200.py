"""Generate 200 OOD test scenes (1.5x dispersion) in v13 and evaluate v13 MLP vs Trajectory Branch."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import io, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
V13_DIR = EXP_DIR.parent
DATA_DIR = EXP_DIR / "data"
for p in (str(EXP_DIR), str(V13_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_a_trajnet import MatchedBranchMLP, compute_label_stds, eval_accuracy, set_seed, train_model, EPOCHS, SEED
from u1_pipeline_common import (
    BASE_ETA, BASE_R, BASE_V, configure_scene, fixed_attitude_weights,
    load_dataset, sample_force_at_nodes, sample_scene, scene_context, vector_rms,
)
from z1_planner_cvx_a import ConvexSCPPlanner, ReducedMoreConfig, ReducedMoreModel
from z3_sim_env_diff import Rocket6DoFDiff, simulate_tracking
from z6_traj_net import TrajectoryNet
from z9_force_correction_net import ForceCorrectionNet

torch.set_default_dtype(torch.float64)

_OOD_PLANNER = None
_OOD_CFG = None
_OOD_TRAJ = None
_OOD_FORCE = None


def _solve_ood_scene(seed: int) -> dict | None:
    global _OOD_PLANNER, _OOD_CFG, _OOD_TRAJ, _OOD_FORCE
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    rng = np.random.default_rng(seed)
    scene = sample_scene(0)
    r_init = BASE_R + rng.normal(size=3) * 0.30
    r_init[0] = max(float(r_init[0]), 0.85)
    horiz = float(np.hypot(r_init[1], r_init[2]))
    if horiz > 0.90 * r_init[0]:
        scale = 0.90 * r_init[0] / horiz
        r_init[1] *= scale
        r_init[2] *= scale
    v_init = BASE_V + rng.normal(size=3) * 0.30
    eta_init = BASE_ETA + rng.normal(size=2) * np.deg2rad(15.0)
    eta_norm = float(np.linalg.norm(eta_init))
    if eta_norm > np.deg2rad(50.0):
        eta_init = eta_init * (np.deg2rad(50.0) / eta_norm)

    scene["r_init"], scene["v_init"], scene["eta_init"] = r_init, v_init, eta_init

    if _OOD_PLANNER is None:
        _OOD_CFG = ReducedMoreConfig(K=20)
        _OOD_PLANNER = ConvexSCPPlanner(_OOD_CFG, ReducedMoreModel(_OOD_CFG), solver="ECOS")
        with redirect_stdout(io.StringIO()):
            _OOD_PLANNER.compile_problem()
        t_ck = torch.load(V13_DIR / "model" / "traj_net.pt", map_location="cpu", weights_only=False)
        _OOD_TRAJ = TrajectoryNet(hidden_dim=t_ck["hidden_dim"], latent_dim=t_ck.get("latent_dim", 64))
        _OOD_TRAJ.load_state_dict(t_ck["model"]); _OOD_TRAJ.eval()
        f_ck = torch.load(V13_DIR / "model" / "force_net_pretrained.pt", map_location="cpu", weights_only=False)
        _OOD_FORCE = ForceCorrectionNet(hidden_dim=f_ck["hidden_dim"], force_limit=f_ck["force_limit"], arch=f_ck.get("arch", "conv1d"))
        _OOD_FORCE.load_state_dict(f_ck["model"]); _OOD_FORCE.eval()

    cfg, planner = _OOD_CFG, _OOD_PLANNER
    configure_scene(cfg, scene)
    weights = fixed_attitude_weights(cfg, 0.01, 0.01)

    try:
        converged = False
        with torch.no_grad():
            X0, U0, s0 = _OOD_TRAJ(scene_context(scene), cfg)
            applied = _OOD_FORCE(X0, U0, s0).detach()
            warm_start = (X0.detach(), U0.detach(), s0.detach())
            for _ in range(12):
                with redirect_stdout(io.StringIO()):
                    X, U, sigma, _, _ = planner(*weights, warm_start_trajectory=warm_start, force_sequence=applied)
                res = simulate_tracking(
                    X, U, sigma, control_rate=100, sim_rate=200,
                    rocket=Rocket6DoFDiff(env_params=scene["environment"]),
                )
                measured = (
                    sample_force_at_nodes(res.drag_force_inertial, res.tau, cfg.K)
                    + sample_force_at_nodes(res.attitude_force_inertial, res.tau, cfg.K)
                )
                if vector_rms(measured - applied) <= 0.05:
                    converged = True
                    break
                applied = measured.detach()
                warm_start = (X.detach(), U.detach(), sigma.detach())
        if not converged:
            return None
        return {
            "context": scene_context(scene).cpu(),
            "X": X.detach().cpu(),
            "U": U.detach().cpu(),
            "sigma": sigma.detach().cpu().reshape(()),
        }
    except Exception:
        return None


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ood_path = DATA_DIR / "exp_a_gen_ood_dataset_n200.pt"
    if ood_path.exists():
        ood = torch.load(ood_path, map_location="cpu", weights_only=False)
    else:
        # Start from existing 100 OOD scenes if present, then add 100 more with disjoint seeds
        base_100 = DATA_DIR / "exp_a_gen_ood_dataset.pt"
        samples = []
        if base_100.exists():
            d100 = torch.load(base_100, map_location="cpu", weights_only=False)
            for i in range(len(d100["context"])):
                samples.append({
                    "context": d100["context"][i],
                    "X": d100["X"][i],
                    "U": d100["U"][i],
                    "sigma": d100["sigma"][i],
                })
        target = 200
        need = target - len(samples)
        if need > 0:
            t0 = time.perf_counter()
            seeds = list(range(92000, 92000 + need * 2))
            print(f"Generating {need} additional OOD scenes (target={target}) across 6 workers...", flush=True)
            with ProcessPoolExecutor(max_workers=6) as pool:
                futs = [pool.submit(_solve_ood_scene, s) for s in seeds]
                for fut in as_completed(futs):
                    r = fut.result()
                    if r is not None:
                        samples.append(r)
                        if len(samples) % 25 == 0 or len(samples) >= target:
                            print(f"  OOD collected {len(samples)}/{target} ({time.perf_counter()-t0:.1f}s)", flush=True)
                        if len(samples) >= target:
                            break
        samples = samples[:target]
        ood = {
            "context": torch.stack([s["context"] for s in samples]),
            "X": torch.stack([s["X"] for s in samples]),
            "U": torch.stack([s["U"] for s in samples]),
            "sigma": torch.stack([s["sigma"] for s in samples]),
        }
        torch.save(ood, ood_path)
        print(f"Saved 200 OOD scenes to {ood_path}", flush=True)

    # Evaluate v13 Trajectory Branch and v13 MatchedBranchMLP on OOD (N=200)
    ds = load_dataset(V13_DIR / "data" / "fixed_point_dataset.pt")
    n_tr = int(ds["train_count"])
    ctx_tr, X_tr, U_tr, s_tr = ds["context"][:n_tr].to(torch.float64), ds["X"][:n_tr].to(torch.float64), ds["U"][:n_tr].to(torch.float64), ds["sigma"][:n_tr].to(torch.float64)
    ctx_va, X_va, U_va, s_va = ds["context"][n_tr:].to(torch.float64), ds["X"][n_tr:].to(torch.float64), ds["U"][n_tr:].to(torch.float64), ds["sigma"][n_tr:].to(torch.float64)
    cfg = ReducedMoreConfig(K=20, max_omega_deg=600.0, max_ang_acc_deg=600.0)
    stds = compute_label_stds(X_tr, U_tr, s_tr)

    mlp_ckpt_path = DATA_DIR / "exp_a_mlp_n1000.pt"
    if mlp_ckpt_path.exists():
        mlp = MatchedBranchMLP(8, 128)
        mlp.load_state_dict(torch.load(mlp_ckpt_path, map_location="cpu", weights_only=False)["model"])
        mlp.eval()
    else:
        set_seed(SEED)
        mlp, _ = train_model("MLP", MatchedBranchMLP(8, 128), ctx_tr, X_tr, U_tr, s_tr, ctx_va, X_va, U_va, s_va, cfg, stds, epochs=EPOCHS)
        torch.save({"model": mlp.state_dict()}, mlp_ckpt_path)

    tb_ck = torch.load(V13_DIR / "model" / "traj_net.pt", map_location="cpu", weights_only=False)
    tb = TrajectoryNet(hidden_dim=tb_ck["hidden_dim"], latent_dim=tb_ck.get("latent_dim", 64))
    tb.load_state_dict(tb_ck["model"]); tb.eval()

    out = {
        "n_ood": int(len(ood["context"])),
        "mlp_ood": eval_accuracy(mlp, ood["context"].to(torch.float64), ood["X"].to(torch.float64), ood["U"].to(torch.float64), ood["sigma"].to(torch.float64), cfg),
        "tb_ood": eval_accuracy(tb, ood["context"].to(torch.float64), ood["X"].to(torch.float64), ood["U"].to(torch.float64), ood["sigma"].to(torch.float64), cfg),
    }
    (DATA_DIR / "exp_a_ood_n200_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== OOD (N=200) Summary ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
