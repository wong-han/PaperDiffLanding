"""End-to-end V13 pipeline runner (strictly disjoint N=1000 train / 200 held-out test).

Stages:
  1. Pretrain ForceNet (Conv1D, 500 epochs) on frozen clean traj_net.pt
  2. 1,000-step differentiable closed-loop joint fine-tuning (WeightNet + ForceNet)
  3. 200-scene held-out validation for:
       - Proposed (Fixed Weights) -> validation/ablation/g3_fixed_weights
       - Proposed (Full, final)   -> validation/
       - Proposed (Full, best)    -> validation/validation_best/
  4. Regenerate all paper figures (exp_a, exp_b, exp_c) inside v13/experiments/figures/
     WITHOUT overwriting Manuscript/JGCD/.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time

V13_DIR = Path(__file__).resolve().parent
EXP_DIR = V13_DIR / "experiments"
LOG_DIR = V13_DIR / "logs"
PYTHON = sys.executable


def run_step(label: str, cwd: Path, cmd: list[str], log_name: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / log_name
    t0 = time.perf_counter()
    print(f"\n>>> [{label}] Starting: {' '.join(cmd)}", flush=True)
    with log_path.open("w", encoding="utf-8") as lf:
        lf.write(f"CMD: {' '.join(cmd)}\nCWD: {cwd}\n\n")
        lf.flush()
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=lf, stderr=subprocess.STDOUT)
    dt = time.perf_counter() - t0
    print(f"<<< [{label}] Finished rc={proc.returncode} in {dt/60.0:.2f} min (log: {log_path})", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Step {label} failed with rc={proc.returncode}; see {log_path}")


def main() -> None:
    t_all = time.perf_counter()

    # Stage 1: Pretrain ForceNet on frozen clean traj_net.pt (N=1000)
    run_step(
        "Stage1-PretrainForceNet",
        V13_DIR,
        [
            PYTHON, "c2_pretrain_models.py",
            "--dataset", "data/fixed_point_dataset.pt",
            "--freeze-traj-model", "model/traj_net.pt",
            "--force-epochs", "500",
            "--force-arch", "conv1d",
            "--history", "data/pretrain_history_n1000.json",
        ],
        "stage1_pretrain_force.log",
    )

    # Stage 2: 1,000-step closed-loop joint fine-tuning (WeightNet + ForceNet)
    run_step(
        "Stage2-JointFinetune1000",
        V13_DIR,
        [
            PYTHON, "c3_train_weight_net.py",
            "--dataset", "data/fixed_point_dataset.pt",
            "--traj-model", "model/traj_net.pt",
            "--force-model", "model/force_net_pretrained.pt",
            "--finetune-force",
            "--output", "model/weight_net_joint.pt",
            "--force-output", "model/force_net_joint.pt",
            "--history", "data/train_history_n1000_1000steps.json",
            "--steps", "1000",
            "--batch-size", "16",
            "--workers", "6",
            "--lr", "2e-3",
            "--force-lr", "4e-5",
            "--lr-min-ratio", "0.02",
            "--val-scenes", "48",
            "--eval-every", "20",
            "--save-every", "50",
            "--min-steps", "1000",
            "--patience", "999",
        ],
        "stage2_joint_finetune_1000.log",
    )

    # Stage 3A: Validate Proposed (Fixed Weights) on 200 strictly disjoint test scenes
    run_step(
        "Stage3A-ValFixedWeights",
        V13_DIR,
        [
            PYTHON, "c4_validate_one_shot.py",
            "--dataset", "data/fixed_point_dataset.pt",
            "--traj-model", "model/traj_net.pt",
            "--force-model", "model/force_net_pretrained.pt",
            "--fixed-weights", "0.01,0.01",
            "--output-dir", "validation/ablation/g3_fixed_weights",
            "--workers", "4",
        ],
        "stage3a_val_fixed_weights.log",
    )

    # Stage 3B: Validate Proposed (Full, final step-1000 checkpoint)
    run_step(
        "Stage3B-ValFullFinal",
        V13_DIR,
        [
            PYTHON, "c4_validate_one_shot.py",
            "--dataset", "data/fixed_point_dataset.pt",
            "--traj-model", "model/traj_net.pt",
            "--weight-model", "model/weight_net_joint.pt",
            "--force-model", "model/force_net_joint.pt",
            "--output-dir", "validation",
            "--workers", "4",
        ],
        "stage3b_val_full_final.log",
    )

    # Stage 3C: Validate Proposed (Full, val-best checkpoint)
    run_step(
        "Stage3C-ValFullBest",
        V13_DIR,
        [
            PYTHON, "c4_validate_one_shot.py",
            "--dataset", "data/fixed_point_dataset.pt",
            "--traj-model", "model/traj_net.pt",
            "--weight-model", "model/weight_net_joint_best.pt",
            "--force-model", "model/force_net_joint_best.pt",
            "--output-dir", "validation/validation_best",
            "--workers", "4",
        ],
        "stage3c_val_full_best.log",
    )

    # Stage 4: Regenerate all paper figures (exp_a, exp_b, exp_c) inside v13/experiments/figures/
    run_step("Stage4A-ExpA", EXP_DIR, [PYTHON, "exp_a_trajnet.py"], "stage4a_exp_a.log")
    run_step("Stage4B-ExpB", EXP_DIR, [PYTHON, "exp_b_single_scene.py"], "stage4b_exp_b.log")
    run_step("Stage4C-ExpC", EXP_DIR, [PYTHON, "exp_c_monte_carlo.py"], "stage4c_exp_c.log")

    print(f"\n=== ALL V13 PIPELINE STAGES FINISHED in {(time.perf_counter()-t_all)/60.0:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
