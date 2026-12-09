# Learning Enhanced Differentiable Co-Optimization for Powered Descent Landing

Implementation of **"Learning Enhanced Differentiable Co-Optimization for Powered Descent Landing"**  

---

## Overview

This repository provides the full differentiable planning-and-control co-optimization framework for 6-DOF rocket powered descent landing, including:

1. **Differentiable Reduced-Order SCP Layer** (`z1_planner_cvx_a.py`, `z1_planner_diff_gem.py`): Sequential convex programming (SCP) with `CvxpyLayer` implicit differentiation of the KKT optimality conditions, enabling end-to-end gradient backpropagation from 6-DOF closed-loop tracking performance to upstream planning parameters.
2. **Residual-Force Network** (`z6_traj_net.py`, `z9_force_correction_net.py`): Cascaded two-branch network featuring an $SO(2)$-equivariant, ZEM/ZEV + Theory of Functional Connections (TFC) trajectory branch for warm-starting and a residual-force branch that compensates aerodynamic drag and attitude-coupled forces.
3. **Adaptive Weight Network & Differentiable 6-DOF Closed-Loop Simulator** (`z8_weight_net.py`, `z2_controller_diff.py`, `z3_sim_env_diff.py`): Predicts phase-dependent angular-rate ($w_\omega$) and angular-acceleration ($w_\alpha$) trackability weights and jointly fine-tunes with the residual-force branch through a differentiable PyTorch 6-DOF RK4 simulator and TVC tracking controller.
4. **Full 6-DOF SCP Benchmark** (`scvx_6dof.py`): High-fidelity 6-DOF successive convexification baseline with aerodynamic drag and thrust vectoring constraints.

---

## Repository Structure

```text
.
├── z1_planner_cvx_a.py             # Fast 3-DOF SCP planner (ECOS + vectorized RK4)
├── z1_planner_diff_gem.py          # Differentiable 3-DOF SCP layer (CvxpyLayer)
├── z2_controller_diff.py           # Differentiable 6-DOF PD + TVC tracking controller
├── z3_sim_env_diff.py              # Differentiable 6-DOF rigid-body RK4 simulator
├── z6_traj_net.py                  # SO(2)-equivariant ZEM/ZEV + TFC trajectory branch
├── z7_drag_model.py                # State-dependent aerodynamic drag model
├── z8_weight_net.py                # Adaptive trackability weight network
├── z9_force_correction_net.py      # 1D-CNN residual-force compensation branch
├── scvx_6dof.py                    # Full 6-DOF SCP benchmark planner
├── u1_pipeline_common.py           # Shared scene sampling, metrics, and utilities
│
├── c1_generate_fixed_point_data.py # Stage 1: Offline fixed-point dataset generation
├── c2_pretrain_models.py           # Stage 2: Supervised pretraining (TrajNet & ForceNet)
├── c3_train_weight_net.py          # Stage 3: Closed-loop differentiable joint fine-tuning
├── c4_validate_one_shot.py         # Stage 4: 200-scene Monte Carlo evaluation
├── run_pipeline.py                 # End-to-end training & evaluation launcher
│
├── data/
│   └── fixed_point_dataset.pt      # Fixed-point training/held-out dataset
├── model/
│   ├── traj_net.pt                 # Pretrained trajectory branch
│   ├── force_net_pretrained.pt     # Pretrained residual-force branch
│   ├── force_net_joint.pt          # Jointly fine-tuned residual-force branch
│   └── weight_net_joint.pt         # Jointly fine-tuned adaptive weight network
├── validation/                     # Saved 200-scene Monte Carlo CSV results
└── experiments/
    ├── exp_a_trajnet.py            # Section 4.1: Training loss & ID accuracy (Fig. 4, Table 2)
    ├── run_ood_n200.py             # Section 4.1: Out-of-distribution generalization (Table 2)
    ├── plot_single_scene_3d.py     # Section 4.2: Planned 3D trajectories w/ zoom insets (Fig. 5)
    ├── exp_b_single_scene.py       # Section 4.2: Single-scene mechanistic analysis (Figs. 6–8)
    ├── exp_c_monte_carlo.py        # Section 4.3: 200-scene Monte Carlo results (Table 3, Figs. 9–10)
    ├── run_3dof_with_drag.py       # Section 4.3: 3-DOF w. Drag baseline runner
    ├── plot_style.py               # Shared publication-quality Matplotlib style
    └── data/                       # Cached experiment outputs for fast --plot-only plotting
```

---

## Installation

Python 3.10+ is recommended. Install dependencies via:

```bash
pip install -r requirements.txt
```

---

## Quick Reproduction of Paper Figures and Tables

All experiment scripts support fast figure regeneration from the cached experiment data in `experiments/data/` (outputs are written to `image/`):

```bash
# Section 4.1: Training loss curves (Fig. 4) & InD test accuracy (Table 2)
python experiments/exp_a_trajnet.py --plot-only

# Section 4.2: Planned 3D trajectories with attitude/thrust arrows & terminal zoom (Fig. 5)
python experiments/plot_single_scene_3d.py

# Section 4.2: Position tracking, residual forces, adaptive weights & attitude responses (Figs. 6–8)
python experiments/exp_b_single_scene.py --plot-only

# Section 4.3: 200-scene Monte Carlo dispersions, fuel/time & summary table (Table 3, Figs. 9–10)
python experiments/exp_c_monte_carlo.py --plot-only
```

To re-run the underlying simulations from scratch instead of loading cached `.npz` files, omit `--plot-only` (or pass `--recompute` to `plot_single_scene_3d.py`).

---

## Full Training & Evaluation Pipeline

To run the complete pipeline (pretraining, closed-loop differentiable joint fine-tuning, and 200-scene evaluation):

```bash
# Optional: regenerate offline fixed-point dataset
python c1_generate_fixed_point_data.py

# Run supervised pretraining, closed-loop joint fine-tuning, and Monte Carlo validation
python run_pipeline.py
```

Individual stages can also be executed directly:

```bash
# 1. Supervised pretraining of Trajectory Branch and Residual-Force Branch
python c2_pretrain_models.py --dataset data/fixed_point_dataset.pt

# 2. Closed-loop differentiable joint fine-tuning of WeightNet + ForceNet
python c3_train_weight_net.py --dataset data/fixed_point_dataset.pt

# 3. 200-scene held-out Monte Carlo evaluation
python c4_validate_one_shot.py --dataset data/fixed_point_dataset.pt
```

---

## Key Simulation Parameters

Nondimensional vehicle parameters (scaled from Falcon 9 specifications):

| Parameter | Symbol | Nondimensional Value |
| :--- | :---: | :---: |
| Wet / Dry mass | $m_{\text{wet}} / m_{\text{dry}}$ | $4.0 / 2.5$ |
| Gravitational acceleration | $g_0$ | $0.981$ |
| Mass-flow coefficient | $\alpha_m$ | $0.036$ |
| Thrust bounds | $[T_{\min}, T_{\max}]$ | $[2.7, 8.0]$ |
| Gimbal deflection limit | $\delta_{\max}$ | $10.0^\circ$ |
| Maximum tilt / Glide-slope angle | $\eta_{\max} / \gamma_{\text{gs}}$ | $60.0^\circ / 45.0^\circ$ |
| Nominal drag coefficient | $k_0$ | $3.0$ |
| Discretization nodes | $K$ | $20$ |


