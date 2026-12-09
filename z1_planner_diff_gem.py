from __future__ import annotations

import warnings
from dataclasses import dataclass, field
import cvxpy as cp
import numpy as np
import sympy as sp
from scipy.integrate import odeint
import torch
import torch.nn as nn
from cvxpylayers.torch import CvxpyLayer
from z7_drag_model import drag_environment, drag_numpy, drag_torch

# 设置全局双精度以保证优化数值稳定性
torch.set_default_dtype(torch.float64)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


@dataclass
class ReducedMoreConfig:
    K: int = 20
    max_iterations: int = 60
    m_wet: float = 4.0
    m_dry: float = 2.5
    alpha_m: float = 0.036
    g_I: np.ndarray = field(default_factory=lambda: np.array([-0.981, 0.0, 0.0]))
    T_min: float = 2.7
    T_max: float = 8.0
    glide_slope_deg: float = 45.0
    max_tilt_deg: float = 60.0
    max_omega_deg: float = 600.0
    max_ang_acc_deg: float = 600.0
    sigma_guess: float = 4.0
    sigma_min: float = 0.1
    sigma_max: float = 12.0
    # Virtual control must be much more expensive than the physical objective.
    # Otherwise a convex subproblem can cheaply "teleport" between nodes and a
    # numerically feasible CVXPY solution is not a dynamically feasible plan.
    w_nu: float = 1000.0
    w_delta: float = 1e-3
    # Rounded engineering reference values selected from the ordinary scale of
    # the current landing trajectories. Every physical objective term is
    # normalized before the user/WeightNet weight is applied.
    fuel_norm_kg: float = 0.4
    regularization_time_norm_s: float = 3.0
    angle_rate_norm_rad_s: float = 1.5
    angle_acc_norm_rad_s2: float = 7.0
    convergence_tol: float = 1e-3
    nonlinear_defect_tol: float = 2e-3
    terminal_rollout_tol: float = 5e-3
    rollout_substeps: int = 8
    fail_on_nonconvergence: bool = True

    # r_init: np.ndarray = field(default_factory=lambda: np.array([1.4270, -0.3121, -0.8189]))
    # v_init: np.ndarray = field(default_factory=lambda: np.array([-0.7740, 0.1396, 0.3352]))
    # eta_init: np.ndarray = field(default_factory=lambda: np.deg2rad(np.array([6.88, -8.39])))
    r_init: np.ndarray = field(default_factory=lambda: np.array([1.5, -0.3, -0.8]))
    v_init: np.ndarray = field(default_factory=lambda: np.array([-0.8, 0.2, 0.3]))
    eta_init: np.ndarray = field(default_factory=lambda: np.deg2rad(np.array([8.0, -8.0])))
    r_final: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    v_final: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    eta_final: np.ndarray = field(default_factory=lambda: np.deg2rad(np.array([0.0, 0.0])))

    def __post_init__(self) -> None:
        self.n_x = 7
        self.n_u = 3
        self.x_init = np.concatenate(([self.m_wet], self.r_init, self.v_init))
        self.x_final = np.concatenate(([self.m_dry], self.r_final, self.v_final))
        self.tan_gamma_gs = np.tan(np.deg2rad(self.glide_slope_deg))
        self.max_tilt = np.deg2rad(self.max_tilt_deg)
        self.dtau = 1.0 / (self.K - 1)
        references = (
            self.fuel_norm_kg, self.regularization_time_norm_s,
            self.angle_rate_norm_rad_s, self.angle_acc_norm_rad_s2,
        )
        if any(value <= 0.0 for value in references):
            raise ValueError("all physical objective reference values must be positive")

    def update_init_state(
        self,
        r_init: np.ndarray | None = None,
        v_init: np.ndarray | None = None,
        eta_init: np.ndarray | None = None,
    ) -> None:
        if r_init is not None:
            self.r_init = np.asarray(r_init, dtype=float)
        if v_init is not None:
            self.v_init = np.asarray(v_init, dtype=float)
        if eta_init is not None:
            self.eta_init = np.asarray(eta_init, dtype=float)
        self.x_init = np.concatenate(([self.m_wet], self.r_init, self.v_init))


def normalized_regularization_profiles(
    U: torch.Tensor,
    sigma: torch.Tensor | float,
    cfg: ReducedMoreConfig,
) -> dict[str, torch.Tensor]:
    """Return dimensionless per-segment rate-integral costs used by the planner."""
    if U.ndim != 2 or U.shape != (cfg.n_u, cfg.K):
        raise ValueError(f"U must have shape ({cfg.n_u}, {cfg.K}), got {tuple(U.shape)}")
    sigma_t = torch.as_tensor(sigma, dtype=U.dtype, device=U.device).reshape(())
    dt = sigma_t * cfg.dtau
    angle_rate = torch.diff(U[1:3], dim=1) / dt / cfg.angle_rate_norm_rad_s
    angle_acc = torch.diff(U[1:3], n=2, dim=1) / (dt ** 2) / cfg.angle_acc_norm_rad_s2
    integration_scale = dt / cfg.regularization_time_norm_s
    return {
        "angle_rate": integration_scale * angle_rate.square().sum(dim=0),
        "angle_acceleration": integration_scale * angle_acc.square().sum(dim=0),
    }


def planning_regularization_cost_profiles(
    U: torch.Tensor,
    sigma: torch.Tensor | float,
    cfg: ReducedMoreConfig,
) -> dict[str, torch.Tensor]:
    """Return the dimensionless rate-integral terms used by the planner."""
    return normalized_regularization_profiles(U, sigma, cfg)


def planning_objective_breakdown(
    X: torch.Tensor,
    U: torch.Tensor,
    sigma: torch.Tensor | float,
    weights: tuple[torch.Tensor, torch.Tensor],
    cfg: ReducedMoreConfig,
) -> dict[str, object]:
    """Compute profiles and scalar contributions of the physical objective."""
    cost_profiles = planning_regularization_cost_profiles(U, sigma, cfg)
    names = ("angle_rate", "angle_acceleration")
    fuel_profile = (X[0, :-1] - X[0, 1:]) / cfg.fuel_norm_kg
    weighted_profiles = {"fuel": fuel_profile}
    totals = {"fuel": fuel_profile.sum()}
    for name, weight in zip(names, weights):
        weight_t = torch.as_tensor(weight, dtype=U.dtype, device=U.device)
        if weight_t.shape != cost_profiles[name].shape:
            raise ValueError(
                f"{name} weight must have shape {tuple(cost_profiles[name].shape)}, "
                f"got {tuple(weight_t.shape)}"
            )
        weighted_profiles[name] = weight_t * cost_profiles[name]
        totals[name] = weighted_profiles[name].sum()
    totals["physical_objective"] = sum(totals.values())
    return {
        "profiles": cost_profiles,
        "cost_profiles": cost_profiles,
        "weighted_profiles": weighted_profiles,
        "totals": totals,
    }


class ReducedMoreModel:
    """3-DOF 火箭质点平动与推力指向运动学符号模型。"""

    def __init__(self, cfg: ReducedMoreConfig):
        self.cfg = cfg
        self.n_x = cfg.n_x
        self.n_u = cfg.n_u
        self.drag_env = None
        self.f_func, self.A_func, self.B_func = self._build_symbolic_equations()

    def _build_symbolic_equations(self):
        m, rx, ry, rz, vx, vy, vz = sp.symbols("m rx ry rz vx vy vz", real=True)
        tx, theta, psi = sp.symbols("tx theta psi", real=True)
        x = sp.Matrix([m, rx, ry, rz, vx, vy, vz])
        u = sp.Matrix([tx, theta, psi])
        cth, sth = sp.cos(theta), sp.sin(theta)
        cpsi, spsi = sp.cos(psi), sp.sin(psi)

        thrust_vec = sp.Matrix([cpsi * cth, spsi * cth, -sth]) * tx
        gravity_i = sp.Matrix(self.cfg.g_I)

        f = sp.zeros(self.n_x, 1)
        f[0, 0] = -self.cfg.alpha_m * tx
        f[1:4, 0] = x[4:7, 0]
        f[4:7, 0] = thrust_vec / m + gravity_i

        A = f.jacobian(x)
        B = f.jacobian(u)
        return (
            sp.lambdify((x, u), f, "numpy"),
            sp.lambdify((x, u), A, "numpy"),
            sp.lambdify((x, u), B, "numpy"),
        )

    def f(self, x: np.ndarray, u: np.ndarray, drag: np.ndarray | None = None) -> np.ndarray:
        value = np.asarray(self.f_func(x, u), dtype=float).reshape(-1)
        if self.drag_env is not None:
            value[4:7] += drag_numpy(x, self.drag_env)[0] / x[0]
        if drag is not None:
            value[4:7] += np.asarray(drag, dtype=float) / x[0]
        return value

    def A(self, x: np.ndarray, u: np.ndarray, drag: np.ndarray | None = None) -> np.ndarray:
        value = np.asarray(self.A_func(x, u), dtype=float)
        if self.drag_env is not None:
            force, jac = drag_numpy(x, self.drag_env)
            value[4:7, :] += jac / x[0]
            value[4:7, 0] -= force / x[0] ** 2
        if drag is not None:
            value[4:7, 0] -= np.asarray(drag, dtype=float) / (x[0] ** 2)
        return value

    def B(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.asarray(self.B_func(x, u), dtype=float)

    def initialize_trajectory(self) -> tuple[np.ndarray, np.ndarray, float]:
        """线性插值冷启动初值。"""
        X = np.zeros((self.n_x, self.cfg.K))
        U = np.zeros((self.n_u, self.cfg.K))
        hover_tx = float(np.clip(self.cfg.m_wet * abs(self.cfg.g_I[0]), self.cfg.T_min, self.cfg.T_max))
        for k in range(self.cfg.K):
            alpha = k / (self.cfg.K - 1)
            X[:, k] = (1.0 - alpha) * self.cfg.x_init + alpha * self.cfg.x_final
            U[0, k] = hover_tx
            U[1:3, k] = (1.0 - alpha) * self.cfg.eta_init + alpha * self.cfg.eta_final
        return X, U, self.cfg.sigma_guess


class Integrator:
    """基于 Scipy odeint 的一阶变分方程数值离散化积分器。"""

    def __init__(self, model: ReducedMoreModel, K: int):
        self.model = model
        self.K = K
        self.n_x = model.n_x
        self.n_u = model.n_u
        self.dt = 1.0 / (K - 1)

        self.A_bar = np.zeros((self.n_x * self.n_x, K - 1))
        self.B_bar = np.zeros((self.n_x * self.n_u, K - 1))
        self.C_bar = np.zeros((self.n_x * self.n_u, K - 1))
        self.S_bar = np.zeros((self.n_x, K - 1))
        self.z_bar = np.zeros((self.n_x, K - 1))

        x_end = self.n_x
        a_end = x_end + self.n_x * self.n_x
        b_end = a_end + self.n_x * self.n_u
        c_end = b_end + self.n_x * self.n_u
        s_end = c_end + self.n_x
        z_end = s_end + self.n_x

        self.x_ind = slice(0, x_end)
        self.a_ind = slice(x_end, a_end)
        self.b_ind = slice(a_end, b_end)
        self.c_ind = slice(b_end, c_end)
        self.s_ind = slice(c_end, s_end)
        self.z_ind = slice(s_end, z_end)

        self.V0 = np.zeros((z_end,))
        self.V0[self.a_ind] = np.eye(self.n_x).reshape(-1)

    def calculate_discretization(
        self, X: np.ndarray, U: np.ndarray, sigma: float, force_sequence: np.ndarray | None = None
    ):
        if force_sequence is None:
            force_sequence = np.zeros((3, self.K))
        for k in range(self.K - 1):
            self.V0[:] = 0.0
            self.V0[self.x_ind] = X[:, k]
            self.V0[self.a_ind] = np.eye(self.n_x).reshape(-1)
            V = odeint(
                self._ode_dVdt,
                self.V0,
                (0.0, self.dt),
                args=(U[:, k], U[:, k + 1], sigma, force_sequence[:, k], force_sequence[:, k + 1]),
            )[1, :]
            phi = V[self.a_ind].reshape((self.n_x, self.n_x))
            self.A_bar[:, k] = phi.flatten(order="F")
            self.B_bar[:, k] = (phi @ V[self.b_ind].reshape((self.n_x, self.n_u))).flatten(order="F")
            self.C_bar[:, k] = (phi @ V[self.c_ind].reshape((self.n_x, self.n_u))).flatten(order="F")
            self.S_bar[:, k] = phi @ V[self.s_ind]
            self.z_bar[:, k] = phi @ V[self.z_ind]
        return self.A_bar, self.B_bar, self.C_bar, self.S_bar, self.z_bar

    def _ode_dVdt(self, V, t, u_t0, u_t1, sigma, drag_t0, drag_t1):
        alpha = (self.dt - t) / self.dt
        beta = t / self.dt
        x = V[self.x_ind]
        u = u_t0 + beta * (u_t1 - u_t0)
        drag = drag_t0 + beta * (drag_t1 - drag_t0)
        phi_inv = np.linalg.inv(V[self.a_ind].reshape((self.n_x, self.n_x)))

        f_subs = self.model.f(x, u, drag)
        A_subs = sigma * self.model.A(x, u, drag)
        B_subs = sigma * self.model.B(x, u)

        dVdt = np.zeros_like(V)
        dVdt[self.x_ind] = sigma * f_subs
        dVdt[self.a_ind] = (A_subs @ V[self.a_ind].reshape((self.n_x, self.n_x))).reshape(-1)
        dVdt[self.b_ind] = (phi_inv @ B_subs).reshape(-1) * alpha
        dVdt[self.c_ind] = (phi_inv @ B_subs).reshape(-1) * beta
        dVdt[self.s_ind] = phi_inv @ f_subs
        dVdt[self.z_ind] = phi_inv @ (-A_subs @ x - B_subs @ u)
        return dVdt


class DifferentiableSCPPlanner(nn.Module):
    """基于 CvxpyLayer 的可微分序列凸优化 (Diff-SCP) 规划器。"""

    def __init__(self, cfg: ReducedMoreConfig, model: ReducedMoreModel):
        super().__init__()
        self.cfg = cfg
        self.model = model
        self.integrator = Integrator(model, cfg.K)
        self.last_diagnostics: dict[str, float | int | bool] = {}

        # CVXPY 变量
        self.X = cp.Variable((model.n_x, cfg.K))
        self.U = cp.Variable((model.n_u, cfg.K))
        self.sigma = cp.Variable(1, nonneg=True)
        self.nu = cp.Variable((model.n_x, cfg.K - 1))
        self.delta_norm = cp.Variable(1, nonneg=True)

        # CVXPY 参数
        self.p_x_init = cp.Parameter(model.n_x)
        self.p_eta_init = cp.Parameter(2)
        self.p_A_bar = cp.Parameter((model.n_x * model.n_x, cfg.K - 1))
        self.p_B_bar = cp.Parameter((model.n_x * model.n_u, cfg.K - 1))
        self.p_C_bar = cp.Parameter((model.n_x * model.n_u, cfg.K - 1))
        self.p_S_bar = cp.Parameter((model.n_x, cfg.K - 1))
        self.p_z_bar = cp.Parameter((model.n_x, cfg.K - 1))

        self.p_X_last = cp.Parameter((model.n_x, cfg.K))
        self.p_U_last = cp.Parameter((model.n_u, cfg.K))

        # 优化目标权重参数
        self.p_w_vel = cp.Parameter(cfg.K - 1, nonneg=True)
        self.p_w_acc = cp.Parameter(cfg.K - 2, nonneg=True)
        self.p_w_nu = cp.Parameter(1, nonneg=True)
        self.p_w_delta = cp.Parameter(1, nonneg=True)

        # 动力学边界约束参数
        self.p_T_max = cp.Parameter(cfg.K, nonneg=True)
        self.p_omega_bound = cp.Parameter(cfg.K, nonneg=True)
        self.p_acc_bound = cp.Parameter(cfg.K, nonneg=True)

        self._build_cvxpy_layer()

    def _build_cvxpy_layer(self):
        constraints = [
            self.X[:, 0] == self.p_x_init,
            self.X[1:, -1] == self.cfg.x_final[1:],
            self.X[0, :] >= self.cfg.m_dry,
            self.X[1, :] >= 0.0,
            cp.norm(self.X[2:4, :], axis=0) <= self.X[1, :] / self.cfg.tan_gamma_gs,

            self.U[0, :] >= self.cfg.T_min,
            self.U[0, :] <= self.p_T_max,
            cp.norm(self.U[1:3, :], axis=0) <= self.cfg.max_tilt,
            self.U[1:3, 0] == self.p_eta_init,
            self.U[1:3, -1] == self.cfg.eta_final,

            self.sigma[0] >= self.cfg.sigma_min,
            self.sigma[0] <= self.cfg.sigma_max,
        ]

        for k in range(self.cfg.K - 1):
            A_k = cp.reshape(self.p_A_bar[:, k], (self.cfg.n_x, self.cfg.n_x), order="F")
            B_k = cp.reshape(self.p_B_bar[:, k], (self.cfg.n_x, self.cfg.n_u), order="F")
            C_k = cp.reshape(self.p_C_bar[:, k], (self.cfg.n_x, self.cfg.n_u), order="F")

            constraints.append(
                self.X[:, k + 1] == A_k @ self.X[:, k]
                + B_k @ self.U[:, k]
                + C_k @ self.U[:, k + 1]
                + self.p_S_bar[:, k] * self.sigma[0]
                + self.p_z_bar[:, k]
                + self.nu[:, k]
            )

            if k == 0 or k == self.cfg.K - 2:
                constraints.append(self.U[1:3, k + 1] == self.U[1:3, k])
            else:
                constraints.append(
                    cp.norm(self.U[1:3, k + 1] - self.U[1:3, k], 2) <= self.p_omega_bound[k] * self.sigma[0]
                )

            if k < self.cfg.K - 2:
                constraints.append(
                    cp.norm(self.U[1:3, k + 2] - 2 * self.U[1:3, k + 1] + self.U[1:3, k], 2)
                    <= self.p_acc_bound[k] * self.sigma[0]
                )

        # 信任域约束 (满足 DPP 规范)
        constraints += [
            cp.sum_squares(self.X - self.p_X_last) + cp.sum_squares(self.U - self.p_U_last) <= self.delta_norm[0],
        ]

        objective = cp.Minimize(
            self.p_w_nu[0] * cp.norm(self.nu, "inf")
            + self.p_w_delta[0] * self.delta_norm[0]
            + (self.cfg.m_wet - self.X[0, -1]) / self.cfg.fuel_norm_kg
            + (
                cp.sum(cp.multiply(self.p_w_vel, cp.sum(cp.square(cp.diff(self.U[1:3, :], axis=1)), axis=0)))
                + cp.sum(cp.multiply(self.p_w_acc, cp.sum(cp.square(cp.diff(self.U[1:3, :], k=2, axis=1)), axis=0)))
            )
        )

        problem = cp.Problem(objective, constraints)
        assert problem.is_dpp(), "CVXPY Layer 不符合 DPP 规则！"

        self.layer = CvxpyLayer(
            problem,
            parameters=[
                self.p_x_init, self.p_eta_init, self.p_A_bar, self.p_B_bar, self.p_C_bar, self.p_S_bar, self.p_z_bar,
                self.p_X_last, self.p_U_last,
                self.p_w_nu, self.p_w_delta,
                self.p_w_vel, self.p_w_acc,
                self.p_T_max, self.p_omega_bound, self.p_acc_bound,
            ],
            variables=[self.X, self.U, self.sigma, self.nu, self.delta_norm],
        )

    def forward(
        self,
        w_vel_t: torch.Tensor,
        w_acc_t: torch.Tensor,
        warm_start_trajectory: tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor, float | torch.Tensor] | None = None,
        force_sequence: np.ndarray | torch.Tensor | None = None,
        drag_env: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[np.ndarray], list[np.ndarray]]:
        """
        运行序列凸优化 (SCP) 迭代求解。
        最后一次迭代由 CvxpyLayer 计算，保留 PyTorch 计算图，支持反向梯度求导。
        """
        if drag_env is not None and force_sequence is not None:
            raise ValueError('Use either state-dependent drag_env or frozen force_sequence, not both')
        # Reset on EVERY call: the first, nominal plan remains drag-free.
        self.model.drag_env = drag_environment(drag_env)

        def to_t(arr):
            return torch.as_tensor(arr, dtype=torch.float64).unsqueeze(0)

        if warm_start_trajectory is not None:
            X_warm, U_warm, sigma_warm = warm_start_trajectory
            if torch.is_tensor(X_warm):
                X_warm = X_warm.detach().cpu().numpy()
            if torch.is_tensor(U_warm):
                U_warm = U_warm.detach().cpu().numpy()
            if torch.is_tensor(sigma_warm):
                sigma_warm = float(sigma_warm.detach().cpu().numpy().squeeze())

            X_np = np.asarray(X_warm, dtype=float).copy()
            U_np = np.asarray(U_warm, dtype=float).copy()
            sigma_np = float(sigma_warm)

            # 裁剪确保位于可行域内部
            U_np[0, :] = np.clip(U_np[0, :], self.cfg.T_min + 0.01, self.cfg.T_max - 0.01)
            U_np[1:3, :] = np.clip(U_np[1:3, :], -self.cfg.max_tilt, self.cfg.max_tilt)
            U_np[1:3, 0] = self.cfg.eta_init
            U_np[1:3, -1] = self.cfg.eta_final
        else:
            X_np, U_np, sigma_np = self.model.initialize_trajectory()

        if force_sequence is None:
            force_np = np.zeros((3, self.cfg.K))
        elif torch.is_tensor(force_sequence):
            force_np = force_sequence.detach().cpu().numpy().copy()
        else:
            force_np = np.asarray(force_sequence, dtype=float).copy()
        if force_np.shape != (3, self.cfg.K):
            raise ValueError(f"force_sequence must have shape (3, {self.cfg.K}), got {force_np.shape}")

        local_w_delta = self.cfg.w_delta
        all_X = [X_np.copy()]
        all_U = [U_np.copy()]

        X_new = torch.as_tensor(X_np, dtype=torch.float64)
        U_new = torch.as_tensor(U_np, dtype=torch.float64)
        sigma_new = torch.as_tensor([sigma_np], dtype=torch.float64)
        converged = False
        nonlinear_defect = float("inf")
        terminal_rollout_error = float("inf")
        last_subproblem_ref = None

        w_vel_d = w_vel_t.detach()
        w_acc_d = w_acc_t.detach()

        def build_subproblem_args(
            t_A_in, t_B_in, t_C_in, t_S_in, t_z_in,
            X_ref_in, U_ref_in, sigma_ref_in, w_delta_in,
            w_v_in, w_a_in,
        ):
            dt_in = sigma_ref_in * self.cfg.dtau
            t_ref = self.cfg.regularization_time_norm_s
            t_w_v = (w_v_in / (dt_in * t_ref * self.cfg.angle_rate_norm_rad_s ** 2)).unsqueeze(0)
            t_w_a = (w_a_in / (dt_in ** 3 * t_ref * self.cfg.angle_acc_norm_rad_s2 ** 2)).unsqueeze(0)
            val_omega = np.deg2rad(self.cfg.max_omega_deg) * self.cfg.dtau
            val_acc = np.deg2rad(self.cfg.max_ang_acc_deg) * (self.cfg.dtau ** 2) * sigma_ref_in
            return [
                to_t(self.cfg.x_init),
                to_t(self.cfg.eta_init),
                t_A_in, t_B_in, t_C_in, t_S_in, t_z_in,
                to_t(X_ref_in), to_t(U_ref_in),
                to_t([self.cfg.w_nu]), to_t([w_delta_in]),
                t_w_v, t_w_a,
                to_t(np.full(self.cfg.K, self.cfg.T_max)),
                to_t(np.full(self.cfg.K, val_omega)),
                to_t(np.full(self.cfg.K, val_acc)),
            ]

        # Run outer SCP iterations stop-gradient and solve-only for speed.
        with torch.no_grad():
            for it in range(self.cfg.max_iterations):
                A_bar, B_bar, C_bar, S_bar, z_bar = self.integrator.calculate_discretization(
                    X_np, U_np, sigma_np, force_np
                )
                last_subproblem_ref = (
                    X_np.copy(), U_np.copy(), sigma_np, local_w_delta,
                    A_bar, B_bar, C_bar, S_bar, z_bar,
                )
                args = build_subproblem_args(
                    to_t(A_bar), to_t(B_bar), to_t(C_bar), to_t(S_bar), to_t(z_bar),
                    X_np, U_np, sigma_np, local_w_delta,
                    w_vel_d, w_acc_d,
                )
                X_t, U_t, sigma_t, nu_t, _ = self.layer(*args, solver_args={"solve_method": cp.ECOS})

                X_new = X_t.squeeze(0)
                U_new = U_t.squeeze(0)
                sigma_new = sigma_t.squeeze(0)
                nu_new = nu_t.squeeze(0)

                del_val = (
                    torch.sum((X_new - to_t(X_np).squeeze(0)) ** 2)
                    + torch.sum((U_new - to_t(U_np).squeeze(0)) ** 2)
                ).item()
                sig_norm_val = abs(sigma_new.item() - sigma_np)
                nu_norm_val = torch.max(torch.abs(nu_new)).item()

                X_np = X_new.cpu().numpy()
                U_np = U_new.cpu().numpy()
                sigma_np = float(sigma_new.cpu().item())

                all_X.append(X_np.copy())
                all_U.append(U_np.copy())

                X_rollout_check = self._rollout_torch(U_new, sigma_new, force_np)
                nonlinear_defect = torch.max(torch.abs(X_rollout_check - X_new)).item()
                terminal_rollout_error = torch.max(
                    torch.abs(X_rollout_check[1:7, -1] - X_new[1:7, -1])
                ).item()

                tol = self.cfg.convergence_tol
                if (
                    del_val < tol
                    and sig_norm_val < tol
                    and nu_norm_val < tol
                    and nonlinear_defect < self.cfg.nonlinear_defect_tol
                    and terminal_rollout_error < self.cfg.terminal_rollout_tol
                ):
                    converged = True
                    print(f"SCP converged at iteration {it + 1}.")
                    break

                local_w_delta *= 1.2

        self.last_diagnostics = {
            "converged": converged,
            "iterations": len(all_X) - 1,
            "virtual_control_inf": nu_norm_val,
            "trust_region_state_control": del_val,
            "trust_region_time": sig_norm_val,
            "nonlinear_defect_inf": nonlinear_defect,
            "terminal_rollout_inf": terminal_rollout_error,
        }
        if not converged and self.cfg.fail_on_nonconvergence:
            raise RuntimeError(
                "SCP did not produce a dynamically feasible trajectory: "
                f"{self.last_diagnostics}. Increase max_iterations or inspect the scenario constraints."
            )

        needs_weight_grad = torch.is_grad_enabled() and any(
            torch.is_tensor(w) and w.requires_grad for w in (w_vel_t, w_acc_t)
        )
        needs_force_grad = (
            torch.is_grad_enabled()
            and torch.is_tensor(force_sequence)
            and force_sequence.requires_grad
            and drag_env is None
        )
        if (needs_weight_grad or needs_force_grad) and last_subproblem_ref is not None:
            X_ref_np, U_ref_np, sigma_ref_np, local_w_delta_ref, A_bar_ref, B_bar_ref, C_bar_ref, S_bar_ref, z_bar_ref = last_subproblem_ref
            if needs_force_grad:
                d_A, d_B, d_C, d_S, d_z = self._calculate_discretization_torch(
                    X_ref_np, U_ref_np, sigma_ref_np, force_sequence
                )
                t_A, t_B, t_C, t_S, t_z = (
                    d_A.unsqueeze(0), d_B.unsqueeze(0), d_C.unsqueeze(0),
                    d_S.unsqueeze(0), d_z.unsqueeze(0),
                )
            else:
                t_A, t_B, t_C = to_t(A_bar_ref), to_t(B_bar_ref), to_t(C_bar_ref)
                t_S, t_z = to_t(S_bar_ref), to_t(z_bar_ref)

            diff_args = build_subproblem_args(
                t_A, t_B, t_C, t_S, t_z,
                X_ref_np, U_ref_np, sigma_ref_np, local_w_delta_ref,
                w_vel_t, w_acc_t,
            )
            _, U_t, sigma_t, _, _ = self.layer(
                *diff_args, solver_args={"solve_method": cp.ECOS, "mode": "dense"}
            )
            U_new = U_t.squeeze(0)
            sigma_new = sigma_t.squeeze(0)

        rollout_force = force_sequence if torch.is_tensor(force_sequence) else force_np
        X_dynamic = self._rollout_torch(U_new, sigma_new, rollout_force)
        return X_dynamic, U_new, sigma_new, all_X, all_U

    def _calculate_discretization_torch(
        self, X: np.ndarray, U: np.ndarray, sigma: float, force: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized differentiable RK4 discretization of the variational equations."""
        n_x, n_u = self.cfg.n_x, self.cfg.n_u
        n_seg = self.cfg.K - 1
        substeps = max(self.cfg.rollout_substeps, 8)
        h = (1.0 / n_seg) / substeps

        X_t = torch.as_tensor(X[:, :-1].T, dtype=force.dtype, device=force.device)
        U0 = torch.as_tensor(U[:, :-1].T, dtype=force.dtype, device=force.device)
        U1 = torch.as_tensor(U[:, 1:].T, dtype=force.dtype, device=force.device)
        F0 = force[:, :-1].T
        F1 = force[:, 1:].T
        sigma_t = torch.as_tensor(sigma, dtype=force.dtype, device=force.device)
        g_I = torch.as_tensor(self.cfg.g_I, dtype=force.dtype, device=force.device).view(1, 3)

        x = X_t
        Phi = torch.eye(n_x, dtype=force.dtype, device=force.device).unsqueeze(0).expand(n_seg, n_x, n_x).clone()
        B_bar = torch.zeros((n_seg, n_x, n_u), dtype=force.dtype, device=force.device)
        C_bar = torch.zeros((n_seg, n_x, n_u), dtype=force.dtype, device=force.device)
        S_bar = torch.zeros((n_seg, n_x), dtype=force.dtype, device=force.device)
        z_bar = torch.zeros((n_seg, n_x), dtype=force.dtype, device=force.device)

        def eval_rhs(x_s, Phi_s, B_s, C_s, S_s, z_s, beta: float):
            alpha = 1.0 - beta
            u_s = U0 + beta * (U1 - U0)
            d_s = F0 + beta * (F1 - F0)
            m = x_s[:, 0:1]
            tx, theta, psi = u_s[:, 0], u_s[:, 1], u_s[:, 2]
            cth, sth = torch.cos(theta), torch.sin(theta)
            cpsi, spsi = torch.cos(psi), torch.sin(psi)
            dir_vec = torch.stack((cpsi * cth, spsi * cth, -sth), dim=-1)

            f_subs = torch.cat(
                (-self.cfg.alpha_m * tx.unsqueeze(-1), x_s[:, 4:7], (tx.unsqueeze(-1) * dir_vec + d_s) / m + g_I),
                dim=-1,
            )

            A_c = torch.zeros((n_seg, n_x, n_x), dtype=force.dtype, device=force.device)
            A_c[:, 1, 4] = 1.0
            A_c[:, 2, 5] = 1.0
            A_c[:, 3, 6] = 1.0
            A_c[:, 4:7, 0] = -(tx.unsqueeze(-1) * dir_vec + d_s) / (m * m)
            A_subs = sigma_t * A_c

            B_c = torch.zeros((n_seg, n_x, n_u), dtype=force.dtype, device=force.device)
            B_c[:, 0, 0] = -self.cfg.alpha_m
            inv_m = 1.0 / m.squeeze(-1)
            tx_m = tx * inv_m
            B_c[:, 4, 0] = cpsi * cth * inv_m
            B_c[:, 5, 0] = spsi * cth * inv_m
            B_c[:, 6, 0] = -sth * inv_m
            B_c[:, 4, 1] = -cpsi * sth * tx_m
            B_c[:, 5, 1] = -spsi * sth * tx_m
            B_c[:, 6, 1] = -cth * tx_m
            B_c[:, 4, 2] = -spsi * cth * tx_m
            B_c[:, 5, 2] = cpsi * cth * tx_m
            B_subs = sigma_t * B_c

            dx = sigma_t * f_subs
            dPhi = A_subs @ Phi_s
            dB = A_subs @ B_s + alpha * B_subs
            dC = A_subs @ C_s + beta * B_subs
            dS = (A_subs @ S_s.unsqueeze(-1)).squeeze(-1) + f_subs
            Ax_Bu = (A_subs @ x_s.unsqueeze(-1)).squeeze(-1) + (B_subs @ u_s.unsqueeze(-1)).squeeze(-1)
            dz = (A_subs @ z_s.unsqueeze(-1)).squeeze(-1) - Ax_Bu
            return dx, dPhi, dB, dC, dS, dz

        for j in range(substeps):
            b0 = j / substeps
            bm = (j + 0.5) / substeps
            b1 = (j + 1.0) / substeps
            k1 = eval_rhs(x, Phi, B_bar, C_bar, S_bar, z_bar, b0)
            k2 = eval_rhs(
                x + 0.5 * h * k1[0], Phi + 0.5 * h * k1[1], B_bar + 0.5 * h * k1[2],
                C_bar + 0.5 * h * k1[3], S_bar + 0.5 * h * k1[4], z_bar + 0.5 * h * k1[5], bm,
            )
            k3 = eval_rhs(
                x + 0.5 * h * k2[0], Phi + 0.5 * h * k2[1], B_bar + 0.5 * h * k2[2],
                C_bar + 0.5 * h * k2[3], S_bar + 0.5 * h * k2[4], z_bar + 0.5 * h * k2[5], bm,
            )
            k4 = eval_rhs(
                x + h * k3[0], Phi + h * k3[1], B_bar + h * k3[2],
                C_bar + h * k3[3], S_bar + h * k3[4], z_bar + h * k3[5], b1,
            )
            w = h / 6.0
            x = x + w * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            Phi = Phi + w * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            B_bar = B_bar + w * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
            C_bar = C_bar + w * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
            S_bar = S_bar + w * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])
            z_bar = z_bar + w * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5])

        return (
            Phi.transpose(1, 2).reshape(n_seg, -1).T,
            B_bar.transpose(1, 2).reshape(n_seg, -1).T,
            C_bar.transpose(1, 2).reshape(n_seg, -1).T,
            S_bar.T,
            z_bar.T,
        )

    def _torch_dynamics(
        self, x: torch.Tensor, u: torch.Tensor, drag: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Torch version of the reduced 3-DOF model used for differentiable rollout."""
        thrust, theta, psi = u[0], u[1], u[2]
        direction = torch.stack(
            (torch.cos(psi) * torch.cos(theta), torch.sin(psi) * torch.cos(theta), -torch.sin(theta))
        )
        gravity = torch.as_tensor(self.cfg.g_I, dtype=x.dtype, device=x.device)
        acceleration = thrust * direction / x[0] + gravity
        if self.model.drag_env is not None:
            acceleration = acceleration + drag_torch(x, self.model.drag_env) / x[0]
        if drag is not None:
            acceleration = acceleration + drag / x[0]
        return torch.cat(
            (
                (-self.cfg.alpha_m * thrust).reshape(1),
                x[4:7],
                acceleration,
            )
        )

    def _rollout_torch(
        self, U: torch.Tensor, sigma: torch.Tensor, force_sequence=None,
    ) -> torch.Tensor:
        """FOH-control RK4 rollout on the normalized grid; fully differentiable."""
        x = torch.as_tensor(self.cfg.x_init, dtype=U.dtype, device=U.device)
        states = [x]
        if force_sequence is None:
            force = torch.zeros((3, self.cfg.K), dtype=U.dtype, device=U.device)
        else:
            force = torch.as_tensor(force_sequence, dtype=U.dtype, device=U.device)
        h = sigma.reshape(()) * self.cfg.dtau / self.cfg.rollout_substeps
        for k in range(self.cfg.K - 1):
            u0, u1 = U[:, k], U[:, k + 1]
            d0, d1 = force[:, k], force[:, k + 1]
            for j in range(self.cfg.rollout_substeps):
                a0 = j / self.cfg.rollout_substeps
                am = (j + 0.5) / self.cfg.rollout_substeps
                a1 = (j + 1.0) / self.cfg.rollout_substeps
                uj0 = u0 + a0 * (u1 - u0)
                ujm = u0 + am * (u1 - u0)
                uj1 = u0 + a1 * (u1 - u0)
                dj0 = d0 + a0 * (d1 - d0)
                djm = d0 + am * (d1 - d0)
                dj1 = d0 + a1 * (d1 - d0)
                k1 = self._torch_dynamics(x, uj0, dj0)
                k2 = self._torch_dynamics(x + 0.5 * h * k1, ujm, djm)
                k3 = self._torch_dynamics(x + 0.5 * h * k2, ujm, djm)
                k4 = self._torch_dynamics(x + h * k3, uj1, dj1)
                x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            states.append(x)
        return torch.stack(states, dim=1)


if __name__ == "__main__":
    cfg = ReducedMoreConfig()
    model = ReducedMoreModel(cfg)
    planner = DifferentiableSCPPlanner(cfg, model)

    # Fixed comparison coefficient for the dimensionless rate penalties.
    w_vel_nom = torch.full((cfg.K - 1,), 0.01, dtype=torch.float64)
    w_acc_nom = torch.full((cfg.K - 2,), 0.01, dtype=torch.float64)

    print("Testing DifferentiableSCPPlanner nominal trajectory...")
    with torch.no_grad():
        X_ref, U_ref, sigma, hist_X, hist_U = planner(
            w_vel_nom, w_acc_nom
        )

    print(f"Optimal Flight Time: {sigma.item():.3f} s")
    print(f"Terminal Position: x={X_ref[1, -1].item():.4f}, y={X_ref[2, -1].item():.4f}, z={X_ref[3, -1].item():.4f}")
