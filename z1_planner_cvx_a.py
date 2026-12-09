from __future__ import annotations

import time
from dataclasses import dataclass, field
import cvxpy as cp
import numpy as np
import sympy as sp
from scipy.integrate import odeint
import torch
import torch.nn as nn
from z7_drag_model import drag_environment, drag_numpy, drag_torch

# 设置全局双精度以保证优化数值稳定性
torch.set_default_dtype(torch.float64)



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
    trust_weight_growth: float = 1.2
    # 3-DOF fast-convergence & vectorized discretization options (experimental)
    use_vectorized_rk4: bool = True
    rk4_substeps: int = 4
    adaptive_trust_growth: bool = True
    fast_trust_growth: float = 2.0
    fast_growth_del_thresh: float = 0.5
    fast_growth_nu_thresh: float = 1e-3
    # Rounded engineering reference values selected from the ordinary scale of
    # the current landing trajectories.  Every physical objective term is
    # normalized by these values before the user/WeightNet weight is applied.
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
    """FOH discretization by direct first-order sensitivity integration.

    Integrate A, B, C, S and the affine offset z in their original coordinates,
    without inverting the state transition matrix. The model, odeint settings,
    FOH control/drag interpolation and column-major output layout are unchanged.
    """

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
            self.B_bar[:, k] = V[self.b_ind].reshape((self.n_x, self.n_u)).flatten(order="F")
            self.C_bar[:, k] = V[self.c_ind].reshape((self.n_x, self.n_u)).flatten(order="F")
            self.S_bar[:, k] = V[self.s_ind]
            self.z_bar[:, k] = V[self.z_ind]
        return self.A_bar, self.B_bar, self.C_bar, self.S_bar, self.z_bar

    def _ode_dVdt(self, V, t, u_t0, u_t1, sigma, drag_t0, drag_t1):
        alpha = (self.dt - t) / self.dt
        beta = t / self.dt
        x = V[self.x_ind]
        u = u_t0 + beta * (u_t1 - u_t0)
        drag = drag_t0 + beta * (drag_t1 - drag_t0)

        f_subs = self.model.f(x, u, drag)
        A_subs = sigma * self.model.A(x, u, drag)
        B_subs = sigma * self.model.B(x, u)

        dVdt = np.zeros_like(V)
        dVdt[self.x_ind] = sigma * f_subs
        dVdt[self.a_ind] = (A_subs @ V[self.a_ind].reshape((self.n_x, self.n_x))).reshape(-1)
        # dB/dtau = A_c B + (1-beta) B_c, dC/dtau = A_c C + beta B_c.
        # Here A_subs and B_subs already include the time scale sigma.
        dVdt[self.b_ind] = (
            A_subs @ V[self.b_ind].reshape((self.n_x, self.n_u)) + alpha * B_subs
        ).reshape(-1)
        dVdt[self.c_ind] = (
            A_subs @ V[self.c_ind].reshape((self.n_x, self.n_u)) + beta * B_subs
        ).reshape(-1)
        dVdt[self.s_ind] = A_subs @ V[self.s_ind] + f_subs
        dVdt[self.z_ind] = A_subs @ V[self.z_ind] - A_subs @ x - B_subs @ u
        return dVdt


class VectorizedRK4Integrator:
    """Batch-vectorized fixed-step RK4 sensitivity integrator for 3-DOF dynamics.

    Exploits the sparse 7-state analytic structure of the 3-DOF point-mass model
    to integrate all (K - 1) intervals simultaneously in NumPy without Python loops
    or SymPy callbacks.
    """

    def __init__(self, model: ReducedMoreModel, K: int, substeps: int = 4):
        self.model = model
        self.cfg = model.cfg
        self.K = K
        self.M = K - 1
        self.n_x = model.n_x
        self.n_u = model.n_u
        self.dt = 1.0 / (K - 1)
        self.substeps = max(1, int(substeps))

        self.A_bar = np.zeros((self.n_x * self.n_x, self.M))
        self.B_bar = np.zeros((self.n_x * self.n_u, self.M))
        self.C_bar = np.zeros((self.n_x * self.n_u, self.M))
        self.S_bar = np.zeros((self.n_x, self.M))
        self.z_bar = np.zeros((self.n_x, self.M))

    def _batch_rhs(
        self,
        x: np.ndarray,      # (M, 7)
        Phi: np.ndarray,    # (M, 7, 7)
        Bmat: np.ndarray,   # (M, 7, 3)
        Cmat: np.ndarray,   # (M, 7, 3)
        Svec: np.ndarray,   # (M, 7)
        zvec: np.ndarray,   # (M, 7)
        beta: float,
        u0: np.ndarray,     # (M, 3)
        u1: np.ndarray,     # (M, 3)
        sigma: float,
        f0: np.ndarray,     # (M, 3)
        f1: np.ndarray,     # (M, 3)
    ):
        alpha = 1.0 - beta
        u = alpha * u0 + beta * u1          # (M, 3)
        f_ext = alpha * f0 + beta * f1      # (M, 3)

        m = x[:, 0]                         # (M,)
        inv_m = 1.0 / m
        inv_m2 = inv_m * inv_m

        tx = u[:, 0]
        theta = u[:, 1]
        psi = u[:, 2]
        cth, sth = np.cos(theta), np.sin(theta)
        cpsi, spsi = np.cos(psi), np.sin(psi)

        d0 = cpsi * cth
        d1 = spsi * cth
        d2 = -sth

        F0 = tx * d0 + f_ext[:, 0]
        F1 = tx * d1 + f_ext[:, 1]
        F2 = tx * d2 + f_ext[:, 2]

        drag_env = self.model.drag_env
        if drag_env is not None:
            alt = x[:, 1]
            v_rel = x[:, 4:7].copy()
            in_gust = (alt > drag_env["gust_alt_min"]) & (alt < drag_env["gust_alt_max"])
            if np.any(in_gust):
                v_rel[in_gust, 1] -= drag_env["wind_y"]
            speed = np.sqrt(np.sum(v_rel * v_rel, axis=1) + 1e-12)
            q = drag_env["k_drag"] * np.exp(-alt / drag_env["H_scale"])
            a_drag = speed + 0.5 * speed * speed
            f_drag = -(q * a_drag)[:, None] * v_rel
            F0 = F0 + f_drag[:, 0]
            F1 = F1 + f_drag[:, 1]
            F2 = F2 + f_drag[:, 2]

        # Continuous dynamics f_subs: (M, 7)
        f_subs = np.empty_like(x)
        f_subs[:, 0] = -self.cfg.alpha_m * tx
        f_subs[:, 1:4] = x[:, 4:7]
        f_subs[:, 4] = F0 * inv_m + self.cfg.g_I[0]
        f_subs[:, 5] = F1 * inv_m + self.cfg.g_I[1]
        f_subs[:, 6] = F2 * inv_m + self.cfg.g_I[2]

        # Continuous A_c = sigma * df/dx: (M, 7, 7)
        A_s = np.zeros((self.M, 7, 7))
        A_s[:, 1, 4] = sigma
        A_s[:, 2, 5] = sigma
        A_s[:, 3, 6] = sigma
        A_s[:, 4, 0] = -sigma * F0 * inv_m2
        A_s[:, 5, 0] = -sigma * F1 * inv_m2
        A_s[:, 6, 0] = -sigma * F2 * inv_m2
        if drag_env is not None:
            s_inv_m_drag = sigma * inv_m
            A_s[:, 4:7, 1] += (-f_drag / drag_env["H_scale"]) * s_inv_m_drag[:, None]
            outer_vv = v_rel[:, :, None] * v_rel[:, None, :]
            jac_v = -q[:, None, None] * (
                a_drag[:, None, None] * np.eye(3)[None, :, :]
                + ((1.0 + speed) / speed)[:, None, None] * outer_vv
            )
            A_s[:, 4:7, 4:7] += s_inv_m_drag[:, None, None] * jac_v

        # Continuous B_c = sigma * df/du: (M, 7, 3)
        B_s = np.zeros((self.M, 7, 3))
        tx_inv_m = sigma * tx * inv_m
        s_inv_m = sigma * inv_m
        B_s[:, 0, 0] = -sigma * self.cfg.alpha_m
        B_s[:, 4, 0] = s_inv_m * d0
        B_s[:, 5, 0] = s_inv_m * d1
        B_s[:, 6, 0] = s_inv_m * d2
        B_s[:, 4, 1] = -tx_inv_m * cpsi * sth
        B_s[:, 5, 1] = -tx_inv_m * spsi * sth
        B_s[:, 6, 1] = -tx_inv_m * cth
        B_s[:, 4, 2] = -tx_inv_m * spsi * cth
        B_s[:, 5, 2] = tx_inv_m * cpsi * cth

        dx = sigma * f_subs
        dPhi = A_s @ Phi
        dB = A_s @ Bmat + alpha * B_s
        dC = A_s @ Cmat + beta * B_s
        dS = np.einsum("mij,mj->mi", A_s, Svec) + f_subs
        dz = (
            np.einsum("mij,mj->mi", A_s, zvec)
            - np.einsum("mij,mj->mi", A_s, x)
            - np.einsum("mij,mj->mi", B_s, u)
        )
        return dx, dPhi, dB, dC, dS, dz

    def calculate_discretization(
        self, X: np.ndarray, U: np.ndarray, sigma: float, force_sequence: np.ndarray | None = None
    ):
        if force_sequence is None:
            force_sequence = np.zeros((3, self.K))

        x = X[:, :-1].T.copy()                  # (M, 7)
        u0 = U[:, :-1].T                        # (M, 3)
        u1 = U[:, 1:].T                         # (M, 3)
        f0 = force_sequence[:, :-1].T           # (M, 3)
        f1 = force_sequence[:, 1:].T            # (M, 3)

        Phi = np.broadcast_to(np.eye(7), (self.M, 7, 7)).copy()
        Bmat = np.zeros((self.M, 7, 3))
        Cmat = np.zeros((self.M, 7, 3))
        Svec = np.zeros((self.M, 7))
        zvec = np.zeros((self.M, 7))

        h = self.dt / self.substeps
        for s in range(self.substeps):
            b0 = s / self.substeps
            bm = (s + 0.5) / self.substeps
            b1 = (s + 1.0) / self.substeps

            k1 = self._batch_rhs(x, Phi, Bmat, Cmat, Svec, zvec, b0, u0, u1, sigma, f0, f1)
            k2 = self._batch_rhs(
                x + 0.5 * h * k1[0], Phi + 0.5 * h * k1[1], Bmat + 0.5 * h * k1[2],
                Cmat + 0.5 * h * k1[3], Svec + 0.5 * h * k1[4], zvec + 0.5 * h * k1[5],
                bm, u0, u1, sigma, f0, f1,
            )
            k3 = self._batch_rhs(
                x + 0.5 * h * k2[0], Phi + 0.5 * h * k2[1], Bmat + 0.5 * h * k2[2],
                Cmat + 0.5 * h * k2[3], Svec + 0.5 * h * k2[4], zvec + 0.5 * h * k2[5],
                bm, u0, u1, sigma, f0, f1,
            )
            k4 = self._batch_rhs(
                x + h * k3[0], Phi + h * k3[1], Bmat + h * k3[2],
                Cmat + h * k3[3], Svec + h * k3[4], zvec + h * k3[5],
                b1, u0, u1, sigma, f0, f1,
            )
            c = h / 6.0
            x += c * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            Phi += c * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            Bmat += c * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
            Cmat += c * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
            Svec += c * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])
            zvec += c * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5])

        # Column-major (order='F') flattening to match Integrator layout
        self.A_bar[:, :] = np.transpose(Phi, (2, 1, 0)).reshape(self.n_x * self.n_x, self.M)
        self.B_bar[:, :] = np.transpose(Bmat, (2, 1, 0)).reshape(self.n_x * self.n_u, self.M)
        self.C_bar[:, :] = np.transpose(Cmat, (2, 1, 0)).reshape(self.n_x * self.n_u, self.M)
        self.S_bar[:, :] = Svec.T
        self.z_bar[:, :] = zvec.T
        return self.A_bar, self.B_bar, self.C_bar, self.S_bar, self.z_bar


class ConvexSCPPlanner(nn.Module):
    """Inference-only SCP using ordinary parameterized CVXPY solves.

    The reduced model, objective, constraints and reference updates originate
    from v2. Stopping uses virtual control and iterate changes only. Torch
    tensors are retained at the interface for
    the frozen networks and tracking simulator; no optimization gradients exist.
    """

    def __init__(
        self, cfg: ReducedMoreConfig, model: ReducedMoreModel,
        solver: str = "ECOS", warm_start: bool = False,
    ):
        super().__init__()
        self.cfg = cfg
        self.model = model
        if cfg.use_vectorized_rk4:
            self.integrator = VectorizedRK4Integrator(model, cfg.K, substeps=cfg.rk4_substeps)
        else:
            self.integrator = Integrator(model, cfg.K)
        self.solver = solver.upper()
        self.solver_warm_start = warm_start
        if self.solver not in cp.installed_solvers():
            raise RuntimeError(f"Solver {self.solver} is not installed: {cp.installed_solvers()}")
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

        self._build_problem()

    def _build_problem(self):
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

        self.problem = cp.Problem(objective, constraints)
        if not self.problem.is_dpp():
            raise RuntimeError("The inference problem must remain DPP compliant")
        self.parameter_order = [
                self.p_x_init, self.p_eta_init, self.p_A_bar, self.p_B_bar, self.p_C_bar, self.p_S_bar, self.p_z_bar,
                self.p_X_last, self.p_U_last,
                self.p_w_nu, self.p_w_delta,
                self.p_w_vel, self.p_w_acc,
                self.p_T_max, self.p_omega_bound, self.p_acc_bound,
            ]
        self.variable_order = [
            self.X, self.U, self.sigma, self.nu, self.delta_norm
        ]

    def _solve_subproblem(self, args):
        for parameter, value in zip(self.parameter_order, args):
            parameter.value = value.detach().cpu().numpy()[0]
        # Cache the DPP canonicalization, while leaving solver warm start off by
        # default to match v2's independent ECOS forward solves.
        self.problem.solve(solver=self.solver, warm_start=self.solver_warm_start)
        if self.problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(
                f"{self.solver} returned {self.problem.status}; no trajectory returned"
            )
        outputs = []
        for variable in self.variable_order:
            value = np.asarray(variable.value, dtype=float)
            if not np.all(np.isfinite(value)):
                raise RuntimeError(f"Non-finite {variable.name()} returned by {self.solver}")
            outputs.append(torch.from_numpy(value.copy()).unsqueeze(0))
        return outputs

    def compile_problem(self) -> float:
        """Compile the DPP graph once, without solving or trajectory rollout."""
        start = time.perf_counter()
        for parameter in self.parameter_order:
            if parameter.value is None:
                parameter.value = np.zeros(parameter.shape)
        self.problem.get_problem_data(solver=self.solver, enforce_dpp=True)
        self.compilation_time_s = time.perf_counter() - start
        return self.compilation_time_s

    @torch.no_grad()
    def forward(
        self,
        w_vel_t: torch.Tensor,
        w_acc_t: torch.Tensor,
        warm_start_trajectory: tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor, float | torch.Tensor] | None = None,
        force_sequence: np.ndarray | torch.Tensor | None = None,
        drag_env: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[np.ndarray], list[np.ndarray]]:
        """
        Run the same SCP iterations as v2, using Problem.solve at every step.
        """
        if drag_env is not None and force_sequence is not None:
            raise ValueError('Use either state-dependent drag_env or frozen force_sequence, not both')
        self.model.drag_env = drag_environment(drag_env)
        start_time = time.perf_counter()
        discretization_time = 0.0
        subproblem_time = 0.0
        solver_time = 0.0
        iteration_history = []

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
        nonlinear_defect = float("nan")
        terminal_rollout_error = float("nan")

        for it in range(self.cfg.max_iterations):
            step_start = time.perf_counter()
            A_bar, B_bar, C_bar, S_bar, z_bar = self.integrator.calculate_discretization(
                X_np, U_np, sigma_np, force_np
            )
            discretization_time += time.perf_counter() - step_start

            t_A, t_B, t_C = to_t(A_bar), to_t(B_bar), to_t(C_bar)
            t_S, t_z = to_t(S_bar), to_t(z_bar)
            t_X_last, t_U_last = to_t(X_np), to_t(U_np)

            t_w_nu = to_t([self.cfg.w_nu])
            t_w_del = to_t([local_w_delta])
            dt = sigma_np * self.cfg.dtau
            # Dimensionless integral: sum(dt/t_ref * (physical_rate/rate_ref)^2).
            t_ref = self.cfg.regularization_time_norm_s
            t_w_vel = (
                w_vel_t / (dt * t_ref * self.cfg.angle_rate_norm_rad_s ** 2)
            ).unsqueeze(0)
            t_w_acc = (
                w_acc_t / (dt ** 3 * t_ref * self.cfg.angle_acc_norm_rad_s2 ** 2)
            ).unsqueeze(0)

            t_x0 = to_t(self.cfg.x_init)
            t_eta0 = to_t(self.cfg.eta_init)

            val_omega = np.deg2rad(self.cfg.max_omega_deg) * self.cfg.dtau
            val_acc = np.deg2rad(self.cfg.max_ang_acc_deg) * (self.cfg.dtau ** 2) * sigma_np
            t_omega_bound = to_t(np.full(self.cfg.K, val_omega))
            t_acc_bound = to_t(np.full(self.cfg.K, val_acc))
            t_T_max = to_t(np.full(self.cfg.K, self.cfg.T_max))

            args = [
                t_x0, t_eta0, t_A, t_B, t_C, t_S, t_z,
                t_X_last, t_U_last,
                t_w_nu, t_w_del,
                t_w_vel, t_w_acc,
                t_T_max, t_omega_bound, t_acc_bound,
            ]

            solve_start = time.perf_counter()
            outputs = self._solve_subproblem(args)
            subproblem_time += time.perf_counter() - solve_start
            solver_time += float(self.problem.solver_stats.solve_time or 0.0)
            X_t, U_t, sigma_t, nu_t, del_t = outputs

            X_new = X_t.squeeze(0)
            U_new = U_t.squeeze(0)
            sigma_new = sigma_t.squeeze(0)
            nu_new = nu_t.squeeze(0)

            # Measure actual state/control and time steps for convergence.
            del_val = (
                torch.sum((X_new - t_X_last.squeeze(0)) ** 2)
                + torch.sum((U_new - t_U_last.squeeze(0)) ** 2)
            ).item()
            sig_norm_val = abs(sigma_new.item() - sigma_np)
            nu_norm_val = torch.max(torch.abs(nu_new)).item()
            state_control_step_squared = float(
                np.sum((X_new.numpy() - X_np) ** 2)
                + np.sum((U_new.numpy() - U_np) ** 2)
            )
            time_step = abs(float(sigma_new.item()) - sigma_np)

            X_np = X_new.detach().cpu().numpy()
            U_np = U_new.detach().cpu().numpy()
            sigma_np = float(sigma_new.detach().cpu().item())

            all_X.append(X_np.copy())
            all_U.append(U_np.copy())

            tol = self.cfg.convergence_tol
            iteration_history.append({
                "iteration": it + 1,
                "objective": float(self.problem.value),
                "status": self.problem.status,
                "sigma": sigma_np,
                "virtual_control_inf": nu_norm_val,
                "trust_region_state_control": del_val,
                "trust_region_time": sig_norm_val,
                "nonlinear_defect_inf": nonlinear_defect,
                "terminal_rollout_inf": terminal_rollout_error,
                "state_control_step_squared": state_control_step_squared,
                "time_step": time_step,
            })
            if (
                del_val < tol
                and sig_norm_val < tol
                and nu_norm_val < tol
                and state_control_step_squared < tol
                and time_step < tol
            ):
                converged = True
                print(f"SCP converged at iteration {it + 1}.")
                break

            if (
                self.cfg.adaptive_trust_growth
                and nu_norm_val < self.cfg.fast_growth_nu_thresh
                and del_val < self.cfg.fast_growth_del_thresh
            ):
                local_w_delta *= self.cfg.fast_trust_growth
            else:
                local_w_delta *= self.cfg.trust_weight_growth

        self.last_diagnostics = {
            "converged": converged,
            "iterations": len(all_X) - 1,
            "virtual_control_inf": nu_norm_val,
            "trust_region_state_control": del_val,
            "trust_region_time": sig_norm_val,
            "nonlinear_defect_inf": nonlinear_defect,
            "terminal_rollout_inf": terminal_rollout_error,
            "stopping_rule": "virtual_control_and_iterate_changes_only",
            "state_control_step_squared": state_control_step_squared,
            "time_step": time_step,
            "solver": self.solver,
            "solver_warm_start": self.solver_warm_start,
            "discretization_time_s": discretization_time,
            "subproblem_wall_time_s": subproblem_time,
            "solver_time_s": solver_time,
        }
        self.iteration_history = iteration_history
        if not converged and self.cfg.fail_on_nonconvergence:
            raise RuntimeError(
                "SCP did not meet the virtual-control/iterate-change stopping criteria: "
                f"{self.last_diagnostics}. Increase max_iterations or inspect the scenario constraints."
            )

        # Return the final optimization state directly. Any nonlinear replay
        # belongs to evaluation and must be outside the caller's planning timer.
        self.last_diagnostics["planning_time_s"] = time.perf_counter() - start_time
        return X_new, U_new, sigma_new, all_X, all_U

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
        self, U: torch.Tensor, sigma: torch.Tensor, force_sequence=None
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
    planner = ConvexSCPPlanner(cfg, model)

    # Fixed comparison coefficient for the dimensionless rate penalties.
    w_vel_nom = torch.full((cfg.K - 1,), 0.01, dtype=torch.float64)
    w_acc_nom = torch.full((cfg.K - 2,), 0.01, dtype=torch.float64)

    print("Testing ConvexSCPPlanner nominal trajectory...")
    with torch.no_grad():
        X_ref, U_ref, sigma, hist_X, hist_U = planner(
            w_vel_nom, w_acc_nom
        )

    print(f"Optimal Flight Time: {sigma.item():.3f} s")
    print(f"Terminal Position: x={X_ref[1, -1].item():.4f}, y={X_ref[2, -1].item():.4f}, z={X_ref[3, -1].item():.4f}")
