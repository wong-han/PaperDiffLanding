"""Successive-convexification planner for the full 6-DOF landing model.

The state is ``[m, r(3), v(3), eta(3), omega_B(3)]`` and the control is
the physical body-frame thrust ``[Tx, Ty, Tz]``. No independent control torque and no
angular-acceleration constraint are used.  The nonlinear dynamics, including
the aerodynamic drag law, match ``../v1/z3_sim_env_diff.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from functools import lru_cache
import time
from typing import Any

import cvxpy as cp
import numpy as np
import sympy as sp
from scipy.integrate import odeint


Array = np.ndarray


@dataclass
class SixDoFConfig:
    """Physical, numerical, and SCvx parameters."""

    K: int = 20
    max_iterations: int = 200
    # Retained for command-line compatibility; odeint now chooses its own steps.
    integration_substeps: int = 1
    thrust_constraint_samples_per_interval: int = 21

    m_wet: float = 4.0
    m_dry: float = 2.5
    alpha_m: float = 0.036
    g_i: Array = field(default_factory=lambda: np.array([-0.981, 0.0, 0.0]))
    r_T_B: Array = field(default_factory=lambda: np.array([-0.035, 0.0, 0.0]))
    J_diag: Array = field(
        default_factory=lambda: np.array([4.05e-5, 1.6e-3, 1.6e-3])
    )

    T_min: float = 2.7
    T_max: float = 8.0
    max_gimbal_deg: float = 10.0
    glide_slope_deg: float = 45.0
    max_tilt_deg: float = 60.0
    tilt_margin_deg: float = 0.2
    max_omega_deg: float = 600.0

    sigma_guess: float = 3.0
    # Optional interior displacement used only to construct alternative SCvx
    # reference trajectories.  The quartic bump and its first derivative are
    # zero at both endpoints, so every guess has the same prescribed initial
    # and terminal position/velocity.
    guess_position_bump: Array = field(default_factory=lambda: np.zeros(3))
    sigma_min: float = 0.1
    sigma_max: float = 12.0

    k_drag: float = 3.0
    H_scale: float = 8.4
    velocity_drag_factor: float = 0.5
    gust_alt_min: float = 0.5
    gust_alt_max: float = 1.0
    wind_y: float = 0.0

    r_init: Array = field(default_factory=lambda: np.array([1.5, -0.3, -0.8]))
    v_init: Array = field(default_factory=lambda: np.array([-0.8, 0.2, 0.3]))
    eta_init: Array = field(
        default_factory=lambda: np.deg2rad(np.array([0.0, 8.0, -8.0]))
    )
    omega_init: Array = field(default_factory=lambda: np.zeros(3))
    r_final: Array = field(default_factory=lambda: np.zeros(3))
    v_final: Array = field(default_factory=lambda: np.zeros(3))
    eta_final: Array = field(default_factory=lambda: np.zeros(3))
    omega_final: Array = field(default_factory=lambda: np.zeros(3))

    weight_virtual_control: float = 1.0e2
    weight_trust_region: float = 5.0e-4
    weight_trust_time: float = 5.0e-4
    trust_weight_growth: float = 1.2

    convergence_tolerance: float = 1.0e-3
    nonlinear_defect_tolerance: float = 2.0e-3
    terminal_rollout_tolerance: float = 5.0e-3
    path_constraint_tolerance: float = 5.0e-4

    solver: str = "ECOS"
    verbose_solver: bool = False
    fail_on_nonconvergence: bool = True
    use_rk4: bool = False
    rk4_substeps: int = 4

    def __post_init__(self) -> None:
        if self.K < 3:
            raise ValueError("K must be at least 3")
        if self.integration_substeps < 1:
            raise ValueError("integration_substeps must be positive")
        if self.thrust_constraint_samples_per_interval < 2:
            raise ValueError("thrust_constraint_samples_per_interval must be at least 2")
        self.n_x = 13
        self.n_u = 3
        self.dtau = 1.0 / (self.K - 1)
        self.max_gimbal = np.deg2rad(self.max_gimbal_deg)
        self.tan_gimbal = np.tan(self.max_gimbal)
        self.tan_glide_slope = np.tan(np.deg2rad(self.glide_slope_deg))
        self.max_tilt = np.deg2rad(self.max_tilt_deg)
        self.max_tilt_convex = np.deg2rad(self.max_tilt_deg - self.tilt_margin_deg)
        self.max_omega = np.deg2rad(self.max_omega_deg)
        self.J = np.diag(np.asarray(self.J_diag, dtype=float))
        self.J_inv = np.diag(1.0 / np.asarray(self.J_diag, dtype=float))
        self.x_init = np.concatenate(
            ([self.m_wet], self.r_init, self.v_init, self.eta_init, self.omega_init)
        ).astype(float)
        self.x_terminal = np.concatenate(
            (self.r_final, self.v_final, self.eta_final, self.omega_final)
        ).astype(float)


@dataclass
class SCvxResult:
    X: Array
    U: Array
    sigma: float
    nonlinear_rollout: Array | None
    history: list[dict[str, float | int | str | bool]]
    converged: bool
    total_time_s: float
    solver_time_s: float

    @property
    def fuel_used_kg(self) -> float:
        if self.nonlinear_rollout is None:
            raise RuntimeError("Nonlinear replay was deferred; use summarize_result for fuel statistics")
        return float(self.nonlinear_rollout[0, 0] - self.nonlinear_rollout[0, -1])


@lru_cache(maxsize=1)
def _build_symbolic_continuous_jacobians():
    """Generate exact continuous-dynamics Jacobians once using SymPy."""
    x_symbols = sp.symbols(
        "m rx ry rz vx vy vz phi theta psi p q r", real=True
    )
    u_symbols = sp.symbols("Tx Ty Tz", real=True)
    (
        alpha_m,
        gx, gy, gz,
        rtx, rty, rtz,
        jx, jy, jz,
        k_drag, h_scale, velocity_drag_factor, wind_y,
    ) = sp.symbols(
        "alpha_m gx gy gz rtx rty rtz jx jy jz "
        "k_drag h_scale velocity_drag_factor wind_y",
        real=True,
    )

    m, rx, _, _, vx, vy, vz, phi, theta, psi, p, q, r = x_symbols
    Tx, Ty, Tz = u_symbols
    thrust = sp.Matrix([Tx, Ty, Tz])
    thrust_norm = sp.sqrt(Tx**2 + Ty**2 + Tz**2 + sp.Float(1.0e-12))
    velocity = sp.Matrix([vx, vy, vz])
    omega = sp.Matrix([p, q, r])

    c_phi, s_phi = sp.cos(phi), sp.sin(phi)
    c_theta, s_theta = sp.cos(theta), sp.sin(theta)
    c_psi, s_psi = sp.cos(psi), sp.sin(psi)
    R_x = sp.Matrix([[1, 0, 0], [0, c_phi, -s_phi], [0, s_phi, c_phi]])
    R_y = sp.Matrix([[c_theta, 0, s_theta], [0, 1, 0], [-s_theta, 0, c_theta]])
    R_z = sp.Matrix([[c_psi, -s_psi, 0], [s_psi, c_psi, 0], [0, 0, 1]])
    R_bi = R_z * R_y * R_x

    W = sp.Matrix(
        [
            [1, s_phi * s_theta / c_theta, c_phi * s_theta / c_theta],
            [0, c_phi, -s_phi],
            [0, s_phi / c_theta, c_phi / c_theta],
        ]
    )

    v_rel = sp.Matrix([vx, vy - wind_y, vz])
    speed = sp.sqrt(v_rel.dot(v_rel) + sp.Float(1.0e-12))
    drag_coefficient = (
        k_drag
        * sp.exp(-rx / h_scale)
        * (1 + velocity_drag_factor * speed)
    )
    drag = -drag_coefficient * speed * v_rel

    acceleration = (R_bi * thrust + drag) / m + sp.Matrix([gx, gy, gz])
    eta_dot = W * omega
    inertia = sp.diag(jx, jy, jz)
    moment = sp.Matrix([rtx, rty, rtz]).cross(thrust)
    omega_dot = inertia.inv() * (moment - omega.cross(inertia * omega))

    dynamics = sp.Matrix(
        [-alpha_m * thrust_norm, *velocity, *acceleration, *eta_dot, *omega_dot]
    )
    x_vector = sp.Matrix(x_symbols)
    u_vector = sp.Matrix(u_symbols)
    parameters = (
        alpha_m,
        gx, gy, gz,
        rtx, rty, rtz,
        jx, jy, jz,
        k_drag, h_scale, velocity_drag_factor, wind_y,
    )
    arguments = (*x_symbols, *u_symbols, *parameters)
    A_function = sp.lambdify(
        arguments, dynamics.jacobian(x_vector), modules="numpy", cse=True
    )
    B_function = sp.lambdify(
        arguments, dynamics.jacobian(u_vector), modules="numpy", cse=True
    )
    return A_function, B_function


class SixDoFDynamics:
    """NumPy implementation matched to ``Rocket6DoFDiff`` with zero torque."""

    def __init__(self, cfg: SixDoFConfig):
        self.cfg = cfg
        self._A_function, self._B_function = _build_symbolic_continuous_jacobians()

    def continuous_jacobians(
        self, state: Array, control: Array
    ) -> tuple[Array, Array]:
        """Evaluate analytic ``df/dx`` and ``df/du`` at one state-control pair."""
        cfg = self.cfg
        altitude = float(state[1])
        wind_y = (
            cfg.wind_y
            if cfg.gust_alt_min < altitude < cfg.gust_alt_max
            else 0.0
        )
        parameters = (
            cfg.alpha_m,
            *np.asarray(cfg.g_i, dtype=float),
            *np.asarray(cfg.r_T_B, dtype=float),
            *np.asarray(cfg.J_diag, dtype=float),
            cfg.k_drag,
            cfg.H_scale,
            cfg.velocity_drag_factor,
            wind_y,
        )
        arguments = (
            *np.asarray(state, dtype=float),
            *np.asarray(control, dtype=float),
            *parameters,
        )
        A = np.asarray(self._A_function(*arguments), dtype=float)
        B = np.asarray(self._B_function(*arguments), dtype=float)
        return A, B

    @staticmethod
    def safe_norm(value: Array, eps: float = 1.0e-12) -> float:
        return float(np.sqrt(np.dot(value, value) + eps))

    @staticmethod
    def rotation_matrix(eta: Array) -> Array:
        phi, theta, psi = eta
        c_phi, s_phi = np.cos(phi), np.sin(phi)
        c_theta, s_theta = np.cos(theta), np.sin(theta)
        c_psi, s_psi = np.cos(psi), np.sin(psi)
        R_x = np.array(
            [[1.0, 0.0, 0.0], [0.0, c_phi, -s_phi], [0.0, s_phi, c_phi]]
        )
        R_y = np.array(
            [[c_theta, 0.0, s_theta], [0.0, 1.0, 0.0], [-s_theta, 0.0, c_theta]]
        )
        R_z = np.array(
            [[c_psi, -s_psi, 0.0], [s_psi, c_psi, 0.0], [0.0, 0.0, 1.0]]
        )
        return R_z @ R_y @ R_x

    @staticmethod
    def tilt_angle(eta: Array) -> Array:
        """Angle between the body and inertial longitudinal axes.

        For the Z-Y-X Euler convention used here, ``e1.T @ R_BI @ e1`` is
        ``cos(theta) cos(psi)``.  Roll therefore does not enter the vehicle
        tilt constraint.
        """
        cosine = np.cos(eta[1]) * np.cos(eta[2])
        return np.arccos(np.clip(cosine, -1.0, 1.0))

    @staticmethod
    def euler_rate_mapping(eta: Array) -> Array:
        phi, theta = eta[0], eta[1]
        c_phi, s_phi = np.cos(phi), np.sin(phi)
        c_theta_raw = np.cos(theta)
        s_theta = np.sin(theta)
        if abs(c_theta_raw) < 1.0e-6:
            c_theta = 1.0e-6 if c_theta_raw >= 0.0 else -1.0e-6
        else:
            c_theta = c_theta_raw
        return np.array(
            [
                [1.0, s_phi * s_theta / c_theta, c_phi * s_theta / c_theta],
                [0.0, c_phi, -s_phi],
                [0.0, s_phi / c_theta, c_phi / c_theta],
            ]
        )

    def wind_velocity(self, altitude: float) -> Array:
        wind = np.zeros(3)
        if self.cfg.gust_alt_min < altitude < self.cfg.gust_alt_max:
            wind[1] = self.cfg.wind_y
        return wind

    def drag_force(self, state: Array) -> Array:
        altitude = float(state[1])
        v_rel = state[4:7] - self.wind_velocity(altitude)
        speed = self.safe_norm(v_rel)
        coefficient = (
            self.cfg.k_drag
            * np.exp(-altitude / self.cfg.H_scale)
            * (1.0 + self.cfg.velocity_drag_factor * speed)
        )
        return -coefficient * speed * v_rel

    @staticmethod
    def thrust_from_control(control: Array) -> Array:
        """The control is the physical body-frame thrust [Tx, Ty, Tz]."""
        return np.asarray(control, dtype=float)

    def f(self, state: Array, control: Array) -> Array:
        cfg = self.cfg
        m = float(state[0])
        vel = state[4:7]
        eta = state[7:10]
        omega = state[10:13]
        thrust_b = self.thrust_from_control(control)
        # The original OCP mass dynamics remain active throughout powered
        # flight. The dry-mass path constraint, rather than an artificial
        # derivative clamp, prevents propellant over-consumption.
        m_dot = -cfg.alpha_m * self.safe_norm(thrust_b)
        F_drag = self.drag_force(state)
        acceleration = (
            self.rotation_matrix(eta) @ thrust_b + F_drag
        ) / m + cfg.g_i
        eta_dot = self.euler_rate_mapping(eta) @ omega
        moment_b = np.cross(cfg.r_T_B, thrust_b)
        omega_dot = cfg.J_inv @ (
            moment_b - np.cross(omega, cfg.J @ omega)
        )
        return np.concatenate(([m_dot], vel, acceleration, eta_dot, omega_dot))

    def interval_map(
        self, state: Array, thrust_0: Array, thrust_1: Array, sigma: float
    ) -> Array:
        """Adaptive ``odeint`` integration with FOH body-frame thrust."""
        dtau = self.cfg.dtau

        def rhs(x: Array, tau: float) -> Array:
            alpha = np.clip(tau / dtau, 0.0, 1.0)
            control = thrust_0 + alpha * (thrust_1 - thrust_0)
            return float(sigma) * self.f(x, control)

        return np.asarray(
            odeint(rhs, np.asarray(state, dtype=float), [0.0, dtau])[-1],
            dtype=float,
        )

    def rollout(self, control: Array, sigma: float) -> Array:
        X = np.zeros((self.cfg.n_x, self.cfg.K))
        X[:, 0] = self.cfg.x_init
        for k in range(self.cfg.K - 1):
            X[:, k + 1] = self.interval_map(
                X[:, k], control[:, k], control[:, k + 1], sigma
            )
        return X

    def dense_rollout(
        self, control: Array, sigma: float, substeps_per_interval: int = 25
    ) -> tuple[Array, Array, Array]:
        """High-resolution FOH rollout for inter-node constraint checks."""
        if substeps_per_interval < 1:
            raise ValueError("substeps_per_interval must be positive")
        x = self.cfg.x_init.copy()
        states = [x.copy()]
        controls = [control[:, 0].copy()]
        times = [0.0]
        for k in range(self.cfg.K - 1):
            u_start, u_end = control[:, k], control[:, k + 1]
            tau_eval = np.linspace(0.0, self.cfg.dtau, substeps_per_interval + 1)

            def rhs(x_value: Array, tau: float) -> Array:
                alpha = np.clip(tau / self.cfg.dtau, 0.0, 1.0)
                u_value = u_start + alpha * (u_end - u_start)
                return float(sigma) * self.f(x_value, u_value)

            segment = odeint(rhs, x, tau_eval)
            for j in range(1, substeps_per_interval + 1):
                alpha = j / substeps_per_interval
                x = np.asarray(segment[j], dtype=float)
                states.append(x.copy())
                controls.append((u_start + alpha * (u_end - u_start)).copy())
                times.append(times[-1] + sigma * self.cfg.dtau / substeps_per_interval)
        return np.asarray(times), np.column_stack(states), np.column_stack(controls)


class DiscreteLinearizer:
    """Integrate the state and first-order sensitivities with ``odeint``."""

    def __init__(self, dynamics: SixDoFDynamics):
        self.dynamics = dynamics
        self.cfg = dynamics.cfg

    def linearize_interval(
        self, x: Array, u0: Array, u1: Array, sigma: float
    ) -> tuple[Array, Array, Array, Array, Array]:
        cfg = self.cfg
        nx, nu = cfg.n_x, cfg.n_u
        parameter_count = nx + 2 * nu + 1
        initial_D = np.zeros((nx, parameter_count))
        initial_D[:, :nx] = np.eye(nx)
        initial = np.concatenate((np.asarray(x, dtype=float), initial_D.ravel()))

        def augmented_rhs(value: Array, tau: float) -> Array:
            state = value[:nx]
            D = value[nx:].reshape(nx, parameter_count)
            alpha = np.clip(tau / cfg.dtau, 0.0, 1.0)
            control = (1.0 - alpha) * u0 + alpha * u1
            control_D = np.zeros((nu, parameter_count))
            control_D[:, nx:nx + nu] = (1.0 - alpha) * np.eye(nu)
            control_D[:, nx + nu:nx + 2 * nu] = alpha * np.eye(nu)
            f_value = self.dynamics.f(state, control)
            A_c, B_c = self.dynamics.continuous_jacobians(state, control)
            D_dot = float(sigma) * (A_c @ D + B_c @ control_D)
            D_dot[:, -1] += f_value
            return np.concatenate((float(sigma) * f_value, D_dot.ravel()))

        if cfg.use_rk4:
            substeps = max(1, int(cfg.rk4_substeps))
            h = cfg.dtau / substeps
            val = initial.copy()
            for s in range(substeps):
                t0 = s * h
                tm = (s + 0.5) * h
                t1 = (s + 1.0) * h
                k1 = augmented_rhs(val, t0)
                k2 = augmented_rhs(val + 0.5 * h * k1, tm)
                k3 = augmented_rhs(val + 0.5 * h * k2, tm)
                k4 = augmented_rhs(val + h * k3, t1)
                val += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            final = val
        else:
            final = odeint(augmented_rhs, initial, [0.0, cfg.dtau])[-1]
        state = np.asarray(final[:nx], dtype=float)
        D = np.asarray(final[nx:], dtype=float).reshape(nx, parameter_count)

        A = D[:, :nx]
        B = D[:, nx:nx + nu]
        C = D[:, nx + nu:nx + 2 * nu]
        S = D[:, -1]
        z = state - A @ x - B @ u0 - C @ u1 - S * sigma
        return A, B, C, S, z

    def linearize_trajectory(
        self, X: Array, U: Array, sigma: float
    ) -> tuple[Array, Array, Array, Array, Array]:
        cfg = self.cfg
        A = np.zeros((cfg.n_x * cfg.n_x, cfg.K - 1))
        B = np.zeros((cfg.n_x * cfg.n_u, cfg.K - 1))
        C = np.zeros_like(B)
        S = np.zeros((cfg.n_x, cfg.K - 1))
        z = np.zeros_like(S)
        for k in range(cfg.K - 1):
            Ak, Bk, Ck, Sk, zk = self.linearize_interval(
                X[:, k], U[:, k], U[:, k + 1], sigma
            )
            A[:, k] = Ak.reshape(-1, order="F")
            B[:, k] = Bk.reshape(-1, order="F")
            C[:, k] = Ck.reshape(-1, order="F")
            S[:, k] = Sk
            z[:, k] = zk
        return A, B, C, S, z


def initial_guess(cfg: SixDoFConfig, dynamics: SixDoFDynamics) -> tuple[Array, Array, float]:
    """Python-direct-method Hermite cold start, without trajectory warm starts."""
    sigma = float(cfg.sigma_guess)
    s = np.linspace(0.0, 1.0, cfg.K)
    s2, s3 = s * s, s * s * s
    h00 = 2.0 * s3 - 3.0 * s2 + 1.0
    h10 = s3 - 2.0 * s2 + s
    r0 = np.asarray(cfg.r_init, dtype=float)
    v0 = np.asarray(cfg.v_init, dtype=float)
    position = r0[:, None] * h00 + (sigma * v0)[:, None] * h10

    dh00 = 6.0 * s2 - 6.0 * s
    dh10 = 3.0 * s2 - 4.0 * s + 1.0
    velocity = (r0[:, None] * dh00 + (sigma * v0)[:, None] * dh10) / sigma

    hover = float(np.clip(cfg.m_wet * abs(cfg.g_i[0]), cfg.T_min, cfg.T_max))
    mass = cfg.m_wet - cfg.alpha_m * hover * sigma * s
    mass = np.maximum(mass, cfg.m_dry + 1.0e-3)
    attitude = np.asarray(cfg.eta_init, dtype=float)[:, None] * (1.0 - s)
    X = np.vstack((mass, position, velocity, attitude, np.zeros((3, cfg.K))))

    U = np.zeros((3, cfg.K))
    U[0, :] = hover
    return X, U, sigma


class SCvxPlanner:
    """Sequential convexification with virtual control and trust regions."""

    def __init__(self, cfg: SixDoFConfig):
        self.cfg = cfg
        self.dynamics = SixDoFDynamics(cfg)
        self.linearizer = DiscreteLinearizer(self.dynamics)
        self._build_problem()

    def update_scene(self, cfg: SixDoFConfig) -> None:
        """Update scene data while retaining the same parameterized CVXPY graph."""
        scene_fields = {
            "r_init", "v_init", "eta_init", "omega_init", "r_final", "v_final",
            "eta_final", "omega_final", "k_drag", "H_scale", "wind_y",
            "gust_alt_min", "gust_alt_max", "velocity_drag_factor",
        }
        for item in fields(SixDoFConfig):
            if item.name not in scene_fields and not np.array_equal(
                getattr(cfg, item.name), getattr(self.cfg, item.name)
            ):
                raise ValueError(f"Changing {item.name} requires rebuilding the planner")
        self.cfg = cfg
        self.dynamics.cfg = cfg
        self.linearizer.cfg = cfg

    def compile_problem(self) -> float:
        """Compile without a solver call or dynamics integration."""
        start = time.perf_counter()
        cfg = self.cfg
        X, U, sigma = initial_guess(cfg, self.dynamics)
        linearization = (
            np.tile(np.eye(cfg.n_x).reshape(-1, order="F")[:, None], (1, cfg.K - 1)),
            np.zeros((cfg.n_x * cfg.n_u, cfg.K - 1)),
            np.zeros((cfg.n_x * cfg.n_u, cfg.K - 1)),
            np.zeros((cfg.n_x, cfg.K - 1)), np.zeros((cfg.n_x, cfg.K - 1)),
        )
        self._set_parameters(X, U, sigma, linearization, cfg.weight_trust_region)
        self.problem.get_problem_data(solver=cfg.solver.upper(), enforce_dpp=True)
        self.compilation_time_s = time.perf_counter() - start
        return self.compilation_time_s

    def _build_problem(self) -> None:
        cfg = self.cfg
        nx, nu, K = cfg.n_x, cfg.n_u, cfg.K
        self.X = cp.Variable((nx, K))
        self.U = cp.Variable((nu, K))
        self.sigma = cp.Variable(nonneg=True)
        self.nu = cp.Variable((nx, K - 1))
        self.delta_norm = cp.Variable(nonneg=True)
        self.sigma_norm = cp.Variable(nonneg=True)
        self.p_x_init = cp.Parameter(nx)
        self.p_x_terminal = cp.Parameter(nx - 1)

        self.p_A = cp.Parameter((nx * nx, K - 1))
        self.p_B = cp.Parameter((nx * nu, K - 1))
        self.p_C = cp.Parameter((nx * nu, K - 1))
        self.p_S = cp.Parameter((nx, K - 1))
        self.p_z = cp.Parameter((nx, K - 1))
        self.p_X_last = cp.Parameter((nx, K))
        self.p_U_last = cp.Parameter((nu, K))
        self.p_sigma_last = cp.Parameter(nonneg=True)
        self.p_weight_trust_region = cp.Parameter(nonneg=True)
        self.p_tilt_gradient = cp.Parameter((3, K))
        self.p_tilt_offset = cp.Parameter(K)
        min_thrust_count = (K - 1) * cfg.thrust_constraint_samples_per_interval
        self.p_min_thrust_direction = cp.Parameter((nu, min_thrust_count))

        constraints: list[Any] = [
            self.X[:, 0] == self.p_x_init,
            self.X[1:13, -1] == self.p_x_terminal,
            self.X[0, :] >= cfg.m_dry,
            self.X[0, :] <= cfg.m_wet,
            self.X[1, :] >= 0.0,
            cp.norm(self.X[2:4, :], axis=0)
            <= cfg.tan_glide_slope * self.X[1, :],
            # Original geometric tilt: e1' R_BI(eta) e1 >= cos(theta_max).
            # A margin is used so inter-sample integration ripple stays within max_tilt_deg.
            cp.sum(
                cp.multiply(self.p_tilt_gradient, self.X[7:10, :]), axis=0
            ) + self.p_tilt_offset >= np.cos(cfg.max_tilt_convex),
            cp.norm(self.X[10:13, :], axis=0) <= cfg.max_omega,
            cp.norm(self.U, axis=0) <= cfg.T_max,
            self.U[0, :] >= 0.0,
            cp.norm(self.U[1:3, :], axis=0) <= cfg.tan_gimbal * self.U[0, :],
            self.sigma >= cfg.sigma_min,
            self.sigma <= cfg.sigma_max,
        ]
        for k in range(K - 1):
            Ak = cp.reshape(self.p_A[:, k], (nx, nx), order="F")
            Bk = cp.reshape(self.p_B[:, k], (nx, nu), order="F")
            Ck = cp.reshape(self.p_C[:, k], (nx, nu), order="F")
            constraints.append(
                self.X[:, k + 1]
                == Ak @ self.X[:, k]
                + Bk @ self.U[:, k]
                + Ck @ self.U[:, k + 1]
                + self.p_S[:, k] * self.sigma
                + self.p_z[:, k]
                + self.nu[:, k]
            )
            for j in range(cfg.thrust_constraint_samples_per_interval):
                alpha = j / (cfg.thrust_constraint_samples_per_interval - 1)
                sample_index = k * cfg.thrust_constraint_samples_per_interval + j
                thrust_sample = (1.0 - alpha) * self.U[:, k] + alpha * self.U[:, k + 1]
                constraints.append(
                    self.p_min_thrust_direction[:, sample_index] @ thrust_sample
                    >= cfg.T_min
                )

        constraints.extend(
            [
                cp.sum_squares(self.X - self.p_X_last)
                + cp.sum_squares(self.U - self.p_U_last)
                <= self.delta_norm,
                cp.abs(self.sigma - self.p_sigma_last) <= self.sigma_norm,
            ]
        )

        objective = cp.Minimize(
            (cfg.m_wet - self.X[0, -1])
            + cfg.weight_virtual_control * cp.norm(self.nu, "inf")
            + self.p_weight_trust_region * self.delta_norm
            + cfg.weight_trust_time * self.sigma_norm
        )
        self.problem = cp.Problem(objective, constraints)
        if not self.problem.is_dcp():
            raise RuntimeError("The SCvx subproblem is not DCP compliant")
        if not self.problem.is_dpp():
            raise RuntimeError("The SCvx subproblem must support cached DPP compilation")

    def _set_parameters(
        self, X: Array, U: Array, sigma: float,
        linearization: tuple[Array, Array, Array, Array, Array],
        weight_trust_region: float,
    ) -> None:
        A, B, C, S, z = linearization
        self.p_x_init.value = self.cfg.x_init
        self.p_x_terminal.value = self.cfg.x_terminal
        self.p_A.value, self.p_B.value, self.p_C.value = A, B, C
        self.p_S.value, self.p_z.value = S, z
        self.p_X_last.value, self.p_U_last.value = X, U
        self.p_sigma_last.value = sigma
        self.p_weight_trust_region.value = weight_trust_region
        directions = []
        for k in range(self.cfg.K - 1):
            for j in range(self.cfg.thrust_constraint_samples_per_interval):
                alpha = j / (self.cfg.thrust_constraint_samples_per_interval - 1)
                thrust_sample = (1.0 - alpha) * U[:, k] + alpha * U[:, k + 1]
                directions.append(thrust_sample / max(np.linalg.norm(thrust_sample), 1.0e-8))
        self.p_min_thrust_direction.value = np.column_stack(directions)

        # e1' Rz(psi) Ry(theta) Rx(phi) e1 = cos(theta) cos(psi).
        eta = X[7:10, :]
        theta, psi = eta[1], eta[2]
        cosine_tilt = np.cos(theta) * np.cos(psi)
        tilt_gradient = np.zeros_like(eta)
        tilt_gradient[1] = -np.sin(theta) * np.cos(psi)
        tilt_gradient[2] = -np.cos(theta) * np.sin(psi)
        self.p_tilt_gradient.value = tilt_gradient
        self.p_tilt_offset.value = cosine_tilt - np.sum(
            tilt_gradient * eta, axis=0
        )

    def _solve_subproblem(self) -> None:
        solver = self.cfg.solver.upper()
        kwargs: dict[str, Any] = {
            "solver": solver, "verbose": self.cfg.verbose_solver, "warm_start": False,
        }
        if solver == "CLARABEL":
            kwargs.update({"max_iter": 500, "tol_gap_abs": 1e-8, "tol_feas": 1e-8})
        elif solver == "ECOS":
            kwargs.update({"max_iters": 1000, "abstol": 1e-8, "reltol": 1e-8})
        self.problem.solve(**kwargs)
        if self.problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"Convex subproblem returned status {self.problem.status}")

    def _metrics(
        self, X_old: Array, U_old: Array, sigma_old: float,
        X_new: Array, U_new: Array, sigma_new: float, nu: Array,
        delta_norm: float, sigma_norm: float,
    ) -> dict[str, float]:
        step = max(
            float(np.max(np.abs(X_new - X_old))),
            float(np.max(np.abs(U_new - U_old))),
            abs(sigma_new - sigma_old),
        )
        virtual = float(np.max(np.abs(nu)))
        metrics = {
            "step": step,
            "trust_region_state_control": float(delta_norm),
            "trust_region_time": float(sigma_norm),
            "fuel_change_kg": abs(float(X_new[0, -1] - X_old[0, -1])),
            "virtual_control": virtual,
            "state_control_step_squared": float(
                np.sum((X_new - X_old) ** 2) + np.sum((U_new - U_old) ** 2)
            ),
            "time_step": abs(sigma_new - sigma_old),
        }
        return metrics

    def _is_converged(self, metrics: dict[str, float]) -> bool:
        cfg = self.cfg
        return (
            metrics["trust_region_state_control"] < cfg.convergence_tolerance
            and metrics["trust_region_time"] < cfg.convergence_tolerance
            and metrics["virtual_control"] < cfg.convergence_tolerance
            and metrics["state_control_step_squared"] < cfg.convergence_tolerance
            and metrics["time_step"] < cfg.convergence_tolerance
        )

    def solve(
        self,
        warm_start: tuple[Array, Array, float] | None = None,
        compute_rollout: bool = True,
    ) -> SCvxResult:
        cfg = self.cfg
        if warm_start is not None:
            X_ref, U_ref, sigma_ref = warm_start
        else:
            X_ref, U_ref, sigma_ref = initial_guess(cfg, self.dynamics)
        history: list[dict[str, float | int | str | bool]] = []
        total_solver_time = 0.0
        total_start = time.perf_counter()
        local_weight_trust = cfg.weight_trust_region
        converged = False

        for iteration in range(1, cfg.max_iterations + 1):
            iteration_start = time.perf_counter()
            linearization = self.linearizer.linearize_trajectory(X_ref, U_ref, sigma_ref)
            linearization_time = time.perf_counter() - iteration_start
            solve_start = time.perf_counter()
            self._set_parameters(
                X_ref, U_ref, sigma_ref, linearization, local_weight_trust
            )
            self._solve_subproblem()
            solve_time = time.perf_counter() - solve_start
            total_solver_time += solve_time
            X_candidate = np.asarray(self.X.value, dtype=float)
            U_candidate = np.asarray(self.U.value, dtype=float)
            sigma_candidate = float(self.sigma.value)
            nu_candidate = np.asarray(self.nu.value, dtype=float)
            delta_candidate = float(self.delta_norm.value)
            sigma_norm_candidate = float(self.sigma_norm.value)
            metrics = self._metrics(
                X_ref, U_ref, sigma_ref,
                X_candidate, U_candidate, sigma_candidate, nu_candidate,
                delta_candidate, sigma_norm_candidate,
            )
            # No nonlinear trajectory replay is used for iteration or stopping.
            X_ref, U_ref, sigma_ref = X_candidate, U_candidate, sigma_candidate

            record: dict[str, float | int | str | bool] = {
                "iteration": iteration,
                "status": str(self.problem.status),
                "accepted": True,
                "sigma": sigma_candidate,
                "fuel_kg": float(cfg.m_wet - X_candidate[0, -1]),
                "objective": float(self.problem.value),
                "linearization_time_s": linearization_time,
                "solver_time_s": solve_time,
                **metrics,
            }
            history.append(record)
            print(
                f"iter={iteration:02d} accepted=True  "
                f"tf={sigma_candidate:6.3f}s fuel={record['fuel_kg']:.4f}kg "
                f"step={metrics['step']:.2e} dfuel={metrics['fuel_change_kg']:.2e}kg "
                f"nu={metrics['virtual_control']:.2e} "
                f"solve={solve_time:.3f}s"
            )
            if self._is_converged(metrics):
                converged = True
                break

            local_weight_trust *= cfg.trust_weight_growth

        total_time = time.perf_counter() - total_start
        if not converged and cfg.fail_on_nonconvergence:
            last = history[-1] if history else {}
            raise RuntimeError(f"6-DOF SCvx did not converge: {last}")
        # Optional final replay is outside total_time_s. C7 defers this work
        # to summarize_result(), after its own planning timer has stopped.
        rollout = self.dynamics.rollout(U_ref, sigma_ref) if compute_rollout else None
        return SCvxResult(
            X=X_ref,
            U=U_ref,
            sigma=sigma_ref,
            nonlinear_rollout=rollout,
            history=history,
            converged=converged,
            total_time_s=total_time,
            solver_time_s=total_solver_time,
        )


def summarize_result(result: SCvxResult, cfg: SixDoFConfig) -> dict[str, float | int | bool]:
    dynamics = SixDoFDynamics(cfg)
    _, X, control = dynamics.dense_rollout(result.U, result.sigma)
    U = control
    thrust_norm = np.linalg.norm(U, axis=0)
    minimum_foh_thrust = float(np.min(thrust_norm))
    gimbal = np.arctan2(np.linalg.norm(U[1:3], axis=0), U[0])
    drag = np.column_stack([dynamics.drag_force(X[:, k]) for k in range(X.shape[1])])
    glide_residual = np.linalg.norm(X[2:4], axis=0) - cfg.tan_glide_slope * X[1]
    max_tilt_deg = float(np.rad2deg(np.max(dynamics.tilt_angle(X[7:10]))))
    max_rate_deg_s = float(np.rad2deg(np.max(np.linalg.norm(X[10:13], axis=0))))
    max_gimbal_deg = float(np.rad2deg(np.max(gimbal)))
    tolerance = cfg.path_constraint_tolerance
    continuous_constraints_satisfied = bool(
        np.min(X[1]) >= -tolerance
        and np.min(X[0]) >= cfg.m_dry - tolerance
        and np.max(glide_residual) <= tolerance
        and max_tilt_deg <= cfg.max_tilt_deg + tolerance
        and max_rate_deg_s <= cfg.max_omega_deg + tolerance
        and minimum_foh_thrust >= cfg.T_min - tolerance
        and np.max(thrust_norm) <= cfg.T_max + tolerance
        and max_gimbal_deg <= cfg.max_gimbal_deg + tolerance
    )
    return {
        "converged": result.converged,
        "continuous_constraints_satisfied": continuous_constraints_satisfied,
        "iterations": len(result.history),
        "flight_time_s": result.sigma,
        "fuel_used_kg": float(X[0, 0] - X[0, -1]),
        "terminal_position_m": float(np.linalg.norm(X[1:4, -1])),
        "terminal_velocity_mps": float(np.linalg.norm(X[4:7, -1])),
        "terminal_attitude_deg": float(np.rad2deg(np.linalg.norm(X[7:10, -1]))),
        "terminal_rate_deg_s": float(np.rad2deg(np.linalg.norm(X[10:13, -1]))),
        "minimum_altitude_m": float(np.min(X[1])),
        "maximum_glide_slope_residual_m": float(np.max(glide_residual)),
        "maximum_tilt_deg": max_tilt_deg,
        "maximum_body_rate_deg_s": max_rate_deg_s,
        "min_thrust_N": minimum_foh_thrust,
        "max_thrust_N": float(np.max(thrust_norm)),
        "max_gimbal_deg": max_gimbal_deg,
        "max_drag_N": float(np.max(np.linalg.norm(drag, axis=0))),
        "wall_time_s": result.total_time_s,
        "solver_time_s": result.solver_time_s,
    }
