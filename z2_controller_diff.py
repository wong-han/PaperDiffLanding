from __future__ import annotations

import math
import torch
import torch.nn as nn
from z1_planner_diff_gem import ReducedMoreConfig

torch.set_default_dtype(torch.float64)


def _scalar_tensor(value, *, like: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(value, dtype=like.dtype, device=like.device)


def safe_norm(value: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    eps_t = torch.as_tensor(eps, dtype=value.dtype, device=value.device)
    return torch.sqrt(torch.sum(value * value) + eps_t)


def cubic_interp_columns(values: torch.Tensor, tau: torch.Tensor | float) -> torch.Tensor:
    """在归一化时间网格 [0, 1] 上的列向量三次 Hermite 样条插值。"""
    if values.ndim != 2:
        raise ValueError("values must have shape (dim, K)")

    k_count = values.shape[1]
    if k_count < 2:
        raise ValueError("values must contain at least two grid points")

    tau_t = torch.as_tensor(tau, dtype=values.dtype, device=values.device)
    tau_t = torch.clamp(tau_t, 0.0, 1.0)
    scaled = tau_t * (k_count - 1)
    left = torch.floor(scaled).to(torch.long).clamp(0, k_count - 2)
    s = scaled - left.to(values.dtype)

    y0 = values[:, left]
    y1 = values[:, left + 1]

    tangents = torch.zeros_like(values)
    tangents[:, 1:-1] = 0.5 * (values[:, 2:] - values[:, :-2])
    tangents[:, 0] = values[:, 1] - values[:, 0]
    tangents[:, -1] = values[:, -1] - values[:, -2]

    m0 = tangents[:, left]
    m1 = tangents[:, left + 1]

    s2 = s * s
    s3 = s2 * s

    h00 = 2.0 * s3 - 3.0 * s2 + 1.0
    h10 = s3 - 2.0 * s2 + s
    h01 = -2.0 * s3 + 3.0 * s2
    h11 = s3 - s2

    return h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1


def linear_interp_columns(values: torch.Tensor, tau: torch.Tensor | float) -> torch.Tensor:
    """在归一化均匀网格上进行分段线性（FOH）插值。"""
    if values.ndim != 2:
        raise ValueError("values must have shape (dim, K)")

    k_count = values.shape[1]
    if k_count < 2:
        raise ValueError("values must contain at least two grid points")

    tau_t = torch.as_tensor(tau, dtype=values.dtype, device=values.device)
    tau_t = torch.clamp(tau_t, 0.0, 1.0)
    scaled = tau_t * (k_count - 1)
    left = torch.floor(scaled).to(torch.long).clamp(0, k_count - 2)
    fraction = scaled - left.to(values.dtype)
    return (1.0 - fraction) * values[:, left] + fraction * values[:, left + 1]


def wrapped_linear_interp_columns(
    angles: torch.Tensor, tau: torch.Tensor | float
) -> torch.Tensor:
    """沿每个角度坐标的最短圆弧进行分段线性插值。"""
    if angles.ndim != 2:
        raise ValueError("angles must have shape (dim, K)")

    k_count = angles.shape[1]
    if k_count < 2:
        raise ValueError("angles must contain at least two grid points")

    tau_t = torch.as_tensor(tau, dtype=angles.dtype, device=angles.device)
    tau_t = torch.clamp(tau_t, 0.0, 1.0)
    scaled = tau_t * (k_count - 1)
    left = torch.floor(scaled).to(torch.long).clamp(0, k_count - 2)
    fraction = scaled - left.to(angles.dtype)
    angle_0 = angles[:, left]
    angle_1 = angles[:, left + 1]
    difference = torch.atan2(
        torch.sin(angle_1 - angle_0),
        torch.cos(angle_1 - angle_0),
    )
    return angle_0 + fraction * difference


def finite_difference_uniform(values: torch.Tensor, total_time: torch.Tensor) -> torch.Tensor:
    """针对均匀采样参考轨迹的中心差分求导（对齐 numpy.gradient）。"""
    if values.ndim != 2:
        raise ValueError("values must have shape (dim, K)")

    k_count = values.shape[1]
    if k_count < 2:
        return torch.zeros_like(values)

    total_time = total_time.reshape(())
    dt = total_time / (k_count - 1)
    if k_count == 2:
        diff = (values[:, 1] - values[:, 0]) / dt
        return torch.stack((diff, diff), dim=1)

    first = ((values[:, 1] - values[:, 0]) / dt).unsqueeze(1)
    middle = (values[:, 2:] - values[:, :-2]) / (2.0 * dt)
    last = ((values[:, -1] - values[:, -2]) / dt).unsqueeze(1)
    return torch.cat((first, middle, last), dim=1)


class DiffTrackingController(nn.Module):
    """仅通过三轴推力矢量控制位置、俯仰和偏航的可微控制器。"""

    def __init__(
        self,
        X_ref: torch.Tensor,
        U_ref: torch.Tensor,
        total_time: torch.Tensor,
        rocket,
        cfg: ReducedMoreConfig | None = None,
        drag_estimator=None,
    ) -> None:
        super().__init__()
        self.rocket = rocket
        self.cfg = cfg if cfg is not None else ReducedMoreConfig()
        self.drag_estimator = drag_estimator
        self.last_attitude_force_inertial = torch.zeros(
            3, dtype=X_ref.dtype, device=X_ref.device
        )

        self.X_ref = X_ref
        self.U_ref = U_ref
        self.total_time = total_time.reshape(())
        # Reduced-order references store [m, r, v] and encode the desired
        # pitch/yaw in U=[T, theta, psi].  Full-order SCvx references instead
        # provide [m, r, v, eta, omega] and physical body-frame thrust.  Keep
        # both representations behind the same tracking-controller interface.
        self.full_order_reference = X_ref.shape[0] >= 13

        self.acc_ref = finite_difference_uniform(X_ref[4:7, :], self.total_time)
        self.U_dot_ref = finite_difference_uniform(U_ref, self.total_time)
        # Only a full-order reference provides physical body rates.  Its dense
        # nonlinear-rollout grid makes this finite-difference feed-forward term
        # well resolved.  Reduced-order methods retain their original feedback-
        # only attitude controller.
        self.omega_dot_ref = (
            finite_difference_uniform(X_ref[10:13, :], self.total_time)
            if self.full_order_reference else None
        )

        device = X_ref.device
        dtype = X_ref.dtype
        k_pts = X_ref.shape[1]

        # 增益网格
        self.kp_pos_grid = torch.tensor([4.0, 2.0, 2.0], dtype=dtype, device=device).unsqueeze(1).repeat(1, k_pts)
        self.kd_pos_grid = torch.tensor([2.8, 2.0, 2.0], dtype=dtype, device=device).unsqueeze(1).repeat(1, k_pts)
        # These are angular-acceleration gains. Multiplication by inertia below
        # makes the controller scale correctly when the vehicle inertia changes.
        self.kp_att_grid = torch.tensor([250.0], dtype=dtype, device=device).unsqueeze(1).repeat(1, k_pts)
        self.kd_att_grid = torch.tensor([35.0], dtype=dtype, device=device).unsqueeze(1).repeat(1, k_pts)

    def reference_state(self, tau: torch.Tensor | float) -> torch.Tensor:
        if self.full_order_reference:
            # Full-order SCvx states must not use the reduced-order cubic
            # interpolant: cubic Euler-angle interpolation can introduce
            # artificial tilt and rate excursions between feasible nodes.
            mass_position_velocity = linear_interp_columns(self.X_ref[0:7], tau)
            attitude = wrapped_linear_interp_columns(self.X_ref[7:10], tau)
            body_rate = linear_interp_columns(self.X_ref[10:13], tau)
            return torch.cat((mass_position_velocity, attitude, body_rate))
        return cubic_interp_columns(self.X_ref, tau)

    def reference_control(self, tau: torch.Tensor | float) -> torch.Tensor:
        if self.full_order_reference:
            # The full-order SCvx transcription uses first-order hold for the
            # physical body-frame thrust; reproduce that reference exactly.
            return linear_interp_columns(self.U_ref, tau)
        return cubic_interp_columns(self.U_ref, tau)

    def reference_acceleration(self, tau: torch.Tensor | float) -> torch.Tensor:
        return cubic_interp_columns(self.acc_ref, tau)

    def reference_control_rate(self, tau: torch.Tensor | float) -> torch.Tensor:
        return cubic_interp_columns(self.U_dot_ref, tau)

    def reference_angular_acceleration(
        self, tau: torch.Tensor | float
    ) -> torch.Tensor:
        if not self.full_order_reference or self.omega_dot_ref is None:
            return torch.zeros(
                3, dtype=self.X_ref.dtype, device=self.X_ref.device
            )
        return linear_interp_columns(self.omega_dot_ref, tau)

    def desired_attitude_and_rate(self, tau: torch.Tensor | float) -> tuple[torch.Tensor, torch.Tensor]:
        if self.full_order_reference:
            X_d = self.reference_state(tau)
            return X_d[7:10], X_d[10:13]

        U_d = self.reference_control(tau)
        U_dot_d = self.reference_control_rate(tau)

        zero = torch.zeros((), dtype=U_d.dtype, device=U_d.device)
        eta_d = torch.stack((zero, U_d[1], U_d[2]))
        eta_dot_d = torch.stack((zero, U_dot_d[1], U_dot_d[2]))

        phi_d, theta_d = eta_d[0], eta_d[1]
        cphi_d = torch.cos(phi_d)
        sphi_d = torch.sin(phi_d)
        ctheta_d = torch.cos(theta_d)
        stheta_d = torch.sin(theta_d)

        W_inv = torch.stack(
            (
                torch.stack((torch.ones_like(phi_d), zero, -stheta_d)),
                torch.stack((zero, cphi_d, sphi_d * ctheta_d)),
                torch.stack((zero, -sphi_d, cphi_d * ctheta_d)),
            )
        )
        omega_d_kinematic = W_inv @ eta_dot_d
        # The body-x rate is not actuated.  Keep its reference at zero and use
        # only the feasible q/r components for pitch/yaw feedback.
        omega_d = torch.cat((torch.zeros_like(omega_d_kinematic[0:1]), omega_d_kinematic[1:3]))
        return eta_d, omega_d

    def forward(self, state: torch.Tensor, tau: torch.Tensor | float) -> torch.Tensor:
        return self.get_control(state, tau)

    def get_control(self, state: torch.Tensor, tau: torch.Tensor | float) -> torch.Tensor:
        kp_pos_curr = cubic_interp_columns(self.kp_pos_grid, tau).squeeze(-1)
        kd_pos_curr = cubic_interp_columns(self.kd_pos_grid, tau).squeeze(-1)
        kp_att_curr = cubic_interp_columns(self.kp_att_grid, tau).squeeze(-1)
        kd_att_curr = cubic_interp_columns(self.kd_att_grid, tau).squeeze(-1)

        m = state[0]
        pos = state[1:4]
        vel = state[4:7]
        eta = state[7:10]
        omega = state[10:13]

        X_d = self.reference_state(tau)
        pos_d = X_d[1:4]
        vel_d = X_d[4:7]
        eta_d, omega_d = self.desired_attitude_and_rate(tau)

        # Use the planner's force as feed-forward. Differentiating an interpolated
        # velocity amplifies node-scale errors and made the controller track a
        # force inconsistent with the plan that generated X_ref.
        U_d = self.reference_control(tau)
        if self.full_order_reference:
            # Full-order SCvx supplies physical body-frame thrust.  Rotate it
            # with the planned attitude so its feed-forward direction is kept.
            F_i_ff = self.rocket.rotation_matrix(eta_d) @ U_d
        else:
            thrust_dir_d = torch.stack(
                (
                    torch.cos(U_d[2]) * torch.cos(U_d[1]),
                    torch.sin(U_d[2]) * torch.cos(U_d[1]),
                    -torch.sin(U_d[1]),
                )
            )
            F_i_ff = U_d[0] * thrust_dir_d
        F_i_d = F_i_ff + m * (
            kp_pos_curr * (pos_d - pos) + kd_pos_curr * (vel_d - vel)
        )

        # 气动阻力前馈补偿 (可选)
        if self.drag_estimator is not None:
            if isinstance(self.drag_estimator, torch.Tensor):
                F_drag_ff = cubic_interp_columns(self.drag_estimator, tau).squeeze(-1)
            elif callable(self.drag_estimator):
                F_drag_ff = self.drag_estimator(state, tau)
            else:
                F_drag_ff = self.drag_estimator
            if F_drag_ff is not None:
                F_i_d = F_i_d - torch.as_tensor(
                    F_drag_ff, dtype=F_i_d.dtype, device=F_i_d.device
                )

        eps = _scalar_tensor(1e-9, like=state)
        norm_F = safe_norm(F_i_d)
        u_dir = F_i_d / torch.clamp(norm_F, min=1e-3)
        theta_cmd = torch.asin(torch.clamp(-u_dir[2], -1.0 + 1e-9, 1.0 - 1e-9))
        psi_cmd = torch.atan2(u_dir[1], u_dir[0])

        max_tilt = _scalar_tensor(self.cfg.max_tilt, like=state)
        angle_pair = torch.stack((theta_cmd, psi_cmd))
        pair_norm = safe_norm(angle_pair)
        angle_pair = angle_pair * torch.clamp(max_tilt / (pair_norm + eps), max=1.0)
        theta_cmd, psi_cmd = angle_pair[0], angle_pair[1]
        eta_cmd_candidate = (
            eta_d if self.full_order_reference
            else torch.stack((eta_d[0], theta_cmd, psi_cmd))
        )
        eta_cmd = torch.where(norm_F > 1e-3, eta_cmd_candidate, eta_d)

        # The engine offset is parallel to the body x axis, so lateral thrust
        # can produce pitch/yaw moments only.  Roll and body rate p are left
        # uncontrolled; do not let their errors compete for unavailable torque.
        angle_error_yz = torch.atan2(
            torch.sin(eta_cmd[1:3] - eta[1:3]),
            torch.cos(eta_cmd[1:3] - eta[1:3]),
        )
        omega_dot_d = self.reference_angular_acceleration(tau)
        angular_acc_cmd_yz = (
            omega_dot_d[1:3]
            + kp_att_curr * angle_error_yz
            + kd_att_curr * (omega_d[1:3] - omega[1:3])
        )
        angular_acc_cmd = torch.cat((torch.zeros_like(omega[0:1]), angular_acc_cmd_yz))
        J = self.rocket.J_like(state)
        tau_des = J @ angular_acc_cmd + torch.linalg.cross(omega, J @ omega)

        # Express the requested inertial force in the current body frame first;
        # the TVC correction below then changes only what is required to realize
        # the attitude moment. This avoids discarding lateral position feedback
        # while the body is still rotating toward eta_cmd.
        R_bi = self.rocket.rotation_matrix(eta)
        F_b_unconstrained = R_bi.T @ F_i_d
        fx = torch.clamp(F_b_unconstrained[0], min=self.rocket.T_min, max=self.rocket.T_max)
        F_b_base = torch.cat((fx.reshape(1), F_b_unconstrained[1:3]))

        # Translation-only allocation under the same actuator limits.  The
        # difference to the final allocation is the closed-loop attitude-force
        # label used by V9.
        tan_delta_max = _scalar_tensor(math.tan(math.radians(self.rocket.max_gimbal_deg)), like=state)
        base_lat = safe_norm(F_b_base[1:3])
        base_lat_scale = torch.clamp(F_b_base[0] * tan_delta_max / (base_lat + eps), max=1.0)
        F_b_translation = torch.cat((F_b_base[0:1], F_b_base[1:3] * base_lat_scale))
        base_thrust = safe_norm(F_b_translation)
        base_thrust_scale = torch.clamp(
            _scalar_tensor(self.rocket.T_max, like=state) / (base_thrust + eps), max=1.0
        )
        F_b_translation = F_b_translation * base_thrust_scale

        L = _scalar_tensor(abs(self.rocket.r_T_B[0]), like=state)
        tau_base = torch.linalg.cross(self.rocket.r_T_B_like(state), F_b_base)
        tau_delta = tau_des - tau_base

        delta_fy = -tau_delta[2] / L
        delta_fz = tau_delta[1] / L
        F_b = torch.stack((F_b_base[0], F_b_base[1] + delta_fy, F_b_base[2] + delta_fz))

        f_lat = safe_norm(F_b[1:3])
        lat_limit = F_b[0] * tan_delta_max
        lat_scale = torch.clamp(lat_limit / (f_lat + eps), max=1.0)
        F_b = torch.cat((F_b[0:1], F_b[1:3] * lat_scale))

        thrust_mag = safe_norm(F_b)
        thrust_scale = torch.clamp(_scalar_tensor(self.rocket.T_max, like=state) / (thrust_mag + eps), max=1.0)
        F_b = F_b * thrust_scale
        self.last_attitude_force_inertial = R_bi @ (F_b - F_b_translation)

        # No independent moment actuator is available.  The returned control is
        # exactly [F_Bx, F_By, F_Bz]; pitch/yaw moments arise only from r_TB x F_B.
        return F_b
