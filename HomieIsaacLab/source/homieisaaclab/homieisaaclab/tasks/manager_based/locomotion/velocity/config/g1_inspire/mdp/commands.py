"""Custom command terms for HOMIE locomotion parity behavior."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass


def _ensure_mode_buffers(env, num_envs: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not hasattr(env, "_homie_mode_vel_count"):
        env._homie_mode_vel_count = torch.zeros(num_envs, dtype=torch.float32, device=device)
    if not hasattr(env, "_homie_mode_height_count"):
        env._homie_mode_height_count = torch.zeros(num_envs, dtype=torch.float32, device=device)
    if not hasattr(env, "_homie_mode_total_count"):
        env._homie_mode_total_count = torch.zeros(num_envs, dtype=torch.float32, device=device)
    if not hasattr(env, "_homie_mode_last_step"):
        env._homie_mode_last_step = -1
    return env._homie_mode_vel_count, env._homie_mode_height_count, env._homie_mode_total_count


def _update_mode_counters(
    env,
    num_envs: int,
    device: torch.device,
    vel_cmd: torch.Tensor,
    height_cmd: torch.Tensor,
    base_height_target: float = 0.74,
) -> tuple[torch.Tensor, torch.Tensor]:
    mode_vel_count, mode_height_count, mode_total_count = _ensure_mode_buffers(env, num_envs=num_envs, device=device)
    step_id = int(getattr(env, "common_step_counter", 0))
    if getattr(env, "_homie_mode_last_step", -1) == step_id:
        denom = torch.clamp(mode_total_count, min=1.0)
        return mode_vel_count / denom, mode_height_count / denom

    vel_active = (torch.norm(vel_cmd[:, :3], dim=1) > 0.1).float()
    # Height mode should indicate explicit height command (delta != 0), not simply "stand height".
    height_active = (torch.abs(height_cmd[:, 0] - float(base_height_target)) > 1.0e-4).float()
    mode_vel_count += vel_active
    mode_height_count += height_active
    mode_total_count += 1.0
    env._homie_mode_last_step = step_id

    denom = torch.clamp(mode_total_count, min=1.0)
    return mode_vel_count / denom, mode_height_count / denom


def _ensure_shared_gate_buffers(
    env, num_envs: int, device: torch.device, gate_key: str, gate_step_key: str
) -> tuple[torch.Tensor, torch.Tensor]:
    if not hasattr(env, gate_key):
        setattr(env, gate_key, torch.zeros(num_envs, dtype=torch.float32, device=device))
    if not hasattr(env, gate_step_key):
        setattr(env, gate_step_key, torch.full((num_envs,), -1, dtype=torch.long, device=device))
    return getattr(env, gate_key), getattr(env, gate_step_key)


def _shared_gate_for_step(
    env,
    env_ids: Sequence[int],
    num_envs: int,
    device: torch.device,
    gate_key: str,
    gate_step_key: str,
) -> torch.Tensor:
    """Return shared gate samples for env_ids, with at most one sample per env per env-step.

    This keeps velocity and height command gating consistent regardless of command-term call order.
    """
    env_ids_t = torch.as_tensor(env_ids, device=device, dtype=torch.long)
    gate, gate_step = _ensure_shared_gate_buffers(env, num_envs, device, gate_key, gate_step_key)
    step_id = int(getattr(env, "common_step_counter", 0))
    stale = gate_step[env_ids_t] != step_id
    if torch.any(stale):
        stale_ids = env_ids_t[stale]
        gate[stale_ids] = torch.rand(len(stale_ids), device=device)
        gate_step[stale_ids] = step_id
    return gate[env_ids_t]


class HomieVelocityCommand(CommandTerm):
    """Sample velocity commands with HomieRL-style velocity-vs-height gating."""

    cfg: "HomieVelocityCommandCfg"

    def __init__(self, cfg: "HomieVelocityCommandCfg", env):
        super().__init__(cfg, env)
        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.robot: Articulation = env.scene[self.cfg.asset_name]
        self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["mode_vel_count"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["mode_height_count"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["mode_total_count"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    def _update_metrics(self):
        max_command_step = self.cfg.resampling_time_range[1] / self._env.step_dt
        self.metrics["error_vel_xy"] += (
            torch.norm(self.vel_command_b[:, :2] - self.robot.data.root_lin_vel_b[:, :2], dim=-1) / max_command_step
        )
        self.metrics["error_vel_yaw"] += (
            torch.abs(self.vel_command_b[:, 2] - self.robot.data.root_ang_vel_b[:, 2]) / max_command_step
        )

    def _resample_command(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        set_x = self._sample_and_store_shared_gate(env_ids)
        is_vel = (set_x > self.cfg.velocity_active_threshold).float()

        x_samples = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.ranges.lin_vel_x)
        y_samples = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.ranges.lin_vel_y)
        yaw_samples = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.ranges.ang_vel_z)

        self.vel_command_b[env_ids, 0] = x_samples * is_vel
        self.vel_command_b[env_ids, 1] = y_samples * is_vel
        self.vel_command_b[env_ids, 2] = yaw_samples * is_vel

    def _update_command(self):
        # Updated by shared command-mode counter update (see HomieHeightCommand).
        vel_cmd = self.vel_command_b
        if hasattr(self._env.command_manager, "get_command"):
            try:
                height_cmd = self._env.command_manager.get_command("base_height")
            except Exception:
                height_cmd = torch.zeros(self.num_envs, 1, device=self.device)
        else:
            height_cmd = torch.zeros(self.num_envs, 1, device=self.device)
        vel_ratio, height_ratio = _update_mode_counters(
            self._env,
            num_envs=self.num_envs,
            device=self.device,
            vel_cmd=vel_cmd,
            height_cmd=height_cmd,
            base_height_target=0.74,
        )
        mode_vel_count, mode_height_count, mode_total_count = _ensure_mode_buffers(
            self._env, num_envs=self.num_envs, device=self.device
        )
        self.metrics["mode_vel_count"] = mode_vel_count.clone()
        self.metrics["mode_height_count"] = mode_height_count.clone()
        self.metrics["mode_total_count"] = mode_total_count.clone()
        self.metrics["mode_vel_ratio"] = vel_ratio
        self.metrics["mode_height_ratio"] = height_ratio

    def _sample_and_store_shared_gate(self, env_ids: Sequence[int]) -> torch.Tensor:
        return _shared_gate_for_step(
            self._env,
            env_ids=env_ids,
            num_envs=self.num_envs,
            device=self.device,
            gate_key=self.cfg.shared_gate_key,
            gate_step_key=self.cfg.shared_gate_epoch_key,
        )


@configclass
class HomieVelocityCommandCfg(CommandTermCfg):
    """Configuration for :class:`HomieVelocityCommand`."""

    class_type: type = HomieVelocityCommand
    asset_name: str = "robot"
    resampling_time_range: tuple[float, float] = (4.0, 4.0)
    velocity_active_threshold: float = 0.5
    shared_gate_key: str = "_homie_command_gate_x"
    shared_gate_epoch_key: str = "_homie_command_gate_x_epoch"

    @configclass
    class Ranges:
        lin_vel_x: tuple[float, float] = MISSING
        lin_vel_y: tuple[float, float] = MISSING
        ang_vel_z: tuple[float, float] = MISSING

    ranges: Ranges = MISSING


class HomieHeightCommand(CommandTerm):
    """Sample base-height commands with HomieRL-style velocity-vs-height gating."""

    cfg: "HomieHeightCommandCfg"

    def __init__(self, cfg: "HomieHeightCommandCfg", env):
        super().__init__(cfg, env)
        self.command_b = torch.zeros(self.num_envs, 1, device=self.device)
        self.robot: Articulation = env.scene[self.cfg.asset_name]
        self.metrics["height_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["mode_vel_count"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["mode_height_count"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["mode_total_count"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.command_b

    def _update_metrics(self):
        height = self.robot.data.root_pos_w[:, 2]
        self.metrics["height_error"] += torch.abs(self.command_b[:, 0] - height)

    def _resample_command(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        set_x = self._fetch_or_sample_shared_gate(env_ids)
        is_height = (set_x < self.cfg.height_active_threshold).float().unsqueeze(-1)
        delta = torch.empty(len(env_ids), 1, device=self.device).uniform_(*self.cfg.ranges.height_delta)
        self.command_b[env_ids] = self.cfg.base_height_target + delta * is_height

    def _update_command(self):
        if hasattr(self._env.command_manager, "get_command"):
            try:
                vel_cmd = self._env.command_manager.get_command("base_velocity")
            except Exception:
                vel_cmd = torch.zeros(self.num_envs, 3, device=self.device)
        else:
            vel_cmd = torch.zeros(self.num_envs, 3, device=self.device)
        vel_ratio, height_ratio = _update_mode_counters(
            self._env,
            num_envs=self.num_envs,
            device=self.device,
            vel_cmd=vel_cmd,
            height_cmd=self.command_b,
            base_height_target=float(self.cfg.base_height_target),
        )
        mode_vel_count, mode_height_count, mode_total_count = _ensure_mode_buffers(
            self._env, num_envs=self.num_envs, device=self.device
        )
        self.metrics["mode_vel_count"] = mode_vel_count.clone()
        self.metrics["mode_height_count"] = mode_height_count.clone()
        self.metrics["mode_total_count"] = mode_total_count.clone()
        self.metrics["mode_vel_ratio"] = vel_ratio
        self.metrics["mode_height_ratio"] = height_ratio

    def _fetch_or_sample_shared_gate(self, env_ids: Sequence[int]) -> torch.Tensor:
        return _shared_gate_for_step(
            self._env,
            env_ids=env_ids,
            num_envs=self.num_envs,
            device=self.device,
            gate_key=self.cfg.shared_gate_key,
            gate_step_key=self.cfg.shared_gate_epoch_key,
        )


@configclass
class HomieHeightCommandCfg(CommandTermCfg):
    """Configuration for :class:`HomieHeightCommand`."""

    class_type: type = HomieHeightCommand
    asset_name: str = "robot"
    resampling_time_range: tuple[float, float] = (4.0, 4.0)
    base_height_target: float = 0.74
    height_active_threshold: float = 1.0 / 3.0
    shared_gate_key: str = "_homie_command_gate_x"
    shared_gate_epoch_key: str = "_homie_command_gate_x_epoch"

    @configclass
    class Ranges:
        height_delta: tuple[float, float] = MISSING

    ranges: Ranges = MISSING
