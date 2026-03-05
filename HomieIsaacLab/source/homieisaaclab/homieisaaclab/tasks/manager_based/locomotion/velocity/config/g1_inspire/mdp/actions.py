"""Custom action term for HOMIE-style lower-body control."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING, field

import torch

from isaaclab.assets import Articulation
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.managers.manager_term_cfg import ActionTermCfg
from isaaclab.utils import configclass
from homieisaaclab.robots.g1_inspire import FEET_DAMPING, FEET_STIFFNESS, LEG_DAMPING, LEG_STIFFNESS


class HomieLegJointPositionAction(ActionTerm):
    """Apply HOMIE mixed control: lower-body torque PD + upper-body position targets."""

    cfg: "HomieLegJointActionCfg"

    def __init__(self, cfg: "HomieLegJointActionCfg", env) -> None:
        super().__init__(cfg, env)
        self._asset: Articulation = self._env.scene[self.cfg.asset_name]

        self._leg_joint_ids, self._leg_joint_names = self._asset.find_joints(self.cfg.joint_names, preserve_order=True)
        self._upper_joint_ids, self._upper_joint_names = self._asset.find_joints(
            self.cfg.upper_joint_names, preserve_order=True
        )
        self._fixed_joint_ids = torch.empty(0, dtype=torch.long, device=self.device)
        self._fixed_joint_names: list[str] = []
        if self.cfg.fixed_joint_names:
            self._fixed_joint_ids, self._fixed_joint_names = self._asset.find_joints(
                self.cfg.fixed_joint_names, preserve_order=True
            )
        self._num_joints = len(self._leg_joint_ids)
        self._num_upper_joints = len(self._upper_joint_ids)
        self._num_fixed_joints = len(self._fixed_joint_ids)
        if self._num_joints != 12:
            raise RuntimeError(f"HOMIE action term expects 12 leg joints, got {self._num_joints}.")

        self._raw_actions = torch.zeros(self.num_envs, self._num_joints, device=self.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._lower_effort_cmd = torch.zeros_like(self._raw_actions)
        self._lower_pos_target = torch.zeros_like(self._raw_actions)
        self._lower_tau_pd = torch.zeros_like(self._raw_actions)
        self._lower_tau_preclip = torch.zeros_like(self._raw_actions)
        self._lower_tau_limit = torch.zeros_like(self._raw_actions)

        self._scale = float(self.cfg.scale)
        self._offset = torch.zeros_like(self._raw_actions)
        if self.cfg.use_default_offset:
            self._offset = self._asset.data.default_joint_pos[:, self._leg_joint_ids].clone()

        self._upper_default = self._asset.data.default_joint_pos[:, self._upper_joint_ids].clone()
        self._target_upper = self._upper_default.clone()
        self._upper_goal = self._upper_default.clone()
        self._upper_delta = torch.zeros_like(self._target_upper)
        self._upper_interval_steps = max(1, int(round(self.cfg.upper_interval_s / self._env.step_dt)))
        self._upper_step_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._fixed_default = torch.zeros(self.num_envs, 0, device=self.device)
        if self._num_fixed_joints > 0:
            self._fixed_default = self._asset.data.default_joint_pos[:, self._fixed_joint_ids].clone()

        self._curriculum_ratio = float(self.cfg.init_upper_ratio)
        self._global_step_counter = 0

        lower_stiffness_map = {**LEG_STIFFNESS, **FEET_STIFFNESS}
        lower_damping_map = {**LEG_DAMPING, **FEET_DAMPING}
        self._lower_kp = torch.tensor(
            [float(lower_stiffness_map[name]) for name in self._leg_joint_names],
            device=self.device,
            dtype=self._raw_actions.dtype,
        ).unsqueeze(0).repeat(self.num_envs, 1)
        self._lower_kd = torch.tensor(
            [float(lower_damping_map[name]) for name in self._leg_joint_names],
            device=self.device,
            dtype=self._raw_actions.dtype,
        ).unsqueeze(0).repeat(self.num_envs, 1)

        # Matches Gym semantics: additive lower-body torque offset sampled on reset.
        self._actuation_offset = torch.zeros_like(self._raw_actions)
        if self.cfg.randomize_actuation_offset:
            self._resample_actuation_offset(torch.arange(self.num_envs, device=self.device))
        # Matches Gym semantics: additive lower-body torque injection sampled every control step.
        self._joint_injection = torch.zeros_like(self._raw_actions)

        self._delay_depth = max(0, int(self.cfg.delay_max_steps))
        self._delay_buffer = torch.zeros(self._delay_depth + 1, self.num_envs, self._num_joints, device=self.device)

    @property
    def action_dim(self) -> int:
        return self._num_joints

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    @property
    def upper_joint_names(self) -> list[str]:
        return list(self._upper_joint_names)

    @property
    def leg_joint_names(self) -> list[str]:
        return list(self._leg_joint_names)

    @property
    def fixed_joint_names(self) -> list[str]:
        return list(self._fixed_joint_names)

    @property
    def curriculum_ratio(self) -> float:
        return float(self._curriculum_ratio)

    @property
    def control_mode(self) -> str:
        return "mixed_lower_torque_upper_position"

    @property
    def lower_effort_cmd(self) -> torch.Tensor:
        return self._lower_effort_cmd

    @property
    def lower_pos_target(self) -> torch.Tensor:
        return self._lower_pos_target

    @property
    def lower_tau_pd(self) -> torch.Tensor:
        return self._lower_tau_pd

    @property
    def lower_tau_preclip(self) -> torch.Tensor:
        return self._lower_tau_preclip

    @property
    def lower_tau_limit(self) -> torch.Tensor:
        return self._lower_tau_limit

    def set_curriculum_ratio(self, ratio: float) -> None:
        self._curriculum_ratio = float(torch.clamp(torch.tensor(ratio), min=0.0, max=1.0).item())

    def update_curriculum_by_step(self, step: int) -> float:
        if self.cfg.curriculum_steps <= 0:
            return self.curriculum_ratio
        ratio = max(self.cfg.init_upper_ratio, min(1.0, step / float(self.cfg.curriculum_steps)))
        self.set_curriculum_ratio(ratio)
        return self.curriculum_ratio

    def process_actions(self, actions: torch.Tensor):
        self._global_step_counter += 1
        self._raw_actions[:] = actions

        cmd = actions
        if self.cfg.delay and self._delay_depth > 0:
            self._delay_buffer = torch.roll(self._delay_buffer, shifts=1, dims=0)
            self._delay_buffer[0] = actions
            delay_steps = torch.randint(0, self._delay_depth + 1, (self.num_envs,), device=self.device)
            gather_idx = delay_steps.view(1, self.num_envs, 1).expand(1, self.num_envs, self._num_joints)
            cmd = torch.gather(self._delay_buffer, 0, gather_idx).squeeze(0)

        processed = cmd * self._scale + self._offset

        leg_limits = self._asset.data.soft_joint_pos_limits[:, self._leg_joint_ids]
        processed = torch.maximum(processed, leg_limits[..., 0])
        processed = torch.minimum(processed, leg_limits[..., 1])
        self._processed_actions[:] = processed

        if self.cfg.randomize_joint_injection:
            effort_limits = self._asset.data.joint_effort_limits[:, self._leg_joint_ids]
            self._joint_injection[:] = (
                self._sample_uniform(
                    self.cfg.joint_injection_range[0],
                    self.cfg.joint_injection_range[1],
                    processed.shape,
                )
                * effort_limits
            )
        else:
            self._joint_injection[:] = 0.0

        if self._num_upper_joints > 0:
            self._upper_step_counter += 1
            resample_envs = torch.nonzero(self._upper_step_counter >= self._upper_interval_steps, as_tuple=False).view(-1)
            if len(resample_envs) > 0:
                self._upper_step_counter[resample_envs] = 0
                self._resample_upper_targets(resample_envs)
            self._target_upper += self._upper_delta

    def apply_actions(self):
        lower_joint_pos = self._asset.data.joint_pos[:, self._leg_joint_ids]
        lower_joint_vel = self._asset.data.joint_vel[:, self._leg_joint_ids]
        lower_effort_limits = self._asset.data.joint_effort_limits[:, self._leg_joint_ids]

        # Gym-style lower-body PD torque:
        # tau = Kp * (q_des - q) - Kd * qd + actuation_offset + joint_injection
        lower_tau_pd = self._lower_kp * (self._processed_actions - lower_joint_pos) - self._lower_kd * lower_joint_vel
        lower_tau_preclip = lower_tau_pd + self._actuation_offset + self._joint_injection
        lower_torque = torch.clamp(lower_tau_preclip, min=-lower_effort_limits, max=lower_effort_limits)

        self._lower_pos_target[:] = self._processed_actions
        self._lower_effort_cmd[:] = lower_torque
        self._lower_tau_pd[:] = lower_tau_pd
        self._lower_tau_preclip[:] = lower_tau_preclip
        self._lower_tau_limit[:] = lower_effort_limits

        self._asset.set_joint_effort_target(lower_torque, joint_ids=self._leg_joint_ids)
        # Keep lower-body implicit drive neutral if present.
        self._asset.set_joint_position_target(lower_joint_pos, joint_ids=self._leg_joint_ids)
        self._asset.set_joint_velocity_target(lower_joint_vel, joint_ids=self._leg_joint_ids)

        if self._num_upper_joints > 0:
            self._asset.set_joint_position_target(self._target_upper, joint_ids=self._upper_joint_ids)
        if self._num_fixed_joints > 0:
            self._asset.set_joint_position_target(self._fixed_default, joint_ids=self._fixed_joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = self._resolve_env_ids(env_ids)
        self._raw_actions[ids] = 0.0
        self._processed_actions[ids] = 0.0
        self._lower_effort_cmd[ids] = 0.0
        self._lower_pos_target[ids] = 0.0
        self._lower_tau_pd[ids] = 0.0
        self._lower_tau_preclip[ids] = 0.0
        self._lower_tau_limit[ids] = 0.0
        self._joint_injection[ids] = 0.0
        self._delay_buffer[:, ids] = 0.0
        self._target_upper[ids] = self._upper_default[ids]
        self._upper_goal[ids] = self._upper_default[ids]
        self._upper_delta[ids] = 0.0
        self._upper_step_counter[ids] = 0
        if self._num_fixed_joints > 0:
            self._fixed_default[ids] = self._asset.data.default_joint_pos[ids][:, self._fixed_joint_ids]
        if self.cfg.randomize_actuation_offset:
            self._resample_actuation_offset(ids)

    def _sample_uniform(self, low: float, high: float, shape: tuple[int, ...]) -> torch.Tensor:
        return low + (high - low) * torch.rand(shape, device=self.device)

    def _resolve_env_ids(self, env_ids: Sequence[int] | None) -> torch.Tensor:
        if env_ids is None or isinstance(env_ids, slice):
            return torch.arange(self.num_envs, device=self.device)
        if isinstance(env_ids, torch.Tensor):
            return env_ids.to(dtype=torch.long, device=self.device)
        return torch.tensor(list(env_ids), dtype=torch.long, device=self.device)

    def _resample_actuation_offset(self, env_ids: torch.Tensor) -> None:
        effort_limits = self._asset.data.joint_effort_limits[env_ids][:, self._leg_joint_ids]
        self._actuation_offset[env_ids] = (
            self._sample_uniform(
                self.cfg.actuation_offset_range[0],
                self.cfg.actuation_offset_range[1],
                (len(env_ids), self._num_joints),
            )
            * effort_limits
        )

    def _resample_upper_targets(self, env_ids: torch.Tensor) -> None:
        if self._num_upper_joints == 0:
            return
        upper_limits = self._asset.data.soft_joint_pos_limits[env_ids][:, self._upper_joint_ids]
        upper_default = self._upper_default[env_ids]
        lower = upper_default + self._curriculum_ratio * (upper_limits[..., 0] - upper_default)
        upper = upper_default + self._curriculum_ratio * (upper_limits[..., 1] - upper_default)
        self._upper_goal[env_ids] = lower + torch.rand_like(lower) * (upper - lower)
        self._upper_delta[env_ids] = (self._upper_goal[env_ids] - self._target_upper[env_ids]) / float(
            self._upper_interval_steps
        )


@configclass
class HomieLegJointActionCfg(ActionTermCfg):
    """Configuration for :class:`HomieLegJointPositionAction`."""

    class_type: type[ActionTerm] = HomieLegJointPositionAction

    asset_name: str = "robot"
    joint_names: list[str] = MISSING
    upper_joint_names: list[str] = MISSING
    fixed_joint_names: list[str] = field(default_factory=list)
    scale: float = 0.25
    use_default_offset: bool = True

    upper_interval_s: float = 1.0
    init_upper_ratio: float = 0.0
    curriculum_steps: int = 20000

    randomize_joint_injection: bool = True
    joint_injection_range: tuple[float, float] = (-0.05, 0.05)
    randomize_actuation_offset: bool = True
    actuation_offset_range: tuple[float, float] = (-0.05, 0.05)
    delay: bool = True
    delay_max_steps: int = 3
