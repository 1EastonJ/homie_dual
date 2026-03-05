"""HOMIE reward terms for G1 Inspire velocity task.

This module provides Gym-parity formulas used by `--homierl_compat`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

try:
    # Isaac Lab 2.1.x name.
    from isaaclab.utils.math import quat_apply_inverse
except ImportError:
    # Isaac Lab >=2.2 rename.
    from isaaclab.utils.math import quat_rotate_inverse as quat_apply_inverse

from homieisaaclab.robots.g1_inspire import (
    HIP_PITCH_JOINTS,
    HIP_ROLL_JOINTS,
    HIP_YAW_JOINTS,
    KNEE_JOINTS,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _height_gate(
    env: "ManagerBasedRLEnv", command_name_height: str = "base_height", threshold: float = 0.735
) -> torch.Tensor:
    return (env.command_manager.get_command(command_name_height)[:, 0] >= threshold).float()


def _command_norm(env: "ManagerBasedRLEnv", command_name_vel: str = "base_velocity") -> torch.Tensor:
    return torch.norm(env.command_manager.get_command(command_name_vel)[:, :3], dim=1)


def _lower_action_term(env: "ManagerBasedRLEnv", action_term_name: str = "leg_action"):
    return env.action_manager._terms[action_term_name]


def _lower_joint_ids(env: "ManagerBasedRLEnv", action_term_name: str = "leg_action") -> torch.Tensor:
    action_term = _lower_action_term(env, action_term_name=action_term_name)
    if hasattr(action_term, "_leg_joint_ids"):
        return action_term._leg_joint_ids
    robot = env.scene["robot"]
    joint_names = list(getattr(action_term, "leg_joint_names", []))
    if not joint_names:
        return torch.arange(env.action_manager.total_action_dim, device=env.device, dtype=torch.long)
    return torch.tensor([robot.joint_names.index(name) for name in joint_names], device=env.device, dtype=torch.long)


def _lower_hard_action_limits(
    env: "ManagerBasedRLEnv", action_term_name: str = "leg_action"
) -> tuple[torch.Tensor, torch.Tensor]:
    robot = env.scene["robot"]
    lower_ids = _lower_joint_ids(env, action_term_name=action_term_name)
    action_term = _lower_action_term(env, action_term_name=action_term_name)
    scale = float(getattr(action_term.cfg, "scale", 1.0))
    default_q = robot.data.default_joint_pos[:, lower_ids]
    hard_limits = robot.data.joint_pos_limits[:, lower_ids]
    action_min = (hard_limits[..., 0] - default_q) / scale
    action_max = (hard_limits[..., 1] - default_q) / scale
    return action_min, action_max


def _get_lower_kp(env: "ManagerBasedRLEnv", action_term_name: str = "leg_action") -> torch.Tensor:
    action_term = _lower_action_term(env, action_term_name=action_term_name)
    lower_kp = getattr(action_term, "_lower_kp", None)
    if lower_kp is not None:
        return lower_kp
    robot = env.scene["robot"]
    lower_ids = _lower_joint_ids(env, action_term_name=action_term_name)
    return torch.clamp(robot.data.joint_stiffness[:, lower_ids], min=1.0e-6)


def _resolve_joint_ids_cached(env: "ManagerBasedRLEnv", cache_key: str, joint_names: list[str]) -> torch.Tensor:
    if not hasattr(env, cache_key):
        robot = env.scene["robot"]
        joint_ids, _ = robot.find_joints(joint_names, preserve_order=True)
        setattr(env, cache_key, joint_ids)
    return getattr(env, cache_key)


def _get_contact_forces(
    env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg, use_history_max: bool = False
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if use_history_max or not hasattr(contact_sensor.data, "net_forces_w"):
        return contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0]
    return contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]


def track_x_vel_exp(
    env: "ManagerBasedRLEnv",
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    err = torch.square(env.command_manager.get_command(command_name)[:, 0] - robot.data.root_lin_vel_b[:, 0])
    return torch.exp(-err / (std * std))


def track_y_vel_exp(
    env: "ManagerBasedRLEnv",
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    err = torch.square(env.command_manager.get_command(command_name)[:, 1] - robot.data.root_lin_vel_b[:, 1])
    return torch.exp(-err / (std * std))


def track_yaw_vel_exp(
    env: "ManagerBasedRLEnv",
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    err = torch.square(env.command_manager.get_command(command_name)[:, 2] - robot.data.root_ang_vel_b[:, 2])
    return torch.exp(-err / (std * std))


def track_base_height_exp(
    env: "ManagerBasedRLEnv",
    command_name: str,
    foot_cfg: SceneEntityCfg,
    sole_offset: float = 0.02,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    feet_height_w = robot.data.body_pos_w[:, foot_cfg.body_ids, 2]
    base_to_feet = robot.data.root_pos_w[:, 2].unsqueeze(-1) - feet_height_w
    base_height = torch.max(base_to_feet, dim=1)[0]
    height_err = torch.abs(base_height - env.command_manager.get_command(command_name)[:, 0] + sole_offset)
    return torch.exp(-4.0 * height_err)


def lin_vel_z_l2_gated(
    env: "ManagerBasedRLEnv",
    command_name_height: str = "base_height",
    height_threshold: float = 0.735,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    return torch.square(robot.data.root_lin_vel_b[:, 2]) * _height_gate(env, command_name_height, height_threshold)


def ang_vel_xy_l2(
    env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    return torch.sum(torch.square(robot.data.root_ang_vel_b[:, :2]), dim=1)


def orientation_l2(
    env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    return torch.sum(torch.square(robot.data.projected_gravity_b[:, :2]), dim=1)


def action_rate_l2(env: "ManagerBasedRLEnv") -> torch.Tensor:
    cur = env.action_manager.action
    if not hasattr(env, "_homie_last_actions"):
        env._homie_last_actions = torch.zeros_like(cur)
    if hasattr(env, "episode_length_buf"):
        reset_mask = env.episode_length_buf <= 1
        if torch.any(reset_mask):
            env._homie_last_actions[reset_mask] = 0.0
    last = env._homie_last_actions
    val = torch.sum(torch.square(last - cur), dim=1)
    env._homie_last_actions = cur.clone()
    return val


def deviation_hip_joint(
    env: "ManagerBasedRLEnv",
    command_name_height: str = "base_height",
    height_threshold: float = 0.735,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    hip_joint_ids = _resolve_joint_ids_cached(
        env,
        "_homie_hip_joint_ids",
        [
            HIP_ROLL_JOINTS[0],
            HIP_PITCH_JOINTS[0],
            HIP_YAW_JOINTS[0],
            HIP_ROLL_JOINTS[1],
            HIP_PITCH_JOINTS[1],
            HIP_YAW_JOINTS[1],
        ],
    )
    err = torch.square(robot.data.joint_pos[:, hip_joint_ids] - robot.data.default_joint_pos[:, hip_joint_ids]).sum(dim=1)
    return err * _height_gate(env, command_name_height, height_threshold)


def deviation_ankle_joint(
    env: "ManagerBasedRLEnv",
    ankle_joint_cfg: SceneEntityCfg,
    command_name_height: str = "base_height",
    height_threshold: float = 0.735,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    err = torch.square(
        robot.data.joint_pos[:, ankle_joint_cfg.joint_ids] - robot.data.default_joint_pos[:, ankle_joint_cfg.joint_ids]
    ).sum(dim=1)
    return err * _height_gate(env, command_name_height, height_threshold)


def deviation_knee_joint(
    env: "ManagerBasedRLEnv",
    knee_joint_cfg: SceneEntityCfg,
    command_name_height: str = "base_height",
    action_term_name: str = "leg_action",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    height_error = robot.data.root_pos_w[:, 2] - env.command_manager.get_command(command_name_height)[:, 0]
    scale = float(getattr(_lower_action_term(env, action_term_name=action_term_name).cfg, "scale", 1.0))

    knee_ids = knee_joint_cfg.joint_ids
    default_knee = robot.data.default_joint_pos[:, knee_ids]
    hard_limits = robot.data.joint_pos_limits[:, knee_ids]
    knee_action_min = (hard_limits[..., 0] - default_knee) / scale
    knee_action_max = (hard_limits[..., 1] - default_knee) / scale
    knee_target_min = default_knee + scale * knee_action_min
    knee_target_max = default_knee + scale * knee_action_max
    joint_deviation = (robot.data.joint_pos[:, knee_ids] - knee_target_min) / (knee_target_max - knee_target_min + 1.0e-8)
    return torch.sum(torch.abs((joint_deviation - 0.5) * height_error.unsqueeze(-1)), dim=1)


def dof_acc_l2_lower(
    env: "ManagerBasedRLEnv", action_term_name: str = "leg_action", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    lower_ids = _lower_joint_ids(env, action_term_name=action_term_name)
    if not hasattr(env, "_homie_last_joint_vel"):
        env._homie_last_joint_vel = robot.data.joint_vel.clone()
    if hasattr(env, "episode_length_buf"):
        reset_mask = env.episode_length_buf <= 1
        if torch.any(reset_mask):
            env._homie_last_joint_vel[reset_mask] = robot.data.joint_vel[reset_mask]
    last_vel = env._homie_last_joint_vel[:, lower_ids]
    cur_vel = robot.data.joint_vel[:, lower_ids]
    val = torch.sum(torch.square((last_vel - cur_vel) / env.step_dt), dim=1)
    env._homie_last_joint_vel = robot.data.joint_vel.clone()
    return val


def dof_pos_limits_lower(
    env: "ManagerBasedRLEnv",
    soft_limit: float = 0.975,
    action_term_name: str = "leg_action",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    lower_ids = _lower_joint_ids(env, action_term_name=action_term_name)
    q = robot.data.joint_pos[:, lower_ids]
    hard_limits = robot.data.joint_pos_limits[:, lower_ids]
    center = 0.5 * (hard_limits[..., 0] + hard_limits[..., 1])
    width = (hard_limits[..., 1] - hard_limits[..., 0]) * 0.5 * soft_limit
    soft_low = center - width
    soft_high = center + width
    out_of_limits = -torch.clamp(q - soft_low, max=0.0)
    out_of_limits += torch.clamp(q - soft_high, min=0.0)
    return torch.sum(out_of_limits, dim=1)


def feet_air_time_gym(
    env: "ManagerBasedRLEnv",
    command_name_vel: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    first_contacts = torch.logical_and(contact_time > 0.0, contact_time <= (env.step_dt + 1.0e-6)).float()
    rew = torch.sum((air_time - threshold) * first_contacts, dim=1)
    rew *= (_command_norm(env, command_name_vel) > 0.1).float()
    return rew


def feet_clearance(
    env: "ManagerBasedRLEnv",
    left_foot_cfg: SceneEntityCfg,
    right_foot_cfg: SceneEntityCfg,
    clearance_height_target: float,
    command_name_height: str = "base_height",
    height_threshold: float = 0.71,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    left_pos = robot.data.body_pos_w[:, left_foot_cfg.body_ids, :]
    right_pos = robot.data.body_pos_w[:, right_foot_cfg.body_ids, :]
    left_vel = robot.data.body_lin_vel_w[:, left_foot_cfg.body_ids, :]
    right_vel = robot.data.body_lin_vel_w[:, right_foot_cfg.body_ids, :]

    root_pos = robot.data.root_pos_w[:, :3].unsqueeze(1)
    root_vel = robot.data.root_lin_vel_w[:, :3].unsqueeze(1)
    root_quat = robot.data.root_quat_w

    feet_vel = torch.cat((left_vel, right_vel), dim=1) - root_vel
    feet_vel_b = torch.zeros_like(feet_vel)
    for i in range(feet_vel.shape[1]):
        feet_vel_b[:, i, :] = quat_apply_inverse(root_quat, feet_vel[:, i, :])

    left_heights = left_pos[:, :, 2]
    right_heights = right_pos[:, :, 2]
    feet_heights = torch.cat(
        (
            torch.mean(left_heights, dim=-1, keepdim=True),
            torch.mean(right_heights, dim=-1, keepdim=True),
        ),
        dim=-1,
    )
    height_error = torch.square(feet_heights - clearance_height_target)
    # Aggregate each foot's 3 marker-point lateral speeds to one scalar per foot (N, 2),
    # so it matches the per-foot height error tensor shape.
    left_count = left_pos.shape[1]
    left_lateral_vel = torch.norm(feet_vel_b[:, :left_count, :2], dim=2).mean(dim=1, keepdim=True)
    right_lateral_vel = torch.norm(feet_vel_b[:, left_count:, :2], dim=2).mean(dim=1, keepdim=True)
    feet_lateral_vel = torch.cat((left_lateral_vel, right_lateral_vel), dim=1)
    gate = _height_gate(env, command_name_height, height_threshold)
    return torch.sum(height_error * feet_lateral_vel, dim=1) * gate


def feet_distance_lateral_penalty(
    env: "ManagerBasedRLEnv",
    foot_cfg: SceneEntityCfg,
    min_dist: float,
    max_dist: float,
    command_name_height: str = "base_height",
    height_threshold: float = 0.735,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    foot_pos = robot.data.body_pos_w[:, foot_cfg.body_ids, :]
    root_pos = robot.data.root_pos_w[:, :3]
    root_quat = robot.data.root_quat_w
    left = quat_apply_inverse(root_quat, foot_pos[:, 0, :] - root_pos)
    right = quat_apply_inverse(root_quat, foot_pos[:, 1, :] - root_pos)
    dist = torch.abs(left[:, 1] - right[:, 1])
    gate = _height_gate(env, command_name_height, height_threshold)
    return torch.clamp(dist - min_dist, max=0.0) + torch.clamp(-dist + max_dist, max=0.0) * gate


def knee_distance_lateral_penalty(
    env: "ManagerBasedRLEnv",
    knee_cfg: SceneEntityCfg,
    min_dist: float,
    max_dist: float,
    command_name_height: str = "base_height",
    height_threshold: float = 0.735,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    knee_pos = robot.data.body_pos_w[:, knee_cfg.body_ids, :]
    root_pos = robot.data.root_pos_w[:, :3]
    root_quat = robot.data.root_quat_w
    knee_pos_b = torch.zeros_like(knee_pos)
    for i in range(knee_pos.shape[1]):
        knee_pos_b[:, i, :] = quat_apply_inverse(root_quat, knee_pos[:, i, :] - root_pos)
    dist = torch.abs(knee_pos_b[:, 0, 1] - knee_pos_b[:, 2, 1]) + torch.abs(knee_pos_b[:, 1, 1] - knee_pos_b[:, 3, 1])
    gate = _height_gate(env, command_name_height, height_threshold)
    return torch.clamp(dist - min_dist * 2.0, max=0.0) + torch.clamp(-dist + max_dist * 2.0, max=0.0) * gate


def feet_ground_parallel(
    env: "ManagerBasedRLEnv",
    left_foot_cfg: SceneEntityCfg,
    right_foot_cfg: SceneEntityCfg,
    foot_contact_cfg: SceneEntityCfg,
    contact_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    left_heights = robot.data.body_pos_w[:, left_foot_cfg.body_ids, 2]
    right_heights = robot.data.body_pos_w[:, right_foot_cfg.body_ids, 2]
    feet_heights_var = torch.cat(
        (
            torch.var(left_heights, dim=-1, keepdim=True),
            torch.var(right_heights, dim=-1, keepdim=True),
        ),
        dim=-1,
    )

    contact_sensor: ContactSensor = env.scene.sensors[foot_contact_cfg.name]
    contact_forces = _get_contact_forces(env, foot_contact_cfg, use_history_max=False)
    if contact_forces.ndim == 3:
        contact_mag = torch.norm(contact_forces, dim=-1)
    else:
        contact_mag = contact_forces
    contact = contact_mag > contact_threshold
    air_time = contact_sensor.data.current_air_time[:, foot_contact_cfg.body_ids]
    continue_contact = (air_time >= 3.0 * env.step_dt) * contact
    return torch.sum(feet_heights_var * continue_contact.float(), dim=1)


def feet_parallel_penalty(
    env: "ManagerBasedRLEnv",
    left_foot_cfg: SceneEntityCfg,
    right_foot_cfg: SceneEntityCfg,
    command_name_height: str = "base_height",
    height_threshold: float = 0.735,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    left_foot_pos = robot.data.body_pos_w[:, left_foot_cfg.body_ids, :]
    right_foot_pos = robot.data.body_pos_w[:, right_foot_cfg.body_ids, :]
    feet_distances = torch.norm(left_foot_pos - right_foot_pos, dim=2)
    feet_distances_var = torch.var(feet_distances, dim=1)
    return feet_distances_var * _height_gate(env, command_name_height, height_threshold)


def smoothness_l2(env: "ManagerBasedRLEnv") -> torch.Tensor:
    cur = env.action_manager.action
    if not hasattr(env, "_homie_prev_action"):
        env._homie_prev_action = torch.zeros_like(cur)
        env._homie_prev_prev_action = torch.zeros_like(cur)
    if hasattr(env, "episode_length_buf"):
        reset_mask = env.episode_length_buf <= 1
        if torch.any(reset_mask):
            env._homie_prev_action[reset_mask] = 0.0
            env._homie_prev_prev_action[reset_mask] = 0.0
    prev = env._homie_prev_action
    prev_prev = env._homie_prev_prev_action
    val = torch.sum(torch.square(cur - 2.0 * prev + prev_prev), dim=1)
    env._homie_prev_prev_action = prev.clone()
    env._homie_prev_action = cur.clone()
    return val


def joint_power_penalty(
    env: "ManagerBasedRLEnv",
    command_name_vel: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name_vel)
    denom = torch.clip(torch.sum(torch.square(cmd[:, 0:2]), dim=-1) + 0.2 * torch.square(cmd[:, 2]), min=0.1)
    power = torch.sum(torch.abs(robot.data.joint_vel) * torch.abs(robot.data.applied_torque), dim=1)
    return power / denom


def feet_stumble(
    env: "ManagerBasedRLEnv",
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    contact_forces = _get_contact_forces(env, sensor_cfg, use_history_max=False)
    if contact_forces.ndim != 3:
        contact_forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, :]
    return torch.any(
        torch.norm(contact_forces[:, :, :2], dim=2) > 3.0 * torch.abs(contact_forces[:, :, 2]),
        dim=1,
    ).float()


def torques_l2_lower(
    env: "ManagerBasedRLEnv",
    action_term_name: str = "leg_action",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    lower_ids = _lower_joint_ids(env, action_term_name=action_term_name)
    lower_kp = _get_lower_kp(env, action_term_name=action_term_name)
    return torch.sum(torch.square(robot.data.applied_torque[:, lower_ids] / torch.clamp(lower_kp, min=1.0e-6)), dim=1)


def dof_vel_l2_lower(
    env: "ManagerBasedRLEnv",
    action_term_name: str = "leg_action",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    lower_ids = _lower_joint_ids(env, action_term_name=action_term_name)
    return torch.sum(torch.square(robot.data.joint_vel[:, lower_ids]), dim=1)


def dof_vel_limits_lower(
    env: "ManagerBasedRLEnv",
    action_term_name: str = "leg_action",
    soft_limit: float = 0.80,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    lower_ids = _lower_joint_ids(env, action_term_name=action_term_name)
    vel_limits = robot.data.joint_vel_limits[:, lower_ids]
    vel_exceed = torch.clamp(torch.abs(robot.data.joint_vel[:, lower_ids]) - vel_limits * soft_limit, min=0.0)
    return torch.sum(vel_exceed, dim=1)


def torque_limits_lower(
    env: "ManagerBasedRLEnv",
    action_term_name: str = "leg_action",
    soft_limit: float = 0.95,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    lower_ids = _lower_joint_ids(env, action_term_name=action_term_name)
    effort_limits = robot.data.joint_effort_limits[:, lower_ids]
    exceed = torch.clamp(torch.abs(robot.data.applied_torque[:, lower_ids]) - effort_limits * soft_limit, min=0.0)
    return torch.sum(exceed, dim=1)


def no_fly(
    env: "ManagerBasedRLEnv",
    command_name_vel: str,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    contact_forces = _get_contact_forces(env, sensor_cfg, use_history_max=False)
    if contact_forces.ndim != 3:
        contact_forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, :]
    contacts = contact_forces[:, :, 2] > 0.5
    single_contact = (torch.sum(contacts.float(), dim=1) == 1).float()
    zero_cmd = (_command_norm(env, command_name_vel) < 0.1).float()
    return torch.maximum(single_contact, zero_cmd)


def joint_tracking_error_lower(
    env: "ManagerBasedRLEnv",
    action_term_name: str = "leg_action",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    action_term = _lower_action_term(env, action_term_name=action_term_name)
    lower_ids = _lower_joint_ids(env, action_term_name=action_term_name)
    q_target = getattr(action_term, "lower_pos_target", None)
    if q_target is None:
        q_target = robot.data.joint_pos_target[:, lower_ids]
    return torch.sum(torch.square(q_target - robot.data.joint_pos[:, lower_ids]), dim=-1)


def feet_slip_penalty(
    env: "ManagerBasedRLEnv",
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    contact_forces = _get_contact_forces(env, sensor_cfg, use_history_max=False)
    if contact_forces.ndim != 3:
        contact_forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, :]
    contact = contact_forces[:, :, 2] > 1.0
    robot = env.scene[asset_cfg.name]
    feet_vel = robot.data.body_lin_vel_w[:, sensor_cfg.body_ids, :2]
    return torch.sum(torch.norm(feet_vel, dim=2) * contact.float(), dim=1)


def feet_contact_forces_penalty(
    env: "ManagerBasedRLEnv",
    sensor_cfg: SceneEntityCfg,
    max_force: float,
) -> torch.Tensor:
    contact_forces = _get_contact_forces(env, sensor_cfg, use_history_max=False)
    if contact_forces.ndim != 3:
        contact_forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, :]
    forces = torch.norm(contact_forces, dim=-1)
    return torch.sum(torch.clamp(forces - max_force, min=0.0), dim=1)


def contact_momentum(
    env: "ManagerBasedRLEnv",
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    contact_forces = _get_contact_forces(env, sensor_cfg, use_history_max=False)
    if contact_forces.ndim != 3:
        contact_forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, :]
    robot = env.scene[asset_cfg.name]
    feet_vel_z = robot.data.body_lin_vel_w[:, sensor_cfg.body_ids, 2]
    feet_contact_momentum_z = torch.clamp(feet_vel_z, max=0.0) * torch.clamp(contact_forces[:, :, 2] - 50.0, min=0.0)
    return torch.sum(feet_contact_momentum_z, dim=1)


def action_vanish_penalty(
    env: "ManagerBasedRLEnv",
    action_term_name: str = "leg_action",
) -> torch.Tensor:
    raw_actions = env.action_manager.action
    action_min, action_max = _lower_hard_action_limits(env, action_term_name=action_term_name)
    upper_error = torch.clamp(raw_actions - action_max, min=0.0)
    lower_error = torch.clamp(action_min - raw_actions, min=0.0)
    return torch.sum(upper_error + lower_error, dim=-1)


def stand_still(
    env: "ManagerBasedRLEnv",
    command_name_vel: str,
    command_name_height: str,
    sensor_cfg: SceneEntityCfg,
    height_threshold: float = 0.735,
    use_height_gate: bool = True,
    lin_vel_weight: float = 0.0,
    yaw_vel_weight: float = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    contact_forces = _get_contact_forces(env, sensor_cfg, use_history_max=False)
    if contact_forces.ndim != 3:
        contact_forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, :]
    # Keep original behavior: penalize foot swing when command asks to stay still.
    contacts = torch.sum((contact_forces[:, :, 2] < 0.1).float(), dim=-1)

    # Optional extension: directly penalize drifting body motion under zero-velocity command.
    if lin_vel_weight != 0.0 or yaw_vel_weight != 0.0:
        robot = env.scene[asset_cfg.name]
        lin_xy = torch.norm(robot.data.root_lin_vel_b[:, :2], dim=1)
        yaw_rate = torch.abs(robot.data.root_ang_vel_b[:, 2])
        motion = lin_vel_weight * lin_xy + yaw_vel_weight * yaw_rate
    else:
        motion = torch.zeros_like(contacts)

    gate = _height_gate(env, command_name_height, height_threshold) if use_height_gate else torch.ones_like(contacts)
    zero_cmd = (_command_norm(env, command_name_vel) < 0.1).float()
    return (contacts + motion) * gate * zero_cmd


def anti_stall_penalty(
    env: "ManagerBasedRLEnv",
    command_name_vel: str = "base_velocity",
    cmd_speed_threshold: float = 0.2,
    target_speed_scale: float = 0.7,
    target_speed_min: float = 0.25,
    target_speed_max: float = 0.9,
    min_speed_target: float | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize insufficient progress along commanded XY direction when command is active."""
    robot = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name_vel)[:, :2]
    cmd_speed = torch.norm(cmd, dim=1)
    cmd_dir = cmd / torch.clamp(cmd_speed.unsqueeze(-1), min=1.0e-6)
    progress_speed = torch.sum(robot.data.root_lin_vel_b[:, :2] * cmd_dir, dim=1)
    cmd_active = (cmd_speed > cmd_speed_threshold).float()

    # Keep backward compatibility: if min_speed_target is provided, use it as a fixed target.
    if min_speed_target is not None:
        target_speed = torch.full_like(cmd_speed, float(min_speed_target))
    else:
        target_speed = torch.clamp(
            target_speed_scale * cmd_speed,
            min=float(target_speed_min),
            max=float(target_speed_max),
        )
    shortfall = torch.clamp(target_speed - progress_speed, min=0.0)
    return shortfall * cmd_active


def _yaw_from_quat_w(quat_w: torch.Tensor) -> torch.Tensor:
    """Return yaw (rad) from world quaternion [w, x, y, z]."""
    w, x, y, z = quat_w[:, 0], quat_w[:, 1], quat_w[:, 2], quat_w[:, 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


def _wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def world_lateral_drift_penalty(
    env: "ManagerBasedRLEnv",
    command_name_vel: str = "base_velocity",
    cmd_x_threshold: float = 0.2,
    vy_tolerance: float = 0.1,
    yaw_tolerance: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize world-frame Y drift when asked to move straight along X."""
    robot = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name_vel)[:, :3]
    straight_cmd = (
        (torch.abs(cmd[:, 0]) > cmd_x_threshold)
        * (torch.abs(cmd[:, 1]) < vy_tolerance)
        * (torch.abs(cmd[:, 2]) < yaw_tolerance)
    ).float()
    return torch.abs(robot.data.root_lin_vel_w[:, 1]) * straight_cmd


def heading_hold_penalty(
    env: "ManagerBasedRLEnv",
    command_name_vel: str = "base_velocity",
    cmd_x_threshold: float = 0.2,
    vy_tolerance: float = 0.1,
    yaw_tolerance: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize heading drift (world yaw) when yaw command is near zero."""
    robot = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name_vel)[:, :3]
    straight_cmd = (
        (torch.abs(cmd[:, 0]) > cmd_x_threshold)
        * (torch.abs(cmd[:, 1]) < vy_tolerance)
        * (torch.abs(cmd[:, 2]) < yaw_tolerance)
    ).float()

    yaw = _yaw_from_quat_w(robot.data.root_quat_w[:, :4])
    if not hasattr(env, "_homie_heading_ref_yaw"):
        env._homie_heading_ref_yaw = yaw.clone()
    if hasattr(env, "episode_length_buf"):
        reset_mask = env.episode_length_buf <= 1
        if torch.any(reset_mask):
            env._homie_heading_ref_yaw[reset_mask] = yaw[reset_mask]

    yaw_err = _wrap_to_pi(yaw - env._homie_heading_ref_yaw)
    return torch.square(yaw_err) * straight_cmd


def cadence_evenness_penalty(
    env: "ManagerBasedRLEnv",
    sensor_cfg: SceneEntityCfg,
    command_name_vel: str = "base_velocity",
    cmd_speed_threshold: float = 0.2,
    contact_threshold: float = 1.0,
) -> torch.Tensor:
    """Penalize mismatch between left/right foot step periods using contact transitions."""
    contact_forces = _get_contact_forces(env, sensor_cfg, use_history_max=False)
    if contact_forces.ndim != 3:
        contact_forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, :]
    contact = contact_forces[:, :, 2] > contact_threshold
    num_envs, num_feet = contact.shape
    device = contact.device

    if num_feet < 2:
        return torch.zeros(num_envs, device=device)

    if not hasattr(env, "_homie_cadence_prev_contact"):
        env._homie_cadence_prev_contact = torch.zeros(num_envs, num_feet, dtype=torch.bool, device=device)
        env._homie_cadence_last_strike_step = torch.full((num_envs, num_feet), -1, dtype=torch.long, device=device)
        env._homie_cadence_period_s = torch.zeros(num_envs, num_feet, dtype=torch.float32, device=device)

    prev_contact = env._homie_cadence_prev_contact
    last_strike_step = env._homie_cadence_last_strike_step
    period_s = env._homie_cadence_period_s

    if hasattr(env, "episode_length_buf"):
        reset_mask = env.episode_length_buf <= 1
        if torch.any(reset_mask):
            prev_contact[reset_mask] = contact[reset_mask]
            last_strike_step[reset_mask] = -1
            period_s[reset_mask] = 0.0

    strike = contact & (~prev_contact)
    step_id = int(getattr(env, "common_step_counter", 0))
    step_ids = torch.full((num_envs, num_feet), step_id, dtype=torch.long, device=device)
    valid_period = strike & (last_strike_step >= 0)
    step_delta = (step_ids - last_strike_step).to(torch.float32)
    period_s = torch.where(valid_period, step_delta * float(env.step_dt), period_s)
    last_strike_step = torch.where(strike, step_ids, last_strike_step)
    prev_contact = contact

    env._homie_cadence_prev_contact = prev_contact
    env._homie_cadence_last_strike_step = last_strike_step
    env._homie_cadence_period_s = period_s

    left_period = period_s[:, 0]
    right_period = period_s[:, 1]
    both_valid = (left_period > 0.0) & (right_period > 0.0)
    mean_period = 0.5 * (left_period + right_period)
    cv = torch.zeros(num_envs, dtype=torch.float32, device=device)
    cv[both_valid] = torch.abs(left_period[both_valid] - right_period[both_valid]) / (
        mean_period[both_valid] + 1.0e-6
    )

    cmd = env.command_manager.get_command(command_name_vel)[:, :2]
    cmd_active = (torch.norm(cmd, dim=1) > cmd_speed_threshold).float()
    return cv * cmd_active


def leg_self_collision_penalty(
    env: "ManagerBasedRLEnv",
    sensor_cfg: SceneEntityCfg,
    force_threshold: float = 5.0,
    normalization: float = 100.0,
) -> torch.Tensor:
    """Penalize contact forces on selected leg links (use with self-collision enabled)."""
    contact_forces = _get_contact_forces(env, sensor_cfg, use_history_max=False)
    if contact_forces.ndim != 3:
        contact_forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, :]
    forces = torch.norm(contact_forces, dim=-1)
    scaled_excess = torch.clamp((forces - force_threshold) / max(normalization, 1.0e-6), min=0.0, max=1.0)
    return torch.sum(scaled_excess, dim=1)
