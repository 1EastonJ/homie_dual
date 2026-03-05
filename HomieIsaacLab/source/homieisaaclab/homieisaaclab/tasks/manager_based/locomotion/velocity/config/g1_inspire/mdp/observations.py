"""Observation terms for HOMIE policy/critic one-step tensors."""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg


def homie_policy_one_step_obs(
    env,
    command_name_vel: str = "base_velocity",
    command_name_height: str = "base_height",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Return one-step policy observation.

    Layout:
    [cmd(3), height(1), imu_ang_vel(3), gravity(3), dof_pos_all(N), dof_vel_all(N), last_leg_action(12)]
    """
    robot = env.scene[asset_cfg.name]
    cmd_vel = env.command_manager.get_command(command_name_vel)[:, :3]
    cmd_height = env.command_manager.get_command(command_name_height)[:, :1]
    # Match HomieRL observation scaling:
    # cmd_xy*2.0, cmd_yaw*0.5, imu_ang_vel*0.5, dof_vel*0.05.
    cmd_vel_scaled = cmd_vel.clone()
    cmd_vel_scaled[:, 0:2] *= 2.0
    cmd_vel_scaled[:, 2:3] *= 0.5
    imu_ang_vel = robot.data.root_ang_vel_b[:, :3] * 0.5
    gravity = robot.data.projected_gravity_b[:, :3]
    dof_pos = robot.data.joint_pos - robot.data.default_joint_pos
    dof_vel = robot.data.joint_vel * 0.05
    last_leg_action = env.action_manager.action
    return torch.cat((cmd_vel_scaled, cmd_height, imu_ang_vel, gravity, dof_pos, dof_vel, last_leg_action), dim=-1)


def homie_critic_one_step_obs(
    env,
    command_name_vel: str = "base_velocity",
    command_name_height: str = "base_height",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Return one-step critic observation: policy-one-step plus base linear velocity."""
    robot = env.scene[asset_cfg.name]
    policy_one_step = homie_policy_one_step_obs(
        env=env, command_name_vel=command_name_vel, command_name_height=command_name_height, asset_cfg=asset_cfg
    )
    # Match HomieRL critic scaling on privileged base linear velocity.
    base_lin_vel = robot.data.root_lin_vel_b[:, :3] * 2.0
    return torch.cat((policy_one_step, base_lin_vel), dim=-1)
