"""Custom event helpers for HOMIE G1 Inspire tasks."""

from __future__ import annotations

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg


def _sample_uniform(low: float, high: float, shape: torch.Size, device: torch.device) -> torch.Tensor:
    return low + (high - low) * torch.rand(shape, device=device)


def reset_joints_by_scale_subset(
    env,
    env_ids: torch.Tensor | None,
    position_range: tuple[float, float],
    velocity_range: tuple[float, float],
    position_offset_range: tuple[float, float] = (0.0, 0.0),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Reset a subset of joints by scaling defaults.

    Isaac Lab's default ``reset_joints_by_scale`` uses advanced indexing that fails for
    ``env_ids`` x ``joint_ids`` tensor subsets in this project setup.
    This variant handles subset joint indices using explicit broadcast indexing.
    """

    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device, dtype=torch.long)
    elif not isinstance(env_ids, torch.Tensor):
        env_ids = torch.as_tensor(env_ids, device=asset.device, dtype=torch.long)
    else:
        env_ids = env_ids.to(device=asset.device, dtype=torch.long)

    joint_ids = asset_cfg.joint_ids
    if isinstance(joint_ids, slice):
        joint_pos = asset.data.default_joint_pos[env_ids].clone()
        joint_vel = asset.data.default_joint_vel[env_ids].clone()
        joint_pos_limits = asset.data.soft_joint_pos_limits[env_ids]
        joint_vel_limits = asset.data.soft_joint_vel_limits[env_ids]
    else:
        joint_ids_t = torch.as_tensor(joint_ids, device=asset.device, dtype=torch.long)
        joint_pos = asset.data.default_joint_pos[env_ids[:, None], joint_ids_t].clone()
        joint_vel = asset.data.default_joint_vel[env_ids[:, None], joint_ids_t].clone()
        joint_pos_limits = asset.data.soft_joint_pos_limits[env_ids[:, None], joint_ids_t]
        joint_vel_limits = asset.data.soft_joint_vel_limits[env_ids[:, None], joint_ids_t]
        joint_ids = joint_ids_t

    joint_pos *= _sample_uniform(*position_range, joint_pos.shape, joint_pos.device)
    joint_pos += _sample_uniform(*position_offset_range, joint_pos.shape, joint_pos.device)
    joint_vel *= _sample_uniform(*velocity_range, joint_vel.shape, joint_vel.device)

    joint_pos = joint_pos.clamp_(joint_pos_limits[..., 0], joint_pos_limits[..., 1])
    joint_vel = joint_vel.clamp_(-joint_vel_limits, joint_vel_limits)

    asset.write_joint_state_to_sim(
        joint_pos.view(len(env_ids), -1),
        joint_vel.view(len(env_ids), -1),
        env_ids=env_ids,
        joint_ids=joint_ids,
    )
