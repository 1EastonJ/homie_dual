"""Curriculum helpers for HOMIE G1 Inspire locomotion."""

from __future__ import annotations

import torch
from collections.abc import Sequence

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainImporter


def terrain_levels_vel(env, env_ids: Sequence[int], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Terrain curriculum based on traveled distance versus commanded motion."""
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    command = env.command_manager.get_command("base_velocity")
    distance = torch.norm(asset.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    move_up = distance > terrain.cfg.terrain_generator.size[0] / 2
    move_down = distance < torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
    move_down *= ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def update_action_curriculum(env, env_ids):
    """Linearly increase upper-body randomization ratio for the custom leg action term."""
    del env_ids
    action_term = env.action_manager._terms.get("leg_action", None)
    if action_term is None or not hasattr(action_term, "update_curriculum_by_step"):
        return {"action_curriculum_ratio": 0.0}
    ratio = action_term.update_curriculum_by_step(env.common_step_counter)
    return {"action_curriculum_ratio": ratio}


def update_action_curriculum_homie(
    env,
    env_ids,
    tracking_x_term: str = "tracking_x_vel",
    threshold_ratio: float = 0.8,
    increment: float = 0.05,
):
    """HomieRL-style action curriculum update on episode reset."""
    action_term = env.action_manager._terms.get("leg_action", None)
    if action_term is None or not hasattr(action_term, "set_curriculum_ratio"):
        return {"action_curriculum_ratio": 0.0}
    # Match HomieRL timing: only evaluate/increment curriculum at global episode boundaries.
    max_episode_length = int(getattr(env, "max_episode_length", 0))
    if max_episode_length > 0 and (int(getattr(env, "common_step_counter", 0)) % max_episode_length != 0):
        return {"action_curriculum_ratio": float(action_term.curriculum_ratio)}
    device = env.scene["robot"].device

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=device, dtype=torch.long)
    elif not isinstance(env_ids, torch.Tensor):
        env_ids = torch.as_tensor(env_ids, device=device, dtype=torch.long)
    else:
        env_ids = env_ids.to(device=device, dtype=torch.long)

    if len(env_ids) == 0:
        return {"action_curriculum_ratio": float(action_term.curriculum_ratio)}

    episode_sums = getattr(env.reward_manager, "_episode_sums", {})
    if tracking_x_term not in episode_sums:
        return {"action_curriculum_ratio": float(action_term.curriculum_ratio)}

    # Match HomieRL exactly:
    #   mean(episode_sums["tracking_x_vel"][env_ids]) / max_episode_length
    max_episode_length_f = float(max(max_episode_length, 1))
    mean_tracking_x = torch.mean(episode_sums[tracking_x_term][env_ids]) / max_episode_length_f

    # In IsaacLab reward manager, term contribution is `term_value * weight * dt`.
    # HomieRL stores reward scales pre-multiplied by dt.
    # Therefore, the equivalent threshold is `weight * dt`.
    target_tracking_x = threshold_ratio * float(env.reward_manager.get_term_cfg(tracking_x_term).weight) * float(env.step_dt)

    ratio = float(action_term.curriculum_ratio)
    if mean_tracking_x > target_tracking_x:
        ratio = min(1.0, ratio + increment)
        action_term.set_curriculum_ratio(ratio)

    return {"action_curriculum_ratio": float(action_term.curriculum_ratio)}


def command_mode_ratios(env, env_ids):
    """Report command-mode ratios and reset counters for the completed episodes."""
    mode_vel_count = getattr(env, "_homie_mode_vel_count", None)
    mode_height_count = getattr(env, "_homie_mode_height_count", None)
    mode_total_count = getattr(env, "_homie_mode_total_count", None)
    if mode_vel_count is None or mode_height_count is None or mode_total_count is None:
        return {"command_mode_ratio_vel": 0.0, "command_mode_ratio_height": 0.0}

    device = mode_vel_count.device
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=device, dtype=torch.long)
    elif not isinstance(env_ids, torch.Tensor):
        env_ids = torch.as_tensor(env_ids, device=device, dtype=torch.long)
    else:
        env_ids = env_ids.to(device=device, dtype=torch.long)

    if env_ids.numel() == 0:
        return {"command_mode_ratio_vel": 0.0, "command_mode_ratio_height": 0.0}

    denom = torch.clamp(mode_total_count[env_ids], min=1.0)
    vel_ratio = torch.mean(mode_vel_count[env_ids] / denom).item()
    height_ratio = torch.mean(mode_height_count[env_ids] / denom).item()

    mode_vel_count[env_ids] = 0.0
    mode_height_count[env_ids] = 0.0
    mode_total_count[env_ids] = 0.0

    return {"command_mode_ratio_vel": float(vel_ratio), "command_mode_ratio_height": float(height_ratio)}
