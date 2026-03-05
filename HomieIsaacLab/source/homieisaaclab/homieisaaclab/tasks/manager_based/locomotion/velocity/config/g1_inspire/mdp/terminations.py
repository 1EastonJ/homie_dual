"""Termination terms for HOMIE G1 Inspire task."""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor


def root_height_below(
    env,
    minimum_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate if root height drops too low."""
    robot = env.scene[asset_cfg.name]
    return robot.data.root_pos_w[:, 2] < minimum_height


def illegal_contact_current(
    env,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Terminate when current-step contact force magnitude exceeds threshold.

    HomieRL checks current net contact forces (not history max). This helper
    provides the same semantics for compat mode.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if hasattr(contact_sensor.data, "net_forces_w"):
        net_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    else:
        # Fallback for sensor backends that expose only history.
        net_forces = contact_sensor.data.net_forces_w_history[:, -1, sensor_cfg.body_ids, :]
    return torch.any(torch.norm(net_forces, dim=-1) > threshold, dim=1)
