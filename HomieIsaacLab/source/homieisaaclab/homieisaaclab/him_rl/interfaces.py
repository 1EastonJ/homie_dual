"""Minimal environment protocol for HIM runner integration."""

from __future__ import annotations

from typing import Any, Protocol, Tuple

import torch


class VecEnvLike(Protocol):
    num_envs: int
    num_obs: int
    num_privileged_obs: int | None
    num_one_step_obs: int
    num_one_step_privileged_obs: int
    actor_history_length: int
    critic_history_length: int
    num_lower_dof: int
    max_episode_length: int
    episode_length_buf: torch.Tensor
    cfg: Any

    def reset(self) -> Tuple[torch.Tensor, Any]:
        ...

    def step(self, actions: torch.Tensor) -> Tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        dict,
        torch.Tensor,
        torch.Tensor,
    ]:
        ...

    def get_observations(self) -> torch.Tensor:
        ...

    def get_privileged_observations(self) -> torch.Tensor | None:
        ...
