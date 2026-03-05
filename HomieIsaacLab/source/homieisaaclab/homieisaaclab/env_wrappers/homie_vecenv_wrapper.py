"""Isaac Lab env wrapper adapted for HOMIE HIM runner interface."""

from __future__ import annotations

import gymnasium as gym
import torch

from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv

from homieisaaclab.robots.g1_inspire import (
    ALL_ACTUATED_JOINTS,
    LEG_ACTION_JOINTS,
    build_mirror_index_and_sign,
    validate_actuated_joint_names,
    validate_robot_joints,
)


class HomieVecEnvWrapper:
    """Convert Isaac Lab env API into the legacy HIM vecenv API."""

    def __init__(self, env: ManagerBasedRLEnv | DirectRLEnv, clip_actions: float | None = None):
        if not isinstance(env.unwrapped, ManagerBasedRLEnv) and not isinstance(env.unwrapped, DirectRLEnv):
            raise ValueError(
                "HomieVecEnvWrapper expects a ManagerBasedRLEnv or DirectRLEnv, received"
                f" {type(env.unwrapped)}"
            )

        self.env = env
        self.clip_actions = clip_actions
        self.num_envs = self.unwrapped.num_envs
        self.device = self.unwrapped.device
        self.max_episode_length = self.unwrapped.max_episode_length

        if hasattr(self.unwrapped, "action_manager"):
            self.num_actions = self.unwrapped.action_manager.total_action_dim
        else:
            self.num_actions = gym.spaces.flatdim(self.unwrapped.single_action_space)

        self._modify_action_space()

        obs_dict, _ = self.env.reset()
        self._last_obs_dict = obs_dict
        self.num_obs = obs_dict["policy"].shape[-1]
        self.num_privileged_obs = obs_dict["critic"].shape[-1] if "critic" in obs_dict else None

        cfg = self.unwrapped.cfg
        self.actor_history_length = int(getattr(cfg, "num_actor_history", 6))
        self.critic_history_length = int(getattr(cfg, "num_critic_history", 1))
        self.num_one_step_obs = int(getattr(cfg, "num_one_step_observations", self.num_obs // self.actor_history_length))
        if self.num_privileged_obs is not None:
            self.num_one_step_privileged_obs = int(
                getattr(cfg, "num_one_step_privileged_observations", self.num_privileged_obs // self.critic_history_length)
            )
        else:
            self.num_one_step_privileged_obs = self.num_one_step_obs
        self.num_lower_dof = int(getattr(cfg, "num_lower_dof", self.num_actions))

        robot = self.unwrapped.scene["robot"]
        self.joint_names = list(robot.joint_names)
        validate_robot_joints(self.joint_names)
        _, actuated_joint_names = robot.find_joints(ALL_ACTUATED_JOINTS, preserve_order=True)
        validate_actuated_joint_names(list(actuated_joint_names))
        self.joint_mirror_indices, self.joint_mirror_signs = build_mirror_index_and_sign(self.joint_names)

        action_term = getattr(self.unwrapped.action_manager, "_terms", {}).get("leg_action", None)
        if action_term is not None and hasattr(action_term, "leg_joint_names"):
            self.leg_action_names = list(action_term.leg_joint_names)
        else:
            self.leg_action_names = list(LEG_ACTION_JOINTS)
        self.action_mirror_indices, self.action_mirror_signs = build_mirror_index_and_sign(self.leg_action_names)

    @property
    def cfg(self):
        return self.unwrapped.cfg

    @property
    def unwrapped(self):
        return self.env.unwrapped

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor):
        self.unwrapped.episode_length_buf = value

    def seed(self, seed: int = -1) -> int:
        return self.unwrapped.seed(seed)

    def reset(self):
        obs_dict, _ = self.env.reset()
        self._last_obs_dict = obs_dict
        return obs_dict["policy"], obs_dict.get("critic", None)

    def get_observations(self) -> torch.Tensor:
        if hasattr(self.unwrapped, "observation_manager"):
            obs_dict = self.unwrapped.observation_manager.compute()
        else:
            obs_dict = self.unwrapped._get_observations()
        self._last_obs_dict = obs_dict
        return obs_dict["policy"]

    def get_privileged_observations(self) -> torch.Tensor | None:
        if hasattr(self.unwrapped, "observation_manager"):
            obs_dict = self.unwrapped.observation_manager.compute()
        else:
            obs_dict = self.unwrapped._get_observations()
        self._last_obs_dict = obs_dict
        return obs_dict.get("critic", None)

    def step(self, actions: torch.Tensor):
        pre_step_obs_dict = self._last_obs_dict
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)

        obs_dict, rew, terminated, truncated, extras = self.env.step(actions)
        self._last_obs_dict = obs_dict

        dones = (terminated | truncated).to(dtype=torch.long)
        if not getattr(self.unwrapped.cfg, "is_finite_horizon", False):
            extras["time_outs"] = truncated

        obs = obs_dict["policy"]
        privileged_obs = obs_dict.get("critic", None)
        # Keep Isaac Lab convention available to downstream logging/debug paths.
        extras["observations"] = obs_dict
        # Bridge Isaac Lab manager reset logs into legacy HIM runner episode logging.
        # Isaac Lab populates `extras["log"]` during reset of terminated envs.
        # Expose legacy `episode` info only on steps where a reset actually happened;
        # otherwise stale reset logs (often zeros) skew the runner's mean episode stats.
        if (
            "episode" not in extras
            and isinstance(extras.get("log"), dict)
            and torch.any(terminated | truncated)
        ):
            extras["episode"] = extras["log"]

        done_mask = terminated | truncated
        termination_ids = done_mask.nonzero(as_tuple=False).squeeze(-1).to(dtype=torch.long, device=self.device)
        if termination_ids.numel() == 0:
            if privileged_obs is None:
                termination_privileged_obs = torch.empty(0, self.num_obs, dtype=obs.dtype, device=self.device)
            else:
                termination_privileged_obs = torch.empty(
                    0, self.num_privileged_obs, dtype=privileged_obs.dtype, device=self.device
                )
        else:
            # Isaac Lab resets done envs inside env.step(). Use the pre-step critic observation
            # as a best-effort terminal critic observation to avoid learning on reset observations.
            if privileged_obs is None:
                pre_policy = (
                    pre_step_obs_dict["policy"]
                    if isinstance(pre_step_obs_dict, dict) and "policy" in pre_step_obs_dict
                    else obs
                )
                termination_privileged_obs = pre_policy[termination_ids].clone()
            else:
                pre_critic = (
                    pre_step_obs_dict["critic"]
                    if isinstance(pre_step_obs_dict, dict) and "critic" in pre_step_obs_dict
                    else privileged_obs
                )
                termination_privileged_obs = pre_critic[termination_ids].clone()

        return obs, privileged_obs, rew, dones, extras, termination_ids, termination_privileged_obs

    def close(self):
        self.env.close()

    def _modify_action_space(self):
        if self.clip_actions is None:
            return
        self.env.unwrapped.single_action_space = gym.spaces.Box(
            low=-self.clip_actions,
            high=self.clip_actions,
            shape=(self.num_actions,),
        )
        self.env.unwrapped.action_space = gym.vector.utils.batch_space(
            self.env.unwrapped.single_action_space, self.num_envs
        )
