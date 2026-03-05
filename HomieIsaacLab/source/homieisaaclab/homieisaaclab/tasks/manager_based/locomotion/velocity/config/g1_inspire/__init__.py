"""Gym registration for HOMIE G1 Inspire Isaac Lab tasks."""

import gymnasium as gym

from . import agents

gym.register(
    id="Homie-Velocity-Flat-G1Inspire-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:HomieVelocityFlatG1InspireEnvCfg",
        "homie_him_runner_cfg_entry_point": f"{agents.__name__}.him_rsl_cfg:HomieHimRunnerCfg",
    },
)


gym.register(
    id="Homie-Velocity-Flat-G1Inspire-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:HomieVelocityFlatG1InspireEnvCfg_PLAY",
        "homie_him_runner_cfg_entry_point": f"{agents.__name__}.him_rsl_cfg:HomieHimRunnerCfg",
    },
)
