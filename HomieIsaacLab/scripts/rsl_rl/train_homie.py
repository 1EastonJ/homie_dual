"""Train HOMIE-style HIM policy on Isaac Lab G1 Inspire task."""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train HOMIE HIM policy in Isaac Lab.")
parser.add_argument("--task", type=str, default="Homie-Velocity-Flat-G1Inspire-v0")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument(
    "--max_episode_length",
    type=int,
    default=None,
    help="Override max episode length in control steps (e.g., 2000).",
)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--run_name", type=str, default="")
parser.add_argument("--logger", type=str, default=None, choices=["tensorboard", "wandb"])
parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint to resume from.")
parser.add_argument("--learning_rate", type=float, default=None, help="Override PPO learning rate.")
parser.add_argument("--schedule", type=str, default=None, choices=["adaptive", "fixed"], help="Override PPO LR schedule.")
parser.add_argument("--desired_kl", type=float, default=None, help="Override PPO desired KL (adaptive schedule).")
parser.add_argument("--symmetry_scale", type=float, default=None, help="Override symmetry regularization scale.")
parser.add_argument("--num_steps_per_env", type=int, default=None, help="Override rollout horizon per env.")
parser.add_argument("--disable_flip", action="store_true", default=False, help="Disable symmetry-flip augmentation/loss.")
parser.add_argument(
    "--anti_stall_weight",
    type=float,
    default=None,
    help="Optional weight for anti-stall penalty (negative recommended, e.g. -1.0).",
)
parser.add_argument(
    "--self_collision_weight",
    type=float,
    default=None,
    help="Optional weight for leg self-collision penalty (negative recommended, e.g. -0.2).",
)
parser.add_argument(
    "--no_init_random_ep_len",
    action="store_true",
    default=False,
    help="Disable random initialization of episode_length_buf at learn() start.",
)
parser.add_argument(
    "--clip_actions",
    type=float,
    default=None,
    help="Override agent action clipping applied by HomieVecEnvWrapper (e.g., 1.0 or 100.0).",
)
parser.add_argument(
    "--enable_self_collision",
    action="store_true",
    default=False,
    help="Enable robot self-collision (useful to prevent leg crossing).",
)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument(
    "--homierl_compat",
    action="store_true",
    default=False,
    help="Apply HomieRL-like settings (disable delay/randomization, increase clip_actions) before training.",
)
parser.add_argument(
    "--world_lateral_drift_weight",
    type=float,
    default=None,
    help="Optional weight for world lateral drift penalty (negative recommended, e.g. -0.4).",
)
parser.add_argument(
    "--heading_hold_weight",
    type=float,
    default=None,
    help="Optional weight for heading hold penalty (negative recommended, e.g. -0.25).",
)
parser.add_argument(
    "--cadence_evenness_weight",
    type=float,
    default=None,
    help="Optional weight for cadence evenness penalty (negative recommended, e.g. -0.1).",
)
parser.add_argument(
    "--velocity_active_threshold",
    type=float,
    default=None,
    help="Override velocity command activation threshold (set_x > threshold).",
)
parser.add_argument(
    "--height_active_threshold",
    type=float,
    default=None,
    help="Override height command activation threshold (set_x < threshold).",
)
parser.add_argument(
    "--height_delta_min",
    type=float,
    default=None,
    help="Override minimum height delta for base-height command.",
)
parser.add_argument(
    "--height_delta_max",
    type=float,
    default=None,
    help="Override maximum height delta for base-height command.",
)
parser.add_argument(
    "--base_height_target",
    type=float,
    default=None,
    help="Override base-height command target.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import yaml

import homieisaaclab  # noqa: F401
from homieisaaclab.env_wrappers import HomieVecEnvWrapper
from homieisaaclab.him_rl import HIMOnPolicyRunner
from homieisaaclab.tasks.manager_based.locomotion.velocity.config.g1_inspire import mdp as g1_mdp
from homieisaaclab.tasks.manager_based.locomotion.velocity.config.g1_inspire.flat_env_cfg import (
    HOMIERL_COMPAT_REWARD_WEIGHTS,
    apply_homierl_compat_reward_profile,
)
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg


def _to_dict(cfg_obj):
    if hasattr(cfg_obj, "to_dict"):
        return cfg_obj.to_dict()
    if isinstance(cfg_obj, dict):
        return cfg_obj
    raise TypeError(f"Unsupported cfg type: {type(cfg_obj)}")


def _dump_yaml(path: Path, payload) -> None:
    try:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(payload, f, sort_keys=False)
    except TypeError:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(str(payload), f, sort_keys=False)


def _build_env_snapshot(env_cfg, env) -> dict:
    """Build a lightweight env summary for logging to avoid huge YAML dumps."""
    sim_cfg = getattr(env_cfg, "sim", None)
    scene_cfg = getattr(env_cfg, "scene", None)
    return {
        "task": args_cli.task,
        "seed": getattr(env_cfg, "seed", None),
        "sim_device": getattr(sim_cfg, "device", None),
        "num_envs_cfg": getattr(scene_cfg, "num_envs", None),
        "episode_length_s": getattr(env_cfg, "episode_length_s", None),
        "decimation": getattr(env_cfg, "decimation", None),
        "num_envs_runtime": env.num_envs,
        "step_dt": float(getattr(env.unwrapped, "step_dt", 0.0)),
        "max_episode_length": int(getattr(env.unwrapped, "max_episode_length", -1)),
        "num_obs": env.num_obs,
        "num_privileged_obs": env.num_privileged_obs,
        "num_one_step_obs": env.num_one_step_obs,
        "num_one_step_critic_obs": env.num_one_step_privileged_obs,
        "num_actions": env.num_actions,
        "num_lower_dof": env.num_lower_dof,
        "num_robot_joints": len(env.joint_names),
    }


def _apply_homierl_compat(env_cfg, agent_cfg) -> None:
    """Adjust IsaacLab config toward HomieRL-style behavior for training/finetuning."""
    skip_groups = {
        token.strip().lower()
        for token in os.environ.get("HOMIE_COMPAT_SKIP", "").split(",")
        if token.strip()
    }

    if hasattr(agent_cfg, "clip_actions") and "clip" not in skip_groups:
        agent_cfg.clip_actions = 100.0

    actions_cfg = getattr(env_cfg, "actions", None)
    leg_action = getattr(actions_cfg, "leg_action", None) if actions_cfg is not None else None
    if leg_action is not None and "actions" not in skip_groups:
        if hasattr(leg_action, "randomize_joint_injection"):
            leg_action.randomize_joint_injection = False
        if hasattr(leg_action, "randomize_actuation_offset"):
            leg_action.randomize_actuation_offset = False
        if hasattr(leg_action, "delay"):
            leg_action.delay = False
        if hasattr(leg_action, "delay_max_steps"):
            leg_action.delay_max_steps = 0

    events_cfg = getattr(env_cfg, "events", None)
    if events_cfg is not None and "events" not in skip_groups:
        for field_name in ("physics_material", "payload_mass", "actuator_gains", "joint_friction", "push_robot"):
            if hasattr(events_cfg, field_name):
                setattr(events_cfg, field_name, None)

    # Align with Gym reset/termination semantics used in HomieRL.
    terminations_cfg = getattr(env_cfg, "terminations", None)
    if terminations_cfg is not None and "terminations" not in skip_groups:
        torso_contact = getattr(terminations_cfg, "torso_contact", None)
        if torso_contact is not None and hasattr(torso_contact, "params"):
            torso_contact.params["threshold"] = 10.0
            # Match HomieRL termination on current net contact force.
            torso_contact.func = g1_mdp.illegal_contact_current
        bad_orientation = getattr(terminations_cfg, "bad_orientation", None)
        if bad_orientation is not None and hasattr(bad_orientation, "params"):
            # Match HomieRL gravity termination: ||projected_gravity_xy|| > 0.8 => angle > asin(0.8).
            bad_orientation.params["limit_angle"] = 0.9272952180016122
        if hasattr(terminations_cfg, "root_height"):
            terminations_cfg.root_height = None

    rewards_cfg = getattr(env_cfg, "rewards", None)
    if rewards_cfg is not None and "rewards" not in skip_groups:
        skip_reward_terms = {
            token.strip()
            for token in os.environ.get("HOMIE_COMPAT_SKIP_REWARD_TERMS", "").split(",")
            if token.strip()
        }
        if not skip_reward_terms:
            apply_homierl_compat_reward_profile(rewards_cfg)
        else:
            for term_name, weight in HOMIERL_COMPAT_REWARD_WEIGHTS.items():
                if term_name in skip_reward_terms:
                    continue
                if hasattr(rewards_cfg, term_name):
                    getattr(rewards_cfg, term_name).weight = float(weight)
            if "termination_penalty" not in skip_reward_terms and hasattr(rewards_cfg, "termination_penalty"):
                rewards_cfg.termination_penalty.weight = 0.0
        missing_terms = [name for name in HOMIERL_COMPAT_REWARD_WEIGHTS if not hasattr(rewards_cfg, name)]
        if missing_terms:
            print(f"[WARN] Missing compat reward terms in env_cfg.rewards: {missing_terms}")
        # Keep strict HomieRL reward parity by default: keep extra custom terms disabled
        # unless the user explicitly overrides them via dedicated CLI arguments.
        for extra_term in ("world_lateral_drift", "heading_hold", "cadence_evenness"):
            if hasattr(rewards_cfg, extra_term):
                getattr(rewards_cfg, extra_term).weight = 0.0
        stand_still_term = getattr(rewards_cfg, "stand_still", None)
        if stand_still_term is not None:
            # Explicitly lock parity semantics for stand_still under compat.
            params = getattr(stand_still_term, "params", None)
            if params is None:
                params = {}
                stand_still_term.params = params
            if isinstance(params, dict):
                params["use_height_gate"] = True
                params["lin_vel_weight"] = 0.0
                params["yaw_vel_weight"] = 0.0

    observations_cfg = getattr(env_cfg, "observations", None)
    policy_obs_cfg = getattr(observations_cfg, "policy", None) if observations_cfg is not None else None
    if policy_obs_cfg is not None and hasattr(policy_obs_cfg, "enable_corruption") and "observations" not in skip_groups:
        policy_obs_cfg.enable_corruption = False

    scene_cfg = getattr(env_cfg, "scene", None)
    terrain_cfg = getattr(scene_cfg, "terrain", None) if scene_cfg is not None else None
    terrain_mat = getattr(terrain_cfg, "physics_material", None) if terrain_cfg is not None else None
    if terrain_mat is not None and "terrain" not in skip_groups:
        if hasattr(terrain_mat, "static_friction"):
            terrain_mat.static_friction = 1.0
        if hasattr(terrain_mat, "dynamic_friction"):
            terrain_mat.dynamic_friction = 1.0
        if hasattr(terrain_mat, "restitution"):
            terrain_mat.restitution = 0.0

    robot_cfg = getattr(scene_cfg, "robot", None) if scene_cfg is not None else None
    spawn_cfg = getattr(robot_cfg, "spawn", None) if robot_cfg is not None else None
    articulation_props = getattr(spawn_cfg, "articulation_props", None) if spawn_cfg is not None else None
    if articulation_props is not None and hasattr(articulation_props, "enabled_self_collisions") and "spawn" not in skip_groups:
        articulation_props.enabled_self_collisions = False


def _apply_command_overrides(env_cfg) -> None:
    commands_cfg = getattr(env_cfg, "commands", None)
    if commands_cfg is None:
        return
    vel_cfg = getattr(commands_cfg, "base_velocity", None)
    height_cfg = getattr(commands_cfg, "base_height", None)

    if vel_cfg is not None and args_cli.velocity_active_threshold is not None and hasattr(vel_cfg, "velocity_active_threshold"):
        vel_cfg.velocity_active_threshold = float(args_cli.velocity_active_threshold)
        print(f"[INFO] Overriding velocity_active_threshold to {vel_cfg.velocity_active_threshold}.")

    if height_cfg is not None:
        if args_cli.height_active_threshold is not None and hasattr(height_cfg, "height_active_threshold"):
            height_cfg.height_active_threshold = float(args_cli.height_active_threshold)
            print(f"[INFO] Overriding height_active_threshold to {height_cfg.height_active_threshold}.")
        if args_cli.base_height_target is not None and hasattr(height_cfg, "base_height_target"):
            height_cfg.base_height_target = float(args_cli.base_height_target)
            print(f"[INFO] Overriding base_height_target to {height_cfg.base_height_target}.")
        if (
            args_cli.height_delta_min is not None
            or args_cli.height_delta_max is not None
        ) and hasattr(height_cfg, "ranges") and hasattr(height_cfg.ranges, "height_delta"):
            cur_min, cur_max = height_cfg.ranges.height_delta
            new_min = float(cur_min if args_cli.height_delta_min is None else args_cli.height_delta_min)
            new_max = float(cur_max if args_cli.height_delta_max is None else args_cli.height_delta_max)
            if new_min > new_max:
                raise ValueError(f"Invalid height delta override: min {new_min} > max {new_max}")
            height_cfg.ranges.height_delta = (new_min, new_max)
            print(f"[INFO] Overriding height_delta range to {height_cfg.ranges.height_delta}.")


def _apply_episode_length_override(env_cfg) -> None:
    if args_cli.max_episode_length is None:
        return
    if args_cli.max_episode_length <= 0:
        raise ValueError(f"--max_episode_length must be > 0, got {args_cli.max_episode_length}")

    sim_cfg = getattr(env_cfg, "sim", None)
    sim_dt = float(getattr(sim_cfg, "dt", 0.0)) if sim_cfg is not None else 0.0
    decimation = int(getattr(env_cfg, "decimation", 1))
    step_dt = sim_dt * max(decimation, 1)
    if step_dt <= 0.0:
        raise ValueError(
            "Cannot infer step_dt from env cfg; please ensure sim.dt and decimation are set before "
            "using --max_episode_length."
        )

    env_cfg.episode_length_s = float(args_cli.max_episode_length) * step_dt
    print(
        "[INFO] Overriding episode length:"
        f" max_episode_length={args_cli.max_episode_length}, step_dt={step_dt:.4f},"
        f" episode_length_s={env_cfg.episode_length_s:.3f}"
    )


def _set_self_collision(env_cfg, enabled: bool) -> None:
    scene_cfg = getattr(env_cfg, "scene", None)
    robot_cfg = getattr(scene_cfg, "robot", None) if scene_cfg is not None else None
    spawn_cfg = getattr(robot_cfg, "spawn", None) if robot_cfg is not None else None
    if spawn_cfg is None:
        print("[WARN] Robot spawn config not found; self-collision override ignored.")
        return
    changed = False
    if hasattr(spawn_cfg, "self_collision"):
        spawn_cfg.self_collision = bool(enabled)
        changed = True
    articulation_props = getattr(spawn_cfg, "articulation_props", None)
    if articulation_props is not None and hasattr(articulation_props, "enabled_self_collisions"):
        articulation_props.enabled_self_collisions = bool(enabled)
        changed = True
    if changed:
        print(f"[INFO] Self-collision set to {enabled}.")
    else:
        print("[WARN] No self-collision fields found on spawn config; override ignored.")


def _log_squat_reward_snapshot(env_cfg) -> None:
    rewards_cfg = getattr(env_cfg, "rewards", None)
    if rewards_cfg is None:
        return

    term_names = (
        "tracking_base_height",
        "deviation_hip_joint",
        "deviation_ankle_joint",
        "deviation_knee_joint",
        "feet_clearance",
        "feet_distance_lateral",
        "knee_distance_lateral",
        "no_fly",
        "stand_still",
        "anti_stall",
    )
    parts = []
    for term_name in term_names:
        term = getattr(rewards_cfg, term_name, None)
        if term is None:
            continue
        parts.append(f"{term_name}={getattr(term, 'weight', 'NA')}")
    if parts:
        print("[INFO] Reward snapshot (squat/locomotion): " + ", ".join(parts))

    stand_still_term = getattr(rewards_cfg, "stand_still", None)
    if stand_still_term is not None:
        params = getattr(stand_still_term, "params", None)
        if isinstance(params, dict):
            print(
                "[INFO] stand_still params:"
                f" use_height_gate={params.get('use_height_gate', 'default')},"
                f" lin_vel_weight={params.get('lin_vel_weight', 'default')},"
                f" yaw_vel_weight={params.get('yaw_vel_weight', 'default')}"
            )


def main() -> None:
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    agent_cfg = load_cfg_from_registry(args_cli.task, "homie_him_runner_cfg_entry_point")

    if args_cli.seed is not None:
        agent_cfg.seed = args_cli.seed
    if args_cli.run_name:
        agent_cfg.runner.run_name = args_cli.run_name
    if args_cli.logger is not None:
        agent_cfg.runner.logger = args_cli.logger
    if args_cli.max_iterations is not None:
        agent_cfg.runner.max_iterations = args_cli.max_iterations
    if args_cli.learning_rate is not None:
        agent_cfg.algorithm.learning_rate = float(args_cli.learning_rate)
    if args_cli.schedule is not None:
        agent_cfg.algorithm.schedule = args_cli.schedule
    if args_cli.desired_kl is not None:
        agent_cfg.algorithm.desired_kl = float(args_cli.desired_kl)
    if args_cli.symmetry_scale is not None:
        agent_cfg.algorithm.symmetry_scale = float(args_cli.symmetry_scale)
    if args_cli.num_steps_per_env is not None:
        agent_cfg.runner.num_steps_per_env = int(args_cli.num_steps_per_env)
    if args_cli.disable_flip:
        agent_cfg.algorithm.use_flip = False

    if args_cli.homierl_compat:
        _apply_homierl_compat(env_cfg, agent_cfg)
        print("[INFO] Applied HomieRL compatibility settings for training.")

    _apply_episode_length_override(env_cfg)
    _apply_command_overrides(env_cfg)

    # Single-mode training policy: strict HomieRL command gating only.
    try:
        vel_cfg = getattr(getattr(env_cfg, "commands", None), "base_velocity", None)
        height_cfg = getattr(getattr(env_cfg, "commands", None), "base_height", None)
        vel_thr = getattr(vel_cfg, "velocity_active_threshold", None)
        h_thr = getattr(height_cfg, "height_active_threshold", None)
        vx_rng = getattr(getattr(vel_cfg, "ranges", None), "lin_vel_x", None)
        vy_rng = getattr(getattr(vel_cfg, "ranges", None), "lin_vel_y", None)
        yaw_rng = getattr(getattr(vel_cfg, "ranges", None), "ang_vel_z", None)
        h_rng = getattr(getattr(height_cfg, "ranges", None), "height_delta", None)
        print(
            "[INFO] Command sampling policy: strict HomieRL gating "
            f"(set_x~U[0,1], vel: set_x>{vel_thr}, height: set_x<{h_thr}). "
            f"Ranges vx={vx_rng}, vy={vy_rng}, yaw={yaw_rng}, height_delta={h_rng}."
        )
    except Exception:
        print("[WARN] Unable to print strict command sampling summary from env config.")

    if args_cli.enable_self_collision:
        _set_self_collision(env_cfg, enabled=True)

    if args_cli.clip_actions is not None:
        agent_cfg.clip_actions = float(args_cli.clip_actions)
        print(f"[INFO] Overriding clip_actions to {agent_cfg.clip_actions}.")

    if args_cli.homierl_compat and args_cli.anti_stall_weight is None:
        rewards_cfg = getattr(env_cfg, "rewards", None)
        if rewards_cfg is None or not hasattr(rewards_cfg, "anti_stall"):
            print("[WARN] anti_stall term not found in env_cfg.rewards; compat anti-stall default skipped.")
        else:
            rewards_cfg.anti_stall.weight = -0.8
            print("[INFO] Applying HomieRL-compat anti_stall default weight: -0.8")

    if args_cli.anti_stall_weight is not None:
        rewards_cfg = getattr(env_cfg, "rewards", None)
        if rewards_cfg is None or not hasattr(rewards_cfg, "anti_stall"):
            print("[WARN] anti_stall term not found in env_cfg.rewards; --anti_stall_weight ignored.")
        else:
            rewards_cfg.anti_stall.weight = float(args_cli.anti_stall_weight)
            print(f"[INFO] Overriding anti_stall reward weight to {rewards_cfg.anti_stall.weight}.")
    if args_cli.self_collision_weight is not None:
        rewards_cfg = getattr(env_cfg, "rewards", None)
        if rewards_cfg is None or not hasattr(rewards_cfg, "leg_self_collision"):
            print("[WARN] leg_self_collision term not found in env_cfg.rewards; --self_collision_weight ignored.")
        else:
            rewards_cfg.leg_self_collision.weight = float(args_cli.self_collision_weight)
            print(f"[INFO] Overriding leg_self_collision reward weight to {rewards_cfg.leg_self_collision.weight}.")
    if args_cli.world_lateral_drift_weight is not None:
        rewards_cfg = getattr(env_cfg, "rewards", None)
        if rewards_cfg is None or not hasattr(rewards_cfg, "world_lateral_drift"):
            print("[WARN] world_lateral_drift term not found in env_cfg.rewards; --world_lateral_drift_weight ignored.")
        else:
            rewards_cfg.world_lateral_drift.weight = float(args_cli.world_lateral_drift_weight)
            print(
                f"[INFO] Overriding world_lateral_drift reward weight to {rewards_cfg.world_lateral_drift.weight}."
            )
    if args_cli.heading_hold_weight is not None:
        rewards_cfg = getattr(env_cfg, "rewards", None)
        if rewards_cfg is None or not hasattr(rewards_cfg, "heading_hold"):
            print("[WARN] heading_hold term not found in env_cfg.rewards; --heading_hold_weight ignored.")
        else:
            rewards_cfg.heading_hold.weight = float(args_cli.heading_hold_weight)
            print(f"[INFO] Overriding heading_hold reward weight to {rewards_cfg.heading_hold.weight}.")
    if args_cli.cadence_evenness_weight is not None:
        rewards_cfg = getattr(env_cfg, "rewards", None)
        if rewards_cfg is None or not hasattr(rewards_cfg, "cadence_evenness"):
            print("[WARN] cadence_evenness term not found in env_cfg.rewards; --cadence_evenness_weight ignored.")
        else:
            rewards_cfg.cadence_evenness.weight = float(args_cli.cadence_evenness_weight)
            print(f"[INFO] Overriding cadence_evenness reward weight to {rewards_cfg.cadence_evenness.weight}.")

    _log_squat_reward_snapshot(env_cfg)

    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    agent_cfg.device = env_cfg.sim.device

    project_root = Path(__file__).resolve().parents[2]
    log_root = project_root / "logs" / "him_rsl" / agent_cfg.runner.experiment_name
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = timestamp if not agent_cfg.runner.run_name else f"{timestamp}_{agent_cfg.runner.run_name}"
    log_dir = log_root / run_name
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(log_dir / "params", exist_ok=True)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = HomieVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(
        "[INFO] HOMIE wrapper:"
        f" obs={env.num_obs}, privileged={env.num_privileged_obs}, one_step_obs={env.num_one_step_obs},"
        f" one_step_critic={env.num_one_step_privileged_obs}, actions={env.num_actions}, dof={len(env.joint_names)},"
        f" step_dt={env.unwrapped.step_dt:.4f}, max_episode_length={env.max_episode_length}"
    )
    if env.max_episode_length < 800:
        print(
            "[WARN] max_episode_length is lower than expected for HomieRL parity. "
            f"Got {env.max_episode_length}, expected around 1000 (episode_length_s=20, step_dt=0.02)."
        )

    print("[INFO] Writing run configs...")
    train_cfg_dict = _to_dict(agent_cfg)
    _dump_yaml(log_dir / "params" / "agent.yaml", train_cfg_dict)
    _dump_yaml(log_dir / "params" / "env.yaml", _build_env_snapshot(env_cfg, env))
    print("[INFO] Config dump complete.")

    print("[INFO] Building HIM runner...")
    runner = HIMOnPolicyRunner(env, train_cfg_dict, log_dir=str(log_dir), device=agent_cfg.device)
    print("[INFO] HIM runner ready. Starting training loop...")
    if args_cli.checkpoint:
        print(f"[INFO] Resuming from checkpoint: {args_cli.checkpoint}")
        runner.load(args_cli.checkpoint)

    runner.learn(
        num_learning_iterations=int(agent_cfg.runner.max_iterations),
        init_at_random_ep_len=not args_cli.no_init_random_ep_len,
    )
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
