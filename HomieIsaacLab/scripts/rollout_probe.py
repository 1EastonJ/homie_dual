"""Phase-1 rollout probe for IsaacLab.

This script runs black-box environment-step rollouts (no policy training) and logs
state/control traces for Gym-vs-Lab parity checks.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="IsaacLab rollout probe")
parser.add_argument("--task", type=str, default="Homie-Velocity-Flat-G1Inspire-v0")
parser.add_argument("--suite", type=str, default="basic", choices=["basic", "zero", "single_pos", "single_neg"])
parser.add_argument("--duration_s", type=float, default=1.0)
parser.add_argument("--num_steps", type=int, default=-1)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--single_joint", type=str, default="left_hip_pitch_joint")
parser.add_argument("--single_value", type=float, default=0.2)
parser.add_argument("--cmd_lin_x", type=float, default=0.0)
parser.add_argument("--cmd_lin_y", type=float, default=0.0)
parser.add_argument("--cmd_yaw", type=float, default=0.0)
parser.add_argument("--cmd_height", type=float, default=0.74)
parser.add_argument("--out_dir", type=str, default="/tmp/homie_rollout_compare/lab")
parser.add_argument("--dump_init_state", action="store_true", default=False)
parser.add_argument("--init_state_path", type=str, default="/tmp/init_state.npz")
parser.add_argument("--load_init_state", type=str, default="")
parser.add_argument("--keep_running_on_done", action="store_true", default=False)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--homierl_compat", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch

import homieisaaclab  # noqa: F401
from homieisaaclab.tasks.manager_based.locomotion.velocity.config.g1_inspire.flat_env_cfg import (
    HOMIERL_COMPAT_REWARD_WEIGHTS,
    apply_homierl_compat_reward_profile,
)
from isaaclab.utils.math import euler_xyz_from_quat
from isaaclab_tasks.utils import parse_env_cfg

REWARD_TERM_CSV_KEYS = (
    "tracking_x_vel",
    "tracking_y_vel",
    "tracking_ang_vel",
    "tracking_base_height",
    "action_vanish",
)


def _select_profiles(suite: str) -> list[str]:
    if suite == "basic":
        return ["zero", "single_pos", "single_neg"]
    return [suite]


def _summarize_vector(values: np.ndarray) -> dict:
    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "nonzero_count": int(np.count_nonzero(values)),
    }


def _apply_deterministic_cfg(env_cfg) -> None:
    env_cfg.seed = int(args_cli.seed)

    # Fixed command values.
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (args_cli.cmd_lin_x, args_cli.cmd_lin_x)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (args_cli.cmd_lin_y, args_cli.cmd_lin_y)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (args_cli.cmd_yaw, args_cli.cmd_yaw)
    env_cfg.commands.base_velocity.velocity_active_threshold = -1.0

    env_cfg.commands.base_height.base_height_target = float(args_cli.cmd_height)
    env_cfg.commands.base_height.ranges.height_delta = (0.0, 0.0)
    env_cfg.commands.base_height.height_active_threshold = 2.0

    # Disable action randomization / delay.
    leg_action = env_cfg.actions.leg_action
    leg_action.randomize_joint_injection = False
    leg_action.randomize_actuation_offset = False
    leg_action.delay = False
    leg_action.delay_max_steps = 0
    leg_action.init_upper_ratio = 0.0

    # Disable observation corruption.
    env_cfg.observations.policy.enable_corruption = False

    # Disable startup/interval randomizations.
    events_cfg = env_cfg.events
    for field_name in ("physics_material", "payload_mass", "actuator_gains", "joint_friction", "push_robot"):
        if hasattr(events_cfg, field_name):
            setattr(events_cfg, field_name, None)

    # Deterministic reset state.
    if hasattr(events_cfg, "reset_base") and events_cfg.reset_base is not None:
        events_cfg.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
        events_cfg.reset_base.params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
    if hasattr(events_cfg, "reset_robot_joints") and events_cfg.reset_robot_joints is not None:
        events_cfg.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        events_cfg.reset_robot_joints.params["position_offset_range"] = (0.0, 0.0)
        events_cfg.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)

    # Disable action curriculum for this probe.
    if hasattr(env_cfg, "curriculum") and hasattr(env_cfg.curriculum, "action_curriculum"):
        env_cfg.curriculum.action_curriculum = None

    if args_cli.homierl_compat:
        terminations_cfg = getattr(env_cfg, "terminations", None)
        if terminations_cfg is not None:
            torso_contact = getattr(terminations_cfg, "torso_contact", None)
            if torso_contact is not None and hasattr(torso_contact, "params"):
                torso_contact.params["threshold"] = 10.0
            if hasattr(terminations_cfg, "root_height"):
                terminations_cfg.root_height = None

        rewards_cfg = getattr(env_cfg, "rewards", None)
        if rewards_cfg is not None:
            apply_homierl_compat_reward_profile(rewards_cfg)
            missing_terms = [name for name in HOMIERL_COMPAT_REWARD_WEIGHTS if not hasattr(rewards_cfg, name)]
            if missing_terms:
                print(f"[WARN] Missing compat reward terms in env_cfg.rewards: {missing_terms}")


def _read_init_state(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        required = (
            "root_pos",
            "root_quat",
            "root_lin_vel_w",
            "root_ang_vel_w",
            "q",
            "qd",
            "joint_names",
        )
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"init_state missing keys: {missing}")
        state = {
            "root_pos": np.asarray(data["root_pos"], dtype=np.float32).reshape(3),
            "root_quat": np.asarray(data["root_quat"], dtype=np.float32).reshape(4),
            "root_lin_vel_w": np.asarray(data["root_lin_vel_w"], dtype=np.float32).reshape(3),
            "root_ang_vel_w": np.asarray(data["root_ang_vel_w"], dtype=np.float32).reshape(3),
            "q": np.asarray(data["q"], dtype=np.float32).reshape(-1),
            "qd": np.asarray(data["qd"], dtype=np.float32).reshape(-1),
            "joint_names": [str(x) for x in data["joint_names"].tolist()],
        }
    if len(state["joint_names"]) != len(state["q"]) or len(state["q"]) != len(state["qd"]):
        raise ValueError(
            "init_state joint_names/q/qd size mismatch: "
            f"{len(state['joint_names'])}, {len(state['q'])}, {len(state['qd'])}"
        )
    return state


def _map_joint_vector_by_name(source_names: list[str], source_values: np.ndarray, target_names: list[str]) -> np.ndarray:
    source_map = {name: i for i, name in enumerate(source_names)}
    missing = [name for name in target_names if name not in source_map]
    if missing:
        raise ValueError(f"init_state missing target joints: {missing}")
    target = np.zeros((len(target_names),), dtype=np.float32)
    for idx, name in enumerate(target_names):
        target[idx] = float(source_values[source_map[name]])
    return target


def _get_root_lin_vel_w(robot) -> torch.Tensor:
    if hasattr(robot.data, "root_lin_vel_w"):
        return robot.data.root_lin_vel_w[0, :3]
    if hasattr(robot.data, "root_state_w"):
        return robot.data.root_state_w[0, 7:10]
    raise AttributeError("Could not read root_lin_vel_w/root_state_w from robot.data")


def _get_root_ang_vel_w(robot) -> torch.Tensor:
    if hasattr(robot.data, "root_ang_vel_w"):
        return robot.data.root_ang_vel_w[0, :3]
    if hasattr(robot.data, "root_state_w"):
        return robot.data.root_state_w[0, 10:13]
    raise AttributeError("Could not read root_ang_vel_w/root_state_w from robot.data")


def _dump_init_state(robot, dump_path: Path) -> None:
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dump_path,
        root_pos=robot.data.root_pos_w[0, :3].detach().cpu().numpy().astype(np.float32),
        root_quat=robot.data.root_quat_w[0, :4].detach().cpu().numpy().astype(np.float32),
        root_lin_vel_w=_get_root_lin_vel_w(robot).detach().cpu().numpy().astype(np.float32),
        root_ang_vel_w=_get_root_ang_vel_w(robot).detach().cpu().numpy().astype(np.float32),
        q=robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float32),
        qd=robot.data.joint_vel[0].detach().cpu().numpy().astype(np.float32),
        joint_names=np.asarray(list(robot.joint_names), dtype=np.str_),
    )
    print(f"[INFO] dumped init_state to {dump_path}")


def _call_write_with_env_ids(write_fn, *args, env_ids: torch.Tensor) -> None:
    try:
        write_fn(*args, env_ids=env_ids)
        return
    except TypeError:
        pass
    try:
        write_fn(*args, env_ids)
        return
    except TypeError:
        pass
    write_fn(*args)


def _write_root_state_to_sim(robot, root_state_w: torch.Tensor, env_ids: torch.Tensor) -> None:
    if hasattr(robot, "write_root_state_to_sim"):
        _call_write_with_env_ids(robot.write_root_state_to_sim, root_state_w, env_ids=env_ids)
        return

    root_pose_w = root_state_w[:, 0:7]
    root_vel_w = root_state_w[:, 7:13]
    if hasattr(robot, "write_root_pose_to_sim"):
        _call_write_with_env_ids(robot.write_root_pose_to_sim, root_pose_w, env_ids=env_ids)
    elif hasattr(robot, "write_root_link_state_to_sim"):
        _call_write_with_env_ids(robot.write_root_link_state_to_sim, root_state_w, env_ids=env_ids)
        return
    else:
        raise AttributeError("No supported root-state write method found on robot articulation.")
    if hasattr(robot, "write_root_velocity_to_sim"):
        _call_write_with_env_ids(robot.write_root_velocity_to_sim, root_vel_w, env_ids=env_ids)
    else:
        raise AttributeError("No supported root-velocity write method found on robot articulation.")


def _snapshot_episode_reward_sums(env_unwrapped, reward_term_names: list[str]) -> np.ndarray:
    episode_sums = getattr(env_unwrapped.reward_manager, "_episode_sums", {})
    values = []
    for name in reward_term_names:
        term_sum = episode_sums.get(name, None)
        if term_sum is None:
            values.append(np.nan)
        else:
            values.append(float(term_sum[0].item()))
    return np.asarray(values, dtype=np.float64)


def _apply_init_state(env_unwrapped, robot, init_state: dict) -> None:
    target_joint_names = list(robot.joint_names)
    q_target = _map_joint_vector_by_name(init_state["joint_names"], init_state["q"], target_joint_names)
    qd_target = _map_joint_vector_by_name(init_state["joint_names"], init_state["qd"], target_joint_names)

    device = env_unwrapped.device
    num_envs = env_unwrapped.num_envs
    env_ids = torch.arange(num_envs, device=device, dtype=torch.long)
    dtype = robot.data.joint_pos.dtype

    root_pos = torch.as_tensor(init_state["root_pos"], device=device, dtype=dtype)
    root_quat = torch.as_tensor(init_state["root_quat"], device=device, dtype=dtype)
    root_lin_vel = torch.as_tensor(init_state["root_lin_vel_w"], device=device, dtype=dtype)
    root_ang_vel = torch.as_tensor(init_state["root_ang_vel_w"], device=device, dtype=dtype)
    q_t = torch.as_tensor(q_target, device=device, dtype=dtype)
    qd_t = torch.as_tensor(qd_target, device=device, dtype=dtype)

    root_state_w = torch.cat((root_pos, root_quat, root_lin_vel, root_ang_vel), dim=0).unsqueeze(0).repeat(num_envs, 1)
    joint_pos = q_t.unsqueeze(0).repeat(num_envs, 1)
    joint_vel = qd_t.unsqueeze(0).repeat(num_envs, 1)

    _write_root_state_to_sim(robot, root_state_w, env_ids)
    _call_write_with_env_ids(robot.write_joint_state_to_sim, joint_pos, joint_vel, env_ids=env_ids)


def _run_profile(
    env,
    profile: str,
    run_dir: Path,
    probe_joint_name: str,
    probe_joint_index: int,
    probe_joint_global_index: int,
    init_state_data: dict | None,
    init_state_load_path: Path | None,
    init_state_dump_path: Path | None,
) -> dict:
    env.reset()
    env_unwrapped = env.unwrapped
    robot = env_unwrapped.scene["robot"]
    action_manager = env_unwrapped.action_manager
    command_manager = env_unwrapped.command_manager
    action_term = action_manager._terms["leg_action"]
    lower_action_names = list(action_term.leg_joint_names)
    if init_state_data is not None:
        _apply_init_state(env_unwrapped, robot, init_state_data)
        init_state_source = "loaded_init_state"
    else:
        init_state_source = "reset_default"
    if init_state_dump_path is not None:
        _dump_init_state(robot, init_state_dump_path)

    control_dt = float(env_unwrapped.step_dt)
    sim_dt = float(env_unwrapped.physics_dt)
    decimation = int(env_unwrapped.cfg.decimation)
    steps_target = args_cli.num_steps if args_cli.num_steps > 0 else max(1, int(np.ceil(args_cli.duration_s / control_dt)))

    action_dim = int(action_manager.total_action_dim)
    actions = torch.zeros((env_unwrapped.num_envs, action_dim), device=env_unwrapped.device, dtype=torch.float32)
    if profile == "single_pos":
        actions[:, probe_joint_index] = float(abs(args_cli.single_value))
    elif profile == "single_neg":
        actions[:, probe_joint_index] = float(-abs(args_cli.single_value))

    desired_cmd = np.array([args_cli.cmd_lin_x, args_cli.cmd_lin_y, args_cli.cmd_yaw, args_cli.cmd_height], dtype=np.float64)
    drift_warn_count = 0
    reward_term_names = list(getattr(env_unwrapped.reward_manager, "_term_names", []))

    # Determine final control semantics.
    actuator_models = {name: type(act).__name__ for name, act in robot.actuators.items()}
    all_implicit = all(getattr(act, "is_implicit_model", False) for act in robot.actuators.values())
    control_mode = str(getattr(action_term, "control_mode", "unknown"))

    mixed_lower_indices_global = None
    if control_mode == "mixed_lower_torque_upper_position":
        joint_names_global = list(robot.joint_names)
        mixed_lower_indices_global = [joint_names_global.index(name) for name in lower_action_names]
        actuation_mode = control_mode
        final_semantics = "lower:robot.data.applied_torque, upper:robot.data.joint_pos_target"
    elif all_implicit:
        actuation_mode = "position_target_implicit_pd"
        final_semantics = "robot.data.joint_pos_target"
    else:
        actuation_mode = "non_implicit_or_mixed"
        final_semantics = "robot.data.applied_torque"

    rows = []
    q_series = []
    qd_series = []
    raw_action_series = []
    final_ctrl_series = []
    base_lin_vel_series = []
    base_ang_vel_series = []
    reward_series = []
    done_series = []
    cmd_series = []
    tau_pd_lower_series = []
    tau_preclip_lower_series = []
    tau_applied_lower_series = []
    tau_limit_lower_series = []
    q_des_lower_series = []
    reward_term_series = []

    for step_idx in range(steps_target):
        reward_terms_before = _snapshot_episode_reward_sums(env_unwrapped, reward_term_names)
        _, reward, terminated, truncated, _ = env.step(actions)
        done_native = bool((terminated[0] | truncated[0]).item())
        reward_terms_after = _snapshot_episode_reward_sums(env_unwrapped, reward_term_names)
        if done_native:
            reward_terms_step = np.full((len(reward_term_names),), np.nan, dtype=np.float32)
        else:
            reward_terms_step = (reward_terms_after - reward_terms_before).astype(np.float32)

        cmd_vel = command_manager.get_command("base_velocity")[0, :3].detach().cpu().numpy().copy()
        cmd_height = float(command_manager.get_command("base_height")[0, 0].item())
        cmd_obs = np.array([cmd_vel[0], cmd_vel[1], cmd_vel[2], cmd_height], dtype=np.float64)
        if np.max(np.abs(cmd_obs - desired_cmd)) > 1e-6 and drift_warn_count < 5:
            print(
                f"[WARN] command drift detected ({profile}) step={step_idx}:"
                f" observed={cmd_obs.tolist()} desired={desired_cmd.tolist()}"
            )
            drift_warn_count += 1

        t = step_idx * control_dt
        base_height = float(robot.data.root_pos_w[0, 2].item())
        roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w[0:1])
        roll_f = float(roll[0].item())
        pitch_f = float(pitch[0].item())
        base_lin_vel = robot.data.root_lin_vel_b[0, :3].detach().cpu().numpy().copy()
        base_ang_vel = robot.data.root_ang_vel_b[0, :3].detach().cpu().numpy().copy()
        q = robot.data.joint_pos[0].detach().cpu().numpy().copy()
        qd = robot.data.joint_vel[0].detach().cpu().numpy().copy()
        raw = actions[0].detach().cpu().numpy().copy()
        if mixed_lower_indices_global is not None:
            final_ctrl = robot.data.joint_pos_target[0].detach().cpu().numpy().copy()
            applied_torque = robot.data.applied_torque[0].detach().cpu().numpy().copy()
            final_ctrl[mixed_lower_indices_global] = applied_torque[mixed_lower_indices_global]
            tau_pd_lower = action_term.lower_tau_pd[0].detach().cpu().numpy().copy()
            tau_preclip_lower = action_term.lower_tau_preclip[0].detach().cpu().numpy().copy()
            tau_limit_lower = action_term.lower_tau_limit[0].detach().cpu().numpy().copy()
            q_des_lower = action_term.lower_pos_target[0].detach().cpu().numpy().copy()
            tau_applied_lower = applied_torque[mixed_lower_indices_global].copy()
        elif all_implicit:
            final_ctrl = robot.data.joint_pos_target[0].detach().cpu().numpy().copy()
            lower_dim = len(lower_action_names)
            tau_pd_lower = np.full((lower_dim,), np.nan, dtype=np.float32)
            tau_preclip_lower = np.full((lower_dim,), np.nan, dtype=np.float32)
            tau_limit_lower = np.full((lower_dim,), np.nan, dtype=np.float32)
            q_des_lower = np.full((lower_dim,), np.nan, dtype=np.float32)
            tau_applied_lower = np.full((lower_dim,), np.nan, dtype=np.float32)
        else:
            final_ctrl = robot.data.applied_torque[0].detach().cpu().numpy().copy()
            lower_dim = len(lower_action_names)
            tau_pd_lower = np.full((lower_dim,), np.nan, dtype=np.float32)
            tau_preclip_lower = np.full((lower_dim,), np.nan, dtype=np.float32)
            tau_limit_lower = np.full((lower_dim,), np.nan, dtype=np.float32)
            q_des_lower = np.full((lower_dim,), np.nan, dtype=np.float32)
            tau_applied_lower = np.full((lower_dim,), np.nan, dtype=np.float32)

        row = {
            "step": int(step_idx),
            "t": float(t),
            "control_dt": float(control_dt),
            "base_height": base_height,
            "roll": roll_f,
            "pitch": pitch_f,
            "base_lin_vel_x": float(base_lin_vel[0]),
            "base_lin_vel_y": float(base_lin_vel[1]),
            "base_lin_vel_z": float(base_lin_vel[2]),
            "base_ang_vel_x": float(base_ang_vel[0]),
            "base_ang_vel_y": float(base_ang_vel[1]),
            "base_ang_vel_z": float(base_ang_vel[2]),
            "reward": float(reward[0].item()),
            "done_native": int(done_native),
            "cmd_lin_x": float(cmd_obs[0]),
            "cmd_lin_y": float(cmd_obs[1]),
            "cmd_yaw": float(cmd_obs[2]),
            "cmd_height": float(cmd_obs[3]),
            "probe_joint_name": probe_joint_name,
            "probe_joint_index": int(probe_joint_index),
            "probe_joint_global_index": int(probe_joint_global_index),
            "probe_joint_q": float(q[probe_joint_global_index]),
            "probe_joint_qd": float(qd[probe_joint_global_index]),
            "probe_raw_action": float(raw[probe_joint_index]),
            "probe_final_applied_control": float(final_ctrl[probe_joint_global_index]),
            "probe_q_des_lower": float(q_des_lower[probe_joint_index]),
            "probe_tau_pd": float(tau_pd_lower[probe_joint_index]),
            "probe_tau_preclip": float(tau_preclip_lower[probe_joint_index]),
            "probe_tau_applied": float(tau_applied_lower[probe_joint_index]),
            "probe_tau_limit": float(tau_limit_lower[probe_joint_index]),
        }
        for term_name in REWARD_TERM_CSV_KEYS:
            if term_name in reward_term_names:
                row[f"rew_term_{term_name}"] = float(reward_terms_step[reward_term_names.index(term_name)])
        rows.append(row)

        q_series.append(q)
        qd_series.append(qd)
        raw_action_series.append(raw)
        final_ctrl_series.append(final_ctrl)
        base_lin_vel_series.append(base_lin_vel)
        base_ang_vel_series.append(base_ang_vel)
        reward_series.append(float(reward[0].item()))
        done_series.append(int(done_native))
        cmd_series.append(cmd_obs)
        tau_pd_lower_series.append(tau_pd_lower)
        tau_preclip_lower_series.append(tau_preclip_lower)
        tau_applied_lower_series.append(tau_applied_lower)
        tau_limit_lower_series.append(tau_limit_lower)
        q_des_lower_series.append(q_des_lower)
        reward_term_series.append(reward_terms_step)

        if done_native and not args_cli.keep_running_on_done:
            print(f"[INFO] {profile}: done detected at step={step_idx}, stopping this profile.")
            break

    profile_dir = run_dir / profile
    profile_dir.mkdir(parents=True, exist_ok=True)

    joint_names = list(robot.joint_names)
    action_names = list(lower_action_names)

    joint_stiffness = robot.data.joint_stiffness[0].detach().cpu().numpy().copy()
    joint_damping = robot.data.joint_damping[0].detach().cpu().numpy().copy()

    urdf_path = None
    if hasattr(env_unwrapped.cfg.scene.robot, "spawn") and hasattr(env_unwrapped.cfg.scene.robot.spawn, "asset_path"):
        urdf_path = str(env_unwrapped.cfg.scene.robot.spawn.asset_path)

    meta = {
        "engine": "isaaclab",
        "task": args_cli.task,
        "profile": profile,
        "seed": int(args_cli.seed),
        "num_envs": int(env_unwrapped.num_envs),
        "duration_s_requested": float(args_cli.duration_s),
        "duration_s_actual": float(len(rows) * control_dt),
        "num_steps": int(len(rows)),
        "sim_dt": sim_dt,
        "decimation": decimation,
        "control_dt": control_dt,
        "urdf_path": urdf_path,
        "joint_names": joint_names,
        "action_names": action_names,
        "probe_joint_name": probe_joint_name,
        "probe_joint_index": int(probe_joint_index),
        "probe_joint_global_index": int(probe_joint_global_index),
        "actuation_mode": actuation_mode,
        "actuator_models": actuator_models,
        "final_applied_control_semantics": final_semantics,
        "lower_joint_names": lower_action_names,
        "lower_joint_global_indices": mixed_lower_indices_global,
        "init_state_source": init_state_source,
        "init_state_load_path": str(init_state_load_path) if init_state_load_path is not None else None,
        "init_state_dump_path": str(init_state_dump_path) if init_state_dump_path is not None else None,
        "kp_summary": _summarize_vector(joint_stiffness),
        "kd_summary": _summarize_vector(joint_damping),
        "reward_terms_names": reward_term_names,
    }
    with open(profile_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)

    csv_fields = list(rows[0].keys()) if rows else []
    with open(profile_dir / "trace.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(rows)

    np.savez_compressed(
        profile_dir / "trace.npz",
        q=np.asarray(q_series, dtype=np.float32),
        qd=np.asarray(qd_series, dtype=np.float32),
        raw_action=np.asarray(raw_action_series, dtype=np.float32),
        final_applied_control=np.asarray(final_ctrl_series, dtype=np.float32),
        base_lin_vel=np.asarray(base_lin_vel_series, dtype=np.float32),
        base_ang_vel=np.asarray(base_ang_vel_series, dtype=np.float32),
        reward=np.asarray(reward_series, dtype=np.float32),
        done_native=np.asarray(done_series, dtype=np.int32),
        command=np.asarray(cmd_series, dtype=np.float32),
        q_des_lower=np.asarray(q_des_lower_series, dtype=np.float32),
        tau_pd_lower=np.asarray(tau_pd_lower_series, dtype=np.float32),
        tau_preclip_lower=np.asarray(tau_preclip_lower_series, dtype=np.float32),
        tau_applied_lower=np.asarray(tau_applied_lower_series, dtype=np.float32),
        tau_limit_lower=np.asarray(tau_limit_lower_series, dtype=np.float32),
        reward_terms=np.asarray(reward_term_series, dtype=np.float32),
    )

    print(f"[INFO] {profile}: wrote {profile_dir / 'meta.json'}")
    print(f"[INFO] {profile}: wrote {profile_dir / 'trace.csv'}")
    print(f"[INFO] {profile}: wrote {profile_dir / 'trace.npz'}")

    done_within_first_20 = any(r["done_native"] for r in rows[:20])
    return {"profile": profile, "steps": len(rows), "done_within_first_20": done_within_first_20}


def main() -> None:
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    if args_cli.disable_fabric:
        env_cfg.sim.use_fabric = False
    _apply_deterministic_cfg(env_cfg)
    if args_cli.homierl_compat:
        print("[INFO] Applied HomieRL compatibility reward/termination profile for probe.")

    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    env_unwrapped = env.unwrapped
    action_term = env_unwrapped.action_manager._terms["leg_action"]
    action_names = list(action_term.leg_joint_names)
    init_state_data = None
    init_state_load_path = None
    if args_cli.load_init_state:
        init_state_load_path = Path(args_cli.load_init_state).expanduser().resolve()
        init_state_data = _read_init_state(init_state_load_path)
    init_state_dump_path = None
    if args_cli.dump_init_state:
        init_state_dump_path = Path(args_cli.init_state_path).expanduser().resolve()

    if args_cli.single_joint not in action_names:
        raise ValueError(
            f"single_joint '{args_cli.single_joint}' is not in IsaacLab action names: {action_names}"
        )
    probe_joint_name = args_cli.single_joint
    probe_joint_index = action_names.index(args_cli.single_joint)
    probe_joint_global_index = list(env_unwrapped.scene["robot"].joint_names).index(args_cli.single_joint)

    profiles = _select_profiles(args_cli.suite)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args_cli.out_dir).expanduser().resolve() / f"lab_probe_{timestamp}_seed{args_cli.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[INFO] IsaacLab rollout probe start: suite={args_cli.suite}, profiles={profiles}, "
        f"seed={args_cli.seed}, num_envs={args_cli.num_envs}, out_dir={run_dir}"
    )
    print(f"[INFO] Probe joint: name={probe_joint_name}, action_index={probe_joint_index}")
    if init_state_load_path is not None:
        print(f"[INFO] Loading init_state from {init_state_load_path}")
    if init_state_dump_path is not None:
        print(f"[INFO] Will dump init_state to {init_state_dump_path} (first profile only)")

    for profile_idx, profile in enumerate(profiles):
        dump_path_this_profile = init_state_dump_path if (init_state_dump_path is not None and profile_idx == 0) else None
        result = _run_profile(
            env,
            profile,
            run_dir,
            probe_joint_name,
            probe_joint_index,
            probe_joint_global_index,
            init_state_data,
            init_state_load_path,
            dump_path_this_profile,
        )
        if args_cli.suite == "basic" and profile == "zero" and result["done_within_first_20"]:
            print(
                "[INFO] zero profile reached done in first 20 steps. "
                "Stopping basic suite early to prioritize dt/PD/actuator diagnosis."
            )
            break

    env.close()
    print(f"[INFO] IsaacLab rollout probe finished. Results: {run_dir}")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
