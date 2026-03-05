"""Phase-1 rollout probe for IsaacGym (HomieRL legged_gym).

This script runs black-box environment-step rollouts (no policy training) and logs
state/control traces for Gym-vs-Lab parity checks.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import isaacgym  # noqa: F401
from isaacgym import gymtorch, gymutil
import torch

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.utils import task_registry

REWARD_TERM_CSV_KEYS = (
    "tracking_x_vel",
    "tracking_y_vel",
    "tracking_ang_vel",
    "tracking_base_height",
    "action_vanish",
)


def _default_inspire_urdf() -> str:
    project_root = Path(__file__).resolve().parents[4]
    urdf = project_root / "HomieIsaacLab" / "assets" / "robots" / "g1_inspire" / "g1_inspire_hand.urdf"
    return str(urdf)


def _parse_args():
    custom_parameters = [
        {"name": "--task", "type": str, "default": "g1"},
        {"name": "--suite", "type": str, "default": "basic", "choices": ["basic", "zero", "single_pos", "single_neg"]},
        {"name": "--duration_s", "type": float, "default": 1.0},
        {"name": "--num_steps", "type": int, "default": -1},
        {"name": "--seed", "type": int, "default": 1},
        {"name": "--num_envs", "type": int, "default": 1},
        {"name": "--single_joint", "type": str, "default": "left_hip_pitch_joint"},
        {"name": "--single_value", "type": float, "default": 0.2},
        {"name": "--cmd_lin_x", "type": float, "default": 0.0},
        {"name": "--cmd_lin_y", "type": float, "default": 0.0},
        {"name": "--cmd_yaw", "type": float, "default": 0.0},
        {"name": "--cmd_height", "type": float, "default": 0.74},
        {"name": "--out_dir", "type": str, "default": "/tmp/homie_rollout_compare/gym"},
        {"name": "--urdf_path", "type": str, "default": _default_inspire_urdf()},
        {"name": "--dump_init_state", "action": "store_true", "default": False},
        {"name": "--init_state_path", "type": str, "default": "/tmp/init_state.npz"},
        {"name": "--load_init_state", "type": str, "default": ""},
        {"name": "--keep_running_on_done", "action": "store_true", "default": False},
        {"name": "--homierl_compat", "action": "store_true", "default": False},
        {"name": "--headless", "action": "store_true", "default": False},
        {"name": "--rl_device", "type": str, "default": "cuda:0"},
    ]
    args = gymutil.parse_arguments(description="IsaacGym rollout probe", custom_parameters=custom_parameters)
    args.sim_device = args.rl_device
    return args


def _apply_deterministic_cfg(env_cfg, args):
    env_cfg.seed = args.seed
    env_cfg.env.num_envs = args.num_envs

    # Force flat deterministic setup.
    env_cfg.terrain.mesh_type = "plane"
    if hasattr(env_cfg.terrain, "curriculum"):
        env_cfg.terrain.curriculum = False
    if hasattr(env_cfg.terrain, "num_rows"):
        env_cfg.terrain.num_rows = 1
    if hasattr(env_cfg.terrain, "num_cols"):
        env_cfg.terrain.num_cols = 1

    env_cfg.noise.add_noise = False

    if hasattr(env_cfg.commands, "curriculum"):
        env_cfg.commands.curriculum = False
    if hasattr(env_cfg.commands, "heading_command"):
        env_cfg.commands.heading_command = False
    if hasattr(env_cfg.commands, "resampling_time"):
        env_cfg.commands.resampling_time = 1000.0
    if hasattr(env_cfg.commands, "use_random"):
        env_cfg.commands.use_random = False

    # Disable domain randomization / delays.
    for attr in (
        "use_random",
        "randomize_joint_injection",
        "randomize_actuation_offset",
        "randomize_payload_mass",
        "randomize_com_displacement",
        "randomize_body_displacement",
        "randomize_link_mass",
        "randomize_friction",
        "randomize_restitution",
        "randomize_kp",
        "randomize_kd",
        "randomize_initial_joint_pos",
        "push_robots",
        "delay",
        "disturbance",
    ):
        if hasattr(env_cfg.domain_rand, attr):
            setattr(env_cfg.domain_rand, attr, False)

    # Keep behavior close to play-time checks.
    if hasattr(env_cfg.asset, "self_collision"):
        env_cfg.asset.self_collision = 0
    if hasattr(env_cfg.env, "upper_teleop"):
        env_cfg.env.upper_teleop = False

    # Use inspire-hand URDF for this probe.
    urdf_path = Path(args.urdf_path).expanduser().resolve()
    if urdf_path.is_file():
        env_cfg.asset.file = str(urdf_path)
    else:
        print(f"[WARN] URDF not found, fallback to task default: {urdf_path}")


def _set_fixed_commands(env, cmd_lin_x: float, cmd_lin_y: float, cmd_yaw: float, cmd_height: float) -> None:
    env.commands[:, 0] = cmd_lin_x
    env.commands[:, 1] = cmd_lin_y
    env.commands[:, 2] = cmd_yaw
    if env.commands.shape[1] > 4:
        env.commands[:, 4] = cmd_height


def _zero_root_velocity(env) -> None:
    env.root_states[:, 7:13] = 0.0
    env_ids_int32 = torch.arange(env.num_envs, device=env.device, dtype=torch.int32)
    env.gym.set_actor_root_state_tensor_indexed(
        env.sim,
        gymtorch.unwrap_tensor(env.root_states),
        gymtorch.unwrap_tensor(env_ids_int32),
        len(env_ids_int32),
    )
    env.gym.refresh_actor_root_state_tensor(env.sim)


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


def _dump_init_state(env, dump_path: Path) -> None:
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dump_path,
        root_pos=env.root_states[0, 0:3].detach().cpu().numpy().astype(np.float32),
        root_quat=env.root_states[0, 3:7].detach().cpu().numpy().astype(np.float32),
        root_lin_vel_w=env.root_states[0, 7:10].detach().cpu().numpy().astype(np.float32),
        root_ang_vel_w=env.root_states[0, 10:13].detach().cpu().numpy().astype(np.float32),
        q=env.dof_pos[0].detach().cpu().numpy().astype(np.float32),
        qd=env.dof_vel[0].detach().cpu().numpy().astype(np.float32),
        joint_names=np.asarray(list(env.dof_names), dtype=np.str_),
    )
    print(f"[INFO] dumped init_state to {dump_path}")


def _apply_init_state(env, init_state: dict) -> None:
    target_joint_names = list(env.dof_names)
    q_target = _map_joint_vector_by_name(init_state["joint_names"], init_state["q"], target_joint_names)
    qd_target = _map_joint_vector_by_name(init_state["joint_names"], init_state["qd"], target_joint_names)

    root_pos = torch.as_tensor(init_state["root_pos"], device=env.device, dtype=env.root_states.dtype)
    root_quat = torch.as_tensor(init_state["root_quat"], device=env.device, dtype=env.root_states.dtype)
    root_lin_vel = torch.as_tensor(init_state["root_lin_vel_w"], device=env.device, dtype=env.root_states.dtype)
    root_ang_vel = torch.as_tensor(init_state["root_ang_vel_w"], device=env.device, dtype=env.root_states.dtype)
    q_t = torch.as_tensor(q_target, device=env.device, dtype=env.dof_pos.dtype)
    qd_t = torch.as_tensor(qd_target, device=env.device, dtype=env.dof_vel.dtype)

    env.root_states[:, 0:3] = root_pos.unsqueeze(0).repeat(env.num_envs, 1)
    env.root_states[:, 3:7] = root_quat.unsqueeze(0).repeat(env.num_envs, 1)
    env.root_states[:, 7:10] = root_lin_vel.unsqueeze(0).repeat(env.num_envs, 1)
    env.root_states[:, 10:13] = root_ang_vel.unsqueeze(0).repeat(env.num_envs, 1)
    env.dof_pos[:, :] = q_t.unsqueeze(0).repeat(env.num_envs, 1)
    env.dof_vel[:, :] = qd_t.unsqueeze(0).repeat(env.num_envs, 1)
    if hasattr(env, "last_root_vel"):
        env.last_root_vel[:, :3] = root_lin_vel.unsqueeze(0).repeat(env.num_envs, 1)
        env.last_root_vel[:, 3:6] = root_ang_vel.unsqueeze(0).repeat(env.num_envs, 1)
    if hasattr(env, "last_dof_vel"):
        env.last_dof_vel[:, :] = qd_t.unsqueeze(0).repeat(env.num_envs, 1)

    env_ids_int32 = torch.arange(env.num_envs, device=env.device, dtype=torch.int32)
    env.gym.set_actor_root_state_tensor_indexed(
        env.sim,
        gymtorch.unwrap_tensor(env.root_states),
        gymtorch.unwrap_tensor(env_ids_int32),
        len(env_ids_int32),
    )
    env.gym.set_dof_state_tensor_indexed(
        env.sim,
        gymtorch.unwrap_tensor(env.dof_state),
        gymtorch.unwrap_tensor(env_ids_int32),
        len(env_ids_int32),
    )
    env.gym.refresh_actor_root_state_tensor(env.sim)
    env.gym.refresh_dof_state_tensor(env.sim)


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


def _resolve_asset_path(asset_file: str) -> str:
    return asset_file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)


def _snapshot_episode_reward_sums(env, reward_term_names: list[str]) -> np.ndarray:
    values = []
    for name in reward_term_names:
        term_sum = env.episode_sums.get(name, None)
        if term_sum is None:
            values.append(np.nan)
        else:
            values.append(float(term_sum[0].item()))
    return np.asarray(values, dtype=np.float64)


def _run_profile(
    env,
    args,
    profile: str,
    run_dir: Path,
    probe_joint_name: str,
    probe_joint_index: int,
    probe_joint_global_index: int,
    init_state_data: dict | None,
    init_state_load_path: Path | None,
    init_state_dump_path: Path | None,
) -> dict:
    _ = env.reset()
    if init_state_data is not None:
        _apply_init_state(env, init_state_data)
        init_state_source = "loaded_init_state"
    else:
        _zero_root_velocity(env)
        init_state_source = "reset_plus_zero_root_velocity"
    if init_state_dump_path is not None:
        _dump_init_state(env, init_state_dump_path)

    _set_fixed_commands(env, args.cmd_lin_x, args.cmd_lin_y, args.cmd_yaw, args.cmd_height)

    control_dt = float(env.dt)
    sim_dt = float(env.sim_params.dt)
    decimation = int(env.cfg.control.decimation)
    steps_target = args.num_steps if args.num_steps > 0 else max(1, int(np.ceil(args.duration_s / control_dt)))
    joint_names_all = list(env.dof_names)
    lower_action_names = list(env.dof_names[: env.num_lower_dof])
    lower_joint_global_indices = [joint_names_all.index(name) for name in lower_action_names]
    torque_limit_lower = env.torque_limits[lower_joint_global_indices].detach().cpu().numpy().copy()

    raw_actions = torch.zeros((env.num_envs, env.num_lower_dof), device=env.device, dtype=torch.float)
    if profile == "single_pos":
        raw_actions[:, probe_joint_index] = float(abs(args.single_value))
    elif profile == "single_neg":
        raw_actions[:, probe_joint_index] = float(-abs(args.single_value))

    desired_cmd = np.array([args.cmd_lin_x, args.cmd_lin_y, args.cmd_yaw, args.cmd_height], dtype=np.float64)
    drift_warn_count = 0
    reward_term_names = list(getattr(env, "reward_names", []))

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
    tau_gym_lower_series = []
    tau_limit_lower_series = []
    q_des_lower_series = []
    reward_term_series = []

    for step_idx in range(steps_target):
        _set_fixed_commands(env, args.cmd_lin_x, args.cmd_lin_y, args.cmd_yaw, args.cmd_height)
        reward_terms_before = _snapshot_episode_reward_sums(env, reward_term_names)
        _, _, rew, dones, _, _, _ = env.step(raw_actions)
        reward_terms_after = _snapshot_episode_reward_sums(env, reward_term_names)

        cmd = env.commands[0].detach().cpu().numpy()
        cmd_obs = np.array([cmd[0], cmd[1], cmd[2], cmd[4] if cmd.shape[0] > 4 else np.nan], dtype=np.float64)
        if np.max(np.abs(cmd_obs - desired_cmd)) > 1e-6 and drift_warn_count < 5:
            print(
                f"[WARN] command drift detected ({profile}) step={step_idx}:"
                f" observed={cmd_obs.tolist()} desired={desired_cmd.tolist()}"
            )
            drift_warn_count += 1

        done_native = bool(dones[0].item() > 0)
        if done_native:
            reward_terms_step = np.full((len(reward_term_names),), np.nan, dtype=np.float32)
        else:
            reward_terms_step = (reward_terms_after - reward_terms_before).astype(np.float32)
        t = step_idx * control_dt

        base_height = float(env.root_states[0, 2].item())
        roll = float(env.roll[0].item())
        pitch = float(env.pitch[0].item())
        base_lin_vel = env.base_lin_vel[0, :3].detach().cpu().numpy().copy()
        base_ang_vel = env.base_ang_vel[0, :3].detach().cpu().numpy().copy()
        q = env.dof_pos[0].detach().cpu().numpy().copy()
        qd = env.dof_vel[0].detach().cpu().numpy().copy()
        raw = raw_actions[0].detach().cpu().numpy().copy()
        # In this Gym env implementation, `self.torques` is the tensor written to both force and position targets.
        final_ctrl = env.torques[0].detach().cpu().numpy().copy()
        q_des_all = env.joint_pos_target[0].detach().cpu().numpy().copy()
        tau_gym_lower = final_ctrl[lower_joint_global_indices]
        q_des_lower = q_des_all[lower_joint_global_indices]

        row = {
            "step": int(step_idx),
            "t": float(t),
            "control_dt": float(control_dt),
            "base_height": base_height,
            "roll": roll,
            "pitch": pitch,
            "base_lin_vel_x": float(base_lin_vel[0]),
            "base_lin_vel_y": float(base_lin_vel[1]),
            "base_lin_vel_z": float(base_lin_vel[2]),
            "base_ang_vel_x": float(base_ang_vel[0]),
            "base_ang_vel_y": float(base_ang_vel[1]),
            "base_ang_vel_z": float(base_ang_vel[2]),
            "reward": float(rew[0].item()),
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
            "probe_tau_gym_lower": float(tau_gym_lower[probe_joint_index]),
            "probe_tau_limit": float(torque_limit_lower[probe_joint_index]),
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
        reward_series.append(float(rew[0].item()))
        done_series.append(int(done_native))
        cmd_series.append(cmd_obs)
        tau_gym_lower_series.append(tau_gym_lower)
        tau_limit_lower_series.append(torque_limit_lower.copy())
        q_des_lower_series.append(q_des_lower)
        reward_term_series.append(reward_terms_step)

        if done_native and not args.keep_running_on_done:
            print(f"[INFO] {profile}: done detected at step={step_idx}, stopping this profile.")
            break

    profile_dir = run_dir / profile
    profile_dir.mkdir(parents=True, exist_ok=True)

    joint_names = list(env.dof_names)
    action_names = list(env.dof_names[: env.num_lower_dof])
    kp = env.p_gains.detach().cpu().numpy().copy()
    kd = env.d_gains.detach().cpu().numpy().copy()
    control_type = str(env.cfg.control.control_type)
    final_semantics = "gym_torques_tensor_written_to_force_and_position_targets"

    meta = {
        "engine": "isaacgym_legged_gym",
        "task": args.task,
        "profile": profile,
        "seed": int(args.seed),
        "num_envs": int(env.num_envs),
        "duration_s_requested": float(args.duration_s),
        "duration_s_actual": float(len(rows) * control_dt),
        "num_steps": int(len(rows)),
        "sim_dt": sim_dt,
        "decimation": decimation,
        "control_dt": control_dt,
        "urdf_path": _resolve_asset_path(str(env.cfg.asset.file)),
        "joint_names": joint_names,
        "action_names": action_names,
        "lower_joint_names": lower_action_names,
        "lower_joint_global_indices": lower_joint_global_indices,
        "probe_joint_name": probe_joint_name,
        "probe_joint_index": int(probe_joint_index),
        "probe_joint_global_index": int(probe_joint_global_index),
        "actuation_mode": f"gym_control_type_{control_type}",
        "final_applied_control_semantics": final_semantics,
        "init_state_source": init_state_source,
        "init_state_load_path": str(init_state_load_path) if init_state_load_path is not None else None,
        "init_state_dump_path": str(init_state_dump_path) if init_state_dump_path is not None else None,
        "kp_summary": _summarize_vector(kp),
        "kd_summary": _summarize_vector(kd),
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
        tau_gym_lower=np.asarray(tau_gym_lower_series, dtype=np.float32),
        tau_limit_lower=np.asarray(tau_limit_lower_series, dtype=np.float32),
        reward_terms=np.asarray(reward_term_series, dtype=np.float32),
    )

    print(f"[INFO] {profile}: wrote {profile_dir / 'meta.json'}")
    print(f"[INFO] {profile}: wrote {profile_dir / 'trace.csv'}")
    print(f"[INFO] {profile}: wrote {profile_dir / 'trace.npz'}")

    done_within_first_20 = any(r["done_native"] for r in rows[:20])
    return {"profile": profile, "steps": len(rows), "done_within_first_20": done_within_first_20}


def main():
    args = _parse_args()
    if args.seed is None:
        args.seed = 1
    if args.homierl_compat:
        print("[INFO] Gym rollout probe uses HomieRL reference behavior; --homierl_compat is accepted as a no-op.")

    env_cfg, _ = task_registry.get_cfgs(name=args.task)
    _apply_deterministic_cfg(env_cfg, args)
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)

    action_names = list(env.dof_names[: env.num_lower_dof])
    if args.single_joint not in action_names:
        raise ValueError(
            f"single_joint '{args.single_joint}' is not in Gym action names: {action_names}"
        )
    probe_joint_name = args.single_joint
    probe_joint_index = action_names.index(args.single_joint)
    probe_joint_global_index = list(env.dof_names).index(args.single_joint)
    init_state_data = None
    init_state_load_path = None
    if args.load_init_state:
        init_state_load_path = Path(args.load_init_state).expanduser().resolve()
        init_state_data = _read_init_state(init_state_load_path)
    init_state_dump_path = None
    if args.dump_init_state:
        init_state_dump_path = Path(args.init_state_path).expanduser().resolve()

    profiles = _select_profiles(args.suite)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.out_dir).expanduser().resolve() / f"gym_probe_{timestamp}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[INFO] Gym rollout probe start: suite={args.suite}, profiles={profiles}, "
        f"seed={args.seed}, num_envs={args.num_envs}, out_dir={run_dir}"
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
            args,
            profile,
            run_dir,
            probe_joint_name,
            probe_joint_index,
            probe_joint_global_index,
            init_state_data,
            init_state_load_path,
            dump_path_this_profile,
        )
        if args.suite == "basic" and profile == "zero" and result["done_within_first_20"]:
            print(
                "[INFO] zero profile reached done in first 20 steps. "
                "Stopping basic suite early to prioritize dt/PD/actuator diagnosis."
            )
            break

    print(f"[INFO] Gym rollout probe finished. Results: {run_dir}")


if __name__ == "__main__":
    main()
