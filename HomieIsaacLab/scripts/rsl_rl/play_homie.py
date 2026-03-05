"""Play/evaluate HOMIE HIM policy and export policy.pt/policy.onnx."""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

HOMIERL_ACTION_ORDER = (
    "L_hip_pitch",
    "L_hip_roll",
    "L_hip_yaw",
    "L_knee",
    "L_ankle_pitch",
    "L_ankle_roll",
    "R_hip_pitch",
    "R_hip_roll",
    "R_hip_yaw",
    "R_knee",
    "R_ankle_pitch",
    "R_ankle_roll",
)
ISAACLAB_ACTION_ORDER = (
    "L_hip_pitch",
    "L_hip_roll",
    "L_hip_yaw",
    "L_knee",
    "L_ankle_pitch",
    "L_ankle_roll",
    "R_hip_pitch",
    "R_hip_roll",
    "R_hip_yaw",
    "R_knee",
    "R_ankle_pitch",
    "R_ankle_roll",
)
if set(HOMIERL_ACTION_ORDER) != set(ISAACLAB_ACTION_ORDER):
    raise RuntimeError("HomieRL and IsaacLab action orders do not contain the same joints.")
HOMIERL_TO_ISAACLAB = tuple(HOMIERL_ACTION_ORDER.index(joint) for joint in ISAACLAB_ACTION_ORDER)
ISAACLAB_TO_HOMIERL = tuple(ISAACLAB_ACTION_ORDER.index(joint) for joint in HOMIERL_ACTION_ORDER)

parser = argparse.ArgumentParser(description="Play HOMIE HIM policy in Isaac Lab.")
parser.add_argument("--task", type=str, default="Homie-Velocity-Flat-G1Inspire-Play-v0")
parser.add_argument("--train_task", type=str, default="Homie-Velocity-Flat-G1Inspire-v0")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument(
    "--clip_actions",
    type=float,
    default=None,
    help="Override agent action clipping applied by HomieVecEnvWrapper.",
)
parser.add_argument(
    "--policy_pt",
    type=str,
    default=None,
    help="Path to exported TorchScript policy.pt for direct inference (skips checkpoint loading).",
)
parser.add_argument(
    "--policy_obs_mode",
    type=str,
    default="auto",
    choices=["auto", "isaaclab", "homierl"],
    help="Observation preprocessing for --policy_pt. Use 'homierl' to match HomieRL observation scaling.",
)
parser.add_argument("--load_run", type=str, default=".*")
parser.add_argument("--load_checkpoint", type=str, default="model_.*.pt")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument(
    "--homierl_compat",
    action="store_true",
    default=False,
    help="Apply HomieRL-like play settings (disable randomization/delay, increase clip_actions, fixed friction profile).",
)
parser.add_argument("--steps", type=int, default=2000)
parser.add_argument("--cmd_lin_x", type=float, default=None, help="Override commanded linear x velocity.")
parser.add_argument("--cmd_lin_y", type=float, default=None, help="Override commanded linear y velocity.")
parser.add_argument("--cmd_yaw", type=float, default=None, help="Override commanded yaw rate.")
parser.add_argument("--cmd_height", type=float, default=None, help="Override commanded base height.")
parser.add_argument(
    "--enable_self_collision",
    action="store_true",
    default=False,
    help="Enable robot self-collision for playback/debug.",
)
parser.add_argument(
    "--stable_upper_body",
    action="store_true",
    default=False,
    help="Hold upper-body joints at default posture during play (deploy-style stabilization).",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import omni.timeline

import homieisaaclab  # noqa: F401
from homieisaaclab.env_wrappers import HomieVecEnvWrapper
from homieisaaclab.him_rl import HIMOnPolicyRunner
from homieisaaclab.tasks.manager_based.locomotion.velocity.config.g1_inspire import mdp as g1_mdp
from homieisaaclab.tasks.manager_based.locomotion.velocity.config.g1_inspire.flat_env_cfg import (
    HOMIERL_COMPAT_REWARD_WEIGHTS,
    apply_homierl_compat_reward_profile,
)
from isaaclab_tasks.utils import get_checkpoint_path, load_cfg_from_registry, parse_env_cfg


class _InferenceModule(torch.nn.Module):
    def __init__(self, actor_critic):
        super().__init__()
        self.actor_critic = actor_critic

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor_critic.act_inference(obs)


def _to_dict(cfg_obj):
    if hasattr(cfg_obj, "to_dict"):
        return cfg_obj.to_dict()
    if isinstance(cfg_obj, dict):
        return cfg_obj
    raise TypeError(f"Unsupported cfg type: {type(cfg_obj)}")


def _ensure_timeline_playing(sim_app) -> bool:
    """Auto-start/resume timeline if paused/stopped.

    Returns:
        bool: True if the function had to issue a play command.
    """
    timeline = omni.timeline.get_timeline_interface()
    if timeline is None:
        return False
    should_play = (not timeline.is_playing()) or timeline.is_stopped()
    if should_play:
        timeline.play()
        # Flush one app tick so timeline state propagates to the simulation loop.
        sim_app.update()
        return True
    return False


def _load_torchscript_policy(policy_path: Path, device: str):
    if not policy_path.is_file():
        raise FileNotFoundError(f"TorchScript policy file not found: {policy_path}")
    jit_policy = torch.jit.load(str(policy_path), map_location=device).eval()

    def _policy(obs: torch.Tensor) -> torch.Tensor:
        return jit_policy(obs)

    return _policy


def _get_command_buffer(term) -> torch.Tensor | None:
    if term is None:
        return None
    for attr in ("vel_command_b", "command_b"):
        buf = getattr(term, attr, None)
        if isinstance(buf, torch.Tensor):
            return buf
    cmd = getattr(term, "command", None)
    if isinstance(cmd, torch.Tensor):
        return cmd
    return None


def _enforce_fixed_commands(env, cmd_lin_x: float | None, cmd_lin_y: float | None, cmd_yaw: float | None, cmd_height: float | None) -> None:
    """Force command tensors in-place each control step (HomieRL play-style)."""
    cmd_mgr = getattr(env.unwrapped, "command_manager", None)
    if cmd_mgr is None or not hasattr(cmd_mgr, "_terms"):
        return
    terms = cmd_mgr._terms

    vel_buf = _get_command_buffer(terms.get("base_velocity"))
    if vel_buf is not None and vel_buf.ndim == 2 and vel_buf.shape[1] >= 3:
        if cmd_lin_x is not None:
            vel_buf[:, 0] = float(cmd_lin_x)
        if cmd_lin_y is not None:
            vel_buf[:, 1] = float(cmd_lin_y)
        if cmd_yaw is not None:
            vel_buf[:, 2] = float(cmd_yaw)

    if cmd_height is not None:
        height_buf = _get_command_buffer(terms.get("base_height"))
        if height_buf is not None:
            if height_buf.ndim == 1:
                height_buf[:] = float(cmd_height)
            elif height_buf.ndim >= 2 and height_buf.shape[1] >= 1:
                height_buf[:, 0] = float(cmd_height)


def _preprocess_obs_for_homierl(
    obs: torch.Tensor,
    num_one_step_obs: int,
    actor_history_length: int,
    isaaclab_to_homierl_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Match HomieRL compute_observations scaling for actor input.

    HomieRL scales:
    - cmd_xy by 2.0, cmd_yaw by 0.5
    - imu_ang_vel by 0.5
    - dof_vel by 0.05
    """
    if obs.ndim != 2:
        raise ValueError(f"Expected obs shape [batch, dim], got {tuple(obs.shape)}")
    expected_dim = num_one_step_obs * actor_history_length
    if obs.shape[-1] != expected_dim:
        raise ValueError(f"Expected obs dim {expected_dim}, got {obs.shape[-1]}")

    num_lower_dof = 12
    dof_pack = num_one_step_obs - (10 + num_lower_dof)
    if dof_pack < 0 or dof_pack % 2 != 0:
        raise ValueError(f"Unexpected one-step obs dim for HOMIE layout: {num_one_step_obs}")
    num_dofs = dof_pack // 2

    out = obs.clone()
    step = out.view(out.shape[0], actor_history_length, num_one_step_obs)
    step[:, :, 0:2] *= 2.0
    step[:, :, 2:3] *= 0.5
    step[:, :, 4:7] *= 0.5
    dof_vel_start = 10 + num_dofs
    dof_vel_end = dof_vel_start + num_dofs
    step[:, :, dof_vel_start:dof_vel_end] *= 0.05
    if isaaclab_to_homierl_idx is not None:
        if isaaclab_to_homierl_idx.numel() != num_lower_dof:
            raise ValueError(
                f"Expected {num_lower_dof} indices for last_leg_action remap, got {isaaclab_to_homierl_idx.numel()}"
            )
        last_leg_action_start = dof_vel_end
        last_leg_action_end = last_leg_action_start + num_lower_dof
        last_leg_action = step[:, :, last_leg_action_start:last_leg_action_end]
        step[:, :, last_leg_action_start:last_leg_action_end] = last_leg_action.index_select(
            dim=-1, index=isaaclab_to_homierl_idx
        )
    return out


def _apply_homierl_compat(env_cfg, agent_cfg) -> None:
    """Adjust IsaacLab play config toward HomieRL play-time behavior."""
    # HomieRL play uses effectively loose action clipping.
    if hasattr(agent_cfg, "clip_actions"):
        agent_cfg.clip_actions = 100.0

    # Disable action-time randomization and delay.
    actions_cfg = getattr(env_cfg, "actions", None)
    leg_action = getattr(actions_cfg, "leg_action", None) if actions_cfg is not None else None
    if leg_action is not None:
        if hasattr(leg_action, "randomize_joint_injection"):
            leg_action.randomize_joint_injection = False
        if hasattr(leg_action, "randomize_actuation_offset"):
            leg_action.randomize_actuation_offset = False
        if hasattr(leg_action, "delay"):
            leg_action.delay = False
        if hasattr(leg_action, "delay_max_steps"):
            leg_action.delay_max_steps = 0

    # Match HomieRL play script: no domain-rand style startup randomization/push.
    events_cfg = getattr(env_cfg, "events", None)
    if events_cfg is not None:
        for field_name in ("physics_material", "payload_mass", "actuator_gains", "joint_friction", "push_robot"):
            if hasattr(events_cfg, field_name):
                setattr(events_cfg, field_name, None)

    # Align with Gym reset/termination semantics used in HomieRL.
    terminations_cfg = getattr(env_cfg, "terminations", None)
    if terminations_cfg is not None:
        torso_contact = getattr(terminations_cfg, "torso_contact", None)
        if torso_contact is not None and hasattr(torso_contact, "params"):
            torso_contact.params["threshold"] = 10.0
            torso_contact.func = g1_mdp.illegal_contact_current
        bad_orientation = getattr(terminations_cfg, "bad_orientation", None)
        if bad_orientation is not None and hasattr(bad_orientation, "params"):
            # Match HomieRL gravity termination: ||projected_gravity_xy|| > 0.8 => angle > asin(0.8).
            bad_orientation.params["limit_angle"] = 0.9272952180016122
        if hasattr(terminations_cfg, "root_height"):
            terminations_cfg.root_height = None

    rewards_cfg = getattr(env_cfg, "rewards", None)
    if rewards_cfg is not None:
        apply_homierl_compat_reward_profile(rewards_cfg)
        missing_terms = [name for name in HOMIERL_COMPAT_REWARD_WEIGHTS if not hasattr(rewards_cfg, name)]
        if missing_terms:
            print(f"[WARN] Missing compat reward terms in env_cfg.rewards: {missing_terms}")

    # Keep deterministic observation path for policy playback.
    observations_cfg = getattr(env_cfg, "observations", None)
    policy_obs_cfg = getattr(observations_cfg, "policy", None) if observations_cfg is not None else None
    if policy_obs_cfg is not None and hasattr(policy_obs_cfg, "enable_corruption"):
        policy_obs_cfg.enable_corruption = False

    # Keep baseline friction profile at 1.0/1.0 as in HomieRL play setup.
    scene_cfg = getattr(env_cfg, "scene", None)
    terrain_cfg = getattr(scene_cfg, "terrain", None) if scene_cfg is not None else None
    terrain_mat = getattr(terrain_cfg, "physics_material", None) if terrain_cfg is not None else None
    if terrain_mat is not None:
        if hasattr(terrain_mat, "static_friction"):
            terrain_mat.static_friction = 1.0
        if hasattr(terrain_mat, "dynamic_friction"):
            terrain_mat.dynamic_friction = 1.0
        if hasattr(terrain_mat, "restitution"):
            terrain_mat.restitution = 0.0

    # Mirror HomieRL play: self-collision disabled.
    robot_cfg = getattr(scene_cfg, "robot", None) if scene_cfg is not None else None
    spawn_cfg = getattr(robot_cfg, "spawn", None) if robot_cfg is not None else None
    articulation_props = getattr(spawn_cfg, "articulation_props", None) if spawn_cfg is not None else None
    if articulation_props is not None and hasattr(articulation_props, "enabled_self_collisions"):
        articulation_props.enabled_self_collisions = False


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


def _apply_upper_body_hold_cfg(env_cfg) -> None:
    """Configure play env for deploy-style upper-body stabilization."""
    actions_cfg = getattr(env_cfg, "actions", None)
    leg_action = getattr(actions_cfg, "leg_action", None) if actions_cfg is not None else None
    if leg_action is not None:
        # Route all upper joints through fixed-target path (hard hold at defaults).
        upper_joint_names = list(getattr(leg_action, "upper_joint_names", []))
        fixed_joint_names = list(getattr(leg_action, "fixed_joint_names", []))
        if upper_joint_names:
            merged_fixed = list(dict.fromkeys(fixed_joint_names + upper_joint_names))
            if hasattr(leg_action, "fixed_joint_names"):
                leg_action.fixed_joint_names = merged_fixed
            if hasattr(leg_action, "upper_joint_names"):
                leg_action.upper_joint_names = []
        if hasattr(leg_action, "init_upper_ratio"):
            leg_action.init_upper_ratio = 0.0
        if hasattr(leg_action, "curriculum_steps"):
            leg_action.curriculum_steps = 0
        if hasattr(leg_action, "upper_interval_s"):
            # Keep resampling effectively disabled during play.
            leg_action.upper_interval_s = 1.0e9
        # Keep playback deterministic.
        if hasattr(leg_action, "randomize_joint_injection"):
            leg_action.randomize_joint_injection = False
        if hasattr(leg_action, "randomize_actuation_offset"):
            leg_action.randomize_actuation_offset = False
        if hasattr(leg_action, "delay"):
            leg_action.delay = False
        if hasattr(leg_action, "delay_max_steps"):
            leg_action.delay_max_steps = 0

    curriculum_cfg = getattr(env_cfg, "curriculum", None)
    if curriculum_cfg is not None and hasattr(curriculum_cfg, "action_curriculum"):
        curriculum_cfg.action_curriculum = None

    # Increase arm hold gains for stricter wrist/arm stabilization during play.
    scene_cfg = getattr(env_cfg, "scene", None)
    robot_cfg = getattr(scene_cfg, "robot", None) if scene_cfg is not None else None
    actuators = getattr(robot_cfg, "actuators", None) if robot_cfg is not None else None
    arms_act = None
    if isinstance(actuators, dict):
        arms_act = actuators.get("arms")
    elif actuators is not None and hasattr(actuators, "get"):
        arms_act = actuators.get("arms")
    if arms_act is not None:
        stiffness = getattr(arms_act, "stiffness", None)
        damping = getattr(arms_act, "damping", None)

        def _boost_gain_map(gain, gain_scale: float, min_gain: float):
            if isinstance(gain, dict):
                return {k: max(float(v) * gain_scale, min_gain) for k, v in gain.items()}
            try:
                return max(float(gain) * gain_scale, min_gain)
            except Exception:
                return gain

        if stiffness is not None and hasattr(arms_act, "stiffness"):
            arms_act.stiffness = _boost_gain_map(stiffness, gain_scale=4.0, min_gain=80.0)
        if damping is not None and hasattr(arms_act, "damping"):
            arms_act.damping = _boost_gain_map(damping, gain_scale=4.0, min_gain=2.0)


def _enforce_upper_body_hold_runtime(env) -> None:
    """Force upper-body action term state to default posture each control step."""
    env_raw = env.unwrapped
    action_mgr = getattr(env_raw, "action_manager", None)
    if action_mgr is None or not hasattr(action_mgr, "_terms"):
        return
    action_term = action_mgr._terms.get("leg_action", None)
    if action_term is None:
        return

    if hasattr(action_term, "set_curriculum_ratio"):
        action_term.set_curriculum_ratio(0.0)
    if hasattr(action_term, "_upper_default") and hasattr(action_term, "_target_upper"):
        action_term._target_upper[:] = action_term._upper_default
    if hasattr(action_term, "_upper_default") and hasattr(action_term, "_upper_goal"):
        action_term._upper_goal[:] = action_term._upper_default
    if hasattr(action_term, "_upper_delta"):
        action_term._upper_delta[:] = 0.0
    if hasattr(action_term, "_upper_step_counter"):
        action_term._upper_step_counter[:] = 0


def _yaw_from_quat_w(quat_w: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat_w[:, 0], quat_w[:, 1], quat_w[:, 2], quat_w[:, 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


def _wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _init_play_diagnostics(env) -> dict:
    env_raw = env.unwrapped
    num_envs = int(env.num_envs)
    device = env.device
    ankle_body_ids = None
    try:
        robot = env_raw.scene["robot"]
        body_ids, _ = robot.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
        if len(body_ids) >= 2:
            ankle_body_ids = body_ids[:2]
    except Exception:
        ankle_body_ids = None

    return {
        "heading_ref_yaw": None,
        "yaw": torch.zeros(num_envs, device=device),
        "yaw_err": torch.zeros(num_envs, device=device),
        "v_world": torch.zeros(num_envs, 3, device=device),
        "v_body": torch.zeros(num_envs, 3, device=device),
        "ankle_body_ids": ankle_body_ids,
        "prev_contact": torch.zeros(num_envs, 2, dtype=torch.bool, device=device),
        "last_strike_step": torch.full((num_envs, 2), -1, dtype=torch.long, device=device),
        "period_s": torch.zeros(num_envs, 2, dtype=torch.float32, device=device),
        "cadence_cv": torch.zeros(num_envs, dtype=torch.float32, device=device),
    }


def _update_play_diagnostics(env, diag: dict, step_id: int) -> None:
    env_raw = env.unwrapped
    robot = env_raw.scene["robot"]
    diag["v_world"] = robot.data.root_lin_vel_w[:, :3].detach()
    diag["v_body"] = robot.data.root_lin_vel_b[:, :3].detach()
    yaw = _yaw_from_quat_w(robot.data.root_quat_w[:, :4]).detach()
    diag["yaw"] = yaw

    if diag["heading_ref_yaw"] is None:
        diag["heading_ref_yaw"] = yaw.clone()

    reset_mask = None
    if hasattr(env_raw, "episode_length_buf"):
        reset_mask = env_raw.episode_length_buf <= 1
        if torch.any(reset_mask):
            diag["heading_ref_yaw"][reset_mask] = yaw[reset_mask]
            diag["prev_contact"][reset_mask] = False
            diag["last_strike_step"][reset_mask] = -1
            diag["period_s"][reset_mask] = 0.0

    diag["yaw_err"] = _wrap_to_pi(yaw - diag["heading_ref_yaw"])

    ankle_body_ids = diag.get("ankle_body_ids", None)
    if ankle_body_ids is None:
        return
    try:
        contact_forces = env_raw.scene.sensors["contact_forces"].data.net_forces_w[:, ankle_body_ids, :]
        contact = contact_forces[:, :, 2] > 1.0
    except Exception:
        return

    strike = contact & (~diag["prev_contact"])
    step_tensor = torch.full_like(diag["last_strike_step"], int(step_id))
    valid_period = strike & (diag["last_strike_step"] >= 0)
    step_delta = (step_tensor - diag["last_strike_step"]).to(torch.float32)
    diag["period_s"] = torch.where(valid_period, step_delta * float(env_raw.step_dt), diag["period_s"])
    diag["last_strike_step"] = torch.where(strike, step_tensor, diag["last_strike_step"])
    diag["prev_contact"] = contact

    left = diag["period_s"][:, 0]
    right = diag["period_s"][:, 1]
    both_valid = (left > 0.0) & (right > 0.0)
    mean = 0.5 * (left + right)
    cv = torch.zeros_like(left)
    cv[both_valid] = torch.abs(left[both_valid] - right[both_valid]) / (mean[both_valid] + 1.0e-6)
    diag["cadence_cv"] = cv


def main() -> None:
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    if args_cli.disable_fabric:
        env_cfg.sim.use_fabric = False
        print("[INFO] Enforced sim.use_fabric=False due to --disable_fabric.")
    agent_cfg = load_cfg_from_registry(args_cli.train_task, "homie_him_runner_cfg_entry_point")
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    agent_cfg.device = env_cfg.sim.device

    if args_cli.homierl_compat:
        _apply_homierl_compat(env_cfg, agent_cfg)
        print("[INFO] Applied HomieRL compatibility play settings.")
    if args_cli.stable_upper_body:
        _apply_upper_body_hold_cfg(env_cfg)
        print("[INFO] Enabled deploy-style upper-body hold (waist/arms fixed to default posture).")
    if args_cli.enable_self_collision:
        _set_self_collision(env_cfg, enabled=True)
    if args_cli.clip_actions is not None:
        agent_cfg.clip_actions = float(args_cli.clip_actions)
        print(f"[INFO] Overriding clip_actions to {agent_cfg.clip_actions}.")

    # Optional command overrides for play/debug.
    cmd_height = args_cli.cmd_height
    if cmd_height is not None:
        # HomieRL training support range is [0.24, 0.74] from base_height_target + height_delta.
        if cmd_height < 0.24 or cmd_height > 0.74:
            clamped = float(min(max(cmd_height, 0.24), 0.74))
            print(
                f"[WARN] Requested --cmd_height={cmd_height:.3f} is outside the trained range [0.24, 0.74]. "
                f"Clamping to {clamped:.3f}."
            )
            cmd_height = clamped

    if args_cli.cmd_lin_x is not None:
        env_cfg.commands.base_velocity.ranges.lin_vel_x = (args_cli.cmd_lin_x, args_cli.cmd_lin_x)
    if args_cli.cmd_lin_y is not None:
        env_cfg.commands.base_velocity.ranges.lin_vel_y = (args_cli.cmd_lin_y, args_cli.cmd_lin_y)
    if args_cli.cmd_yaw is not None:
        env_cfg.commands.base_velocity.ranges.ang_vel_z = (args_cli.cmd_yaw, args_cli.cmd_yaw)
    if cmd_height is not None:
        base_height_cfg = env_cfg.commands.base_height
        # New HomieHeightCommand uses absolute target + delta.
        if hasattr(base_height_cfg, "base_height_target"):
            base_height_cfg.base_height_target = float(cmd_height)
            if hasattr(base_height_cfg, "ranges") and hasattr(base_height_cfg.ranges, "height_delta"):
                base_height_cfg.ranges.height_delta = (0.0, 0.0)
            if hasattr(base_height_cfg, "height_active_threshold"):
                base_height_cfg.height_active_threshold = 2.0
        # Backward compatibility for old height command terms.
        elif hasattr(base_height_cfg, "ranges") and hasattr(base_height_cfg.ranges, "height"):
            base_height_cfg.ranges.height = (float(cmd_height), float(cmd_height))
    enforce_fixed_commands = any(v is not None for v in (args_cli.cmd_lin_x, args_cli.cmd_lin_y, args_cli.cmd_yaw, cmd_height))
    if enforce_fixed_commands:
        print(
            "[INFO] Command override:"
            f" lin_x={args_cli.cmd_lin_x}, lin_y={args_cli.cmd_lin_y}, yaw={args_cli.cmd_yaw},"
            f" height={cmd_height} (fixed-step enforcement enabled)"
        )

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = HomieVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    if args_cli.policy_pt is not None:
        if args_cli.checkpoint is not None:
            print("[INFO] --policy_pt provided; --checkpoint is ignored.")
        policy_path = Path(args_cli.policy_pt).expanduser().resolve()
        print(f"[INFO] Loading TorchScript policy: {policy_path}")
        policy = _load_torchscript_policy(policy_path, str(env.device))
        if args_cli.policy_obs_mode == "auto":
            obs_mode = "homierl" if "HomieRL" in str(policy_path) else "isaaclab"
        else:
            obs_mode = args_cli.policy_obs_mode
        print(f"[INFO] policy_pt observation mode: {obs_mode}")
    else:
        obs_mode = "isaaclab"
        project_root = Path(__file__).resolve().parents[2]
        log_root = project_root / "logs" / "him_rsl" / agent_cfg.runner.experiment_name
        if args_cli.checkpoint:
            checkpoint_path = args_cli.checkpoint
        else:
            checkpoint_path = get_checkpoint_path(str(log_root), args_cli.load_run, args_cli.load_checkpoint)
        print(f"[INFO] Loading checkpoint: {checkpoint_path}")

        runner = HIMOnPolicyRunner(env, _to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
        runner.load(checkpoint_path, load_optimizer=False)
        policy = runner.get_inference_policy(device=env.device)

        export_dir = Path(checkpoint_path).parent / "exported"
        export_dir.mkdir(parents=True, exist_ok=True)
        export_module = _InferenceModule(runner.alg.actor_critic).to(env.device).eval()
        dummy_obs = torch.zeros(1, env.num_obs, device=env.device)

        jit_model = torch.jit.trace(export_module, dummy_obs)
        jit_path = export_dir / "policy.pt"
        jit_model.save(str(jit_path))
        print(f"[INFO] Exported TorchScript policy: {jit_path}")

        onnx_path = export_dir / "policy.onnx"
        try:
            torch.onnx.export(
                export_module,
                dummy_obs,
                str(onnx_path),
                export_params=True,
                opset_version=13,
                input_names=["obs"],
                output_names=["action"],
                dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
            )
            print(f"[INFO] Exported ONNX policy: {onnx_path}")
        except Exception as exc:
            print(f"[WARN] ONNX export failed: {exc}")

    remap_homierl_policy_actions = args_cli.policy_pt is not None and obs_mode == "homierl"
    homierl_to_isaaclab_idx = None
    isaaclab_to_homierl_idx = None
    if remap_homierl_policy_actions:
        if env.num_actions != 12:
            raise ValueError(f"HomieRL action remap requires env.num_actions=12, got {env.num_actions}")
        homierl_to_isaaclab_idx = torch.tensor(HOMIERL_TO_ISAACLAB, device=env.device, dtype=torch.long)
        isaaclab_to_homierl_idx = torch.tensor(ISAACLAB_TO_HOMIERL, device=env.device, dtype=torch.long)
        print("[INFO] HomieRL action remap enabled: policy(H) -> env(I), obs last_action(I) -> policy(H)")

    resumed_total = 0
    resumed_recent = 0
    progress_interval = 200
    action_dim_checked = False
    diag = _init_play_diagnostics(env)

    obs, _ = env.reset()
    if args_cli.stable_upper_body:
        _enforce_upper_body_hold_runtime(env)
    if enforce_fixed_commands:
        _enforce_fixed_commands(env, args_cli.cmd_lin_x, args_cli.cmd_lin_y, args_cli.cmd_yaw, cmd_height)
    _update_play_diagnostics(env, diag, step_id=0)
    if _ensure_timeline_playing(simulation_app):
        resumed_total += 1
        resumed_recent += 1
        print("[INFO] Timeline auto-started after reset.")
    else:
        print("[INFO] Timeline already running after reset.")

    steps = 0
    while simulation_app.is_running():
        if _ensure_timeline_playing(simulation_app):
            resumed_total += 1
            resumed_recent += 1
        if args_cli.stable_upper_body:
            _enforce_upper_body_hold_runtime(env)
        if enforce_fixed_commands:
            _enforce_fixed_commands(env, args_cli.cmd_lin_x, args_cli.cmd_lin_y, args_cli.cmd_yaw, cmd_height)
        with torch.inference_mode():
            policy_obs = obs
            if args_cli.policy_pt is not None and obs_mode == "homierl":
                policy_obs = _preprocess_obs_for_homierl(
                    obs=obs,
                    num_one_step_obs=env.num_one_step_obs,
                    actor_history_length=env.actor_history_length,
                    isaaclab_to_homierl_idx=isaaclab_to_homierl_idx,
                )
            actions = policy(policy_obs)
            if remap_homierl_policy_actions:
                if actions.ndim != 2:
                    raise ValueError(f"Expected action shape [batch, action_dim], got {tuple(actions.shape)}")
                if not action_dim_checked:
                    if actions.shape[-1] != 12:
                        raise ValueError(
                            "HomieRL action remap requires policy output action_dim=12, "
                            f"got {actions.shape[-1]}"
                        )
                    action_dim_checked = True
                actions = actions.index_select(dim=-1, index=homierl_to_isaaclab_idx)
            action_mean_abs = float(actions.abs().mean().item())
            action_max_abs = float(actions.abs().max().item())
            obs, _, _, _, _, _, _ = env.step(actions)
        # Keep Kit GUI/event loop ticking in GUI mode for smooth auto-run behavior.
        simulation_app.update()
        steps += 1
        _update_play_diagnostics(env, diag, step_id=steps)
        if steps % progress_interval == 0:
            step_goal = str(args_cli.steps) if args_cli.steps > 0 else "inf"
            cmd_dbg = "cmd=NA"
            vel_dbg = "v_w=NA, v_b=NA, yaw=NA, yaw_err=NA, step_cv=NA"
            try:
                vel_cmd = env.unwrapped.command_manager.get_command("base_velocity")[0].detach().cpu()
                h_cmd = float(env.unwrapped.command_manager.get_command("base_height")[0, 0].item())
                cmd_dbg = (
                    f"cmd(vx={float(vel_cmd[0]):.2f}, vy={float(vel_cmd[1]):.2f}, "
                    f"yaw={float(vel_cmd[2]):.2f}, h={h_cmd:.2f})"
                )
                v_w = diag["v_world"][0].detach().cpu()
                v_b = diag["v_body"][0].detach().cpu()
                yaw = float(diag["yaw"][0].item())
                yaw_err = float(diag["yaw_err"][0].item())
                cv = float(diag["cadence_cv"][0].item())
                step_cv = "NA" if cv <= 0.0 else f"{cv:.3f}"
                vel_dbg = (
                    f"v_w(vx={float(v_w[0]):.2f}, vy={float(v_w[1]):.2f}, vz={float(v_w[2]):.2f}), "
                    f"v_b(vx={float(v_b[0]):.2f}, vy={float(v_b[1]):.2f}, vz={float(v_b[2]):.2f}), "
                    f"yaw={yaw:.2f}, yaw_err={yaw_err:.2f}, step_cv={step_cv}"
                )
            except Exception:
                pass
            print(
                f"[INFO] Play progress: step={steps}/{step_goal}, "
                f"auto_resumes_total={resumed_total}, auto_resumes_recent={resumed_recent}, "
                f"{cmd_dbg}, {vel_dbg}, action(mean|a|={action_mean_abs:.3f}, max|a|={action_max_abs:.3f})"
            )
            resumed_recent = 0
        if args_cli.steps > 0 and steps >= args_cli.steps:
            print(f"[INFO] Reached requested steps ({args_cli.steps}). Stopping play loop.")
            break

    print(f"[INFO] Play finished: steps={steps}, auto_resumes_total={resumed_total}")
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
