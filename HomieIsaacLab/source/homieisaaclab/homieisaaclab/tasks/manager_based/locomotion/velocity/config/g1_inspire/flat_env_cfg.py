"""Manager-based HOMIE-style flat-terrain env config for G1 Inspire."""

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR

from homieisaaclab.robots.g1_inspire import (
    ANKLE_ROLL_JOINTS,
    ACTUATED_NON_HAND_JOINTS,
    DISTURBED_UPPER_BODY_JOINTS,
    EXPECTED_TOTAL_DOF,
    G1_INSPIRE_HOMIE_CFG,
    KNEE_JOINTS,
    LEG_ACTION_JOINTS,
)

from . import mdp

POLICY_ONE_STEP_DIM = 10 + 2 * EXPECTED_TOTAL_DOF + len(LEG_ACTION_JOINTS)
CRITIC_ONE_STEP_DIM = POLICY_ONE_STEP_DIM + 3

ANKLE_CONTACT_BODY_NAMES = ["left_ankle_roll_link", "right_ankle_roll_link"]
LEFT_FOOT_POINT_BODY_NAMES = ["left_foot_front_link", "left_foot_mid_link", "left_foot_hind_link"]
RIGHT_FOOT_POINT_BODY_NAMES = ["right_foot_front_link", "right_foot_mid_link", "right_foot_hind_link"]
KNEE_BODY_NAMES = ["left_knee_link", "left_hip_yaw_link", "right_knee_link", "right_hip_yaw_link"]
LEG_SELF_COLLISION_BODY_NAMES = [
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
]

HOMIERL_COMPAT_REWARD_WEIGHTS = {
    "tracking_x_vel": 1.5,
    "tracking_y_vel": 1.0,
    "tracking_ang_vel": 2.0,
    "lin_vel_z": -0.5,
    "ang_vel_xy": -0.025,
    "orientation": -1.5,
    "action_rate": -0.01,
    "tracking_base_height": 2.0,
    "deviation_hip_joint": -0.2,
    "deviation_ankle_joint": -0.5,
    "deviation_knee_joint": -0.75,
    "dof_acc": -2.5e-7,
    "dof_pos_limits": -2.0,
    "feet_air_time": 0.05,
    "feet_clearance": -0.25,
    "feet_distance_lateral": 0.5,
    "knee_distance_lateral": 1.0,
    "feet_ground_parallel": -2.0,
    "feet_parallel": -3.0,
    "smoothness": -0.05,
    "joint_power": -2.0e-5,
    "feet_stumble": -1.5,
    "torques": -2.5e-6,
    "dof_vel": -1.0e-4,
    "dof_vel_limits": -2.0e-3,
    "torque_limits": -0.1,
    "no_fly": 0.75,
    "joint_tracking_error": -0.1,
    "feet_slip": -0.25,
    "feet_contact_forces": -2.5e-4,
    "contact_momentum": 2.5e-4,
    "action_vanish": -1.0,
    "stand_still": -0.15,
}


def apply_homierl_compat_reward_profile(rewards_cfg) -> None:
    """Apply Gym-equivalent reward weights in-place."""
    for term_name, weight in HOMIERL_COMPAT_REWARD_WEIGHTS.items():
        if hasattr(rewards_cfg, term_name):
            getattr(rewards_cfg, term_name).weight = float(weight)
    if hasattr(rewards_cfg, "termination_penalty"):
        rewards_cfg.termination_penalty.weight = 0.0


@configclass
class HomieSceneCfg(InteractiveSceneCfg):
    """Flat terrain scene with G1 Inspire and contact sensors."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        terrain_generator=None,
        max_init_terrain_level=None,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = MISSING
    height_scanner = None
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class CommandsCfg:
    """Command manager terms."""

    base_velocity = mdp.HomieVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(4.0, 4.0),
        velocity_active_threshold=0.5,
        ranges=mdp.HomieVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.8, 1.2),
            lin_vel_y=(-0.5, 0.5),
            ang_vel_z=(-0.8, 0.8),
        ),
    )
    base_height = mdp.HomieHeightCommandCfg(
        asset_name="robot",
        resampling_time_range=(4.0, 4.0),
        base_height_target=0.74,
        height_active_threshold=(1.0 / 3.0),
        ranges=mdp.HomieHeightCommandCfg.Ranges(height_delta=(-0.5, 0.0)),
    )


@configclass
class ActionsCfg:
    """Action manager terms."""

    leg_action = mdp.HomieLegJointActionCfg(
        asset_name="robot",
        joint_names=LEG_ACTION_JOINTS,
        upper_joint_names=DISTURBED_UPPER_BODY_JOINTS,
        scale=0.25,
        use_default_offset=True,
        upper_interval_s=1.0,
        init_upper_ratio=0.0,
        curriculum_steps=20000,
        randomize_joint_injection=True,
        joint_injection_range=(-0.05, 0.05),
        randomize_actuation_offset=True,
        actuation_offset_range=(-0.05, 0.05),
        delay=True,
        delay_max_steps=3,
    )


@configclass
class ObservationsCfg:
    """Observation manager terms."""

    @configclass
    class PolicyCfg(ObsGroup):
        one_step = ObsTerm(func=mdp.homie_policy_one_step_obs)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 6
            self.flatten_history_dim = True

    @configclass
    class CriticCfg(ObsGroup):
        one_step = ObsTerm(func=mdp.homie_critic_one_step_obs)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 1
            self.flatten_history_dim = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """Domain randomization and resets."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.1, 3.0),
            "dynamic_friction_range": (0.1, 3.0),
            "restitution_range": (0.0, 1.0),
            "num_buckets": 128,
        },
    )
    payload_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-5.0, 10.0),
            "operation": "add",
        },
    )
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.9, 1.1),
            "damping_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )
    joint_friction = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "friction_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["torso_link"]),
            "force_range": (0.0, 0.0),
            "torque_range": (0.0, 0.0),
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)},
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale_subset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=ACTUATED_NON_HAND_JOINTS),
            "position_range": (0.8, 1.2),
            "position_offset_range": (-0.1, 0.1),
            "velocity_range": (0.0, 0.0),
        },
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 4.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class RewardsCfg:
    """HOMIE-style reward terms."""

    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    tracking_x_vel = RewTerm(func=mdp.track_x_vel_exp, weight=1.5, params={"command_name": "base_velocity", "std": 0.5})
    tracking_y_vel = RewTerm(func=mdp.track_y_vel_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5})
    tracking_ang_vel = RewTerm(
        func=mdp.track_yaw_vel_exp, weight=2.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    tracking_base_height = RewTerm(
        func=mdp.track_base_height_exp,
        weight=2.0,
        params={
            "command_name": "base_height",
            "foot_cfg": SceneEntityCfg("robot", body_names=ANKLE_CONTACT_BODY_NAMES),
            "sole_offset": 0.02,
        },
    )
    lin_vel_z = RewTerm(func=mdp.lin_vel_z_l2_gated, weight=-0.5)
    ang_vel_xy = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.025)
    orientation = RewTerm(func=mdp.orientation_l2, weight=-1.5)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    deviation_hip_joint = RewTerm(func=mdp.deviation_hip_joint, weight=0.0)
    deviation_ankle_joint = RewTerm(
        func=mdp.deviation_ankle_joint,
        weight=0.0,
        params={"ankle_joint_cfg": SceneEntityCfg("robot", joint_names=ANKLE_ROLL_JOINTS)},
    )
    deviation_knee_joint = RewTerm(
        func=mdp.deviation_knee_joint,
        weight=0.0,
        params={"knee_joint_cfg": SceneEntityCfg("robot", joint_names=KNEE_JOINTS)},
    )
    dof_acc = RewTerm(func=mdp.dof_acc_l2_lower, weight=-2.5e-7)
    dof_pos_limits = RewTerm(func=mdp.dof_pos_limits_lower, weight=-2.0, params={"soft_limit": 0.975})
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_gym,
        weight=0.05,
        params={
            "command_name_vel": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=ANKLE_CONTACT_BODY_NAMES),
            "threshold": 0.5,
        },
    )
    feet_clearance = RewTerm(
        func=mdp.feet_clearance,
        weight=0.0,
        params={
            "left_foot_cfg": SceneEntityCfg("robot", body_names=LEFT_FOOT_POINT_BODY_NAMES),
            "right_foot_cfg": SceneEntityCfg("robot", body_names=RIGHT_FOOT_POINT_BODY_NAMES),
            "clearance_height_target": 0.14,
        },
    )
    feet_distance_lateral = RewTerm(
        func=mdp.feet_distance_lateral_penalty,
        weight=-0.5,
        params={
            "foot_cfg": SceneEntityCfg("robot", body_names=ANKLE_CONTACT_BODY_NAMES),
            "min_dist": 0.2,
            "max_dist": 0.35,
        },
    )
    knee_distance_lateral = RewTerm(
        func=mdp.knee_distance_lateral_penalty,
        weight=-1.0,
        params={
            "knee_cfg": SceneEntityCfg("robot", body_names=KNEE_BODY_NAMES),
            "min_dist": 0.2,
            "max_dist": 0.35,
        },
    )
    feet_ground_parallel = RewTerm(
        func=mdp.feet_ground_parallel,
        weight=0.0,
        params={
            "left_foot_cfg": SceneEntityCfg("robot", body_names=LEFT_FOOT_POINT_BODY_NAMES),
            "right_foot_cfg": SceneEntityCfg("robot", body_names=RIGHT_FOOT_POINT_BODY_NAMES),
            "foot_contact_cfg": SceneEntityCfg("contact_forces", body_names=ANKLE_CONTACT_BODY_NAMES),
        },
    )
    feet_parallel = RewTerm(
        func=mdp.feet_parallel_penalty,
        weight=-3.0,
        params={
            "left_foot_cfg": SceneEntityCfg("robot", body_names=LEFT_FOOT_POINT_BODY_NAMES),
            "right_foot_cfg": SceneEntityCfg("robot", body_names=RIGHT_FOOT_POINT_BODY_NAMES),
        },
    )
    smoothness = RewTerm(func=mdp.smoothness_l2, weight=-0.05)
    joint_power = RewTerm(func=mdp.joint_power_penalty, weight=-2e-5)
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=0.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=ANKLE_CONTACT_BODY_NAMES)},
    )
    torques = RewTerm(func=mdp.torques_l2_lower, weight=-2.5e-6)
    dof_vel = RewTerm(func=mdp.dof_vel_l2_lower, weight=-1.0e-4)
    dof_vel_limits = RewTerm(func=mdp.dof_vel_limits_lower, weight=0.0, params={"soft_limit": 0.80})
    torque_limits = RewTerm(
        func=mdp.torque_limits_lower,
        weight=0.0,
        params={"soft_limit": 0.95},
    )
    no_fly = RewTerm(
        func=mdp.no_fly,
        weight=0.0,
        params={"command_name_vel": "base_velocity", "sensor_cfg": SceneEntityCfg("contact_forces", body_names=ANKLE_CONTACT_BODY_NAMES)},
    )
    joint_tracking_error = RewTerm(func=mdp.joint_tracking_error_lower, weight=0.0)
    feet_slip = RewTerm(
        func=mdp.feet_slip_penalty,
        weight=-0.25,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=ANKLE_CONTACT_BODY_NAMES)},
    )
    feet_contact_forces = RewTerm(
        func=mdp.feet_contact_forces_penalty,
        weight=-2.5e-4,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=ANKLE_CONTACT_BODY_NAMES),
            "max_force": 400.0,
        },
    )
    contact_momentum = RewTerm(
        func=mdp.contact_momentum,
        weight=0.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=ANKLE_CONTACT_BODY_NAMES)},
    )
    action_vanish = RewTerm(func=mdp.action_vanish_penalty, weight=-1.0)
    stand_still = RewTerm(
        func=mdp.stand_still,
        weight=0.0,
        params={
            "command_name_vel": "base_velocity",
            "command_name_height": "base_height",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=ANKLE_CONTACT_BODY_NAMES),
        },
    )
    anti_stall = RewTerm(
        func=mdp.anti_stall_penalty,
        weight=0.0,
        params={
            "command_name_vel": "base_velocity",
            "cmd_speed_threshold": 0.2,
            "target_speed_scale": 0.7,
            "target_speed_min": 0.25,
            "target_speed_max": 0.9,
        },
    )
    world_lateral_drift = RewTerm(
        func=mdp.world_lateral_drift_penalty,
        weight=0.0,
        params={
            "command_name_vel": "base_velocity",
            "cmd_x_threshold": 0.2,
            "vy_tolerance": 0.1,
            "yaw_tolerance": 0.1,
        },
    )
    heading_hold = RewTerm(
        func=mdp.heading_hold_penalty,
        weight=0.0,
        params={
            "command_name_vel": "base_velocity",
            "cmd_x_threshold": 0.2,
            "vy_tolerance": 0.1,
            "yaw_tolerance": 0.1,
        },
    )
    cadence_evenness = RewTerm(
        func=mdp.cadence_evenness_penalty,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=ANKLE_CONTACT_BODY_NAMES),
            "command_name_vel": "base_velocity",
            "cmd_speed_threshold": 0.2,
            "contact_threshold": 1.0,
        },
    )
    leg_self_collision = RewTerm(
        func=mdp.leg_self_collision_penalty,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=LEG_SELF_COLLISION_BODY_NAMES),
            "force_threshold": 5.0,
            "normalization": 100.0,
        },
    )


@configclass
class TerminationsCfg:
    """Termination terms."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    torso_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["torso_link"]), "threshold": 1.0},
    )
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})
    root_height = DoneTerm(func=mdp.root_height_below, params={"minimum_height": 0.35})


@configclass
class CurriculumCfg:
    """Curriculum terms."""

    action_curriculum = CurrTerm(func=mdp.update_action_curriculum_homie)
    command_mode_ratios = CurrTerm(func=mdp.command_mode_ratios)


@configclass
class HomieVelocityFlatG1InspireEnvCfg(ManagerBasedRLEnvCfg):
    """HOMIE-style flat locomotion env config for G1 Inspire."""

    scene: HomieSceneCfg = HomieSceneCfg(num_envs=4096, env_spacing=3.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    # used by wrappers and runner glue
    num_dofs: int = EXPECTED_TOTAL_DOF
    num_lower_dof: int = len(LEG_ACTION_JOINTS)
    num_one_step_observations: int = POLICY_ONE_STEP_DIM
    num_one_step_privileged_observations: int = CRITIC_ONE_STEP_DIM
    num_actor_history: int = 6
    num_critic_history: int = 1

    def __post_init__(self):
        # Set task timing before parent post-init so any base validations/computations
        # see the intended control decimation and episode duration.
        self.decimation = 4
        self.episode_length_s = 20.0
        super().__post_init__()
        self.scene.robot = G1_INSPIRE_HOMIE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt


@configclass
class HomieVelocityFlatG1InspireEnvCfg_PLAY(HomieVelocityFlatG1InspireEnvCfg):
    """Play config variant for HOMIE G1 Inspire flat env."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.episode_length_s = 40.0

        self.commands.base_velocity.ranges.lin_vel_x = (1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
        self.commands.base_velocity.velocity_active_threshold = -1.0

        # Force fixed nominal base height while keeping Homie height command form.
        self.commands.base_height.base_height_target = 0.74
        # Keep PLAY default inside train support range [0.24, 0.74].
        self.commands.base_height.ranges.height_delta = (0.0, 0.0)
        self.commands.base_height.height_active_threshold = 2.0

        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
