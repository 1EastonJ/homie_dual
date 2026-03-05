"""G1 Inspire robot config and kinematic mappings for HomieIsaacLab."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

PROJECT_ROOT = Path(__file__).resolve().parents[4]
ASSET_ROOT = PROJECT_ROOT / "assets" / "robots" / "g1_inspire"
URDF_PATH = str(ASSET_ROOT / "g1_inspire_hand.urdf")
URDF_CACHE_DIR = str(ASSET_ROOT / ".urdf_autogen")
MESH_ROOT = ASSET_ROOT / "meshes"
MESH_G1_ROOT = MESH_ROOT / "g1"
EXPECTED_TOTAL_DOF = 27
EXPECTED_ACTUATED_DOF = 27

ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425

LEG_ACTION_JOINTS = [
    # Keep lower-action ordering aligned with HomieRL/URDF DOF order.
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]

LEFT_HAND_INDEPENDENT_JOINTS = [
    "L_thumb_proximal_yaw_joint",
    "L_thumb_proximal_pitch_joint",
    "L_index_proximal_joint",
    "L_middle_proximal_joint",
    "L_ring_proximal_joint",
    "L_pinky_proximal_joint",
]

RIGHT_HAND_INDEPENDENT_JOINTS = [
    "R_thumb_proximal_yaw_joint",
    "R_thumb_proximal_pitch_joint",
    "R_index_proximal_joint",
    "R_middle_proximal_joint",
    "R_ring_proximal_joint",
    "R_pinky_proximal_joint",
]

LEFT_ARM_JOINTS = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]

RIGHT_ARM_JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

UPPER_BODY_JOINTS = [
    "waist_yaw_joint",
    *LEFT_ARM_JOINTS,
    *RIGHT_ARM_JOINTS,
]
DISTURBED_UPPER_BODY_JOINTS = [
    "waist_yaw_joint",
    *LEFT_ARM_JOINTS,
    *RIGHT_ARM_JOINTS,
]
FIXED_HAND_JOINTS: list[str] = []
ACTUATED_NON_HAND_JOINTS = LEG_ACTION_JOINTS + DISTURBED_UPPER_BODY_JOINTS

ALL_ACTUATED_JOINTS = LEG_ACTION_JOINTS + UPPER_BODY_JOINTS

CRITICAL_JOINTS = [
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
]

HIP_YAW_JOINTS = ["left_hip_yaw_joint", "right_hip_yaw_joint"]
HIP_ROLL_JOINTS = ["left_hip_roll_joint", "right_hip_roll_joint"]
HIP_PITCH_JOINTS = ["left_hip_pitch_joint", "right_hip_pitch_joint"]
KNEE_JOINTS = ["left_knee_joint", "right_knee_joint"]
ANKLE_PITCH_JOINTS = ["left_ankle_pitch_joint", "right_ankle_pitch_joint"]
ANKLE_ROLL_JOINTS = ["left_ankle_roll_joint", "right_ankle_roll_joint"]

LEG_MAIN_JOINTS = HIP_YAW_JOINTS + HIP_ROLL_JOINTS + HIP_PITCH_JOINTS + KNEE_JOINTS
FEET_JOINTS = ANKLE_PITCH_JOINTS + ANKLE_ROLL_JOINTS

WAIST_YAW_JOINTS = ["waist_yaw_joint"]

SHOULDER_PITCH_JOINTS = ["left_shoulder_pitch_joint", "right_shoulder_pitch_joint"]
SHOULDER_ROLL_JOINTS = ["left_shoulder_roll_joint", "right_shoulder_roll_joint"]
SHOULDER_YAW_JOINTS = ["left_shoulder_yaw_joint", "right_shoulder_yaw_joint"]
ELBOW_JOINTS = ["left_elbow_joint", "right_elbow_joint"]
WRIST_ROLL_JOINTS = ["left_wrist_roll_joint", "right_wrist_roll_joint"]
WRIST_PITCH_JOINTS = ["left_wrist_pitch_joint", "right_wrist_pitch_joint"]
WRIST_YAW_JOINTS = ["left_wrist_yaw_joint", "right_wrist_yaw_joint"]

ARMS_JOINTS = (
    SHOULDER_PITCH_JOINTS
    + SHOULDER_ROLL_JOINTS
    + SHOULDER_YAW_JOINTS
    + ELBOW_JOINTS
    + WRIST_ROLL_JOINTS
    + WRIST_PITCH_JOINTS
    + WRIST_YAW_JOINTS
)

HANDS_JOINTS = LEFT_HAND_INDEPENDENT_JOINTS + RIGHT_HAND_INDEPENDENT_JOINTS

HOMIE_KP = {
    "hip_yaw": 100.0,
    "hip_roll": 100.0,
    "hip_pitch": 100.0,
    "knee": 150.0,
    "ankle": 40.0,
    "waist": 300.0,
    "shoulder": 200.0,
    "elbow": 100.0,
    "wrist": 20.0,
    "hand": 10.0,
}

HOMIE_KD = {
    "hip_yaw": 2.0,
    "hip_roll": 2.0,
    "hip_pitch": 2.0,
    "knee": 4.0,
    "ankle": 2.0,
    "waist": 5.0,
    "shoulder": 4.0,
    "elbow": 1.0,
    "wrist": 0.5,
    "hand": 2.0,
}


@dataclass(frozen=True)
class JointSpec:
    effort: float | None
    velocity: float | None
    lower: float | None
    upper: float | None
    mimic_of: str | None


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    return float(value)


def _parse_urdf_joint_specs(urdf_path: str) -> dict[str, JointSpec]:
    if not Path(urdf_path).exists():
        raise FileNotFoundError(f"URDF file not found: {urdf_path}")

    tree = ET.parse(urdf_path)
    root = tree.getroot()
    specs: dict[str, JointSpec] = {}

    for joint in root.findall("joint"):
        joint_type = joint.get("type")
        if joint_type not in {"revolute", "continuous"}:
            continue
        name = joint.get("name")
        if not name:
            continue

        limit = joint.find("limit")
        mimic = joint.find("mimic")
        specs[name] = JointSpec(
            effort=_parse_float(limit.get("effort")) if limit is not None else None,
            velocity=_parse_float(limit.get("velocity")) if limit is not None else None,
            lower=_parse_float(limit.get("lower")) if limit is not None else None,
            upper=_parse_float(limit.get("upper")) if limit is not None else None,
            mimic_of=mimic.get("joint") if mimic is not None else None,
        )

    if not specs:
        raise RuntimeError(f"No revolute/continuous joints parsed from URDF: {urdf_path}")
    return specs


def _require_joint_specs(joint_names: list[str], specs: dict[str, JointSpec]) -> None:
    missing_joints = [name for name in joint_names if name not in specs]
    missing_effort = [name for name in joint_names if name in specs and specs[name].effort is None]
    missing_velocity = [name for name in joint_names if name in specs and specs[name].velocity is None]

    if missing_joints or missing_effort or missing_velocity:
        sections: list[str] = []
        if missing_joints:
            sections.append(f"missing joints: {missing_joints}")
        if missing_effort:
            sections.append(f"missing effort limits: {missing_effort}")
        if missing_velocity:
            sections.append(f"missing velocity limits: {missing_velocity}")
        raise RuntimeError("Invalid URDF actuator specification; " + "; ".join(sections))


def _build_effort_velocity_dict(joint_names: list[str], specs: dict[str, JointSpec]) -> tuple[dict[str, float], dict[str, float]]:
    _require_joint_specs(joint_names, specs)
    effort = {name: float(specs[name].effort) for name in joint_names}
    velocity = {name: float(specs[name].velocity) for name in joint_names}
    return effort, velocity


def _build_position_limit_dict(joint_names: list[str], specs: dict[str, JointSpec]) -> dict[str, tuple[float, float]]:
    missing_lower = [name for name in joint_names if name in specs and specs[name].lower is None]
    missing_upper = [name for name in joint_names if name in specs and specs[name].upper is None]
    if missing_lower or missing_upper:
        sections: list[str] = []
        if missing_lower:
            sections.append(f"missing lower limits: {missing_lower}")
        if missing_upper:
            sections.append(f"missing upper limits: {missing_upper}")
        raise RuntimeError("Invalid URDF position limits; " + "; ".join(sections))
    return {name: (float(specs[name].lower), float(specs[name].upper)) for name in joint_names}


def _constant_dict(joint_names: list[str], value: float) -> dict[str, float]:
    return {name: float(value) for name in joint_names}


def _select_joint_values(joint_names: list[str], values: dict[str, float]) -> dict[str, float]:
    return {name: float(values[name]) for name in joint_names}


JOINT_SPECS = _parse_urdf_joint_specs(URDF_PATH)
_require_joint_specs(ALL_ACTUATED_JOINTS, JOINT_SPECS)
ACTUATED_EFFORT_LIMITS, ACTUATED_VELOCITY_LIMITS = _build_effort_velocity_dict(ALL_ACTUATED_JOINTS, JOINT_SPECS)
ACTUATED_POSITION_LIMITS = _build_position_limit_dict(ALL_ACTUATED_JOINTS, JOINT_SPECS)

LEG_ARMATURE = {
    **_constant_dict(HIP_YAW_JOINTS, ARMATURE_7520_14),
    **_constant_dict(HIP_PITCH_JOINTS, ARMATURE_7520_14),
    **_constant_dict(HIP_ROLL_JOINTS, ARMATURE_7520_22),
    **_constant_dict(KNEE_JOINTS, ARMATURE_7520_22),
}
FEET_ARMATURE = _constant_dict(FEET_JOINTS, 2.0 * ARMATURE_5020)
WAIST_YAW_ARMATURE = _constant_dict(WAIST_YAW_JOINTS, ARMATURE_7520_14)
ARMS_ARMATURE = {
    **_constant_dict(SHOULDER_PITCH_JOINTS, ARMATURE_5020),
    **_constant_dict(SHOULDER_ROLL_JOINTS, ARMATURE_5020),
    **_constant_dict(SHOULDER_YAW_JOINTS, ARMATURE_5020),
    **_constant_dict(ELBOW_JOINTS, ARMATURE_5020),
    **_constant_dict(WRIST_ROLL_JOINTS, ARMATURE_5020),
    **_constant_dict(WRIST_PITCH_JOINTS, ARMATURE_4010),
    **_constant_dict(WRIST_YAW_JOINTS, ARMATURE_4010),
}

LEG_STIFFNESS = {
    **_constant_dict(HIP_YAW_JOINTS, HOMIE_KP["hip_yaw"]),
    **_constant_dict(HIP_ROLL_JOINTS, HOMIE_KP["hip_roll"]),
    **_constant_dict(HIP_PITCH_JOINTS, HOMIE_KP["hip_pitch"]),
    **_constant_dict(KNEE_JOINTS, HOMIE_KP["knee"]),
}
LEG_DAMPING = {
    **_constant_dict(HIP_YAW_JOINTS, HOMIE_KD["hip_yaw"]),
    **_constant_dict(HIP_ROLL_JOINTS, HOMIE_KD["hip_roll"]),
    **_constant_dict(HIP_PITCH_JOINTS, HOMIE_KD["hip_pitch"]),
    **_constant_dict(KNEE_JOINTS, HOMIE_KD["knee"]),
}

FEET_STIFFNESS = _constant_dict(FEET_JOINTS, HOMIE_KP["ankle"])
FEET_DAMPING = _constant_dict(FEET_JOINTS, HOMIE_KD["ankle"])

WAIST_YAW_STIFFNESS = _constant_dict(WAIST_YAW_JOINTS, HOMIE_KP["waist"])
WAIST_YAW_DAMPING = _constant_dict(WAIST_YAW_JOINTS, HOMIE_KD["waist"])

ARMS_STIFFNESS = {
    **_constant_dict(SHOULDER_PITCH_JOINTS, HOMIE_KP["shoulder"]),
    **_constant_dict(SHOULDER_ROLL_JOINTS, HOMIE_KP["shoulder"]),
    **_constant_dict(SHOULDER_YAW_JOINTS, HOMIE_KP["shoulder"]),
    **_constant_dict(ELBOW_JOINTS, HOMIE_KP["elbow"]),
    **_constant_dict(WRIST_ROLL_JOINTS, HOMIE_KP["wrist"]),
    **_constant_dict(WRIST_PITCH_JOINTS, HOMIE_KP["wrist"]),
    **_constant_dict(WRIST_YAW_JOINTS, HOMIE_KP["wrist"]),
}
ARMS_DAMPING = {
    **_constant_dict(SHOULDER_PITCH_JOINTS, HOMIE_KD["shoulder"]),
    **_constant_dict(SHOULDER_ROLL_JOINTS, HOMIE_KD["shoulder"]),
    **_constant_dict(SHOULDER_YAW_JOINTS, HOMIE_KD["shoulder"]),
    **_constant_dict(ELBOW_JOINTS, HOMIE_KD["elbow"]),
    **_constant_dict(WRIST_ROLL_JOINTS, HOMIE_KD["wrist"]),
    **_constant_dict(WRIST_PITCH_JOINTS, HOMIE_KD["wrist"]),
    **_constant_dict(WRIST_YAW_JOINTS, HOMIE_KD["wrist"]),
}


G1_INSPIRE_HOMIE_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=URDF_PATH,
        usd_dir=URDF_CACHE_DIR,
        usd_file_name="g1_inspire_hand.usd",
        force_usd_conversion=False,
        make_instanceable=True,
        fix_base=False,
        merge_fixed_joints=False,
        convert_mimic_joints_to_normal_joints=False,
        replace_cylinders_with_capsules=False,
        collider_type="convex_hull",
        self_collision=False,
        collision_from_visuals=False,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="position",
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=100.0, damping=1.0),
        ),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.75),
        joint_pos={
            "left_hip_pitch_joint": -0.1,
            "left_knee_joint": 0.3,
            "left_ankle_pitch_joint": -0.2,
            "right_hip_pitch_joint": -0.1,
            "right_knee_joint": 0.3,
            "right_ankle_pitch_joint": -0.2,
            "waist_yaw_joint": 0.0,
            ".*_shoulder_.*_joint": 0.0,
            ".*_elbow_joint": 0.0,
            ".*_wrist_.*_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        # Lower body uses explicit effort control to match Gym M-mode semantics.
        "legs": IdealPDActuatorCfg(
            joint_names_expr=LEG_MAIN_JOINTS,
            effort_limit=_select_joint_values(LEG_MAIN_JOINTS, ACTUATED_EFFORT_LIMITS),
            effort_limit_sim=_select_joint_values(LEG_MAIN_JOINTS, ACTUATED_EFFORT_LIMITS),
            velocity_limit=_select_joint_values(LEG_MAIN_JOINTS, ACTUATED_VELOCITY_LIMITS),
            velocity_limit_sim=_select_joint_values(LEG_MAIN_JOINTS, ACTUATED_VELOCITY_LIMITS),
            stiffness=0.0,
            damping=0.0,
            armature=LEG_ARMATURE,
        ),
        "feet": IdealPDActuatorCfg(
            joint_names_expr=FEET_JOINTS,
            effort_limit=_select_joint_values(FEET_JOINTS, ACTUATED_EFFORT_LIMITS),
            effort_limit_sim=_select_joint_values(FEET_JOINTS, ACTUATED_EFFORT_LIMITS),
            velocity_limit=_select_joint_values(FEET_JOINTS, ACTUATED_VELOCITY_LIMITS),
            velocity_limit_sim=_select_joint_values(FEET_JOINTS, ACTUATED_VELOCITY_LIMITS),
            stiffness=0.0,
            damping=0.0,
            armature=FEET_ARMATURE,
        ),
        "waist_yaw": ImplicitActuatorCfg(
            joint_names_expr=WAIST_YAW_JOINTS,
            effort_limit_sim=_select_joint_values(WAIST_YAW_JOINTS, ACTUATED_EFFORT_LIMITS),
            velocity_limit_sim=_select_joint_values(WAIST_YAW_JOINTS, ACTUATED_VELOCITY_LIMITS),
            stiffness=WAIST_YAW_STIFFNESS,
            damping=WAIST_YAW_DAMPING,
            armature=WAIST_YAW_ARMATURE,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=ARMS_JOINTS,
            effort_limit_sim=_select_joint_values(ARMS_JOINTS, ACTUATED_EFFORT_LIMITS),
            velocity_limit_sim=_select_joint_values(ARMS_JOINTS, ACTUATED_VELOCITY_LIMITS),
            stiffness=ARMS_STIFFNESS,
            damping=ARMS_DAMPING,
            armature=ARMS_ARMATURE,
        ),
    },
)


def _compute_action_scale(cfg: ArticulationCfg) -> dict[str, float]:
    action_scale: dict[str, float] = {}
    for actuator_cfg in cfg.actuators.values():
        joint_names = list(actuator_cfg.joint_names_expr)
        effort = actuator_cfg.effort_limit_sim
        stiffness = actuator_cfg.stiffness
        if effort is None or stiffness is None:
            continue

        if isinstance(effort, dict):
            effort_dict = {name: float(value) for name, value in effort.items()}
        else:
            effort_dict = _constant_dict(joint_names, float(effort))

        if isinstance(stiffness, dict):
            stiffness_dict = {name: float(value) for name, value in stiffness.items()}
        else:
            stiffness_dict = _constant_dict(joint_names, float(stiffness))

        for name in joint_names:
            if name in effort_dict and name in stiffness_dict and stiffness_dict[name] != 0.0:
                action_scale[name] = 0.25 * effort_dict[name] / stiffness_dict[name]
    return action_scale


G1_ACTION_SCALE = _compute_action_scale(G1_INSPIRE_HOMIE_CFG)


def _mirror_joint_name(name: str) -> str:
    if name.startswith("left_"):
        return "right_" + name[len("left_") :]
    if name.startswith("right_"):
        return "left_" + name[len("right_") :]
    if name.startswith("L_"):
        return "R_" + name[len("L_") :]
    if name.startswith("R_"):
        return "L_" + name[len("R_") :]
    return name


def _mirror_sign(name: str) -> float:
    if "roll" in name or "yaw" in name:
        return -1.0
    return 1.0


def build_mirror_index_and_sign(joint_names: list[str]) -> tuple[list[int], list[float]]:
    name_to_idx = {name: idx for idx, name in enumerate(joint_names)}
    mirror_index: list[int] = []
    mirror_sign: list[float] = []
    for name in joint_names:
        mirror_name = _mirror_joint_name(name)
        mirror_index.append(name_to_idx.get(mirror_name, name_to_idx[name]))
        mirror_sign.append(_mirror_sign(name))
    return mirror_index, mirror_sign


def assert_robot_asset_ready() -> None:
    if not ASSET_ROOT.exists():
        raise FileNotFoundError(f"Asset root not found: {ASSET_ROOT}")
    if not Path(URDF_PATH).exists():
        raise FileNotFoundError(f"URDF file not found: {URDF_PATH}")
    if not MESH_ROOT.exists():
        raise FileNotFoundError(f"Mesh root not found: {MESH_ROOT}")
    if not MESH_G1_ROOT.exists():
        raise FileNotFoundError(f"Expected mesh directory not found: {MESH_G1_ROOT}")


def validate_robot_joints(joint_names: list[str]) -> None:
    if len(joint_names) != EXPECTED_TOTAL_DOF:
        raise RuntimeError(f"Expected {EXPECTED_TOTAL_DOF} total articulation DoF, got {len(joint_names)}.")
    missing = [name for name in CRITICAL_JOINTS if name not in joint_names]
    if missing:
        raise RuntimeError(f"Missing critical joints in articulation: {missing}")


def validate_actuated_joint_names(actuated_joint_names: list[str]) -> None:
    if len(actuated_joint_names) != EXPECTED_ACTUATED_DOF:
        raise RuntimeError(
            f"Expected {EXPECTED_ACTUATED_DOF} actuated joints (27), got {len(actuated_joint_names)}."
        )
    missing = [name for name in ALL_ACTUATED_JOINTS if name not in actuated_joint_names]
    if missing:
        raise RuntimeError(f"Missing expected actuated joints: {missing}")
