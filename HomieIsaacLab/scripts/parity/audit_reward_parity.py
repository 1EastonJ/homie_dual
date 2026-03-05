#!/usr/bin/env python3
"""Static Gym-vs-Lab reward parity audit for HOMIE compat mode."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from homieisaaclab.tasks.manager_based.locomotion.velocity.config.g1_inspire.flat_env_cfg import (
    HOMIERL_COMPAT_REWARD_WEIGHTS,
    HomieVelocityFlatG1InspireEnvCfg,
    apply_homierl_compat_reward_profile,
)


def _eval_number(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_number(node.operand)
    raise ValueError(f"Unsupported numeric expression in Gym reward config: {ast.dump(node)}")


def _extract_gym_reward_scales(gym_cfg_path: Path) -> dict[str, float]:
    source = gym_cfg_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    scales: dict[str, float] = {}

    class_node = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "G1RoughCfg"),
        None,
    )
    if class_node is None:
        raise RuntimeError(f"Could not find class G1RoughCfg in {gym_cfg_path}")

    rewards_node = next(
        (n for n in class_node.body if isinstance(n, ast.ClassDef) and n.name == "rewards"),
        None,
    )
    if rewards_node is None:
        raise RuntimeError(f"Could not find class rewards inside G1RoughCfg in {gym_cfg_path}")

    scales_node = next(
        (n for n in rewards_node.body if isinstance(n, ast.ClassDef) and n.name == "scales"),
        None,
    )
    if scales_node is None:
        raise RuntimeError(f"Could not find class scales inside rewards in {gym_cfg_path}")

    for stmt in scales_node.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            scales[stmt.targets[0].id] = _eval_number(stmt.value)

    if not scales:
        raise RuntimeError(f"No reward scales parsed from {gym_cfg_path}")
    return scales


def _extract_lab_compat_reward_weights() -> dict[str, float]:
    cfg = HomieVelocityFlatG1InspireEnvCfg()
    apply_homierl_compat_reward_profile(cfg.rewards)

    weights: dict[str, float] = {}
    for term_name in HOMIERL_COMPAT_REWARD_WEIGHTS:
        term_cfg = getattr(cfg.rewards, term_name, None)
        if term_cfg is None:
            continue
        weights[term_name] = float(term_cfg.weight)
    return weights


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    gym_cfg_path = repo_root / "HomieRL" / "legged_gym" / "legged_gym" / "envs" / "g1" / "g1_29dof_config.py"

    gym_weights = _extract_gym_reward_scales(gym_cfg_path)
    lab_weights = _extract_lab_compat_reward_weights()

    missing = sorted(set(gym_weights) - set(lab_weights))
    extra = sorted(set(lab_weights) - set(gym_weights))

    mismatches = []
    for name in sorted(set(gym_weights) & set(lab_weights)):
        gw = float(gym_weights[name])
        lw = float(lab_weights[name])
        if abs(gw - lw) > 1.0e-12:
            mismatches.append({"term": name, "gym": gw, "lab": lw, "diff": lw - gw})

    print("Gym reward scales:")
    print(json.dumps(gym_weights, indent=2, sort_keys=True))
    print("Lab compat reward scales:")
    print(json.dumps(lab_weights, indent=2, sort_keys=True))
    print("Missing in Lab:", missing)
    print("Extra in Lab:", extra)
    print("Weight mismatches:")
    print(json.dumps(mismatches, indent=2))

    if missing or extra or mismatches:
        return 1
    print("[PASS] Gym/Lab reward term names and weights match in compat mode.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
