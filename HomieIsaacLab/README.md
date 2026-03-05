# HomieIsaacLab

Isaac Lab training workspace for HOMIE-style locomotion with G1 Inspire (5-finger hands), isolated from legacy `HomieRL` and `MujocoDeploy`.

## Scope

- Keep original OpenHomie IsaacGym and MuJoCo code untouched.
- Train in Isaac Lab using HOMIE-style observation/reward/curriculum.
- Policy output is leg-only 12D actions.
- Include HIM estimator + swap/symmetry losses.

## Version Lock

- Target Isaac Lab: `2.1.x`
- This workspace was scaffolded on: `2026-02-27`
- Detected local IsaacLab repo (for reference):
  - `/home/leggedai/Documents/robotics/unitree/Isaac/IsaacLab` (local VERSION may differ)

See `ENV_LOCK.md` for environment pinning.

## Layout

- `assets/robots/g1_inspire/`: copied local robot assets.
- `source/homieisaaclab/`: python package (tasks, robot cfg, HIM stack).
- `scripts/rsl_rl/train_homie.py`: train entrypoint using HIM runner.
- `scripts/rsl_rl/play_homie.py`: play/export entrypoint.

## Quick Start (after Isaac Lab 2.1 env is prepared)

```bash
cd /home/leggedai/Documents/robotics/Isaacgym_homie/src/OpenHomie/HomieIsaacLab
pip install -e source/homieisaaclab
python scripts/list_envs.py
python scripts/random_agent.py --task Homie-Velocity-Flat-G1Inspire-v0 --num_envs 32 --headless
python scripts/rsl_rl/train_homie.py --task Homie-Velocity-Flat-G1Inspire-v0 --num_envs 512 --headless
python scripts/rsl_rl/play_homie.py --task Homie-Velocity-Flat-G1Inspire-Play-v0 --headless
```

`play_homie.py` loads the latest checkpoint by default and exports:
- `.../exported/policy.pt`
- `.../exported/policy.onnx`

## Notes

- This workspace deliberately does not modify:
  - `OpenHomie/HomieRL`
  - `OpenHomie/MujocoDeploy`
- MuJoCo deployment compatibility is intentionally out of current phase.
