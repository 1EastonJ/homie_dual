# Environment Lock

## Pinned Target

- Isaac Lab: `2.1.x`
- Python: `3.10` or `3.11` (match Isaac Lab 2.1 docs)
- Torch/CUDA: use the versions required by Isaac Lab 2.1 package set.

## Isolation Rules

1. Do not reuse `OpenHomie/.venv`.
2. Do not overwrite local IsaacLab 2.2.1 installation.
3. Install `homieisaaclab` package in editable mode into the Isaac Lab 2.1 environment only.

## Reference Paths

- OpenHomie workspace:
  - `/home/leggedai/Documents/robotics/Isaacgym_homie/src/OpenHomie`
- HomieIsaacLab workspace:
  - `/home/leggedai/Documents/robotics/Isaacgym_homie/src/OpenHomie/HomieIsaacLab`
