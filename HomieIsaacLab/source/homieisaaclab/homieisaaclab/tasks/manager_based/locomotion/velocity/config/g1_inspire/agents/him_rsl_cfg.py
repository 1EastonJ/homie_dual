"""HIM runner configuration for HOMIE G1 Inspire task."""

from isaaclab.utils import configclass


@configclass
class HomiePolicyCfg:
    init_noise_std: float = 1.0
    actor_hidden_dims: list[int] = [512, 256, 256]
    critic_hidden_dims: list[int] = [512, 256, 256]
    activation: str = "elu"


@configclass
class HomieAlgorithmCfg:
    use_flip: bool = True
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    clip_param: float = 0.2
    gamma: float = 0.99
    lam: float = 0.95
    value_loss_coef: float = 1.0
    entropy_coef: float = 0.01
    learning_rate: float = 1.0e-3
    max_grad_norm: float = 1.0
    use_clipped_value_loss: bool = True
    schedule: str = "adaptive"
    desired_kl: float = 0.01
    symmetry_scale: float = 1.0


@configclass
class HomieRunnerInnerCfg:
    policy_class_name: str = "HIMActorCritic"
    algorithm_class_name: str = "HIMPPO"
    num_steps_per_env: int = 50
    max_iterations: int = 100000
    save_interval: int = 200
    experiment_name: str = "homie_velocity_flat_g1_inspire"
    run_name: str = ""
    logger: str = "tensorboard"
    wandb_project: str = ""
    wandb_user: str = ""


@configclass
class HomieHimRunnerCfg:
    """Config object loaded from gym registry under `homie_him_runner_cfg_entry_point`."""

    seed: int = 1
    device: str = "cuda:0"
    clip_actions: float = 100.0
    runner: HomieRunnerInnerCfg = HomieRunnerInnerCfg()
    algorithm: HomieAlgorithmCfg = HomieAlgorithmCfg()
    policy: HomiePolicyCfg = HomiePolicyCfg()
