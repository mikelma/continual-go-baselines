from typing import Literal

from pydantic import BaseModel


class StreamACConfig(BaseModel):
    """Stream-AC, fixed to the paper's prescribed configuration (Elsayed et al.,
    arXiv:2410.14606v3). See CLAUDE.md for assumptions."""

    # wandb
    wandb: bool = True
    # seeding
    seed: int = 42
    # number of independent seeds vmapped in one process (seed i uses seed + i)
    num_seeds: int = 1

    # network: "resnet" = same ResNet trunk as DQN/PPO, Stream-X style;
    # "minatar" = the reference code's MinAtar network (conv 16 -> hidden_size)
    network: Literal["resnet", "minatar"] = "resnet"
    num_channels: int = 128  # resnet only
    num_blocks: int = 6  # resnet only
    hidden_size: int = 128  # minatar only
    sparsity: float = 0.95  # SparseInit sparsity ratio s

    # Stream-AC hyperparameters (paper defaults)
    gamma: float = 0.99
    trace_lambda: float = 0.8
    policy_lr: float = 1e-4  # alpha_pi
    value_lr: float = 2e-4  # alpha_v
    entropy_coef: float = 0.01  # tau
    beta: float = 0.99995  # StreamingOptimizer retained fraction
    eps: float = 1e-8  # small number for numerical stability

    # training loop
    total_steps: int = 1_000_000
    logging_freq: int = 1_000
