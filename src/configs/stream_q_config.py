from typing import Literal

from pydantic import BaseModel


class StreamQConfig(BaseModel):
    """Stream-Q, fixed to the paper's prescribed configuration (Elsayed et al.,
    arXiv:2410.14606v3, Atari setting). See CLAUDE.md for assumptions."""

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

    # Stream-Q hyperparameters (paper defaults)
    gamma: float = 0.99
    trace_lambda: float = 0.8
    lr: float = 3e-4  # step size alpha
    beta: float = 0.99995  # StreamingOptimizer retained fraction
    eps: float = 1e-8  # small number for numerical stability

    # epsilon-greedy: 1 -> 0.01 linearly over the first 5% of total_steps
    start_epsilon: float = 1.0
    end_epsilon: float = 0.01
    explore_frac: float = 0.05

    # training loop
    total_steps: int = 1_000_000
    logging_freq: int = 1_000
