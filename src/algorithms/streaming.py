"""Shared Stream-X ingredients (StreamingOptimizer,TrackMeanVar (Welford),
NormalizeObservation, ScaleReward, SparseInit). Used by Stream-Q and Stream-AC.
"""

import math
from typing import NamedTuple

import flax
import jax
import jax.numpy as jnp
import optax
from jax.tree_util import tree_map


def kernel_l2_norm(params):
    kernels = optax.tree_utils.tree_get_all_with_path(params, "kernel")
    return optax.tree_utils.tree_norm([v for _, v in kernels], ord=2)


# ---------------------------------------------------------------- StreamingOptimizer


def streaming_optimizer(increment, leaky_max, beta: float, eps: float):
    """v <- max(beta * v, |u|);  return u / (v + eps), v   (element-wise, per leaf)."""
    leaky_max = tree_map(
        lambda v, u: jnp.maximum(beta * v, jnp.abs(u)), leaky_max, increment
    )
    direction = tree_map(lambda u, v: u / (v + eps), increment, leaky_max)
    return direction, leaky_max


# ---------------------------------------------------------------- signal normalization


class MeanVarState(NamedTuple):
    mean: jnp.ndarray
    p: jnp.ndarray  # corrected sum of squares
    count: jnp.ndarray  # number of samples seen (scalar)


def mean_var_init(shape) -> MeanVarState:
    return MeanVarState(
        mean=jnp.zeros(shape, jnp.float32),
        p=jnp.zeros(shape, jnp.float32),
        count=jnp.zeros((), jnp.float32),
    )


def track_mean_var(state: MeanVarState, x):
    """Welford update. Returns the new state and the unbiased sample variance
    (variance is 1 until at least two samples have been seen, as in the paper)."""
    n = state.count + 1.0
    new_mean = state.mean + (x - state.mean) / n
    p = state.p + (x - state.mean) * (x - new_mean)
    var = jnp.where(n >= 2.0, p / jnp.maximum(n - 1.0, 1.0), jnp.ones_like(p))
    return MeanVarState(new_mean, p, n), var


def normalize_observation(state: MeanVarState, obs, eps: float):
    """Update the per-coordinate statistics with obs, then standardize obs."""
    state, var = track_mean_var(state, obs)
    return (obs - state.mean) / jnp.sqrt(var + eps), state


class RewardScaleState(NamedTuple):
    trace: jnp.ndarray  # discounted reward trace U
    stats: MeanVarState  # statistics of U


def reward_scale_init() -> RewardScaleState:
    return RewardScaleState(trace=jnp.zeros((), jnp.float32), stats=mean_var_init(()))


def scale_reward(state: RewardScaleState, reward, gamma: float, eps: float):
    """U <- gamma U + r;  r / sqrt(Var[U] + eps)  (no mean subtraction).
    ContinualGo never terminates, so U is never reset."""
    trace = gamma * state.trace + reward
    stats, var = track_mean_var(state.stats, trace)
    return reward / jnp.sqrt(var + eps), RewardScaleState(trace, stats)


# ---------------------------------------------------------------- SparseInit


def _layer_densities(sizes, scores, sparsity):
    """Allocate (1 - sparsity) * sum(sizes) nonzeros proportional to the scores,
    capping each layer at full density and redistributing the excess."""
    budget = (1.0 - sparsity) * sum(sizes)
    dense = set()
    eps = 0.0
    while True:
        rest = [i for i in range(len(sizes)) if i not in dense]
        if not rest:
            break
        eps = (budget - sum(sizes[i] for i in dense)) / sum(scores[i] for i in rest)
        newly_dense = {i for i in rest if eps * scores[i] >= sizes[i]}
        if not newly_dense:
            break
        dense |= newly_dense
    return [1.0 if i in dense else min(1.0, eps * scores[i] / sizes[i])
            for i in range(len(sizes))]


def sparse_init(params, rng, sparsity: float):
    """SparseInit: re-initialize every Dense/Conv kernel from U[-1/sqrt(fan_in),
    1/sqrt(fan_in)], zero a random subset of each output unit's incoming weights so
    the network has (1 - sparsity) nonzero weights overall, and zero all biases.

    Allocation score: fan_in + fan_out for Dense, C_in + C_out + k_h + k_w for Conv.
    Shapes are static, so the allocation is computed in Python.
    """
    flat = flax.traverse_util.flatten_dict(flax.core.unfreeze(params))
    kernel_keys = [k for k in flat if k[-1] == "kernel"]

    sizes, scores = [], []
    for k in kernel_keys:
        shape = flat[k].shape
        sizes.append(math.prod(shape))
        if len(shape) == 2:  # Dense: (in, out)
            scores.append(shape[0] + shape[1])
        else:  # Conv: (k_h, k_w, C_in, C_out)
            scores.append(shape[-2] + shape[-1] + shape[0] + shape[1])
    densities = _layer_densities(sizes, scores, sparsity)

    keys = jax.random.split(rng, 2 * len(kernel_keys))
    for i, (k, density) in enumerate(zip(kernel_keys, densities)):
        shape = flat[k].shape
        fan_in = math.prod(shape[:-1])
        fan_out = shape[-1]
        bound = 1.0 / math.sqrt(fan_in)
        w = jax.random.uniform(
            keys[2 * i], (fan_in, fan_out), jnp.float32, -bound, bound
        )
        num_zero = math.ceil((1.0 - density) * fan_in)
        if num_zero > 0:
            # per output unit, zero a uniformly random subset of num_zero inputs
            ranks = jnp.argsort(
                jnp.argsort(jax.random.uniform(keys[2 * i + 1], (fan_in, fan_out)), axis=0),
                axis=0,
            )
            w = jnp.where(ranks < num_zero, 0.0, w)
        flat[k] = w.reshape(shape)

    for k in flat:
        if k[-1] == "bias":
            flat[k] = jnp.zeros_like(flat[k])

    return flax.traverse_util.unflatten_dict(flat)
