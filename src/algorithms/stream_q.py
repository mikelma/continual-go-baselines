from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
from flax import struct
from jax.tree_util import tree_map

from src.configs import StreamQConfig
from src.networks.stream_minatar import StreamQMinAtar
from src.networks.stream_resnet import StreamQNetwork
from src.algorithms.streaming import (
    MeanVarState,
    RewardScaleState,
    mean_var_init,
    normalize_observation,
    reward_scale_init,
    scale_reward,
    sparse_init,
    streaming_optimizer,
)
from src.algorithms.agent import StreamingAgent


def default_float():
    return jax.dtypes.canonicalize_dtype(jnp.float32)


@struct.dataclass
class AgentState:
    params: Any
    traces: Any  # eligibility traces z_w (same structure as params)
    leaky_max: Any  # StreamingOptimizer state v_w
    obs_stats: MeanVarState
    reward_state: RewardScaleState
    # apply_fn and agent_config are Python objects, not jax pytrees — mark static.
    apply_fn: Callable = struct.field(pytree_node=False)
    agent_config: StreamQConfig = struct.field(pytree_node=False)


class Transition(NamedTuple):
    obs: jnp.ndarray  # normalized S
    action: jnp.ndarray  # A
    next_obs: jnp.ndarray  # normalized S'
    reward: jnp.ndarray  # raw R (scaled inside update)
    next_legal: jnp.ndarray  # legal actions at S'
    is_nongreedy: jnp.ndarray  # whether A was an exploratory (non-greedy) action


METRIC_NAMES = (
    "abs_td_error",
    "q_taken",
    "scaled_reward",
)


def linear_epsilon(cfg: StreamQConfig, t):
    anneal = cfg.explore_frac * cfg.total_steps
    eps = ((cfg.end_epsilon - cfg.start_epsilon) / anneal) * t + cfg.start_epsilon
    return jnp.clip(eps, cfg.end_epsilon)


def masked_max(q, legal):
    # max over legal actions only; 0 if no action is legal
    return jnp.where(
        legal.any(),
        jnp.max(jnp.where(legal, q, jnp.finfo(q.dtype).min)),
        0.0,
    )


def init_agent_state(
    agent_config: StreamQConfig,
    action_dim: int,
    obs_shape: tuple,
    rng: jax.random.PRNGKey,
):
    if agent_config.network == "minatar":
        network = StreamQMinAtar(
            action_dim=action_dim,
            hidden_size=agent_config.hidden_size,
        )
    else:
        network = StreamQNetwork(
            action_dim=action_dim,
            num_channels=agent_config.num_channels,
            num_blocks=agent_config.num_blocks,
        )
    rng, init_rng, sparse_rng = jax.random.split(rng, 3)
    params = network.init(init_rng, jnp.zeros(obs_shape, dtype=default_float()))
    params = sparse_init(params, sparse_rng, agent_config.sparsity)

    return (
        AgentState(
            params=params,
            traces=tree_map(jnp.zeros_like, params),
            leaky_max=tree_map(jnp.zeros_like, params),
            obs_stats=mean_var_init(obs_shape),
            reward_state=reward_scale_init(),
            apply_fn=network.apply,
            agent_config=agent_config,
        ),
        rng,
    )


@jax.jit
def observe(agent_state: AgentState, raw_obs: jnp.ndarray):
    # update the observation statistics with the new observation, then standardize it
    obs, obs_stats = normalize_observation(
        agent_state.obs_stats, raw_obs, agent_state.agent_config.eps
    )
    return obs, agent_state.replace(obs_stats=obs_stats)


@jax.jit
def agent_step(
    agent_state: AgentState,
    obs: jnp.ndarray,
    legal_mask: jnp.ndarray,
    t,
    rng: jax.random.PRNGKey,
):
    cfg = agent_state.agent_config
    epsilon = linear_epsilon(cfg, t)

    q = agent_state.apply_fn(agent_state.params, obs)
    q = jnp.where(legal_mask, q, jnp.finfo(q.dtype).min)
    argmax = jnp.argmax(q)

    rng, rng_e = jax.random.split(rng)

    def random_action_fn(rng_in):
        rng_out, rng_a = jax.random.split(rng_in)
        # sample uniformly from legal actions only.
        probs = legal_mask.astype(default_float())
        probs = probs / probs.sum()
        logits = jnp.maximum(jnp.log(probs), jnp.finfo(probs.dtype).min)
        action = jax.random.categorical(rng_a, logits=logits)
        return action, rng_out

    def greedy_action_fn(rng_in):
        return argmax, rng_in

    action, rng_out = jax.lax.cond(
        jax.random.uniform(rng_e) < epsilon,
        random_action_fn,
        greedy_action_fn,
        rng,
    )
    is_nongreedy = action != argmax
    return action.squeeze(), rng_out, {"epsilon": epsilon, "is_nongreedy": is_nongreedy}


@jax.jit
def update_step(agent_state: AgentState, transition: Transition, t, rng):
    obs, action, next_obs, reward, next_legal, is_nongreedy = transition
    cfg = agent_state.agent_config
    apply_fn = agent_state.apply_fn

    reward, reward_state = scale_reward(
        agent_state.reward_state, reward, cfg.gamma, cfg.eps
    )

    # TD error. ContinualGo never terminates, so the target always bootstraps.
    q_next = apply_fn(agent_state.params, next_obs)
    q_taken, grad = jax.value_and_grad(
        lambda p: apply_fn(p, obs)[action]
    )(agent_state.params)
    delta = reward + cfg.gamma * masked_max(q_next, next_legal) - q_taken

    # Watkins cut: the trace is zeroed when A was exploratory, before adding grad q(S, A)
    decay = jnp.where(is_nongreedy, 0.0, cfg.gamma * cfg.trace_lambda)
    traces = tree_map(lambda z, g: decay * z + g, agent_state.traces, grad)

    # StreamingOptimizer step
    increment = tree_map(lambda z: delta * z, traces)
    direction, leaky_max = streaming_optimizer(
        increment, agent_state.leaky_max, cfg.beta, cfg.eps
    )
    params = tree_map(lambda w, d: w + cfg.lr * d, agent_state.params, direction)

    new_agent_state = AgentState(
        params=params,
        traces=traces,
        leaky_max=leaky_max,
        obs_stats=agent_state.obs_stats,
        reward_state=reward_state,
        apply_fn=apply_fn,
        agent_config=cfg,
    )
    metrics = jnp.array([jnp.abs(delta), q_taken, reward])
    return new_agent_state, metrics, rng


StreamQAgent = StreamingAgent(
    init_agent_state, observe, agent_step, update_step, METRIC_NAMES
)
