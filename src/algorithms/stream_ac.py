from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
from flax import struct
from jax.tree_util import tree_map
from jaxtyping import PRNGKeyArray

from src.configs import StreamACConfig
from src.networks.stream_minatar import StreamActorMinAtar, StreamCriticMinAtar
from src.networks.stream_resnet import StreamActorNetwork, StreamCriticNetwork
from src.algorithms.agent import StreamingAgent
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


@struct.dataclass
class AgentState:
    actor_params: Any
    critic_params: Any
    actor_traces: Any  # z_theta
    critic_traces: Any  # z_w
    actor_leaky_max: Any  # StreamingOptimizer state v_theta
    critic_leaky_max: Any  # StreamingOptimizer state v_w
    obs_stats: MeanVarState
    reward_state: RewardScaleState
    actor_fn: Callable = struct.field(pytree_node=False)
    critic_fn: Callable = struct.field(pytree_node=False)
    agent_config: StreamACConfig = struct.field(pytree_node=False)


class Transition(NamedTuple):
    obs: jnp.ndarray  # o_t (normalized)
    action: jnp.ndarray  # a_t
    reward: jnp.ndarray  # r[t+1] (raw; scaled inside update)
    next_obs: jnp.ndarray  # o_{t+1} (normalized)
    legal_mask: jnp.ndarray  # legal actions at o_t


METRIC_NAMES = (
    "abs_td_error",
    "value",
    "entropy",
    "scaled_reward",
)


def masked_logits(logits, legal_mask):
    return jnp.where(legal_mask, logits, jnp.finfo(logits.dtype).min)


def masked_entropy(all_log_probs, legal_mask):
    """Entropy of a softmax policy restricted to legal actions.
    Illegal actions have zero probability and contribute zero.
    """
    probs = jnp.exp(all_log_probs)
    return -jnp.where(legal_mask, probs * all_log_probs, 0.0).sum(axis=-1)


def init_agent_state(
    agent_config: StreamACConfig, action_dim: int, obs_shape: tuple, rng: PRNGKeyArray
):
    if agent_config.network == "minatar":
        actor_network = StreamActorMinAtar(
            action_dim=action_dim,
            hidden_size=agent_config.hidden_size,
        )
        critic_network = StreamCriticMinAtar(
            hidden_size=agent_config.hidden_size,
        )
    else:
        actor_network = StreamActorNetwork(
            action_dim=action_dim,
            num_channels=agent_config.num_channels,
            num_blocks=agent_config.num_blocks,
        )
        critic_network = StreamCriticNetwork(
            num_channels=agent_config.num_channels,
            num_blocks=agent_config.num_blocks,
        )

    init_x = jnp.zeros(obs_shape, dtype=jnp.float32)
    rng, actor_rng, critic_rng, actor_sparse_rng, critic_sparse_rng = (
        jax.random.split(rng, 5)
    )
    actor_network_params = actor_network.init(actor_rng, init_x)
    critic_network_params = critic_network.init(critic_rng, init_x)

    # SparseInit
    actor_network_params = sparse_init(
        actor_network_params, actor_sparse_rng, agent_config.sparsity
    )
    critic_network_params = sparse_init(
        critic_network_params, critic_sparse_rng, agent_config.sparsity
    )

    return (
        AgentState(
            actor_params=actor_network_params,
            critic_params=critic_network_params,
            actor_traces=tree_map(jnp.zeros_like, actor_network_params),
            critic_traces=tree_map(jnp.zeros_like, critic_network_params),
            actor_leaky_max=tree_map(jnp.zeros_like, actor_network_params),
            critic_leaky_max=tree_map(jnp.zeros_like, critic_network_params),
            obs_stats=mean_var_init(obs_shape),
            reward_state=reward_scale_init(),
            actor_fn=actor_network.apply,
            critic_fn=critic_network.apply,
            agent_config=agent_config,
        ),
        rng,
    )


@jax.jit
def observe(agent_state: AgentState, raw_obs: jnp.ndarray):
    # Update the observation statistics with the new observation, then standardize it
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
    rng: PRNGKeyArray,
):
    # Sample from the softmax policy over legal actions
    logits = agent_state.actor_fn(agent_state.actor_params, obs)
    logits = masked_logits(logits, legal_mask)
    rng, rng_a = jax.random.split(rng)
    action = jax.random.categorical(rng_a, logits=logits)
    entropy = masked_entropy(jax.nn.log_softmax(logits), legal_mask)
    return action, rng, {"entropy": entropy}


@jax.jit
def update_step(agent_state: AgentState, transition: Transition, t, rng):
    cfg = agent_state.agent_config
    actor_fn, critic_fn = agent_state.actor_fn, agent_state.critic_fn

    reward, reward_state = scale_reward(
        agent_state.reward_state, transition.reward, cfg.gamma, cfg.eps
    )

    # TD error. ContinualGo never terminates, so the target always bootstraps.
    v_next = critic_fn(agent_state.critic_params, transition.next_obs)
    value, critic_grad = jax.value_and_grad(
        lambda p: critic_fn(p, transition.obs)
    )(agent_state.critic_params)
    delta = reward + cfg.gamma * v_next - value

    # Grad of  log pi(A|S) + tau * sign(delta) * H(pi(.|S))   (delta held constant)
    def actor_objective(p):
        logits = masked_logits(actor_fn(p, transition.obs), transition.legal_mask)
        all_log_probs = jax.nn.log_softmax(logits)
        entropy = masked_entropy(all_log_probs, transition.legal_mask)
        objective = (
            all_log_probs[transition.action]
            + cfg.entropy_coef * jnp.sign(delta) * entropy
        )
        return objective, entropy

    (_, entropy), actor_grad = jax.value_and_grad(actor_objective, has_aux=True)(
        agent_state.actor_params
    )

    # Eligibility traces
    decay = cfg.gamma * cfg.trace_lambda
    critic_traces = tree_map(
        lambda z, g: decay * z + g, agent_state.critic_traces, critic_grad
    )
    actor_traces = tree_map(
        lambda z, g: decay * z + g, agent_state.actor_traces, actor_grad
    )

    # StreamingOptimizer step
    actor_dir, actor_leaky_max = streaming_optimizer(
        tree_map(lambda z: delta * z, actor_traces),
        agent_state.actor_leaky_max,
        cfg.beta,
        cfg.eps,
    )
    critic_dir, critic_leaky_max = streaming_optimizer(
        tree_map(lambda z: delta * z, critic_traces),
        agent_state.critic_leaky_max,
        cfg.beta,
        cfg.eps,
    )
    actor_params = tree_map(
        lambda w, d: w + cfg.policy_lr * d, agent_state.actor_params, actor_dir
    )
    critic_params = tree_map(
        lambda w, d: w + cfg.value_lr * d, agent_state.critic_params, critic_dir
    )

    new_agent_state = AgentState(
        actor_params=actor_params,
        critic_params=critic_params,
        actor_traces=actor_traces,
        critic_traces=critic_traces,
        actor_leaky_max=actor_leaky_max,
        critic_leaky_max=critic_leaky_max,
        obs_stats=agent_state.obs_stats,
        reward_state=reward_state,
        actor_fn=actor_fn,
        critic_fn=critic_fn,
        agent_config=cfg,
    )
    metrics = jnp.array([jnp.abs(delta), value, entropy, reward])
    return new_agent_state, metrics, rng


StreamACAgent = StreamingAgent(
    init_agent_state, observe, agent_step, update_step, METRIC_NAMES
)
