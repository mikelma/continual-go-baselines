import jax
import jax.numpy as jnp
from flax import core
from flax.training.train_state import TrainState
import flax.linen as nn
import optax
from jaxtyping import PRNGKeyArray

from src.algorithms.redo import capture_conv, _zero_moment_slice


def _utility(act: jnp.ndarray, next_layer: jnp.ndarray) -> jnp.ndarray:
    act = jax.nn.relu(act)
    # avg activation for each neuron in this layer
    # NOTE abs not needed here because of relu
    mean_act = act.mean(axis=tuple(range(act.ndim - 1)))

    # sum of weights "attached" to the same neuron
    sum_w = jnp.abs(next_layer).sum(axis=(0, 1, -1))

    return mean_act * sum_w


def apply_cont_bkp(
    train_state: TrainState,
    apply_fn,
    obs: jnp.ndarray,
    rng: PRNGKeyArray,
    num_res_blocks: int,
    num_resets: int,
    # NOTE kernel_init has to match the original ResNet initializer
    kernel_init=nn.initializers.lecun_normal(),
) -> TrainState:
    params = train_state.params

    _, mut = apply_fn(
        params,
        obs,
        mutable=["intermediates"],
        capture_intermediates=capture_conv,
    )
    activations = mut.get("intermediates", {})

    # Make params mutable
    params_frozen = isinstance(params, core.FrozenDict)
    params = core.unfreeze(params)
    p = params["params"]

    # Get Adam's parameters and make them mutable
    opt_state = train_state.opt_state
    adam_chain_state = opt_state[-1]  # ty: ignore
    adam_state = adam_chain_state[0]

    if not isinstance(adam_state, optax.ScaleByAdamState):
        raise TypeError("Expected Optax Adam state.")

    mu_frozen = isinstance(adam_state.mu, core.FrozenDict)
    nu_frozen = isinstance(adam_state.nu, core.FrozenDict)

    mu = core.unfreeze(adam_state.mu)  # ty: ignore
    nu = core.unfreeze(adam_state.nu)  # ty: ignore

    def reset_moments(path, mask, axis):
        _zero_moment_slice(mu, path, mask, axis)
        _zero_moment_slice(nu, path, mask, axis)

    def _aux(path, value):
        if path[1].key == "conv1":
            res_name = path[0].key  # name of the residual block
            activation = activations[res_name]["conv1"]["__call__"][-1]
            next_layer = p[res_name]["conv2"]["kernel"]
            # dims: (num_neurons,)
            utils = _utility(activation, next_layer)
            return utils
        # NOTE We are ignoring head_conv here! (two neurons)
        return jnp.inf

    utils_tree = jax.tree.map_with_path(_aux, activations)

    for block_id in range(num_res_blocks):
        rng, key = jax.random.split(rng)

        block_name = f"res{block_id}"

        block_utils = utils_tree[block_name]["conv1"]["__call__"][0]
        neuron_idx = jnp.argsort(block_utils)

        # Build a boolean mask for the selected neuron to reinitialze
        mask = jnp.isin(jnp.arange(block_utils.size), neuron_idx[:num_resets])

        # Reinitialize incoming weights
        block = p[block_name]
        kernel = block["conv1"]["kernel"]

        fresh_kernel = kernel_init(
            key,
            kernel.shape,
            dtype=kernel.dtype,
        )

        block["conv1"]["kernel"] = jnp.where(
            mask[None, None, None, :],
            fresh_kernel,
            kernel,
        )

        # Reset Adam's parameters of incoming weights
        reset_moments(
            ("params", block_name, "conv1", "kernel"),
            mask,
            axis=-1,
        )

        # Reset bias
        if "bias" in block["conv1"]:
            block["conv1"]["bias"] = jnp.where(
                mask,
                0.0,
                block["conv1"]["bias"],
            )
            reset_moments(
                ("params", block_name, "conv1", "bias"),
                mask,
                axis=0,
            )

        # Zero outgoing weights
        kernel = block["conv2"]["kernel"]

        block["conv2"]["kernel"] = jnp.where(
            mask[None, None, :, None],
            0.0,
            kernel,
        )

        # Reset Adam's parameters of outgoing weights
        reset_moments(
            ("params", block_name, "conv2", "kernel"),
            mask,
            axis=-2,
        )

    new_params = core.freeze(params) if params_frozen else params

    # Re-construct Adam's state
    new_mu = core.freeze(mu) if mu_frozen else mu
    new_nu = core.freeze(nu) if nu_frozen else nu

    new_adam_state = optax.ScaleByAdamState(
        count=adam_state.count,  # maintain counter
        mu=new_mu,
        nu=new_nu,
    )
    new_adam_chain_state = (new_adam_state,) + adam_chain_state[1:]  # ty: ignore
    new_opt_state = opt_state[:-1] + (new_adam_chain_state,)  # ty: ignore

    # Re-construct TrainState
    return train_state.replace(
        params=new_params,
        opt_state=new_opt_state,
    )


def maybe_cont_bkp(
    train_state: TrainState,
    obs: jnp.ndarray,
    rng: PRNGKeyArray,
    do_it: bool,
    num_res_blocks: int,
    num_resets: int,
):
    new_train_state = jax.lax.cond(
        do_it,
        lambda: apply_cont_bkp(
            train_state=train_state,
            apply_fn=train_state.apply_fn,
            obs=obs,
            rng=rng,
            num_res_blocks=num_res_blocks,
            num_resets=num_resets,
        ),
        lambda: train_state,
    )
    return new_train_state, rng
