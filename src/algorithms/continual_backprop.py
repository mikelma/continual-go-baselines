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


def make_tree_min_k(template_tree, k):
    # Capture paths and the exact tree structure
    path_leaves, treedef = jax.tree.flatten_with_path(template_tree)
    paths = tuple(path for path, _ in path_leaves)

    def impl(tree):
        # Flatten the actual input, checking its structure
        path_leaves, actual_treedef = jax.tree.flatten_with_path(tree)

        leaves = [jnp.ravel(jnp.asarray(x)) for _, x in path_leaves]

        sizes = tuple(x.size for x in leaves)

        flat = jnp.concatenate(leaves)

        # K smallest values and their global indices
        neg_values, global_idx = jax.lax.top_k(-flat, k, is_stable=True)

        # Map global indices to leaf IDs
        ends = jnp.cumsum(jnp.asarray(sizes, dtype=global_idx.dtype))
        leaf_ids = jnp.searchsorted(ends, global_idx, side="right")

        # Map global indices to indices within each leaf
        starts = jnp.concatenate(
            (
                jnp.zeros((1,), dtype=global_idx.dtype),
                ends[:-1],
            )
        )
        local_idx = global_idx - starts[leaf_ids]

        return -neg_values, leaf_ids, local_idx

    return jax.jit(impl), paths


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

    find_min_k, paths = make_tree_min_k(utils_tree, k=num_resets)
    _values, repl_leaf_ids, repl_indices = find_min_k(utils_tree)

    path_leaves, _ = jax.tree.flatten_with_path(utils_tree)

    for leaf_id, (path, leaf) in enumerate(path_leaves):
        if path[1].key != "conv1":
            continue

        rng, key = jax.random.split(rng)

        # Build a boolean mask for the selected indices in this leaf
        belongs = repl_leaf_ids == leaf_id
        mask = jnp.any(
            belongs[:, None]
            & (repl_indices[:, None] == jnp.arange(leaf.size)[None, :]),
            axis=0,
        )

        # Reinitialize incoming weights
        block_name = path[0].key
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
