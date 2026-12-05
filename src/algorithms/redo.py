import jax
import jax.numpy as jnp
from flax import core
from flax.training.train_state import TrainState
from jaxtyping import PRNGKeyArray
import flax.linen as nn
import optax


def capture_conv(mdl: nn.Module, method_name: str) -> bool:
    return method_name == "__call__" and isinstance(mdl, nn.Conv)


def dormant_fraction(
    mut,
    tau: float = 0.025,
    eps: float = 1e-8,
) -> jnp.ndarray:
    intermediates = mut.get("intermediates", {})
    dormant = jnp.array(0.0, dtype=jnp.float32)
    total = jnp.array(0.0, dtype=jnp.float32)

    for leaf in jax.tree_util.tree_leaves(intermediates):
        act = jax.nn.relu(leaf)
        # last axis is channels
        mean_act = act.mean(axis=tuple(range(act.ndim - 1)))
        scores = mean_act / (mean_act.mean() + eps)
        dormant = dormant + jnp.sum(scores <= tau)
        total = total + scores.size

    return jnp.where(total > 0, dormant / total, 0.0)


def maybe_redo(
    train_state: TrainState,
    obs: jnp.ndarray,
    rng: PRNGKeyArray,
    do_redo: bool,
    num_res_blocks: int,
    tau: float,
):
    rng, key = jax.random.split(rng)
    new_train_state = jax.lax.cond(
        do_redo,
        lambda: apply_redo(
            train_state,
            train_state.apply_fn,
            obs,
            key,
            num_res_blocks=num_res_blocks,
            tau=tau,
        ),
        lambda: train_state,
    )
    return new_train_state, rng


def _dormant_mask(
    act: jnp.ndarray, tau: float = 0.025, eps: float = 1e-8
) -> jnp.ndarray:
    """Boolean mask of shape (C,) for conv channels."""
    act = jax.nn.relu(act)
    mean_act = act.mean(axis=tuple(range(act.ndim - 1)))
    scores = mean_act / (mean_act.mean() + eps)
    return scores <= tau


def _get_activation(intermediates, module_path):
    node = intermediates
    for name in module_path:
        node = node[name]
    return node["__call__"][-1]


def _zero_moment_slice(moment_tree, path, mask, axis):
    node = moment_tree
    for key in path[:-1]:
        node = node[key]
    moment = node[path[-1]]

    shape = [1] * moment.ndim
    shape[axis] = mask.shape[0]

    node[path[-1]] = jnp.where(
        mask.reshape(shape),
        jnp.zeros_like(moment),
        moment,
    )


def apply_redo(
    train_state: TrainState,
    apply_fn,
    obs: jnp.ndarray,
    rng: PRNGKeyArray,
    num_res_blocks: int,
    tau: float = 0.025,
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

    # One key per conv layer
    keys = jax.random.split(rng, num_res_blocks + 1)

    # Recycle conv1 in every residual block
    for i in range(num_res_blocks):
        block = p[f"res{i}"]

        # Get activations and dormancy mask
        activation = activations[f"res{i}"]["conv1"]["__call__"][-1]
        mask = _dormant_mask(activation, tau)

        # Reinitialize incoming weights
        kernel = block["conv1"]["kernel"]

        fresh_kernel = kernel_init(
            keys[i],
            kernel.shape,
            dtype=kernel.dtype,
        )

        block["conv1"]["kernel"] = jnp.where(
            mask[None, None, None, :],
            fresh_kernel,
            kernel,
        )

        if "bias" in block["conv1"]:
            block["conv1"]["bias"] = jnp.where(
                mask,
                0.0,
                block["conv1"]["bias"],
            )
            reset_moments(
                ("params", f"res{i}", "conv1", "bias"),
                mask,
                axis=0,
            )

        # Reset Adam's parameters of incoming weights
        reset_moments(
            ("params", f"res{i}", "conv1", "kernel"),
            mask,
            axis=-1,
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
            ("params", f"res{i}", "conv2", "kernel"),
            mask,
            axis=-2,
        )

    # Recycle head_conv
    activation = activations["head_conv"]["__call__"][-1]
    mask = _dormant_mask(activation, tau)

    # Incoming weights
    kernel = p["head_conv"]["kernel"]
    fresh_kernel = kernel_init(
        keys[-1],
        kernel.shape,
        dtype=kernel.dtype,
    )
    p["head_conv"]["kernel"] = jnp.where(
        mask[None, None, None, :],
        fresh_kernel,
        kernel,
    )
    reset_moments(
        ("params", "head_conv", "kernel"),
        mask,
        axis=-1,
    )
    if "bias" in p["head_conv"]:
        p["head_conv"]["bias"] = jnp.where(
            mask,
            0.0,
            p["head_conv"]["bias"],
        )
        reset_moments(
            ("params", "head_conv", "bias"),
            mask,
            axis=0,
        )

    # Outgoing weights (head_conv -> final_layer)
    # activations have NHWC shape
    height, width = activation.shape[-3:-1]

    dense_mask = jnp.tile(mask, height * width)

    dense_kernel = p["final_layer"]["kernel"]

    p["final_layer"]["kernel"] = jnp.where(
        dense_mask[:, None],
        0.0,
        dense_kernel,
    )
    reset_moments(
        ("params", "final_layer", "kernel"),
        dense_mask,
        axis=0,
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
