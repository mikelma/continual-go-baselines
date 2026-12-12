import datetime
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import tyro
import wandb

from continual_go import get_benchmark
from src.configs import StreamACConfig
from src.algorithms.stream_ac import StreamACAgent, Transition
from src.algorithms.streaming import kernel_l2_norm


def get_obs(state, k):
    return (state.turn * state.board / k)[..., None].astype(jnp.float32)


def main(
    benchmark: str = "9x9-k16-C",
    cache_dir: str = "cache_cgo",
    cfg: StreamACConfig = StreamACConfig(),
):
    if not cfg.wandb:
        os.environ["WANDB_MODE"] = "disabled"

    num_seeds = cfg.num_seeds
    metric_names = StreamACAgent.metric_names

    # Initialize one W&B run per seed
    now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    wandb_runs = []

    if cfg.wandb:
        for i in range(num_seeds):
            run = wandb.init(
                project="continual-go-stream-ac",
                name=f"{benchmark}-seed{cfg.seed + i}",
                group=f"stream_ac_{now}",
                config={
                    **cfg.model_dump(),
                    "seed": cfg.seed + i,
                    "benchmark": benchmark,
                },
                reinit="create_new",
            )
            wandb_runs.append(run)

    # env (the skill schedule is deterministic, so the env is built once)
    env = get_benchmark(name=benchmark, opponent_cache_dir=cache_dir)
    action_dim = env.num_actions
    obs_shape = (env.size, env.size, 1)

    # log accumulator: (sum of raw rewards, sum of per-step metrics)
    init_log_acc = (jnp.float32(0.0), jnp.zeros(len(metric_names), jnp.float32))

    # per-seed init, vmapped over seeds. key splits match a single-seed run
    def init_seed(seed):
        rng = jax.random.PRNGKey(seed)
        agent_rng, env_rng = jax.random.split(rng)
        env_rng, _key_bench = jax.random.split(env_rng)

        agent_state, agent_rng = StreamACAgent.init_state(
            cfg, action_dim, obs_shape, agent_rng
        )

        state = env.init()
        obs, agent_state = StreamACAgent.observe(agent_state, get_obs(state, env.k))
        return (state, obs, agent_state, agent_rng, env_rng, init_log_acc)

    seeds = cfg.seed + jnp.arange(num_seeds, dtype=jnp.int32)
    init_carry = jax.jit(jax.vmap(init_seed))(seeds)

    wall_start = time.time()

    # performance stats to keep track of between logging callbacks
    perf = {"compile_s": None, "last_time": None, "last_steps": None}

    # logging callback
    # Receives metrics for all seeds at once ([num_seeds] arrays).
    def _flush_log(mean_rewards, mean_metrics, actor_l2, critic_l2, env_steps):
        now = time.perf_counter()
        hours = (time.time() - wall_start) / 3600
        env_steps = int(env_steps)
        mean_rewards = np.asarray(mean_rewards)
        mean_metrics = np.asarray(mean_metrics)
        actor_l2 = np.asarray(actor_l2)
        critic_l2 = np.asarray(critic_l2)

        perf_log = {}
        if perf["last_time"] is not None:
            sps_per_seed = (env_steps - perf["last_steps"]) / (now - perf["last_time"])
            perf_log["perf/sps_per_seed"] = sps_per_seed
        perf["last_time"], perf["last_steps"] = now, env_steps

        mem = jax.devices()[0].memory_stats() or {}
        if mem.get("peak_bytes_in_use") is not None:
            perf_log["perf/peak_mem_gb"] = mem["peak_bytes_in_use"] / 1e9

        if perf["compile_s"] is not None:
            perf_log["perf/compile_s"] = perf["compile_s"]
            perf["compile_s"] = None

        for i in range(num_seeds):
            log = {
                "env_steps": env_steps,
                "avg_reward_per_step": float(mean_rewards[i]),
                **{n: float(v) for n, v in zip(metric_names, mean_metrics[i])},
                "actor_kernels_l2": float(actor_l2[i]),
                "critic_kernels_l2": float(critic_l2[i]),
                "hours": hours,
                **perf_log,
            }

            print(f"seed={cfg.seed + i}", log)

            if cfg.wandb:
                wandb_runs[i].log(log, step=env_steps)

    # training step

    # per-seed step (vmapped over seed axis, t is shared)
    def seed_step(seed_carry, t):
        state, obs, agent_state, agent_rng, env_rng, log_acc = seed_carry

        legal = env.legal_actions(state).reshape(-1)
        action, agent_rng, aux = StreamACAgent.step(
            agent_state, obs, legal, t, agent_rng
        )

        env_rng, step_rng = jax.random.split(env_rng)
        next_state, reward = env.step(step_rng, state, action)
        # TODO: fix this in continual-go
        next_state = next_state.replace(ko=jnp.squeeze(next_state.ko))
        next_obs, agent_state = StreamACAgent.observe(
            agent_state, get_obs(next_state, env.k)
        )

        reward_f = reward.astype(jnp.float32)
        transition = Transition(
            obs=obs,
            action=action,
            reward=reward_f,
            next_obs=next_obs,
            legal_mask=legal,
        )
        agent_state, metrics, agent_rng = StreamACAgent.update(
            agent_state, transition, t, agent_rng
        )

        # log accumulation
        sum_r, sum_m = log_acc
        new_log_acc = (sum_r + reward_f, sum_m + metrics)

        return (next_state, next_obs, agent_state, agent_rng, env_rng, new_log_acc)

    def step_fn(carry, t):
        carry = jax.vmap(seed_step, in_axes=(0, None))(carry, t)
        state, obs, agent_state, agent_rng, env_rng, new_log_acc = carry

        # periodic log
        log_step = ((t + 1) % cfg.logging_freq) == 0

        def do_log(acc):
            sum_r, sum_m = acc
            actor_l2 = jax.vmap(kernel_l2_norm)(agent_state.actor_params)
            critic_l2 = jax.vmap(kernel_l2_norm)(agent_state.critic_params)
            jax.debug.callback(
                _flush_log,
                sum_r / cfg.logging_freq,
                sum_m / cfg.logging_freq,
                actor_l2,
                critic_l2,
                t + 1,
                ordered=True,
            )
            # reset sums
            return jax.tree_util.tree_map(jnp.zeros_like, acc)

        def no_log(acc):
            return acc

        new_log_acc = jax.lax.cond(log_step, do_log, no_log, new_log_acc)

        carry = (state, obs, agent_state, agent_rng, env_rng, new_log_acc)
        return carry, None

    def run_training(init_carry):
        ts = jnp.arange(cfg.total_steps, dtype=jnp.int32)
        return jax.lax.scan(step_fn, init_carry, ts)

    # AOT compile (timed separately); the initial carry is donated
    compile_start = time.perf_counter()
    compiled = jax.jit(run_training, donate_argnums=0).lower(init_carry).compile()
    perf["compile_s"] = time.perf_counter() - compile_start

    final_carry, _ = compiled(init_carry)
    del init_carry  # donated, must not be reused
    jax.block_until_ready(final_carry)

    # Ensure all logging callbacks have completed and finish runs
    jax.effects_barrier()
    for run in wandb_runs:
        run.finish()


if __name__ == "__main__":
    tyro.cli(main)
