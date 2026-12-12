import flax.linen as nn
import jax.numpy as jnp

from src.networks.stream_resnet import stream_layer_norm


class MinAtarTorso(nn.Module):
    hidden_size: int = 128

    @nn.compact
    def __call__(self, x):
        # x: [B, 9, 9, C] -> zero-pad to [B, 10, 10, C]
        pad_h, pad_w = max(0, 10 - x.shape[1]), max(0, 10 - x.shape[2])
        x = jnp.pad(x, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)))

        x = nn.Conv(16, (3, 3), padding="VALID", name="conv")(x)
        x = x.reshape((x.shape[0], -1))  # 8 * 8 * 16 = 1024
        x = stream_layer_norm()(x)
        x = nn.leaky_relu(x)

        x = nn.Dense(self.hidden_size, name="hidden")(x)
        x = stream_layer_norm()(x)
        x = nn.leaky_relu(x)
        return x


class StreamQMinAtar(nn.Module):
    action_dim: int
    hidden_size: int = 128

    @nn.compact
    def __call__(self, x):
        no_batch = x.ndim == 3
        if no_batch:
            x = x[None]

        x = MinAtarTorso(self.hidden_size)(x)

        # q-head
        q = nn.Dense(self.action_dim, name="final_layer")(x)

        if no_batch:
            q = jnp.squeeze(q, axis=0)
        return q


class StreamActorMinAtar(nn.Module):
    action_dim: int
    hidden_size: int = 128

    @nn.compact
    def __call__(self, x):
        no_batch = x.ndim == 3
        if no_batch:
            x = x[None]

        x = MinAtarTorso(self.hidden_size)(x)

        # policy head
        logits = nn.Dense(self.action_dim, name="final_layer")(x)

        if no_batch:
            logits = jnp.squeeze(logits, axis=0)
        return logits


class StreamCriticMinAtar(nn.Module):
    hidden_size: int = 128

    @nn.compact
    def __call__(self, x):
        no_batch = x.ndim == 3
        if no_batch:
            x = x[None]

        x = MinAtarTorso(self.hidden_size)(x)

        # value head
        value = nn.Dense(1, name="final_layer")(x)
        value = jnp.squeeze(value, axis=-1)

        if no_batch:
            value = jnp.squeeze(value, axis=0)
        return value
