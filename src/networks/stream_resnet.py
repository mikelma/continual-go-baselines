import flax.linen as nn
import jax.numpy as jnp


def stream_layer_norm():
    # parameter-free LayerNorm (no learned scale or bias), as in Stream-X
    return nn.LayerNorm(use_scale=False, use_bias=False)


class StreamResBlock(nn.Module):
    channels: int

    @nn.compact
    def __call__(self, x):
        identity = x
        x = stream_layer_norm()(x)
        x = nn.leaky_relu(x)
        x = nn.Conv(self.channels, (3, 3), padding="SAME")(x)
        x = stream_layer_norm()(x)
        x = nn.leaky_relu(x)
        x = nn.Conv(self.channels, (3, 3), padding="SAME")(x)
        return x + identity


class StreamTrunk(nn.Module):
    num_channels: int = 128
    num_blocks: int = 6

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(self.num_channels, (3, 3), padding="SAME")(x)

        for _ in range(self.num_blocks):
            x = StreamResBlock(channels=self.num_channels)(x)

        x = stream_layer_norm()(x)
        x = nn.leaky_relu(x)

        # head: 1x1 conv to 2 planes, flatten, then LayerNorm over all head features
        # (a channel-wise LayerNorm over only 2 channels would be degenerate)
        x = nn.Conv(2, (1, 1))(x)
        x = x.reshape((x.shape[0], -1))
        x = stream_layer_norm()(x)
        x = nn.leaky_relu(x)
        return x


class StreamQNetwork(nn.Module):
    action_dim: int
    num_channels: int = 128
    num_blocks: int = 6

    @nn.compact
    def __call__(self, x):
        no_batch = x.ndim == 3
        if no_batch:
            x = x[None]

        x = StreamTrunk(self.num_channels, self.num_blocks)(x)

        # q-head
        q = nn.Dense(self.action_dim, name="final_layer")(x)

        if no_batch:
            q = jnp.squeeze(q, axis=0)
        return q


class StreamActorNetwork(nn.Module):
    action_dim: int
    num_channels: int = 128
    num_blocks: int = 6

    @nn.compact
    def __call__(self, x):
        no_batch = x.ndim == 3
        if no_batch:
            x = x[None]

        x = StreamTrunk(self.num_channels, self.num_blocks)(x)

        # policy head
        logits = nn.Dense(self.action_dim, name="final_layer")(x)

        if no_batch:
            logits = jnp.squeeze(logits, axis=0)
        return logits


class StreamCriticNetwork(nn.Module):
    num_channels: int = 128
    num_blocks: int = 6

    @nn.compact
    def __call__(self, x):
        no_batch = x.ndim == 3
        if no_batch:
            x = x[None]

        x = StreamTrunk(self.num_channels, self.num_blocks)(x)

        # value head
        value = nn.Dense(1, name="final_layer")(x)
        value = jnp.squeeze(value, axis=-1)

        if no_batch:
            value = jnp.squeeze(value, axis=0)
        return value
