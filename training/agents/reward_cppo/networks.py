"""Actor and contrastive encoders for reward CPPO (ported from CPPO/jaxgcrl)."""

from typing import Sequence, Tuple

import jax.numpy as jnp
from flax import linen as nn
from flax.linen.initializers import variance_scaling

_lecun_uniform = variance_scaling(1 / 3, "fan_in", "uniform")


class MLPTorso(nn.Module):
    """MLP with optional LayerNorm and a residual every `skip_connections` layers."""

    hidden_sizes: Sequence[int] = (512, 512, 512, 512)
    use_layer_norm: bool = True
    use_relu: bool = False
    skip_connections: int = 4

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        act = nn.relu if self.use_relu else nn.swish
        skip = None
        for i, h in enumerate(self.hidden_sizes):
            x = nn.Dense(h, kernel_init=_lecun_uniform, bias_init=nn.initializers.zeros)(x)
            if self.use_layer_norm:
                x = nn.LayerNorm()(x)
            x = act(x)
            if self.skip_connections:
                if i == 0:
                    skip = x
                elif i % self.skip_connections == 0 and skip is not None and skip.shape[-1] == x.shape[-1]:
                    x = x + skip
                    skip = x
        return x


class SAEncoder(nn.Module):
    """phi(s, a)."""

    hidden_sizes: Sequence[int]
    output_dim: int = 64

    @nn.compact
    def __call__(self, s: jnp.ndarray, a: jnp.ndarray) -> jnp.ndarray:
        x = MLPTorso(self.hidden_sizes)(jnp.concatenate([s, a], axis=-1))
        return nn.Dense(self.output_dim, kernel_init=_lecun_uniform, bias_init=nn.initializers.zeros)(x)


class FutureStateEncoder(nn.Module):
    """psi(s_f) for a future observation plus its presence bit."""

    hidden_sizes: Sequence[int]
    output_dim: int = 64

    @nn.compact
    def __call__(self, future: jnp.ndarray) -> jnp.ndarray:
        x = MLPTorso(self.hidden_sizes)(future)
        return nn.Dense(self.output_dim, kernel_init=_lecun_uniform, bias_init=nn.initializers.zeros)(x)


class Actor(nn.Module):
    """Gaussian policy in pre-tanh space."""

    action_size: int
    hidden_sizes: Sequence[int]
    log_std_min: float = -5.0
    log_std_max: float = 2.0

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        x = MLPTorso(self.hidden_sizes)(x)
        mean = nn.Dense(self.action_size, kernel_init=_lecun_uniform, bias_init=nn.initializers.zeros)(x)
        log_std = nn.tanh(nn.Dense(self.action_size, kernel_init=_lecun_uniform,
                                   bias_init=nn.initializers.zeros)(x))
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (log_std + 1)
        return mean, log_std
