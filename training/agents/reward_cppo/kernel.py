"""Q reconstruction from a contrastive model of discounted future states.

The critic is trained with forward InfoNCE on phi(s, a) . psi(s_f) / temperature,
where s_f is drawn at a geometric lag. Its kernel then reweights sampled future
rewards (self-normalised, so the per-(s, a) InfoNCE constant cancels):

    Q(s, a) = sum_j k_j r_j / (sum_j k_j (1 - gamma)),  k_j = exp(phi . psi_j / temperature)
"""

import jax
import jax.numpy as jnp

from crax.envs.base import Wrapper


class SuccessorObservationWrapper(Wrapper):
    """Keep the real successor observation when the outer wrapper auto-resets."""

    def reset(self, rng):
        state = self.env.reset(rng)
        state.info["successor"] = state.obs
        return state

    def step(self, state, action):
        state = self.env.step(state, action)
        state.info["successor"] = state.obs
        return state


def successor_features(successor):
    # Zero denotes the absorbing state; live successors carry a presence bit.
    return jnp.concatenate((successor, jnp.ones_like(successor[..., :1])), axis=-1)


def sample_successors(traj, env_state, rollout_step, gamma, episode_length, key, max_lag=None):
    """One geometric future (and its reward) per anchor in a (T, num_envs) rollout.

    Futures past a termination are the absorbing state (zero features, zero
    reward). Futures past the end of the rollout are reached by continuing the
    rollout on-policy from `env_state`; these extra env steps are returned as a
    count and are not part of the training batch. `max_lag` optionally caps the
    lag to bound that continuation (a truncated-horizon approximation).
    """
    lag_key, tail_key = jax.random.split(key)
    length, num_envs = traj["reward"].shape
    # Inverse CDF of P(lag = k) = (1 - gamma) gamma^k. Any lag >= the episode
    # limit is guaranteed to land in the absorbing state.
    if gamma == 0:
        lag = jnp.zeros((length, num_envs), dtype=jnp.int32)
    else:
        uniform = jax.random.uniform(lag_key, (length, num_envs))
        lag = jnp.minimum(jnp.log1p(-uniform) / jnp.log(gamma), episode_length).astype(jnp.int32)
    if max_lag is not None and max_lag < episode_length:
        lag = jnp.minimum(lag, max_lag)
    target = jnp.arange(length)[:, None] + lag
    env = jnp.arange(num_envs)
    idx = jnp.minimum(target, length - 1)
    done = traj["discount"] == 0
    episode = jnp.cumsum(done, axis=0) - done
    same_episode = episode == episode[idx, env]
    observed = (target < length) & same_episode
    features = jnp.where(observed[..., None], successor_features(traj["successor"])[idx, env], 0.)
    rewards = jnp.where(observed, traj["reward"][idx, env], 0.)
    pending = (target >= length) & (lag < episode_length) & same_episode & ~done[-1]

    def advance(carry):
        t, state, rng, pending, features, rewards = carry
        state, rng, step = rollout_step(state, rng)
        take = pending & (target == t)
        features = jnp.where(take[..., None], successor_features(step["successor"]), features)
        rewards = jnp.where(take, step["reward"], rewards)
        pending = pending & ~take & (step["discount"] > 0)
        return t + 1, state, rng, pending, features, rewards

    end, _, _, _, features, rewards = jax.lax.while_loop(
        lambda carry: jnp.any(carry[3]), advance,
        (length, env_state, tail_key, pending, features, rewards),
    )
    return features, rewards, (end - length) * num_envs


def unit_embedding(x):
    # A zero encoder output maps to a fixed unit vector; the squared norm keeps
    # gradients finite at the origin.
    norm_sq = jnp.sum(x * x, axis=-1, keepdims=True)
    return jnp.where(norm_sq > 1e-12, x * jax.lax.rsqrt(jnp.maximum(norm_sq, 1e-12)),
                     jax.nn.one_hot(0, x.shape[-1], dtype=x.dtype))


def fourier_basis(seed, repr_dim, num_features, temperature):
    """Frozen random Fourier basis for exp(u . v / t) on unit vectors.

    exp(u . v / t) = exp(1 / t) exp(-|u - v|^2 / (2 t)) is a Gaussian kernel with
    variance t, so frequencies have standard deviation 1 / sqrt(t). The
    approximation degrades quickly below t ~ 0.3; use the exact kernel there.
    """
    key = jax.random.fold_in(jax.random.PRNGKey(seed), 0x524646)
    weight_key, phase_key = jax.random.split(key)
    weights = jax.random.normal(weight_key, (repr_dim, num_features)) / jnp.sqrt(temperature)
    phase = jax.random.uniform(phase_key, (num_features,), maxval=2 * jnp.pi)
    return weights, phase


def fourier_features(embedding, weights, phase):
    # Approximates exp((u . v - 1) / t); the constant exp(1 / t) cancels in the
    # self-normalised Q and would overflow float32 for small temperatures.
    return jnp.sqrt(2 / phase.size) * jnp.cos(unit_embedding(embedding) @ weights + phase)


def reward_summary(features, rewards):
    """Mean feature weighted by reward (row 0) and by one (row 1, the normaliser)."""
    weights = jnp.stack((rewards, jnp.ones_like(rewards)))
    return (weights @ features) / rewards.size


def reconstruct_q(query_features, summary, gamma):
    return (query_features @ summary[0]) / ((query_features @ summary[1]) * (1 - gamma))


def exact_kernel_q(query, future_units, rewards, gamma, temperature=1.0):
    logits = (unit_embedding(query) @ future_units.T) / temperature
    # Subtracting the row maximum rescales each row, which cancels below.
    kernel = jnp.exp(logits - logits.max(axis=-1, keepdims=True))
    return (kernel @ rewards) / (kernel.sum(axis=-1) * (1 - gamma))
