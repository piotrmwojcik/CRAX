"""Reward CPPO: PPO with a contrastive (InfoNCE) critic in place of a value network.

Ported from the reward-conditioned CPPO agent in the CPPO repository. Per update:

1. Collect `unroll_length` steps from `num_envs` environments.
2. Pair every transition with one future observation at a geometric lag
   (continuing the rollout on-policy when the future lies past its end).
3. Fit phi(s, a) and psi(s_f) with forward InfoNCE on unit-norm dot products
   divided by `temperature`.
4. Q(s, a) is the self-normalised kernel average of sampled future rewards;
   V(s) averages Q over `num_mc_samples` actions from the pre-update policy.
5. Run PPO on the normalised advantage Q - V.

The agent optimises reward only; environment costs are logged but not
constrained.
"""

import functools
import logging
import os
import time
from typing import Any, Callable, Optional

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.training.train_state import TrainState

from crax import envs
from training import acting
from training.acme import running_statistics, specs
from training.agents.reward_cppo import kernel
from training.agents.reward_cppo.networks import Actor, FutureStateEncoder, SAEncoder


# Reported per update under gradient/ (training/ holds the per-eval means).
GRADIENT_METRICS = ("critic_loss", "categorical_accuracy", "absorbing_fraction", "actor_loss",
                    "ppo_loss", "entropy", "approx_kl", "advantage_std", "actor_epochs")


def _check_config(num_envs, unroll_length, batch_size, discounting, temperature,
                  num_fourier_features, num_mc_samples, num_updates_per_batch):
    if (num_envs * unroll_length) % batch_size:
        raise ValueError("num_envs * unroll_length must be divisible by batch_size")
    if batch_size < 2 or num_mc_samples < 1 or num_updates_per_batch < 1:
        raise ValueError("Use batch_size >= 2, num_mc_samples >= 1 and num_updates_per_batch >= 1")
    if not 0 <= discounting < 1:
        raise ValueError("reward_cppo requires 0 <= discounting < 1")
    if not temperature > 0:
        raise ValueError("temperature must be positive")
    if num_fourier_features is not None and num_fourier_features < 1:
        raise ValueError("num_fourier_features must be positive, or None for the exact kernel")


def train(
        environment: envs.Env,
        num_timesteps: int,
        episode_length: int,
        eval_env: Optional[envs.Env] = None,
        action_repeat: int = 1,
        num_envs: int = 256,
        unroll_length: int = 64,
        batch_size: int = 256,
        num_updates_per_batch: int = 8,
        critic_epochs: Optional[int] = None,
        learning_rate: float = 3e-4,
        critic_learning_rate: float = 3e-4,
        max_grad_norm: Optional[float] = 1.0,
        discounting: float = 0.99,
        clipping_epsilon: float = 0.2,
        advantage_std_floor: float = 0.0,
        target_kl: Optional[float] = None,
        kl_stop_per_minibatch: bool = False,
        entropy_cost: float = 1e-3,
        num_mc_samples: int = 32,
        num_kernel_futures: Optional[int] = None,
        normalize_observations: bool = False,
        repr_dim: int = 64,
        temperature: float = 1.0,
        num_fourier_features: Optional[int] = None,
        max_future_lag: Optional[int] = None,
        hidden_dim: int = 512,
        log_std_max: float = 2.0,
        num_hidden_layers: int = 4,
        reward_shift: float = 0.0,
        absorbing_reward: float = 0.0,
        gradient_log_interval: int = 10,
        num_evals: int = 5,
        num_eval_envs: int = 128,
        deterministic_eval: bool = False,
        seed: int = 0,
        progress_fn: Callable[..., None] = lambda *args: None,
        policy_params_fn: Callable[..., None] = lambda *args: None,
        save_checkpoint_path: Optional[str] = None,
):
    """Trains reward CPPO.

    Args beyond the usual PPO ones:
      batch_size: InfoNCE and PPO minibatch size (the critic's number of negatives + 1).
      num_updates_per_batch: epochs over each rollout, for both critic and actor.
      advantage_std_floor: advantages are divided by max(std, floor) instead of
        std, so near-zero advantages (e.g. once falls vanish) are not scaled up
        to unit size. Measured in raw Q units.
      kl_stop_per_minibatch: with target_kl, check the limit before every actor
        minibatch step instead of after every epoch: the step whose minibatch
        already exceeds target_kl, and every later one in this update, is
        skipped. `actor_epochs` then counts fractional epochs.
      target_kl: if set, stop the actor's epochs for a rollout once an epoch's
        mean approx KL exceeds it (the first epoch always runs).
      critic_epochs: critic epochs per rollout, if different (default: num_updates_per_batch).
      critic_learning_rate: Adam learning rate of both encoders.
      num_mc_samples: policy actions averaged to estimate V(s).
      num_kernel_futures: with the exact kernel, Q and V average over this many
        futures drawn at random (without replacement) from the rollout's, instead
        of all of them; cost scales linearly with it. None uses all.
      normalize_observations: standardise observations with running statistics
        (updated from each rollout) for the actor and both encoders.
      repr_dim: embedding size of phi and psi.
      temperature: logits are phi . psi / temperature in the loss and the Q kernel.
      num_fourier_features: random Fourier features for the Q kernel, or None for
        the exact kernel. Use None for temperature below ~0.3.
      max_future_lag: optional cap on the geometric lag, bounding the on-policy
        continuation past each rollout (default: the episode length).
      hidden_dim, num_hidden_layers: width and depth of all three MLPs.
      log_std_max: upper bound of the policy's pre-tanh log standard deviation.
      reward_shift: constant added to the reward of every live future the critic
        averages over (the absorbing state keeps reward 0), so that staying alive
        outranks falling when step rewards can be negative. Logged rewards are
        unchanged.
      absorbing_reward: reward the critic assigns to the absorbing state (after
        a termination) instead of 0; negative values penalise falling.
      gradient_log_interval: report `gradient/*` metrics of every N-th update
        (each averaged over that update's minibatches and epochs); 0 disables.
        `episodic/*` (means over training episodes that ended since the last
        report) uses the same interval, or every 10 updates when it is 0.

    Step counting: `num_timesteps`, the logged step and `training/sps` count every
    environment step simulated, including the on-policy continuation past each
    rollout that supplies late futures (`training/successor_tail_steps`), so
    they compare directly with PPO. `training/rollout_steps` counts only the
    steps that entered training batches.

    Returns:
      (make_policy, (obs_stats, actor_params), metrics, eval_env)
    """
    num_timesteps = int(num_timesteps)
    if max_grad_norm is None:
        max_grad_norm = 1.0
    _check_config(num_envs, unroll_length, batch_size, discounting, temperature,
                  num_fourier_features, num_mc_samples, num_updates_per_batch)
    gamma = float(discounting)
    if num_kernel_futures is not None:
        if num_fourier_features is not None:
            raise ValueError("num_kernel_futures applies to the exact kernel (num_fourier_features None)")
        if not 1 <= num_kernel_futures <= num_envs * unroll_length:
            raise ValueError("num_kernel_futures must be in [1, num_envs * unroll_length]")
    if critic_epochs is None:
        critic_epochs = num_updates_per_batch
    if critic_epochs < 1:
        raise ValueError("critic_epochs must be at least 1")

    # Environments.
    train_env = envs.training.wrap(
        kernel.SuccessorObservationWrapper(environment),
        episode_length=episode_length, action_repeat=action_repeat,
    )
    eval_env_raw = eval_env or environment
    eval_env_w = envs.training.wrap(eval_env_raw, episode_length=episode_length, action_repeat=action_repeat)
    obs_size = environment.observation_size
    if not isinstance(obs_size, int):
        raise ValueError("reward_cppo supports flat vector observations only")
    action_size = int(environment.action_size)

    # Networks and optimisers.
    hidden = (hidden_dim,) * num_hidden_layers
    actor = Actor(action_size=action_size, hidden_sizes=hidden, log_std_max=log_std_max)
    sa_encoder = SAEncoder(hidden_sizes=hidden, output_dim=repr_dim)
    future_encoder = FutureStateEncoder(hidden_sizes=hidden, output_dim=repr_dim)

    key = jax.random.PRNGKey(seed)
    key, env_key, eval_key, actor_key, sa_key, g_key = jax.random.split(key, 6)

    def make_state(module, params, lr):
        tx = optax.chain(optax.clip_by_global_norm(max_grad_norm), optax.adam(lr))
        return TrainState.create(apply_fn=module.apply, params=params, tx=tx)

    actor_state = make_state(actor, actor.init(actor_key, jnp.zeros((1, obs_size))), learning_rate)
    sa_state = make_state(
        sa_encoder, sa_encoder.init(sa_key, jnp.zeros((1, obs_size)), jnp.zeros((1, action_size))),
        critic_learning_rate)
    future_state = make_state(
        future_encoder, future_encoder.init(g_key, jnp.zeros((1, obs_size + 1))), critic_learning_rate)

    if num_fourier_features is not None:
        weights, phase = kernel.fourier_basis(seed, repr_dim, num_fourier_features, temperature)

    # Policy.
    def sample_action(actor_params, obs, rng):
        means, log_stds = actor.apply(actor_params, obs)
        noise = jax.random.normal(rng, means.shape, means.dtype)
        x_t = means + jnp.exp(log_stds) * noise
        log_prob = (-0.5 * noise ** 2 - log_stds - 0.5 * jnp.log(2 * jnp.pi)).sum(-1)
        return nn.tanh(x_t), x_t, log_prob

    def normalize(obs, stats):
        # Clipped, so a dimension that rarely varies (e.g. an empty lidar bin)
        # cannot produce huge inputs once it does.
        return running_statistics.normalize(obs, stats, max_abs_value=10.0)

    def normalize_future(future, stats):
        # Keep the absorbing state at zero; standardise only live successors.
        live = future[..., -1:]
        return jnp.where(live > 0, jnp.concatenate((normalize(future[..., :-1], stats), live), -1), 0.)

    def make_policy(params, deterministic: bool = False):
        stats, actor_params = params

        def policy(obs, rng):
            obs = normalize(obs, stats)
            if deterministic:
                return nn.tanh(actor.apply(actor_params, obs)[0]), {}
            return sample_action(actor_params, obs, rng)[0], {}
        return policy

    # Losses.
    def critic_loss(sa_params, future_params, batch):
        phi = kernel.unit_embedding(sa_encoder.apply(sa_params, batch["obs"], batch["action"]))
        psi = kernel.unit_embedding(future_encoder.apply(future_params, batch["future"]))
        logits = (phi @ psi.T) / temperature
        loss = -jnp.mean(jnp.diag(logits) - jax.nn.logsumexp(logits, axis=1))
        accuracy = jnp.mean(jnp.argmax(logits, axis=1) == jnp.arange(logits.shape[0]))
        return loss, {"critic_loss": loss, "categorical_accuracy": accuracy,
                      "logits_pos": jnp.diag(logits).mean(), "logits_mean": logits.mean()}

    def actor_loss(actor_params, batch):
        means, log_stds = actor.apply(actor_params, batch["obs"])
        noise = (batch["x_t"] - means) / (jnp.exp(log_stds) + 1e-8)
        log_prob = (-0.5 * noise ** 2 - log_stds - 0.5 * jnp.log(2 * jnp.pi)).sum(-1)
        ratio = jnp.exp(log_prob - batch["old_log_prob"])
        advantage = batch["advantage"]
        clipped = jnp.clip(ratio, 1 - clipping_epsilon, 1 + clipping_epsilon)
        ppo_loss = jnp.mean(jnp.maximum(-advantage * ratio, -advantage * clipped))
        entropy = (log_stds + 0.5 * jnp.log(2 * jnp.pi * jnp.e)).sum(-1).mean()
        loss = ppo_loss - entropy_cost * entropy
        return loss, {"actor_loss": loss, "ppo_loss": ppo_loss, "entropy": entropy,
                      "approx_kl": jnp.mean((ratio - 1) - jnp.log(ratio + 1e-8))}

    def minibatches(data, order):
        return jax.tree_util.tree_map(lambda x: x[order].reshape((-1, batch_size) + x.shape[1:]), data)

    # One PPO update.
    @jax.jit
    def update(actor_state, sa_state, future_state, obs_stats, env_state, key):
        rollout_key, future_key, critic_key, value_key, actor_key = jax.random.split(key, 5)
        old_params = actor_state.params
        old_stats = obs_stats

        def rollout_step(state, rng):
            rng, sample_key = jax.random.split(rng)
            action, x_t, log_prob = sample_action(old_params, normalize(state.obs, old_stats), sample_key)
            next_state = train_env.step(state, action)
            step = {
                "obs": state.obs, "action": action, "x_t": x_t, "log_prob": log_prob,
                "reward": next_state.reward, "discount": 1.0 - next_state.done,
                "successor": next_state.info["successor"],
                "cost": next_state.info.get("cost", jnp.zeros_like(next_state.reward)),
            }
            return next_state, rng, step

        def scan_step(carry, _):
            state, rng = carry
            state, rng, step = rollout_step(state, rng)
            # Episode totals kept by the episode wrapper; read where an episode ends.
            step["episode_metrics"] = state.info["episode_metrics"]
            step["episode_done"] = state.info["episode_done"]
            return (state, rng), step

        (env_state, _), traj = jax.lax.scan(scan_step, (env_state, rollout_key), None, length=unroll_length)
        future, reward, tail_steps = kernel.sample_successors(
            traj, env_state, rollout_step, gamma, episode_length, future_key, max_future_lag)

        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        data = {"obs": flat(traj["obs"]), "action": flat(traj["action"]), "x_t": flat(traj["x_t"]),
                "old_log_prob": flat(traj["log_prob"]), "future": flat(future), "reward": flat(reward)}
        count = data["reward"].size
        if normalize_observations:
            obs_stats = running_statistics.update(obs_stats, data["obs"], std_min_value=0.1)
        data["obs"] = normalize(data["obs"], obs_stats)
        data["future"] = normalize_future(data["future"], obs_stats)
        # The final future feature is the presence bit: 1 live, 0 absorbing.
        live = data["future"][..., -1]
        data["reward"] = data["reward"] + reward_shift * live + absorbing_reward * (1 - live)

        # Critic.
        def fit_critic(states, batch):
            sa, fut = states
            (_, metrics), grads = jax.value_and_grad(critic_loss, (0, 1), has_aux=True)(
                sa.params, fut.params, batch)
            metrics["absorbing_fraction"] = jnp.mean(batch["future"][..., -1] == 0)
            return (sa.apply_gradients(grads=grads[0]), fut.apply_gradients(grads=grads[1])), metrics

        def critic_epoch(states, rng):
            return jax.lax.scan(fit_critic, states, minibatches(data, jax.random.permutation(rng, count)))

        (sa_state, future_state), critic_metrics = jax.lax.scan(
            critic_epoch, (sa_state, future_state), jax.random.split(critic_key, critic_epochs))

        # Q for any (obs, action) minibatch.
        order = jnp.arange(count)
        if num_fourier_features is None:
            kernel_futures, kernel_rewards = data["future"], data["reward"]
            if num_kernel_futures is not None and num_kernel_futures < count:
                # fold_in keeps the other keys, and so default runs, unchanged.
                subset = jax.random.permutation(jax.random.fold_in(value_key, 1), count)[:num_kernel_futures]
                kernel_futures, kernel_rewards = kernel_futures[subset], kernel_rewards[subset]
            future_units = kernel.unit_embedding(future_encoder.apply(future_state.params, kernel_futures))

            def score(query):
                return kernel.exact_kernel_q(query, future_units, kernel_rewards, gamma, temperature)
        else:
            def accumulate(total, batch):
                states, rewards = batch
                features = kernel.fourier_features(
                    future_encoder.apply(future_state.params, states), weights, phase)
                return total + kernel.reward_summary(features, rewards), None

            summary, _ = jax.lax.scan(accumulate, jnp.zeros((2,) + phase.shape),
                                      minibatches((data["future"], data["reward"]), order))
            summary = summary / (count // batch_size)

            def score(query):
                return kernel.reconstruct_q(kernel.fourier_features(query, weights, phase), summary, gamma)

        def score_batch(rng, inputs):
            obs, action = inputs
            q = lambda a: score(sa_encoder.apply(sa_state.params, obs, a))
            rng, sample_key = jax.random.split(rng)

            def add_policy_sample(total, k):
                return total + q(sample_action(old_params, obs, k)[0]), None

            taken = q(action)
            v_sum, _ = jax.lax.scan(add_policy_sample, jnp.zeros_like(taken),
                                    jax.random.split(sample_key, num_mc_samples))
            return rng, (taken, v_sum / num_mc_samples)

        _, (q, v) = jax.lax.scan(score_batch, value_key, minibatches((data["obs"], data["action"]), order))
        advantage = (q - v).reshape(-1)
        actor_data = {"obs": data["obs"], "x_t": data["x_t"], "old_log_prob": data["old_log_prob"],
                      "advantage": (advantage - advantage.mean())
                                   / (jnp.maximum(advantage.std(), advantage_std_floor) + 1e-8)}

        # Actor.
        def fit_actor(state, batch):
            (_, metrics), grad = jax.value_and_grad(actor_loss, has_aux=True)(state.params, batch)
            return state.apply_gradients(grads=grad), metrics

        def try_actor_step(state, batch):
            (_, step_metrics), grad = jax.value_and_grad(actor_loss, has_aux=True)(state.params, batch)
            # approx_kl is measured at the current parameters, before this step.
            over = step_metrics["approx_kl"] > target_kl
            state = jax.lax.cond(over, lambda s: s, lambda s: s.apply_gradients(grads=grad), state)
            return state, step_metrics, over

        def skip_actor_step(state, batch):
            shapes = jax.eval_shape(try_actor_step, state, batch)[1]
            return state, jax.tree_util.tree_map(lambda x: jnp.zeros(x.shape, x.dtype), shapes), jnp.array(True)

        def actor_step(carry, batch):
            state, stopped = carry
            # Once the limit is hit, later minibatches are not computed at all.
            state, step_metrics, over = jax.lax.cond(stopped, skip_actor_step, try_actor_step, state, batch)
            stopped = stopped | over
            return (state, stopped), (step_metrics, 1.0 - stopped.astype(jnp.float32))

        def run_actor_epoch(carry, rng):
            batches = minibatches(actor_data, jax.random.permutation(rng, count))
            if kl_stop_per_minibatch and target_kl is not None:
                carry, (step_metrics, applied) = jax.lax.scan(actor_step, carry, batches)
                # Means over the minibatch steps that were applied.
                epoch_metrics = jax.tree_util.tree_map(
                    lambda m: jnp.sum(m * applied) / jnp.maximum(applied.sum(), 1.0), step_metrics)
                return carry, (epoch_metrics, applied.mean())
            state, stopped = carry
            state, step_metrics = jax.lax.scan(fit_actor, state, batches)
            epoch_metrics = jax.tree_util.tree_map(jnp.mean, step_metrics)
            if target_kl is not None:
                stopped = stopped | (epoch_metrics["approx_kl"] > target_kl)
            return (state, stopped), (epoch_metrics, jnp.float32(1.0))

        def skip_actor_epoch(carry, rng):
            # Same output structure as run_actor_epoch, without the computation.
            shapes = jax.eval_shape(run_actor_epoch, carry, rng)[1]
            return carry, jax.tree_util.tree_map(lambda x: jnp.zeros(x.shape, x.dtype), shapes)

        def actor_epoch(carry, rng):
            # Epochs after the KL limit was hit are skipped (a real branch, not computed).
            return jax.lax.cond(carry[1], skip_actor_epoch, run_actor_epoch, carry, rng)

        (actor_state, _), (epoch_metrics, ran) = jax.lax.scan(
            actor_epoch, (actor_state, jnp.array(False)), jax.random.split(actor_key, num_updates_per_batch))
        # Means over the epochs that were applied, weighted by the share of each that ran.
        actor_metrics = jax.tree_util.tree_map(lambda m: jnp.sum(m * ran) / jnp.maximum(ran.sum(), 1e-6),
                                               epoch_metrics)
        actor_metrics["actor_epochs"] = ran.sum()

        metrics = jax.tree_util.tree_map(jnp.mean, {**critic_metrics, **actor_metrics})
        metrics.update(q_taken_mean=q.mean(), v_mc_mean=v.mean(), advantage_std=advantage.std(),
                       rollout_reward_mean=traj["reward"].mean(), rollout_cost_mean=traj["cost"].mean(),
                       successor_tail_steps=tail_steps)
        # Sums over episodes that ended in this rollout, logged as episodic/* means.
        ended = traj["episode_done"]
        metrics["episodic"] = {name: jnp.sum(value * ended) for name, value in traj["episode_metrics"].items()}
        metrics["episodic"]["count"] = jnp.sum(ended)
        return actor_state, sa_state, future_state, obs_stats, env_state, metrics

    # Evaluation and checkpointing.
    evaluator = None
    if num_evals > 0:
        evaluator = acting.Evaluator(
            eval_env_w, functools.partial(make_policy, deterministic=deterministic_eval),
            num_eval_envs=num_eval_envs, episode_length=episode_length,
            action_repeat=action_repeat, key=eval_key,
        )

    def save_checkpoint(step):
        if save_checkpoint_path is None:
            return
        params = {"obs_stats": obs_stats, "actor": actor_state.params, "sa_encoder": sa_state.params,
                  "future_encoder": future_state.params}
        path = os.path.join(str(save_checkpoint_path), f"{step:012d}.msgpack")
        with open(path, "wb") as f:
            f.write(serialization.to_bytes(jax.device_get(params)))

    # Training loop. Each update simulates its rollout plus a variable on-policy
    # tail (up to max_future_lag steps per environment); both count as env steps.
    steps_per_update = num_envs * unroll_length
    max_tail = num_envs * min(max_future_lag or episode_length, episode_length)
    num_chunks = max(num_evals - 1, 1)
    steps_per_chunk = num_timesteps / num_chunks
    logging.info("reward_cppo: %d rollout + up to %d tail env steps per update, "
                 "about %d updates, eval every %d env steps",
                 steps_per_update, max_tail,
                 int(np.ceil(num_timesteps / (steps_per_update + max_tail))), int(steps_per_chunk))

    env_state = jax.jit(train_env.reset)(jax.random.split(env_key, num_envs))
    # Identity (mean 0, std 1) until updated; stays so when normalisation is off.
    obs_stats = running_statistics.init_state(specs.Array((obs_size,), jnp.dtype('float32')))
    metrics = {}
    if evaluator is not None and num_evals > 1:
        metrics = evaluator.run_evaluation((obs_stats, actor_state.params), training_metrics={})
        progress_fn(0, metrics)

    def log_gradient_metrics(step, train_metrics):
        values = jax.device_get({k: train_metrics[k] for k in GRADIENT_METRICS})
        row = {f"gradient/{k}": float(v) for k, v in values.items()}
        # Actor and critic take the same number of minibatch steps per update.
        row["gradient/gradient_step"] = int(actor_state.step)
        progress_fn(step, row)

    if gradient_log_interval > 0:
        try:
            import wandb
            if wandb.run is not None:
                wandb.define_metric("gradient/gradient_step")
                wandb.define_metric("gradient/*", step_metric="gradient/gradient_step")
        except ImportError:
            pass

    episodic_sum = None

    def log_episodic_metrics(step):
        # Mean of each episode total over the episodes that ended since the last call,
        # like the episodic/* metrics of the PPO agents.
        nonlocal episodic_sum
        if episodic_sum is None:
            return
        totals = jax.device_get(episodic_sum)
        episodic_sum = None
        count = float(totals.pop("count"))
        if count > 0:
            row = {f"episodic/{name}": float(value) / count for name, value in totals.items()}
            row["episodic/num_episodes"] = count
            progress_fn(step, row)

    current_step = 0  # every simulated env step: rollouts and tails
    rollout_steps = 0  # env steps that entered training batches
    loop_key = key
    done_updates = 0
    for chunk in range(num_chunks):
        t0 = time.time()
        chunk_start = current_step
        chunk_end = num_timesteps if chunk == num_chunks - 1 else int(round((chunk + 1) * steps_per_chunk))
        chunk_sum, chunk_updates = None, 0
        while current_step < chunk_end:
            loop_key, update_key = jax.random.split(loop_key)
            actor_state, sa_state, future_state, obs_stats, env_state, train_metrics = update(
                actor_state, sa_state, future_state, obs_stats, env_state, update_key)
            done_updates += 1
            chunk_updates += 1
            rollout_steps += steps_per_update
            current_step += steps_per_update + int(train_metrics["successor_tail_steps"])
            episodes = train_metrics.pop("episodic")
            episodic_sum = episodes if episodic_sum is None else jax.tree_util.tree_map(
                jnp.add, episodic_sum, episodes)
            chunk_sum = train_metrics if chunk_sum is None else jax.tree_util.tree_map(
                jnp.add, chunk_sum, train_metrics)
            if gradient_log_interval > 0 and done_updates % gradient_log_interval == 0:
                log_gradient_metrics(current_step, train_metrics)
            if done_updates % (gradient_log_interval or 10) == 0:
                log_episodic_metrics(current_step)
        if chunk_sum is None:
            break
        jax.block_until_ready(actor_state.params)
        log_episodic_metrics(current_step)
        # Mean over every update since the previous eval.
        training_metrics = {f"training/{k}": float(v) / chunk_updates
                            for k, v in jax.device_get(chunk_sum).items()}
        training_metrics["training/sps"] = (current_step - chunk_start) / (time.time() - t0)
        training_metrics["training/rollout_steps"] = rollout_steps
        progress_fn(current_step, training_metrics)

        policy_params_fn(current_step, make_policy, (obs_stats, actor_state.params))
        save_checkpoint(current_step)
        if evaluator is not None:
            metrics = evaluator.run_evaluation((obs_stats, actor_state.params), training_metrics)
            progress_fn(current_step, metrics)
        else:
            metrics = training_metrics

    logging.info("reward_cppo total steps: %d", current_step)
    return make_policy, (obs_stats, actor_state.params), metrics, eval_env_raw
