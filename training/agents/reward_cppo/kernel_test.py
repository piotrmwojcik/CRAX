"""Tests for the reward CPPO kernel Q estimate and future sampling."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from training.agents.reward_cppo.kernel import (
    exact_kernel_q, fourier_basis, fourier_features, reconstruct_q, reward_summary, sample_successors,
)


class KernelQTest(unittest.TestCase):
    def test_exact_kernel_is_self_normalised(self):
        query = jnp.array([[3., 0.], [0., 4.]])
        futures = jnp.array([[1., 0.], [0., 1.], [-1., 0.]])
        rewards = jnp.array([2., -3., 0.])
        expected = np.array([(2 * np.e - 3) / (np.e + 1 + 1 / np.e), (2 - 3 * np.e) / (np.e + 2)]) / (1 - 0.8)
        np.testing.assert_allclose(exact_kernel_q(query, futures, rewards, 0.8), expected, rtol=1e-6)

    def test_temperature_sharpens_without_overflow(self):
        query, futures, rewards = jnp.array([[1., 0.]]), jnp.array([[1., 0.], [0., 1.]]), jnp.array([1., 0.])
        for t in (1.0, 0.1, 0.005):
            expected = 1 / (1 + np.exp(-1 / t)) / 0.5
            np.testing.assert_allclose(exact_kernel_q(query, futures, rewards, 0.5, t), [expected], rtol=1e-6)

    def test_fourier_features_match_exact_kernel(self):
        weights, phase = fourier_basis(0, 2, 65536, 0.5)
        states = jnp.array([[1., 0.], [0.6, 0.8], [0., 1.]])
        rewards = jnp.array([1., 2., -1.])
        features = fourier_features(states, weights, phase)
        q = reconstruct_q(features, reward_summary(features, rewards), 0.5)
        np.testing.assert_allclose(q, exact_kernel_q(states, states, rewards, 0.5, 0.5), atol=0.05)


class SampleSuccessorsTest(unittest.TestCase):
    def test_futures_stop_at_termination(self):
        # One env, 4 steps, terminating at step 1; gamma near 1 pushes lags long.
        traj = {
            "reward": jnp.ones((4, 1)),
            "discount": jnp.array([[1.], [0.], [1.], [1.]]),
            "successor": jnp.arange(4.)[:, None, None] + 10,
        }

        def rollout_step(state, rng):
            return state, rng, {"reward": jnp.ones(1), "discount": jnp.ones(1),
                                "successor": jnp.full((1, 1), 99.)}

        features, rewards, _ = sample_successors(
            traj, None, rollout_step, 0.999, 1000, jax.random.PRNGKey(0))
        # Steps 0 and 1 belong to the terminated episode: their futures are
        # either a live successor inside it or the absorbing state.
        for t in (0, 1):
            live = features[t, 0, -1] == 1
            self.assertTrue(bool(~live) or float(features[t, 0, 0]) in (10., 11.))
            self.assertEqual(float(rewards[t, 0]), float(live))


if __name__ == "__main__":
    unittest.main()
