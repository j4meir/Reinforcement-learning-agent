"""Unit tests for the environment wrapper, Q-network, replay buffer and DQN learner.

Run from the project root with:  python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from agent import DQNAgent, DQNConfig, QNetwork, ReplayBuffer  # noqa: E402
from environment import make_env, describe_env, SOLVED_THRESHOLD  # noqa: E402


class EnvironmentTests(unittest.TestCase):
    def test_spaces_match_cartpole(self):
        info = describe_env()
        self.assertEqual(info["observation_dim"], 4)
        self.assertEqual(info["n_actions"], 2)
        self.assertEqual(info["max_episode_steps"], 500)
        self.assertEqual(info["solved_threshold"], SOLVED_THRESHOLD)

    def test_seeded_reset_is_reproducible(self):
        a, b = make_env(seed=7), make_env(seed=7)
        np.testing.assert_allclose(a.reset(seed=7)[0], b.reset(seed=7)[0])


class NetworkTests(unittest.TestCase):
    def test_output_has_one_value_per_action(self):
        net = QNetwork(obs_dim=4, n_actions=2, hidden_size=32)
        out = net(torch.zeros(5, 4))
        self.assertEqual(tuple(out.shape), (5, 2))


class ReplayBufferTests(unittest.TestCase):
    def test_add_sample_and_wraparound(self):
        buf = ReplayBuffer(capacity=10, obs_dim=4, rng=np.random.default_rng(0))
        for i in range(15):  # more inserts than capacity forces wrap-around
            buf.add(np.full(4, i, np.float32), i % 2, 1.0, np.full(4, i + 1, np.float32), False)
        self.assertEqual(len(buf), 10)
        obs, actions, rewards, next_obs, terminated = buf.sample(6)
        self.assertEqual(obs.shape, (6, 4))
        self.assertEqual(actions.shape, (6,))
        # After 15 inserts the oldest surviving transition is index 5, so all samples >= 5.
        self.assertTrue(np.all(obs[:, 0] >= 5))


class AgentTests(unittest.TestCase):
    def test_epsilon_decays_linearly_then_holds(self):
        cfg = DQNConfig(eps_start=1.0, eps_end=0.1, eps_decay_steps=100)
        agent = DQNAgent(4, 2, cfg)
        self.assertAlmostEqual(agent.epsilon(), 1.0)
        agent.total_steps = 50
        self.assertAlmostEqual(agent.epsilon(), 0.55)
        agent.total_steps = 10_000
        self.assertAlmostEqual(agent.epsilon(), 0.1)

    def test_no_update_before_learning_starts(self):
        agent = DQNAgent(4, 2, DQNConfig(learning_starts=100, batch_size=8))
        for _ in range(20):
            agent.store(np.zeros(4), 0, 1.0, np.zeros(4), False)
        self.assertIsNone(agent.update())
        self.assertEqual(agent.grad_steps, 0)

    def test_target_network_syncs_on_schedule(self):
        cfg = DQNConfig(learning_starts=16, batch_size=8, target_update_every=3)
        agent = DQNAgent(4, 2, cfg)
        rng = np.random.default_rng(1)
        for _ in range(32):
            agent.store(rng.normal(size=4), int(rng.integers(2)), 1.0, rng.normal(size=4), False)
        # Before the first sync, online and target weights differ after an update.
        agent.update(); agent.update()
        differs = any(not torch.equal(p, q) for p, q in
                      zip(agent.q_net.parameters(), agent.target_net.parameters()))
        self.assertTrue(differs)
        agent.update()  # third gradient step triggers the hard sync
        for p, q in zip(agent.q_net.parameters(), agent.target_net.parameters()):
            self.assertTrue(torch.equal(p, q))

    def test_save_and_load_round_trip(self):
        import tempfile
        agent = DQNAgent(4, 2, DQNConfig(hidden_size=16))
        agent.total_steps = 123
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.pt")
            agent.save(path)
            other = DQNAgent(4, 2, DQNConfig(hidden_size=16, seed=99))
            other.load(path)
        self.assertEqual(other.total_steps, 123)
        x = torch.ones(1, 4)
        self.assertTrue(torch.allclose(agent.q_net(x), other.q_net(x)))


if __name__ == "__main__":
    unittest.main()
