"""Deep Q-Network (DQN) agent: Q-network, replay buffer, and learning rule.

The agent learns an action-value function Q(s, a; theta) with a neural network.
Learning follows the DQN recipe of Mnih et al. (2015):
  * epsilon-greedy exploration with a linearly decaying epsilon,
  * an experience replay buffer that breaks correlations between samples,
  * a periodically synchronised target network for stable bootstrapped targets.
"""
import copy
import random
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DQNConfig:
    """Hyperparameters for the DQN learner. Defaults were tuned for CartPole-v1."""

    hidden_size: int = 128           # width of each hidden layer
    gamma: float = 0.99              # discount factor for future rewards
    learning_rate: float = 1e-3      # Adam step size
    batch_size: int = 64             # transitions per gradient step
    buffer_size: int = 50_000        # replay buffer capacity
    learning_starts: int = 1_000     # transitions stored before learning begins
    target_update_every: int = 500   # gradient steps between target syncs
    eps_start: float = 1.0           # initial exploration probability
    eps_end: float = 0.05            # final exploration probability
    eps_decay_steps: int = 10_000    # environment steps for epsilon to decay
    grad_clip: float = 10.0          # maximum gradient norm (stability)
    seed: int = 0

    def to_dict(self):
        """Return the configuration as a plain dictionary for logging."""
        return asdict(self)


class QNetwork(nn.Module):
    """Multilayer perceptron mapping an observation to one Q-value per action."""

    def __init__(self, obs_dim, n_actions, hidden_size=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_actions),  # linear output: raw Q-values
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    """Fixed-size circular buffer of (s, a, r, s', terminated) transitions."""

    def __init__(self, capacity, obs_dim, rng):
        self.capacity = capacity
        self.rng = rng
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        # 1.0 only for true terminal states. Time-limit truncation is NOT
        # terminal, so the target still bootstraps from the next state.
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, terminated):
        """Insert one transition, overwriting the oldest one when full."""
        i = self.ptr
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.terminated[i] = float(terminated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        """Draw a uniform random minibatch of stored transitions."""
        idx = self.rng.integers(0, self.size, size=batch_size)
        return (
            self.obs[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_obs[idx],
            self.terminated[idx],
        )

    def __len__(self):
        return self.size


class DQNAgent:
    """Learns a greedy policy from interaction through temporal-difference updates."""

    def __init__(self, obs_dim, n_actions, cfg=None):
        self.cfg = cfg or DQNConfig()
        self.n_actions = n_actions
        torch.manual_seed(self.cfg.seed)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.py_rng = random.Random(self.cfg.seed)

        # Online network is trained; target network is a slowly updated copy.
        self.q_net = QNetwork(obs_dim, n_actions, self.cfg.hidden_size)
        self.target_net = copy.deepcopy(self.q_net)
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.cfg.learning_rate)
        self.buffer = ReplayBuffer(self.cfg.buffer_size, obs_dim, self.rng)

        self.total_steps = 0   # environment transitions seen
        self.grad_steps = 0    # gradient updates performed

    def epsilon(self):
        """Current exploration rate, decayed linearly with environment steps."""
        frac = min(1.0, self.total_steps / self.cfg.eps_decay_steps)
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    def act(self, obs, greedy=False):
        """Choose an action: epsilon-greedy while training, pure greedy when evaluating."""
        if not greedy and self.py_rng.random() < self.epsilon():
            return self.py_rng.randrange(self.n_actions)  # explore
        with torch.no_grad():
            q_values = self.q_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(q_values.argmax(dim=1).item())  # exploit

    def q_values(self, obs):
        """Return the Q-value vector for one observation (used for decision traces)."""
        with torch.no_grad():
            return self.q_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0].numpy()

    def store(self, obs, action, reward, next_obs, terminated):
        """Record one environment transition in the replay buffer."""
        self.buffer.add(obs, action, reward, next_obs, terminated)
        self.total_steps += 1

    def update(self):
        """Perform one gradient step on a replay minibatch.

        Returns the Huber loss as a float, or None while the buffer is warming up.
        """
        cfg = self.cfg
        if len(self.buffer) < max(cfg.learning_starts, cfg.batch_size):
            return None

        obs, actions, rewards, next_obs, terminated = self.buffer.sample(cfg.batch_size)
        obs = torch.as_tensor(obs)
        next_obs = torch.as_tensor(next_obs)
        actions = torch.as_tensor(actions).unsqueeze(1)
        rewards = torch.as_tensor(rewards)
        terminated = torch.as_tensor(terminated)

        # Q(s, a) for the actions that were actually taken.
        q_sa = self.q_net(obs).gather(1, actions).squeeze(1)

        # Bellman target: r + gamma * max_a' Q_target(s', a') for non-terminal s'.
        with torch.no_grad():
            max_next_q = self.target_net(next_obs).max(dim=1).values
            target = rewards + cfg.gamma * (1.0 - terminated) * max_next_q

        loss = F.smooth_l1_loss(q_sa, target)  # Huber loss limits outlier gradients
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), cfg.grad_clip)
        self.optimizer.step()

        self.grad_steps += 1
        if self.grad_steps % cfg.target_update_every == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())  # hard target sync
        return float(loss.item())

    def save(self, path):
        """Save network weights and the configuration used to train them."""
        torch.save(
            {
                "q_net": self.q_net.state_dict(),
                "config": self.cfg.to_dict(),
                "total_steps": self.total_steps,
                "grad_steps": self.grad_steps,
            },
            path,
        )

    def load(self, path):
        """Load weights saved by `save` into both the online and target networks."""
        checkpoint = torch.load(path, weights_only=False)
        self.q_net.load_state_dict(checkpoint["q_net"])
        self.target_net.load_state_dict(checkpoint["q_net"])
        self.total_steps = checkpoint["total_steps"]
        self.grad_steps = checkpoint["grad_steps"]
