"""Environment configuration for the CartPole-v1 task.

CartPole-v1 (Gymnasium) is a classic control problem. A cart moves along a
frictionless track and must keep a pole upright. The agent observes four
continuous values and chooses one of two discrete actions each step.
"""
import os

# Use a headless SDL video driver so rgb_array rendering works on servers.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import gymnasium as gym  # noqa: E402  (must follow the environment variable)

ENV_ID = "CartPole-v1"

# Gymnasium's registered reward threshold for CartPole-v1. An average return of
# at least this value over 100 consecutive episodes is treated as "solved".
SOLVED_THRESHOLD = 475.0

# Length of the rolling window used to decide whether the task is solved.
SOLVED_WINDOW = 100


def make_env(render_mode=None, seed=None):
    """Create a CartPole-v1 environment and optionally seed its RNG.

    Args:
        render_mode: None for training/evaluation, "rgb_array" for screenshots.
        seed: integer seed applied on the first reset (reproducible episodes).
    """
    env = gym.make(ENV_ID, render_mode=render_mode)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


def describe_env():
    """Return a dictionary summarising the observation and action spaces."""
    env = make_env()
    info = {
        "env_id": ENV_ID,
        "observation_dim": int(env.observation_space.shape[0]),
        "observation_names": [
            "cart_position", "cart_velocity", "pole_angle", "pole_angular_velocity"
        ],
        "n_actions": int(env.action_space.n),
        "action_names": ["push_left", "push_right"],
        "max_episode_steps": int(env.spec.max_episode_steps),
        "reward_per_step": 1.0,
        "solved_threshold": SOLVED_THRESHOLD,
    }
    env.close()
    return info
