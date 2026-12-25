"""Training loop: interact with CartPole, store transitions, and learn online.

Each environment step produces one transition that goes into the replay buffer,
followed by at most one gradient update. Episode statistics are logged to CSV so
the learning curve can be reproduced and plotted.
"""
import csv
import os
import time

import numpy as np
import torch

from agent import DQNAgent, DQNConfig
from environment import make_env, SOLVED_THRESHOLD, SOLVED_WINDOW
from utils import set_global_seed, moving_average, save_json

EPISODE_FIELDS = ["episode", "env_steps", "return", "length", "epsilon", "mean_loss"]


def train_seed(seed, num_episodes, cfg, results_dir, models_dir, log_every=25):
    """Train one DQN agent with a fixed seed and return its summary dictionary.

    Side effects: writes results/metrics/train_seed{seed}.csv, a model checkpoint in
    models/, and a training summary JSON in results/metrics/.
    """
    set_global_seed(seed)
    torch.set_num_threads(1)  # small MLP: one thread is faster than thread overhead

    env = make_env(seed=seed)
    agent = DQNAgent(
        obs_dim=env.observation_space.shape[0],
        n_actions=env.action_space.n,
        cfg=DQNConfig(**{**cfg.to_dict(), "seed": seed}),
    )

    rows, returns = [], []
    obs, _ = env.reset(seed=seed)
    ep_return, ep_length, ep_losses = 0.0, 0, []
    episode, start = 0, time.time()

    while episode < num_episodes:
        action = agent.act(obs)                                   # choose action
        next_obs, reward, terminated, truncated, _ = env.step(action)
        agent.store(obs, action, reward, next_obs, terminated)    # remember transition
        loss = agent.update()                                     # learn from replay
        if loss is not None:
            ep_losses.append(loss)

        ep_return += reward
        ep_length += 1
        obs = next_obs

        if terminated or truncated:                               # episode finished
            episode += 1
            returns.append(ep_return)
            rows.append({
                "episode": episode,
                "env_steps": agent.total_steps,
                "return": ep_return,
                "length": ep_length,
                "epsilon": round(agent.epsilon(), 4),
                "mean_loss": float(np.mean(ep_losses)) if ep_losses else float("nan"),
            })
            if episode % log_every == 0:
                recent = np.mean(returns[-SOLVED_WINDOW:])
                print(f"[seed {seed}] episode {episode:4d} | steps {agent.total_steps:7d} | "
                      f"return {ep_return:5.1f} | avg{min(SOLVED_WINDOW, len(returns))} "
                      f"{recent:6.1f} | eps {agent.epsilon():.3f} | "
                      f"{time.time() - start:6.1f}s", flush=True)
            ep_return, ep_length, ep_losses = 0.0, 0, []
            obs, _ = env.reset()

    env.close()

    # Record the first episode where the rolling average reaches the solved threshold.
    solved_at = None
    for i in range(SOLVED_WINDOW - 1, len(returns)):
        if np.mean(returns[i - SOLVED_WINDOW + 1 : i + 1]) >= SOLVED_THRESHOLD:
            solved_at = i + 1
            break

    csv_path = os.path.join(results_dir, f"train_seed{seed}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=EPISODE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    model_path = os.path.join(models_dir, f"dqn_cartpole_seed{seed}.pt")
    agent.save(model_path)

    summary = {
        "seed": seed,
        "episodes": episode,
        "env_steps": agent.total_steps,
        "gradient_steps": agent.grad_steps,
        "wall_clock_seconds": round(time.time() - start, 1),
        "solved_at_episode": solved_at,
        "final_100_mean_return": float(np.mean(returns[-SOLVED_WINDOW:])),
        "config": agent.cfg.to_dict(),
        "model_path": model_path,
        "log_path": csv_path,
    }
    save_json(summary, os.path.join(results_dir, f"train_summary_seed{seed}.json"))
    return agent, summary


def load_training_log(results_dir, seed):
    """Read a training CSV back into a dictionary of NumPy arrays."""
    path = os.path.join(results_dir, f"train_seed{seed}.csv")
    data = {k: [] for k in EPISODE_FIELDS}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for k in EPISODE_FIELDS:
                data[k].append(float(row[k]))
    return {k: np.asarray(v) for k, v in data.items()}


def smoothed_returns(log, window=SOLVED_WINDOW):
    """Return the moving average of the episode returns in a training log."""
    return moving_average(log["return"], window)
