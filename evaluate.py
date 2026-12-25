"""Evaluation, decision tracing, screenshots, and report generation.

Three policies are compared on the same protocol:
  1. a uniform random policy (lower bound),
  2. the untrained DQN network acting greedily (before training),
  3. the trained DQN network acting greedily (after training).
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")  # render to files without a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from environment import make_env, SOLVED_THRESHOLD  # noqa: E402
from train import load_training_log, smoothed_returns  # noqa: E402
from utils import load_json, save_json, moving_average  # noqa: E402

EVAL_SEED_OFFSET = 10_000  # evaluation episodes use different seeds from training


def evaluate_policy(select_action, episodes, seed):
    """Run `episodes` full episodes and return per-episode returns and lengths."""
    env = make_env(seed=seed)
    returns, lengths = [], []
    obs, _ = env.reset(seed=seed)
    ep_return, ep_length = 0.0, 0
    while len(returns) < episodes:
        action = select_action(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        ep_return += reward
        ep_length += 1
        if terminated or truncated:
            returns.append(ep_return)
            lengths.append(ep_length)
            ep_return, ep_length = 0.0, 0
            obs, _ = env.reset()
    env.close()
    return np.asarray(returns), np.asarray(lengths)


def summarize(returns, lengths):
    """Aggregate per-episode results into the statistics reported in the paper."""
    return {
        "episodes": int(len(returns)),
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "min_return": float(np.min(returns)),
        "max_return": float(np.max(returns)),
        "mean_length": float(np.mean(lengths)),
        # "Success" = the episode reached the full 500-step limit (pole held upright).
        "success_rate": float(np.mean(returns >= SOLVED_THRESHOLD)),
    }


def random_policy_eval(episodes, seed):
    """Evaluate a policy that picks uniformly random actions."""
    env = make_env()
    n_actions = env.action_space.n
    env.close()
    rng = np.random.default_rng(seed)
    returns, lengths = evaluate_policy(lambda obs: int(rng.integers(n_actions)),
                                       episodes, seed + EVAL_SEED_OFFSET)
    return summarize(returns, lengths)


def agent_eval(agent, episodes, seed):
    """Evaluate an agent acting greedily (no exploration)."""
    returns, lengths = evaluate_policy(lambda obs: agent.act(obs, greedy=True),
                                       episodes, seed + EVAL_SEED_OFFSET)
    return summarize(returns, lengths)


def trace_decisions(agent, seed, results_dir, steps=30):
    """Write the first `steps` greedy decisions with their Q-values to CSV.

    This shows the decision-making process directly: for each observed state,
    the network's value estimate for each action and the action chosen.
    """
    env = make_env(seed=seed + EVAL_SEED_OFFSET)
    obs, _ = env.reset(seed=seed + EVAL_SEED_OFFSET)
    path = os.path.join(results_dir, f"decision_trace_seed{seed}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["step", "cart_pos", "cart_vel", "pole_angle", "pole_ang_vel",
                         "q_push_left", "q_push_right", "chosen_action"])
        for step in range(steps):
            q = agent.q_values(obs)
            action = agent.act(obs, greedy=True)
            writer.writerow([step, *np.round(obs, 4).tolist(), *np.round(q, 3).tolist(),
                             ["push_left", "push_right"][action]])
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
    env.close()
    return path


def save_screenshot(select_action, seed, out_path, frame_step=100, title=""):
    """Render one episode with rgb_array mode and save a frame to a PNG file."""
    env = make_env(render_mode="rgb_array", seed=seed + EVAL_SEED_OFFSET)
    obs, _ = env.reset(seed=seed + EVAL_SEED_OFFSET)
    frames, step, done = [], 0, False
    frames.append(env.render())
    while not done:
        obs, _, terminated, truncated, _ = env.step(select_action(obs))
        frames.append(env.render())
        step += 1
        done = terminated or truncated
    env.close()
    idx = min(frame_step, len(frames) - 1)
    plt.figure(figsize=(6, 4))
    plt.imshow(frames[idx])
    plt.axis("off")
    plt.title(f"{title}\nframe {idx}, episode length {step}", fontsize=10)
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    return out_path


def build_report(results_dir, metrics_dir, charts_dir, seeds, num_episodes):
    """Aggregate per-seed JSON and CSV results into summary files and charts.

    results_dir holds results_seed*.json and receives summary.json;
    metrics_dir holds the per-episode training CSVs.
    """
    per_seed = [load_json(os.path.join(results_dir, f"results_seed{s}.json")) for s in seeds]

    conditions = [("random", "Random policy"),
                  ("untrained", "Untrained DQN"),
                  ("trained", "Trained DQN")]
    summary = {}
    for key, _ in conditions:
        means = np.array([r[key]["mean_return"] for r in per_seed])
        succ = np.array([r[key]["success_rate"] for r in per_seed])
        summary[key] = {
            "mean_return_across_seeds": float(means.mean()),
            "std_return_across_seeds": float(means.std(ddof=1)) if len(means) > 1 else 0.0,
            "success_rate_across_seeds": float(succ.mean()),
            "per_seed_mean_return": means.tolist(),
        }
    summary["seeds"] = list(seeds)
    summary["episodes_per_evaluation"] = per_seed[0]["trained"]["episodes"]
    summary["training_episodes"] = num_episodes
    summary["solved_at_episode"] = {r["seed"]: r["solved_at_episode"] for r in per_seed}
    save_json(summary, os.path.join(results_dir, "summary.json"))

    # Chart 1: learning curves (raw episode return and 100-episode moving average).
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for s in seeds:
        log = load_training_log(metrics_dir, s)
        ax.plot(log["episode"], log["return"], alpha=0.2, linewidth=0.8)
        ax.plot(log["episode"], smoothed_returns(log), linewidth=2, label=f"seed {s} (100-ep avg)")
    ax.axhline(SOLVED_THRESHOLD, color="k", linestyle="--", linewidth=1,
               label=f"solved threshold ({SOLVED_THRESHOLD:.0f})")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Episode return")
    ax.set_title("DQN learning curve on CartPole-v1")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(charts_dir, "learning_curves.png"), dpi=130)
    plt.close(fig)

    # Chart 2: before/after comparison with per-seed points.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = np.arange(len(conditions))
    means = [summary[k]["mean_return_across_seeds"] for k, _ in conditions]
    stds = [summary[k]["std_return_across_seeds"] for k, _ in conditions]
    ax.bar(xs, means, yerr=stds, capsize=6, color=["#999999", "#6a9fd4", "#2e7d32"])
    for i, (k, _) in enumerate(conditions):
        pts = summary[k]["per_seed_mean_return"]
        ax.scatter([i] * len(pts), pts, color="black", zorder=3, s=18)
    ax.set_xticks(xs, [label for _, label in conditions])
    ax.set_ylabel("Mean return per evaluation episode")
    ax.set_title(f"Greedy evaluation over {summary['episodes_per_evaluation']} episodes per seed")
    ax.axhline(SOLVED_THRESHOLD, color="k", linestyle="--", linewidth=1)
    fig.tight_layout()
    fig.savefig(os.path.join(charts_dir, "before_after_comparison.png"), dpi=130)
    plt.close(fig)
    return summary
