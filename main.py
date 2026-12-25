"""Command-line entry point for the CartPole DQN project.

Examples:
    # Train and evaluate one seed (writes results/results_seed<seed>.json)
    python main.py --seed 0 --episodes 400

    # Aggregate all finished seeds into summary.json and charts
    python main.py --report --seeds 0 1 2 --episodes 400
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from agent import DQNAgent, DQNConfig  # noqa: E402
from environment import describe_env, make_env  # noqa: E402
from evaluate import (agent_eval, build_report, random_policy_eval,  # noqa: E402
                      save_screenshot, trace_decisions)
from train import train_seed  # noqa: E402
from utils import ensure_dirs, save_json  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
METRICS = os.path.join(RESULTS, "metrics")
CHARTS = os.path.join(RESULTS, "charts")
SHOTS = os.path.join(RESULTS, "screenshots")
MODELS = os.path.join(ROOT, "models")


def run_seed(seed, episodes, eval_episodes):
    """Full pipeline for one seed: baselines, training, evaluation, and artifacts."""
    ensure_dirs(METRICS, CHARTS, SHOTS, MODELS)
    cfg = DQNConfig(seed=seed)

    print(f"=== seed {seed}: baselines ===", flush=True)
    random_stats = random_policy_eval(eval_episodes, seed)

    # "Before training": a freshly initialised network acting greedily.
    env = make_env()
    untrained = DQNAgent(env.observation_space.shape[0], env.action_space.n, cfg)
    env.close()
    untrained_stats = agent_eval(untrained, eval_episodes, seed)
    save_screenshot(lambda o: untrained.act(o, greedy=True), seed,
                    os.path.join(SHOTS, f"cartpole_untrained_seed{seed}.png"),
                    title="Untrained DQN (greedy)")

    print(f"=== seed {seed}: training for {episodes} episodes ===", flush=True)
    agent, train_summary = train_seed(seed, episodes, cfg, METRICS, MODELS)

    print(f"=== seed {seed}: evaluating trained agent ===", flush=True)
    trained_stats = agent_eval(agent, eval_episodes, seed)
    save_screenshot(lambda o: agent.act(o, greedy=True), seed,
                    os.path.join(SHOTS, f"cartpole_trained_seed{seed}.png"),
                    title="Trained DQN (greedy)")
    trace_path = trace_decisions(agent, seed, METRICS)

    results = {
        "seed": seed,
        "environment": describe_env(),
        "random": random_stats,
        "untrained": untrained_stats,
        "trained": trained_stats,
        "solved_at_episode": train_summary["solved_at_episode"],
        "training": train_summary,
        "decision_trace": trace_path,
    }
    save_json(results, os.path.join(RESULTS, f"results_seed{seed}.json"))
    print(json.dumps({k: results[k] for k in ("random", "untrained", "trained")}, indent=2))
    return results


def main():
    parser = argparse.ArgumentParser(description="DQN agent for CartPole-v1")
    parser.add_argument("--seed", type=int, default=0, help="seed for one training run")
    parser.add_argument("--episodes", type=int, default=400, help="training episodes")
    parser.add_argument("--eval-episodes", type=int, default=100,
                        help="greedy evaluation episodes per condition")
    parser.add_argument("--report", action="store_true",
                        help="aggregate finished seeds into summary and charts")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0],
                        help="seeds to include in --report")
    args = parser.parse_args()

    if args.report:
        ensure_dirs(CHARTS)
        summary = build_report(RESULTS, METRICS, CHARTS, args.seeds, args.episodes)
        print(json.dumps(summary, indent=2))
    else:
        run_seed(args.seed, args.episodes, args.eval_episodes)


if __name__ == "__main__":
    main()
