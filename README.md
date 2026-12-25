# PoleKeeper: A Deep Q-Network Agent for CartPole-v1

PoleKeeper is a reinforcement learning agent that learns to balance a pole on a moving cart
in the Gymnasium `CartPole-v1` simulation. It uses a Deep Q-Network (DQN) trained from
environment interaction alone. This is Option 2 (Game-Playing Agent) from the project brief.

The full write-up is in `documentation/Technical_Report.docx`.

## Results (3 seeds, 1,500 training episodes each, 100 greedy evaluation episodes per condition)

| Condition | Mean return (across seeds) | Success rate (reaches 500 steps) |
|---|---|---|
| Random policy | 23.3 | 0% |
| Untrained DQN (greedy) | 36.7 | 0% |
| Trained DQN (greedy) | 378.2 | 67% (seeds 0 and 2: 100%; seed 1: 0%) |

The training-time 100-episode average never reached the solved threshold of 475 in any seed,
and seed 1 did not converge within the budget. See Section 8 of the report.

## Requirements

- Python 3.13
- Packages in `requirements.txt` (Gymnasium 1.4.0, PyTorch 2.16.0, NumPy, Matplotlib, pygame)
- CPU only. Each seed takes about 6 to 7 minutes on two CPU cores.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the tests

```bash
python -m unittest discover -s tests -v
```

## Train and evaluate

```bash
python main.py --seed 0 --episodes 1500
python main.py --seed 1 --episodes 1500
python main.py --seed 2 --episodes 1500
python main.py --report --seeds 0 1 2 --episodes 1500
```

Each seed run writes:
- `results/results_seed{seed}.json`: baseline, trained, and random evaluation statistics
- `results/metrics/train_seed{seed}.csv`: one row per training episode
- `results/metrics/decision_trace_seed{seed}.csv`: the first 30 greedy decisions with Q-values
- `results/screenshots/cartpole_{untrained,trained}_seed{seed}.png`
- `models/dqn_cartpole_seed{seed}.pt`: trained weights and configuration

The `--report` step writes `results/metrics/summary.json` and the charts in `results/charts/`.

## Project structure

```
reinforcement-learning-agent/
├── main.py                  # command-line entry point
├── requirements.txt
├── src/
│   ├── environment.py       # CartPole-v1 setup and specification
│   ├── agent.py             # Q-network, replay buffer, DQN learner
│   ├── train.py             # training loop and logging
│   ├── evaluate.py          # evaluation, decision traces, screenshots, charts
│   └── utils.py             # seeding, JSON I/O, moving average
├── tests/
│   └── test_agent.py        # unit tests
├── data/                    # empty: the simulation generates all data (see data/raw/.gitkeep)
├── models/                  # trained checkpoints
├── results/                 # metrics, charts, screenshots, per-seed JSON
├── logs/                    # console output from the runs used in the report
└── documentation/
    └── Technical_Report.docx
```

## Hyperparameters

Defaults are in `DQNConfig` in `src/agent.py`: hidden layers 2 × 128, γ = 0.99, Adam learning rate
1e-3, batch size 64, replay capacity 50,000, learning starts at 1,000 transitions, target network
synced every 500 gradient steps, ε linearly decayed from 1.0 to 0.05 over 10,000 steps,
gradient-norm clip 10.

## Known limitations

- The final checkpoint is saved, not the best one, so the reported numbers reflect where training ended.
- Seed 1 did not reach the 500-step limit under greedy evaluation.
- Only vanilla DQN is implemented. Double DQN and prioritised replay are listed as future work.
- Only three seeds were run.

## References

See Section 9 of the technical report. The main references are Mnih et al. (2015), Towers et al. (2024),
and Sutton and Barto (2018).
