# Assignment 1: Value/Policy Iteration and Policy Gradient

Shuttle-dispatch MDP solved by enumeration, value iteration and policy iteration; REINFORCE
(PyTorch) on CartPole-v1 and Pong-v5, without (Part 1) and with (Part 2) a learned value baseline.

## Layout

```
mdp/shuttle.py          MDP model + enumeration, value iteration, policy iteration
solve_shuttle.py        Section 2 solution and plots (results/shuttle/)
pg/core.py              policies, value baseline, discounted returns
pg/pong.py              handout preprocessing, frame difference, env factory
train_cartpole_pg.py    REINFORCE on CartPole (--baseline none|value|mean)
train_pong_pg.py        REINFORCE on Pong, parallel on-policy episode collection, resume
evaluate_pg.py          500-episode rollouts + histogram
plots_pg.py             training-curve figures (results/figures/)
make_report.py          builds report.pdf from results/
validation/             validation experiments (table below)
scripts/                setup and run scripts
```

## Setup

```bash
bash scripts/setup_env.sh        # creates .venv; installs the GTX 1080-compatible torch on deepdish
source .venv/bin/activate
```

## Run

```bash
python solve_shuttle.py                    # Section 2 (seconds)
bash scripts/run_cartpole.sh               # CartPole: 3 variants x 5 seeds + rollouts (~15 min on 2 cores)

# Pong on deepdish, one GPU card per run, inside tmux; rerun the same command to resume
CUDA_VISIBLE_DEVICES=0 bash scripts/run_pong.sh none        # Part 1
CUDA_VISIBLE_DEVICES=1 bash scripts/run_pong.sh value       # Part 2
LR=0.01 EPISODES=3000 CUDA_VISIBLE_DEVICES=2 bash scripts/run_pong.sh none   # learning-rate check

bash scripts/run_validation.sh             # all validation experiments
python plots_pg.py && python make_report.py
```

## Validation experiments

| Command | What it tests | How |
|---|---|---|
| `python -m validation.shuttle_checks` | Shuttle solution correct | Solver agreement, brute force over threshold policies, Monte Carlo, exact identity V(s) - V(s-K) = cf, limiting cases, comparative statics, VI contraction, state-cap sensitivity, first 10 steps |
| `python -m validation.pg_exact_gradient` | REINFORCE estimates the true gradient | Problem with closed-form J: unbiased with/without baselines, variance reduction, biased controls detected |
| `python -m validation.pg_cartpole_variance` | Baseline reduces variance on CartPole | Per-episode gradients on identical episodes, with/without baseline |
| `python -m validation.pg_collapse` | Why no-baseline REINFORCE collapses | Three hypotheses tested (Adam vs SGD, mean vs sum, baselines) |
| `python -m validation.pg_trace_and_pong_checks` | First 10 steps; Pong pipeline | Traces of state/action/return/value; preprocessing, frame difference, return reset, action mapping, random baseline |

Outputs: JSON + PNG in `results/validation/`.
