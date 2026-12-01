"""REINFORCE on CartPole-v1 (gamma = 0.95, Adam lr = 0.01), one update per episode.

    python train_cartpole_pg.py --baseline none  --seed 0 --out results/cartpole/none_seed0
    python train_cartpole_pg.py --baseline value --seed 0 --out results/cartpole/value_seed0
    python train_cartpole_pg.py --baseline mean  --seed 0 --out results/cartpole/mean_seed0

Baselines (Part 2):
  none   b = 0 (Part 1)
  value  b(s_t) = V_phi(s_t), a 4-128-1 network fitted to G_t by MSE (Adam, lr 0.01),
         updated on the same episode right after the advantage is computed
  mean   constant baseline: exponential moving average of all past returns-to-go
         (used only as a comparison in validation)
The episode's advantages are computed with the baseline from BEFORE the value
update, so the baseline never sees the returns it is subtracted from.
"""
import argparse
import json
import os

import gymnasium as gym
import numpy as np
import torch

from pg.core import CategoricalPolicy, ValueNet, discounted_returns, set_seed


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", choices=["none", "value", "mean"], default="none")
    p.add_argument("--episodes", type=int, default=1500)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--value-lr", type=float, default=0.01)
    p.add_argument("--reduce", choices=["mean", "sum"], default="mean",
                   help="average or sum -log pi * adv over the steps of an episode")
    p.add_argument("--optimizer", choices=["adam", "sgd"], default="adam",
                   help="sgd only for the collapse-mechanism validation experiment")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--batch-episodes", type=int, default=1,
                   help="episodes averaged per policy update (1 = update after every episode)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--snapshot-every", type=int, default=250, help="save policy (+value) for validation")
    p.add_argument("--out", required=True)
    p.add_argument("--quiet", action="store_true")
    return p


def run_episode(env, pol, seed, gen):
    obs, _ = env.reset(seed=seed)
    S, A, R = [], [], []
    done = False
    while not done:
        x = torch.as_tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            a = int(torch.multinomial(pol.dist(x).probs, 1, generator=gen))
        obs, r, term, trunc, _ = env.step(a)
        S.append(x); A.append(a); R.append(r)
        done = term or trunc
    return torch.stack(S), torch.as_tensor(A), np.array(R, np.float32), bool(trunc and not term)


def train(a):
    set_seed(a.seed)
    torch.set_num_threads(1)
    os.makedirs(a.out, exist_ok=True)
    env = gym.make("CartPole-v1")
    pol = CategoricalPolicy(4, 2, a.hidden)
    opt = torch.optim.Adam(pol.parameters(), lr=a.lr) if a.optimizer == "adam" else \
        torch.optim.SGD(pol.parameters(), lr=a.lr)
    val = ValueNet(4, a.hidden) if a.baseline == "value" else None
    vopt = torch.optim.Adam(val.parameters(), lr=a.value_lr) if val else None
    ema, gen, best = 0.0, torch.Generator().manual_seed(a.seed), -1.0
    log = {k: [] for k in ["reward", "length", "truncated", "adv_std", "ret_std", "value_mse",
                           "grad_norm", "p_left_s0"]}
    for ep in range(a.episodes):
        S, A, R, tr = run_episode(env, pol, a.seed * 1_000_000 + ep, gen)
        G = torch.as_tensor(discounted_returns(R, a.gamma))
        if a.baseline == "value":
            with torch.no_grad():
                b = val(S)
        elif a.baseline == "mean":
            b = torch.full_like(G, ema)
        else:
            b = torch.zeros_like(G)
        adv = G - b
        logp = pol.dist(S).log_prob(A)
        loss = (-(logp * adv).mean() if a.reduce == "mean" else -(logp * adv).sum()) / a.batch_episodes
        if ep % a.batch_episodes == 0:
            opt.zero_grad()
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(pol.parameters(), 1e9))  # measure only
        if (ep + 1) % a.batch_episodes == 0:
            opt.step()
        vm = None
        if a.baseline == "value":
            vl = ((val(S) - G) ** 2).mean()
            vopt.zero_grad(); vl.backward(); vopt.step(); vm = vl.item()
        elif a.baseline == "mean":
            ema = 0.95 * ema + 0.05 * float(G.mean()) if ep else float(G.mean())
        with torch.no_grad():
            p0 = float(pol.dist(torch.zeros(4)).probs[0])
        log["reward"].append(float(R.sum())); log["length"].append(len(R)); log["truncated"].append(tr)
        log["adv_std"].append(float(adv.std())); log["ret_std"].append(float(G.std()))
        log["value_mse"].append(vm); log["grad_norm"].append(gn); log["p_left_s0"].append(p0)
        if (ep + 1) % a.snapshot_every == 0 or ep == 0:
            snap = {"pol": pol.state_dict(), "episode": ep + 1}
            if val:
                snap["val"] = val.state_dict()
            torch.save(snap, os.path.join(a.out, f"snap_ep{ep + 1}.pt"))
        ma = float(np.mean(log["reward"][-100:]))
        if ep >= 99 and ma > best:  # best 100-episode training average (ties -> earlier)
            best = ma
            snap = {"pol": pol.state_dict(), "episode": ep + 1, "ma100": ma}
            if val:
                snap["val"] = val.state_dict()
            torch.save(snap, os.path.join(a.out, "best.pt"))
        if not a.quiet and (ep + 1) % 100 == 0:
            print(f"ep {ep+1:5d}  ma100 {np.mean(log['reward'][-100:]):6.1f}", flush=True)
    final = {"pol": pol.state_dict(), "episode": a.episodes}
    if val:
        final["val"] = val.state_dict()
    torch.save(final, os.path.join(a.out, "final.pt"))
    with open(os.path.join(a.out, "log.json"), "w") as f:
        json.dump(log, f)
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(vars(a), f, indent=1)
    return log


if __name__ == "__main__":
    train(build_parser().parse_args())
