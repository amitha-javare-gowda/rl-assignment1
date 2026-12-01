"""Roll out a trained policy for N episodes, save rewards, histogram, mean and std.

    python evaluate_pg.py --game pong --ckpt results/pong/none/best.pt --episodes 500 --workers 10
    python evaluate_pg.py --game cartpole --ckpt results/cartpole/none_seed0/final.pt --episodes 500

Rollouts sample actions from the trained (stochastic) policy, which is the policy
REINFORCE optimises. Greedy (argmax) rollouts are reported as well with --greedy.
Evaluation seeds never overlap the training seeds.
"""
import argparse
import json
import multiprocessing as mp
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def hist(rets, title, path, bins):
    rets = np.asarray(rets, float)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    if np.ptp(rets) == 0:
        ax.bar([rets[0]], [len(rets)], width=max(1.0, abs(rets[0]) * 0.02), color="#3b6ea5",
               edgecolor="black")
    else:
        ax.hist(rets, bins=bins, color="#3b6ea5", edgecolor="black")
    ax.axvline(rets.mean(), color="#c0392b", ls="--", lw=2,
               label=f"mean = {rets.mean():.2f}, std = {rets.std():.2f}")
    ax.set_xlabel("Episode reward"); ax.set_ylabel("Number of episodes"); ax.set_title(title)
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def eval_cartpole(ckpt, n, seed, greedy):
    import gymnasium as gym
    from pg.core import CategoricalPolicy
    pol = CategoricalPolicy(4, 2)
    pol.load_state_dict(torch.load(ckpt, weights_only=False)["pol"])
    env = gym.make("CartPole-v1")
    g = torch.Generator().manual_seed(seed)
    rets = []
    for k in range(n):
        obs, _ = env.reset(seed=seed + k)
        done, R = False, 0.0
        while not done:
            with torch.no_grad():
                d = pol.dist(torch.as_tensor(obs, dtype=torch.float32))
                a = int(d.probs.argmax()) if greedy else int(torch.multinomial(d.probs, 1, generator=g))
            obs, r, term, trunc, _ = env.step(a)
            R += r
            done = term or trunc
        rets.append(R)
    return rets


def eval_pong(ckpt, n, seed, greedy, workers):
    from pg.core import BernoulliFramePolicy
    from train_pong_pg import _play, _worker_init, np_weights
    pol = BernoulliFramePolicy()
    pol.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["pol"])
    w = np_weights(pol)
    with mp.get_context("spawn").Pool(workers, initializer=_worker_init) as pool:
        out = pool.map(_play, [(w, seed + k, greedy) for k in range(n)], chunksize=1)
    return [float(o[2].sum()) for o in out]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--game", choices=["cartpole", "pong"], required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--seed", type=int, default=900_000_000)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    out = a.out or os.path.dirname(a.ckpt)
    os.makedirs(out, exist_ok=True)
    if a.game == "cartpole":
        rets = eval_cartpole(a.ckpt, a.episodes, a.seed, a.greedy)
        bins = 30
    else:
        rets = eval_pong(a.ckpt, a.episodes, a.seed, a.greedy, a.workers)
        bins = np.arange(-21.5, 22.5, 1)
    tag = "greedy" if a.greedy else "sampled"
    name = {"cartpole": "CartPole-v1", "pong": "Pong-v5"}[a.game]
    r = np.asarray(rets)
    stats = {"episodes": a.episodes, "policy": tag, "mean": float(r.mean()), "std": float(r.std()),
             "min": float(r.min()), "max": float(r.max()), "median": float(np.median(r)),
             "frac_win" if a.game == "pong" else "frac_500":
                 float(np.mean(r > 0)) if a.game == "pong" else float(np.mean(r >= 500)),
             "returns": r.tolist()}
    with open(os.path.join(out, f"eval_{tag}.json"), "w") as f:
        json.dump(stats, f)
    hist(r, f"{name}: {a.episodes} evaluation episodes ({tag} actions)",
         os.path.join(out, f"eval_hist_{tag}.png"), bins)
    print(f"mean {r.mean():.2f}  std {r.std():.2f}  min {r.min()}  max {r.max()}")
