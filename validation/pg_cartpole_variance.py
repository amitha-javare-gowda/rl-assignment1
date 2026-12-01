"""PG2: On real CartPole policies, does the value baseline reduce gradient variance
while pointing the gradient the same way?

For policy snapshots taken during a value-baseline run (episodes 1, 250, 500, 1000),
we freeze the policy and the value network, sample 300 episodes, and compute the
per-episode policy gradient three ways on the SAME episodes:
    none      weights G_t
    constant  weights G_t - c, c = leave-one-out mean return-to-go of the other episodes
    value     weights G_t - V(s_t), V = the snapshot's own value network
Predictions: (2) total variance (trace of the covariance) is lowest for the
value baseline, highest with no baseline; (3) the reduction grows as V improves
(it is near 0 at episode 1, when V is untrained).
A direction check (split-half cosine of the mean gradient) is also saved, but it
is not a usable test here: once the policy balances well the true gradient is
close to zero, so 150-episode means are dominated by noise for every estimator.

Run: python -m validation.pg_cartpole_variance --run results/cartpole/value_seed0
"""
import argparse
import json
import os

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from pg.core import CategoricalPolicy, ValueNet, discounted_returns
from train_cartpole_pg import run_episode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="results/cartpole/value_seed0")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--out", default="results/validation")
    a = p.parse_args()
    torch.set_num_threads(1)
    env = gym.make("CartPole-v1")
    res = {}
    for ep in [1, 250, 500, 1000]:
        path = os.path.join(a.run, f"snap_ep{ep}.pt")
        if not os.path.exists(path):
            continue
        s = torch.load(path, weights_only=False)
        pol = CategoricalPolicy(4, 2); pol.load_state_dict(s["pol"])
        val = ValueNet(4, 128); val.load_state_dict(s["val"])
        gen = torch.Generator().manual_seed(123)
        eps = [run_episode(env, pol, 500_000_000 + k, gen) for k in range(a.episodes)]
        Gs = [torch.as_tensor(discounted_returns(R, 0.95)) for _, _, R, _ in eps]
        allG = torch.cat(Gs); tot, cnt = allG.sum(), len(allG)
        grads = {"none": [], "constant": [], "value": []}
        for (S, A, R, _), G in zip(eps, Gs):
            c = (tot - G.sum()) / (cnt - len(G))  # leave-one-out constant
            with torch.no_grad():
                V = val(S)
            for name, b in [("none", 0.0), ("constant", c), ("value", V)]:
                pol.zero_grad()
                (-(pol.dist(S).log_prob(A) * (G - b)).mean()).backward()
                grads[name].append(torch.cat([q.grad.flatten() for q in pol.parameters()]).clone())
        r = {"mean_length": float(np.mean([len(e[2]) for e in eps]))}
        mean_none = torch.stack(grads["none"]).mean(0)
        for name, gl in grads.items():
            g = torch.stack(gl)
            m, tv = g.mean(0), float(g.var(0).sum())
            r[name] = {"total_variance": tv,
                       
                       "snr": float(m.norm() / np.sqrt(tv / len(gl)))}
        for name in ["constant", "value"]:
            r[name]["variance_ratio_vs_none"] = r[name]["total_variance"] / r["none"]["total_variance"]
        # reproducibility: cosine between the mean gradients of two disjoint halves of the episodes
        for name, gl in grads.items():
            g = torch.stack(gl)
            r[name]["cos_half_split"] = float(torch.nn.functional.cosine_similarity(
                g[::2].mean(0), g[1::2].mean(0), 0))
        mv = torch.stack(grads["value"]).mean(0); mc = torch.stack(grads["constant"]).mean(0)
        r["cos_value_vs_constant_mean"] = float(torch.nn.functional.cosine_similarity(mv, mc, 0))
        res[str(ep)] = r
        print(ep, {k: (v if not isinstance(v, dict) else {kk: round(vv, 3) for kk, vv in v.items()})
                   for k, v in r.items()}, flush=True)
    with open(os.path.join(a.out, "pg_cartpole_variance.json"), "w") as f:
        json.dump(res, f, indent=1)
    eps_ = [int(k) for k in res]
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, col in [("none", "#e76f51"), ("constant", "#e9c46a"), ("value", "#2a9d8f")]:
        ax.semilogy(eps_, [res[str(e)][name]["total_variance"] for e in eps_], "o-", color=col,
                    label={"none": "no baseline", "constant": "constant baseline",
                           "value": "value baseline V(s)"}[name])
    ax.set_xlabel("training episode of the policy snapshot")
    ax.set_ylabel("total variance of the per-episode gradient (log)")
    ax.set_title("Gradient variance on the same 300 episodes, CartPole")
    ax.grid(alpha=0.3, which="both"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "pg_cartpole_variance.png"), dpi=150)


if __name__ == "__main__":
    main()
