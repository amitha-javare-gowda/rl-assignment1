"""Policy-gradient figures (CartPole and, when its logs exist, Pong).

    python plots_pg.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = "results"
F = f"{R}/figures"
NAMES = {"none": "no baseline (Part 1)", "value": "value baseline (Part 2)", "mean": "constant baseline"}


def J(p):
    with open(p) as f:
        return json.load(f)


def ma(x, w=100):
    x = np.asarray(x, float)
    c = np.cumsum(np.insert(x, 0, 0))
    return np.array([(c[i + 1] - c[max(0, i + 1 - w)]) / (i + 1 - max(0, i + 1 - w)) for i in range(len(x))])


def reward_curve(r, title, path, ymax=None, ref=None):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.arange(1, len(r) + 1), r, lw=0.5, alpha=0.45, color="#7f8c8d", label="episode reward")
    ax.plot(np.arange(1, len(r) + 1), ma(r), lw=2.2, color="#c0392b", label="moving average (last 100 episodes)")
    if ref is not None:
        ax.axhline(ref[0], color="black", ls=":", lw=1, label=ref[1])
    ax.set_xlabel("training episode"); ax.set_ylabel("episode reward"); ax.set_title(title)
    ax.grid(alpha=0.3); ax.legend(loc="best", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def cartpole():
    summ = {}
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
    for j, b in enumerate(["none", "value", "mean"]):
        runs = sorted(glob.glob(f"{R}/cartpole/{b}_seed*/log.json"))
        rows = []
        for p in runs:
            lg = J(p); r = lg["reward"]; d = os.path.dirname(p)
            m = ma(r)
            hit = np.flatnonzero(m[99:] >= 475)
            eb = J(f"{d}/eval_best/eval_sampled.json") if os.path.exists(f"{d}/eval_best/eval_sampled.json") else None
            ef = J(f"{d}/eval_final/eval_sampled.json") if os.path.exists(f"{d}/eval_final/eval_sampled.json") else None
            rows.append({"seed": int(d[-1]), "best_ma100": float(m[99:].max()), "final_ma100": float(m[-1]),
                         "first_ep_ma100_475": int(hit[0]) + 100 if len(hit) else None,
                         "eval_best_mean": eb["mean"] if eb else None, "eval_best_std": eb["std"] if eb else None,
                         "eval_final_mean": ef["mean"] if ef else None, "eval_final_std": ef["std"] if ef else None,
                         "best_episode": None})
            ax[j].plot(np.arange(1, len(r) + 1), m, lw=1.2, label=f"seed {d[-1]}")
            if d.endswith("seed0"):
                reward_curve(r, f"CartPole-v1, {NAMES[b]}, seed 0", f"{F}/cartpole_{b}_seed0.png",
                             ref=(500, "maximum (500)"))
        summ[b] = rows
        ax[j].set_title(NAMES[b]); ax[j].set_xlabel("training episode"); ax[j].grid(alpha=0.3)
        ax[j].legend(fontsize=7)
    ax[0].set_ylabel("100-episode moving average")
    fig.suptitle("CartPole-v1: every seed, 100-episode moving average")
    fig.tight_layout(); fig.savefig(f"{F}/cartpole_all_seeds.png", dpi=150); plt.close(fig)
    # variance of the update signal during training: std of advantages vs returns (value runs)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for b, col in [("none", "#e76f51"), ("value", "#2a9d8f")]:
        lg = J(f"{R}/cartpole/{b}_seed0/log.json")
        ax.plot(ma(lg["adv_std"], 50), color=col, label=f"{NAMES[b]}: std of weights G_t - b")
    ax.set_xlabel("training episode"); ax.set_ylabel("std of per-step weights (50-ep mean)")
    ax.set_title("Spread of the REINFORCE weights within an episode, seed 0"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{F}/cartpole_weight_spread.png", dpi=150); plt.close(fig)
    with open(f"{R}/cartpole/summary.json", "w") as f:
        json.dump(summ, f, indent=1)


def pong():
    out = {}
    for b in ["none", "value", "none_lr0.01"]:
        p = f"{R}/pong/{b}/log.json"
        if not os.path.exists(p):
            continue
        lg = J(p)
        r = lg["reward"]
        name = {"none": "no baseline (Part 1)", "value": "value baseline (Part 2)",
                "none_lr0.01": "no baseline, Adam lr 0.01"}[b]
        reward_curve(r, f"Pong-v5, {name}", f"{F}/pong_{b}.png", ref=(0, "even game (0)"))
        m = ma(r)
        out[b] = {"episodes": len(r), "best_ma100": float(m[99:].max()) if len(r) >= 100 else None,
                  "final_ma100": float(m[-1]), "hours": lg["seconds"][-1] / 3600,
                  "first_ep_ma100_above_minus10": (int(np.argmax(m >= -10)) + 1) if (m >= -10).any() else None,
                  "first_ep_ma100_above_0": (int(np.argmax(m >= 0)) + 1) if (m >= 0).any() else None}
    if {"none", "value"} <= set(out):
        fig, ax = plt.subplots(1, 2, figsize=(13, 4))
        for b, col in [("none", "#e76f51"), ("value", "#2a9d8f"), ("none_lr0.01", "#6d597a")]:
            if b not in out:
                continue
            lg = J(f"{R}/pong/{b}/log.json")
            ax[0].plot(ma(lg["reward"]), color=col, label=b)
        lv = J(f"{R}/pong/value/log.json")
        ax[1].plot(np.array(lv["update"]), ma(lv["ret_std"], 20), color="#e76f51", label="std of G_t (no baseline would use these)")
        ax[1].plot(np.array(lv["update"]), ma(lv["adv_std"], 20), color="#2a9d8f", label="std of G_t - V(s_t) (used)")
        ax[0].set_xlabel("training episode"); ax[0].set_ylabel("100-episode moving average")
        ax[0].set_title("Pong-v5: learning speed"); ax[0].grid(alpha=0.3); ax[0].legend()
        ax[1].set_xlabel("update (10 episodes each)"); ax[1].set_ylabel("std over the batch (20-update mean)")
        ax[1].set_title("Value-baseline run: weights with and without V, same batches"); ax[1].grid(alpha=0.3)
        ax[1].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(f"{F}/pong_compare.png", dpi=150); plt.close(fig)
    if out:
        with open(f"{R}/pong/summary.json", "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    os.makedirs(F, exist_ok=True)
    cartpole()
    pong()
    print("figures in", F)
