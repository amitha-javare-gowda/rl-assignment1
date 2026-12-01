"""PG3: Why does REINFORCE without a baseline collapse on CartPole, and does the
baseline fix the cause?

Observation (Part 1): with Adam lr 0.01 and no baseline, all 5 seeds end at ~9
steps per episode (the pole falls immediately), most after first reaching high
scores. At ~9 steps the policy always pushes the same way: P(left | s=0) goes to
0 or 1 and stays there.
Hypotheses, each tested by changing one thing (3-5 seeds, 1,500 episodes):
  H1 Adam's normalised steps keep pushing a nearly deterministic policy
     -> plain SGD (lr 0.1) should not collapse.
  H2 Averaging over the steps of an episode weights a 9-step failure like a
     500-step success (a bias) -> summing over steps should collapse less.
  H3 With only positive returns, every sampled action is reinforced; once the
     policy is nearly deterministic it stops exploring and the gradient vanishes
     (an absorbing state). A baseline gives below-average episodes negative weight
     -> value or constant baseline should never collapse.
Collapse = final 100-episode average below 20.

Run: python -m validation.pg_collapse   (reuses results/cartpole/* for the Adam runs)
"""
import json
import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "results/validation"
D = "results/validation/collapse"
CONFIGS = {
    "Adam, mean over steps, no baseline (Part 1)": ("results/cartpole/none_seed{s}", None, range(5)),
    "SGD lr 0.1, no baseline (H1)": (D + "/sgd_seed{s}", "--baseline none --optimizer sgd --lr 0.1", range(3)),
    "Adam, sum over steps, no baseline (H2)": (D + "/sum_seed{s}", "--baseline none --reduce sum", range(5)),
    "Adam, constant baseline (H3)": ("results/cartpole/mean_seed{s}", None, range(5)),
    "Adam, value baseline (H3, Part 2)": ("results/cartpole/value_seed{s}", None, range(5)),
}


def main():
    os.makedirs(D, exist_ok=True)
    res = {}
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    cols = ["#e76f51", "#f4a261", "#e9c46a", "#8ab17d", "#2a9d8f"]
    for (name, (pat, args, seeds)), col in zip(CONFIGS.items(), cols):
        finals, bests, collapsed = [], [], []
        for s in seeds:
            d = pat.format(s=s)
            if not os.path.exists(os.path.join(d, "log.json")):
                subprocess.run(f"python3 train_cartpole_pg.py {args} --seed {s} --episodes 1500 --quiet "
                               f"--out {d}", shell=True, check=True)
            with open(os.path.join(d, "log.json")) as f:
                lg = json.load(f)
            r = np.array(lg["reward"])
            m = np.convolve(r, np.ones(100) / 100, "valid")
            finals.append(float(m[-1])); bests.append(float(m.max())); collapsed.append(bool(m[-1] < 20))
            p = np.array(lg["p_left_s0"])
            det = np.minimum(p, 1 - p)  # 0 = deterministic at s = 0
            ax[1].semilogy(np.convolve(det, np.ones(20) / 20, "valid") + 1e-6, color=col, lw=0.9,
                           label=name if s == seeds[0] else None)
            ax[0].plot(np.arange(100, len(r) + 1), m, color=col, lw=0.9, label=name if s == seeds[0] else None)
        res[name] = {"seeds": len(seeds), "collapsed": int(sum(collapsed)), "final_ma100": finals,
                     "best_ma100": bests}
        print(name, res[name], flush=True)
    ax[0].set_xlabel("training episode"); ax[0].set_ylabel("100-episode average reward")
    ax[0].set_title("Learning curves (each line one seed)"); ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=7, loc="upper left")
    ax[1].set_xlabel("training episode"); ax[1].set_ylabel("min(P(left|s=0), P(right|s=0)), log")
    ax[1].set_title("How close the policy is to deterministic at the upright state"); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/pg_collapse.png", dpi=150)
    with open(f"{OUT}/pg_collapse.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
