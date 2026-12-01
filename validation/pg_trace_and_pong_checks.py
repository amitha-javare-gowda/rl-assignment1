"""PG4 + PG5: first-10-steps traces and Pong pipeline checks.

PG4 (CartPole). For one fixed-seed episode at the start and at the end of a
value-baseline run, print for the first 10 steps: state, P(left), action, reward,
discounted return-to-go G_t, V(s_t) and the advantage G_t - V(s_t). Expected:
  * G_t follows the closed form (1 - gamma^(T - t)) / (1 - gamma) for a T-step episode
    (reward is +1 every step), so G_0 ~ 20 for long episodes and drops near the end;
  * untrained: P(left) ~ 0.5, V ~ 0, advantage ~ G; trained: V ~ G, advantages near 0,
    and the policy pushes toward the side the pole is falling.
PG5 (Pong).
  (a) Preprocessing: output 80x80, values {0, 1}, background erased; the two paddles
      and the ball are the only non-zero pixels (count them on a real frame).
  (b) Frame difference: first input of every episode is all zeros; later inputs are in
      {-1, 0, 1} and non-zero exactly where something moved.
  (c) Return reset at each point: for the reward sequence of a real episode, G_t computed
      with the reset never crosses a point boundary (G just before a scored point equals
      that point's reward times gamma^k only within the rally).
  (d) Random-policy baseline over 20 episodes (uniform RIGHT/LEFT): the score a trained
      agent must beat (Pong scores range -21 to +21).
  (e) Action mapping: policy output 1 -> env action 2 (RIGHT), 0 -> 3 (LEFT); the action
      meanings come from the env, not from memory.

Run: python -m validation.pg_trace_and_pong_checks
"""
import json
import os

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from pg.core import CategoricalPolicy, ValueNet, discounted_returns
from pg.pong import ACTIONS, FrameDiff, make_env, preprocess

OUT = "results/validation"


def trace(run, snap, seed=4242):
    s = torch.load(os.path.join(run, snap), weights_only=False)
    pol = CategoricalPolicy(4, 2); pol.load_state_dict(s["pol"])
    val = ValueNet(4, 128); val.load_state_dict(s["val"])
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    g = torch.Generator().manual_seed(seed)
    S, A, R, P = [], [], [], []
    done = False
    while not done:
        x = torch.as_tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            pr = pol.dist(x).probs
        a = int(torch.multinomial(pr, 1, generator=g))
        obs, r, term, trunc, _ = env.step(a)
        S.append(x); A.append(a); R.append(r); P.append(float(pr[0]))
        done = term or trunc
    G = discounted_returns(np.array(R, np.float32), 0.95)
    with torch.no_grad():
        V = val(torch.stack(S)).numpy()
    T = len(R)
    closed = (1 - 0.95 ** (T - np.arange(T))) / 0.05
    rows = [{"t": t, "theta": round(float(S[t][2]), 4), "theta_dot": round(float(S[t][3]), 3),
             "P_left": round(P[t], 3), "action": "L" if A[t] == 0 else "R", "reward": R[t],
             "G_t": round(float(G[t]), 3), "V": round(float(V[t]), 3), "adv": round(float(G[t] - V[t]), 3)}
            for t in range(min(10, T))]
    return {"episode": s["episode"], "length": T, "rows": rows,
            "max_abs_G_minus_closed_form": float(np.abs(G - closed).max())}


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {"PG4": {"start": trace("results/cartpole/value_seed0", "snap_ep1.pt"),
                   "end": trace("results/cartpole/value_seed0", "final.pt")}}
    env = make_env()
    meanings = env.unwrapped.get_action_meanings()
    res["PG5_e_action_meanings"] = {str(i): m for i, m in enumerate(meanings)}
    res["PG5_e_mapping"] = {"policy_1": meanings[ACTIONS[0]], "policy_0": meanings[ACTIONS[1]]}
    obs, _ = env.reset(seed=1)
    for _ in range(60):
        obs, *_ = env.step(0)
    f = preprocess(obs.copy())
    res["PG5_a"] = {"shape": list(f.shape), "values": sorted(np.unique(f).tolist()),
                    "nonzero_pixels": int(f.sum()), "share_nonzero": float(f.mean())}
    fd = FrameDiff()
    x0 = fd.reset(obs)
    obs2, *_ = env.step(2)
    x1 = fd.step(obs2)
    res["PG5_b"] = {"first_input_all_zero": bool(not x0.any()), "values_later": sorted(np.unique(x1).tolist()),
                    "nonzero_in_diff": int(np.abs(x1).sum())}
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
    ax[0].imshow(obs); ax[0].set_title("raw frame 210x160")
    ax[1].imshow(f, cmap="gray"); ax[1].set_title("preprocessed 80x80")
    ax[2].imshow(preprocess(obs2.copy()), cmap="gray"); ax[2].set_title("next frame")
    ax[3].imshow(x1.reshape(80, 80), cmap="bwr", vmin=-1, vmax=1); ax[3].set_title("policy input: difference")
    for q in ax:
        q.axis("off")
    fig.tight_layout(); fig.savefig(f"{OUT}/pong_preprocess.png", dpi=130); plt.close(fig)
    # (c) + (d) random policy
    rng = np.random.default_rng(0)
    scores, lens, checks = [], [], []
    for k in range(20):
        env.reset(seed=1000 + k)
        R, done = [], False
        while not done:
            _, r, term, trunc, _ = env.step(ACTIONS[int(rng.random() < 0.5)])
            R.append(r); done = term or trunc
        R = np.array(R, np.float32)
        G = discounted_returns(R, 0.99, reset_at_nonzero=True)
        pts = np.flatnonzero(R)
        # right after a point (t = pts + 1) the return must not see the previous point
        start = np.concatenate([[0], pts[:-1] + 1])
        ok = all(abs(G[s0] - R[e] * 0.99 ** (e - s0)) < 1e-4 for s0, e in zip(start, pts))
        checks.append(ok); scores.append(float(R.sum())); lens.append(len(R))
    res["PG5_c_return_reset_exact_in_all_rallies"] = bool(all(checks))
    res["PG5_d_random"] = {"mean": float(np.mean(scores)), "std": float(np.std(scores)),
                           "min": float(np.min(scores)), "max": float(np.max(scores)),
                           "mean_length": float(np.mean(lens))}
    with open(f"{OUT}/pg_trace_pong_checks.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "PG4"}, indent=1))
    for k in ["start", "end"]:
        t = res["PG4"][k]
        print(k, "episode", t["episode"], "length", t["length"], "G closed-form err", t["max_abs_G_minus_closed_form"])
        for r in t["rows"]:
            print(r)


if __name__ == "__main__":
    main()
