"""Part 2: solve the shuttle MDP by enumeration (T = 500), value iteration and policy
iteration, and draw the required plots.

    python solve_shuttle.py --out results/shuttle
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mdp.shuttle import (ShuttleMDP, enumerate_finite, is_threshold_policy, policy_iteration,
                         threshold_of, value_iteration)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/shuttle")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = ShuttleMDP()
    Ve, pie = enumerate_finite(m, 500)
    Vv, piv, kv, hist = value_iteration(m)
    Vp, pip, kp, trace = policy_iteration(m)
    s = m.states
    res = {"enum_threshold_t0": threshold_of(pie[0]), "vi_threshold": threshold_of(piv),
           "pi_threshold": threshold_of(pip), "vi_iterations": kv, "pi_iterations": kp,
           "pi_trace": trace, "is_threshold_policy": is_threshold_policy(pip),
           "V_at": {str(x): float(Vp[x]) for x in [0, 5, 10, 13, 15, 20, 30, 50, 100, 150, 200]},
           "max_abs_enum_vs_vi": float(np.abs(Ve[0] - Vv).max()),
           "max_abs_vi_vs_pi": float(np.abs(Vv - Vp).max()),
           "policies_identical": bool(np.array_equal(pie[0], piv) and np.array_equal(piv, pip)),
           "end_of_horizon_thresholds": {str(t): threshold_of(pie[t]) for t in [0, 490, 495, 496, 497, 498, 499]}}
    with open(os.path.join(a.out, "solution.json"), "w") as f:
        json.dump(res, f, indent=1)
    np.savez(os.path.join(a.out, "solution.npz"), Ve=Ve, pie=pie, Vv=Vv, piv=piv, Vp=Vp, pip=pip)

    thr = res["pi_threshold"]
    for V, name, fn, ttl in [(Ve[0], "Enumeration, T = 500", "a_enum_value.png", "(a) optimal value at t = 0"),
                             (Vv, "Value iteration, T = infinity", "b_vi_value.png", "(b) optimal value function")]:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        ax.plot(s, V, color="#1d3557", lw=2)
        ax.axvline(thr, color="#c0392b", ls="--", lw=1, label=f"dispatch threshold s* = {thr}")
        ax.set_xlabel("customers waiting s"); ax.set_ylabel("expected discounted cost V(s)")
        ax.set_title(f"{name}: {ttl}"); ax.grid(alpha=0.3); ax.legend()
        ins = ax.inset_axes([0.08, 0.45, 0.38, 0.45])
        ins.plot(s[:41], V[:41], color="#1d3557"); ins.axvline(thr, color="#c0392b", ls="--", lw=1)
        ins.set_title("zoom s = 0..40", fontsize=8); ins.tick_params(labelsize=7); ins.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(a.out, fn), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.step(s, pip, where="mid", color="#1d3557", lw=2)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["wait (0)", "dispatch (1)"])
    ax.axvline(thr, color="#c0392b", ls="--", lw=1, label=f"s* = {thr}")
    ax.set_xlabel("customers waiting s"); ax.set_title(f"(c) Policy iteration: optimal policy (converged in {kp} iterations)")
    ax.grid(alpha=0.3); ax.legend(loc="center right")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "c_pi_policy.png"), dpi=150); plt.close(fig)

    # non-standard: Q-gap and the time-dependent finite-horizon policy
    _, Q = m.greedy(Vp)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].plot(s[:61], (Q[:, 1] - Q[:, 0])[:61], color="#2a9d8f", lw=2)
    ax[0].axhline(0, color="black", lw=1); ax[0].axvline(thr, color="#c0392b", ls="--", lw=1)
    ax[0].set_xlabel("customers waiting s"); ax[0].set_ylabel("Q(s, dispatch) - Q(s, wait)")
    ax[0].set_title("Advantage of dispatching (negative = dispatch is better)"); ax[0].grid(alpha=0.3)
    im = ax[1].imshow(pie[470:, :41].T, aspect="auto", origin="lower", cmap="Greys",
                      extent=[470, 500, -0.5, 40.5])
    ax[1].set_xlabel("decision epoch t (of T = 500)"); ax[1].set_ylabel("customers waiting s")
    ax[1].set_title("Enumeration: optimal action over time (black = dispatch)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "nonstd_qgap_time_policy.png"), dpi=150); plt.close(fig)
    print(json.dumps({k: v for k, v in res.items() if k != "pi_trace"}, indent=1))


if __name__ == "__main__":
    main()
