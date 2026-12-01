"""Validation of the shuttle MDP solution (each check states its prediction first).

S1 Agreement. Value iteration from V = 0 run for n sweeps IS backward induction
   with horizon n, so VI and enumeration must agree, and both must match policy
   iteration to within the VI tolerance. Enumeration at T = 500 differs from the
   infinite-horizon value by at most gamma^500 * max_cost / (1 - gamma).
S2 Brute force over threshold policies. Evaluate every "dispatch iff s >= k"
   policy exactly (k = 0..201). The best one must be PI's policy, and no
   threshold policy may beat V*.
S3 Monte Carlo. Simulating the optimal policy (5,000 trajectories of 400
   periods) must reproduce V*(s0) within the 95% confidence interval.
S4 Exact identity. For s >= s* with s - K < s*, dispatching from s leaves s - K
   customers who will wait, so V*(s) - V*(s - K) = cf exactly.
S5 Limiting cases with known answers:
     cf = 0         dispatch whenever s >= 1
     ch = 0         never dispatch
     gamma = 0      myopic: saving ch*min(s, K) <= 30 never beats cf = 100 -> never dispatch
     T = 1          same as gamma = 0 (enumeration with one period)
     arrivals = 15 every period (deterministic, = K): dispatch every period, and V can be
                    checked against the closed form computed by hand
S6 Monotone comparative statics: raising cf must not lower s*; raising ch must not
   raise s*; raising K must not lower s*.
S7 Contraction. VI error must shrink at least by gamma per sweep:
   ||V_k - V*|| <= gamma^k ||V_0 - V*||.
S8 Capacity cap. Doubling the cap to 400 must leave the policy and values unchanged
   for states the optimal policy actually visits (s <= s* + 5 under the policy).
S9 First 10 steps of a simulated trajectory: state, action, cost, arrivals, Q gap.

Run: python -m validation.shuttle_checks
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mdp.shuttle import (ShuttleMDP, enumerate_finite, policy_iteration, simulate, threshold_of,
                         value_iteration)

OUT = "results/validation"


def thr_policy(S, k):
    return (np.arange(S) >= k).astype(int)


def main():
    os.makedirs(OUT, exist_ok=True)
    m = ShuttleMDP()
    Vp, pip, _, _ = policy_iteration(m)
    s_star = threshold_of(pip)
    res = {"s_star": s_star}
    # S1
    Ve, pie = enumerate_finite(m, 500)
    Vv, piv, kv, hist = value_iteration(m)
    _, Vn500 = None, None
    Vvn = np.zeros(m.S)
    for _ in range(500):
        p_, Q = m.greedy(Vvn); Vvn = Q[m.states, p_]
    res["S1"] = {"enum_T500_vs_VI_500_sweeps": float(np.abs(Ve[0] - Vvn).max()),
                 "enum_vs_PI": float(np.abs(Ve[0] - Vp).max()),
                 "VI_vs_PI": float(np.abs(Vv - Vp).max()),
                 "truncation_bound": float(0.95 ** 500 * m.cost.max() / 0.05),
                 "policies_equal": bool(np.array_equal(pie[0], pip) and np.array_equal(piv, pip))}
    # S2
    vals = np.array([m.evaluate(thr_policy(m.S, k)) for k in range(m.S + 1)])
    best_k = int(np.argmin(vals[:, 0]))
    res["S2"] = {"best_threshold_by_brute_force": best_k,
                 "best_is_best_at_every_state": bool(np.all(vals[best_k] <= vals.min(0) + 1e-8)),
                 "min_gap_any_threshold_minus_Vstar": float((vals - Vp).min()),
                 "cost_of_k_minus_2_at_s0": float(vals[s_star - 2, 0] - Vp[0]),
                 "cost_of_k_plus_2_at_s0": float(vals[s_star + 2, 0] - Vp[0]),
                 "dispatch_at_capacity_K_at_s0": float(vals[15, 0] - Vp[0])}
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ks = np.arange(0, 41)
    ax.plot(ks, vals[ks, 0], "o-", ms=3, color="#3b6ea5")
    ax.axvline(s_star, color="#c0392b", ls="--", label=f"policy iteration s* = {s_star}")
    ax.set_xlabel("threshold k of the policy 'dispatch iff s >= k'")
    ax.set_ylabel("exact V(0) of that policy"); ax.grid(alpha=0.3); ax.legend()
    ax.set_title("Brute force: every threshold policy evaluated exactly")
    fig.tight_layout(); fig.savefig(f"{OUT}/shuttle_threshold_bruteforce.png", dpi=150); plt.close(fig)
    # S3
    rng = np.random.default_rng(0)
    mc = {}
    for s0 in [0, 13, 50, 150]:
        x = np.array([simulate(m, pip, s0, 400, rng) for _ in range(5000)])
        se = x.std() / np.sqrt(len(x))
        mc[str(s0)] = {"V_star": float(Vp[s0]), "mc_mean": float(x.mean()), "ci95": float(1.96 * se),
                       "within_ci": bool(abs(x.mean() - Vp[s0]) <= 1.96 * se + 0.95 ** 400 * 4000)}
    res["S3"] = mc
    # S4
    ss = [s for s in range(m.K, m.S) if s >= s_star and s - m.K < s_star]
    res["S4"] = {"states": ss, "max_abs_dev_from_cf": float(max(abs(Vp[s] - Vp[s - m.K] - m.cf) for s in ss))}
    # S5
    lim = {}
    _, p0, _, _ = policy_iteration(ShuttleMDP(cf=0)); lim["cf0_threshold"] = threshold_of(p0)
    _, p1, _, _ = policy_iteration(ShuttleMDP(ch=0)); lim["ch0_threshold"] = threshold_of(p1)
    _, p2, _, _ = policy_iteration(ShuttleMDP(gamma=0.0)); lim["gamma0_threshold"] = threshold_of(p2)
    _, pT1 = enumerate_finite(m, 1); lim["T1_threshold"] = threshold_of(pT1[0])
    md = ShuttleMDP(arrivals=(15,), probs=(1.0,))
    Vd, pd, _, _ = policy_iteration(md)
    # by hand: from s = 15 dispatch every period, nobody left waiting: V = cf / (1 - gamma)
    lim["det15_threshold"] = threshold_of(pd)
    lim["det15_V15"] = float(Vd[15]); lim["det15_V15_closed_form"] = m.cf / (1 - 0.95)
    res["S5"] = lim
    # S6
    cs = {"cf": [(c, threshold_of(policy_iteration(ShuttleMDP(cf=c))[1])) for c in [25, 50, 100, 200, 400]],
          "ch": [(c, threshold_of(policy_iteration(ShuttleMDP(ch=c))[1])) for c in [0.5, 1, 2, 4, 8]],
          "K": [(k, threshold_of(policy_iteration(ShuttleMDP(K=k))[1])) for k in [5, 10, 15, 20, 30]]}
    res["S6"] = cs
    # S7
    err = np.array([np.abs(h - Vp).max() for h in hist])
    k = np.arange(len(err))
    bound = err[0] * 0.95 ** k
    res["S7"] = {"always_within_bound": bool(np.all(err <= bound * (1 + 1e-9) + 1e-9)),
                 "empirical_rate_last_100": float(np.exp(np.polyfit(k[-150:-50], np.log(err[-150:-50] + 1e-300), 1)[0])),
                 "sweeps": int(len(err) - 1)}
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.semilogy(k, err, color="#3b6ea5", label="||V_k - V*||")
    ax.semilogy(k, bound, "--", color="#c0392b", label="bound gamma^k ||V_0 - V*||")
    ax.set_xlabel("value iteration sweep k"); ax.set_ylabel("max error (log)"); ax.grid(alpha=0.3)
    ax.legend(); ax.set_title("Value iteration contracts at least as fast as gamma")
    fig.tight_layout(); fig.savefig(f"{OUT}/shuttle_vi_contraction.png", dpi=150); plt.close(fig)
    # S8
    m4 = ShuttleMDP(s_max=400)
    V4, p4, _, _ = policy_iteration(m4)
    lim_s = 150
    res["S8"] = {"same_policy_all_200": bool(np.array_equal(p4[:201], pip)),
                 "max_abs_V_diff_s_le_150": float(np.abs(V4[:lim_s + 1] - Vp[:lim_s + 1]).max()),
                 "V_diff_at_200": float(V4[200] - Vp[200])}
    # S9
    _, Q = m.greedy(Vp)
    rng = np.random.default_rng(7)
    s, rows = 0, []
    for t in range(10):
        a = int(pip[s]); rem = max(s - m.K * a, 0); c = m.cf * a + m.ch * rem
        A = int(rng.choice(m.arr)); s2 = min(rem + A, m.s_max)
        rows.append({"t": t, "s": s, "action": "dispatch" if a else "wait", "cost": c, "arrivals": A,
                     "next_s": s2, "V(s)": round(float(Vp[s]), 2),
                     "Q_dispatch_minus_Q_wait": round(float(Q[s, 1] - Q[s, 0]), 2)})
        s = s2
    res["S9"] = rows
    s1, s5 = res["S1"], res["S5"]
    res["pass"] = bool(s1["enum_T500_vs_VI_500_sweeps"] < 1e-9 and s1["VI_vs_PI"] < 1e-6 and
                       s1["enum_vs_PI"] <= s1["truncation_bound"] + 1e-6 and s1["policies_equal"] and
                       best_k == s_star and res["S2"]["min_gap_any_threshold_minus_Vstar"] > -1e-8 and
                       all(v["within_ci"] for v in mc.values()) and res["S4"]["max_abs_dev_from_cf"] < 1e-6 and
                       s5["cf0_threshold"] == 1 and s5["ch0_threshold"] is None and
                       s5["gamma0_threshold"] is None and s5["T1_threshold"] is None and
                       abs(s5["det15_V15"] - s5["det15_V15_closed_form"]) < 1e-6 and
                       res["S7"]["always_within_bound"] and res["S8"]["same_policy_all_200"])
    with open(f"{OUT}/shuttle_checks.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "S9"}, indent=1))


if __name__ == "__main__":
    main()
